"""O2: ingest the Wikipedia knowledge base + benchmark QA tables.

The M^3-VQA controlled KB is derived from the E-VQA KB
(``encyclopedic_kb_wiki.json``): one dict keyed by ``wikipedia_url`` with
``title, section_titles, section_texts, image_urls, image_reference_descriptions,
image_section_indices``. We ingest it into ``kb_store.db`` (pages/sections/
images) and map every page to a canonical Wikidata5M QID via the O3 title
join. Section texts are chunked (fixed window/stride) for dense retrieval.

Also provides loaders for the benchmark QA tables:
  * E-VQA CSVs -> rows with question/answer/images/wiki_url/question_type
  * InfoSeek jsonl -> rows with image_id/question/answer_eval
  * M^3-VQA parquet -> rows with the official schema (data_id, image_id, ...)
"""

from __future__ import annotations

import os
import csv
import json
import time
import sqlite3
from typing import Dict, List, Iterator, Tuple, Any, Optional

from graph_store import init_kb_db, db_ctx, connect, bulk_insert, set_meta, get_meta, kb_db_path
from textutils import normalize_title, title_from_wiki_url, chunk_text, iter_kb_json
from me2_config import SECTION_MAX_CHARS, SECTION_STRIDE_CHARS


# ---------------------------------------------------------------------------
# O2 KB ingestion
# ---------------------------------------------------------------------------
def ingest_kb(kb_json: str, kb_db: str, title_lookup) -> Dict[str, int]:
    """Stream the KB json into SQLite, mapping pages to QIDs via title_lookup.

    ``title_lookup(normalized_title) -> qid or None``; pages without a QID are
    ingested with qid=NULL (they remain retrievable content, and M^3-VQA
    questions can reference entities beyond Wikidata5M's core).

    Resumable (audit #15): the flushed page count is persisted in meta; a
    re-run skips the first ``done`` keys of the stream in file order.
    """
    import me2_config as cfg
    init_kb_db(kb_db)
    pages: List[Tuple] = []
    sections: List[Tuple] = []
    images: List[Tuple] = []
    n_pages = n_sec = n_img = n_chunk = 0
    t0 = time.time()

    with db_ctx(kb_db) as conn:
        done_meta = get_meta(conn, "o2_pages_flushed")
        done = int(done_meta) if done_meta else 0
    if done:
        print(f"[O2] resuming after {done:,} already-flushed pages")

    def flush() -> None:
        nonlocal pages, sections, images
        with db_ctx(kb_db) as conn:
            if pages:
                bulk_insert(conn, "pages", ["url_key", "title", "qid", "n_sections", "n_images"], pages)
            if sections:
                bulk_insert(conn, "sections", ["url_key", "sec_id", "chunk_id", "title", "text"], sections)
            if images:
                bulk_insert(conn, "images", ["url_key", "img_id", "url", "caption", "sec_idx"], images)
            set_meta(conn, "o2_pages_flushed", str(n_pages))
        pages, sections, images = [], [], []

    skipped = 0
    for url, entry in iter_kb_json(kb_json):
        if skipped < done:  # resume: skip already-flushed keys in file order
            skipped += 1
            continue
        url_key = url
        title = entry.get("title") or title_from_wiki_url(url)
        qid = title_lookup(normalize_title(title)) or title_lookup(normalize_title(url_key))
        sec_titles = entry.get("section_titles") or []
        sec_texts = entry.get("section_texts") or []
        img_urls = entry.get("image_urls") or []
        img_caps = entry.get("image_reference_descriptions") or []
        img_secs = entry.get("image_section_indices") or []

        n_sec_page = 0
        for sid, (st, sx) in enumerate(zip(sec_titles, sec_texts)):
            n_sec_page += 1
            for cid, chunk in chunk_text(sx, SECTION_MAX_CHARS, SECTION_STRIDE_CHARS):
                sections.append((url_key, sid, cid, st, chunk))
                n_sec += 1
                n_chunk += 1

        n_img_page = 0
        for i, iu in enumerate(img_urls):
            cap = img_caps[i] if i < len(img_caps) else ""
            sec_idx = img_secs[i] if i < len(img_secs) else None
            images.append((url_key, f"img_{i}", iu, cap, sec_idx))
            n_img += 1
            n_img_page += 1

        pages.append((url_key, title, qid, n_sec_page, n_img_page))
        n_pages += 1
        if n_pages % cfg.KB_FLUSH_EVERY == 0:
            flush()
            rate = n_pages / max(time.time() - t0, 1e-6)
            print(f"[O2] pages: {n_pages:,} (sections {n_sec:,}, images {n_img:,}, {rate:,.0f} pages/s)", flush=True)
    flush()

    with db_ctx(kb_db) as conn:
        set_meta(conn, "o2_pages", str(n_pages))
        set_meta(conn, "o2_sections", str(n_sec))
        set_meta(conn, "o2_images", str(n_img))
    print(f"[O2] KB ingested: {n_pages:,} pages, {n_sec:,} section chunks, {n_img:,} images "
          f"({time.time()-t0:.0f}s)")
    return {"pages": n_pages, "sections": n_sec, "images": n_img}


def title_lookup_factory(graph_db: str):
    """Lookup closure over the O3 title2qid table (audit N6).

    Backed by ONE long-lived read-only connection: opening a fresh connection
    per call costs tens of minutes across a full KB ingest (up to 2 lookups
    per page). Returns ``(lookup_fn, close_fn)``; ``close_fn`` is idempotent
    and must be called when the ingest finishes.
    """
    from functools import lru_cache
    conn = connect(graph_db, read_only=True)
    closed = [False]

    def close() -> None:
        if not closed[0]:
            closed[0] = True
            conn.close()

    @lru_cache(maxsize=1_000_000)
    def lookup(title_norm: str) -> Optional[str]:
        if closed[0]:
            raise RuntimeError("title lookup already closed")
        row = conn.execute(
            "SELECT qid FROM title2qid WHERE title_norm=?", (title_norm,)
        ).fetchone()
        return row[0] if row else None

    return lookup, close


def run_all(paths: Dict[str, str], evqa: Dict[str, str]) -> Dict[str, int]:
    """Cell 6 — build kb_store.db from the E-VQA KB json (M3-VQA's KB base)."""
    kb_db = kb_db_path(paths)
    graph_db = os.path.join(paths["sqlite"], "graph_store.db")
    print("=" * 72)
    print(f"CELL 6 — O2: Wikipedia KB -> {kb_db}")
    print("=" * 72)
    if os.path.exists(kb_db) and os.path.getsize(kb_db) > 0:
        with db_ctx(kb_db, read_only=True) as c:
            n = c.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
        if n:
            print(f"[O2] kb_store.db already ingested ({n:,} pages); skipping.")
            return {"pages": n}
    lookup, close_lookup = title_lookup_factory(graph_db)
    try:
        return ingest_kb(evqa["kb_json"], kb_db, lookup)
    finally:
        close_lookup()


# ---------------------------------------------------------------------------
# benchmark QA readers (cells 10-11)
# ---------------------------------------------------------------------------
def read_evqa_rows(csv_path: str, split: Optional[str] = None,
                   limit: int = 0) -> Iterator[Dict[str, Any]]:
    """Stream E-VQA rows: one textual question per CSV row (no image pixels)."""
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        n = 0
        for row in reader:
            if split and row.get("encyclopedic_vqa_split") != split:
                continue
            yield row
            n += 1
            if limit and n >= limit:
                return


def read_infoseek_rows(jsonl_path: str, limit: int = 0) -> Iterator[Dict[str, Any]]:
    with open(jsonl_path, "r", encoding="utf-8") as f:
        n = 0
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)
            n += 1
            if limit and n >= limit:
                return


def read_m3vqa_rows(parquet_paths: List[str], limit: int = 0) -> Iterator[Dict[str, Any]]:
    """Stream M^3-VQA rows from parquet shards (pyarrow ships with Colab)."""
    import pyarrow.parquet as pq
    n = 0
    for p in parquet_paths:
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=1024):
            cols = {name: batch.column(name).to_pylist() for name in batch.schema.names}
            for i in range(batch.num_rows):
                yield {k: v[i] for k, v in cols.items()}
                n += 1
                if limit and n >= limit:
                    return
