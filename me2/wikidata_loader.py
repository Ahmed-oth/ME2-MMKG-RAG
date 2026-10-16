"""O1: stream Wikidata5M raw files into the SQLite structural store + O3 mapping.

Files (intfloat/wikidata5m):
  wikidata5m_entity.txt    one entity per line: QID<TAB>description
  wikidata5m_relation.txt  one relation per line: PID<TAB>description
  wikidata5m_alias.txt     QID<TAB>alias1<TAB>alias2...
  wikidata5m_triplet.txt   head<TAB>relation<TAB>tail      (~20.5M lines)

O3 (title2qid) is built here as a fixed normalisation join (me2.textutils.
normalize_title applied identically to Wikidata labels/aliases and to KB page
titles), fulfilling the chapter's "Wikipedia titles to canonical QIDs" step.
Entities without a KB page stay in the graph as structural bridges — the
chapter's background nodes.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Dict, Iterable, List, Tuple

from graph_store import (
    init_graph_db, create_graph_indexes, db_ctx, bulk_insert, set_meta, get_meta,
    set_meta_blob,
)
from textutils import normalize_title


def _open_maybe_gz(path: str):
    import gzip
    return gzip.open(path, "rt", encoding="utf-8", errors="replace") \
        if path.endswith(".gz") else open(path, "r", encoding="utf-8", errors="replace")


def _progress(name: str, n: int, t0: float, every: int = 1_000_000) -> None:
    if n % every == 0:
        rate = n / max(time.time() - t0, 1e-6)
        print(f"[O1] {name}: {n:,} rows ({rate:,.0f} rows/s)", flush=True)


# ---------------------------------------------------------------------------
# O1 loaders
# ---------------------------------------------------------------------------
def load_entities(entities_txt: str, conn) -> int:
    """wikidata5m_entity.txt -> entities(qid, label, descr, aliases).

    Line layout is QID<TAB>description; the human label lives in the alias
    file's first column, which load_aliases merges in afterwards.
    """
    n = 0
    with _open_maybe_gz(entities_txt) as f:
        def rows():
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                qid, descr = parts[0], parts[1]
                yield (qid, "", descr, "")  # label filled by aliases pass
        n = bulk_insert(conn, "entities", ["qid", "label", "descr", "aliases"], rows())
    return n


def load_aliases(alias_txt: str, conn, batch_rows: int = 100_000) -> int:
    """wikidata5m_alias.txt -> bulk label/alias/title2qid load (audit #14).

    Instead of per-entity UPDATE + per-alias INSERT statements (4.8M+ round
    trips), we batch: (a) executemany UPDATE of labels/aliases, (b) executemany
    insert of deduped (title_norm, qid) mapping rows (first-come wins, fixed
    file order -> deterministic)."""
    from textutils import normalize_title
    n = 0
    label_buf: List[Tuple[str, str, str]] = []
    t2q_buf: Dict[str, str] = {}
    pending = 0

    def flush() -> None:
        nonlocal label_buf, t2q_buf, pending
        if label_buf:
            conn.executemany(
                "UPDATE entities SET label=?, aliases=? WHERE qid=?", label_buf
            )
            label_buf = []
        if t2q_buf:
            conn.executemany(
                "INSERT OR IGNORE INTO title2qid(title_norm, qid) VALUES (?, ?)",
                list(t2q_buf.items()),
            )
            t2q_buf = {}
        pending = 0

    with _open_maybe_gz(alias_txt) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if not parts or not parts[0]:
                continue
            qid = parts[0]
            aliases = [a for a in parts[1:] if a]
            label = aliases[0] if aliases else ""
            label_buf.append((label, "\t".join(aliases[1:]), qid))
            seen = set()
            for a in [label] + aliases[1:]:
                tn = normalize_title(a)
                if tn and tn not in seen:
                    seen.add(tn)
                    t2q_buf.setdefault(tn, qid)  # first occurrence wins
            n += 1
            pending += 1
            if pending >= batch_rows:
                flush()
                _progress("aliases", n, time.time())
    flush()
    return n


def load_triplets(triplet_txt: str, conn) -> int:
    """wikidata5m_triplet.txt -> triples(head, relation, tail)."""
    n = 0
    with _open_maybe_gz(triplet_txt) as f:
        def rows():
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 3:
                    continue
                yield (parts[0], parts[1], parts[2])
        n = bulk_insert(conn, "triples", ["head", "relation", "tail"], rows())
    return n


def load_relations(rel_txt: str, conn) -> int:
    """wikidata5m_relation.txt -> meta table (PID descriptions).

    Stored twice for robustness (audit #3):
      * 'relation:<PID>'  -> label string (TEXT meta row)
      * 'relation_label_map' -> the raw UTF-8 file blob, so the serving layer
        can build a {pid: label} map without 500+ single-row reads.
    """
    n = 0
    cur = conn.cursor()
    raw_lines: List[str] = []
    with _open_maybe_gz(rel_txt) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                set_meta(cur, f"relation:{parts[0]}", parts[1])
                raw_lines.append(line.rstrip("\n"))
                n += 1
    set_meta_blob(cur, "relation_label_map", "\n".join(raw_lines).encode("utf-8"))
    return n


# ---------------------------------------------------------------------------
# driver (notebook cell 5)
# ---------------------------------------------------------------------------
def run_all(paths: Dict[str, str], files: Dict[str, str]) -> Dict[str, int]:
    """Build graph_store.db from the downloaded raw files. Idempotent: skips
    stages already recorded in the meta table."""
    db = os.path.join(paths["sqlite"], "graph_store.db")
    init_graph_db(db)
    print("=" * 72)
    print(f"CELL 5 — O1/O3: Wikidata5M -> {db}")
    print("=" * 72)
    with db_ctx(db) as conn:
        if get_meta(conn, "o1_entities") is None:
            n = load_entities(files["wikidata5m_entity.txt"], conn)
            set_meta(conn, "o1_entities", str(n))
            print(f"[O1] entities: {n:,}")
        if get_meta(conn, "o1_aliases") is None:
            n = load_aliases(files["wikidata5m_alias.txt"], conn)
            set_meta(conn, "o1_aliases", str(n))
            print(f"[O1] aliases processed: {n:,}")
        if get_meta(conn, "o1_relations") is None:
            n = load_relations(files["wikidata5m_relation.txt"], conn)
            set_meta(conn, "o1_relations", str(n))
            print(f"[O1] relation types: {n:,}")
        if get_meta(conn, "o1_triplets") is None:
            t0 = time.time()
            n = load_triplets(files["wikidata5m_triplet.txt"], conn)
            set_meta(conn, "o1_triplets", str(n))
            print(f"[O1] triples: {n:,} ({time.time()-t0:.0f}s)")
    if get_meta_conn_done(db):
        create_graph_indexes(db)
        print("[O1] serving indexes created (head/tail/relation).")
    with db_ctx(db, read_only=True) as c:
        counts = {
            "entities": c.execute("SELECT COUNT(*) FROM entities").fetchone()[0],
            "triples": c.execute("SELECT COUNT(*) FROM triples").fetchone()[0],
            "title2qid": c.execute("SELECT COUNT(*) FROM title2qid").fetchone()[0],
        }
    print(f"[O1] final store: {counts}")
    return counts


def get_meta_conn_done(db: str) -> bool:
    with db_ctx(db, read_only=True) as c:
        return get_meta(c, "o1_triplets") is not None
