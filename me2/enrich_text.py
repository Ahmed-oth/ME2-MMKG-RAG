"""O4a: MLLM-driven textual enrichment (Chapter 3, offline step 4, text arm).

For every KB page (i.e. every M3-VQA-linked entity), Qwen3-VL parses the
page's section texts into:
  * a JSON structured subgraph ``G_t`` — relations extracted from the text in
    canonical triple form (head, relation, tail) using the page's own QID,
  * a synthesized rich description (the text embedded into the O5 index).

Stage output: ``enrichment/o4a_text_enrichment.jsonl`` (one JSON object per
line: qid, url_key, rich_desc, g_t). Resumable: processed qids are skipped on
re-run, so the multi-hour pass survives Colab session resets.

Coverage note (audit N7): work is deduplicated by qid — an entity backed by
several KB pages is enriched from the first page in fixed qid order (one page
per mapped entity, matching the report's per-entity enrichment).
"""

from __future__ import annotations

import os
import json
import time
from typing import Dict, List, Optional, Any, Tuple

from graph_store import db_ctx, kb_db_path, graph_db_path, sections_for_page
from mllm import get_engine
from me2_config import (
    ENRICH_TEXT_MAX_SECTIONS, ENRICH_TEXT_MAX_CHARS, ENRICH_TEXT_MAX_NEW_TOKENS,
    ENRICHMENT_TEXT_OUT,
)

def _json_or(raw: str) -> dict:
    """Defensive JSON parse for batched (raw text) O4a responses."""
    try:
        return json.loads(raw)
    except Exception:
        start = raw.find("{")
        if start >= 0:
            depth = 0
            for i in range(start, len(raw)):
                if raw[i] == "{":
                    depth += 1
                elif raw[i] == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(raw[start:i + 1])
                        except Exception:
                            break
    return {}


PROMPT = """You are building a knowledge graph from a Wikipedia article about "{title}" (Wikidata id {qid}).

ARTICLE SECTIONS:
{sections}

Return STRICT JSON with exactly two keys:
{{
  "rich_description": "a dense factual description of the entity (3-6 sentences), merging the most salient facts",
  "relations": [{{"head": "{qid}", "relation": "snake_case_relation", "tail": "<tail wikidata QID or descriptive name>"}}]
}}

Extract 5-15 relations grounded in the text. Do not invent facts absent from the text."""


def _build_prompt(title: str, qid: str, sections: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    used = 0
    for s in sections[:ENRICH_TEXT_MAX_SECTIONS]:
        chunk = f"## {s['title'] or title}\n{s['text']}"
        if used + len(chunk) > ENRICH_TEXT_MAX_CHARS:
            break
        parts.append(chunk)
        used += len(chunk)
    body = "\n\n".join(parts) or "(no text sections available)"
    return PROMPT.format(title=title, qid=qid, sections=body)


def run_stage(paths: Dict[str, str], limit: Optional[int] = None,
              only_qids: Optional[set] = None, engine=None) -> Dict[str, Any]:
    """Run O4a over all KB pages; resumable via the output JSONL."""
    out_path = os.path.join(paths["enrichment"], ENRICHMENT_TEXT_OUT)
    kb_db, g_db = kb_db_path(paths), graph_db_path(paths)

    done: Dict[str, str] = {}
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    done[rec["qid"]] = rec.get("rich_desc", "")
                except Exception:
                    continue
    print(f"[O4a] already enriched: {len(done):,} qids")

    # candidate pages: (qid, url_key, title) in fixed order
    cands: List[Tuple] = []
    with db_ctx(kb_db, read_only=True) as c:
        rows = c.execute("SELECT qid, url_key, title FROM pages WHERE qid IS NOT NULL ORDER BY qid")
        for qid, uk, title in rows:
            if only_qids is not None and qid not in only_qids:
                continue
            cands.append((qid, uk, title))
    if limit:
        cands = cands[:limit]
    todo = [(q, u, t) for (q, u, t) in cands if q not in done]
    print(f"[O4a] to process: {len(todo):,} of {len(cands):,} pages")

    eng = engine or get_engine()
    # Sequential when a small remainder (low latency); batched above the
    # threshold (A100 utilization). Both paths greedy => same outputs.
    from me2_config import ENRICH_TEXT_BATCH, ENRICH_TEXT_AUTO_BATCH_THRESHOLD
    use_batch = len(todo) >= ENRICH_TEXT_AUTO_BATCH_THRESHOLD and ENRICH_TEXT_BATCH > 1
    bs = ENRICH_TEXT_BATCH if use_batch else 1
    print(f"[O4a] mode: {'batched' if use_batch else 'sequential'} (batch={bs})")

    # Materialize prompts first so both paths share identical prompt text.
    jobs: List[Tuple] = []
    for (qid, uk, title) in todo:
        with db_ctx(kb_db, read_only=True) as c:
            sections = sections_for_page(c, uk)
        jobs.append((qid, uk, title, _build_prompt(title or uk, qid, sections)))

    t0 = time.time()
    written = 0
    with open(out_path, "a", encoding="utf-8") as out:
        if use_batch:
            from mllm import get_engine as _ge
            for i in range(0, len(jobs), bs):
                chunk = jobs[i:i + bs]
                raws = eng.chat_batch([p for _, _, _, p in chunk],
                                      max_new_tokens=ENRICH_TEXT_MAX_NEW_TOKENS,
                                      temperature=ENRICH_TEXT_TEMPERATURE)
                for (qid, uk, title, _), raw in zip(chunk, raws):
                    resp = _json_or(raw)
                    rich = str(resp.get("rich_description", "")).strip()
                    rels = resp.get("relations") or []
                    g_t = {"qid": qid, "nodes": [qid], "edges": rels}
                    out.write(json.dumps({
                        "qid": qid, "url_key": uk, "title": title,
                        "rich_desc": rich, "g_t": g_t,
                    }, ensure_ascii=False) + "\n")
                    written += 1
                if (i // bs) % 20 == 0:
                    rate = written / max(time.time() - t0, 1e-6)
                    print(f"\r[O4a] {written:,}/{len(jobs):,} ({rate:.1f} rec/s)", end="", flush=True)
            print()
        else:
            for i, (qid, uk, title, prompt) in enumerate(jobs):
                resp = eng.chat_json(prompt, images=None,
                                     max_new_tokens=ENRICH_TEXT_MAX_NEW_TOKENS)
                rich = str(resp.get("rich_description", "")).strip()
                rels = resp.get("relations") or []
                g_t = {"qid": qid, "nodes": [qid], "edges": rels}
                out.write(json.dumps({
                    "qid": qid, "url_key": uk, "title": title,
                    "rich_desc": rich, "g_t": g_t,
                }, ensure_ascii=False) + "\n")
                written += 1
                if written % 100 == 0:
                    rate = written / max(time.time() - t0, 1e-6)
                    print(f"[O4a] {written:,}/{len(todo):,} ({rate:.1f} rec/s)", flush=True)
    print(f"[O4a] wrote {written:,} new records -> {out_path}")
    return {"written": written, "out": out_path}


def load_enrichment_jsonl(out_path: str) -> Dict[str, dict]:
    """qid -> record map (used by O4c and O5)."""
    m: Dict[str, dict] = {}
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    m[rec["qid"]] = rec
                except Exception:
                    continue
    return m
