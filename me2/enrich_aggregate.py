"""O4c: multimodal aggregation — unify G_t (text) with G_v (visual).

Per the chapter's offline step O4c, Qwen3-VL acts as the aggregator: it matches
visual objects from G_v with textual concepts from G_t and grounds visual
bounding boxes as attributes of the matched textual nodes. The per-QID result
(``unified`` dict) is persisted to
  * ``enrichment/o4c_mmkg_final.jsonl`` (resumable record),
  * the ``enrichment`` table of graph_store.db (serving copy used by S2/S3/S4).

Input is the pair of stage outputs from O4a/O4b; QIDs missing either arm are
passed through with whatever is available (text-only or visual-only), which
keeps the graph complete while being honest about coverage.
"""

from __future__ import annotations

import os
import json
import time
from typing import Dict, List, Optional, Any

from graph_store import db_ctx, graph_db_path, put_enrichment
from mllm import get_engine
from enrich_text import load_enrichment_jsonl, ENRICHMENT_TEXT_OUT
from me2_config import ENRICHMENT_AGG_OUT

PROMPT = """Entity: "{label}" ({qid})

Textual subgraph G_t (relations extracted from its Wikipedia article):
{g_t}

Visual subgraph G_v (objects + relations detected in its reference images):
{g_v}

Match each visual object to the textual concept it depicts, and ground the
visual bounding box as an attribute of that textual node. Return STRICT JSON:
{{
  "matches": [{{"visual": "<visual label>", "textual": "<textual node>", "confidence": 0.0}}],
  "unified_description": "one dense description merging textual + visual evidence"
}}"""


def aggregate_one(label: str, qid: str, g_t: Optional[dict], g_v_records: List[dict],
                  eng) -> dict:
    """One Qwen3-VL aggregation call; returns the unified MMKG record."""
    rels = []
    if g_t and isinstance(g_t.get("edges"), list):
        rels = g_t["edges"][:20]
    objs, rel_pairs = [], []
    for rec in g_v_records:
        for o in rec.get("objects", [])[:12]:
            objs.append({"label": o.get("label", ""), "box_xyxy": o.get("box_xyxy")})
        for r in rec.get("relations", [])[:20]:
            rel_pairs.append({"subject": r.get("subj", ""), "relation": r.get("rel", ""),
                              "object": r.get("obj", "")})
    prompt = PROMPT.format(
        label=label, qid=qid,
        g_t=json.dumps(rels, ensure_ascii=False)[:2000],
        g_v=json.dumps({"objects": objs, "relations": rel_pairs}, ensure_ascii=False)[:2000],
    )
    resp = eng.chat_json(prompt, images=None, max_new_tokens=512)
    unified = {
        "qid": qid,
        "matches": resp.get("matches") or [],
        "unified_description": str(resp.get("unified_description", "")).strip(),
        "g_t": g_t or {"qid": qid, "nodes": [qid], "edges": []},
        "g_v": {"images": [{"img_id": r.get("img_id"), "mode": r.get("mode"),
                            "objects": r.get("objects", []),
                            "relations": r.get("relations", [])} for r in g_v_records]},
    }
    return unified


def run_stage(paths: Dict[str, str], limit: Optional[int] = None,
              only_qids: Optional[set] = None, engine=None) -> Dict[str, Any]:
    out_path = os.path.join(paths["enrichment"], ENRICHMENT_AGG_OUT)
    g_db = graph_db_path(paths)
    kb_db = os.path.join(paths["sqlite"], "kb_store.db")

    o4a = load_enrichment_jsonl(os.path.join(paths["enrichment"], ENRICHMENT_TEXT_OUT))
    print(f"[O4c] O4a records: {len(o4a):,}")

    # group O4b visual records by qid's pages
    vis_by_url: Dict[str, List[dict]] = {}
    vis_path = os.path.join(paths["enrichment"], "o4b_visual_sgg.jsonl")
    if os.path.exists(vis_path):
        with open(vis_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    vis_by_url.setdefault(rec["url_key"], []).append(rec)
                except Exception:
                    continue
    uk_by_qid: Dict[str, List[str]] = {}
    with db_ctx(kb_db, read_only=True) as c:
        for qid, uk in c.execute("SELECT qid, url_key FROM pages WHERE qid IS NOT NULL"):
            uk_by_qid.setdefault(qid, []).append(uk)

    done: set = set()
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["qid"])
                except Exception:
                    continue

    qids = sorted(set(o4a.keys()) | {q for q in uk_by_qid if only_qids is None or q in only_qids})
    if only_qids is not None:
        qids = [q for q in qids if q in only_qids]
    if limit:
        qids = qids[:limit]
    todo = [q for q in qids if q not in done]
    print(f"[O4c] to aggregate: {len(todo):,}")

    eng = engine or get_engine()
    from graph_store import db_ctx as _d, qid_label
    with open(out_path, "a", encoding="utf-8") as out:
        with _d(g_db, read_only=True) as gc:
            t0 = time.time()
            written = 0
            for i, qid in enumerate(todo):
                label = qid_label(gc, qid)
                g_t = o4a.get(qid, {}).get("g_t")
                rich = o4a.get(qid, {}).get("rich_desc", "")
                g_v_records = [r for uk in uk_by_qid.get(qid, []) for r in vis_by_url.get(uk, [])]
                unified = aggregate_one(label, qid, g_t, g_v_records, eng)
                if rich and not unified.get("unified_description"):
                    unified["unified_description"] = rich
                rec = {"qid": qid, "rich_desc": rich or unified["unified_description"],
                       "g_t": g_t, "g_v": unified["g_v"], "unified": unified}
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                # serving copy in SQLite
                with _d(g_db) as wc:
                    put_enrichment(wc, qid, rec["rich_desc"], g_t or {},
                                   unified["g_v"], unified)
                written += 1
                if written % 100 == 0:
                    rate = written / max(time.time() - t0, 1e-6)
                    print(f"[O4c] {written:,}/{len(todo):,} ({rate:.1f} rec/s)", flush=True)
    print(f"[O4c] wrote {written:,} unified MMKG records -> {out_path}")
    return {"written": written, "out": out_path}
