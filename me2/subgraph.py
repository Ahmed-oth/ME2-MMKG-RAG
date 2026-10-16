"""S2: per-entity subgraph retrieval and cross-entity merging (online step 2).

For every linked QID:
  * 1-hop structural neighbourhood from SQLite (indexed, sub-millisecond),
  * top-K most relevant text chunks from the entity's KB pages via dense
    cosine similarity against the question embedding.
Then all per-entity structures are UNIONED into one merged graph; overlapping
QIDs merge and shared neighbours become explicit "cross-entity bridges"
(exposed as a list so S3/S4 can reason over the latent relations between the
independent visual subjects).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Any, Tuple, Set

from graph_store import one_hop, pages_for_qid, get_meta_blob
from me2_config import (
    SUBGRAPH_TOPK_REL, SUBGRAPH_TOPK_SECTIONS, SUBGRAPH_MAX_NEIGHBOR_NODES,
    RELATION_LABELS_MAX,
)


def load_relation_labels(g_conn) -> Dict[str, str]:
    """PID -> human label from the graph-store meta blob (audit #3).

    The O1 loader stores raw UTF-8 rows under 'relationbin:<PID>' exactly as
    they appear in wikidata5m_relation.txt (the first column is the PID, the
    rest the label). Trailing whitespace/PID echoes are cleaned. Falls back
    to an empty map when the blob is absent (older graph stores) or when
    ``g_conn`` is None (tests / connection-less callers): relations then pass
    through un-humanized.
    """
    if g_conn is None:
        return {}
    raw = get_meta_blob(g_conn, "relation_label_map")
    if not raw:
        return {}
    try:
        txt = raw.decode("utf-8", "replace")
    except Exception:
        return {}
    out: Dict[str, str] = {}
    for line in txt.splitlines():
        parts = line.rstrip("\r").split("\t")
        if len(parts) >= 2:
            pid = parts[0].strip()
            label = parts[1].strip()
            if pid and label and len(out) < RELATION_LABELS_MAX:
                out[pid] = label
    return out


def humanize_relation(rel: str, rel_labels: Dict[str, str]) -> str:
    """Map 'P17' -> 'country' when known; passthrough otherwise."""
    if rel in rel_labels:
        return rel_labels[rel]
    return rel


def per_entity_structure(conn, qid: str, topk_rel: int) -> List[dict]:
    """1-hop triples around qid, capped (deterministic SQL order)."""
    hops = one_hop(conn, qid, direction="both")
    if len(hops) > SUBGRAPH_MAX_NEIGHBOR_NODES:
        hops = hops[:SUBGRAPH_MAX_NEIGHBOR_NODES]
    return hops[:topk_rel]


def find_cross_bridges(triples: List[dict], linked_qids: List[str]) -> List[dict]:
    """Bridge triples = structural edges connecting two different linked entities
    or passing through a shared intermediate node."""
    linked = set(linked_qids)
    bridges: List[dict] = []
    for t in triples:
        h, r, tl = t["head"], t["relation"], t["tail"]
        if h in linked and tl in linked and h != tl:
            bridges.append({**t, "bridge": "direct"})
    # shared neighbours: tails reachable from >=2 linked entities
    tail_count: Dict[str, int] = {}
    for t in triples:
        if t["head"] in linked:
            tail_count[t["tail"]] = tail_count.get(t["tail"], 0) + 1
    shared = {n for n, c in tail_count.items() if c >= 2 and n not in linked}
    for t in triples:
        if t["head"] in linked and t["tail"] in shared:
            bridges.append({**t, "bridge": "shared_neighbor"})
    return bridges


def kb_dense_hits(question_vec, index, keys, url_keys: Set[str], topk: int) -> List[dict]:
    """Dense section search restricted to a set of pages (S2 helper)."""
    from embedder import search
    hits = search(index, keys, question_vec, topk=topk * 6, kind_filter="sections::")
    out: List[dict] = []
    for key, score in hits:
        parts = key.split("::")
        if len(parts) < 4 or parts[1] not in url_keys:
            continue
        out.append({"key": key, "score": score, "url_key": parts[1],
                    "sec_id": int(parts[2]), "chunk_id": int(parts[3])})
        if len(out) >= topk:
            break
    return out


def hydrate_sections(kb_conn, hits: List[dict]) -> List[dict]:
    """Attach chunk text/title to dense hits."""
    out = []
    for h in hits:
        row = kb_conn.execute(
            "SELECT title, text FROM sections WHERE url_key=? AND sec_id=? AND chunk_id=?",
            (h["url_key"], h["sec_id"], h["chunk_id"]),
        ).fetchone()
        if row:
            out.append({**h, "title": row[0], "text": row[1]})
    return out


def retrieve_with_conns(g_conn, kb_conn, question: str, question_vec,
                        links: List[dict], index, keys, cfg: Optional[dict] = None,
                        use_sections: bool = True) -> Dict[str, Any]:
    """S2 core (explicit DB connections; used by evaluate.py and selfcheck).

    ``cfg`` carries ablation overrides, e.g. ``cross_entity_merge=False``.
    """
    from me2_config import CROSS_ENTITY_MERGE
    merge = cfg.get("cross_entity_merge", CROSS_ENTITY_MERGE) if cfg else CROSS_ENTITY_MERGE
    linked_qids = [l["qid"] for l in links]

    triples: List[dict] = []
    seen: Set[Tuple[str, str, str]] = set()
    for l in links:
        for t in per_entity_structure(g_conn, l["qid"], SUBGRAPH_TOPK_REL):
            k = (t["head"], t["relation"], t["tail"])
            if k not in seen:
                seen.add(k)
                triples.append(t)

    sections: List[dict] = []
    if use_sections:
        sec_seen: set = set()
        for l in links:
            url_keys = set(pages_for_qid(kb_conn, l["qid"]))
            if not url_keys:
                continue
            hits = kb_dense_hits(question_vec, index, keys, url_keys,
                                 SUBGRAPH_TOPK_SECTIONS)
            for h in hits:
                if h["key"] in sec_seen:
                    continue
                sec_seen.add(h["key"])
                sections.append({**h, "entity": l["qid"]})  # provenance for S4
    sections = hydrate_sections(kb_conn, sections)

    bridges = find_cross_bridges(triples, linked_qids) if merge else []
    return {
        "links": links,
        "triples": triples,
        "sections": sections,
        "bridges": bridges,
        "merged": merge,
    }
