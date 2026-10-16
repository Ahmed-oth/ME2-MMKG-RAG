"""S3: Beam-Search Hop-Triggered Re-Retrieval (HTRR) — online step 3.

Inspired by Think-on-Graph but bounded to prevent context explosion:

  loop while hop < HTRR_MAX_HOPS:
    1. boundary nodes of the active graph are PRUNED by dense cosine similarity
       against the question embedding (vector-pruned beam, top HTRR_BEAM_TOPK);
    2. the pruned subset + current evidence are shown to the MLLM, which either
       declares SUFFICIENT (loop ends) or EXPANDs a chosen boundary entity;
    3. the chosen entity's 1-hop neighbourhood + top section chunks are merged
       into the active graph.

Every decision is appended to the per-question trace (audit trail for the
thesis: hop, pruned candidates, decision, chosen qid, reason).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Any, Set, Tuple

from graph_store import one_hop, qid_label, pages_for_qid
from subgraph import kb_dense_hits, hydrate_sections, find_cross_bridges, \
    load_relation_labels, humanize_relation
from me2_config import (
    HTRR_MAX_HOPS, HTRR_BEAM_TOPK, HTRR_BEAM_WIDTH, HTRR_BATCH_EXPAND,
    HTRR_TOPK_SECTIONS, HTRR_EXPAND, HTRR_TEMPERATURE,
)

DECISION_PROMPT = """You are deciding whether the retrieved knowledge is sufficient to answer.

Question: {question}
Linked entities: {linked}

Known triples so far:
{triples}

Text evidence snippets so far:
{sections}

Candidate boundary entities (pruned by vector similarity to the question):
{candidates}

Is the current knowledge state sufficient to answer the question with a
specific, grounded fact? If yes, respond SUFFICIENT. If a specific boundary
entity must be expanded (its 1-hop facts retrieved), respond EXPAND and name it.

Return STRICT JSON:
{{"decision": "SUFFICIENT" | "EXPAND", "expand_qid": "<QID or null>", "expand_qids": ["<most promising QID>", "<second>", "<third>"], "reason": "<one sentence>"}}

The expand_qids list is optional and only used when several boundary entities
must be expanded together; order it most-promising-first (max 3)."""


def boundary_candidates(g_conn, active_qids: Set[str], visited: Set[str],
                        question_vec, index, keys, topk: int) -> List[dict]:
    """Prune the frontier by vector similarity; return scored candidate nodes."""
    from embedder import search, qid_from_key
    frontier: Set[str] = set()
    for q in active_qids:
        for t in one_hop(g_conn, q, direction="both"):
            if t["tail"] not in visited:
                frontier.add(t["tail"])
            if t["head"] not in visited:
                frontier.add(t["head"])
    frontier -= active_qids
    if not frontier:
        return []
    # score frontier nodes by embedding similarity against the question vector
    hits = search(index, keys, question_vec, topk=max(topk * 10, 50), kind_filter="entities::")
    scored: List[dict] = []
    for key, score in hits:
        # crop rows (entities::<qid>::img::<n>) normalize to their QID (audit N1)
        qid = qid_from_key(key)
        if qid and qid in frontier:
            scored.append({"qid": qid, "score": score,
                           "label": qid_label(g_conn, qid)})
        if len(scored) >= topk:
            break
    return scored


def run_htrr(eng, g_conn, kb_conn, question: str, question_vec, index, keys,
             state: Dict[str, Any], cfg: Optional[dict] = None) -> Dict[str, Any]:
    """Mutates ``state`` (triples/sections/visited) with HTRR expansions.

    ``cfg['htrr_expand']=False`` disables the loop entirely (ablation A2:
    single-pass retrieval — exactly one evaluation, no expansion).
    """
    from me2_config import HTRR_EXPAND as DEFAULT_EXPAND
    expand_enabled = cfg.get("htrr_expand", DEFAULT_EXPAND) if cfg else DEFAULT_EXPAND

    hops_log: List[dict] = []
    visited: Set[str] = set(l["qid"] for l in state["links"]) | set()
    max_hops = cfg.get("htrr_max_hops", HTRR_MAX_HOPS) if cfg else HTRR_MAX_HOPS
    beam_width = cfg.get("htrr_beam_width", HTRR_BEAM_WIDTH) if cfg else HTRR_BEAM_WIDTH
    batch_expand = cfg.get("htrr_batch_expand", HTRR_BATCH_EXPAND) if cfg else HTRR_BATCH_EXPAND
    beam_width = max(1, int(beam_width))
    rel_labels = load_relation_labels(g_conn)

    if not expand_enabled:
        hops_log.append({"hop": 0, "decision": "SUFFICIENT",
                         "reason": "HTRR disabled (ablation): single-pass retrieval",
                         "expand_qid": None})
        state["hops_log"] = hops_log
        return state

    for hop in range(1, max_hops + 1):
        active_qids = set(l["qid"] for l in state["links"])
        active_qids |= {t["tail"] for t in state["triples"]} | {t["head"] for t in state["triples"]}
        cands = boundary_candidates(g_conn, active_qids, visited, question_vec,
                                    index, keys, HTRR_BEAM_TOPK)
        if not cands:
            hops_log.append({"hop": hop, "decision": "SUFFICIENT",
                             "reason": "no unvisited boundary candidates", "expand_qid": None})
            break

        triples_txt = "\n".join(
            f"- ({t['head']}) -[{humanize_relation(t['relation'], rel_labels)}]-> ({t['tail']})"
            for t in state["triples"][:60]
        ) or "(none)"
        sections_txt = "\n".join(
            f"- [{s['title'] or ''}] {s['text'][:200]}"
            for s in state["sections"][:8]
        ) or "(none)"
        cands_txt = "\n".join(
            f"- {c['qid']} ({c['label']}) similarity={c['score']:.3f}" for c in cands
        )
        # humanized relations make S3 prompts (and the audit trail) readable
        # in the same form the report's worked examples use
        linked_txt = ", ".join(f"{l['mention']} -> {l['qid']} ({l['label']})" for l in state["links"])

        resp = eng.chat_json(
            DECISION_PROMPT.format(question=question, linked=linked_txt,
                                   triples=triples_txt, sections=sections_txt,
                                   candidates=cands_txt),
            images=None, max_new_tokens=160, temperature=HTRR_TEMPERATURE,
        )
        decision = str(resp.get("decision", "SUFFICIENT")).upper()
        reason = str(resp.get("reason", ""))

        # --- choose the expansion set (audit #4: width-w beam) -------------
        if batch_expand and beam_width > 1:
            # single ranked-list call: the MLLM returns up to w QIDs to expand
            ranked = resp.get("expand_qids") or ([resp.get("expand_qid")] if resp.get("expand_qid") else [])
            chosen = [q for q in ranked if isinstance(q, str) and q.startswith("Q")][:beam_width]
            if decision != "EXPAND" or not chosen:
                hops_log.append({"hop": hop, "decision": decision, "reason": reason,
                                 "expand_qids": chosen,
                                 "candidates": [c["qid"] for c in cands]})
                break
        else:
            expand_qid = resp.get("expand_qid")
            chosen = [expand_qid] if (decision == "EXPAND" and
                                      isinstance(expand_qid, str) and
                                      expand_qid.startswith("Q")) else []
            if decision != "EXPAND" or not chosen:
                hops_log.append({"hop": hop, "decision": decision, "reason": reason,
                                 "expand_qids": [],
                                 "candidates": [c["qid"] for c in cands]})
                break
            if beam_width > 1:
                # greedy per-node decisions: fill the beam with the remaining
                # top-ranked candidates without extra MLLM calls (deterministic)
                chosen += [c["qid"] for c in cands
                           if c["qid"] not in chosen][:beam_width - len(chosen)]

        hops_log.append({"hop": hop, "decision": decision, "reason": reason,
                         "expand_qids": chosen,
                         "candidates": [c["qid"] for c in cands]})

        # --- expand every chosen node (1-hop structure + top sections) -----
        known = {(t["head"], t["relation"], t["tail"]) for t in state["triples"]}
        known_secs = {s["key"] for s in state["sections"]}
        for expand_qid in chosen:
            new_triples = one_hop(g_conn, expand_qid, direction="both")
            added = [t for t in new_triples
                     if (t["head"], t["relation"], t["tail"]) not in known]
            state["triples"].extend(added[:60])

            url_keys = set(pages_for_qid(kb_conn, expand_qid))
            if url_keys:
                hits = kb_dense_hits(question_vec, index, keys, url_keys, HTRR_TOPK_SECTIONS)
                new_secs = hydrate_sections(kb_conn, hits)
                state["sections"].extend([s for s in new_secs if s["key"] not in known_secs])
                known_secs.update(s["key"] for s in new_secs)
            visited.add(expand_qid)
            state["expanded"].append({"hop": hop, "qid": expand_qid,
                                      "added_triples": len(added)})

        state["bridges"] = find_cross_bridges(state["triples"],
                                              [l["qid"] for l in state["links"]])

    state["hops_log"] = hops_log
    return state
