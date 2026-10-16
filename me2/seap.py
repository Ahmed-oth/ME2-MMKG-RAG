"""S4: Structured Entity-Attribute Prompting (SEAP) — online step 4.

Serializes the retrieved facts into an Entity x Attribute matrix. Cell priority
chain (per the chapter): existing STRUCTURAL triples first (high fidelity),
then values extracted by the MLLM from the retrieved text chunks. Ablation A3
(``seap_mode='flat'``) renders the same facts as a flat triple list instead,
which is the degradation studied in Table 3.5.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Any, Tuple

from graph_store import qid_label
from me2_config import SEAP_MODE, SEAP_MAX_CELLS, SEAP_MAX_CELL_CHARS
from subgraph import load_relation_labels, humanize_relation


def _cell(v: str) -> str:
    v = " ".join(str(v).split())
    v = v[:SEAP_MAX_CELL_CHARS]
    # audit #20: lone surrogates (e.g. from surrogateescape-decoded input)
    # would crash json.dump later — drop them on the codepoint boundary.
    try:
        v.encode("utf-8")
    except UnicodeEncodeError:
        v = v.encode("utf-8", "ignore").decode("utf-8")
    return v


def build_matrix(g_conn, state: Dict[str, Any], eng=None,
                 mode: str = SEAP_MODE, max_cells: int = SEAP_MAX_CELLS) -> Dict[str, Any]:
    """Assemble the Entity x Attribute matrix from the active knowledge state.

    Returns {"entities": [qid...], "attributes": [attr...], "cells": {qid: {attr: val}},
             "bridges": [...], "mode": mode}. Structural triples fill cells first;
    MLLM extraction from section chunks (if an engine is supplied) fills the rest.
    """
    links = state["links"]
    triples = state["triples"]
    sections = state["sections"]

    entity_qids: List[str] = []
    for l in links:
        if l["qid"] not in entity_qids:
            entity_qids.append(l["qid"])
    attrs: List[str] = []
    cells: Dict[str, Dict[str, str]] = {q: {} for q in entity_qids}

    # ---- priority 1: structural triples --------------------------------
    rel_labels = load_relation_labels(g_conn)
    qidset = set(entity_qids)
    for t in triples:
        h, r, tl = t["head"], t["relation"], t["tail"]
        r_h = humanize_relation(r, rel_labels)
        if h in qidset and len(attrs) <= max_cells:
            val = f"{tl} ({qid_label(g_conn, tl)})" if tl.startswith("Q") else tl
            cell = _cell(val)
            if cell:
                if r_h not in attrs:
                    attrs.append(r_h)
                cells[h][r_h] = cells[h].get(r_h) or cell
        elif tl in qidset and len(attrs) <= max_cells:
            val = f"{h} ({qid_label(g_conn, h)})" if h.startswith("Q") else h
            cell = _cell(f"{r_h}: {val}")
            if cell:
                attr = f"incoming_{r_h}"
                if attr not in attrs:
                    attrs.append(attr)
                cells[tl][attr] = cells[tl].get(attr) or cell

    # ---- priority 2: MLLM extraction from section chunks ----------------
    # Fact-level priority chain (audit #5): an extracted fact is added only if
    # NO existing cell for this entity carries the same value (or vice versa),
    # so paraphrased attribute names cannot duplicate structural facts.
    if eng is not None and sections:
        for qid, sec in _sections_by_entity(state):
            prompt = (
                f"Entity {qid} ({qid_label(g_conn, qid)}). From the passage below, extract "
                "at most 5 attribute:value facts relevant to answering questions about "
                "this entity. Return STRICT JSON: {\"facts\": [{\"attribute\": \"...\", \"value\": \"...\"}]}\n\n"
                f"PASSAGE: {sec['text'][:900]}"
            )
            resp = eng.chat_json(prompt, images=None, max_new_tokens=224)
            existing_vals = {" ".join(str(v).split()).lower()
                             for v in cells[qid].values()}
            for f in (resp.get("facts") or [])[:5]:
                attr = str(f.get("attribute", "")).strip().lower().replace(" ", "_")[:40]
                val = _cell(f.get("value", ""))
                if not attr or not val:
                    continue
                if val.lower() in existing_vals:
                    continue  # already represented by a structural cell
                if any(val.lower() in v for v in existing_vals):
                    continue  # substring of an existing cell: redundant
                if attr not in attrs:
                    attrs.append(attr)
                cells[qid][attr] = val
                existing_vals.add(val.lower())

    # ---- trim to cap -----------------------------------------------------
    attrs = attrs[:24]
    for q in cells:
        cells[q] = dict(list(cells[q].items())[:max_cells // max(1, len(cells))])

    return {"entities": entity_qids, "attributes": attrs, "cells": cells,
            "bridges": state.get("bridges", []), "mode": mode}


def _sections_by_entity(state: Dict[str, Any]) -> List[Tuple[str, dict]]:
    """Pair each linked entity with its best section chunk for S4 extraction.

    S2 stamps ``entity`` provenance on every section hit, so the pairing is
    exact; entities without a chunk are skipped.
    """
    pairs: List[Tuple[str, dict]] = []
    by_entity: Dict[str, List[dict]] = {}
    for s in state["sections"]:
        qid = s.get("entity")
        if qid:
            by_entity.setdefault(qid, []).append(s)
    for qid, secs in by_entity.items():
        if secs:
            pairs.append((qid, sorted(secs, key=lambda x: -x.get("score", 0.0))[0]))
    return pairs


def render(seap: Dict[str, Any], labels: Dict[str, str]) -> str:
    """Render the matrix (or flat list) for the prompt (S5 context)."""
    if seap["mode"] == "flat":
        lines = ["RETRIEVED FACTS (flat list):"]
        for q in seap["entities"]:
            for attr, val in seap["cells"].get(q, {}).items():
                lines.append(f"- {labels.get(q, q)} {attr} {val}")
        return "\n".join(lines)

    header = ["Entity"] + seap["attributes"]
    lines = ["RETRIEVED KNOWLEDGE (Entity x Attribute matrix):", "| " + " | ".join(header) + " |"]
    lines.append("|" + "---|" * len(header))
    for q in seap["entities"]:
        row = [labels.get(q, q)] + [seap["cells"].get(q, {}).get(a, "-") for a in seap["attributes"]]
        lines.append("| " + " | ".join(row) + " |")
    if seap["bridges"]:
        lines.append("")
        lines.append("CROSS-ENTITY BRIDGES (latent relations between the question's entities):")
        for b in seap["bridges"][:8]:
            lines.append(f"- {labels.get(b['head'], b['head'])} -[{b['relation']}]-> "
                         f"{labels.get(b['tail'], b['tail'])}")
    return "\n".join(lines)
