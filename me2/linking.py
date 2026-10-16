"""S1: MLLM-driven multi-entity linking (Chapter 3, online step 1).

Zero-shot NER on (image, question) -> named entity mentions; for each mention,
a multimodal embedding of the cropped visual region is queried against the O5
FAISS index (entities only); Qwen3-VL then disambiguates among the candidates
and emits the linked set {(E_i, QID_i)}.

Output dict (also logged into the per-question trace):
  mentions: [str]                       — extracted entity names
  links:    [{"mention","qid","label","score"}] — final linked entities
  mode:     "fallback_crop" | "full_image"     — crop grounding provenance

The MLLM is the NER (not a closed-vocabulary detector), per the chapter:
"the system utilizes the MLLM (acting as a zero-shot Named Entity Recognizer)
to analyze the input image and question and directly extract specific named
entities (e.g., 'Eiffel Tower')."
"""

from __future__ import annotations

import io
import json
from typing import Dict, List, Optional, Any, Tuple

from graph_store import search_title_unique

from me2_config import LINK_TOPK_FAISS, LINK_MAX_ENTITIES, LINK_LLM_TEMPERATURE

NER_PROMPT = """Analyze the image and the question together. List every specific named
entity (landmark, person, brand, animal species, artwork, place) that the question is
about and that is visible or unambiguously referenced in the image. Maximum {max_n}.

Question: {question}

Return STRICT JSON: {{"entities": ["name1", "name2"]}}"""

DISAMBIG_PROMPT = """Entity mention: "{mention}"
Question: {question}

Candidate knowledge-base entities (Wikidata), each with a description:
{cands}

Which candidate is the correct grounding for this mention, given the visual context?
Return STRICT JSON: {{"qid": "<QID or null>", "confidence": 0.0}}
Pick null if no candidate is plausible."""


def _crop_image(pil_image, box_xyxy: List[float]):
    try:
        x0, y0, x1, y1 = [max(0.0, float(v)) for v in box_xyxy]
        W, H = pil_image.size
        x0, y0 = min(x0, W - 1), min(y0, H - 1)
        x1, y1 = max(x1, x0 + 1), max(y1, y0 + 1)
        return pil_image.crop((int(x0), int(y0), int(x1), int(y1)))
    except Exception:
        return pil_image


def extract_mentions(eng, question: str, image, max_entities: int) -> List[str]:
    """MLLM zero-shot NER over (image, question)."""
    resp = eng.chat_json(
        NER_PROMPT.format(max_n=max_entities, question=question),
        images=[image], max_new_tokens=128, temperature=LINK_LLM_TEMPERATURE,
    )
    ents = resp.get("entities") or []
    return [str(e).strip() for e in ents if str(e).strip()][:max_entities]


def faiss_candidates(index, keys: List[str], embedder, pil_image,
                     graph_conn, topk: int) -> List[Tuple[str, float]]:
    """Embed the visual crop -> candidate entity QIDs via exact FAISS search.

    Crop-index rows (``entities::<qid>::img::<n>``) are normalized back to
    their bare QID and deduplicated (audit N1), so an image query matched
    against crop vectors still yields valid, unique entities.
    """
    from embedder import search, parse_entity_hits
    vec = embedder.embed_query_image(pil_image)
    hits = search(index, keys, vec, topk=topk, kind_filter="entities::")
    return parse_entity_hits(hits)[:topk]


def link_entities(eng, question: str, image, index, keys: List[str], embedder,
                  graph_conn, max_entities: Optional[int] = None,
                  cap_one: bool = False) -> Dict[str, Any]:
    """Full S1: NER -> per-mention candidates -> MLLM disambiguation."""
    from me2_config import LINK_ABLATION_CAP_ONE
    cap = 1 if (cap_one or LINK_ABLATION_CAP_ONE) else (max_entities or LINK_MAX_ENTITIES)
    trace: Dict[str, Any] = {"mode": "full_image", "mentions": [], "links": []}

    mentions = extract_mentions(eng, question, image, cap)
    trace["mentions"] = mentions
    if not mentions:
        return trace

    for mention in mentions:
        # visual grounding: try MLLM crop, fall back to full-image embedding
        crop = image
        mode = "full_image"
        try:
            gresp = eng.chat_json(
                'Locate "' + mention + '" in the image. Return STRICT JSON '
                '{"box_2d": [ymin, xmin, ymax, xmax]} with relative 0-1000 coordinates.',
                images=[image], max_new_tokens=64,
            )
            box = gresp.get("box_2d")
            if box and len(box) == 4:
                H, W = image.size[1], image.size[0]
                y0, x0, y1, x1 = [float(v) for v in box]
                crop = _crop_image(image, [x0 / 1000 * W, y0 / 1000 * H,
                                           x1 / 1000 * W, y1 / 1000 * H])
                mode = "crop"
        except Exception:
            crop = image
        trace.setdefault("crop_modes", []).append(mode)

        cands = faiss_candidates(index, keys, embedder, crop, graph_conn, LINK_TOPK_FAISS)
        if not cands:
            continue
        from graph_store import get_entity
        cand_txt_parts = []
        for qid, score in cands:
            ent = get_entity(graph_conn, qid) or {}
            cand_txt_parts.append(
                f"- {qid} | {ent.get('label') or qid} | {(ent.get('descr') or '')[:160]}"
            )
        cand_txt = "\n".join(cand_txt_parts)
        resp = eng.chat_json(
            DISAMBIG_PROMPT.format(mention=mention, question=question, cands=cand_txt),
            images=[image], max_new_tokens=64,
        )
        qid = resp.get("qid")
        link_mode = "llm"
        if isinstance(qid, str) and qid.strip().upper().startswith("Q"):
            qid = qid.strip().upper()
        else:
            # deterministic title fallback (audit #2): the O3 join is keyed on
            # the normalized surface form, so an exact mention match is a
            # valid disambiguation signal when the MLLM declines to pick.
            qid = search_title_unique(graph_conn, mention) or qid
            link_mode = "title_fallback" if qid else "none"
        if qid and isinstance(qid, str) and qid.startswith("Q"):
            ent = get_entity(graph_conn, qid) or {}
            trace.setdefault("link_modes", []).append(link_mode)
            trace["links"].append({
                "mention": mention, "qid": qid,
                "label": ent.get("label") or qid, "score": float(resp.get("confidence", 0.0)),
            })
        if len(trace["links"]) >= cap:
            break
    return trace
