"""Evaluation metrics (Chapter 3, Section 3.4.2).

* Exact Match (EM)      — primary short-form metric.
* Token-level F1        — robustness to phrasing variants.
* BEM (BERT Exact Match)— E-VQA's official metric is a fine-tuned equivalence
  model (Bulian et al.); to stay inside the no-extra-deps constraint we use a
  locally implemented surrogate: mean-pooled ``bert-base-uncased`` embeddings
  with cosine similarity thresholded at ``BEM_THRESHOLD`` (calibrated on the
  hand-checked cases in tests/selfcheck.py). The surrogate status and
  threshold are recorded in every results file — never presented as the
  official BEM.
* M^3-VQA scoring       — ``answer_evals``-compatible: a question is correct
  iff every predicted answer slot matches the accepted variants of the
  corresponding gold slot (official run_eval.py semantics).
"""

from __future__ import annotations

import re
import string
from typing import Dict, List, Optional, Any, Sequence

import numpy as np

from me2_config import BEM_THRESHOLD, BERT_BEM_MODEL

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT = str.maketrans("", "", string.punctuation)


def normalize_answer(s: str) -> str:
    """Lowercase, strip punctuation/articles/whitespace (SQuAD-style)."""
    s = str(s).lower()
    s = s.translate(_PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def exact_match(pred: str, golds: Sequence[str]) -> float:
    p = normalize_answer(pred)
    return float(any(p == normalize_answer(g) for g in golds))


def f1_score(pred: str, golds: Sequence[str]) -> float:
    p_tokens = normalize_answer(pred).split()
    best = 0.0
    for g in golds:
        g_tokens = normalize_answer(g).split()
        if not p_tokens or not g_tokens:
            continue
        common = set(p_tokens) & set(g_tokens)
        if not common:
            continue
        precision = len(common) / len(p_tokens)
        recall = len(common) / len(g_tokens)
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


# ---------------------------------------------------------------------------
# BEM surrogate (local, documented)
# ---------------------------------------------------------------------------
_bem_cache: Dict[str, Any] = {}


def _get_bem():
    if "model" in _bem_cache:
        return _bem_cache["model"], _bem_cache["tok"], _bem_cache["torch"]
    import torch
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(BERT_BEM_MODEL)
    model = AutoModel.from_pretrained(BERT_BEM_MODEL).eval()
    if torch.cuda.is_available():
        model = model.cuda()
    _bem_cache.update({"model": model, "tok": tok, "torch": torch})
    return model, tok, torch


def _embed_bert(texts: List[str]) -> np.ndarray:
    model, tok, torch = _get_bem()
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), 32):
            batch = texts[i:i + 32]
            enc = tok(batch, padding=True, truncation=True, max_length=64,
                      return_tensors="pt").to(model.device)
            h = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (h * mask).sum(1) / mask.sum(1).clamp_min(1e-9)
            pooled = pooled / pooled.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            out.append(pooled.float().cpu().numpy())
    return np.concatenate(out, axis=0)


def bem_score(pred: str, golds: Sequence[str], threshold: float = BEM_THRESHOLD) -> float:
    """1.0 if cosine(pred, any gold) >= threshold, else 0.0."""
    texts = [pred] + list(golds)
    vecs = _embed_bert(texts)
    sims = vecs[1:] @ vecs[0]
    return float((sims >= threshold).any())


# ---------------------------------------------------------------------------
# M^3-VQA official-style scoring
# ---------------------------------------------------------------------------
def m3vqa_example_correct(predicted: List[str], answer_evals: List[List[str]]) -> float:
    """Official semantics: every answer slot must match its accepted variants.

    predicted: list of answer strings produced by the model (one per slot).
    answer_evals: list of accepted-variant lists, one per gold slot.
    Score 1.0 iff len matches and every slot matches (case-insensitive,
    punctuation-tolerant via normalize_answer).
    """
    if not answer_evals:
        return 0.0
    if len(predicted) != len(answer_evals):
        return 0.0
    for p, accepted in zip(predicted, answer_evals):
        if not exact_match(p, accepted):
            return 0.0
    return 1.0


# ---------------------------------------------------------------------------
# aggregation + stratification
# ---------------------------------------------------------------------------
def aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate scored rows into overall + stratified metrics."""
    n = len(rows)
    if not n:
        return {"n": 0}
    out: Dict[str, Any] = {
        "n": n,
        "em": sum(r["em"] for r in rows) / n,
        "f1": sum(r["f1"] for r in rows) / n,
    }
    if all("bem" in r for r in rows):
        out["bem"] = sum(r["bem"] for r in rows) / n

    # stratify by hop depth and entity count when present
    for field in ("question_hop", "entity_num"):
        buckets: Dict[str, List[float]] = {}
        for r in rows:
            v = r.get(field)
            if v is None:
                continue
            key = "4+" if (isinstance(v, int) and v >= 4) else str(v)
            buckets.setdefault(key, []).append(r["em"])
        if buckets:
            out[f"by_{field}"] = {k: sum(v) / len(v) for k, v in sorted(buckets.items())}
            out[f"by_{field}_n"] = {k: len(v) for k, v in sorted(buckets.items())}
    if all("question_type" in r for r in rows):
        types: Dict[str, List[float]] = {}
        for r in rows:
            types.setdefault(str(r.get("question_type")), []).append(r["em"])
        out["by_question_type"] = {k: sum(v) / len(v) for k, v in sorted(types.items())}
    return out


def score_row(pred_answers: List[str], golds: List[str],
              use_bem: bool = False) -> Dict[str, float]:
    """Score one example (multi-answer lists scored slot-aligned for EM/F1)."""
    joined_pred = "; ".join(pred_answers)
    joined_gold = "; ".join(golds)
    row = {
        "em": exact_match(joined_pred, [joined_gold]),
        "f1": f1_score(joined_pred, [joined_gold]),
    }
    if use_bem:
        row["bem"] = bem_score(joined_pred, [joined_gold])
    return row
