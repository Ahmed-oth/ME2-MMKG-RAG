"""Evaluation orchestrator: runs S1..S5 per question, writes predictions JSONL
(M^3-VQA official format), per-question traces, and aggregate metrics.

Runners:
  * ``run_m3vqa``     — primary benchmark (hop/entity stratification, official scoring)
  * ``run_evqa``      — legacy single-entity benchmark (EM single-hop / all + BEM)
  * ``run_infoseek``  — legacy info-seeking benchmark (EM overall)

Every run lands in ``runs/<tag>/`` on Drive:
  predictions.jsonl   — official-format predictions (M3-VQA run_eval compatible)
  traces.jsonl        — per-question S1..S5 audit trail
  metrics.json        — aggregate metrics (overall + stratified)
  run_config.json     — config snapshot + ablation flags for this run

Resumable: questions already present in predictions.jsonl are skipped, so a
full-benchmark pass can span multiple Colab sessions. Deterministic order:
questions are processed in fixed dataset order (no shuffling anywhere).
"""

from __future__ import annotations

import os
import json
import time
import datetime
from typing import Dict, List, Optional, Any, Iterator

from graph_store import db_ctx, graph_db_path, kb_db_path, pages_for_qid
from embedder import JinaEmbedder, load_index
from mllm import get_engine
from linking import link_entities
from subgraph import retrieve_with_conns
from htrr import run_htrr
from seap import build_matrix, render
from generate import generate_answer, short_answer_for_scoring
from metrics import m3vqa_example_correct, score_row, aggregate
import me2_config as cfg


# ---------------------------------------------------------------------------
# run directory management
# ---------------------------------------------------------------------------
def make_run_dir(paths: Dict[str, str], tag: str) -> str:
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(paths["runs"], f"{tag}_{ts}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def _append_jsonl(path: str, obj: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _done_ids(pred_path: str) -> set:
    done = set()
    if os.path.exists(pred_path):
        with open(pred_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["data_id"])
                except Exception:
                    continue
    return done


# ---------------------------------------------------------------------------
# shared context (models + stores loaded once per session)
# ---------------------------------------------------------------------------
def load_reference_images(kb_conn, linked_qids: List[str],
                          per_entity: int, max_images: int,
                          timeout: int) -> List[Any]:
    """Fetch KB reference images for the linked entities (audit #1).

    Report S5 grounds generation with "reference images of the involved
    entities". Deterministic order (QID, then img_id); failures are non-fatal.
    Returns up to ``max_images`` PIL images.
    """
    from me2_config import S5_REF_IMAGES_PER_ENTITY, S5_MAX_REF_IMAGES, S5_IMAGE_TIMEOUT_S
    from kb_loader import images_for_page
    from enrich_visual import _fetch_image
    per_entity = per_entity or S5_REF_IMAGES_PER_ENTITY
    max_images = max_images or S5_MAX_REF_IMAGES
    timeout = timeout or S5_IMAGE_TIMEOUT_S
    urls: List[str] = []
    seen_page = set()
    for qid in linked_qids:
        n = 0
        for page in pages_for_qid(kb_conn, qid):
            if page in seen_page:
                continue
            seen_page.add(page)
            for img in images_for_page(kb_conn, page):
                if img.get("url"):
                    urls.append(img["url"])
                    n += 1
                    if n >= per_entity:
                        break
            if n >= per_entity:
                break
    out: List[Any] = []
    for url in urls[:max_images]:
        img = _fetch_image(url, timeout=timeout)
        if img is not None:
            out.append(img)
    return out


class EvalContext:
    """Holds the MLLM, embedder, FAISS index, and DB connections."""

    def __init__(self, paths: Dict[str, str], cfg_overrides: Optional[dict] = None):
        self.paths = paths
        self.cfg_overrides = cfg_overrides or {}
        print("[eval] loading MLLM (Qwen3-VL) ...")
        self.eng = get_engine()
        print("[eval] loading embedder (Jina CLIP v2) ...")
        self.embedder = JinaEmbedder()
        print("[eval] loading FAISS index ...")
        self.index, self.keys = load_index(paths["faiss"])
        self.g_db = graph_db_path(paths)
        self.kb_db = kb_db_path(paths)

    # context managers are opened per-question batch (SQLite connections are
    # cheap; this keeps every question's IO isolated and crash-safe)
    def answer_question(self, question: str, image, use_sections: bool = True,
                        with_reference_images: bool = True) -> Dict[str, Any]:
        """The full S1..S5 chain for one (question, image); returns trace + answer."""
        import me2_config as cfg
        t0 = time.time()
        trace: Dict[str, Any] = {"config": self.cfg_overrides}

        with db_ctx(self.g_db, read_only=True) as g_conn, \
             db_ctx(self.kb_db, read_only=True) as kb_conn:

            # S1: multi-entity linking
            links = link_entities(self.eng, question, image, self.index, self.keys,
                                  self.embedder, g_conn,
                                  cap_one=self.cfg_overrides.get("link_cap_one", False))
            trace["s1_linking"] = links

            # S2: per-entity subgraphs + cross-entity merging
            qvec = self.embedder.embed_texts([question])[0]
            state = retrieve_with_conns(g_conn, kb_conn, question, qvec, links["links"],
                                        self.index, self.keys, cfg=self.cfg_overrides,
                                        use_sections=use_sections)
            state["expanded"] = []
            trace["s2_subgraph"] = {
                "n_triples": len(state["triples"]),
                "n_sections": len(state["sections"]),
                "bridges": state["bridges"],
                "merged": state["merged"],
            }

            # S3: HTRR iterative expansion
            state = run_htrr(self.eng, g_conn, kb_conn, question, qvec, self.index,
                             self.keys, state, cfg=self.cfg_overrides)
            trace["s3_htrr"] = state.get("hops_log", [])
            trace["s3_expanded"] = state.get("expanded", [])

            # S4: SEAP matrix
            seap = build_matrix(g_conn, state, eng=self.eng,
                                mode=self.cfg_overrides.get("seap_mode", cfg.SEAP_MODE))
            from graph_store import labels_for
            labels = labels_for(g_conn, seap["entities"] +
                                [b["head"] for b in state["bridges"]] +
                                [b["tail"] for b in state["bridges"]])
            seap_text = render(seap, labels)
            trace["s4_seap"] = {"entities": seap["entities"], "attributes": seap["attributes"],
                                "n_cells": sum(len(c) for c in seap["cells"].values()),
                                "mode": seap["mode"]}

            # S5: grounded generation — with reference images of the linked
            # entities (report Section 3.3.2), fetched from the KB manifest
            ref_images: List = []
            if with_reference_images:
                try:
                    ref_images = load_reference_images(
                        kb_conn, [l["qid"] for l in state["links"]],
                        per_entity=cfg.S5_REF_IMAGES_PER_ENTITY,
                        max_images=cfg.S5_MAX_REF_IMAGES,
                        timeout=cfg.S5_IMAGE_TIMEOUT_S,
                    )
                except Exception as e:
                    trace["s5_ref_images_error"] = str(e)[:200]
            trace["s5_ref_images"] = len(ref_images)
            gen = generate_answer(self.eng, question, image, seap, seap_text,
                                  state["sections"], ref_images)
            trace["s5_answer"] = {"answer": gen["answer"], "evidence_line": gen["evidence_line"]}
            trace["latency_s"] = round(time.time() - t0, 2)

        return {"trace": trace, "answer": gen["answer"],
                "short_answer": short_answer_for_scoring(gen["answer"])}


# ---------------------------------------------------------------------------
# benchmark runners
# ---------------------------------------------------------------------------
def run_m3vqa(paths: Dict[str, str], parquet_paths: List[str], limit: int = 0,
              tag: str = "m3vqa", image_root: str = "",
              use_sections: bool = True,
              cfg_overrides: Optional[dict] = None) -> Dict[str, Any]:
    """Primary benchmark. ``parquet_paths`` = M3-VQA parquet shards."""
    from kb_loader import read_m3vqa_rows

    run_dir = make_run_dir(paths, tag)
    pred_path = os.path.join(run_dir, "predictions.jsonl")
    trace_path = os.path.join(run_dir, "traces.jsonl")
    done = _done_ids(pred_path)
    ctx = EvalContext(paths, cfg_overrides=cfg_overrides)
    write_run_config(paths, run_dir, {"overrides": cfg_overrides or {},
                                      "limit": limit, "use_sections": use_sections})

    n = em_sum = 0
    partial_sum = 0.0
    n_missing = 0  # questions skipped because the image file was absent (N5)
    rows: List[Dict[str, Any]] = []
    t0 = time.time()
    for i, q in enumerate(read_m3vqa_rows(parquet_paths, limit=limit)):
        if q["data_id"] in done:
            continue
        image = _load_image(os.path.join(image_root, str(q.get("image_id", ""))))
        if image is None:
            n_missing += 1
            print(f"[eval][warn] missing image for {q['data_id']}; skipping")
            continue
        out = ctx.answer_question(q["question"], image, use_sections=use_sections,
                                  with_reference_images=True)

        predicted = [p.strip() for p in out["short_answer"].split(";") if p.strip()]
        answer_evals = q.get("answer_evals") or []
        correct = m3vqa_example_correct(predicted, answer_evals)
        # partial credit: fraction of slots matched (diagnostic; audit #9)
        partial = 0.0
        if answer_evals and len(answer_evals) == len(predicted):
            from metrics import exact_match as _em
            partial = sum(_em(p, acc) for p, acc in zip(predicted, answer_evals)) / len(answer_evals)
        golds = q.get("answers") or []
        sr = score_row(predicted, golds)

        # official-format prediction record
        _append_jsonl(pred_path, {
            "data_id": q["data_id"],
            "predicted_answers": predicted,
            "answer_evals": answer_evals,
            "question_hop": q.get("question_hop"),
            "entity_num": q.get("entity_num"),
        })
        _append_jsonl(trace_path, {"data_id": q["data_id"], **out["trace"]})

        n += 1
        em_sum += correct
        partial_sum += partial
        qtype = q.get("question_type")
        rows.append({"em": correct, "f1": sr["f1"], "partial_em": partial,
                     "question_hop": q.get("question_hop"),
                     "entity_num": q.get("entity_num"),
                     "question_type": qtype,
                     "reasoning_type": (cfg.M3VQA_QTYPE_MAP or {}).get(str(qtype), str(qtype) if qtype is not None else None)})
        if n % 25 == 0:
            rate = n / max(time.time() - t0, 1e-6)
            print(f"[m3vqa] {n} scored | running EM {100*em_sum/n:.1f}% | {rate:.2f} q/s", flush=True)

    metrics = aggregate(rows)
    metrics["official_em"] = em_sum / max(n, 1)
    metrics["partial_em"] = partial_sum / max(n, 1)
    metrics["m3vqa_eval_split"] = cfg.M3VQA_EVAL_SPLIT
    metrics["qtype_map_applied"] = bool(cfg.M3VQA_QTYPE_MAP)
    metrics["n_missing_images"] = n_missing  # realized-n transparency (audit N5)
    _write_metrics(run_dir, metrics, tag)
    return {"run_dir": run_dir, "metrics": metrics}


def run_evqa(paths: Dict[str, str], csv_path: str, limit: int = 0,
             tag: str = "evqa", image_root: str = "",
             use_sections: bool = True,
             cfg_overrides: Optional[dict] = None) -> Dict[str, Any]:
    """E-VQA val split. EM is reported for single-hop vs all (Table 3.2 layout);
    BEM surrogate computed alongside (documented in metrics.py)."""
    from kb_loader import read_evqa_rows

    run_dir = make_run_dir(paths, tag)
    pred_path = os.path.join(run_dir, "predictions.jsonl")
    trace_path = os.path.join(run_dir, "traces.jsonl")
    done = _done_ids(pred_path)
    ctx = EvalContext(paths, cfg_overrides=cfg_overrides)
    write_run_config(paths, run_dir, {"overrides": cfg_overrides or {},
                                      "limit": limit, "use_sections": use_sections})

    rows: List[Dict[str, Any]] = []
    n = 0
    t0 = time.time()
    for q in read_evqa_rows(csv_path, split=cfg.EVQA_EVAL_SPLIT, limit=limit):
        data_id = f"evqa_{n:07d}"
        n += 1
        if data_id in done:
            continue
        image = _load_image(os.path.join(image_root, f"{q.get('dataset_name','')}_{q.get('dataset_image_ids','')}"))
        if image is None:
            continue
        out = ctx.answer_question(q["question"], image, use_sections=use_sections)
        golds = [a.strip() for a in str(q.get("answer", "")).replace("&&", ";").split(";")]
        predicted = [p.strip() for p in out["short_answer"].split(";") if p.strip()]
        sr = score_row(predicted, golds, use_bem=True)
        # single-hop filter recorded explicitly (audit #10): 'not2' = every
        # official question_type except '2_hop'
        is_single_hop = str(q.get("question_type", "")) != "2_hop"
        rec = {"data_id": data_id, "em": sr["em"], "f1": sr["f1"], "bem": sr["bem"],
               "single_hop": is_single_hop}
        rows.append(rec)
        _append_jsonl(pred_path, {"data_id": data_id, "predicted_answers": predicted,
                                  "golds": golds})
        _append_jsonl(trace_path, {"data_id": data_id, **out["trace"]})
        if n % 25 == 0:
            print(f"[evqa] {n} scored | running EM {100*sum(r['em'] for r in rows)/len(rows):.1f}%", flush=True)

    em_all = sum(r["em"] for r in rows) / max(len(rows), 1)
    em_single = (sum(r["em"] for r in rows if r["single_hop"]) /
                 max(sum(1 for r in rows if r["single_hop"]), 1))
    bem_all = sum(r["bem"] for r in rows) / max(len(rows), 1)
    metrics = {"n": len(rows), "em_single_hop": em_single, "em_all": em_all,
               "bem_surrogate": bem_all, "bem_threshold": cfg.BEM_THRESHOLD,
               "single_hop_filter": cfg.EVQA_SINGLE_HOP_FILTER,
               "n_single_hop": sum(1 for r in rows if r["single_hop"])}
    _write_metrics(run_dir, metrics, tag)
    return {"run_dir": run_dir, "metrics": metrics}


def run_infoseek(paths: Dict[str, str], jsonl_path: str, limit: int = 0,
                 tag: str = "infoseek", image_root: str = "",
                 use_sections: bool = True,
                 cfg_overrides: Optional[dict] = None) -> Dict[str, Any]:
    """InfoSeek val split (Table 3.3 layout)."""
    from kb_loader import read_infoseek_rows

    run_dir = make_run_dir(paths, tag)
    pred_path = os.path.join(run_dir, "predictions.jsonl")
    trace_path = os.path.join(run_dir, "traces.jsonl")
    done = _done_ids(pred_path)
    ctx = EvalContext(paths, cfg_overrides=cfg_overrides)
    write_run_config(paths, run_dir, {"overrides": cfg_overrides or {},
                                      "limit": limit, "use_sections": use_sections})

    rows: List[Dict[str, Any]] = []
    n = 0
    for q in read_infoseek_rows(jsonl_path, limit=limit):
        data_id = q.get("data_id", f"infoseek_{n:07d}")
        n += 1
        if data_id in done:
            continue
        image = _load_image(os.path.join(image_root, f"{q.get('image_id','')}.jpg"))
        if image is None:
            continue
        out = ctx.answer_question(q["question"], image, use_sections=use_sections)
        golds = q.get("answer_eval") or q.get("answer") or []
        if isinstance(golds, str):
            golds = [golds]
        predicted = [p.strip() for p in out["short_answer"].split(";") if p.strip()]
        sr = score_row(predicted, golds)
        # entity-unseen flag (audit #11): the field is expected in the
        # *_withkb files; its exact name is confirmed at first download and
        # rows without it record None (Unseen-E emitted as N/A downstream).
        unseen_e = q.get("entity_seen_in_train")
        rows.append({"em": sr["em"], "f1": sr["f1"], "unseen_e": unseen_e,
                     "data_split": q.get("data_split")})
        _append_jsonl(pred_path, {"data_id": data_id, "predicted_answers": predicted,
                                  "golds": golds, "unseen_e": unseen_e})
        _append_jsonl(trace_path, {"data_id": data_id, **out["trace"]})

    em_all = sum(r["em"] for r in rows) / max(len(rows), 1)
    metrics = {"n": len(rows), "em_all": em_all}
    # Unseen-E when the flag exists in the source rows (withkb files)
    flagged = [r for r in rows if r.get("unseen_e") is not None]
    if flagged:
        metrics["em_by_unseen_e"] = {
            "unseen": sum(r["em"] for r in flagged) / len(flagged),
            "n": len(flagged),
        }
    _write_metrics(run_dir, metrics, tag)
    return {"run_dir": run_dir, "metrics": metrics}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _load_image(path: str):
    from PIL import Image
    try:
        if path and os.path.exists(path):
            return Image.open(path).convert("RGB")
    except Exception:
        pass
    return None


def _write_metrics(run_dir: str, metrics: Dict[str, Any], tag: str) -> None:
    with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    # flat CSV for quick inspection
    import csv
    def _flatten(d, prefix=""):
        for k, v in d.items():
            if isinstance(v, dict):
                yield from _flatten(v, f"{prefix}{k}.")
            else:
                yield f"{prefix}{k}", v
    with open(os.path.join(run_dir, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in _flatten(metrics):
            w.writerow([k, v])
    print(f"[eval] metrics -> {os.path.join(run_dir, 'metrics.json')}")


def write_run_config(paths: Dict[str, str], run_dir: str, extra: Dict[str, Any]) -> None:
    with open(os.path.join(run_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump({"config": cfg.snapshot(), "extra": extra}, f, indent=2, default=str)
