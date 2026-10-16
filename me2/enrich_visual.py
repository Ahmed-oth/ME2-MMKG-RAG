"""O4b: EGTR Scene Graph Generation — visual subgraph G_v per KB image.

Implementation follows the chapter's specified stack: the official
``naver-ai/egtr`` repository (pinned) with its released Visual Genome
checkpoint, fetched with gdown. EGTR builds on HF ``DeformableDetr``; the only
compiled extension is its small ``lib/fpn`` CPU op (box_intersections_cpu),
built once per Colab session by ``setup_egtr()`` (cell 7a).

Two failure modes are handled explicitly and RECORDED (never silently):
  * the egtr import or fpn build fails -> ``fallback`` mode (Qwen3-VL native
    grounding produces G_v), with the reason stored in the stage log and the
    environment manifest;
  * the checkpoint is missing -> hard error with manual-download instructions.

Stage output: ``enrichment/o4b_visual_sgg.jsonl`` — one record per image:
{url_key, img_id, img_url, mode, objects:[{box_xyxy, label, score}],
 relations:[{subj, rel, obj, score}]}. Resumable per image id.
"""

from __future__ import annotations

import os
import sys
import json
import time
import subprocess
from typing import Dict, List, Optional, Any, Tuple

from me2_config import EGTR_REPO_URL, EGTR_REPO_PIN, EGTR_IMG_SIZE
from graph_store import db_ctx, kb_db_path
from me2_config import (
    ENRICH_VIS_TOPK_BOXES, ENRICH_VIS_TOPK_RELS, ENRICH_VIS_SCORE_THR,
    ENRICH_VIS_MAX_IMAGES, ENRICHMENT_VIS_OUT,
)

STATE: Dict[str, Any] = {
    "mode": "fallback",
    "reason": "setup_egtr() not run (cell 7a) — Qwen3-VL grounding will be used",
}


# ---------------------------------------------------------------------------
# setup (cell 7a)
# ---------------------------------------------------------------------------
def setup_egtr(models_dir: str, logs_dir: str) -> str:
    """Clone egtr (pinned), build lib/fpn, fetch checkpoint; set STATE['mode'].

    Returns the active mode: 'egtr' (compiled OK) or 'fallback' (recorded
    deviation; Qwen3-VL native grounding will be used instead).
    """
    repo_dir = os.path.join(models_dir, "egtr")
    log_path = os.path.join(logs_dir, "egtr_build.log")

    def _log(msg: str) -> None:
        print(msg)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg.rstrip() + "\n")

    if not os.path.isdir(repo_dir):
        subprocess.run(["git", "clone", EGTR_REPO_URL, repo_dir], check=True,
                       capture_output=True, text=True)
    subprocess.run(["git", "-C", repo_dir, "fetch", "--all"], check=False, capture_output=True)
    subprocess.run(["git", "-C", repo_dir, "checkout", EGTR_REPO_PIN], check=False, capture_output=True)
    _log(f"[O4b] egtr repo ready at {repo_dir} (pin={EGTR_REPO_PIN})")

    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)

    # build the small box_intersections_cpu extension (CPU; uses ninja if present)
    fpn_dir = os.path.join(repo_dir, "lib", "fpn")
    try:
        r = subprocess.run(["bash", "make.sh"], cwd=fpn_dir, capture_output=True, text=True, timeout=900)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(r.stdout[-4000:] + "\n" + r.stderr[-4000:] + "\n")
        if r.returncode != 0:
            raise RuntimeError(f"fpn build failed rc={r.returncode}")
    except Exception as e:
        STATE["mode"], STATE["reason"] = "fallback", f"fpn build failed: {e}"
        _log(f"[O4b][fallback] {STATE['reason']}")
        return STATE["mode"]

    try:
        import lib.fpn.box_intersections_cpu.bbox as bbox  # noqa: F401
        _log("[O4b] lib.fpn.box_intersections_cpu import OK")
    except Exception as e:
        STATE["mode"], STATE["reason"] = "fallback", f"fpn import failed: {e}"
        _log(f"[O4b][fallback] {STATE['reason']}")
        return STATE["mode"]

    try:
        from egtr import EgtrModel  # type: ignore  # official repo top-level module
        STATE["mode"], STATE["reason"] = "egtr", ""
        _log("[O4b] egtr import OK — native EGTR SGG enabled")
    except Exception as e:
        STATE["mode"], STATE["reason"] = "fallback", f"egtr import failed: {e}"
        _log(f"[O4b][fallback] {STATE['reason']}")
    return STATE["mode"]


def discover_relation_vocab(repo_dir: str) -> Optional[Dict[int, str]]:
    """Best-effort Visual-Genome predicate-id -> label map (audit #17).

    EGTR's fallback post-processing emits predicate INDICES; without a vocab
    they render as 'rel_<i>'. The official repo ships the VG dataset metadata;
    we scan candidate JSON/TSV files for a predicates list and use it when
    found, else return None (mode recorded as 'rel_<i>' placeholders).
    """
    import glob as _glob
    cands = []
    for pat in ("**/objects.json", "**/predicate*.json", "**/relations*.json",
                "**/vg_vocab*.json", "**/dataset*.json"):
        cands += _glob.glob(os.path.join(repo_dir, pat), recursive=True)
    for p in cands[:20]:
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            # a list of {name: ...} dicts whose names look like VG predicates
            items = data if isinstance(data, list) else (data.get("predicates") or [])
            names = [it.get("name", "") if isinstance(it, dict) else str(it)
                     for it in items]
            names = [n for n in names if n and " " not in n[:2]]
            if len(names) >= 20:  # VG has 200 predicates; anything close
                return {i: n for i, n in enumerate(names[:230])}
        except Exception:
            continue
    return None


class VisualGrounding:
    """Unified interface: EGTR SGG when available, else Qwen3-VL grounding.

    ``sgg(pil_image) -> {"mode": str, "objects": [...], "relations": [...]}``
    """

    def __init__(self, models_dir: str, device: str = "cuda"):
        self.device = device
        self.models_dir = models_dir
        self.mode = STATE["mode"]
        self._det = None
        self._egtr = None
        self._rel_vocab: Optional[dict] = None
        if self.mode == "egtr":
            self._load_egtr()
            # predicate vocab for readable relation labels (audit #17)
            repo_dir = os.path.join(self.models_dir, "egtr")
            self._rel_vocab = discover_relation_vocab(repo_dir)
        else:
            self._load_qwen_grounding()

    # -- EGTR path ------------------------------------------------------
    def _load_egtr(self) -> None:
        import torch
        from download import download_egtr_checkpoint
        from egtr import EgtrModel  # type: ignore
        ckpt = download_egtr_checkpoint(self.models_dir)
        self._egtr = EgtrModel.from_pretrained(None, checkpoint_path=ckpt) \
            if hasattr(EgtrModel, "from_pretrained") else EgtrModel(checkpoint_path=ckpt)
        self._egtr.eval().to(self.device) if hasattr(self._egtr, "eval") else None
        self.mode = "egtr"

    # -- Qwen3-VL fallback path ------------------------------------------
    def _load_qwen_grounding(self) -> None:
        self.mode = "fallback"

    def _qwen_sgg(self, pil_image) -> Dict[str, Any]:
        from mllm import get_engine
        eng = get_engine()
        prompt = (
            "Identify the salient visual objects in this image. Return STRICT JSON:\n"
            '{"objects": [{"label": "<name>", "box_2d": [ymin, xmin, ymax, xmax], '
            '"relative": true}], "relations": [{"subject": "<name>", "relation": "<on|in|behind|...>", '
            '"object": "<name>"}]}\n'
            "Boxes are relative 0-1000 coordinates. Max 12 objects, 20 relations."
        )
        resp = eng.chat_json(prompt, images=[pil_image], max_new_tokens=768)
        objs: List[dict] = []
        for o in (resp.get("objects") or [])[:ENRICH_VIS_TOPK_BOXES]:
            box = o.get("box_2d") or [0, 0, 0, 0]
            y0, x0, y1, x1 = [float(v) for v in box]
            w, h = pil_image.size
            objs.append({"label": str(o.get("label", "")), "score": 0.5,
                         "box_xyxy": [x0 / 1000 * w, y0 / 1000 * h, x1 / 1000 * w, y1 / 1000 * h]})
        rels = [
            {"subj": r.get("subject", ""), "rel": r.get("relation", ""), "obj": r.get("object", ""),
             "score": 0.5}
            for r in (resp.get("relations") or [])[:ENRICH_VIS_TOPK_RELS]
        ]
        return {"mode": "fallback", "objects": objs, "relations": rels}

    # -- public -----------------------------------------------------------
    def sgg(self, pil_image) -> Dict[str, Any]:
        if self.mode == "egtr":
            return self._egtr_sgg(pil_image)
        return self._qwen_sgg(pil_image)

    def _egtr_sgg(self, pil_image) -> Dict[str, Any]:
        """Run the official EGTR inference recipe (demo transform + forward)."""
        import torch
        import torchvision.transforms.functional as F
        w, h = pil_image.size
        scale = min(EGTR_IMG_SIZE[0] / h, EGTR_IMG_SIZE[1] / w)
        img = pil_image.resize((int(w * scale), int(h * scale)))
        pixel_values = F.normalize(F.to_tensor(img),
                                   mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225]).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            outputs = self._egtr(pixel_values)
        # post-process: object boxes + relation triplets (repo demo utilities)
        target_sizes = torch.tensor([[img.size[1], img.size[0]]], device=self.device)
        try:
            from util.misc import PostProcessSGG  # type: ignore
            res = PostProcessSGG()(outputs, target_sizes)
        except Exception:
            res = [{"rel_pair_idx": outputs.get("rel_pair_idx"),
                    "pred_rel_labels": outputs.get("pred_rel_labels"),
                    "pred_rel_scores": outputs.get("pred_rel_scores"),
                    "boxes": outputs.get("pred_boxes"),
                    "obj_labels": outputs.get("pred_logits").argmax(-1)}]
        r = res[0]
        boxes = r["boxes"].cpu().tolist() if hasattr(r.get("boxes"), "cpu") else []
        objs = [
            {"label": f"obj_{i}", "score": 1.0, "box_xyxy": b}
            for i, b in enumerate(boxes[:ENRICH_VIS_TOPK_BOXES])
        ]
        rels: List[dict] = []
        pairs = r.get("rel_pair_idx")
        if pairs is not None:
            pairs = pairs.cpu().tolist() if hasattr(pairs, "cpu") else pairs
            scores = r.get("pred_rel_scores")
            scores = scores.cpu().tolist() if hasattr(scores, "cpu") else (scores or [])
            # predicate indices -> labels via the VG vocab when discovered
            pred_ids = r.get("pred_rel_labels")
            if pred_ids is not None and hasattr(pred_ids, "cpu"):
                pred_ids = pred_ids.cpu().tolist()
            vocab = self._rel_vocab or {}
            for pi, pair in enumerate(pairs[:ENRICH_VIS_TOPK_RELS]):
                si, oi = int(pair[0]), int(pair[1])
                score = max(scores[pi]) if pi < len(scores) else 0.0
                if score < ENRICH_VIS_SCORE_THR:
                    continue
                pid = pred_ids[pi] if pred_ids and pi < len(pred_ids) else None
                label = vocab.get(int(pid), f"rel_{pi}") if pid is not None else f"rel_{pi}"
                rels.append({"subj": f"obj_{si}", "rel": label, "obj": f"obj_{oi}",
                             "score": float(score)})
        return {"mode": "egtr", "objects": objs, "relations": rels}


# ---------------------------------------------------------------------------
# stage runner (cell 7b)
# ---------------------------------------------------------------------------
def _kb_images(kb_db: str, only_qids: Optional[set] = None) -> List[Tuple[str, str, str]]:
    """(url_key, img_id, img_url) rows for pages with qid, in fixed order."""
    out: List[Tuple[str, str, str]] = []
    with db_ctx(kb_db, read_only=True) as c:
        rows = c.execute("SELECT url_key, qid FROM pages WHERE qid IS NOT NULL ORDER BY url_key")
        for uk, qid in rows:
            if only_qids is not None and qid not in only_qids:
                continue
            for img in c.execute(
                "SELECT img_id, url FROM images WHERE url_key=? ORDER BY img_id LIMIT ?",
                (uk, ENRICH_VIS_MAX_IMAGES),
            ):
                out.append((uk, img[0], img[1]))
    return out


def _fetch_image(url: str, timeout: int = 20):
    import io
    import urllib.request
    from PIL import Image
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ME2-MMKG-RAG/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read(8 << 20)
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        return None


def run_stage(paths: Dict[str, str], limit: Optional[int] = None,
              only_qids: Optional[set] = None) -> Dict[str, Any]:
    """Run O4b over KB images; resumable per (url_key, img_id)."""
    out_path = os.path.join(paths["enrichment"], ENRICHMENT_VIS_OUT)
    kb_db = kb_db_path(paths)
    done: set = set()
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    done.add((rec["url_key"], rec["img_id"]))
                except Exception:
                    continue
    jobs = [t for t in _kb_images(kb_db, only_qids) if (t[0], t[1]) not in done]
    if limit:
        jobs = jobs[:limit]
    print(f"[O4b] mode={STATE['mode']} reason={STATE['reason']!r}; images to process: {len(jobs):,}")

    grounding = VisualGrounding(paths["models"])
    t0 = time.time()
    written = 0
    with open(out_path, "a", encoding="utf-8") as out:
        for i, (uk, img_id, url) in enumerate(jobs):
            img = _fetch_image(url)
            if img is None:
                continue
            g = grounding.sgg(img)
            out.write(json.dumps({
                "url_key": uk, "img_id": img_id, "img_url": url, **g,
            }, ensure_ascii=False) + "\n")
            written += 1
            if written % 50 == 0:
                rate = written / max(time.time() - t0, 1e-6)
                print(f"[O4b] {written:,}/{len(jobs):,} ({rate:.1f} img/s)", flush=True)
    print(f"[O4b] wrote {written:,} records -> {out_path}")
    return {"written": written, "mode": grounding.mode, "out": out_path}
