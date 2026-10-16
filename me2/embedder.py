"""O5: dense vector index over enriched entities + KB section chunks.

Model: Jina CLIP v2 (``jinaai/jina-clip-v2``), the chapter's designated
cross-modal alignment engine — it embeds BOTH text and image crops into one
1024-d space, which is what S1 (entity linking) consumes. Embeddings are
L2-normalised and indexed with an exact ``IndexFlatIP``: retrieval is then a
plain deterministic dot-product max (Chapter 1, Eq. dense MIPS), no IVF
approximation is introduced.

Index layout on Drive (``faiss/``):
  jina_desc_ip.faiss        exact inner-product index over all vectors
  jina_desc_ids.json        id map: row -> {"kind": "entity"|"section", "key": ...}

Notebook cell 8 builds the index once; every later session reloads it.
``ensure_index`` rebuilds automatically if the files are missing or stale.
"""

from __future__ import annotations

import os
import json
import time
import numpy as np
from typing import Dict, List, Optional, Tuple, Any

from me2_config import (
    JINA_CLIP_V2_MODEL, JINA_CLIP_V2_REVISION, JINA_EMBED_DIM, JINA_MAX_LEN,
    FAISS_INDEX_NAME, FAISS_IDMAP_NAME, CROP_KEY_PREFIX,
)


# ---------------------------------------------------------------------------
# model wrapper
# ---------------------------------------------------------------------------
class JinaEmbedder:
    """Deterministic wrapper around jina-clip-v2 for text and image crops.

    torch is imported lazily inside __init__ so importing this module never
    requires torch (unit tests, config checks).
    """

    def __init__(self, device: str = "cuda"):
        import torch
        from transformers import AutoModel, AutoProcessor
        self.device = device
        self.torch = torch
        kw = {}
        if JINA_CLIP_V2_REVISION:
            kw["revision"] = JINA_CLIP_V2_REVISION
        self.model = AutoModel.from_pretrained(JINA_CLIP_V2_MODEL, trust_remote_code=True, **kw)
        self.processor = AutoProcessor.from_pretrained(JINA_CLIP_V2_MODEL, trust_remote_code=True, **kw)
        self.model.eval().to(device)

    def embed_texts(self, texts: List[str], batch_size: int = 64,
                    normalize: bool = True) -> np.ndarray:
        """Embed a list of texts -> (n, dim) float32 (L2-normalised)."""
        torch = self.torch
        out = np.zeros((len(texts), JINA_EMBED_DIM), dtype=np.float32)
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                inputs = self.processor(text=batch, return_tensors="pt", padding=True,
                                        truncation=True, max_length=JINA_MAX_LEN).to(self.device)
                feats = self.model.get_text_features(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                )
                feats = feats.float()
                if normalize:
                    feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-9)
                out[i:i + len(batch)] = feats.cpu().numpy().astype(np.float32)
        return out

    def embed_images(self, pil_images: List[Any], batch_size: int = 16,
                     normalize: bool = True) -> np.ndarray:
        torch = self.torch
        out = np.zeros((len(pil_images), JINA_EMBED_DIM), dtype=np.float32)
        with torch.inference_mode():
            for i in range(0, len(pil_images), batch_size):
                batch = pil_images[i:i + batch_size]
                inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
                feats = self.model.get_image_features(
                    pixel_values=inputs["pixel_values"],
                )
                feats = feats.float()
                if normalize:
                    feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-9)
                out[i:i + len(batch)] = feats.cpu().numpy().astype(np.float32)
        return out

    def embed_query_image(self, pil_image) -> np.ndarray:
        return self.embed_images([pil_image])[0]


# ---------------------------------------------------------------------------
# item collection (what gets embedded)
# ---------------------------------------------------------------------------
def collect_entity_rows(graph_db: str, section_topk_chars: int = 1200) -> List[Tuple[str, str]]:
    """Entities to embed: every enriched node (rich description first).

    Returns (key, text) with key ``entities::<qid>``. Nodes without enrichment
    fall back to label + Wikidata description so background nodes remain
    retrievable for linking.
    """
    from graph_store import db_ctx
    rows: List[Tuple[str, str]] = []
    with db_ctx(graph_db, read_only=True) as conn:
        cur = conn.execute(
            "SELECT e.qid, f.rich_desc, e.label, e.descr FROM entities e "
            "LEFT JOIN enrichment f ON f.qid = e.qid"
        )
        while True:
            batch = cur.fetchmany(50_000)
            if not batch:
                break
            for qid, rich, label, descr in batch:
                text = rich or " ".join(x for x in [label, descr] if x)
                if text:
                    rows.append((f"entities::{qid}", text[:section_topk_chars]))
    return rows


def collect_section_rows(graph_db: str, kb_db: str,
                         only_qids: Optional[set] = None) -> List[Tuple[str, str]]:
    """Section chunks to embed: every M3-VQA-linked entity's KB chunks.

    ``only_qids`` restricts to specific entities (used by smoke mode).
    Returns (key, text) rows with key ``sections::<url_key>::<sec>::<chunk>``.
    """
    from graph_store import db_ctx
    rows: List[Tuple[str, str]] = []
    with db_ctx(kb_db, read_only=True) as kbc:
        if only_qids is None:
            qids = [r[0] for r in kbc.execute("SELECT DISTINCT qid FROM pages WHERE qid IS NOT NULL")]
        else:
            qids = [q for q in only_qids]
        for qid in qids:
            url_keys = [r[0] for r in kbc.execute("SELECT url_key FROM pages WHERE qid=?", (qid,))]
            for uk in url_keys:
                for (u, s, c, t, x) in kbc.execute(
                    "SELECT url_key, sec_id, chunk_id, title, text FROM sections "
                    "WHERE url_key=? ORDER BY sec_id, chunk_id", (uk,)
                ):
                    rows.append((f"sections::{u}::{s}::{c}", f"{t}: {x}" if t else x))
    return rows


# ---------------------------------------------------------------------------
# FAISS index build / load / search
# ---------------------------------------------------------------------------
def _collect_crop_rows(graph_db: str, kb_db: str, max_crops: int) -> List[Tuple[str, str]]:
    """Image-URL rows for enriched entities: (key, url), fixed order (audit #7).

    Keys look like ``entities::<qid>::img::<n>`` — the ``entities::`` prefix
    keeps S1 candidate filtering unchanged. Crops come from the KB image
    manifest for pages mapped to enriched entities.
    """
    from graph_store import db_ctx, enriched_qids
    with db_ctx(graph_db, read_only=True) as conn:
        enriched = enriched_qids(conn)
    rows: List[Tuple[str, str]] = []
    with db_ctx(kb_db, read_only=True) as kbc:
        for qid in sorted(enriched):
            n = 0
            for uk in [r[0] for r in kbc.execute(
                "SELECT url_key FROM pages WHERE qid=? ORDER BY url_key", (qid,)
            )]:
                for (img_id, url) in kbc.execute(
                    "SELECT img_id, url FROM images WHERE url_key=? AND url IS NOT NULL "
                    "ORDER BY img_id", (uk,)
                ):
                    if not url:
                        continue
                    rows.append((f"{CROP_KEY_PREFIX}{qid}::img::{n}", url))
                    n += 1
                    if n >= max_crops:
                        break
                if n >= max_crops:
                    break
    return rows


def build_index(graph_db: str, kb_db: str, faiss_dir: str,
                embedder: Optional[JinaEmbedder] = None,
                only_entity_qids: Optional[set] = None,
                batch_size: int = 128,
                include_crops: Optional[bool] = None) -> Dict[str, Any]:
    """Embed entity descriptions (+ optional reference crops) + section chunks.

    Deterministic: rows are produced in fixed order, embeddings are exact
    float32, and the index is a flat exact scan. ``include_crops=None``
    resolves via config (auto: enabled iff O4b produced visual records).
    """
    import faiss
    import me2_config as cfg

    os.makedirs(faiss_dir, exist_ok=True)
    if embedder is None:
        embedder = JinaEmbedder()

    ent = collect_entity_rows(graph_db)
    if only_entity_qids is not None:
        ent = [(k, t) for k, t in ent if k.split("::", 1)[1] in only_entity_qids]
    sec = collect_section_rows(graph_db, kb_db, only_qids=only_entity_qids)

    crops: List[Tuple[str, str]] = []
    # resolve crop mode: explicit bool in config wins; None = auto (enable iff
    # O4b produced visual records)
    cfg_flag = cfg.INDEX_CROP_VECTORS
    if cfg_flag is None:
        vis_path = os.path.join(os.path.dirname(faiss_dir), "enrichment",
                                "o4b_visual_sgg.jsonl")
        cfg_flag = os.path.exists(vis_path) and os.path.getsize(vis_path) > 0
    if include_crops is not None:
        cfg_flag = bool(include_crops) and cfg_flag
    if cfg_flag:
        crops = _collect_crop_rows(graph_db, kb_db, cfg.MAX_CROPS_PER_ENTITY)
    print(f"[O5] to embed: {len(ent):,} entity rows, {len(sec):,} section rows, "
          f"{len(crops):,} crop rows (include_crops={bool(cfg_flag)})")

    keys = [k for k, _ in ent] + [k for k, _ in sec] + [k for k, _ in crops]
    texts = [t for _, t in ent] + [t for _, t in sec]

    t0 = time.time()
    vecs = np.zeros((len(texts) + len(crops), JINA_EMBED_DIM), dtype=np.float32)
    for i in range(0, len(texts), batch_size):
        vecs[i:i + batch_size] = embedder.embed_texts(texts[i:i + batch_size])
        if (i // batch_size) % 50 == 0:
            print(f"\r[O5] embedded {min(i + batch_size, len(texts)):,}/{len(texts):,} "
                  f"({(i/ max(time.time()-t0,1e-6)):.0f} rows/s)", end="", flush=True)
    print()
    if crops:
        from enrich_visual import _fetch_image
        done = len(texts)
        for j, (key, url) in enumerate(crops):
            img = _fetch_image(url)
            if img is None:
                print(f"\r[O5][warn] crop fetch failed, zero-vector: {key}")
                continue  # row stays zero; never surfaces as a top match
            vecs[done + j] = embedder.embed_query_image(img)
            if (j + 1) % 50 == 0:
                print(f"\r[O5] crops {j + 1:,}/{len(crops):,}", end="", flush=True)
        print()

    index = faiss.IndexFlatIP(JINA_EMBED_DIM)
    index.add(vecs)
    faiss_path = os.path.join(faiss_dir, FAISS_INDEX_NAME)
    ids_path = os.path.join(faiss_dir, FAISS_IDMAP_NAME)
    faiss.write_index(index, faiss_path)
    with open(ids_path, "w", encoding="utf-8") as f:
        json.dump(keys, f, ensure_ascii=False)

    meta = {"n_entities": len(ent), "n_sections": len(sec), "n_crops": len(crops),
            "dim": JINA_EMBED_DIM, "built_seconds": round(time.time() - t0, 1),
            "exact": True, "crops_enabled": bool(cfg_flag)}
    with open(os.path.join(faiss_dir, "o5_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[O5] index written: {faiss_path} ({meta})")
    return meta


def load_index(faiss_dir: str) -> Tuple[Any, List[str]]:
    import faiss
    faiss_path = os.path.join(faiss_dir, FAISS_INDEX_NAME)
    ids_path = os.path.join(faiss_dir, FAISS_IDMAP_NAME)
    if not (os.path.exists(faiss_path) and os.path.exists(ids_path)):
        raise FileNotFoundError(f"FAISS index not found under {faiss_dir}; run cell 8.")
    index = faiss.read_index(faiss_path)
    with open(ids_path, "r", encoding="utf-8") as f:
        keys = json.load(f)
    return index, keys


def search(index, keys: List[str], query_vec: np.ndarray, topk: int = 10,
           kind_filter: Optional[str] = None) -> List[Tuple[str, float]]:
    """Exact MIPS over the index; optional filter by key prefix kind."""
    q = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
    k = min(topk * 8 if kind_filter else topk, index.ntotal) or 1
    scores, idxs = index.search(q, k)
    out: List[Tuple[str, float]] = []
    for s, i in zip(scores[0], idxs[0]):
        if i < 0:
            continue
        key = keys[i]
        if kind_filter and not key.startswith(kind_filter):
            continue
        out.append((key, float(s)))
        if len(out) >= topk:
            break
    return out


# ---------------------------------------------------------------------------
# key parsing (audit N1: crop rows share the entities:: prefix)
# ---------------------------------------------------------------------------
def qid_from_key(key: str) -> Optional[str]:
    """Bare QID for an entity/crop index key, else None.

    Entity rows are ``entities::<qid>``; crop rows (audit #7) are
    ``entities::<qid>::img::<n>`` — both map back to the same QID. Section
    keys (``sections::...``) and anything else return None.
    """
    if not key.startswith(CROP_KEY_PREFIX):
        return None
    qid = key[len(CROP_KEY_PREFIX):].split("::", 1)[0]
    return qid or None


def parse_entity_hits(hits: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
    """Normalize FAISS hits into unique (qid, best_score) pairs.

    Crop rows map back to their entity QID; when several rows (text row +
    crop rows) share a QID the best score wins. First-occurrence order is
    preserved (deterministic FAISS rank order).
    """
    out: Dict[str, float] = {}
    for key, score in hits:
        qid = qid_from_key(key)
        if not qid:
            continue
        if qid not in out or score > out[qid]:
            out[qid] = score
    return list(out.items())
