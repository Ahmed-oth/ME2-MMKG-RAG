"""ME^2-MMKG-RAG — single source of truth for every constant (consolidated).

Unified file after the audit fixes: exactly one definition per constant, with
the new audit-driven parameters (S5 evidence images, relation-label map,
crop-vector indexing, HTRR beam width, M3-VQA split pinning, E-VQA filter,
MLLM batching). Everything is JSON-safe for the environment manifest.
"""

import os
import json
import platform
from types import ModuleType
from typing import Dict, Any

# ============================================================================
# 0. Reproducibility
# ============================================================================
SEED = 42  # fixed for random / numpy / torch; greedy decoding everywhere

# ============================================================================
# 1. Drive layout
# ============================================================================
DRIVE_ROOT = os.environ.get("ME2_DRIVE_ROOT", "/content/drive/MyDrive/ME2_MMKG_RAG")

DRIVE_DIRS: Dict[str, str] = {
    "data":       "data",
    "sqlite":     "sqlite",
    "faiss":      "faiss",
    "enrichment": "enrichment",
    "runs":       "runs",
    "metrics":    "metrics",
    "figures":    "figures",
    "logs":       "logs",
    "models":     "models",
    "tmp":        "tmp",
}

# ============================================================================
# 2. Models
# ============================================================================
QWEN3_VL_MODEL = os.environ.get("ME2_QWEN_MODEL", "Qwen/Qwen3-VL-8B-Instruct")
QWEN3_VL_REVISION = os.environ.get("ME2_QWEN_REVISION", "")  # pin resolved at run time
QWEN3_VL_SMOKE_MODEL = "Qwen/Qwen3-VL-2B-Instruct"

JINA_CLIP_V2_MODEL = "jinaai/jina-clip-v2"
JINA_CLIP_V2_REVISION = os.environ.get("ME2_JINA_REVISION", "")
JINA_EMBED_DIM = 1024
JINA_MAX_LEN = 512

BERT_BEM_MODEL = "google-bert/bert-base-uncased"

EGTR_REPO_URL = "https://github.com/naver-ai/egtr.git"
EGTR_REPO_PIN = "main"
EGTR_VG_CKPT_GDRIVE_ID = "18phcRxbrEI7HqIuM2OLAPuwAF5k3pUC2"
EGTR_IMG_SIZE = (800, 1333)

# ============================================================================
# 3. Dataset sources (official; access date 2026-10-06)
# ============================================================================
WIKIDATA5M_HF_REPO = "intfloat/wikidata5m"
WIKIDATA5M_FILES = [
    "wikidata5m_entity.txt",
    "wikidata5m_relation.txt",
    "wikidata5m_alias.txt",
    "wikidata5m_triplet.txt",
]
WIKIDATA5M_ALIAS_FALLBACKS = {  # alternate names (mirror variance; AUDIT #18)
    "wikidata5m_alias.txt.gz": "wikidata5m_alias.txt",
}

M3VQA_HF_REPO = "CASIA-IVA-Lab/M3VQA"
M3VQA_HF_CONFIGS = ("test", "validation")

EVQA_BASE = "https://storage.googleapis.com/encyclopedic-vqa"
EVQA_CSVS = {
    "train": f"{EVQA_BASE}/train.csv",
    "val":   f"{EVQA_BASE}/val.csv",
    "test":  f"{EVQA_BASE}/test.csv",
}
EVQA_KB_ZIP = f"{EVQA_BASE}/encyclopedic_kb_wiki.zip"
EVQA_KB_ZIP_SHA256 = "36af1b6718a975c355a776114be216f4800c61320897b2186d33d17a08e44c77"

INFOSEEK_BASE = "https://storage.googleapis.com/gresearch/open-vision-language/infoseek"
INFOSEEK_FILES = {
    "val":        f"{INFOSEEK_BASE}/infoseek_val.jsonl",
    "test":       f"{INFOSEEK_BASE}/infoseek_test.jsonl",
    "val_withkb": f"{INFOSEEK_BASE}/infoseek_val_withkb.jsonl",
}

# ============================================================================
# 4. Offline pipeline hyper-parameters (O1..O5)
# ============================================================================
SQLITE_BATCH_SIZE = 100_000
SQLITE_PAGE_SIZE = 65536
SQLITE_CACHE_KIB = 512_000
SQLITE_JOURNAL_MODE = "OFF"
KB_FLUSH_EVERY = 50_000         # pages per flush in O2 ingest

SECTION_MAX_CHARS = 1000
SECTION_STRIDE_CHARS = 850

TITLE_NORM_LOWER = True
TITLE_NORM_UNDERSCORES = True

ENRICH_TEXT_MAX_SECTIONS = 8
ENRICH_TEXT_MAX_CHARS = 6000
ENRICH_TEXT_TEMPERATURE = 0.0
ENRICH_TEXT_MAX_NEW_TOKENS = 1024
ENRICH_TEXT_BATCH = 8           # prompts per batched call (audit N3: >1 enables
                                # the auto-batch above the threshold; greedy
                                # decoding is preserved by chat_batch)
ENRICH_TEXT_AUTO_BATCH_THRESHOLD = 200  # auto-batch above this many pages
ENRICHMENT_TEXT_OUT = "o4a_text_enrichment.jsonl"

ENRICH_VIS_TOPK_BOXES = 12
ENRICH_VIS_TOPK_RELS = 20
ENRICH_VIS_SCORE_THR = 0.25
ENRICH_VIS_MAX_IMAGES = 4
ENRICHMENT_VIS_OUT = "o4b_visual_sgg.jsonl"

ENRICHMENT_AGG_OUT = "o4c_mmkg_final.jsonl"

FAISS_INDEX_NAME = "jina_desc_ip.faiss"
FAISS_IDMAP_NAME = "jina_desc_ids.json"
FAISS_SECTION_PREFIX = "sections::"
FAISS_ENTITY_PREFIX = "entities::"

# Crop vectors in the O5 index: None = auto (enable iff O4b produced records)
INDEX_CROP_VECTORS = None
MAX_CROPS_PER_ENTITY = 2        # crops embedded per entity when enabled
CROP_KEY_PREFIX = "entities::"  # crop keys look like entities::<qid>::img::<n>

# ============================================================================
# 5. Online pipeline hyper-parameters (S1..S5)
# ============================================================================
LINK_TOPK_FAISS = 10
LINK_MAX_ENTITIES = 4
LINK_ABLATION_CAP_ONE = False
LINK_LLM_TEMPERATURE = 0.0

SUBGRAPH_TOPK_REL = 24
SUBGRAPH_TOPK_SECTIONS = 5
SUBGRAPH_MAX_NEIGHBOR_NODES = 60
CROSS_ENTITY_MERGE = True

HTRR_MAX_HOPS = 5
HTRR_BEAM_TOPK = 8
HTRR_BEAM_WIDTH = 1             # boundary nodes expanded per hop (audit #4)
HTRR_BATCH_EXPAND = False       # rank the width-w set in ONE call rather than w
HTRR_TOPK_SECTIONS = 3
HTRR_TEMPERATURE = 0.0
HTRR_EXPAND = True              # ablation A2: False -> single-pass retrieval

SEAP_MODE = "matrix"
SEAP_MAX_CELLS = 120
SEAP_MAX_CELL_CHARS = 220

GEN_TEMPERATURE = 0.0
GEN_MAX_NEW_TOKENS = 64
GEN_MAX_NEW_TOKENS_TRACE = 256

# S5 evidence images (Section 3.3.2: "reference images of the involved entities")
S5_REF_IMAGES_PER_ENTITY = 1
S5_MAX_REF_IMAGES = 2
S5_IMAGE_TIMEOUT_S = 15

RELATION_LABELS_MAX = 4000      # cap for the PID->label map from graph meta

# ============================================================================
# 6. Ablations (Table 3.5)
# ============================================================================
ABLATIONS: Dict[str, Dict[str, Any]] = {
    "full": {},
    "no_multi_entity":       {"link_cap_one": True},
    "no_htrr":               {"htrr_expand": False},
    "seap_flat":             {"seap_mode": "flat"},
    "no_cross_entity_merge": {"cross_entity_merge": False},
    "no_section_text":       {"use_section_text": False},
}

# ============================================================================
# 7. Evaluation
# ============================================================================
M3VQA_EVAL_SPLIT = "test"       # which official parquet config (AUDIT #12)
M3VQA_QTYPE_MAP: Dict[str, str] = {}  # code -> "parallel"|"sequential" (AUDIT #8)
M3VQA_EVAL_LIMITS: Dict[str, int] = {"test": 0, "validation": 0}

EVQA_EVAL_SPLIT = "val"
EVQA_EVAL_LIMIT = 0
EVQA_SINGLE_HOP_FILTER = "not2"  # single-hop = question_type != '2_hop' (AUDIT #10)

INFOSEEK_EVAL_SPLIT = "val"
INFOSEEK_EVAL_LIMIT = 0

BEM_THRESHOLD = 0.72

RUN_TAG = "run"
KEEP_TRACE_JSON = True

# ============================================================================
# 8. Smoke test
# ============================================================================
SMOKE_TEST = os.environ.get("ME2_SMOKE", "0") == "1"
if SMOKE_TEST:
    QWEN3_VL_MODEL = QWEN3_VL_SMOKE_MODEL
    M3VQA_EVAL_SPLIT = "test"
    M3VQA_EVAL_LIMITS = {"test": 4, "validation": 4}
    EVQA_EVAL_LIMIT = 4
    INFOSEEK_EVAL_LIMIT = 4
    HTRR_MAX_HOPS = 2
    ENRICH_VIS_MAX_IMAGES = 1
    INDEX_CROP_VECTORS = False

# ============================================================================
# 9. Snapshot / describe
# ============================================================================
def snapshot() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, val in globals().items():
        if name.startswith("__") or isinstance(val, ModuleType) or callable(val):
            continue
        out[name] = val
    return out


def dump(path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(snapshot(), f, indent=2, sort_keys=True, default=str)
    return path


def describe() -> str:
    lines = [
        "ME^2-MMKG-RAG config",
        f"  SEED                  : {SEED}",
        f"  DRIVE_ROOT            : {DRIVE_ROOT}",
        f"  MLLM                  : {QWEN3_VL_MODEL}"
        + (f" @ {QWEN3_VL_REVISION}" if QWEN3_VL_REVISION else " (revision resolved at load)"),
        f"  Embedder              : {JINA_CLIP_V2_MODEL} (dim {JINA_EMBED_DIM})",
        f"  SGG                   : EGTR (naver-ai/egtr @ {EGTR_REPO_PIN})",
        f"  HTRR max hops         : {HTRR_MAX_HOPS} (expand={HTRR_EXPAND}, width={HTRR_BEAM_WIDTH})",
        f"  Link cap              : {1 if LINK_ABLATION_CAP_ONE else LINK_MAX_ENTITIES} entities",
        f"  SEAP mode             : {SEAP_MODE}",
        f"  M3-VQA split          : {M3VQA_EVAL_SPLIT}",
        f"  S5 reference images   : {S5_MAX_REF_IMAGES} max",
        f"  Crop vectors in index : {INDEX_CROP_VECTORS}",
        f"  Smoke test            : {SMOKE_TEST}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())
