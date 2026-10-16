"""Published baseline numbers, extracted verbatim from Chapter 3's result tables
(tab:results_evqa, tab:results_infoseek, tab:results_m3vqa, tab:ablations).

These are CITED numbers from the original publications (see my_bib.bib keys in
parentheses), used only for comparison figures/tables. The framework's own
numbers are always produced by the live pipeline runs in cells 10-12.
"""

from typing import Dict, Any, List

# --- Table 3.2: E-VQA (EM, %) --------------------------------------------
EVQA_BASELINES: List[Dict[str, Any]] = [
    {"method": "Zero-shot (Qwen2-VL)",      "em_single_hop": 19.9, "em_all": 19.7, "ref": "qwen25vl"},
    {"method": "EchoSight (vision-only)",   "em_single_hop": 26.4, "em_all": 24.9, "ref": "yan2024echosight"},
    {"method": "ReflectiVA (vision-only)",  "em_single_hop": 35.5, "em_all": 35.5, "ref": "cocchi2025reflectiva"},
    {"method": "Wiki-PRF",                  "em_single_hop": 37.1, "em_all": 36.0, "ref": "hong2025wikiprf"},
    {"method": "Wiki-R1",                   "em_single_hop": 41.0, "em_all": 37.1, "ref": "ning2026wikir1"},
    {"method": "mKG-RAG (QM-Retriever)",    "em_single_hop": 38.4, "em_all": 36.3, "ref": "yuan2026mkgrag"},
]

# --- Table 3.3: InfoSeek (EM, %) ------------------------------------------
INFOSEEK_BASELINES: List[Dict[str, Any]] = [
    {"method": "Zero-shot (Qwen2-VL)",     "unseen_q": 19.8, "unseen_e": 18.5, "all": 19.2, "ref": "qwen25vl"},
    {"method": "EchoSight (vision-only)",  "unseen_q": 18.0, "unseen_e": 19.8, "all": 18.8, "ref": "yan2024echosight"},
    {"method": "ReflectiVA (vision-only)", "unseen_q": 28.6, "unseen_e": 28.1, "all": 28.3, "ref": "cocchi2025reflectiva"},
    {"method": "Wiki-PRF",                 "unseen_q": 43.3, "unseen_e": 42.7, "all": 42.8, "ref": "hong2025wikiprf"},
    {"method": "Wiki-R1",                  "unseen_q": 47.8, "unseen_e": 42.3, "all": 44.1, "ref": "ning2026wikir1"},
    {"method": "mKG-RAG (QM-Retriever)",   "unseen_q": 41.4, "unseen_e": 39.6, "all": 40.5, "ref": "yuan2026mkgrag"},
]

# --- Table 3.4: M^3-VQA (EM, %) -------------------------------------------
M3VQA_BASELINES: List[Dict[str, Any]] = [
    {"method": "Qwen2.5-VL-7B",  "retrieval": "Zero-Shot", "hop1": 34.8, "hop2": 20.6, "hop3": 21.6, "hop4p": 21.7,
     "e1": 24.1, "e2": 24.3, "e3": 21.0, "e4p": 21.7, "overall": 22.5, "ref": "qwen25vl"},
    {"method": "Qwen2.5-VL-7B",  "retrieval": "Heuristic", "hop1": 41.6, "hop2": 22.3, "hop3": 23.3, "hop4p": 26.5,
     "e1": 26.0, "e2": 24.4, "e3": 25.1, "e4p": 26.5, "overall": 25.6, "ref": "qwen25vl"},
    {"method": "Qwen2.5-VL-7B",  "retrieval": "Agentic",   "hop1": 41.4, "hop2": 28.2, "hop3": 30.6, "hop4p": 31.4,
     "e1": 27.5, "e2": 32.1, "e3": 33.5, "e4p": 31.4, "overall": 31.2, "ref": "qwen25vl"},
    {"method": "Qwen2.5-VL-72B", "retrieval": "Agentic",   "hop1": 54.4, "hop2": 36.8, "hop3": 39.8, "hop4p": 35.4,
     "e1": 35.6, "e2": 43.0, "e3": 43.1, "e4p": 35.4, "overall": 38.9, "ref": "qwen25vl"},
]

# --- Table 3.5: ablation deltas (published placeholder study) --------------
ABLATION_TABLE_PUBLISHED: List[Dict[str, Any]] = [
    {"config": "ME^2-MMKG-RAG (full)",                    "evqa_em": 37.5, "m3vqa_em": 41.4},
    {"config": "- Multi-entity (cap S1 to 1 entity)",     "evqa_em": 37.5, "m3vqa_em": 39.2},
    {"config": "- HTRR (disable iterative expansion S3)", "evqa_em": 37.2, "m3vqa_em": 39.6},
    {"config": "- SEAP (use flat triple list instead)",   "evqa_em": 37.4, "m3vqa_em": 39.8},
    {"config": "- Cross-entity merging (isolated)",       "evqa_em": 37.5, "m3vqa_em": 40.1},
    {"config": "- Section text (Wikidata5M desc only)",   "evqa_em": 34.6, "m3vqa_em": 38.0},
]
