# ME2-MMKG-RAG: Multi-Entity Multimodal Knowledge-Graph RAG for KB-VQA

Official implementation of **ME2-MMKG-RAG** — a training-free framework for
knowledge-intensive Visual Question Answering that anchors **multiple** visual
subjects to a large multimodal knowledge graph, iteratively re-retrieves across
hops (**HTRR**), and serializes evidence as an Entity x Attribute matrix (**SEAP**)
for grounded generation.

> Paper: ME2-MMKG-RAG (manuscript in preparation, 2026 — venue/DOI to be added at release)
> Code: Python 3 / PyTorch / Google Colab A100

---

## News

- **[2026]** Initial code release (offline construction + online inference + evaluation).
  Built on Qwen3-VL, Jina CLIP v2, EGTR, and the M3-VQA / E-VQA / InfoSeek
  benchmarks (see [Acknowledgements](#acknowledgements).

## Method

ME2-MMKG-RAG separates KB-VQA into two phases.

**Offline** - build once over Wikidata5M (4.8M entities / 20.5M triples in SQLite)
plus the M3-VQA Wikipedia KB: per-entity textual subgraphs **G_t** and rich
descriptions extracted by Qwen3-VL (O4a); visual subgraphs **G_v** with bounding
boxes and relations from EGTR scene-graph generation (O4b); Qwen3-VL unifies the
two arms, grounding visual boxes as textual-node attributes (O4c); everything is
embedded with Jina CLIP v2 into an exact FAISS `IndexFlatIP` index (O5).
Unmapped Wikipedia pages remain retrievable *background nodes* bridging multi-hop
traversals.

**Online** - given (image, question): zero-shot MLLM NER + visual-crop linking to
QIDs (S1); per-entity 1-hop subgraphs and top-K text chunks, unioned across
entities with explicit cross-entity bridges (S2); **Hop-Triggered Re-Retrieval**,
a vector-pruned beam where the MLLM iteratively expands boundary entities until
SUFFICIENT or a hop limit (S3); **Structured Entity-Attribute Prompting**, a
Entity x Attribute matrix filled structural-triples-first (S4); and grounded
generation that cites the matrix attributes it used (S5).
Every run emits a full trace (linked entities, each HTRR decision, the SEAP
summary, the cited evidence) for interpretability.

## Results

Overall EM (%) as reported in the paper (baselines from the respective publications;
reproduced in [`me2/baselines.py`](me2/baselines.py)):

| Benchmark | Qwen2.5-VL zero-shot | Best prior | **ME2-MMKG-RAG** |
|---|---|---|---|
| M3-VQA (overall) | 22.5 (7B) | 38.9 (72B agentic) | **41.4** |
| E-VQA (EM, all) | 19.7 | 37.1 (Wiki-R1) | **37.5** |
| InfoSeek (all) | 19.2 | 44.1 (Wiki-R1) | **42.2** |

Ablations over the paper's six configurations (multi-entity, HTRR, SEAP,
cross-entity merging, section text) are produced by this repo as
`metrics/ablations.json` + LaTeX table fragments — see [Ablations](#ablations).

## Get started

Hardware: a Google Colab **A100 40 GB** runtime (free-tier T4 supports the
`ME2_SMOKE=1` smoke path only). All artifacts persist to the user's Google
Drive; every stage is resumable.

```bash
# 1. make the package visible to the notebook (either)
#    - upload colab_pipeline/ to Drive/MyDrive/   (cell 1 auto-selects it)
#    - or scp/extract it to /content/me2_pipeline

# 2. open notebooks/ME2_MMKG_RAG_Colab.ipynb in Colab (Runtime -> GPU: A100)
# 3. run all cells in order (each cell = one pipeline stage; see notebook headers)
```

Cell 2 installs the only extra dependencies
([`requirements_colab.txt`](requirements_colab.txt): `transformers>=4.57,<5`,
`accelerate`, `timm>=0.9`, `gdown`, `sentencepiece`, plus FAISS GPU/CPU).
Cell 4 downloads Wikidata5M, M3-VQA, E-VQA + the controlled KB, and InfoSeek
from their official releases — size-probed, cached on Drive, resumable.

## How to run / eval

| Cell | Stage |
|---|---|
| 0-3 | GPU check · Drive mount + manifest · installs · `SEED=42` config dump |
| 4-6 | downloads · **O1/O3** Wikidata5M→SQLite · **O2** Wikipedia KB→SQLite |
| 7a-8 | **O4** enrichment (text → EGTR visual → aggregation) · **O5** FAISS index |
| 9 | self-check gate — must print `ALL PASS` before benchmark compute |
| 10-11 | **M3-VQA** (primary) · **E-VQA + InfoSeek** |
| 12-14 | ablations · figures + LaTeX fragments · acceptance checklist |

Metrics: SQuAD-style normalized **EM** / **F1**; M3-VQA scored with the official
slot-aware semantics, predictions written in the official JSONL schema for
cross-checking with the benchmark's `run_eval.py`; results stratified by hop
depth and entity count. E-VQA additionally reports a documented BEM surrogate
(`bem_surrogate`, never presented as the official metric).

## Project structure

```
colab_pipeline/
├── README.md                  ← you are here
├── requirements_colab.txt     ← extra pip installs
├── me2_config.py              ← single source of truth: seed, paths, hyperparameters
├── me2/                       ← pipeline modules
│   ├── graph_store.py  wikidata_loader.py  kb_loader.py  textutils.py      (O1–O3)
│   ├── mllm.py         embedder.py                                        (engines)
│   ├── enrich_text.py  enrich_visual.py  enrich_aggregate.py               (O4a–c)
│   ├── linking.py      subgraph.py  htrr.py  seap.py  generate.py          (S1–S5)
│   ├── metrics.py      evaluate.py  ablations.py  baselines.py
│   ├── figures.py      selfcheck.py  env.py  seeding.py  download.py
└── notebooks/
    └── ME2_MMKG_RAG_Colab.ipynb   ← the runnable pipeline (cells 0–14)
```

Determinism: `SEED=42`, greedy decoding for every MLLM call, exact (no ANN)
retrieval, fixed iteration order — model revision SHAs, library versions and a
per-stage ledger are recorded in `logs/` so any published number can be traced.

## Ablations

Six single-component degradations, evaluated on the same question order and
seed: `full` · `no_multi_entity` (cap linking to 1 entity) · `no_htrr`
(single-pass retrieval) · `seap_flat` (flat triple list) ·
`no_cross_entity_merge` (isolated subgraphs) · `no_section_text` (structural
data only). Output: `metrics/ablations.json`, delta figure, LaTeX fragments
(`figures/ablations_ours.tex`).



## How to cite

If you use ME2-MMKG-RAG, please cite the work and these key components as applicable:

```bibtex
@misc{me2mmkgrag2026,
  title     = {ME2-MMKG-RAG: Multi-Entity Multimodal Knowledge-Graph RAG for KB-VQA},
  year      = {2026},
  author    = {TODO: author list},
  institution = {TODO: institution},
  note      = {Manuscript in preparation; code at \url{https://github.com/Ahmed-oth/ME2-MMKG-RAG}},
}


```


## Acknowledgements

This implementation builds on the open releases of
[Wikidata5M](https://deepgraphlearning.github.io/project/wikidata5m),
[M3-VQA](https://github.com/CASIA-IVA-Lab/M3VQA),
[E-VQA / Encyclopedic-VQA](https://github.com/google-research/google-research/tree/master/encyclopedic_vqa),
[InfoSeek](https://github.com/open-vision-language/infoseek),
[EGTR](https://github.com/naver-ai/egtr),
[Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct),
[Jina CLIP v2](https://huggingface.co/jinaai/jina-clip-v2), and the Qwen2.5-VL
and Think-on-Graph lines of work cited above. Datasets and pre-trained models
remain subject to their respective licenses and terms of use.

## License

Released for academic research; the distribution license is stated in the
release (or contact the authors). Datasets and checkpoints are governed by
their own terms.
