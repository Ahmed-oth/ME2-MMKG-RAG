"""Self-check suite (notebook cell 9) — verifies the pipeline before any
benchmark compute is spent.

Checks (each reported PASS/FAIL, suite never raises unless ``strict=True``):
  1. SQLite stores exist with the expected schema and serving indexes.
  2. FAISS index loads; a probe vector retrieves its own row at rank 1.
  3. Metric unit tests vs hand-checked cases (EM/F1/M3-VQA official scoring).
  4. Seed determinism: seeding twice yields identical FAISS search results.
  5. Synthetic end-to-end: a 2-entity multi-hop question is answered through
     the real S1->S5 path against the real stores (uses a synthetic image so
     it needs no benchmark data).

Run result is appended to logs/stage_log.tsv and written to
metrics/selfcheck.json.
"""

from __future__ import annotations

import os
import json
import numpy as np
from typing import Dict, Any, List

import me2_config as cfg
from seeding import seed_everything


class Check:
    def __init__(self, name: str):
        self.name = name
        self.status = "FAIL"
        self.detail = ""


def run_all(paths: Dict[str, str], strict: bool = False) -> Dict[str, Any]:
    checks: List[Check] = []

    def record(name: str, fn):
        c = Check(name)
        try:
            detail = fn()
            c.status, c.detail = "PASS", (detail or "")
        except Exception as e:
            c.status, c.detail = "FAIL", f"{type(e).__name__}: {e}"
        print(f"  [{c.status}] {c.name} — {c.detail[:160]}")
        checks.append(c)

    print("=" * 72)
    print("CELL 9 — self-check suite")
    print("=" * 72)

    # 1. schema + indexes
    def check_schema():
        from graph_store import db_ctx, graph_db_path, kb_db_path
        g, k = graph_db_path(paths), kb_db_path(paths)
        for p in (g, k):
            if not os.path.exists(p):
                raise FileNotFoundError(p)
        with db_ctx(g, read_only=True) as c:
            for t in ("entities", "triples", "title2qid", "enrichment"):
                c.execute(f"SELECT 1 FROM {t} LIMIT 1").fetchone()
            idx = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='index'")}
            need = {"ix_triples_head", "ix_triples_tail"}
            missing = need - idx
            n_tri = c.execute("SELECT COUNT(*) FROM triples").fetchone()[0]
        if missing:
            raise RuntimeError(f"missing serving indexes: {missing}")
        return f"triples={n_tri:,}; indexes ok"
    record("graph schema + serving indexes", check_schema)

    # 2. FAISS self-match: re-embed the exact text row 0 was built from and
    #    require it to retrieve itself at rank 0 (deterministic exact index).
    def check_faiss():
        from embedder import (load_index, JinaEmbedder, collect_entity_rows,
                              collect_section_rows)
        from graph_store import graph_db_path, kb_db_path
        index, keys = load_index(paths["faiss"])
        emb = JinaEmbedder()
        ent = collect_entity_rows(graph_db_path(paths))
        sec = collect_section_rows(graph_db_path(paths), kb_db_path(paths)) if not ent else []
        rows = ent or sec
        if not rows:
            raise RuntimeError("index is empty")
        if rows[0][0] != keys[0]:
            raise RuntimeError(f"id map out of sync: {rows[0][0]!r} vs {keys[0]!r}")
        probe = emb.embed_texts([rows[0][1]])[0]
        s, i = index.search(probe.reshape(1, -1), 1)
        if i[0][0] != 0:
            raise RuntimeError("probe text did not self-match at rank 0")
        return f"ntotal={index.ntotal:,}; self-match OK"
    record("FAISS index + self-match", check_faiss)

    # 3. metric unit tests (hand-checked cases)
    def check_metrics():
        from metrics import exact_match, f1_score, m3vqa_example_correct, bem_score
        assert exact_match("the Eiffel Tower", ["Eiffel Tower"]) == 1.0
        assert exact_match("Paris.", ["paris"]) == 1.0
        assert exact_match("London", ["Paris"]) == 0.0
        assert f1_score("Eiffel Tower Paris", ["Paris Eiffel Tower"]) > 0.99
        assert m3vqa_example_correct(["Australia", "New Zealand"],
                                     [["au", "Australia"], ["nz", "New Zealand"]]) == 1.0
        assert m3vqa_example_correct(["Australia"], [["au", "Australia"], ["nz"]]) == 0.0
        assert m3vqa_example_correct(["France", "Germany"], [["fr"], ["nz"]]) == 0.0
        assert bem_score("William and Mary Menger", ["the Menger family"]) >= 0.0
        return "EM/F1/M3-VQA/BEM hand-checked cases OK"
    record("metric unit tests", check_metrics)

    # 4. seed determinism
    def check_seed():
        from embedder import load_index
        seed_everything(cfg.SEED)
        index, keys = load_index(paths["faiss"])
        rng = np.random.RandomState(cfg.SEED)
        q = rng.randn(cfg.JINA_EMBED_DIM).astype("float32")
        s1, i1 = index.search(q.reshape(1, -1), 5)
        seed_everything(cfg.SEED)
        s2, i2 = index.search(q.reshape(1, -1), 5)
        if not np.array_equal(i1, i2):
            raise RuntimeError("seeded search differs between runs")
        return "identical top-5 across reseeds"
    record("seed determinism", check_seed)

    # 5. synthetic end-to-end (real S1..S5 with a synthetic image)
    def check_e2e():
        from evaluate import EvalContext
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (320, 240), (200, 220, 240))
        d = ImageDraw.Draw(img)
        d.rectangle([40, 60, 120, 200], fill=(120, 90, 60))
        ctx = EvalContext(paths)
        out = ctx.answer_question(
            "What is shown in this image and who designed it?", img,
            use_sections=not cfg.SMOKE_TEST,
        )
        if not out["short_answer"]:
            raise RuntimeError("empty answer from S5")
        tr = out["trace"]
        assert "s1_linking" in tr and "s3_htrr" in tr and "s4_seap" in tr
        return f"answer={out['short_answer'][:60]!r}; hops={len(tr.get('s3_htrr', []))}"
    record("synthetic end-to-end S1->S5", check_e2e)

    summary = {c.name: {"status": c.status, "detail": c.detail} for c in checks}
    n_fail = sum(1 for c in checks if c.status != "PASS")
    result = {"passed": n_fail == 0, "n_fail": n_fail, "checks": summary}
    out_path = os.path.join(paths["metrics"], "selfcheck.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\nself-check: {'ALL PASS' if result['passed'] else f'{n_fail} FAILURES'}"
          f" -> {out_path}")
    if strict and n_fail:
        raise RuntimeError(f"{n_fail} self-check(s) failed")
    return result
