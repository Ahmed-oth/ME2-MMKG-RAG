"""Ablation runner (Chapter 3, Table 3.5).

Each configuration degrades exactly one component of the full pipeline and is
run over the same question order with the same seed:

  full                     — no overrides
  no_multi_entity          — cap S1 linking to 1 entity
  no_htrr                  — disable S3 iterative expansion
  seap_flat                — S4 renders a flat triple list instead of the matrix
  no_cross_entity_merge    — S2 keeps per-entity subgraphs isolated
  no_section_text          — S2/S5 drop KB section chunks (structure only)

Results are collected into ``metrics/ablations.json`` + a LaTeX-ready table
fragment, mirroring Table 3.5's layout (E-VQA EM x M^3-VQA EM per config).
"""

from __future__ import annotations

import os
import json
from typing import Dict, List, Any

from evaluate import run_m3vqa, run_evqa
import me2_config as cfg


def config_for(name: str) -> Dict[str, Any]:
    """Resolve one ablation name into EvalContext overrides."""
    base = dict(cfg.ABLATIONS.get(name, {}))
    if base.get("link_cap_one"):
        base["link_cap_one"] = True
    if "use_section_text" in base:
        # cfg stores the degradation (use_section_text=False); the runner's
        # flag is the positive form (use_sections).
        base["use_sections"] = base.pop("use_section_text")
    return base


def run_all(paths: Dict[str, str], m3vqa_kwargs: Dict[str, Any],
            evqa_kwargs: Dict[str, Any], names: List[str] = None) -> Dict[str, Any]:
    """Run every ablation config on M^3-VQA (and optionally E-VQA).

    ``use_sections`` is special-cased here: it is a retrieval-level flag that
    the runners take as a direct keyword (not via cfg_overrides), so degrading
    it must be popped out of the overrides and threaded explicitly — otherwise
    the 'no_section_text' ablation silently runs as the full config.
    """
    names = names or list(cfg.ABLATIONS.keys())
    results: Dict[str, Any] = {}
    for name in names:
        overrides = config_for(name)
        use_sections = overrides.pop("use_sections", True)
        print("=" * 72)
        print(f"ABLATION '{name}'  overrides={overrides} use_sections={use_sections}")
        print("=" * 72)
        res = {}
        m3 = run_m3vqa(paths, tag=f"ablation_{name}_m3vqa",
                       cfg_overrides=overrides, use_sections=use_sections,
                       **m3vqa_kwargs)
        res["m3vqa"] = m3["metrics"]
        if evqa_kwargs:
            ev = run_evqa(paths, tag=f"ablation_{name}_evqa",
                          cfg_overrides=overrides, use_sections=use_sections,
                          **evqa_kwargs)
            res["evqa"] = ev["metrics"]
        results[name] = res

    out = os.path.join(paths["metrics"], "ablations.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[ablations] wrote {out}")
    return results


def to_latex_table(results: Dict[str, Any]) -> str:
    """Render the ablation comparison as a LaTeX table body (Table 3.5 style)."""
    def _em(res: Dict[str, Any], bench: str, key: str) -> str:
        v = res.get(bench, {})
        val = v.get(key)
        return f"{100 * val:.1f}" if isinstance(val, float) and val <= 1 else (f"{val}" if val is not None else "--")

    lines = []
    pretty = {
        "full": "\\textbf{ME$^2$-MMKG-RAG (full)}",
        "no_multi_entity": "$-$ Multi-entity (cap S1 to 1 entity)",
        "no_htrr": "$-$ HTRR (disable iterative expansion S3)",
        "seap_flat": "$-$ SEAP (use flat triple list instead of S4)",
        "no_cross_entity_merge": "$-$ Cross-entity merging (isolated subgraphs)",
        "no_section_text": "$-$ Section text (Wikidata5M descriptions only)",
    }
    for name, res in results.items():
        evqa = _em(res, "evqa", "em_all")
        m3 = _em(res, "m3vqa", "official_em")
        lines.append(f"        {pretty.get(name, name)} & {evqa} & {m3} \\\\")
    return "\n".join(lines)
