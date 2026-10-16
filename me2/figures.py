"""Publication figures + LaTeX table fragments (Chapter 3, Section 3.5).

All figures are saved twice (PDF for the thesis, PNG for quick inspection)
into ``figures/`` on Drive. Style: default matplotlib with a fixed layout, no
seaborn dependency; every axis is labeled with the metric and benchmark.
"""

from __future__ import annotations

import os
import json
from typing import Dict, Any, List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from baselines import EVQA_BASELINES, INFOSEEK_BASELINES, M3VQA_BASELINES


def _save(fig, paths: Dict[str, str], name: str) -> None:
    for ext in ("pdf", "png"):
        out = os.path.join(paths["figures"], f"{name}.{ext}")
        fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"[figures] saved {name} (.pdf/.png)")


# ---------------------------------------------------------------------------
# Figure: M^3-VQA breakdown by hop depth / entity count
# ---------------------------------------------------------------------------
def m3vqa_breakdown(ours: Dict[str, Any], paths: Dict[str, str],
                    tag: str = "ME2-MMKG-RAG (ours)") -> None:
    hop = ours.get("by_question_hop") or {}
    ent = ours.get("by_entity_num") or {}
    if not hop and not ent:
        print("[figures] no stratified metrics; skipping breakdown figure")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, data, title, xlabel in (
        (axes[0], hop, "Accuracy by hop depth", "hops"),
        (axes[1], ent, "Accuracy by entity count", "entities"),
    ):
        keys = sorted(data.keys())
        vals = [100 * data[k] for k in keys]
        # baseline overlay: best published agentic row
        base_keys = ["1", "2", "3", "4+"]
        base_vals = None
        if title.startswith("Accuracy by hop"):
            best = M3VQA_BASELINES[-1]
            base_vals = [best["hop1"], best["hop2"], best["hop3"], best["hop4p"]]
        else:
            best = M3VQA_BASELINES[-1]
            base_vals = [best["e1"], best["e2"], best["e3"], best["e4p"]]
        x = np.arange(len(base_keys))
        ax.bar(x - 0.2, base_vals[:len(base_keys)], width=0.4, label="Qwen2.5-VL-72B agentic",
               color="#9aa7b8")
        kk = [k for k in keys if k in base_keys]
        vv = [100 * data[k] for k in kk]
        ax.bar([base_keys.index(k) + 0.2 for k in kk], vv, width=0.4, label=tag,
               color="#3b6fb6")
        ax.set_xticks(x)
        ax.set_xticklabels(base_keys)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(title)
        ax.legend()
    fig.suptitle("M$^3$-VQA fine-grained accuracy")
    _save(fig, paths, "m3vqa_breakdown")


# ---------------------------------------------------------------------------
# Figure: ablation deltas
# ---------------------------------------------------------------------------
def ablation_deltas(results: Dict[str, Any], paths: Dict[str, str]) -> None:
    full = results.get("full", {})
    base_m3 = full.get("m3vqa", {}).get("official_em")
    base_ev = full.get("evqa", {}).get("em_all")
    names, deltas_m3, deltas_ev = [], [], []
    for name, res in results.items():
        if name == "full":
            continue
        m3 = res.get("m3vqa", {}).get("official_em")
        ev = res.get("evqa", {}).get("em_all")
        if m3 is not None and base_m3 is not None:
            names.append(name)
            deltas_m3.append(100 * (base_m3 - m3))
            deltas_ev.append(100 * (base_ev - ev) if base_ev is not None and ev is not None else 0.0)
    if not names:
        print("[figures] no ablation results; skipping figure")
        return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    y = np.arange(len(names))
    ax.barh(y + 0.2, deltas_m3, height=0.4, label="M$^3$-VQA", color="#3b6fb6")
    if any(deltas_ev):
        ax.barh(y - 0.2, deltas_ev, height=0.4, label="E-VQA", color="#c26a3f")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("Accuracy drop when component removed (points)")
    ax.set_title("Ablation impact by component")
    ax.legend()
    _save(fig, paths, "ablation_deltas")


# ---------------------------------------------------------------------------
# Figure: comparison with published baselines
# ---------------------------------------------------------------------------
def baseline_comparison(ours_m3: Optional[float], ours_ev: Optional[float],
                       ours_is: Optional[float], paths: Dict[str, str]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    specs = [
        (M3VQA_BASELINES, "overall", "M$^3$-VQA (overall EM)", ours_m3),
        (EVQA_BASELINES, "em_all", "E-VQA (EM all)", ours_ev),
        (INFOSEEK_BASELINES, "all", "InfoSeek (EM all)", ours_is),
    ]
    for ax, (rows, key, title, ours_val) in zip(axes, specs):
        names = [r["method"] for r in rows]
        vals = [r[key] for r in rows]
        if ours_val is not None:
            names.append("ME$^2$-MMKG-RAG (ours)")
            # explicit scale: our metrics are fractions 0-1; the published
            # baseline values are already percent (audit #13)
            vals.append(float(ours_val) * 100.0)
        colors = ["#3b6fb6" if n.startswith("ME$^2$") else "#9aa7b8" for n in names]
        ax.bar(np.arange(len(names)), vals, color=colors)
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(title)
        ax.set_ylim(0, 100)
    fig.suptitle("Comparison with published baselines (cited values, Chapter 3)")
    _save(fig, paths, "baseline_comparison")


# ---------------------------------------------------------------------------
# LaTeX fragments mirroring Chapter 3 tables
# ---------------------------------------------------------------------------
def write_latex_fragments(results: Dict[str, Any], paths: Dict[str, str]) -> List[str]:
    """Write result-table .tex fragments next to the figures; return paths."""
    out: List[str] = []

    m3 = (results.get("full", {}).get("m3vqa") or {})
    ev = (results.get("full", {}).get("evqa") or {})
    ist = (results.get("full", {}).get("infoseek") or {})

    def fmt(v, scale=1.0):
        return f"{v * scale:.1f}" if isinstance(v, (int, float)) else "--"

    frag_m3 = f"""% auto-generated by me2.figures.write_latex_fragments
\\begin{{table}}[htbp]
    \\centering
    \\caption{{ME$^2$-MMKG-RAG on M$^3$-VQA (this implementation run).}}
    \\label{{tab:results_m3vqa_ours}}
    \\begin{{tabular}}{{l c}}
        \\toprule
        \\textbf{{Method}} & \\textbf{{Overall EM}} \\\\
        \\midrule
        Qwen2.5-VL-72B Agentic (published) & {fmt(M3VQA_BASELINES[-1]['overall'])} \\\\
        \\textbf{{ME$^2$-MMKG-RAG (ours)}} & \\textbf{{{fmt(m3.get('official_em'), 100)}}} \\\\
        \\bottomrule
    \\end{{tabular}}
\\end{{table}}
"""
    frag_abl = None
    try:
        from ablations import to_latex_table
        body = to_latex_table(results)
        frag_abl = f"""% auto-generated ablation table (Table 3.5 layout)
\\begin{{table}}[htbp]
    \\centering
    \\caption{{Ablation study (this implementation run).}}
    \\label{{tab:ablations_ours}}
    \\begin{{tabular}}{{l c c}}
        \\toprule
        \\textbf{{Configuration}} & \\textbf{{E-VQA EM}} & \\textbf{{M$^3$-VQA EM}} \\\\
        \\midrule
{body}
        \\bottomrule
    \\end{{tabular}}
\\end{{table}}
"""
    except Exception as e:
        print(f"[figures] ablation latex skipped: {e}")

    frag_single = f"""% auto-generated single-benchmark table
\\begin{{table}}[htbp]
    \\centering
    \\caption{{Single-entity benchmarks (this implementation run).}}
    \\label{{tab:results_single_ours}}
    \\begin{{tabular}}{{l c c}}
        \\toprule
        \\textbf{{Benchmark}} & \\textbf{{EM}} & \\textbf{{Metric note}} \\\\
        \\midrule
        E-VQA (val)    & {fmt(ev.get('em_all'), 100)} & EM all; BEM surrogate {fmt(ev.get('bem_surrogate'), 100)} \\\\
        InfoSeek (val) & {fmt(ist.get('em_all'), 100)} & EM overall \\\\
        \\bottomrule
    \\end{{tabular}}
\\end{{table}}
"""

    for name, content in (("results_m3vqa_ours.tex", frag_m3),
                          ("ablations_ours.tex", frag_abl),
                          ("results_single_ours.tex", frag_single)):
        if not content:
            continue
        p = os.path.join(paths["figures"], name)
        with open(p, "w", encoding="utf-8") as f:
            f.write(content)
        out.append(p)
        print(f"[figures] latex fragment -> {p}")
    return out
