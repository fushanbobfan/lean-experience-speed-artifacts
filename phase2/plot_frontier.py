"""Frontier figure: theorems proved against total tactic calls (log scale), one line per search, from
phase2/out/frontier-cv.json (or another frontier file given as the first argument).

  python phase2/plot_frontier.py [phase2/out/frontier-cv.json] [phase2/out/frontier-cv.png]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SHOW = {  # search -> (label, color, style)
    "lts_uniform": ("Levin tree search, no memory", "#9e9e9e", "-"),
    "lts_memory": ("Levin tree search, memory (registered)", "#1f77b4", "-"),
    "lts_learned": ("Levin tree search, forecaster as proposer", "#17becf", "--"),
    "lts_memory_stop": ("Levin tree search, memory, forecaster stops it", "#2ca02c", "--"),
    "luby_memory": ("Luby search, memory", "#ff7f0e", ":"),
    "pandora_calls": ("Pandora rule, forecaster", "#d62728", ":"),
    "pandora_bayes": ("Pandora rule, forecaster that learns from failures", "#d62728", "-"),
    "lts_memory_theorem_stop": ("Levin tree search, memory, theorem-level Gittins stop", "#9467bd", "--"),
    "lts_mem_k16_l0.9": ("Levin tree search, tuned memory (k 16, lambda 0.9)", "#8c564b", "-"),
    "lts_tuned_theorem_stop": ("tuned memory + theorem-level Gittins stop", "#9467bd", "-"),
}


def staircase(points: list[dict]) -> tuple[list[float], list[int]]:
    pts = sorted((p["calls"], p["proofs"]) for p in points if p["calls"] > 0)
    xs, ys, best = [], [], 0
    for c, p in pts:
        if p > best:
            if xs:
                xs.append(c)
                ys.append(best)
            xs.append(c)
            ys.append(p)
            best = p
    return xs, ys


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "phase2" / "out" / "frontier-cv.json"
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".png")
    report = json.loads(src.read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    for name, (label, color, style) in SHOW.items():
        if name not in report["arms"]:
            continue
        xs, ys = staircase(report["arms"][name])
        ax.plot(xs, ys, style, color=color, label=label, linewidth=1.8)
    ax.set_xscale("log")
    n = report["theorems"]
    ax.axvspan(ax.get_xlim()[0], n, color="#eeeeee", zorder=0)
    ax.text(n * 0.97, 1, "triage:\nunder 1 call\nper theorem", ha="right", va="bottom", fontsize=7, color="#777777")
    ax.set_xlabel(f"total tactic calls over {report['theorems']} theorems (failed theorems included)")
    ax.set_ylabel("theorems proved")
    ax.axhline(report["provable_in_graph"], color="#cccccc", linewidth=0.8)
    ax.text(ax.get_xlim()[0] * 1.1, report["provable_in_graph"] + 0.5, "provable within two tactics",
            color="#888888", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.grid(True, which="both", alpha=0.15)
    fig.tight_layout()
    fig.savefig(dst)
    print(dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
