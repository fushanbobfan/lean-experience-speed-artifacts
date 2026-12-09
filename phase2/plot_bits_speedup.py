"""Theorem 4.2 of arXiv 2510.12066 on the registered runs: per theorem both the memory arm and the uniform arm proved,
the bits the memory removes from the found proof's code (log2 pi_memory(proof) - log2 pi_uniform(proof)) against the
measured log2 speed-up in tactic calls (uniform calls / memory calls). The proper-time identity makes the two equal for
proper time; the calls are what Levin tree search actually spent. Reads results/fold-*.jsonl only.

  python phase2/plot_bits_speedup.py      # -> phase2/out/bits-vs-speedup.png and .json
  python phase2/plot_bits_speedup.py OUT.png --talk   # the same figure in larger type, for a slide
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def points(seeds, arm="memory"):
    out = []
    for seed in seeds:
        for line in (ROOT / "results" / f"fold-{seed}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("skipped"):
                continue
            mine, base = row["arms"][arm], row["arms"]["uniform"]
            if mine["proved"] and base["proved"]:
                out.append((mine["log2Pi"] - mine["log2PiUniform"],
                            math.log2(base["callsAtProof"] / mine["callsAtProof"])))
    return out


def talk_figure(out: Path) -> int:
    """The same points for a slide, in larger type."""
    stages = {"explore round": (range(1, 6), "#376c8a"), "confirmation round": (range(101, 106), "#a32d2d")}
    plt.rcParams.update({"font.family": "Arial", "font.size": 15, "axes.labelcolor": "#5f5e5a",
                         "xtick.color": "#5f5e5a", "ytick.color": "#5f5e5a", "axes.edgecolor": "#5f5e5a"})
    fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=200)
    for stage, (seeds, color) in stages.items():
        pts = points(seeds)
        x = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        ax.scatter(x, y, s=26, alpha=0.65, color=color, label=f"{stage}: {len(pts)} theorems")
    lim = [min(-1, ax.get_xlim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lim, lim, color="#888780", linewidth=1.0)
    ax.text(lim[1] * 0.55, lim[1] * 0.66, "speed-up = bits", color="#888780", fontsize=13, rotation=33)
    ax.set_xlabel("bits the memory removes from the found proof")
    ax.set_ylabel("log2 speed-up in tactic calls")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=13, frameon=False, loc="upper left")
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    fig.savefig(out)
    print(out)
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 2 and sys.argv[2] == "--talk":
        return talk_figure(Path(sys.argv[1]))
    stages = {"explore": range(1, 6), "confirm": range(101, 106)}
    fig, ax = plt.subplots(figsize=(6.0, 4.6), dpi=150)
    summary = {}
    colors = {"explore": "#1f77b4", "confirm": "#d62728"}
    for stage, seeds in stages.items():
        pts = points(seeds)
        x = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        slope = float(np.sum(x * y) / np.sum(x * x))  # least squares through the origin
        summary[stage] = {"theorems": len(pts), "mean_bits": float(x.mean()), "mean_log2_speedup": float(y.mean()),
                          "ratio_of_means": float(y.mean() / x.mean()), "slope_through_origin": slope,
                          "corr": float(np.corrcoef(x, y)[0, 1])}
        ax.scatter(x, y, s=12, alpha=0.6, color=colors[stage],
                   label=f"{stage}: {len(pts)} theorems, mean {y.mean():.2f} of {x.mean():.2f} bits")
    lim = [min(-1, ax.get_xlim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lim, lim, color="#888888", linewidth=0.8)
    ax.text(lim[1] * 0.62, lim[1] * 0.70, "speed-up = bits", color="#888888", fontsize=8, rotation=35)
    ax.set_xlabel("bits the memory removes from the found proof's code")
    ax.set_ylabel("log2 speed-up in tactic calls (no memory / memory)")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    out = ROOT / "phase2" / "out"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "bits-vs-speedup.png")
    (out / "bits-vs-speedup.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    for stage, s in summary.items():
        print(stage, {k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
