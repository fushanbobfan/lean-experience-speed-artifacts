"""Figures of the CS 269 final report, from the registered outputs of the study (the folder R below).
fig-bits.pdf: per theorem both the memory and the uniform search proved, the bits the memory adds to the found proof's
log2 probability against the log2 speed-up in tactic calls (as phase2/plot_bits_speedup.py).
fig-frontier.pdf: theorems proved on the 1,071 sealed theorems against total tactic calls and total tactic time, for the
tuned memory search with and without the theorem-level stop (envelopes of confirm-frontier.json), with the budgets
below one call per theorem shaded, the expected proofs of the tuned search on a random subset of the same time, and
one call to each theorem in the order of the forecaster's chance of a first-call proof (posthoc-simple-baselines.json).
usage: python report/figures.py"""
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
R = Path(__file__).resolve().parents[1]  # the archive root
HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
BLUE, RED, GRAY = "#2f5f8a", "#b03a2e", "#8a8a8a"


def bits_points(seeds):
    out = []
    for seed in seeds:
        for line in (R / "results" / f"fold-{seed}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("skipped"):
                continue
            mine, base = row["arms"]["memory"], row["arms"]["uniform"]
            if mine["proved"] and base["proved"]:
                out.append((mine["log2Pi"] - mine["log2PiUniform"], math.log2(base["callsAtProof"] / mine["callsAtProof"])))
    return np.array(out)


def fig_bits():
    fig, ax = plt.subplots(figsize=(3.3, 2.7))
    ex, co = bits_points(range(1, 6)), bits_points(range(101, 106))
    ax.scatter(ex[:, 0], ex[:, 1], s=9, color=BLUE, alpha=0.55, linewidths=0, label=f"first round, {len(ex)} theorems")
    ax.scatter(co[:, 0], co[:, 1], s=11, color=RED, alpha=0.75, linewidths=0, marker="s",
               label=f"second round, {len(co)} theorems")
    lo = min(ex[:, 0].min(), co[:, 0].min(), ex[:, 1].min(), co[:, 1].min(), -1)
    hi = max(ex[:, 0].max(), co[:, 0].max(), ex[:, 1].max(), co[:, 1].max())
    ax.plot([lo, hi], [lo, hi], color=GRAY, linewidth=0.7)
    ax.text(hi * 0.66, hi * 0.80, "speed-up = bits", color=GRAY, fontsize=7.5, rotation=38)
    ax.axhline(0, color="#cccccc", linewidth=0.5, zorder=0)
    ax.axvline(0, color="#cccccc", linewidth=0.5, zorder=0)
    ax.set_xlabel("bits the memory adds to the found proof")
    ax.set_ylabel("log$_2$ speed-up in tactic calls")
    ax.legend(frameon=False, fontsize=7, loc="upper left", handletextpad=0.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(HERE / "fig-bits.pdf")
    plt.close(fig)
    return len(ex), len(co)


def steps(points, key):
    pts = sorted(points, key=lambda p: p[key])
    xs, ys, best = [], [], 0
    for p in pts:
        if p["proofs"] > best:
            best = p["proofs"]
            xs.append(p[key])
            ys.append(best)
    return np.array(xs), np.array(ys)


def fig_frontier():
    cf = json.load(open(R / "phase2/out/confirm-frontier.json", encoding="utf-8"))
    n = cf["theorems"]
    stop, tuned = cf["arms"]["lts_tuned_theorem_stop"], cf["arms"]["lts_mem_k16_l0.9"]
    first = min(tuned, key=lambda p: p["seconds"])
    t1, p1 = first["seconds"] / 3600, first["proofs"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for ax, key, scale, xlabel in ((axes[0], "calls", 1.0, "total tactic calls on all 1,071 theorems"),
                                   (axes[1], "seconds", 1 / 3600, "total tactic time on all 1,071 theorems (hours)")):
        for pts, color, label in ((tuned, BLUE, "tuned memory"), (stop, RED, "tuned memory + stopping rule")):
            x, y = steps(pts, key)
            x = x * scale
            xe = np.append(x, x[-1] * 1.6)
            ye = np.append(y, y[-1])
            ax.step(xe, ye, where="post", color=color, linewidth=1.1, label=label)
            ax.plot([x[0], x[0]], [0, y[0]], color=color, linewidth=1.1)
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylim(0, cf["provable_in_graph"] + 3)
        ax.axhline(cf["provable_in_graph"], color="#bbbbbb", linewidth=0.6, linestyle=":")
    axes[0].set_ylabel("theorems proved")
    lo_calls, hi_calls = 0.1 * n, 600 * n * 1.6
    lo_hours, hi_hours = 0.1 * n * 0.05 / 3600, 600 * n * 0.05 / 3600 * 1.6
    axes[0].set_xlim(lo_calls, hi_calls)
    axes[1].set_xlim(lo_hours, hi_hours)
    axes[0].axvspan(lo_calls, n, color="#eeeeee", zorder=0)
    axes[1].axvspan(lo_hours, t1, color="#eeeeee", zorder=0)
    xr = np.geomspace(lo_hours, t1, 50)
    axes[1].plot(xr, p1 * xr / t1, color=GRAY, linestyle="--", linewidth=0.9, label="tuned memory on a random subset")
    sb = json.load(open(R / "phase2/out/posthoc-simple-baselines.json", encoding="utf-8"))["sealed"]
    axes[1].step(sb["budget_hours"], sb["forecast_one_call"], where="post", color="#5b8a3c", linestyle="-.",
                 linewidth=1.0, label="one call each, forecaster's order")
    axes[0].text(0.03, 0.93, "54 provable within two tactics", transform=axes[0].transAxes, fontsize=7, color="#777777")
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    axes[1].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.88))
    for ax, tag in zip(axes, ("a", "b")):
        ax.text(-0.14, 1.02, f"({tag})", transform=ax.transAxes, fontsize=9)
    fig.tight_layout(pad=0.3, w_pad=1.5)
    fig.savefig(HERE / "fig-frontier.pdf")
    plt.close(fig)
    return t1, p1


if __name__ == "__main__":
    print("bits points:", fig_bits())
    print("first call:", fig_frontier())
