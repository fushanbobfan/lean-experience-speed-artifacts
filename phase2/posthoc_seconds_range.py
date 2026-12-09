"""Post hoc, after the confirm decision (2026-11-14): where H2's seconds-height gain comes from.

The registered seconds grid scales 1 to 600 calls per theorem by 0.05 s per call, so it starts far below the time the
tuned Levin tree search needs for its first call on every theorem (about 1.3 s per theorem: the memory puts aesop and
exact? first). Below that time the tuned search scores 0 by construction, while the theorem-level stop can skip
theorems. This script splits the registered effect at that time, repeats the paired t over folds on the range where
the tuned search can run, and compares the stop with the tuned search on a random subset of theorems at the budgets
below it. It reads the cached fold replays of phase2/study/experiment.py (the arrays the pipeline scored) and writes
nothing; none of this is part of the registration.

  python phase2/posthoc_seconds_range.py      # output kept in phase2/out/posthoc-seconds-range.txt
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "phase2" / "study"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "phase2"))
sys.path.insert(0, str(STUDY))
import evaluate as ev  # noqa: E402

_spec = importlib.util.spec_from_file_location("phase2_experiment", STUDY / "experiment.py")
experiment = importlib.util.module_from_spec(_spec)  # the phase-2 entry point, loaded by path
_spec.loader.exec_module(experiment)

STOP, BASE = "lts_tuned_theorem_stop", "lts_memory_tuned"
GRID = np.array(ev.GRID_PER_THEOREM)  # 1 .. 600 calls per theorem
SPC = experiment.SECONDS_PER_CALL  # 0.05 s per call: the registered seconds scale
TOP = 600 * SPC  # top of the registered seconds grid, per theorem


def pts(arr):
    return [(float(arr[j, :, 2].sum()), int(arr[j, :, 0].sum())) for j in range(arr.shape[0])]


def env(arr, budgets):
    return ev.envelope(pts(arr), budgets)


def first_call_time(arr) -> float:
    return min(t for t, _ in pts(arr) if t > 0)  # the setting with 1 call per theorem


def fold_rows(seeds):
    rows = []
    for seed in seeds:
        out = experiment.fold_replay(seed)
        n = len(out["_meta"]["theorems"])
        s, b = out[STOP], out[BASE]
        budgets = GRID * n * SPC
        low = budgets < first_call_time(b)
        es, eb = env(s, budgets), env(b, budgets)
        rows.append({"n": n, "first_per_thm": first_call_time(b) / n, "effect": (es.mean() - eb.mean()) / n,
                     "low_part": (es[low] - eb[low]).sum() / len(budgets) / n,
                     "rest_part": (es[~low] - eb[~low]).sum() / len(budgets) / n, "low_share": low.mean(),
                     "s": s, "b": b})
    return rows


def fair_effect(rows, lo_per_thm):
    out = []
    for r in rows:
        budgets = np.geomspace(lo_per_thm, TOP, 41) * r["n"]
        out.append((env(r["s"], budgets).mean() - env(r["b"], budgets).mean()) / r["n"])
    return np.array(out)


def ttest(d):
    t = stats.ttest_1samp(d, 0.0, alternative="greater")
    return f"mean {d.mean():+.4f}, t {t.statistic:+.2f}, one-sided p {t.pvalue:.6f}, {(d > 0).sum()} of {len(d)} folds > 0"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    print("Effects are in fraction of the fold's theorems, stop minus tuned, as in the registered H2.")
    for stage, seeds in (("explore", experiment.DEV_SEEDS), ("confirm", experiment.TEST_SEEDS)):
        rows = fold_rows(seeds)
        eff = np.array([r["effect"] for r in rows])
        low = np.array([r["low_part"] for r in rows])
        rest = np.array([r["rest_part"] for r in rows])
        first = np.array([r["first_per_thm"] for r in rows])
        print(f"\n{stage}: {len(rows)} folds, {sum(r['n'] for r in rows)} theorems")
        print(f"  tuned search, one call on every theorem: {first.min():.2f} to {first.max():.2f} s per theorem "
              f"(median {np.median(first):.2f}); share of the registered grid below it {np.mean([r['low_share'] for r in rows]):.2f}")
        print(f"    per fold: {' '.join(f'{x:.4f}' for x in first)} s per theorem")
        print(f"  registered effect: {ttest(eff)}")
        print(f"    from budgets below that time: {low.mean():+.4f} ({low.mean() / eff.mean():.0%})")
        print(f"    from budgets above it:        {rest.mean():+.4f}")
        for lo in (float(np.median(first)), 2 * float(np.median(first))):
            print(f"  range {lo:.2f} to {TOP:.0f} s per theorem: {ttest(fair_effect(rows, lo))}")

    rows = fold_rows(experiment.TEST_SEEDS)
    S = np.concatenate([r["s"] for r in rows], axis=1)
    B = np.concatenate([r["b"] for r in rows], axis=1)
    n = S.shape[1]
    t1, p1 = next((t, p) for t, p in sorted(pts(B)) if t > 0)
    print(f"\npooled sealed slice, {n} theorems: tuned search at one call per theorem proves {p1} in {t1 / 3600:.2f} h")
    for frac in (0.1, 0.25, 0.5, 0.75):
        T = frac * t1
        best = max([p for t, p in pts(S) if t <= T] + [0])
        print(f"  {T / 3600:.2f} h: stop {best} proofs; tuned search on a random {frac:.0%} of the theorems "
              f"{frac * p1:.1f} expected")
    budgets = GRID * n * SPC
    es, eb = env(S, budgets), env(B, budgets)
    low = budgets < t1
    print(f"  registered seconds heights: stop {es.mean():.2f}, tuned {eb.mean():.2f}; gap {es.mean() - eb.mean():.2f} "
          f"= {(es[low] - eb[low]).sum() / len(es):.2f} below {t1 / 3600:.2f} h + {(es[~low] - eb[~low]).sum() / len(es):.2f} above")
    fair = np.geomspace(t1, TOP * n, 41)
    print(f"  heights from {t1 / 3600:.2f} h to {TOP * n / 3600:.1f} h: stop {env(S, fair).mean():.2f}, "
          f"tuned {env(B, fair).mean():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
