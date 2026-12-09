"""Post hoc, after the confirm decision (2026-12-02): simple ways to choose which theorems to start when the total
tactic time is too short for one call on every theorem.

In that range the theorem-level stop can only score by choosing theorems (posthoc_seconds_range.py). This script asks
how much of that choice a simple ranking already makes: the tuned search gives one call to each theorem in a fixed
order until the time runs out, with the order from the theorem-level forecaster's chance of a proof at the first call
(highest first), from the length of the goal text (shortest first), or uniformly random (2,000 random orders under
the same rule), beside a random subset whose expected first-call time equals the budget. It scores every ordering at
the registered seconds budgets below the tuned search's time for one call on every theorem, pooled over the
development folds and over the sealed folds, beside the stop's envelope. It reads the cached fold replays and the same
forecaster functions as phase2/study/experiment.py, writes phase2/out/posthoc-simple-baselines.json, and is not part of
any registration.

  python phase2/posthoc_simple_baselines.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "phase2" / "study"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "phase2"))
sys.path.insert(0, str(STUDY))
import evaluate as ev  # noqa: E402

_spec = importlib.util.spec_from_file_location("phase2_experiment", STUDY / "experiment.py")
experiment = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(experiment)

STOP, BASE = "lts_tuned_theorem_stop", "lts_memory_tuned"
GRID = np.array(ev.GRID_PER_THEOREM)
SPC = experiment.SECONDS_PER_CALL
RANDOM_ORDERS = 2000  # uniformly random orders, seed 0, scored with the same prefix rule as the fixed orders


def fold_items(seed, rows, feats):
    """Per theorem of the fold: proved at one call, seconds of that call, forecast chance at one call, goal length."""
    import offline_budget as ob
    from experience_speed.lean_env import MENU
    from experience_speed.inputs import slice3_pool
    from experience_speed.tfidf import TfidfIndex
    out = experiment.fold_replay(seed)
    names = out["_meta"]["theorems"]
    base, stop = out[BASE], out[STOP]
    assert np.all(base[0, :, 1] <= 1) and np.all(base[0, :, 1] >= 1), "setting 0 is one call per theorem"
    _, _, test = experiment.fold_graphs(seed, slice3_pool(MENU))
    goal = {g.theorem: g for g in test}
    feats = dict(feats)
    if seed in experiment.TEST_SEEDS:
        found = [r for r in ob.load_found(3) + ob.load_found(4) if r.get("proof")]
        index = TfidfIndex()
        for r in found:
            index.add(r["goal"])
        for name in names:
            g = goal[name]
            feats[name] = ob.features(g.goal, g.module, index, found)
    hz = ev.theorem_forecaster(rows, feats, exclude_seed=seed)
    chance = np.array([float(hz.hazards(feats[name])[0]) for name in names])
    length = np.array([len(goal[name].goal) for name in names])
    return {"proved1": base[0, :, 0] > 0, "sec1": base[0, :, 2].astype(float), "chance": chance, "length": length,
            "stop": stop, "base": base}


def prefix_proofs(order, proved, sec, budget):
    cum = np.cumsum(sec[order])
    k = int(np.searchsorted(cum, budget + 1e-9, side="right"))
    return int(proved[order][:k].sum())


def pooled(items):
    proved = np.concatenate([x["proved1"] for x in items])
    sec = np.concatenate([x["sec1"] for x in items])
    chance = np.concatenate([x["chance"] for x in items])
    length = np.concatenate([x["length"] for x in items])
    S = np.concatenate([x["stop"] for x in items], axis=1)
    n = len(proved)
    t1, p1 = float(sec.sum()), int(proved.sum())
    budgets = GRID * n * SPC
    gray = budgets[budgets < t1]
    stop_pts = [(float(S[j, :, 2].sum()), int(S[j, :, 0].sum())) for j in range(S.shape[0])]
    stop = ev.envelope(stop_pts, gray)
    by_chance = np.array([prefix_proofs(np.argsort(-chance, kind="stable"), proved, sec, b) for b in gray])
    by_length = np.array([prefix_proofs(np.argsort(length, kind="stable"), proved, sec, b) for b in gray])
    rng = np.random.default_rng(0)
    perms = [rng.permutation(n) for _ in range(RANDOM_ORDERS)]
    by_random = np.array([np.mean([prefix_proofs(p, proved, sec, b) for p in perms]) for b in gray])
    proportional = p1 * gray / t1  # a random subset whose expected first-call time equals the budget
    return {"theorems": n, "first_call_hours": t1 / 3600, "first_call_proofs": p1, "gray_budgets": len(gray),
            "budget_hours": [float(b / 3600) for b in gray], "stop": [int(v) for v in stop],
            "forecast_one_call": [int(v) for v in by_chance], "shortest_one_call": [int(v) for v in by_length],
            "random_order_one_call": [float(v) for v in by_random],
            "proportional_subset_expected_time": [float(v) for v in proportional],
            "mean": {"stop": float(np.mean(stop)), "forecast_one_call": float(by_chance.mean()),
                     "shortest_one_call": float(by_length.mean()), "random_order_one_call": float(by_random.mean()),
                     "proportional_subset_expected_time": float(proportional.mean())}}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    rows, feats = ev.theorem_forecaster_data()
    result = {}
    for stage, seeds in (("development", experiment.DEV_SEEDS), ("sealed", experiment.TEST_SEEDS)):
        r = pooled([fold_items(s, rows, feats) for s in seeds])
        result[stage] = r
        m = r["mean"]
        print(f"{stage}: {r['theorems']} theorems; one call on every theorem takes {r['first_call_hours']:.2f} h and "
              f"proves {r['first_call_proofs']}; {r['gray_budgets']} registered budgets below that")
        print(f"  mean proofs over those budgets: stop {m['stop']:.2f}, forecast order with one call each "
              f"{m['forecast_one_call']:.2f}, shortest goal first {m['shortest_one_call']:.2f}, random order "
              f"{m['random_order_one_call']:.2f}, proportional subset {m['proportional_subset_expected_time']:.2f}")
        for i in (0, len(r["stop"]) // 2, len(r["stop"]) - 1):
            print(f"  {r['budget_hours'][i]:.3f} h: stop {r['stop'][i]}, forecast {r['forecast_one_call'][i]}, "
                  f"shortest {r['shortest_one_call'][i]}, random order {r['random_order_one_call'][i]:.1f}")
    out = ROOT / "phase2" / "out" / "posthoc-simple-baselines.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
