"""How good the forecaster is, out of fold, against the memory proposer: at every expanded state that some tactic
closes, the rank of the first closing tactic when tactics are tried in the forecaster's order, in the memory's order,
and in the registered per-theorem shuffle; and how well the forecaster tells closing pairs from the rest (AUC, log
loss in bits per pair).

The rank is what Levin tree search pays at that state, so log2 of the rank ratio is the speed-up an ordering buys
there; the bits the forecaster adds about where the closing tactic is (log2 of the probability ratio it and the memory
give the closing tactic, normalized over the state) is the information side of "information is speed".

  python phase2/forecaster_quality.py
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "phase2"))

from experience_speed.inputs import experience, slice3_pool  # noqa: E402
from experience_speed.lean_env import MENU  # noqa: E402
from experience_speed.policies import Memory  # noqa: E402
from experience_speed.study import tie_order  # noqa: E402
from evaluate import K, LAMBDA, Context, below_normal, expanded, fit, load_graphs, predict  # noqa: E402
from forecast import build_vocab  # noqa: E402


def first_rank(order: list[int], closing: set[int]) -> int:
    for r, t in enumerate(order, 1):
        if t in closing:
            return r
    return len(order) + 1


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    below_normal()
    t0 = time.time()
    pool = slice3_pool(MENU)
    memory = Memory(pool, experience(), K, LAMBDA)
    graphs = [g for g in load_graphs(1, pool) + load_graphs(2, pool) if g.seed is not None]
    base = Context(pool, memory, [])
    folds = sorted({g.seed for g in graphs})
    preds = {}
    for f in folds:
        train = [g for g in graphs if g.seed != f]
        fctx = base.with_vocab(build_vocab([g.goal for g in train]))
        model = fit(train, fctx, seed=f)
        for g in graphs:
            if g.seed == f:
                preds[g.theorem] = predict(model, g, fctx)
    ctx = base
    ys, ps, mem_ps, depth = [], [], [], []
    ranks = {"forecaster": [], "memory": [], "shuffle": []}
    bits = []
    for g in graphs:
        shuffle = [pool.index(t) for t in tie_order(pool, g.theorem)]
        for si, s in enumerate(g.states):
            if not expanded(g, si):
                continue
            q = preds[g.theorem][si]["close"]
            dist = ctx.dist(s["goals"])
            m = np.array([dist[t] for t in pool])
            closing = {ti for ti, rec in s["calls"].items() if rec[0] == "c"}
            for ti in range(len(pool)):
                ys.append(int(ti in closing))
                ps.append(float(q[ti]))
                mem_ps.append(float(m[ti]))
                depth.append(s["depth"])
            if closing:
                rank_of = {t: r for r, t in enumerate(shuffle)}
                ranks["forecaster"].append(first_rank(sorted(range(len(pool)), key=lambda t: (-q[t], rank_of[t])),
                                                      closing))
                ranks["memory"].append(first_rank(sorted(range(len(pool)), key=lambda t: (-m[t], rank_of[t])),
                                                  closing))
                ranks["shuffle"].append(first_rank(shuffle, closing))
                qn = q / q.sum()
                bits.append(math.log2(sum(qn[t] for t in closing)) - math.log2(sum(m[t] for t in closing)))
    ys, ps, mem_ps, depth = map(np.array, (ys, ps, mem_ps, depth))
    report = {"graphs": len(graphs), "pairs": int(len(ys)), "closing_pairs": int(ys.sum()),
              "auc_forecaster": float(roc_auc_score(ys, ps)), "auc_memory": float(roc_auc_score(ys, mem_ps)),
              "logloss_bits_per_pair": float(-np.mean(ys * np.log2(np.clip(ps, 1e-9, 1)) +
                                                      (1 - ys) * np.log2(np.clip(1 - ps, 1e-9, 1)))),
              "base_rate": float(ys.mean()), "closable_states": len(ranks["shuffle"])}
    for name, r in ranks.items():
        report[f"mean_log2_rank_{name}"] = statistics.fmean(math.log2(x) for x in r) if r else None
        report[f"median_rank_{name}"] = statistics.median(r) if r else None
    report["mean_bits_forecaster_over_memory"] = statistics.fmean(bits) if bits else None
    for d in (0, 1):
        mask = depth == d
        if ys[mask].sum() and ys[mask].sum() < mask.sum():
            report[f"auc_forecaster_depth{d}"] = float(roc_auc_score(ys[mask], ps[mask]))
            report[f"auc_memory_depth{d}"] = float(roc_auc_score(ys[mask], mem_ps[mask]))
    out = ROOT / "phase2" / "out"
    out.mkdir(parents=True, exist_ok=True)
    (out / "forecaster-quality.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for k, v in report.items():
        print(f"{k:36s} {v}")
    print(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
