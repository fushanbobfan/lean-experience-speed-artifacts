"""How the memory's gain grows with the amount of experience, replayed on the depth-two graphs.

For each experience size, Levin tree search with the registered memory proposer (k = 8, lambda = 0.5) runs on every
collected theorem; the experience is a random subset of the 149 registered experience proofs (three draws per size),
or the 149 plus the proofs the registered arms found in the other folds of slices 1 and 2 (never the theorem's own
fold, so never its own module). Reported per size: theorems proved within 512 calls, mean log2 calls over the theorems
some setting proves in the graph (a failure counted as 512), and, over theorems both the setting and the uniform search
prove, the bits the memory removes from the found proof's code against the log2 speed-up (Theorem 4.2 of arXiv
2510.12066 makes the two equal in proper time; the calls are what the search actually spent).

  python phase2/experience_curve.py          # -> phase2/out/experience-curve.json
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "phase2"))

from experience_speed.inputs import experience, slice3_pool  # noqa: E402
from experience_speed.lean_env import MENU  # noqa: E402
from experience_speed.policies import ExperienceItem, Memory, uniform  # noqa: E402
from experience_speed.study import tie_order  # noqa: E402
from evaluate import load_graphs  # noqa: E402
from replay import lts  # noqa: E402

BUDGET = 512
SIZES = (0, 10, 20, 40, 75, 149)
DRAWS = 3


def found_elsewhere() -> list[tuple[int, ExperienceItem]]:
    """(fold, proof) for every proof a registered arm found on slices 1 and 2, one per theorem and tactic list."""
    out, seen = [], set()
    for path in sorted((ROOT / "results").glob("fold-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for arm in ("uniform", "memory", "memory_online", "control"):
                r = row.get("arms", {}).get(arm)
                if r and r.get("proof"):
                    key = (row["theorem"], tuple(r["proof"]))
                    if key not in seen:
                        seen.add(key)
                        out.append((row["seed"], ExperienceItem(row["theorem"], row["module"], row["goal"],
                                                                tuple(r["proof"]), "found")))
    return out


def log2_pi(proof: tuple[int, ...], graph, policy) -> float:
    total, si = 0.0, 0
    for ti in proof:
        p = policy(graph.states[si]["goals"]).get(graph.pool[ti], 0.0)
        if p <= 0:
            return -math.inf
        total += math.log2(p)
        rec = graph.states[si]["calls"].get(ti)
        si = rec[1] if rec and rec[0] == "n" else si
    return total


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pool = slice3_pool(MENU)
    items = experience()
    sys.path.insert(0, str(ROOT / "phase2" / "study"))
    from experiment import load_frozen  # the frozen development graphs
    graphs = [g for g in load_frozen(pool) if g.seed is not None]
    extra = found_elsewhere()
    settings: dict[str, object] = {"uniform": None}
    for size in SIZES[1:]:
        for d in range(DRAWS if size < len(items) else 1):
            subset = random.Random(1000 * size + d).sample(items, size) if size < len(items) else items
            settings[f"memory_{size}_draw{d}"] = subset
    results: dict[str, list] = {name: [] for name in settings}
    results["memory_149_plus_other_folds"] = []
    uni = uniform(pool)
    for g in graphs:
        order = tie_order(pool, g.theorem)
        runs = {"uniform": lts(g, uni, BUDGET, order)}
        for name, subset in settings.items():
            if subset is not None:
                runs[name] = lts(g, Memory(pool, subset, 8, 0.5), BUDGET, order)
        more = items + [item for fold, item in extra if fold != g.seed]
        runs["memory_149_plus_other_folds"] = lts(g, Memory(pool, more, 8, 0.5), BUDGET, order)
        for name, run in runs.items():
            results[name].append((g, run))
    provable = {g.theorem for name in results for g, run in results[name] if run.proved}
    base = {g.theorem: run for g, run in results["uniform"]}
    report = {"theorems": len(graphs), "provable_by_some_setting": len(provable), "settings": {}}
    for name, pairs in results.items():
        logs = [math.log2(run.calls if run.proved else BUDGET) for g, run in pairs if g.theorem in provable]
        bits, speed = [], []
        if name != "uniform":
            subset = settings.get(name, None)
            exp = subset if isinstance(subset, list) else None
            for g, run in pairs:
                b = base[g.theorem]
                if run.proved and b.proved:
                    mem = Memory(pool, exp if exp is not None else items + [i for f, i in extra if f != g.seed], 8, 0.5)
                    bits.append(log2_pi(run.proof, g, mem) - log2_pi(run.proof, g, uni))
                    speed.append(math.log2(b.calls / run.calls))
        report["settings"][name] = {
            "proved": sum(run.proved for _, run in pairs), "mean_log2_calls": statistics.fmean(logs) if logs else None,
            "both_proved": len(bits), "mean_bits_removed": statistics.fmean(bits) if bits else None,
            "mean_log2_speedup": statistics.fmean(speed) if speed else None}
    out = ROOT / "phase2" / "out"
    out.mkdir(parents=True, exist_ok=True)
    (out / "experience-curve.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for name, v in report["settings"].items():
        print(f"{name:30s} proved {v['proved']:4d}  mean log2 calls {v['mean_log2_calls']:.3f}  "
              + (f"bits {v['mean_bits_removed']:.2f} vs log2 speed-up {v['mean_log2_speedup']:.2f} "
                 f"(n {v['both_proved']})" if v["mean_bits_removed"] is not None else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
