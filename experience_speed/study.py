"""One fold of the study: each test theorem is posed once and searched by all four arms, in the fold's test order.

Seeds are folds: explore seeds 1-5 are the folds of slice 1, confirm seeds 101-105 those of slice 2. A fold's test
sequence is its modules in the fold's shuffled order, and each module's theorems in source order; the theorems of a
module share one Lean session. The experience is fixed for every fold: the proofs a uniform search found on slice 3,
whose modules are disjoint from both test slices. The online arm's experience also grows with the proofs it finds
along the test sequence. Every arm breaks ties in the same per-theorem shuffle of the pool. Results go to a store,
one line per theorem, so an interrupted fold resumes where it stopped.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from experience_speed.checks import check_exact_calls, check_levin_order, check_no_leak
from experience_speed.folds import module_folds
from experience_speed.metrics import compressed_bytes, mean_log2_calls, proved_fraction
from experience_speed.policies import ExperienceItem, Memory, RandomNeighbors, stable_seed, uniform
from experience_speed.search import Outcome, levin_tree_search, state_key

ARMS = ("uniform", "memory", "memory_online", "control")
FOLD_SEED = 20261022
PILOT_SEED = 1022
PILOT_SIZE = 30
FOLDS = 5
BUDGETS = (64, 128, 256, 512)


@dataclass(frozen=True)
class Theorem:
    module: str
    declaration: str
    line: int
    goal: str
    tactics: tuple[str, ...]

    @property
    def id(self) -> str:
        return f"{self.module}:{self.declaration}"


def load_theorems(path: Path) -> list[Theorem]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("done") or not row.get("posable") or not row.get("goal"):
            continue
        out.append(Theorem(row["module"], row["declaration"], int(row["line"]), row["goal"], tuple(row["tactics"])))
    return out


def load_found(path: Path) -> list[ExperienceItem]:
    """The proofs a uniform search found on the experience slice."""
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("proof"):
            items.append(ExperienceItem(row["theorem"], row["module"], row["goal"], tuple(row["proof"]),
                                        "experience"))
    return items


def human_items(theorems: list[Theorem]) -> list[ExperienceItem]:
    return [ExperienceItem(t.id, t.module, t.goal, t.tactics, "human") for t in theorems]


def fold_of(seed: int) -> tuple[int, int]:
    """(slice, fold index) of a seed."""
    if 1 <= seed <= FOLDS:
        return 1, seed - 1
    if 101 <= seed <= 100 + FOLDS:
        return 2, seed - 101
    raise ValueError(f"seed {seed} is no registered fold")


def pilot_ids(theorems: list[Theorem]) -> set[str]:
    ids = sorted(t.id for t in theorems)
    return set(random.Random(PILOT_SEED).sample(ids, min(PILOT_SIZE, len(ids))))


def split(theorems: list[Theorem], fold: int, exclude: Iterable[str] = ()) -> tuple[list[Theorem], list[Theorem]]:
    """(the slice's theorems outside the fold, the fold's test sequence)."""
    exclude = set(exclude)
    folds = module_folds([t.module for t in theorems], FOLDS, FOLD_SEED)
    order = {module: i for i, module in enumerate(folds[fold])}
    test = sorted((t for t in theorems if t.module in order and t.id not in exclude),
                  key=lambda t: (order[t.module], t.line))
    rest = [t for t in theorems if t.module not in order]
    return rest, test


def tie_order(pool: list[str], theorem_id: str) -> list[str]:
    order = list(pool)
    random.Random(stable_seed("order", theorem_id)).shuffle(order)
    return order


class CachedEnv:
    """All arms on one theorem share its tactic results: each (path, tactic) runs in Lean once."""

    def __init__(self, env: Any) -> None:
        self.env = env
        self.cache: dict[tuple[tuple[str, ...], str], Outcome] = {}

    def root_goals(self) -> tuple[str, ...]:
        return self.env.root_goals()

    def apply(self, path: tuple[str, ...], tactic: str) -> Outcome:
        key = (path, tactic)
        if key not in self.cache:
            self.cache[key] = self.env.apply(path, tactic)
        return self.cache[key]


def summary(result, pool_size: int) -> dict[str, Any]:
    row = {"proved": result.proved, "calls": result.calls, "callsAtProof": result.calls_at_proof,
           "proof": list(result.proof) if result.proof else None, "log2Pi": result.log2_pi_proof,
           "timeouts": result.timeouts, "seconds": round(result.seconds, 3)}
    if result.proof:
        row["log2PiUniform"] = -len(result.proof) * math.log2(pool_size)
    return row


def run_fold(seed: int, arms: dict[str, dict], theorems: list[Theorem], experience: list[ExperienceItem],
             pool: list[str], open_module: Callable[[str, list[Theorem]], Any], store: Path,
             key: Callable = state_key, log: Callable[[str], None] = lambda message: None,
             exclude: set[str] | None = None, only: set[str] | None = None) -> list[dict[str, Any]]:
    """`open_module(module, theorems)` gives an iterable of (declaration, task or None) in source order with a
    `close()`; `exclude` defaults to the pilot theorems on slice 1; `only` restricts the test theorems (the
    pilot)."""
    slice_number, fold = fold_of(seed)
    if exclude is None:
        exclude = pilot_ids(theorems) if slice_number == 1 else set()
    _, test = split(theorems, fold, exclude)
    if only is not None:
        test = [t for t in test if t.id in only]
    check_no_leak(experience, [(t.module, t.id) for t in test])
    memory_cfg, online_cfg, control_cfg = arms["memory"], arms["memory_online"], arms["control"]
    static = Memory(pool, experience, int(memory_cfg["k"]), float(memory_cfg["lambda"]))
    online = Memory(pool, experience, int(online_cfg["k"]), float(online_cfg["lambda"]))
    budget = int(arms["uniform"]["budget_tactic_calls"])
    if any(int(cfg["budget_tactic_calls"]) != budget for cfg in arms.values()):
        raise ValueError("every arm must have the same budget")

    store = Path(store)
    rows: list[dict[str, Any]] = []
    if store.exists():
        rows = [json.loads(l) for l in store.read_text(encoding="utf-8").splitlines() if l.strip()]
    done = {row["theorem"] for row in rows}
    for row in rows:  # replay the online arm's experience in order
        found = row["arms"].get("memory_online", {})
        if found.get("proved"):
            online.add(ExperienceItem(row["theorem"], row["module"], row["goal"], tuple(found["proof"]), "found"))

    position = {t.id: i for i, t in enumerate(test)}

    def write(row: dict[str, Any]) -> None:
        with store.open("a", encoding="utf-8", newline="\n") as sink:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
        rows.append(row)

    pending = [t for t in test if t.id not in done]
    for module, group in itertools.groupby(pending, key=lambda t: t.module):
        group = list(group)
        by_name = {t.declaration: t for t in group}
        runner = open_module(module, group)
        try:
            for declaration, task in runner:
                theorem = by_name[declaration]
                head = {"seed": seed, "position": position[theorem.id], "theorem": theorem.id,
                        "module": theorem.module, "goal": theorem.goal, "testSize": len(test)}
                if task is None:
                    write(head | {"skipped": "not posed in the run", "arms": {}})
                    log(f"[{head['position'] + 1}/{len(test)}] {theorem.id}: skipped")
                    continue
                env = CachedEnv(task)
                order = tie_order(pool, theorem.id)
                policies = {"uniform": uniform(pool), "memory": static, "memory_online": online,
                            "control": RandomNeighbors(pool, experience, int(control_cfg["k"]),
                                                       float(control_cfg["lambda"]), seed, theorem.id)}
                results: dict[str, dict[str, Any]] = {}
                try:
                    for arm in ARMS:
                        result = levin_tree_search(env, policies[arm], budget, key=key, order=order)
                        check_exact_calls(result)
                        check_levin_order(result)
                        results[arm] = summary(result, len(pool))
                finally:
                    task.close()
                found = results["memory_online"]
                if found["proved"]:
                    online.add(ExperienceItem(theorem.id, theorem.module, theorem.goal, tuple(found["proof"]),
                                              "found"))
                write(head | {"poolSize": len(pool), "leanCalls": len(env.cache),
                              "replayFailures": getattr(task, "replay_failures", 0), "arms": results})
                log(f"[{head['position'] + 1}/{len(test)}] {theorem.id}: " +
                    ", ".join(f"{a} {r['callsAtProof']}" for a, r in results.items()))
        finally:
            runner.close()
    rows.sort(key=lambda row: row["position"])
    return rows


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 3 or statistics.pstdev(xs) == 0 or statistics.pstdev(ys) == 0:
        return math.nan
    return statistics.correlation(xs, ys)


def fold_metrics(rows: list[dict[str, Any]], arm: str, budget: int, experience_text: str | None = None) -> dict:
    skipped = sum(1 for row in rows if row.get("skipped"))
    rows = [row for row in rows if not row.get("skipped")]
    calls = {row["theorem"]: row["arms"][arm]["callsAtProof"] for row in rows}
    analysis = [row["theorem"] for row in rows
                if any(r["callsAtProof"] is not None and r["callsAtProof"] <= budget for r in row["arms"].values())]
    size = rows[0]["testSize"] if rows else 0
    second = {row["theorem"] for row in rows if row["position"] >= size / 2}
    metrics = {"mean_log2_calls": mean_log2_calls(calls, budget, analysis),
               "mean_log2_calls_second_half": mean_log2_calls(calls, budget, [t for t in analysis if t in second]),
               "proved_fraction": proved_fraction(calls, budget),
               "analysis_size": len(analysis), "test_size": len(rows), "skipped": skipped,
               "timeouts": sum(row["arms"][arm]["timeouts"] for row in rows),
               "seconds": sum(row["arms"][arm]["seconds"] for row in rows)}
    for cap in BUDGETS:
        if cap <= budget:
            metrics[f"proved_fraction_{cap}"] = proved_fraction(calls, cap)
    if arm != "uniform":
        removed, speedups, shared = [], [], []
        base_bytes = compressed_bytes(experience_text) if experience_text else None
        for row in rows:
            mine, base = row["arms"][arm], row["arms"]["uniform"]
            if mine["proved"] and base["proved"]:
                removed.append(mine["log2Pi"] - mine["log2PiUniform"])
                speedups.append(math.log2(base["callsAtProof"] / mine["callsAtProof"]))
                if experience_text:
                    proof = "\n".join(mine["proof"]) + "\n"
                    shared.append(8.0 * (compressed_bytes(proof) - compressed_bytes(experience_text + proof)
                                         + base_bytes))
        metrics["both_proved"] = len(removed)
        metrics["mean_bits_removed"] = statistics.fmean(removed) if removed else math.nan
        metrics["mean_log2_speedup"] = statistics.fmean(speedups) if speedups else math.nan
        metrics["corr_bits_speedup"] = pearson(removed, speedups)
        if experience_text:
            metrics["mean_shared_bits"] = statistics.fmean(shared) if shared else math.nan
    return metrics


def experience_text(experience: list[ExperienceItem]) -> str:
    return "".join("\n".join(item.tactics) + "\n" for item in experience)
