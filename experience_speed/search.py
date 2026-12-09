"""Levin tree search over (state, tactic) pairs.

The pair whose child minimizes depth / pi is applied next, where pi is the product of the proposer's probabilities
along the path (Orseau, Lelis, Lattimore and Weber, 2018). Each application is one tactic call, the unit of cost.
Ties go by insertion order, and a state's tactics are inserted in the order given (by default the policy's order);
the study gives every arm the same per-theorem shuffle of the pool, so a uniform proposer carries no ordering prior.
A state whose goals were already reached is not expanded again. A call that times out counts as one failed call.
"""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass, field
from typing import Callable, Protocol

Path = tuple[str, ...]
Policy = Callable[[tuple[str, ...]], dict[str, float]]
STATUSES = ("child", "closed", "failed", "timeout")


@dataclass(frozen=True)
class Outcome:
    status: str
    goals: tuple[str, ...] = ()
    seconds: float = 0.0

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"unknown status {self.status!r}")


class Env(Protocol):
    def root_goals(self) -> tuple[str, ...]: ...

    def apply(self, path: Path, tactic: str) -> Outcome: ...


@dataclass
class SearchResult:
    proved: bool
    calls: int
    calls_at_proof: int | None
    proof: Path | None
    log2_pi_proof: float | None
    trace: list[tuple[Path, str, str]]
    timeouts: int
    seconds: float
    goals_of: dict[Path, tuple[str, ...]] = field(default_factory=dict)
    dists: dict[Path, dict[str, float]] = field(default_factory=dict)


def state_key(goals: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(goals)


def levin_tree_search(env: Env, policy: Policy, budget: int,
                      key: Callable[[tuple[str, ...]], object] = state_key,
                      order: list[str] | None = None) -> SearchResult:
    if budget < 0:
        raise ValueError("budget must be nonnegative")
    root = tuple(env.root_goals())
    goals_of: dict[Path, tuple[str, ...]] = {(): root}
    log2_pi: dict[Path, float] = {(): 0.0}
    dist_of: dict[Path, dict[str, float]] = {}
    seen = {key(root)}
    counter = itertools.count()
    frontier: list[tuple[float, int, Path, str]] = []
    rank = {t: i for i, t in enumerate(order)} if order is not None else None

    def push(path: Path) -> None:
        depth = len(path) + 1
        dist_of[path] = policy(goals_of[path])
        tactics = list(dist_of[path])
        if rank is not None:
            tactics.sort(key=lambda t: rank.get(t, len(rank)))
        for tactic in tactics:
            p = dist_of[path][tactic]
            if p > 0:
                priority = math.log2(depth) - (log2_pi[path] + math.log2(p))
                heapq.heappush(frontier, (priority, next(counter), path, tactic))

    push(())
    trace: list[tuple[Path, str, str]] = []
    timeouts = 0
    seconds = 0.0
    while frontier and len(trace) < budget:
        _, _, path, tactic = heapq.heappop(frontier)
        outcome = env.apply(path, tactic)
        trace.append((path, tactic, outcome.status))
        seconds += outcome.seconds
        if outcome.status == "timeout":
            timeouts += 1
            continue
        if outcome.status == "failed":
            continue
        step = math.log2(dist_of[path][tactic])
        if outcome.status == "closed":
            proof = path + (tactic,)
            return SearchResult(True, len(trace), len(trace), proof, log2_pi[path] + step, trace, timeouts,
                                seconds, goals_of, dist_of)
        child = path + (tactic,)
        if key(outcome.goals) in seen:
            continue
        seen.add(key(outcome.goals))
        goals_of[child] = tuple(outcome.goals)
        log2_pi[child] = log2_pi[path] + step
        push(child)
    return SearchResult(False, len(trace), None, None, None, trace, timeouts, seconds, goals_of, dist_of)


def path_log2_pi(path: Path, goals_of: dict[Path, tuple[str, ...]], policy: Policy) -> float:
    """log2 of the probability the policy gives the path, from the goals recorded along it."""
    total = 0.0
    for i, tactic in enumerate(path):
        p = policy(goals_of[path[:i]]).get(tactic, 0.0)
        if p <= 0:
            return -math.inf
        total += math.log2(p)
    return total
