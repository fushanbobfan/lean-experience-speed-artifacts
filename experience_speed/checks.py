"""Checks a search result must pass before its numbers are used."""

from __future__ import annotations

import math
from typing import Iterable

from experience_speed.search import Policy, SearchResult


class OrderError(AssertionError):
    pass


class CostError(AssertionError):
    pass


class LeakError(AssertionError):
    pass


def check_levin_order(result: SearchResult, policy: Policy | None = None, tolerance: float = 1e-9) -> None:
    """Levin tree search applies pairs in nondecreasing depth / pi: a child's priority always exceeds its parent's,
    so any decrease means the search took pairs in another order. Without a policy, the distributions the search
    recorded at each state are used."""
    def dist_at(prefix):
        return policy(result.goals_of[prefix]) if policy is not None else result.dists[prefix]

    previous = -math.inf
    for i, (path, tactic, _) in enumerate(result.trace):
        steps = [dist_at(path[:j]).get(path[j], 0.0) for j in range(len(path))] + [dist_at(path).get(tactic, 0.0)]
        log2_pi = sum(math.log2(p) for p in steps) if all(p > 0 for p in steps) else -math.inf
        priority = math.log2(len(path) + 1) - log2_pi
        if priority < previous - tolerance:
            raise OrderError(f"call {i + 1} ({path}, {tactic!r}) has priority 2^{priority:.3f}, below the "
                             f"previous call's 2^{previous:.3f}")
        previous = priority


def check_exact_calls(result: SearchResult) -> None:
    """The cost counts the calls made, up to and including the accepted closing call, and nothing after it."""
    if result.calls != len(result.trace):
        raise CostError(f"calls = {result.calls}, but {len(result.trace)} calls were made")
    closing = [i for i, (_, _, status) in enumerate(result.trace) if status == "closed"]
    if result.proved:
        if not closing or closing[0] != len(result.trace) - 1:
            raise CostError("a proved search must end at its first closing call")
        if result.calls_at_proof != closing[0] + 1:
            raise CostError(f"calls_at_proof = {result.calls_at_proof}, but the proof closed at call {closing[0] + 1}")
    elif closing or result.calls_at_proof is not None:
        raise CostError("an unproved search has no closing call")


def check_no_leak(experience: Iterable, test: Iterable[tuple[str, str]]) -> None:
    """The static experience holds no test theorem and nothing from a test theorem's module."""
    test = list(test)
    test_modules = {module for module, _ in test}
    test_theorems = {theorem for _, theorem in test}
    for item in experience:
        if item.theorem in test_theorems:
            raise LeakError(f"test theorem {item.theorem} is in the experience")
        if item.module in test_modules:
            raise LeakError(f"{item.theorem} comes from test module {item.module}")
