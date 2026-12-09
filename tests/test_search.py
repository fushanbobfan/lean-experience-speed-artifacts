"""Levin tree search: the order of calls and the proof it returns."""

from __future__ import annotations

import heapq
import math

import pytest

from experience_speed.checks import OrderError, check_levin_order
from experience_speed.search import Outcome, SearchResult, levin_tree_search
from fake_env import CLOSED, FakeEnv, child, guided_policy, make_env, uniform_policy


def test_known_tree_guided_calls():
    # Priorities (depth / path probability): (,a) 1.67, (,b) 3.33, (a,a) 6.67, (b,a) 7.41: four calls,
    # and the proof is b then a.
    result = levin_tree_search(make_env(), guided_policy, budget=50)
    assert result.proved
    assert result.proof == ("b", "a")
    assert result.calls_at_proof == 4
    assert result.calls == 4
    assert [(path, tactic) for path, tactic, _ in result.trace] == [((), "a"), ((), "b"), (("a",), "a"), (("b",), "a")]
    assert result.log2_pi_proof == pytest.approx(math.log2(0.3 * 0.9))
    check_levin_order(result, guided_policy)


def test_known_tree_uniform_calls():
    # All root pairs cost 3 and all depth-2 pairs 18; ties go by insertion order, so (a,c) is the sixth call.
    result = levin_tree_search(make_env(), uniform_policy, budget=50)
    assert result.proved
    assert result.proof == ("a", "c")
    assert result.calls_at_proof == 6
    check_levin_order(result, uniform_policy)


def test_budget_stops_the_search():
    result = levin_tree_search(make_env(), uniform_policy, budget=5)
    assert not result.proved
    assert result.calls == 5
    assert result.calls_at_proof is None


def test_duplicate_state_is_not_expanded_twice():
    env = FakeEnv(("G",), {((), "a"): child("H"), ((), "b"): child("H"), (("a",), "c"): CLOSED,
                          (("b",), "c"): CLOSED})
    policy = lambda goals: {"a": 0.5, "b": 0.4, "c": 0.1}
    result = levin_tree_search(env, policy, budget=50)
    expanded_from_b = [entry for entry in result.trace if entry[0] == ("b",)]
    assert expanded_from_b == []
    assert result.proof == ("a", "c")


def test_timeout_counts_as_one_failed_call():
    env = FakeEnv(("G",), {((), "a"): Outcome("timeout", seconds=60.0), ((), "b"): CLOSED})
    result = levin_tree_search(env, lambda goals: {"a": 0.9, "b": 0.1}, budget=10)
    assert result.proved and result.calls_at_proof == 2
    assert result.timeouts == 1
    assert result.seconds == pytest.approx(60.0)


def test_order_breaks_ties():
    # Under the uniform proposer every root pair ties; with order c, b, a, the search tries c and b first, reaches
    # (b, a) before (a, c), and closes there.
    result = levin_tree_search(make_env(), uniform_policy, budget=50, order=["c", "b", "a"])
    assert [(p, t) for p, t, _ in result.trace][:3] == [((), "c"), ((), "b"), ((), "a")]
    assert result.proof == ("b", "a")
    check_levin_order(result, uniform_policy)


def fifo_search(env, policy, budget) -> SearchResult:
    """A planted defect: breadth-first order (first in, first out) passed off as Levin tree search."""
    queue = [((), tactic) for tactic in policy(env.root_goals())]
    goals_of = {(): env.root_goals()}
    trace = []
    while queue and len(trace) < budget:
        path, tactic = queue.pop(0)
        outcome = env.apply(path, tactic)
        trace.append((path, tactic, outcome.status))
        if outcome.status == "closed":
            return SearchResult(True, len(trace), len(trace), path + (tactic,), None, trace, 0, 0.0, goals_of)
        if outcome.status == "child":
            goals_of[path + (tactic,)] = outcome.goals
            queue.extend((path + (tactic,), t) for t in policy(outcome.goals))
    return SearchResult(False, len(trace), None, None, None, trace, 0, 0.0, goals_of)


def test_fifo_order_is_rejected():
    result = fifo_search(make_env(), guided_policy, budget=50)
    with pytest.raises(OrderError):
        check_levin_order(result, guided_policy)
