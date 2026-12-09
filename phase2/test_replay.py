"""Checks of the replayed searches on small hand-built graphs.

  python -m pytest -q phase2/test_replay.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "phase2"))

from experience_speed.search import Outcome, levin_tree_search  # noqa: E402
from replay import Graph, lts, lts_indexed, luby, luby_sequence, pandora, stop_at  # noqa: E402

POOL = ["a", "b", "c", "d"]


def graph(states: list[dict]) -> Graph:
    return Graph("T", "M", "goal", POOL, states)


def toy() -> Graph:
    """Root: a fails, b makes state 1, c fails, d fails. State 1: a fails, b fails, c closes, d fails."""
    return graph([
        {"goals": ("g0",), "depth": 0, "via": [], "calls": {0: ("f", -1, 0.1), 1: ("n", 1, 0.2), 2: ("f", -1, 0.3),
                                                            3: ("f", -1, 0.4)}},
        {"goals": ("g1",), "depth": 1, "via": [1], "calls": {0: ("f", -1, 1.0), 1: ("f", -1, 1.0), 2: ("c", -1, 2.0),
                                                             3: ("f", -1, 1.0)}},
    ])


class GraphEnv:
    """The registered search's environment interface over a hand-built graph."""

    def __init__(self, g: Graph) -> None:
        self.g = g
        self.state_of = {(): 0}

    def root_goals(self):
        return self.g.states[0]["goals"]

    def apply(self, path, tactic):
        si = self.state_of[path]
        code, nxt, sec = self.g.states[si]["calls"][POOL.index(tactic)]
        if code == "n":
            self.state_of[path + (tactic,)] = nxt
            return Outcome("child", self.g.states[nxt]["goals"], sec)
        return Outcome({"c": "closed", "f": "failed", "t": "timeout"}[code], (), sec)


def skewed(goals):
    return {"a": 0.1, "b": 0.4, "c": 0.4, "d": 0.1}


def test_lts_replay_matches_registered_search():
    for policy in (lambda goals: {t: 0.25 for t in POOL}, skewed):
        for order in (POOL, list(reversed(POOL))):
            g = toy()
            ours = lts(g, policy, 50, order, world="full")
            theirs = levin_tree_search(GraphEnv(g), policy, 50, order=order)
            assert ours.proved == theirs.proved
            assert ours.calls == theirs.calls
            assert [POOL[t] for _, t, _ in ours.trace] == [t for _, t, _ in theirs.trace]


def test_lts_uniform_finishes_the_root_before_going_deeper():
    run = lts(toy(), lambda goals: {t: 0.25 for t in POOL}, 50, POOL)
    assert run.proved and run.calls == 4 + 3  # all four root calls, then a, b, c at state 1
    assert math.isclose(run.seconds, 0.1 + 0.2 + 0.3 + 0.4 + 1.0 + 1.0 + 2.0)


def test_depth2_world_does_not_expand_unexpanded_states():
    g = toy()
    g.states[1]["calls"] = {2: ("c", -1, 2.0)}  # a partly known state: not expandable in the depth-two world
    run = lts(g, lambda goals: {t: 0.25 for t in POOL}, 50, POOL)
    assert not run.proved and run.calls == 4


def test_a_complete_state_at_depth_two_stays_out_of_the_depth2_world():
    """Extra calls the registered reruns leave at a deeper state must not change the graph a search sees."""
    g = toy()
    g.states[1]["calls"][2] = ("n", 2, 0.5)  # state 1's closer now makes state 2 instead
    g.states.append({"goals": ("g2",), "depth": 2, "via": [1, 2],
                     "calls": {0: ("c", -1, 0.1), 1: ("f", -1, 0.1), 2: ("f", -1, 0.1), 3: ("f", -1, 0.1)}})
    assert not g.expandable(2, "depth2") and g.expandable(2, "full")
    assert not lts(g, lambda goals: {t: 0.25 for t in POOL}, 50, POOL).proved
    assert lts(g, lambda goals: {t: 0.25 for t in POOL}, 50, POOL, world="full").proved


def forecast_from(table):
    def forecast(g, si, path):
        return table[si]
    return forecast


def test_pandora_opens_highest_ratio_first_and_stops_below_lam():
    g = toy()
    table = {0: {0: (0.01, 1.0), 1: (0.5, 2.0), 2: (0.02, 1.0), 3: (0.001, 1.0)},
             1: {0: (0.05, 1.0), 1: (0.01, 1.0), 2: (0.6, 1.0), 3: (0.02, 1.0)}}
    run = pandora(g, forecast_from(table), lam=0.03, budget=50)
    assert run.proved
    assert [(si, ti) for si, ti, _ in run.trace] == [(0, 1), (1, 2)]
    # with lam above every ratio nothing is opened
    assert pandora(g, forecast_from(table), lam=0.7, budget=50).calls == 0
    # a closing pair below lam is never reached: the search stops first
    table[1][2] = (0.02, 1.0)
    run = pandora(g, forecast_from(table), lam=0.03, budget=50)
    assert not run.proved and [(si, ti) for si, ti, _ in run.trace] == [(0, 1), (1, 0)]


def test_pandora_with_a_fifo_order_would_differ():
    """A planted defect: a search that opens boxes in insertion order is not the Pandora rule."""
    g = toy()
    table = {0: {0: (0.01, 1.0), 1: (0.5, 2.0), 2: (0.02, 1.0), 3: (0.001, 1.0)},
             1: {0: (0.05, 1.0), 1: (0.01, 1.0), 2: (0.6, 1.0), 3: (0.02, 1.0)}}
    run = pandora(g, forecast_from(table), lam=1e-6, budget=50)
    fifo = [(0, 0), (0, 1)]
    assert [(si, ti) for si, ti, _ in run.trace][:2] != fifo


def test_bayes_rule_without_spread_is_the_pandora_rule():
    from replay import pandora_bayes
    g = toy()
    table = {0: {0: (0.01, 1.0), 1: (0.5, 2.0), 2: (0.02, 1.0), 3: (0.001, 1.0)},
             1: {0: (0.05, 1.0), 1: (0.01, 1.0), 2: (0.6, 1.0), 3: (0.02, 1.0)}}
    close = lambda si, ti: table[si][ti][0]
    for lam in (1e-6, 0.004, 0.03, 0.2):
        a = pandora(g, forecast_from(table), lam, 50)
        b = pandora_bayes(g, forecast_from(table), close, lam, 50, sd=0.0)
        assert (a.proved, a.calls, a.trace) == (b.proved, b.calls, b.trace)


def test_failures_make_the_bayes_rule_stop_sooner():
    from replay import Hardness, pandora_bayes
    h = Hardness(2.0)
    before = h.adjust(0.1)
    for _ in range(10):
        h.fail(0.3)
    assert h.adjust(0.1) < before / 2
    g = toy()
    table = {0: {0: (0.3, 1.0), 1: (0.05, 1.0), 2: (0.3, 1.0), 3: (0.3, 1.0)},
             1: {0: (0.01, 1.0), 1: (0.01, 1.0), 2: (0.04, 1.0), 3: (0.01, 1.0)}}
    close = lambda si, ti: table[si][ti][0]
    plain = pandora(g, forecast_from(table), 0.03, 50)
    bayes = pandora_bayes(g, forecast_from(table), close, 0.03, 50, sd=2.0)
    assert plain.proved and not bayes.proved and bayes.calls < plain.calls


def test_split_rule_follows_the_memory_within_a_state_and_the_forecaster_across_states():
    from replay import pandora_split
    g = toy()
    v = {0: 0.2, 1: 0.9}
    w = {0: [0.4, 0.3, 0.2, 0.1], 1: [0.1, 0.1, 0.7, 0.1]}
    expand = lambda ti: (0.3, 2.0) if ti == 1 else (0.0, 1.0)  # tactic b's child is promising
    run = pandora_split(g, v.__getitem__, w.__getitem__, expand, lam=0.05, budget=50)
    # root closing index for a: 0.2 * 0.4 = 0.08; expanding b: 0.3 / 2 = 0.15 -> b first, then state 1's c (0.63)
    assert run.proved and [(si, ti) for si, ti, _ in run.trace] == [(0, 1), (1, 2)]
    # a failure raises the next tactic's chance within its state: after a fails, b's is 0.2*0.3/(1-0.2*0.4)
    run = pandora_split(g, v.__getitem__, w.__getitem__, lambda ti: (0.0, 1.0), lam=0.066, budget=50)
    assert [(si, ti) for si, ti, _ in run.trace] == [(0, 0)] and not run.proved  # 0.06 / 0.92 = 0.0652 < 0.066
    run = pandora_split(g, v.__getitem__, w.__getitem__, lambda ti: (0.0, 1.0), lam=0.065, budget=50)
    assert [(si, ti) for si, ti, _ in run.trace] == [(0, 0), (0, 1), (1, 2)] and run.proved


def test_cost_aware_lts_with_unit_costs_is_lts_and_prefers_cheap_tactics():
    from replay import lts_cost
    for policy in (lambda goals: {t: 0.25 for t in POOL}, skewed):
        a = lts(toy(), policy, 50, POOL)
        b = lts_cost(toy(), policy, lambda t: 1.0, 50, POOL)
        assert (a.proved, a.calls, a.trace) == (b.proved, b.calls, b.trace)
    slow_b = {"a": 1.0, "b": 50.0, "c": 1.0, "d": 1.0}
    run = lts_cost(toy(), lambda goals: {t: 0.25 for t in POOL}, slow_b.__getitem__, 50, POOL)
    assert [POOL[t] for si, t, _ in run.trace][:3] == ["a", "c", "d"]  # b, fifty times slower, waits


def test_luby_sequence():
    assert [luby_sequence(i) for i in range(1, 16)] == [1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8]


def test_luby_is_deterministic_and_finds_the_proof():
    a = luby(toy(), skewed, 200, seed=7)
    b = luby(toy(), skewed, 200, seed=7)
    assert a.proved and a.calls == b.calls and a.trace == b.trace
    assert a.trace[-1] == (1, 2, "c")


def test_indexed_lts_stops_where_the_index_drops():
    g = toy()
    chance = {(0, 0): 0.0, (0, 1): 0.0, (0, 2): 0.0, (0, 3): 0.0, (1, 0): 0.0, (1, 1): 0.0, (1, 2): 0.9,
              (1, 3): 0.0}
    full, indices = lts_indexed(g, lambda goals: {t: 0.25 for t in POOL}, 50, POOL,
                                lambda si, ti: chance[(si, ti)])
    assert full.proved and len(indices) == full.calls
    # before state 1 exists the frontier holds no chance at all, so any positive lam stops at once
    assert stop_at(full, indices, g, 1e-3).calls == 0
    assert stop_at(full, indices, g, 0.0).proved


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
