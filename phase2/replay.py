"""Searches replayed on the collected depth-two graphs (phase2/collect_depth2.py): every (state, tactic) outcome a
search restricted to two tactics can ask for is on file, so its calls, proofs and seconds are exact.

Three searches over one interface:
- `lts`: Levin tree search as registered (experience_speed/search.py): pairs in order of depth / pi, ties in the given
  order, a state whose canonical goals were reached before is not expanded again.
- `pandora`: Weitzman's rule as section 6 of arXiv 2510.12066 states it for a binary reward. Each untried pair is a
  box with a forecast chance p of leading to a proof and an expected cost c in calls; the reservation value z solves
  p (1 - z) = lam c, so the box with the highest p / c is opened next, and the search stops once no box has
  p / c >= lam (no box would raise the expected value of the search). 1 / lam is what a proof is worth in calls.
- `luby`: LubyTS (Orseau, Lelis, Lattimore and Weber, 2018): trajectories sampled from the policy, restarted from the
  root after a number of calls that follows Luby's sequence 1, 1, 2, 1, 1, 2, 4, ... times a unit.
"""

from __future__ import annotations

import heapq
import itertools
import math
import random
from dataclasses import dataclass, field
from typing import Callable



@dataclass
class Graph:
    theorem: str
    module: str
    goal: str
    pool: list[str]
    states: list[dict]  # goals, depth, via, calls: {tactic index: (code, next state, seconds)}

    @classmethod
    def from_row(cls, row: dict, pool: list[str]) -> "Graph":
        states = []
        for s in row["states"]:
            calls = {c[0]: (c[1], c[2], c[3]) for c in s["calls"]}
            states.append({"goals": tuple(s["goals"]), "depth": s["depth"], "via": s["via"], "calls": calls})
        return cls(row["theorem"], row["module"], row["goal"], pool, states)

    def outcome(self, si: int, ti: int) -> tuple[str, int, float] | None:
        return self.states[si]["calls"].get(ti)

    def expandable(self, si: int, world: str) -> bool:
        """In the "depth2" world only the root and the states one tactic reaches are expanded, and only with every
        tactic on file: the same graph for every search, whatever extra calls the registered reruns left at deeper
        states. In the "full" world any state is, and pairs not on file are skipped without cost (the reruns' own
        calls are on file, so their replay is exact)."""
        if world == "full":
            return True
        return self.states[si]["depth"] <= 1 and len(self.states[si]["calls"]) == len(self.pool)


@dataclass
class Run:
    proved: bool
    calls: int
    seconds: float
    proof: tuple[int, ...] | None = None
    unavailable: int = 0  # pairs the search wanted that the graph does not hold (never counted as calls)
    trace: list[tuple[int, int, str]] = field(default_factory=list)


def lts(graph: Graph, policy: Callable[[tuple[str, ...]], dict[str, float]], budget: int, order: list[str],
        world: str = "depth2") -> Run:
    """Registered Levin tree search on the graph; a pair's depth is the length of the path the search reached it
    by, as in experience_speed/search.py."""
    rank = {t: i for i, t in enumerate(order)}
    tidx = {t: i for i, t in enumerate(graph.pool)}
    counter = itertools.count()
    frontier: list = []
    log2_pi = {0: 0.0}
    dist_of: dict[int, dict[str, float]] = {}
    seen = {0}
    path_of = {0: ()}

    def push(si: int) -> None:
        if not graph.expandable(si, world):
            return
        depth = len(path_of[si]) + 1
        dist_of[si] = policy(graph.states[si]["goals"])
        for tactic in sorted(dist_of[si], key=lambda t: rank.get(t, len(rank))):
            p = dist_of[si][tactic]
            if p > 0:
                heapq.heappush(frontier, (math.log2(depth) - (log2_pi[si] + math.log2(p)), next(counter), si,
                                          tactic))

    push(0)
    calls, seconds, unavailable = 0, 0.0, 0
    trace = []
    while frontier and calls < budget:
        _, _, si, tactic = heapq.heappop(frontier)
        ti = tidx[tactic]
        rec = graph.outcome(si, ti)
        if rec is None:
            unavailable += 1
            continue
        code, nxt, sec = rec
        calls += 1
        seconds += sec
        trace.append((si, ti, code))
        if code == "c":
            return Run(True, calls, seconds, path_of[si] + (ti,), unavailable, trace)
        if code != "n" or nxt in seen:
            continue
        seen.add(nxt)
        log2_pi[nxt] = log2_pi[si] + math.log2(dist_of[si][tactic])
        path_of[nxt] = path_of[si] + (ti,)
        push(nxt)
    return Run(False, calls, seconds, None, unavailable, trace)


def lts_cost(graph: Graph, policy: Callable[[tuple[str, ...]], dict[str, float]], cost: Callable[[str], float],
             budget: int, order: list[str], world: str = "depth2") -> Run:
    """Levin tree search with each tactic's own cost in place of a unit step: pairs in order of the path's total
    expected cost (seconds) over its probability, so a cheap tactic goes before a slow one of similar probability.
    Same tie order and seen-set as `lts`; the budget still counts calls."""
    rank = {t: i for i, t in enumerate(order)}
    tidx = {t: i for i, t in enumerate(graph.pool)}
    counter = itertools.count()
    frontier: list = []
    log2_pi = {0: 0.0}
    spent_of = {0: 0.0}
    dist_of: dict[int, dict[str, float]] = {}
    seen = {0}
    path_of = {0: ()}

    def push(si: int) -> None:
        if not graph.expandable(si, world):
            return
        dist_of[si] = policy(graph.states[si]["goals"])
        for tactic in sorted(dist_of[si], key=lambda t: rank.get(t, len(rank))):
            p = dist_of[si][tactic]
            if p > 0:
                total = spent_of[si] + cost(tactic)
                heapq.heappush(frontier, (math.log2(total) - (log2_pi[si] + math.log2(p)), next(counter), si,
                                          tactic))

    push(0)
    calls, seconds, unavailable = 0, 0.0, 0
    trace = []
    while frontier and calls < budget:
        _, _, si, tactic = heapq.heappop(frontier)
        ti = tidx[tactic]
        rec = graph.outcome(si, ti)
        if rec is None:
            unavailable += 1
            continue
        code, nxt, sec = rec
        calls += 1
        seconds += sec
        trace.append((si, ti, code))
        if code == "c":
            return Run(True, calls, seconds, path_of[si] + (ti,), unavailable, trace)
        if code != "n" or nxt in seen:
            continue
        seen.add(nxt)
        log2_pi[nxt] = log2_pi[si] + math.log2(dist_of[si][tactic])
        spent_of[nxt] = spent_of[si] + cost(tactic)
        path_of[nxt] = path_of[si] + (ti,)
        push(nxt)
    return Run(False, calls, seconds, None, unavailable, trace)


def lts_indexed(graph: Graph, policy: Callable[[tuple[str, ...]], dict[str, float]], budget: int, order: list[str],
                chance: Callable[[int, int], float], world: str = "depth2", horizon: int = 32) -> tuple[Run, list[float]]:
    """Levin tree search as `lts`, recording before each call the Gittins index of continuing in its own order:
    max over h <= horizon of P(a proof within the next h pairs of the frontier) / h, with each pair's chance from
    `chance(state, tactic index)` and the pairs taken as independent. Only the current frontier is read, so the index
    uses nothing the search has not seen. Stopping at lam means stopping at the first call whose index is below lam."""
    rank = {t: i for i, t in enumerate(order)}
    tidx = {t: i for i, t in enumerate(graph.pool)}
    counter = itertools.count()
    frontier: list = []
    log2_pi = {0: 0.0}
    dist_of: dict[int, dict[str, float]] = {}
    seen = {0}
    path_of = {0: ()}

    def push(si: int) -> None:
        if not graph.expandable(si, world):
            return
        depth = len(path_of[si]) + 1
        dist_of[si] = policy(graph.states[si]["goals"])
        for tactic in sorted(dist_of[si], key=lambda t: rank.get(t, len(rank))):
            p = dist_of[si][tactic]
            if p > 0:
                heapq.heappush(frontier, (math.log2(depth) - (log2_pi[si] + math.log2(p)), next(counter), si,
                                          tactic))

    push(0)
    calls, seconds, unavailable = 0, 0.0, 0
    trace, indices = [], []
    while frontier and calls < budget:
        survive, best = 1.0, 0.0
        for h, (_, _, s2, t2) in enumerate(heapq.nsmallest(horizon, frontier), 1):
            survive *= 1 - chance(s2, tidx[t2])
            best = max(best, (1 - survive) / h)
        _, _, si, tactic = heapq.heappop(frontier)
        ti = tidx[tactic]
        rec = graph.outcome(si, ti)
        if rec is None:
            unavailable += 1
            continue
        indices.append(best)
        code, nxt, sec = rec
        calls += 1
        seconds += sec
        trace.append((si, ti, code))
        if code == "c":
            return Run(True, calls, seconds, path_of[si] + (ti,), unavailable, trace), indices
        if code != "n" or nxt in seen:
            continue
        seen.add(nxt)
        log2_pi[nxt] = log2_pi[si] + math.log2(dist_of[si][tactic])
        path_of[nxt] = path_of[si] + (ti,)
        push(nxt)
    return Run(False, calls, seconds, None, unavailable, trace), indices


def stop_at(run: Run, indices: list[float], graph: Graph, lam: float) -> Run:
    """The run of `lts_indexed` cut at the first call whose index is below lam."""
    for j, index in enumerate(indices):
        if index < lam:
            seconds = sum(graph.states[si]["calls"][ti][2] for si, ti, _ in run.trace[:j])
            return Run(False, j, seconds)
    return run


def pandora(graph: Graph, forecast: Callable[[Graph, int, tuple[int, ...]], dict[int, tuple[float, float]]],
            lam: float, budget: int, world: str = "depth2") -> Run:
    """Open the untried pair with the highest p / c while that ratio is at least lam.

    `forecast(graph, state, path)` gives, for the tactics worth considering at a state, (p, c): the chance that
    trying the tactic there leads to a proof within the graph, and the expected calls that costs, the call itself
    included. Ties go to the lower tactic index, so the order is deterministic."""
    counter = itertools.count()
    frontier: list = []
    seen = {0}
    path_of = {0: ()}

    def push(si: int) -> None:
        if not graph.expandable(si, world):
            return
        for ti, (p, c) in forecast(graph, si, path_of[si]).items():
            if p > 0 and c > 0:
                heapq.heappush(frontier, (-p / c, ti, next(counter), si))

    push(0)
    calls, seconds, unavailable = 0, 0.0, 0
    trace = []
    while frontier and calls < budget:
        neg_index, ti, _, si = frontier[0]
        if -neg_index < lam:
            break
        heapq.heappop(frontier)
        rec = graph.outcome(si, ti)
        if rec is None:
            unavailable += 1
            continue
        code, nxt, sec = rec
        calls += 1
        seconds += sec
        trace.append((si, ti, code))
        if code == "c":
            return Run(True, calls, seconds, path_of[si] + (ti,), unavailable, trace)
        if code != "n" or nxt in seen:
            continue
        seen.add(nxt)
        path_of[nxt] = path_of[si] + (ti,)
        push(nxt)
    return Run(False, calls, seconds, None, unavailable, trace)


class Hardness:
    """A theorem-level shift z of every forecast in logit space, learned from the search's own failures.

    The forecaster scores each pair alone; on a hard theorem every tactic tends to fail together. With z ~ N(0, sd^2)
    and each tried pair's close chance sigmoid(logit(q) + z), every failed call updates the posterior of z (on a grid),
    and a pair's chance becomes its posterior mean. sd = 0 leaves the forecasts as they are."""

    def __init__(self, sd: float, points: int = 41) -> None:
        import numpy as np
        self.np = np
        self.sd = sd
        grid = np.linspace(-4.0, 4.0, points)
        self.z = grid * max(sd, 1e-9)
        self.logw = -(grid ** 2) / 2 if sd > 0 else np.zeros(points)

    @staticmethod
    def _logit(p):
        import numpy as np
        p = np.clip(p, 1e-9, 1 - 1e-9)
        return np.log(p / (1 - p))

    def fail(self, q: float) -> None:
        if self.sd <= 0:
            return
        np = self.np
        x = float(self._logit(q)) + self.z
        self.logw = self.logw - np.logaddexp(0.0, x)  # log(1 - sigmoid(x)) = -log(1 + e^x)

    def adjust_many(self, ps):
        np = self.np
        ps = np.asarray(ps, dtype=float)
        if self.sd <= 0:
            return ps
        w = np.exp(self.logw - self.logw.max())
        w = w / w.sum()
        x = self._logit(ps)[:, None] + self.z[None, :]
        return (1.0 / (1.0 + np.exp(-x))) @ w

    def adjust(self, p: float) -> float:
        if self.sd <= 0 or p <= 0:
            return p
        return float(self.adjust_many([p])[0])


def pandora_bayes(graph: Graph, forecast, close_chance: Callable[[int, int], float], lam: float, budget: int,
                  sd: float, world: str = "depth2", window: int = 24) -> Run:
    """The Pandora rule with forecasts that learn from failures. Each pair's chance is its posterior mean under the
    theorem's hardness; the next pair is the one with the highest adjusted p / c among the `window` best by the raw
    forecast (a common logit shift keeps the order of equal-cost pairs, and costs differ only a little), and the
    search stops once that best adjusted index falls below lam."""
    hard = Hardness(sd)
    counter = itertools.count()
    frontier: list = []
    removed: set[int] = set()
    seen = {0}
    path_of = {0: ()}
    entry: dict[int, tuple[int, int, float, float]] = {}

    def push(si: int) -> None:
        if not graph.expandable(si, world):
            return
        for ti, (p, c) in forecast(graph, si, path_of[si]).items():
            if p > 0 and c > 0:
                uid = next(counter)
                entry[uid] = (si, ti, p, c)
                heapq.heappush(frontier, (-p / c, ti, uid))

    push(0)
    calls, seconds, unavailable = 0, 0.0, 0
    trace = []
    while calls < budget:
        if len(removed) > 4 * window:  # drop opened pairs from the heap now and then
            frontier = [e for e in frontier if e[2] not in removed]
            heapq.heapify(frontier)
            removed.clear()
        while frontier and frontier[0][2] in removed:
            heapq.heappop(frontier)
        if not frontier:
            break
        candidates = [e[2] for e in heapq.nsmallest(window + len(removed), frontier) if e[2] not in removed][:window]
        if not candidates:
            break
        ps = [entry[uid][2] for uid in candidates]
        cs = [entry[uid][3] for uid in candidates]
        values = hard.adjust_many(ps) / hard.np.asarray(cs)
        k = int(values.argmax())
        best, best_uid = float(values[k]), candidates[k]
        if best < lam:
            break
        removed.add(best_uid)
        si, ti, p, c = entry[best_uid]
        rec = graph.outcome(si, ti)
        if rec is None:
            unavailable += 1
            continue
        code, nxt, sec = rec
        calls += 1
        seconds += sec
        trace.append((si, ti, code))
        if code == "c":
            return Run(True, calls, seconds, path_of[si] + (ti,), unavailable, trace)
        hard.fail(close_chance(si, ti))
        if code != "n" or nxt in seen:
            continue
        seen.add(nxt)
        path_of[nxt] = path_of[si] + (ti,)
        push(nxt)
    return Run(False, calls, seconds, None, unavailable, trace)


def pandora_split(graph: Graph, closable: Callable[[int], float], weights: Callable[[int], list[float]],
                  expand: Callable[[int], tuple[float, float]], lam: float, budget: int,
                  world: str = "depth2") -> Run:
    """The Pandora rule with the forecast split in two: how likely a state is to be closable at all (`closable(state)`,
    a forecaster's job) and which tactic closes it if it is (`weights(state)`, the memory's job, normalized over the
    pool). With one closer per closable state, after the tried tactics of mass W have failed, an untried tactic t
    closes the state with chance V w(t) / (1 - V W), V the state's prior; each state offers its next tactic in the
    memory's order at that index. Root tactics also form a second queue by their value as the first step of a two-step
    proof (`expand(tactic)` -> (p, c)). The best index over both queues is opened while it is at least lam."""
    states: dict[int, dict] = {}
    seen = {0}
    path_of = {0: ()}

    def add(si: int) -> None:
        if not graph.expandable(si, world):
            return
        w = list(weights(si))
        order = sorted(range(len(graph.pool)), key=lambda t: (-w[t], t))
        states[si] = {"v": min(max(closable(si), 1e-9), 1 - 1e-9), "w": w, "order": order, "pos": 0, "mass": 0.0,
                      "tried": set()}

    def next_close(si: int):
        st = states[si]
        while st["pos"] < len(st["order"]) and st["order"][st["pos"]] in st["tried"]:
            st["pos"] += 1
        if st["pos"] >= len(st["order"]):
            return None
        t = st["order"][st["pos"]]
        v, mass = st["v"], st["mass"]
        return v * st["w"][t] / max(1 - v * mass, 1e-12), t

    add(0)
    expand_queue = []
    if 0 in states:
        for ti in range(len(graph.pool)):
            p, c = expand(ti)
            if p > 0 and c > 0:
                expand_queue.append((-p / c, ti))
        expand_queue.sort()
    calls, seconds, unavailable = 0, 0.0, 0
    trace = []
    while calls < budget:
        best, pick = -1.0, None
        for si in states:
            cand = next_close(si)
            if cand is not None and cand[0] > best:
                best, pick = cand[0], (si, cand[1])
        while expand_queue and expand_queue[0][1] in states.get(0, {"tried": set()})["tried"]:
            expand_queue.pop(0)
        if expand_queue and -expand_queue[0][0] > best:
            best, pick = -expand_queue[0][0], (0, expand_queue[0][1])
        if pick is None or best < lam:
            break
        si, ti = pick
        rec = graph.outcome(si, ti)
        st = states[si]
        st["tried"].add(ti)
        st["mass"] += st["w"][ti]
        if rec is None:
            unavailable += 1
            continue
        code, nxt, sec = rec
        calls += 1
        seconds += sec
        trace.append((si, ti, code))
        if code == "c":
            return Run(True, calls, seconds, path_of[si] + (ti,), unavailable, trace)
        if code != "n" or nxt in seen:
            continue
        seen.add(nxt)
        path_of[nxt] = path_of[si] + (ti,)
        add(nxt)
    return Run(False, calls, seconds, None, unavailable, trace)


def luby_sequence(i: int) -> int:
    """Luby, Sinclair and Zuckerman's universal sequence, 1-indexed: 1 1 2 1 1 2 4 1 1 2 1 1 2 4 8 ..."""
    k = 1
    while (1 << k) - 1 < i:
        k += 1
    if (1 << k) - 1 == i:
        return 1 << (k - 1)
    return luby_sequence(i - (1 << (k - 1)) + 1)


def luby(graph: Graph, policy: Callable[[tuple[str, ...]], dict[str, float]], budget: int, seed: int,
         unit: int = 1, world: str = "depth2", memo: bool = False) -> Run:
    """LubyTS: sample a tactic from the policy at the current state, move to the child it makes, and restart from
    the root after unit * luby(i) calls in trajectory i. With memo, a pair already tried costs nothing again."""
    rng = random.Random(seed)
    tidx = {t: i for i, t in enumerate(graph.pool)}
    dists: dict[int, tuple[list[str], list[float]]] = {}
    tried: set[tuple[int, int]] = set()
    calls, seconds, unavailable = 0, 0.0, 0
    trace = []
    i = 0
    while calls < budget:
        i += 1
        length = unit * luby_sequence(i)
        si, path, steps = 0, (), 0
        while steps < length and calls < budget:
            if si not in dists:
                dist = policy(graph.states[si]["goals"])
                dists[si] = (list(dist), list(dist.values()))
            tactics, weights = dists[si]
            tactic = rng.choices(tactics, weights)[0]
            ti = tidx[tactic]
            rec = graph.outcome(si, ti)
            steps += 1
            if rec is None:
                unavailable += 1
                break
            code, nxt, sec = rec
            if not (memo and (si, ti) in tried):
                calls += 1
                seconds += sec
            tried.add((si, ti))
            trace.append((si, ti, code))
            if code == "c":
                return Run(True, calls, seconds, path + (ti,), unavailable, trace)
            if code == "n" and graph.expandable(nxt, world):
                si, path = nxt, path + (ti,)
            elif code == "n":
                break  # a state the graph does not expand: the trajectory has nowhere to go
        if i > 100_000:
            break
    return Run(False, calls, seconds, None, unavailable, trace)
