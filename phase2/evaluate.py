"""Replay every search on the collected depth-two graphs and trace its frontier: theorems proved against total calls
(and total seconds), failed theorems included.

Development data are slices 1 and 2 (the registered explore and confirm slices), split by their ten registered module
folds. Each fold is scored with a forecaster trained on the other nine folds, with the vocabulary built from those
nine; the constants the Pandora forecast needs (calls spent at a new state, the hardness spread) come from forecasts
made inside those nine folds alone (three inner folds), so no label of the scored fold reaches its own score. The sealed
slice 5 is not read here.

Levin tree search and LubyTS are deterministic for a fixed theorem (and seed), so one run at the largest budget gives
every smaller budget: a theorem is proved within b calls exactly when the full run proved it by call b. The Pandora
rules run once per lam. A frontier takes, for each total budget, the best of a search's settings that fits it, read
on the same theorems: a retrospective curve, the same for every search.

  python phase2/evaluate.py                 # -> phase2/out/frontier-cv.json and frontier-cv-results.npz
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "phase2"))

from experience_speed.inputs import experience, slice3_pool  # noqa: E402
from experience_speed.lean_env import MENU  # noqa: E402
from experience_speed.policies import Memory, stable_seed, uniform  # noqa: E402
from experience_speed.study import tie_order  # noqa: E402
from forecast import Forecaster, StateModel, build_vocab, pair_rows, state_features  # noqa: E402
from replay import Graph, Run, lts, lts_cost, lts_indexed, luby, pandora, pandora_bayes, pandora_split, stop_at  # noqa: E402

K, LAMBDA = 8, 0.5
MAX_BUDGET = 1024
BUDGETS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
LAMS = tuple(float(x) for x in np.geomspace(1e-6, 0.6, 40))
LAMS_BAYES = LAMS[::2]  # the learning-from-failures rule is the slow one: every other lam
LAMS_THEOREM = tuple(float(x) for x in np.geomspace(1e-5, 1.0, 41))
SECONDS_SCALE = 20.0  # the seconds rule's lam is a chance per second: about 1 / (0.05 s per call)
# from one call per theorem up: below that, a search that may skip theorems scores and one that may not cannot, which
# measures triage, not search (reported apart as height_triage over 0.1 to 1 call per theorem)
GRID_PER_THEOREM = tuple(float(x) for x in np.geomspace(1, 600, 41))
GRID_TRIAGE = tuple(float(x) for x in np.geomspace(0.1, 1, 11))
TUNED = (16, 0.9)  # the best memory setting of the slice-1 development grid
MEMORY_GRID = tuple((k, lam) for k in (4, 8, 16, 32) for lam in (0.25, 0.5, 0.75, 0.9))
NEGATIVE_RATE = 0.1
INNER_FOLDS = 3


def below_normal() -> None:
    """The analysis shares the machine with long runs of other sessions."""
    if sys.platform == "win32":
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)


def load_graphs(slice_number: int, pool: list[str]) -> list[Graph]:
    graphs, seen = [], set()
    paths = sorted(glob.glob(str(ROOT / "phase2" / "data" / f"depth2-slice{slice_number}.part*.jsonl")))
    paths += sorted(glob.glob(str(ROOT / "phase2" / "data" / f"depth2-slice{slice_number}.jsonl")))
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "states" not in row or row["theorem"] in seen:
                continue
            seen.add(row["theorem"])
            g = Graph.from_row(row, pool)
            g.seed = row.get("seed")
            graphs.append(g)
    return graphs


def expanded(graph: Graph, si: int) -> bool:
    """The states of the depth-two world: the root and the states one tactic reaches, with every tactic on file."""
    return graph.expandable(si, "depth2")


class Context:
    """Per-state caches: the memory's distribution (fold-free) and the state's features (per vocabulary)."""

    def __init__(self, pool: list[str], memory: Memory, vocab: list[str], dists: dict | None = None) -> None:
        self.pool, self.memory, self.vocab = pool, memory, vocab
        self._dist: dict[tuple, dict[str, float]] = dists if dists is not None else {}
        self._feat: dict[tuple, dict[str, float]] = {}

    def dist(self, goals: tuple[str, ...]) -> dict[str, float]:
        if goals not in self._dist:
            self._dist[goals] = self.memory(goals)
        return self._dist[goals]

    def rows(self, graph: Graph, si: int) -> list[dict]:
        goals = graph.states[si]["goals"]
        if goals not in self._feat:
            self._feat[goals] = state_features(goals, self.vocab)
        return pair_rows(graph, si, self._feat[goals], self.dist(goals), -1)

    def state_row(self, graph: Graph, si: int) -> dict:
        goals = graph.states[si]["goals"]
        if goals not in self._feat:
            self._feat[goals] = state_features(goals, self.vocab)
        return StateModel.row(self._feat[goals], graph.states[si]["depth"], self.dist(goals))

    def with_vocab(self, vocab: list[str]) -> "Context":
        return Context(self.pool, self.memory, vocab, self._dist)


def cached(policy):
    store: dict[tuple, dict[str, float]] = {}

    def call(goals: tuple[str, ...]) -> dict[str, float]:
        if goals not in store:
            store[goals] = policy(goals)
        return store[goals]
    return call


def labels(graph: Graph) -> dict[int, dict[str, np.ndarray]]:
    """Per state of the depth-two world: closes, makes a new state, makes a new state that one more tactic closes,
    and seconds."""
    closable = {si: any(c[0] == "c" for c in s["calls"].values()) for si, s in enumerate(graph.states)
                if expanded(graph, si)}
    out = {}
    for si, s in enumerate(graph.states):
        if not expanded(graph, si):
            continue
        close, child, good, sec = [], [], [], []
        for ti in range(len(graph.pool)):
            code, nxt, seconds = s["calls"][ti]
            new = code == "n" and nxt != si and nxt != 0
            close.append(int(code == "c"))
            child.append(int(new))
            good.append(int(new and closable.get(nxt, False)))
            sec.append(max(seconds, 0.0))
        out[si] = {"close": np.array(close), "child": np.array(child), "closable": np.array(good),
                   "seconds": np.array(sec)}
    return out


def fit(graphs: list[Graph], ctx: Context, seed: int, negative_rate: float = NEGATIVE_RATE) -> Forecaster:
    """Pairs that close or make a new state are all kept (weight 1); the others are kept with chance negative_rate
    and weight 1 / negative_rate, so the weighted sample stands for every pair of the graphs."""
    rng = np.random.default_rng(seed)
    rows, close, child, closable, secs, root, weight = [], [], [], [], [], [], []
    for g in graphs:
        for si, y in labels(g).items():
            r = ctx.rows(g, si)
            for ti in range(len(g.pool)):
                keep_always = y["close"][ti] or y["child"][ti]
                if not keep_always and rng.random() > negative_rate:
                    continue
                rows.append(r[ti])
                close.append(y["close"][ti])
                child.append(y["child"][ti])
                closable.append(y["closable"][ti])
                secs.append(y["seconds"][ti])
                root.append(g.states[si]["depth"] == 0)
                weight.append(1.0 if keep_always else 1.0 / negative_rate)
    model = Forecaster(ctx.vocab, seed=seed)
    model.fit(rows, np.array(close), np.array(child), np.array(closable), np.array(secs), np.array(root),
              np.array(weight))
    srows, sy = [], []
    for g in graphs:
        for si, y in labels(g).items():
            srows.append(ctx.state_row(g, si))
            sy.append(int(y["close"].any()))
    model.state = StateModel(seed=seed).fit(srows, np.array(sy))
    model.beta = memory_beta(graphs, ctx)
    return model


def memory_beta(graphs: list[Graph], ctx: Context, grid=(0.5, 1.0, 1.5, 2.0, 3.0, 4.0)) -> float:
    """The power beta for which weights proportional to memory^beta best name the closing tactics of the closable
    states of these graphs (the mean log of the weight the closers get)."""
    sets = []
    for g in graphs:
        for si, y in labels(g).items():
            closers = np.flatnonzero(y["close"])
            if len(closers):
                m = np.array([ctx.dist(g.states[si]["goals"])[t] for t in g.pool])
                sets.append((m, closers))
    best, best_ll = 1.0, -math.inf
    for beta in grid:
        ll = 0.0
        for m, closers in sets:
            w = m ** beta
            ll += math.log(w[closers].sum() / w.sum())
        if ll > best_ll:
            best, best_ll = beta, ll
    return best


def predict(model: Forecaster, graph: Graph, ctx: Context) -> dict[int, dict[str, np.ndarray]]:
    out = {}
    for si in range(len(graph.states)):
        if not expanded(graph, si):
            continue
        pred = model.predict(ctx.rows(graph, si))
        pred["closable"] = np.minimum(pred["closable"], pred["child"])
        pred["seconds"] = np.maximum(pred["seconds"], 1e-3)
        pred["V"] = float(model.state.predict([ctx.state_row(graph, si)])[0])
        m = np.array([ctx.dist(graph.states[si]["goals"])[t] for t in graph.pool]) ** model.beta
        pred["w"] = m / m.sum()
        out[si] = pred
    return out


def inner_predictions(train: list[Graph], ctx: Context, seed: int) -> dict[str, dict]:
    """Out-of-fold forecasts on the training graphs themselves, over INNER_FOLDS groups of their module folds."""
    folds = sorted({g.seed for g in train})
    groups = [folds[i::INNER_FOLDS] for i in range(INNER_FOLDS)]
    out = {}
    for k, group in enumerate(groups):
        model = fit([g for g in train if g.seed not in group], ctx, seed=10_000 + 97 * seed + k)
        for g in train:
            if g.seed in group:
                out[g.theorem] = predict(model, g, ctx)
    return out


def child_constants(graphs: list[Graph], preds: dict[str, dict], unit: str) -> dict[float, tuple]:
    """Per lam, at the new states root tactics make, tried in the order the rule itself uses there (q in calls,
    q / seconds in seconds) and only while that index clears the threshold:
    s, the chance a closable state is closed before the threshold stops it; k_c, the cost when it is; k_cf, the cost
    when it is not; k_f, the cost at a state that cannot be closed. Costs in calls, or in forecast seconds."""
    kids = []
    for g in graphs:
        pg = preds[g.theorem]
        for ti in range(len(g.pool)):
            code, nxt, _ = g.states[0]["calls"][ti]
            if code != "n" or nxt == 0 or nxt not in pg:
                continue
            q = pg[nxt]["close"]
            cost = np.ones_like(q) if unit == "calls" else pg[nxt]["seconds"]
            index = q / cost
            order = np.argsort(-index, kind="stable")
            closing = np.array([g.states[nxt]["calls"][int(t)][0] == "c" for t in order])
            kids.append((index[order], cost[order], closing))
    out = {}
    for lam in LAMS:
        threshold = lam * (SECONDS_SCALE if unit == "seconds" else 1.0)
        ok_cost, fail_closable, fail = [], [], []
        n_closable = 0
        for index, cost, closing in kids:
            eligible = index >= threshold
            spent = np.cumsum(cost * eligible)
            if closing.any():
                n_closable += 1
                first = int(np.argmax(closing))
                if eligible[first]:
                    ok_cost.append(float(spent[first]))
                else:
                    fail_closable.append(float(spent[-1]))
            else:
                fail.append(float(spent[-1]))
        s = len(ok_cost) / n_closable if n_closable else 0.0
        out[lam] = (s, float(np.mean(ok_cost)) if ok_cost else 0.0,
                    float(np.mean(fail_closable)) if fail_closable else 0.0, float(np.mean(fail)) if fail else 0.0)
    return out


def hardness_sd(graphs: list[Graph], preds: dict[str, dict], grid=(0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)) -> float:
    """The spread of a theorem-level logit shift that best explains, beyond the forecasts, which theorems' pairs
    close: the sd maximizing the marginal likelihood of every pair's close outcome, z ~ N(0, sd^2)."""
    zs = np.linspace(-4, 4, 41)
    w = np.exp(-zs ** 2 / 2)
    w = w / w.sum()
    per_theorem = []
    for g in graphs:
        qs, ys = [], []
        for si, f in preds[g.theorem].items():
            calls = g.states[si]["calls"]
            for ti in range(len(g.pool)):
                qs.append(float(f["close"][ti]))
                ys.append(int(calls[ti][0] == "c"))
        q = np.clip(np.array(qs), 1e-9, 1 - 1e-9)
        per_theorem.append((np.log(q / (1 - q)), np.array(ys)))
    best, best_ll = 0.0, -math.inf
    for sd in grid:
        ll = 0.0
        z = zs * sd
        for lq, y in per_theorem:
            logits = lq[None, :] + z[:, None]
            lik = (y[None, :] * -np.logaddexp(0, -logits) + (1 - y[None, :]) * -np.logaddexp(0, logits)).sum(axis=1)
            top = lik.max()
            ll += top + math.log(float(np.sum(w * np.exp(lik - top))))
        if ll > best_ll:
            best, best_ll = sd, ll
    return best


def split_constants(graphs: list[Graph], preds: dict[str, dict]) -> dict[float, tuple]:
    """child_constants for the split rule: at a new state the rule tries tactics in the memory's order while
    V w(t) / (1 - V W) clears the threshold, V the state's closability forecast and W the weight already tried."""
    kids = []
    for g in graphs:
        pg = preds[g.theorem]
        for ti in range(len(g.pool)):
            code, nxt, _ = g.states[0]["calls"][ti]
            if code != "n" or nxt == 0 or nxt not in pg:
                continue
            v, w = pg[nxt]["V"], pg[nxt]["w"]
            order = np.argsort(-w, kind="stable")
            ws = w[order]
            before = np.concatenate([[0.0], np.cumsum(ws)[:-1]])
            index = v * ws / np.maximum(1 - v * before, 1e-12)
            closing = np.array([g.states[nxt]["calls"][int(t)][0] == "c" for t in order])
            kids.append((index, closing))
    out = {}
    for lam in LAMS:
        ok_cost, fail_closable, fail = [], [], []
        n_closable = 0
        for index, closing in kids:
            below = np.flatnonzero(index < lam)
            stop = int(below[0]) if len(below) else len(index)  # the rule stops at the first index under lam
            if closing.any():
                n_closable += 1
                first = int(np.argmax(closing))
                if first < stop:
                    ok_cost.append(first + 1.0)
                else:
                    fail_closable.append(float(stop))
            else:
                fail.append(float(stop))
        s = len(ok_cost) / n_closable if n_closable else 0.0
        out[lam] = (s, float(np.mean(ok_cost)) if ok_cost else 0.0,
                    float(np.mean(fail_closable)) if fail_closable else 0.0, float(np.mean(fail)) if fail else 0.0)
    return out


def fold_constants(train: list[Graph], ctx: Context, seed: int) -> dict:
    inner = inner_predictions(train, ctx, seed)
    return {"calls": child_constants(train, inner, "calls"), "seconds": child_constants(train, inner, "seconds"),
            "split": split_constants(train, inner), "hardness_sd": hardness_sd(train, inner)}


def pandora_forecast(pred: dict[int, dict[str, np.ndarray]], consts: tuple, unit: str):
    """(p, c) for each tactic at a state. A root tactic is a two-stage box: try it, and if it makes a new state, try
    that state's tactics in the rule's own order while their index clears the threshold. Its index is the better of
    stopping after the first stage (q / c1) and going on ((q + u s) / (c1 + expected cost at the new state)), as for
    the Gittins index of a box opened in stages."""
    s, k_c, k_cf, k_f = consts

    def forecast(graph: Graph, si: int, path: tuple[int, ...]) -> dict[int, tuple[float, float]]:
        f = pred[si]
        out = {}
        for ti in range(len(graph.pool)):
            q = float(f["close"][ti])
            step = float(f["seconds"][ti]) if unit == "seconds" else 1.0
            if len(path) == 0:
                r, u = float(f["child"][ti]), float(f["closable"][ti])
                p2 = q + u * s
                c2 = step + u * (s * k_c + (1 - s) * k_cf) + max(r - u, 0.0) * k_f
                out[ti] = (p2, c2) if p2 * step >= q * c2 else (q, step)
            else:
                out[ti] = (q, step)
        return out
    return forecast


def prefix_frontier(run: Run, graph: Graph, budgets=BUDGETS) -> np.ndarray:
    """(proved, calls, seconds) at each budget, from one run at the largest budget."""
    secs = np.cumsum([0.0] + [graph.states[si]["calls"][ti][2] for si, ti, _ in run.trace])
    out = np.zeros((len(budgets), 3))
    for j, b in enumerate(budgets):
        if run.proved and run.calls <= b:
            out[j] = (1, run.calls, secs[run.calls])
        else:
            used = min(run.calls, b)
            out[j] = (0, used, secs[used])
    return out


def theorem_stop(run: Run, graph: Graph, hazards: np.ndarray) -> np.ndarray:
    """Levin tree search in its own order, stopped by the theorem-level Gittins index (offline_budget.py): from the
    current number of calls, the best ratio of P(proof by a later bin edge) to the expected calls to get there, with
    the hazards a goal-text forecaster gives this theorem. Continue while that index is at least lam."""
    from offline_budget import EDGES, gittins
    t = run.calls if run.proved else None
    used = run.calls
    secs = np.cumsum([0.0] + [graph.states[si]["calls"][ti][2] for si, ti, _ in run.trace])
    out = np.zeros((len(LAMS_THEOREM), 3))
    for j, lam in enumerate(LAMS_THEOREM):
        k, spent, proved = 0, 0, 0
        while k < len(EDGES) - 1:
            g_index, m = gittins(hazards, k)
            if g_index < lam:
                break
            end = EDGES[m]
            if t is not None and t <= end:
                spent, proved = t, 1
                break
            if used <= end:
                spent = used
                break
            spent, k = end, m
        out[j] = (proved, spent, secs[min(spent, len(secs) - 1)])
    return out


def tactic_seconds(graphs: list[Graph]) -> dict[str, float]:
    """Mean seconds of each tactic over every expanded state of these graphs (at least 1 ms)."""
    total: dict[int, float] = {}
    count: dict[int, int] = {}
    pool = graphs[0].pool if graphs else []
    for g in graphs:
        for si, st in enumerate(g.states):
            if expanded(g, si):
                for ti, (_, _, sec) in st["calls"].items():
                    total[ti] = total.get(ti, 0.0) + sec
                    count[ti] = count.get(ti, 0) + 1
    return {pool[ti]: max(total[ti] / count[ti], 1e-3) for ti in total}


def replay_theorem(g: Graph, pg: dict, consts: dict, ctx: Context, grid_policies: dict, frequency,
                   hazards: np.ndarray | None = None, dyn: "DynamicHazard | None" = None,
                   seconds_of: dict[str, float] | None = None) -> dict:
    """Every search on one theorem's graph: (proved, calls, seconds) per setting (budget or lam)."""
    pool = ctx.pool
    order = tie_order(pool, g.theorem)
    by_goals = {}
    for si, p in pg.items():
        w = p["close"] + (p["closable"] if g.states[si]["depth"] == 0 else 0) + 1e-4
        w = w / w.sum()
        by_goals.setdefault(g.states[si]["goals"], {t: float(w[k]) for k, t in enumerate(pool)})
    learned = by_goals.__getitem__
    seed = stable_seed("luby", g.theorem)
    runs = {"lts_uniform": lts(g, uniform(pool), MAX_BUDGET, order),
            "lts_memory": lts(g, ctx.dist, MAX_BUDGET, order),
            "lts_frequency": lts(g, frequency, MAX_BUDGET, order),
            "lts_learned": lts(g, learned, MAX_BUDGET, order),
            "luby_memory": luby(g, ctx.dist, MAX_BUDGET, seed=seed),
            "luby_learned": luby(g, learned, MAX_BUDGET, seed=seed)}
    for name, policy in grid_policies.items():
        runs[name] = lts(g, policy, MAX_BUDGET, order)
    tuned_name = f"lts_mem_k{TUNED[0]}_l{TUNED[1]}"
    if seconds_of is not None and tuned_name in grid_policies:
        runs["lts_tuned_seconds"] = lts_cost(g, grid_policies[tuned_name], seconds_of.__getitem__, MAX_BUDGET, order)
    out = {name: prefix_frontier(run, g) for name, run in runs.items()}
    if hazards is not None:
        out["lts_memory_theorem_stop"] = theorem_stop(runs["lts_memory"], g, hazards)
        if tuned_name in runs:
            out["lts_tuned_theorem_stop"] = theorem_stop(runs[tuned_name], g, hazards)
        if "lts_tuned_seconds" in runs:
            out["lts_tuned_seconds_theorem_stop"] = theorem_stop(runs["lts_tuned_seconds"], g, hazards)
        if dyn is not None:
            out["lts_memory_dynamic_stop"] = dynamic_stop(runs["lts_memory"], g, hazards, dyn, pool)

    def close_chance(si: int, ti: int) -> float:
        fs = pg.get(si)
        return float(fs["close"][ti]) if fs is not None else 0.0
    # the stop index counts only chances of closing on the call itself; a new state's chances join once it exists
    full, indices = lts_indexed(g, ctx.dist, MAX_BUDGET, order, close_chance)
    for name in ("lts_memory_stop", "pandora_calls", "pandora_seconds"):
        out[name] = np.zeros((len(LAMS), 3))
    out["pandora_bayes"] = np.zeros((len(LAMS_BAYES), 3))
    sd = consts["hardness_sd"]
    for j, lam in enumerate(LAMS):
        r1 = stop_at(full, indices, g, lam)
        r2 = pandora(g, pandora_forecast(pg, consts["calls"][lam], "calls"), lam, MAX_BUDGET * 4)
        r3 = pandora(g, pandora_forecast(pg, consts["seconds"][lam], "seconds"), lam * SECONDS_SCALE, MAX_BUDGET * 4)
        out["lts_memory_stop"][j] = (r1.proved, r1.calls, r1.seconds)
        out["pandora_calls"][j] = (r2.proved, r2.calls, r2.seconds)
        out["pandora_seconds"][j] = (r3.proved, r3.calls, r3.seconds)
    out["pandora_split"] = np.zeros((len(LAMS), 3))
    root = pg.get(0)
    for j, lam in enumerate(LAMS):
        s_c, k_c, k_cf, k_f = consts["split"][lam]

        def expand(ti: int, root=root, s_c=s_c, k_c=k_c, k_cf=k_cf, k_f=k_f) -> tuple[float, float]:
            u, r = float(root["closable"][ti]), float(root["child"][ti])
            return u * s_c, 1.0 + u * (s_c * k_c + (1 - s_c) * k_cf) + max(r - u, 0.0) * k_f
        r5 = pandora_split(g, lambda si: pg[si]["V"], lambda si: pg[si]["w"], expand, lam, MAX_BUDGET * 4)
        out["pandora_split"][j] = (r5.proved, r5.calls, r5.seconds)
    for j, lam in enumerate(LAMS_BAYES):
        r4 = pandora_bayes(g, pandora_forecast(pg, consts["calls"][lam], "calls"), close_chance, lam,
                           MAX_BUDGET * 4, sd, window=12)
        out["pandora_bayes"][j] = (r4.proved, r4.calls, r4.seconds)
    return out


def envelope(points: list[tuple[float, int]], budgets: np.ndarray) -> np.ndarray:
    pts = sorted(points)
    out = np.zeros(len(budgets))
    best, j = 0, 0
    for k, b in enumerate(budgets):
        while j < len(pts) and pts[j][0] <= b:
            best = max(best, pts[j][1])
            j += 1
        out[k] = best
    return out


def heights(res: np.ndarray, idx: np.ndarray, budgets: np.ndarray, col: int = 1) -> float:
    pts = [(float(res[j, idx, col].sum()), int(res[j, idx, 0].sum())) for j in range(res.shape[0])]
    return float(envelope(pts, budgets).mean())


def dynamic_features(graph: Graph, trace: list, upto: int, pool: list[str]) -> dict[str, float]:
    """What the first `upto` calls of a search revealed about a theorem, for a forecaster that updates as the search
    goes (Re-FORC conditions its forecast on the partial trace the same way)."""
    root_len = max(len(graph.states[0]["goals"][0]) if graph.states[0]["goals"] else 1, 1)
    tried = trace[:upto]
    new_states = [nxt for si, ti, code in tried if code == "n"
                  for nxt in [graph.states[si]["calls"][ti][1]] if nxt not in (0, si)]
    distinct = set(new_states)
    lens = [len(graph.states[s]["goals"][0]) / root_len for s in distinct if graph.states[s]["goals"]]
    one_goal = sum(1 for s in distinct if len(graph.states[s]["goals"]) == 1)
    names = {pool[ti] for si, ti, code in tried if si == 0}
    f = {"dyn_calls": float(upto), "dyn_failed": float(sum(code in ("f", "t") for _, _, code in tried)),
         "dyn_new": float(len(distinct)), "dyn_one_goal": float(one_goal),
         "dyn_min_len": min(lens) if lens else 2.0, "dyn_mean_len": float(np.mean(lens)) if lens else 2.0}
    for hammer in ("aesop", "exact?", "grind", "simp", "simp_all", "omega", "norm_num", "decide"):
        f["dyn_tried:" + hammer] = float(hammer in names)
    return f


class DynamicHazard:
    """Hazards of the first proof per bin of offline_budget.EDGES, from the static theorem-level hazard (as a logit
    feature) and what the search has revealed by the bin's start. Trained on the replayed search's own traces."""

    def __init__(self) -> None:
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.linear_model import LogisticRegression
        self.vec = DictVectorizer()
        self.model = LogisticRegression(C=0.3, max_iter=5000)

    @staticmethod
    def _row(static_h: np.ndarray, dyn: dict, k: int) -> dict:
        h = min(max(float(static_h[k]), 1e-6), 1 - 1e-6)
        return dyn | {"static_logit": math.log(h / (1 - h)), f"bin{k}": 1.0}

    def fit(self, items: list[tuple[np.ndarray, Run, Graph]], pool: list[str]) -> "DynamicHazard":
        from offline_budget import EDGES, bins_of
        xs, ys = [], []
        for static_h, run, graph in items:
            t = run.calls if run.proved else None
            for k, event in bins_of(t, run.calls):
                xs.append(self._row(static_h, dynamic_features(graph, run.trace, EDGES[k], pool), k))
                ys.append(event)
        if len(set(ys)) < 2:
            raise ValueError("no events to learn from")
        self.model.fit(self.vec.fit_transform(xs), ys)
        return self

    def hazards(self, static_h: np.ndarray, dyn: dict) -> np.ndarray:
        rows = [self._row(static_h, dyn, k) for k in range(len(static_h))]
        return self.model.predict_proba(self.vec.transform(rows))[:, 1]


def dynamic_stop(run: Run, graph: Graph, static_h: np.ndarray, model: DynamicHazard, pool: list[str]) -> np.ndarray:
    """As theorem_stop, with the hazards recomputed at every bin edge from what the search has shown so far."""
    from offline_budget import EDGES, gittins
    t = run.calls if run.proved else None
    used = run.calls
    secs = np.cumsum([0.0] + [graph.states[si]["calls"][ti][2] for si, ti, _ in run.trace])
    per_edge = {}
    out = np.zeros((len(LAMS_THEOREM), 3))
    for j, lam in enumerate(LAMS_THEOREM):
        k, spent, proved = 0, 0, 0
        while k < len(EDGES) - 1:
            if k not in per_edge:
                per_edge[k] = model.hazards(static_h, dynamic_features(graph, run.trace, EDGES[k], pool))
            g_index, m = gittins(per_edge[k], k)
            if g_index < lam:
                break
            end = EDGES[k + 1]  # one bin at a time, so the forecast is renewed at every edge
            if t is not None and t <= end:
                spent, proved = t, 1
                break
            if used <= end:
                spent = used
                break
            spent, k = end, k + 1
        out[j] = (proved, spent, secs[min(spent, len(secs) - 1)])
    return out


def fit_dynamic(train: list[Graph], hazard_rows, hazard_feats, scored: int, ctx: Context) -> "DynamicHazard | None":
    """The dynamic hazard for one scored fold: on each training graph, the replayed memory search's trace and that
    theorem's static hazards from a theorem forecaster that saw neither the scored fold nor the graph's own fold."""
    items = []
    for other in sorted({g.seed for g in train}):
        hz = theorem_forecaster(hazard_rows, hazard_feats, exclude_seed={scored, other})
        for g in train:
            if g.seed == other and g.theorem in hazard_feats:
                run = lts(g, ctx.dist, MAX_BUDGET, tie_order(ctx.pool, g.theorem))
                items.append((hz.hazards(hazard_feats[g.theorem]), run, g))
    try:
        return DynamicHazard().fit(items, ctx.pool)
    except ValueError:
        return None


def theorem_forecaster_data():
    """Registered outcomes of the memory arm on every theorem of slices 1 and 2, with goal-text features
    (offline_budget.py): the training data of the theorem-level forecaster, far larger than the collected graphs."""
    import offline_budget as ob
    from experience_speed.tfidf import TfidfIndex
    rows = ob.load(ob.EXPLORE) + ob.load(ob.CONFIRM)
    found = ob.load_found(3) + ob.load_found(4)
    items = [r for r in found if r.get("proof")]
    index = TfidfIndex()
    for r in items:
        index.add(r["goal"])
    feats = {r["theorem"]: ob.features(r["goal"], r["module"], index, items) for r in rows}
    return rows, feats


def theorem_forecaster(rows, feats, exclude_seed):
    """The hazard model of offline_budget.py trained on every registered theorem outside the given fold(s)."""
    import offline_budget as ob
    excluded = set(exclude_seed) if isinstance(exclude_seed, (set, list, tuple)) else {exclude_seed}
    train = [r for r in rows if r["seed"] not in excluded]
    return ob.Hazard(0.1).fit([feats[r["theorem"]] for r in train], [ob.outcome(r, "memory") for r in train])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--slices", default="1,2")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    below_normal()
    t0 = time.time()
    pool = slice3_pool(MENU)
    items = experience()
    memory = Memory(pool, items, K, LAMBDA)
    graphs = []
    for number in [int(x) for x in args.slices.split(",")]:
        graphs += load_graphs(number, pool)
    graphs = [g for g in graphs if g.seed is not None]
    base = Context(pool, memory, [])
    folds = sorted({g.seed for g in graphs})
    print(f"{len(graphs)} graphs in folds {folds}", flush=True)

    grid_policies = {f"lts_mem_k{k}_l{lam}": cached(Memory(pool, items, k, lam)) for k, lam in MEMORY_GRID}
    frequency = cached(Memory(pool, items, len(items), LAMBDA))
    budget_arms = ["lts_uniform", "lts_memory", "lts_frequency", "lts_learned", "luby_memory", "luby_learned",
                   "lts_tuned_seconds"]
    budget_arms += list(grid_policies)
    lam_arms = ["lts_memory_stop", "pandora_calls", "pandora_seconds", "pandora_bayes", "pandora_split"]
    n = len(graphs)
    lam_arms += ["lts_memory_theorem_stop", "lts_memory_dynamic_stop", "lts_tuned_theorem_stop",
                 "lts_tuned_seconds_theorem_stop"]
    settings_of = {a: BUDGETS for a in budget_arms} | {a: LAMS for a in lam_arms} | {
        "pandora_bayes": LAMS_BAYES, "lts_memory_theorem_stop": LAMS_THEOREM, "lts_memory_dynamic_stop": LAMS_THEOREM,
        "lts_tuned_theorem_stop": LAMS_THEOREM, "lts_tuned_seconds_theorem_stop": LAMS_THEOREM}
    res = {a: np.zeros((len(settings_of[a]), n, 3)) for a in budget_arms + lam_arms}
    fold_info = {}
    hazard_rows, hazard_feats = theorem_forecaster_data()
    for f in folds:
        train = [g for g in graphs if g.seed != f]
        ctx = base.with_vocab(build_vocab([g.goal for g in train]))
        model = fit(train, ctx, seed=f)
        consts = fold_constants(train, ctx, seed=f)
        hz = theorem_forecaster(hazard_rows, hazard_feats, exclude_seed=f)
        dyn = fit_dynamic(train, hazard_rows, hazard_feats, f, ctx)
        secs_of = tactic_seconds(train)
        fold_info[f] = {"train": len(train), "vocab": len(ctx.vocab), "hardness_sd": consts["hardness_sd"]}
        for i, g in enumerate(graphs):
            if g.seed == f:
                pg = predict(model, g, ctx)
                hazards = hz.hazards(hazard_feats[g.theorem]) if g.theorem in hazard_feats else None
                for name, arr in replay_theorem(g, pg, consts, ctx, grid_policies, frequency, hazards,
                                                dyn, secs_of).items():
                    res[name][:, i] = arr
        print(f"  fold {f}: {fold_info[f]} ({time.time() - t0:.0f} s)", flush=True)

    budgets_calls = np.array(GRID_PER_THEOREM) * n
    budgets_secs = budgets_calls * 0.05
    all_idx = np.arange(n)
    provable = sum(any(c[0] == "c" for si, s in enumerate(g.states) if expanded(g, si) for c in s["calls"].values())
                   for g in graphs)
    report = {"theorems": n, "provable_in_graph": provable, "folds": folds, "fold_info": fold_info,
              "grid_per_theorem": GRID_PER_THEOREM, "seconds_per_call_scale": 0.05, "arms": {}, "height_calls": {},
              "height_seconds": {}, "bootstrap": {}}
    names = budget_arms + lam_arms
    for name in names:
        settings = settings_of[name]
        report["arms"][name] = [{"setting": settings[j], "proofs": int(res[name][j, :, 0].sum()),
                                 "calls": int(res[name][j, :, 1].sum()),
                                 "seconds": round(float(res[name][j, :, 2].sum()), 1)} for j in range(len(settings))]
        report["height_calls"][name] = heights(res[name], all_idx, budgets_calls, 1)
        report["height_seconds"][name] = heights(res[name], all_idx, budgets_secs, 2)
        report.setdefault("height_triage", {})[name] = heights(res[name], all_idx, np.array(GRID_TRIAGE) * n, 1)
    best_grid = max(grid_policies, key=lambda a: report["height_calls"][a])
    report["best_memory_setting"] = best_grid  # chosen on these same theorems: a retrospective best
    rng = np.random.default_rng(20261112)
    refs = ("lts_memory", best_grid)
    diffs = {(name, ref): [] for name in names for ref in refs if name != ref}
    for _ in range(args.bootstrap):
        idx = rng.integers(0, n, n)
        h = {name: heights(res[name], idx, budgets_calls, 1) for name in names}
        for name, ref in diffs:
            diffs[(name, ref)].append(h[name] - h[ref])
    for (name, ref), d in diffs.items():
        report["bootstrap"][f"{name} - {ref}"] = {"mean": float(np.mean(d)),
                                                 "ci95": [float(np.percentile(d, 2.5)),
                                                          float(np.percentile(d, 97.5))]}
    out = ROOT / "phase2" / "out"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "frontier-cv-results.npz", **res, theorems=np.array([g.theorem for g in graphs]),
                        seeds=np.array([g.seed for g in graphs]))
    (out / "frontier-cv.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{n} theorems, {provable} provable within the depth-two graph; best memory setting {best_grid}")
    for name in names:
        b1 = report["bootstrap"].get(f"{name} - lts_memory")
        b2 = report["bootstrap"].get(f"{name} - {best_grid}")
        extra = ""
        if b1:
            extra += f"  vs lts_memory {b1['mean']:+.2f} [{b1['ci95'][0]:+.2f}, {b1['ci95'][1]:+.2f}]"
        if b2:
            extra += f"  vs best grid {b2['mean']:+.2f} [{b2['ci95'][0]:+.2f}, {b2['ci95'][1]:+.2f}]"
        print(f"{name:22s} height(calls) {report['height_calls'][name]:6.2f}  height(seconds) "
              f"{report['height_seconds'][name]:6.2f}  triage {report['height_triage'][name]:5.2f}{extra}")
    print(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
