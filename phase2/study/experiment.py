"""Entry point for the auto-research pipeline, phase 2: `run(arm, seed, config)` returns one search's metrics on one
fold, replayed on the fold's collected depth-two graphs.

Seeds 1-5 are the registered module folds of slice 1 (development data, scored out of fold: the forecasters, their
vocabulary and their constants come from the other folds only; the tuned memory setting was chosen on these same
folds, so its development score is retrospective). Seeds 501-510 are the ten module folds of slice 5 (the sealed test),
cut from the pinned list of its posable theorems and scored with models trained on development data only. A sealed
fold fails loudly when a theorem of the list has neither a collected graph nor a logged failure to pose.

Every search of a fold is replayed once and cached under phase2/study/cache, keyed by the digest of the code, the
pinned inputs and the fold's graphs, so a replay made before any of them changed is never reused.

Metrics, each over the fold's theorems, failed theorems included:
- height_calls: the mean, over total budgets of 1 to 600 calls per theorem (41 log-spaced points), of the fraction of
  the fold's theorems the search proves within that total, taking the best of its settings (budgets or lam) that fit.
- height_seconds: the same with seconds, the budgets scaled by a fixed 0.05 s per call.
- height_triage: the same over 0.1 to 1 call per theorem (11 points), budgets too small to try every theorem once.
- proved_fraction_max and calls_per_theorem_max: proofs and cost at the search's most generous setting (most calls).
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "phase2"))

SECONDS_PER_CALL = 0.05
DEV_SEEDS = (1, 2, 3, 4, 5)
TEST_SEEDS = tuple(range(501, 511))
FROZEN = ROOT / "phase2" / "data" / "dev-graphs-frozen.jsonl"  # the development graphs pinned at registration
SLICE5 = ROOT / "data" / "experience-slice5.jsonl"  # the sealed slice's posable theorems, pinned at registration
UNPOSED = ROOT / "phase2" / "data" / "depth2-slice5-unposed.log"
CODE = ("phase2/evaluate.py", "phase2/replay.py", "phase2/forecast.py", "phase2/offline_budget.py",
        "phase2/study/experiment.py")


def load_frozen(pool):
    """The pinned development graphs (not the collector's growing part files)."""
    from replay import Graph
    graphs = []
    for line in FROZEN.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            g = Graph.from_row(row, pool)
            g.seed = row.get("seed")
            graphs.append(g)
    return graphs


def sealed_partition() -> dict[str, int]:
    """theorem id -> confirm seed, from the pinned slice-5 theorem list: the module folds of experience_speed/folds.py
    over the modules of its posable theorems, ten parts."""
    from experience_speed.folds import module_folds
    from experience_speed.study import FOLD_SEED, load_theorems
    theorems = load_theorems(SLICE5)
    folds = module_folds([t.module for t in theorems], len(TEST_SEEDS), FOLD_SEED)
    seed_of_module = {m: TEST_SEEDS[i] for i, fold in enumerate(folds) for m in fold}
    return {t.id: seed_of_module[t.module] for t in theorems}


def unposed() -> set[str]:
    """Theorems the collector logged as not posable and never collected."""
    if not UNPOSED.exists():
        return set()
    return {json.loads(l)["theorem"] for l in UNPOSED.read_text(encoding="utf-8").splitlines() if l.strip()}


def digest(seed: int, theorems: list[str]) -> str:
    h = hashlib.sha256()
    for rel in CODE:
        h.update((ROOT / rel).read_bytes())
    h.update(FROZEN.read_bytes())
    if SLICE5.exists():
        h.update(SLICE5.read_bytes())
    h.update(json.dumps([seed, sorted(theorems)]).encode())
    return h.hexdigest()[:16]


def fold_graphs(seed: int, pool):
    import evaluate as ev
    dev = [g for g in load_frozen(pool) if g.seed is not None]
    if seed in DEV_SEEDS:
        return dev, [g for g in dev if g.seed != seed], [g for g in dev if g.seed == seed]
    if seed not in TEST_SEEDS:
        raise ValueError(f"seed {seed} is no registered fold")
    part = sealed_partition()
    expected = {t for t, s in part.items() if s == seed}
    graphs = [g for g in ev.load_graphs(5, pool) if part.get(g.theorem) == seed]
    missing = expected - {g.theorem for g in graphs} - unposed()
    if missing:
        raise RuntimeError(f"fold {seed}: {len(missing)} theorems have no graph and no logged failure to pose, e.g. "
                           f"{sorted(missing)[:3]}")
    return dev, dev, graphs


def fold_replay(seed: int) -> dict:
    """Every search on every theorem of the fold, cached by the digest of code, inputs and the fold's graphs."""
    import evaluate as ev
    from experience_speed.inputs import experience, slice3_pool
    from experience_speed.lean_env import MENU
    from experience_speed.policies import Memory
    from forecast import build_vocab

    pool = slice3_pool(MENU)
    _, train, test = fold_graphs(seed, pool)
    if not test:
        raise RuntimeError(f"fold {seed} has no theorems")
    cache = STUDY / "cache" / f"replay-{seed}-{digest(seed, [g.theorem for g in test])}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    items = experience()
    base = ev.Context(pool, Memory(pool, items, ev.K, ev.LAMBDA), [])
    ctx = base.with_vocab(build_vocab([g.goal for g in train]))
    model = ev.fit(train, ctx, seed=seed)
    consts = ev.fold_constants(train, ctx, seed=seed)
    hazard_rows, hazard_feats = ev.theorem_forecaster_data()
    if seed in TEST_SEEDS:  # the sealed theorems' own features, from the same function
        import offline_budget as ob
        from experience_speed.tfidf import TfidfIndex
        found = [r for r in ob.load_found(3) + ob.load_found(4) if r.get("proof")]
        index = TfidfIndex()
        for r in found:
            index.add(r["goal"])
        for g in test:
            hazard_feats[g.theorem] = ob.features(g.goal, g.module, index, found)
    hz = ev.theorem_forecaster(hazard_rows, hazard_feats, exclude_seed=seed)
    k, lam = ev.TUNED
    tuned_name = f"lts_mem_k{k}_l{lam}"
    grid = {tuned_name: ev.cached(Memory(pool, items, k, lam))}
    frequency = ev.cached(Memory(pool, items, len(items), ev.LAMBDA))
    dyn = ev.fit_dynamic(train, hazard_rows, hazard_feats, seed, ctx)
    secs_of = ev.tactic_seconds(train)
    per_arm: dict[str, list] = {}
    for g in test:
        pg = ev.predict(model, g, ctx)
        hazards = hz.hazards(hazard_feats[g.theorem])
        for name, arr in ev.replay_theorem(g, pg, consts, ctx, grid, frequency, hazards, dyn, secs_of).items():
            per_arm.setdefault(name, []).append(arr)
    out = {name: np.stack(rows, axis=1) for name, rows in per_arm.items()}
    out["lts_memory_tuned"] = out[tuned_name]
    out["_meta"] = {"theorems": [g.theorem for g in test], "train": len(train), "hardness_sd": consts["hardness_sd"]}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(out))
    return out


def run(arm: str, seed: int, config: dict) -> dict:
    import evaluate as ev
    arr = fold_replay(seed)[arm]  # settings x theorems x (proved, calls, seconds)
    n = arr.shape[1]
    budgets = np.array(ev.GRID_PER_THEOREM) * n
    pts_calls = [(float(arr[j, :, 1].sum()), int(arr[j, :, 0].sum())) for j in range(arr.shape[0])]
    pts_secs = [(float(arr[j, :, 2].sum()), int(arr[j, :, 0].sum())) for j in range(arr.shape[0])]
    generous = int(np.argmax([c for c, _ in pts_calls]))  # the setting that spends the most
    triage = np.array(ev.GRID_TRIAGE) * n
    return {"height_calls": float(ev.envelope(pts_calls, budgets).mean() / n),
            "height_seconds": float(ev.envelope(pts_secs, budgets * SECONDS_PER_CALL).mean() / n),
            "height_triage": float(ev.envelope(pts_calls, triage).mean() / n),
            "proved_fraction_max": pts_calls[generous][1] / n, "calls_per_theorem_max": pts_calls[generous][0] / n,
            "theorems": n}
