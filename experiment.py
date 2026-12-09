"""Entry point for the auto-research pipeline: `run(arm, seed, config)` returns one arm's metrics on one fold.

The four arms of a fold are computed together, theorem by theorem, the first time any arm of that fold runs; the
theorems of a module share one Lean session. Rows go to results/fold-<seed>.jsonl, and later calls for the fold read
them.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from experience_speed.study import experience_text, fold_metrics, fold_of, load_theorems, run_fold  # noqa: E402


def open_module(module, theorems):
    from experience_speed.lean_env import ModuleRunner
    return ModuleRunner(module, [(t.declaration, t.line) for t in theorems])


def run(arm: str, seed: int, config: dict) -> dict:
    from experience_speed.inputs import experience as load_experience, slice3_pool
    from experience_speed.lean_env import MENU, lean_key
    registration = json.loads((ROOT / "registration.json").read_text(encoding="utf-8"))
    arms = registration["arms"]
    slice_number, _ = fold_of(seed)
    theorems = load_theorems(ROOT / "data" / f"experience-slice{slice_number}.jsonl")
    experience = load_experience()
    pool = slice3_pool(MENU, int(arms["memory"].get("min_modules", 2)))
    store = ROOT / "results" / f"fold-{seed}.jsonl"
    store.parent.mkdir(parents=True, exist_ok=True)
    rows = run_fold(seed, arms, theorems, experience, pool, open_module, store, key=lean_key,
                    log=lambda message: print(time.strftime("%H:%M:%S"), message, flush=True))
    return fold_metrics(rows, arm, int(arms[arm]["budget_tactic_calls"]), experience_text(experience))
