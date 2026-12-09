"""The pilot: the 30 slice-1 theorems drawn with random.Random(1022), which no fold tests, run with every arm at the
largest budget in the draft, with the slice-3 experience and pool. It measures seconds per theorem, to set the
registered budget, and checks that every arm runs end to end. Its rows are never analysed. Resumable; below-normal
priority.

  python scripts/pilot.py --out pilot-v2
"""

from __future__ import annotations

import argparse
import ctypes
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experience_speed.inputs import experience as load_experience, slice3_pool  # noqa: E402
from experience_speed.lean_env import MENU, ModuleRunner, lean_key  # noqa: E402
from experience_speed.study import FOLDS, load_theorems, pilot_ids, run_fold, split  # noqa: E402

ARMS = {
    "uniform": {"budget_tactic_calls": 512},
    "memory": {"k": 8, "lambda": 0.5, "budget_tactic_calls": 512},
    "memory_online": {"k": 8, "lambda": 0.5, "budget_tactic_calls": 512},
    "control": {"k": 8, "lambda": 0.5, "budget_tactic_calls": 512},
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="pilot-v2")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    theorems = load_theorems(ROOT / "data" / "experience-slice1.jsonl")
    experience = load_experience()
    pool = slice3_pool(MENU)
    pilot = pilot_ids(theorems)
    out = ROOT / args.out
    out.mkdir(exist_ok=True)
    started = time.monotonic()
    rows = []
    for seed in range(1, FOLDS + 1):
        _, test = split(theorems, seed - 1)
        mine = {t.id for t in test} & pilot
        if not mine:
            continue
        rows += run_fold(seed, ARMS, theorems, experience, pool,
                         lambda module, group: ModuleRunner(module, [(t.declaration, t.line) for t in group]),
                         out / f"pilot-fold-{seed}.jsonl", key=lean_key, exclude=set(), only=mine,
                         log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))
    done = [r for r in rows if not r.get("skipped")]
    summary = {"theorems": len(rows), "skipped": len(rows) - len(done), "experience": len(experience),
               "poolSize": len(pool), "wallSeconds": round(time.monotonic() - started, 1),
               "leanCalls": sum(r["leanCalls"] for r in done),
               "provedByArm": {a: sum(bool(r["arms"][a]["proved"]) for r in done) for a in ARMS},
               "medianCallsAtProof": {a: statistics.median([r["arms"][a]["callsAtProof"] for r in done
                                                            if r["arms"][a]["proved"]] or [0]) for a in ARMS}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
