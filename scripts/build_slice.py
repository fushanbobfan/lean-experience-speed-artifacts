"""An experience slice: every 50th Mathlib module starting at a given index, using the proof-graphs extractor and step
counter read-only (nothing is written into proof-graphs). Slice 1 starts at index 0 and slice 2 at 25 (the test
slices); slice 3 starts at 10 and slice 4 at 35, so no module lies in two slices. Tasks follow the harness's rule:
one `by` block of 3 to 20 steps, not generated.

  python scripts/build_slice.py --slice 3 --offset 10 --workers 2
  python scripts/build_slice.py --slice 4 --offset 35 --workers 2
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experience_speed.lean_env import UPSTREAM  # noqa: E402,F401  (puts the proof-graphs scripts on the path)

import run_holdout as holdout  # noqa: E402
import run_mathlib_slice as slice_  # noqa: E402

TAKEN = {0, 25}  # the test slices


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slice", type=int, required=True)
    parser.add_argument("--offset", type=int, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.offset in TAKEN or args.slice in (1, 2):
        raise SystemExit("slices 1 and 2 (offsets 0 and 25) are the test slices")
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    population = slice_.population()
    modules = population[args.offset::slice_.STRIDE]
    print(f"{time.strftime('%H:%M:%S')} population {len(population)}, slice {args.slice}: {len(modules)} modules",
          flush=True)
    started = time.monotonic()
    records, failures = holdout.extract(modules, args.workers)
    print(f"{time.strftime('%H:%M:%S')} extracted {len(records)} proofs, {len(failures)} failed modules, "
          f"{round((time.monotonic() - started) / 60, 1)} min", flush=True)
    rows = holdout.count(records)
    tasks = holdout.candidates(records, rows)
    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    (out / f"slice{args.slice}-tasks.json").write_text(json.dumps(tasks, indent=1, ensure_ascii=False) + "\n",
                                                      encoding="utf-8", newline="\n")
    (out / f"slice{args.slice}-modules.json").write_text(
        json.dumps({"offset": args.offset, "stride": slice_.STRIDE, "population": len(population),
                    "modules": [m for m, _ in modules], "failures": failures}, indent=1) + "\n",
        encoding="utf-8", newline="\n")
    print(f"{time.strftime('%H:%M:%S')} {len(tasks)} tasks in {len({t['module'] for t in tasks})} modules", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
