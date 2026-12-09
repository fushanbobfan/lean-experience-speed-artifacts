"""Read every task of a slice in Lean: its root goal as the harness poses it, and its human proof's tactic lines.

Resumable: a module whose marker row is already in the output is skipped. Runs at below-normal priority.

  python scripts/extract_experience.py --slice 1
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experience_speed.lean_env import UPSTREAM, module_experience  # noqa: E402

SLICES = {
    1: ["experiments/search-v0.3/tasks.json"],
    2: ["experiments/holdout-v0.1/tasks.json", "experiments/search-v0.11/tasks.json"],
    3: [ROOT / "data" / "slice3-tasks.json"],  # written by scripts/build_slice.py
    4: [ROOT / "data" / "slice4-tasks.json"],
    5: [ROOT / "data" / "slice5-tasks.json"],  # the sealed test slice of phase 2 (offset 40)
}


def below_normal_priority() -> None:
    if sys.platform == "win32":
        kernel = ctypes.windll.kernel32
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)


def slice_tasks(number: int) -> list[dict]:
    tasks: list[dict] = []
    for name in SLICES[number]:
        tasks += json.loads((UPSTREAM / name).read_text(encoding="utf-8"))  # an absolute path stays as it is
    return tasks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slice", type=int, choices=sorted(SLICES), required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    below_normal_priority()
    part = f".part{args.shard}" if args.shards > 1 else ""
    out = Path(args.out) if args.out else ROOT / "data" / f"experience-slice{args.slice}{part}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("done"):
                done.add(row["module"])
    by_module: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for task in slice_tasks(args.slice):
        by_module[task["module"]].append((task["declaration"], task["line"]))
    modules = [m for i, m in enumerate(sorted(by_module)) if i % args.shards == args.shard]
    print(f"{time.strftime('%H:%M:%S')} slice {args.slice}: {len(modules)} modules, {len(done)} done", flush=True)
    for index, module in enumerate(modules, 1):
        if module in done:
            continue
        started = time.monotonic()
        try:
            rows = module_experience(module, by_module[module])
            error = None
        except Exception:  # noqa: BLE001 - recorded, and the module counts as done with an error
            rows, error = [], traceback.format_exc(limit=3)[-600:]
        seconds = round(time.monotonic() - started, 1)
        with out.open("a", encoding="utf-8", newline="\n") as sink:
            for row in rows:
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.write(json.dumps({"module": module, "done": True, "seconds": seconds, "tasks": len(rows),
                                   "error": error}, ensure_ascii=False) + "\n")
        posable = sum(r["posable"] for r in rows)
        print(f"{time.strftime('%H:%M:%S')} [{index}/{len(modules)}] {module}: {posable}/{len(by_module[module])} "
              f"posable, {seconds} s{' ERROR' if error else ''}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
