"""The experience: a uniform Levin tree search, at the study's budget, with its per-theorem tie order and the fixed
pool, on every posable theorem of an experience slice; one line per theorem in data/slice<N>-found.jsonl, proved or
not. The theorems of a module share one Lean session. Resumable; below-normal priority.

  python scripts/search_experience.py --slice 3 --budget 512 --shard 0 --shards 3
"""

from __future__ import annotations

import argparse
import ctypes
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experience_speed.checks import check_exact_calls, check_levin_order  # noqa: E402
from experience_speed.inputs import DATA, slice3_pool  # noqa: E402
from experience_speed.lean_env import MENU, ModuleRunner, lean_key  # noqa: E402
from experience_speed.policies import uniform  # noqa: E402
from experience_speed.search import levin_tree_search  # noqa: E402
from experience_speed.study import load_theorems, tie_order  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slice", type=int, required=True, choices=(3, 4))
    parser.add_argument("--budget", type=int, default=512)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    theorems = load_theorems(DATA / f"experience-slice{args.slice}.jsonl")
    pool = slice3_pool(MENU)
    part = f".part{args.shard}" if args.shards > 1 else ""
    out = DATA / f"slice{args.slice}-found{part}.jsonl"
    done = set()
    for path in (out, DATA / f"slice{args.slice}-found.jsonl"):
        if path.exists():
            done |= {json.loads(l)["theorem"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}
    modules = sorted({t.module for t in theorems})
    mine = {m for i, m in enumerate(modules) if i % args.shards == args.shard}
    pending = sorted((t for t in theorems if t.id not in done and t.module in mine), key=lambda t: (t.module, t.line))
    print(f"{time.strftime('%H:%M:%S')} slice {args.slice}: pool {len(pool)}, {len(theorems)} theorems, "
          f"{len(done)} done", flush=True)
    policy = uniform(pool)
    for module, group in itertools.groupby(pending, key=lambda t: t.module):
        group = list(group)
        by_name = {t.declaration: t for t in group}
        started = time.monotonic()
        runner = ModuleRunner(module, [(t.declaration, t.line) for t in group])
        proved = 0
        try:
            for declaration, task in runner:
                theorem = by_name[declaration]
                row = {"theorem": theorem.id, "module": module, "goal": theorem.goal, "budget": args.budget,
                       "poolSize": len(pool)}
                if task is None:
                    row["skipped"] = True
                else:
                    try:
                        result = levin_tree_search(task, policy, args.budget, key=lean_key,
                                                   order=tie_order(pool, theorem.id))
                    finally:
                        task.close()
                    check_exact_calls(result)
                    check_levin_order(result)
                    proved += result.proved
                    row |= {"proof": list(result.proof) if result.proof else None,
                            "callsAtProof": result.calls_at_proof, "calls": result.calls,
                            "timeouts": result.timeouts, "seconds": round(result.seconds, 3),
                            "replayFailures": task.replay_failures}
                with out.open("a", encoding="utf-8", newline="\n") as sink:
                    sink.write(json.dumps(row, ensure_ascii=False) + "\n")
        finally:
            runner.close()
        print(f"{time.strftime('%H:%M:%S')} {module}: {proved}/{len(group)} proved, "
              f"{round(time.monotonic() - started, 1)} s, {runner.sessions} session(s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
