"""Smoke test against real Lean: pose one slice-1 theorem, run Levin tree search with the uniform proposer over the
menu, and read the module's human proofs.

  python scripts/smoke_lean.py --module Mathlib.Logic.Nontrivial.Defs --declaration Decidable.exists_ne --budget 40
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experience_speed.checks import check_exact_calls, check_levin_order  # noqa: E402
from experience_speed.lean_env import MENU, UPSTREAM, LeanTask, lean_key, module_experience  # noqa: E402
from experience_speed.policies import uniform  # noqa: E402
from experience_speed.search import levin_tree_search  # noqa: E402

BELOW_NORMAL = 0x4000


def below_normal_priority() -> None:
    if sys.platform == "win32":
        kernel = ctypes.windll.kernel32
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), BELOW_NORMAL)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", required=True)
    parser.add_argument("--declaration", required=True)
    parser.add_argument("--budget", type=int, default=40)
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "runs" / "smoke"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    below_normal_priority()
    tasks = json.loads((UPSTREAM / "experiments" / "search-v0.3" / "tasks.json").read_text(encoding="utf-8"))
    in_module = [(t["declaration"], t["line"]) for t in tasks if t["module"] == args.module]
    line = dict(in_module)[args.declaration]

    started = time.monotonic()
    task = LeanTask(args.module, args.declaration, line)
    posed = time.monotonic() - started
    policy = uniform(MENU)
    try:
        result = levin_tree_search(task, policy, args.budget, key=lean_key)
    finally:
        task.close()
    check_exact_calls(result)
    check_levin_order(result, policy)
    searched = time.monotonic() - started - posed

    experience = module_experience(args.module, in_module)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    record = {"module": args.module, "declaration": args.declaration, "line": line, "budget": args.budget,
              "poseSeconds": round(posed, 1), "searchSeconds": round(searched, 1), "proved": result.proved,
              "calls": result.calls, "callsAtProof": result.calls_at_proof, "proof": result.proof,
              "log2PiProof": result.log2_pi_proof, "timeouts": result.timeouts, "poses": task.poses,
              "replays": task.replays, "trace": result.trace, "experience": experience}
    (out / f"{args.declaration}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n",
                                                   encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in record.items() if k not in ("trace", "experience")}, ensure_ascii=False))
    for row in experience:
        print(row["declaration"], "posable" if row["posable"] else "not posable", row["tactics"])
    return 0 if result.proved else 1


if __name__ == "__main__":
    raise SystemExit(main())
