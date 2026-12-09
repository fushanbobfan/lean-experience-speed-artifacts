"""The replay must give back what Lean gave: Levin tree search replayed on each collected graph ("full" world) has
to match the rerun made live during collection, call for call, for the uniform, memory and control arms; and the rerun
has to match the registered run in results/.

  python phase2/check_replay.py phase2/data/depth2-slice1*.jsonl
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "phase2"))

from experience_speed.inputs import experience, slice3_pool  # noqa: E402
from experience_speed.lean_env import MENU  # noqa: E402
from experience_speed.policies import Memory, RandomNeighbors, uniform  # noqa: E402
from experience_speed.study import tie_order  # noqa: E402
from replay import Graph, lts  # noqa: E402

K, LAMBDA, BUDGET = 8, 0.5, 512


def registered() -> dict[str, dict]:
    out = {}
    for path in (ROOT / "results").glob("fold-*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[row["theorem"]] = row
    return out


def main(patterns: list[str]) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pool = slice3_pool(MENU)
    items = experience()
    memory = Memory(pool, items, K, LAMBDA)
    reg = registered()
    rows = []
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            rows += [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    checked = replay_mismatch = registered_mismatch = 0
    for row in rows:
        if "states" not in row:
            continue
        graph = Graph.from_row(row, pool)
        order = tie_order(pool, row["theorem"])
        policies = {"uniform": uniform(pool), "memory": memory}
        if row.get("seed") is not None:
            policies["control"] = RandomNeighbors(pool, items, K, LAMBDA, row["seed"], row["theorem"])
        for arm, policy in policies.items():
            run = lts(graph, policy, BUDGET, order, world="full")
            live = row["reruns"][arm]
            got = run.calls if run.proved else None
            checked += 1
            if got != live["callsAtProof"] or (not run.proved and run.calls != live["calls"]) or run.unavailable:
                replay_mismatch += 1
                print(f"replay != rerun: {row['theorem']} {arm}: replay {got} ({run.calls} calls, "
                      f"{run.unavailable} unavailable), rerun {live['callsAtProof']} ({live['calls']} calls)")
            old = reg.get(row["theorem"], {}).get("arms", {}).get(arm)
            if old is not None and old["callsAtProof"] != live["callsAtProof"]:
                registered_mismatch += 1
                print(f"rerun != registered: {row['theorem']} {arm}: rerun {live['callsAtProof']}, registered "
                      f"{old['callsAtProof']} (registered timeouts {old['timeouts']})")
    print(f"checked {checked} (theorem, arm) pairs in {len(rows)} rows: {replay_mismatch} replay mismatches, "
          f"{registered_mismatch} differences from the registered runs")
    return 1 if replay_mismatch else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
