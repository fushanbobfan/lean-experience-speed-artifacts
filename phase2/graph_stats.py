"""What the collected depth-two graphs look like: how often a tactic call fails, makes a new state or closes the goal,
per tactic and in all, and what the calls cost in seconds.

  python phase2/graph_stats.py            # slices 1 and 2; needs the collected graphs in phase2/data (not included)
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "phase2"))

from experience_speed.inputs import slice3_pool  # noqa: E402
from experience_speed.lean_env import MENU  # noqa: E402
from evaluate import expanded, load_graphs  # noqa: E402


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pool = slice3_pool(MENU)
    graphs = load_graphs(1, pool) + load_graphs(2, pool)
    codes = Counter()
    per_tactic = defaultdict(Counter)
    seconds = defaultdict(float)
    states = provable1 = provable2 = 0
    closers_at_root = []
    for g in graphs:
        root_close = [ti for ti, rec in g.states[0]["calls"].items() if rec[0] == "c"]
        closers_at_root.append(len(root_close))
        provable1 += bool(root_close)
        deep = any(rec[0] == "c" for si, s in enumerate(g.states) if si and expanded(g, si) for rec in s["calls"].values())
        provable2 += bool(root_close) or deep
        for si, s in enumerate(g.states):
            if not expanded(g, si):
                continue
            states += 1
            for ti, (code, nxt, sec) in s["calls"].items():
                kind = "new" if code == "n" and nxt not in (si, 0) else ("same" if code == "n" else code)
                codes[kind] += 1
                per_tactic[pool[ti]][kind] += 1
                seconds[pool[ti]] += sec
    total = sum(codes.values())
    print(f"{len(graphs)} graphs, {states} expanded states, {total} calls")
    print(f"provable in one step {provable1}, in at most two {provable2}")
    for kind in ("f", "t", "same", "new", "c"):
        print(f"  {kind:5s} {codes[kind]:8d} ({codes[kind] / total:.3%})")
    print("closing tactics at the root of root-provable theorems:",
          Counter(c for c in closers_at_root if c).most_common(8))
    print("\ntactic            calls    close    new    fail   seconds/call")
    rows = sorted(per_tactic.items(), key=lambda kv: -(kv[1]["c"] + kv[1]["new"]))
    for tactic, c in rows[:40]:
        n = sum(c.values())
        print(f"{tactic[:16]:16s} {n:6d} {c['c'] / n:8.3%} {c['new'] / n:7.2%} {c['f'] / n:7.2%} {seconds[tactic] / n:9.3f}")
    never = [t for t, c in per_tactic.items() if c["c"] == 0 and c["new"] == 0]
    print(f"\n{len(never)} tactics never closed or made a new state:", never[:30])
    slow = sorted(seconds.items(), key=lambda kv: -kv[1])[:10]
    print("most total seconds:", [(t, round(s)) for t, s in slow])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
