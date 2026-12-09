"""Every tactic of the pool at the root of a theorem and at every distinct state one tactic reaches: the search graph to
depth two, with each call's outcome and seconds. Then the registered uniform, memory and control searches run again on
top of that graph, so the file also checks that the registered runs reproduce.

Any search restricted to proofs of at most two tactics can be replayed exactly from these files, whatever order it
tries the pairs in, because every (state, tactic) outcome it could ask for is recorded. States are keyed by the
harness's canonical goals, as the registered search keys them, so a state reached by two tactics is one state. Calls
the reruns make at depth three join the graph too, marked by their state's depth.

One line per theorem in phase2/data/depth2-slice<N>[<tag>][.part<k>].jsonl. Resumable. The theorems of a module share
one Lean session, as in the registered runs. Idle priority by default, so it only takes CPU nothing else wants.

  python phase2/collect_depth2.py --slice 1 --shard 0 --shards 6
"""

from __future__ import annotations

import argparse
import ctypes
import itertools
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experience_speed.inputs import DATA, experience, slice3_pool  # noqa: E402
from experience_speed.lean_env import MENU, ModuleRunner, lean_key  # noqa: E402
from experience_speed.policies import Memory, RandomNeighbors, uniform  # noqa: E402
from experience_speed.search import Outcome, levin_tree_search  # noqa: E402
from experience_speed.study import load_theorems, pilot_ids, summary, tie_order  # noqa: E402

PRIORITY = {"idle": 0x40, "below": 0x4000}
CODE = {"closed": "c", "failed": "f", "timeout": "t"}
STATUS = {"c": "closed", "f": "failed", "t": "timeout"}
K, LAMBDA, BUDGET = 8, 0.5, 512


class GraphEnv:
    """Serves (path, tactic) from the theorem's graph; a pair not in the graph yet runs in Lean and joins it."""

    def __init__(self, task, pool: list[str]) -> None:
        self.task = task
        self.pool = pool
        self.tidx = {t: i for i, t in enumerate(pool)}
        root = tuple(task.root_goals())
        self.states = [{"goals": list(root), "depth": 0, "via": [], "calls": {}}]
        self.index = {lean_key(root): 0}
        self.state_of: dict[tuple[str, ...], int] = {(): 0}
        self.lean_calls = 0

    def root_goals(self) -> tuple[str, ...]:
        return tuple(self.states[0]["goals"])

    def _run(self, si: int, ti: int) -> list:
        state = self.states[si]
        via = tuple(self.pool[i] for i in state["via"])
        outcome = self.task.apply(via, self.pool[ti])
        self.lean_calls += 1
        if outcome.status == "child":
            key = lean_key(tuple(outcome.goals))
            if key not in self.index:
                self.index[key] = len(self.states)
                self.states.append({"goals": list(outcome.goals), "depth": state["depth"] + 1,
                                    "via": state["via"] + [ti], "calls": {}})
                self.state_of[via + (self.pool[ti],)] = self.index[key]
            return ["n", self.index[key], round(outcome.seconds, 4)]
        return [CODE[outcome.status], -1, round(outcome.seconds, 4)]

    def expand(self, si: int) -> None:
        for ti in range(len(self.pool)):
            if ti not in self.states[si]["calls"]:
                self.states[si]["calls"][ti] = self._run(si, ti)

    def apply(self, path: tuple[str, ...], tactic: str) -> Outcome:
        si = self.state_of[path]
        ti = self.tidx[tactic]
        record = self.states[si]["calls"].get(ti)
        if record is None:
            record = self.states[si]["calls"][ti] = self._run(si, ti)
        code, nxt, seconds = record
        if code == "n":
            self.state_of.setdefault(path + (tactic,), nxt)
            return Outcome("child", tuple(self.states[nxt]["goals"]), seconds)
        return Outcome(STATUS[code], (), seconds)


def collect(task, pool: list[str], max_expanded: int, policies: dict) -> dict:
    env = GraphEnv(task, pool)
    started = time.monotonic()
    env.expand(0)
    depth1 = [i for i, s in enumerate(env.states) if s["depth"] == 1]
    for si in depth1[:max_expanded]:
        env.expand(si)
    graph_calls, graph_seconds = env.lean_calls, round(time.monotonic() - started, 2)
    reruns = {}
    for arm, policy in policies.items():
        result = levin_tree_search(env, policy, BUDGET, key=lean_key, order=tie_order(pool, task_id(task)))
        reruns[arm] = summary(result, len(pool))
    states = [{"goals": s["goals"], "depth": s["depth"], "via": s["via"],
               "calls": [[ti] + rec for ti, rec in sorted(s["calls"].items())]} for s in env.states]
    return {"states": states, "depth1": len(depth1), "expanded": 1 + min(len(depth1), max_expanded),
            "capped": len(depth1) > max_expanded, "graphCalls": graph_calls, "graphSeconds": graph_seconds,
            "leanCalls": env.lean_calls, "reruns": reruns}


def iterate(runner, module: str):
    """The module's (declaration, task) pairs; an error while posing ends the module, which is retried on resume
    (its theorems already written stay done)."""
    try:
        yield from runner
    except Exception as error:  # noqa: BLE001
        print(f"{time.strftime('%H:%M:%S')} {module}: stopped ({error!r}); the rest is retried on resume", flush=True)


def written(out_dir: Path, slice_number: int, tag: str) -> set[str]:
    """Theorems already in this run's output: depth2-slice<N><tag>.jsonl and its .part<k> files, nothing else (a
    pilot's tagged files are another run)."""
    done = set()
    names = {f"depth2-slice{slice_number}{tag}.jsonl"}
    for path in out_dir.glob(f"depth2-slice{slice_number}{tag}*.jsonl"):
        rest = path.name[len(f"depth2-slice{slice_number}{tag}"):]
        if path.name in names or (rest.startswith(".part") and rest[5:-6].isdigit()):
            done |= {json.loads(l)["theorem"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}
    return done


def claim(folder: Path, module: str, takeover: bool = True) -> bool:
    """Claim a module for this worker. A claim whose worker is gone is taken over only when `takeover` is set: the
    first pass leaves such modules (often ones the memory guard stopped for their size) to the later sweeps."""
    import psutil
    path = folder / (module.replace(".", "_") + ".claim")
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            owner = int(path.read_text(encoding="utf-8").strip() or 0)
        except (OSError, ValueError):
            return False
        if (owner and psutil.pid_exists(owner)) or not takeover:
            return False
        lock = path.with_suffix(".takeover")
        try:  # one worker at a time may take a stale claim over
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        try:
            current = path.read_text(encoding="utf-8").strip()
            if current != str(owner):
                return False  # another worker took it between our read and our lock
            path.write_text(str(os.getpid()), encoding="utf-8")
            return True
        finally:
            os.close(fd)
            os.remove(lock)
    with os.fdopen(fd, "w", encoding="utf-8") as sink:
        sink.write(str(os.getpid()))
    return True


def task_id(task) -> str:
    return f"{task.module}:{task.declaration}"


def registered_seeds(slice_number: int) -> dict[str, int]:
    seeds = (1, 2, 3, 4, 5) if slice_number == 1 else (101, 102, 103, 104, 105)
    out = {}
    for seed in seeds:
        path = ROOT / "results" / f"fold-{seed}.jsonl"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    out[json.loads(line)["theorem"]] = seed
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slice", type=int, required=True, choices=(1, 2, 5))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--max-expanded", type=int, default=200, help="depth-one states expanded per theorem")
    parser.add_argument("--limit", type=int, default=0, help="stop after this many theorems (a pilot)")
    parser.add_argument("--tag", default="", help="suffix of the output file, e.g. --tag=-pilot")
    parser.add_argument("--priority", choices=sorted(PRIORITY), default="idle")
    parser.add_argument("--reruns", choices=("all", "uniform", "none"), default="all",
                        help="which registered searches to rerun on the graph: uniform alone adds almost no Lean calls")
    parser.add_argument("--claims", action="store_true",
                        help="take modules from one shared queue: each module is claimed by a file, so any number of "
                             "workers can run and stop at any time (--shard then only names the output file)")
    parser.add_argument("--reverse", action="store_true",
                        help="walk the module queue from the end (a worker that should meet the others in the middle)")
    parser.add_argument("--sealed", action="store_true",
                        help="log progress without outcomes, for a test slice nobody may look at before registration")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.platform == "win32":  # typed, so the pseudo-handle -1 reaches the call intact; Lean inherits the class
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), PRIORITY[args.priority]):
            raise OSError("SetPriorityClass failed")

    theorems = load_theorems(DATA / f"experience-slice{args.slice}.jsonl")
    if args.slice == 1:
        excluded = pilot_ids(theorems)
        theorems = [t for t in theorems if t.id not in excluded]
    pool = slice3_pool(MENU)
    items = experience()
    memory = Memory(pool, items, K, LAMBDA)
    seeds = registered_seeds(args.slice)
    out_dir = ROOT / "phase2" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    part = f".part{args.shard}" if args.shards > 1 else ""
    out = out_dir / f"depth2-slice{args.slice}{args.tag}{part}.jsonl"
    done = written(out_dir, args.slice, args.tag)  # every part file of this run's name counts
    modules = sorted({t.module for t in theorems})
    mine = set(modules) if args.claims else {m for i, m in enumerate(modules) if i % args.shards == args.shard}
    claims = out_dir / f"claims-slice{args.slice}{args.tag}"
    claims.mkdir(exist_ok=True)
    pending = sorted((t for t in theorems if t.id not in done and t.module in mine), key=lambda t: (t.module, t.line))
    if args.limit:
        pending = pending[:max(0, args.limit - len(done))]
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} slice {args.slice} shard {args.shard}/{args.shards}: pool {len(pool)}, "
          f"experience {len(items)}, {len(pending)} pending, {len(done)} done", flush=True)
    count = 0
    for sweep in range(3 if args.claims else 1):
        if sweep and args.limit:
            break  # a pilot stops at its limit
        if sweep:  # modules whose worker was stopped: their claims are stale now, and their theorems not all done
            done = written(out_dir, args.slice, args.tag)
            pending = sorted((t for t in theorems if t.id not in done and t.module in mine),
                             key=lambda t: (t.module, t.line))
            if not pending:
                break
            print(f"{time.strftime('%H:%M:%S')} sweep {sweep}: {len(pending)} theorems left", flush=True)
        count += collect_modules(args, pending, out, out_dir, claims, pool, items, memory, seeds, takeover=sweep > 0)
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} shard {args.shard}: finished {count}", flush=True)
    return 0


def collect_modules(args, pending, out, out_dir, claims, pool, items, memory, seeds, takeover: bool = True) -> int:
    count = 0
    groups = [(m, list(g)) for m, g in itertools.groupby(pending, key=lambda t: t.module)]
    if args.reverse:
        groups.reverse()
    for module, group in groups:
        group = list(group)
        if args.claims:
            if not claim(claims, module, takeover):
                continue
            finished = written(out_dir, args.slice, args.tag)  # others may have finished part of the module
            group = [t for t in group if t.id not in finished]
            if not group:
                continue
        by_name = {t.declaration: t for t in group}
        try:
            runner = ModuleRunner(module, [(t.declaration, t.line) for t in group])
        except Exception as error:  # noqa: BLE001 - logged; the module is retried on the next resume
            print(f"{time.strftime('%H:%M:%S')} {module}: could not start ({error!r}); retried on resume", flush=True)
            continue
        try:
            for declaration, task in iterate(runner, module):
                theorem = by_name[declaration]
                row = {"theorem": theorem.id, "module": module, "line": theorem.line, "goal": theorem.goal,
                       "poolSize": len(pool), "seed": seeds.get(theorem.id)}
                started = time.monotonic()
                if task is None:  # not written, so a passing failure to pose is retried on resume
                    print(f"{time.strftime('%H:%M:%S')} {theorem.id}: not posed; retried on resume", flush=True)
                    with (out_dir / f"depth2-slice{args.slice}{args.tag}-unposed.log").open(
                            "a", encoding="utf-8", newline="\n") as sink:
                        sink.write(json.dumps({"theorem": theorem.id, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
                                   + "\n")
                    continue
                else:
                    policies = {"uniform": uniform(pool), "memory": memory}
                    if row["seed"] is not None:
                        policies["control"] = RandomNeighbors(pool, items, K, LAMBDA, row["seed"], theorem.id)
                    if args.reruns != "all":
                        policies = {"uniform": policies["uniform"]} if args.reruns == "uniform" else {}
                    try:
                        row |= collect(task, pool, args.max_expanded, policies)
                    except Exception as error:  # noqa: BLE001 - not written, so the theorem is retried on resume
                        print(f"{time.strftime('%H:%M:%S')} {theorem.id}: failed ({error!r}); retried on resume",
                              flush=True)
                        continue
                    finally:
                        task.close()
                    row["replayFailures"] = task.replay_failures
                    row["poses"] = task.poses
                row["seconds"] = round(time.monotonic() - started, 2)
                with out.open("a", encoding="utf-8", newline="\n") as sink:
                    sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
                if "states" in row and args.sealed:
                    print(f"{time.strftime('%H:%M:%S')} {theorem.id}: {row['leanCalls']} Lean calls, "
                          f"{row['seconds']} s", flush=True)
                elif "states" in row:
                    closing = sum(1 for s in row["states"] for c in s["calls"] if c[1] == "c")
                    proved = {a: r["callsAtProof"] for a, r in row["reruns"].items()}
                    print(f"{time.strftime('%H:%M:%S')} {theorem.id}: depth-1 states {row['depth1']}, graph calls "
                          f"{row['graphCalls']} in {row['graphSeconds']} s, closing calls {closing}, reruns {proved}, "
                          f"{row['seconds']} s", flush=True)
                else:
                    print(f"{time.strftime('%H:%M:%S')} {theorem.id}: skipped", flush=True)
        finally:
            runner.close()
    return count


if __name__ == "__main__":
    raise SystemExit(main())
