"""Turn phase2/study/registration.draft.json into registration.json: freeze the development graphs collected so far
into one pinned file, pin every dependency by SHA-256, and check the result with the auto-research pipeline's own
validation. Registering stays a separate, deliberate step:

  python phase2/study/finalize_registration.py --check     # validate only, write nothing
  python phase2/study/finalize_registration.py             # freeze the graphs, write registration.json
  cd "D:\\ucla\\technical research\\auto-research" && python -m autoresearch register <phase2/study>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]
PIPELINE = Path(r"D:\ucla\technical research\auto-research")
UPSTREAM = Path(r"D:\ucla\Rowling的神奇知识库\LEAN with Rowling!\proof-graphs")
DATA_FILES = ("experience-slice1.jsonl", "experience-slice2.jsonl", "experience-slice3.jsonl",
              "experience-slice4.jsonl", "experience-slice5.jsonl", "slice3-found.jsonl", "slice4-found.jsonl",
              "slice5-tasks.json", "slice5-modules.json")
UPSTREAM_FILES = ("scripts/search_harness.py", "scripts/lean_repl.py", "scripts/run_linearizations.py")
FROZEN = ROOT / "phase2" / "data" / "dev-graphs-frozen.jsonl"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze() -> int:
    """Every collected slice-1 graph row with a search graph, once per theorem, sorted by theorem."""
    rows = {}
    data = ROOT / "phase2" / "data"
    paths = sorted(data.glob("depth2-slice1.part*.jsonl")) + sorted(data.glob("depth2-slice1.jsonl"))
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if "states" in row:
                    rows.setdefault(row["theorem"], line)
    FROZEN.write_text("".join(rows[k] + "\n" for k in sorted(rows)), encoding="utf-8", newline="\n")
    return len(rows)


def dependencies() -> list[dict[str, str]]:
    paths = sorted((ROOT / "experience_speed").glob("*.py"))
    paths += [ROOT / "phase2" / name for name in ("replay.py", "forecast.py", "evaluate.py", "offline_budget.py",
                                                  "collect_depth2.py", "test_replay.py")]
    paths += [STUDY / "experiment.py", FROZEN]
    paths += sorted((ROOT / "results").glob("fold-*.jsonl"))
    paths += [ROOT / "data" / name for name in DATA_FILES]
    paths += [UPSTREAM / name for name in UPSTREAM_FILES]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SystemExit("missing dependencies:\n  " + "\n  ".join(missing))
    return [{"path": str(p), "sha256": sha256(p)} for p in paths]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if not args.check:
        print(f"froze {freeze()} development graphs into {FROZEN.name}")
    elif not FROZEN.exists():
        print("note: no frozen graphs yet; --check pins nothing for them")
    draft = json.loads((STUDY / "registration.draft.json").read_text(encoding="utf-8"))
    registration = {k: v for k, v in draft.items() if not k.startswith("_")}
    registration["checker_validation"] = {
        "command": ["python", "-m", "pytest", "-q", "../test_replay.py"],  # the pipeline runs it in phase2/study
        "known_good": "On hand-built graphs the replayed Levin tree search equals experience_speed/search.py call for "
                      "call; the Pandora rule opens boxes in p/c order and stops below lam; LubyTS follows Luby's "
                      "sequence; the split and failure-learning rules follow their stated indices.",
        "known_bad": ["../test_replay.py::test_pandora_with_a_fifo_order_would_differ",
                      "../test_replay.py::test_a_complete_state_at_depth_two_stays_out_of_the_depth2_world"]}
    if FROZEN.exists():
        registration["dependencies"] = dependencies()
    sys.path.insert(0, str(PIPELINE))
    from autoresearch import registration as regmod
    problems = regmod.validate(registration) + regmod.checker_problems(registration.get("checker_validation"))
    if problems:
        print("problems:\n  " + "\n  ".join(problems))
        return 1
    print(f"valid: {len(registration['hypotheses'])} hypotheses, {len(registration.get('dependencies', []))} "
          f"dependencies, {len(registration['arms'])} arms")
    if not args.check:
        (STUDY / "registration.json").write_text(json.dumps(registration, indent=1, ensure_ascii=False) + "\n",
                                                 encoding="utf-8", newline="\n")
        print("wrote registration.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
