"""Turn registration.draft.json into registration.json: drop the draft note, pin every dependency by SHA-256, and
check the result with the auto-research pipeline's own validation. Registering stays a separate, deliberate step:

  python scripts/finalize_registration.py --check     # validate only, write nothing
  python scripts/finalize_registration.py             # write registration.json
  cd "D:\\ucla\\technical research\\auto-research" && python -m autoresearch register <this project>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = Path(r"D:\ucla\technical research\auto-research")
UPSTREAM = Path(r"D:\ucla\Rowling的神奇知识库\LEAN with Rowling!\proof-graphs")
DATA_FILES = ("experience-slice1.jsonl", "experience-slice2.jsonl", "experience-slice3.jsonl",
              "experience-slice4.jsonl", "slice3-found.jsonl", "slice4-found.jsonl")
UPSTREAM_FILES = ("scripts/search_harness.py", "scripts/lean_repl.py", "scripts/run_linearizations.py")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dependencies() -> list[dict[str, str]]:
    paths = sorted((ROOT / "experience_speed").glob("*.py"))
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
    draft = json.loads((ROOT / "registration.draft.json").read_text(encoding="utf-8"))
    registration = {k: v for k, v in draft.items() if not k.startswith("_")}
    registration["dependencies"] = dependencies()
    sys.path.insert(0, str(PIPELINE))
    from autoresearch import registration as regmod
    problems = regmod.validate(registration) + regmod.checker_problems(registration.get("checker_validation"))
    if problems:
        print("problems:\n  " + "\n  ".join(problems))
        return 1
    budgets = {arm: cfg["budget_tactic_calls"] for arm, cfg in registration["arms"].items()}
    print(f"valid: {len(registration['hypotheses'])} hypotheses, {len(registration['dependencies'])} dependencies, "
          f"budgets {budgets}")
    if not args.check:
        (ROOT / "registration.json").write_text(json.dumps(registration, indent=1, ensure_ascii=False) + "\n",
                                                encoding="utf-8", newline="\n")
        print("wrote registration.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
