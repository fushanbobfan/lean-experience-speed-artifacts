"""Merge data/<name>.part*.jsonl into data/<name>.jsonl, one line per record, in a fixed order (module, then the
records of a module before its done marker, then line and declaration), so the merged file's hash does not depend
on how the work was sharded. The parts stay where they are.

  python scripts/merge_parts.py experience-slice3
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def order(row: dict) -> tuple:
    module = row.get("module", "")
    return (module, 1 if row.get("done") else 0, row.get("line", 0), row.get("declaration", row.get("theorem", "")))


def main() -> int:
    name = sys.argv[1]
    parts = sorted(DATA.glob(f"{name}.part*.jsonl"))
    if not parts:
        print(f"no parts for {name}")
        return 1
    rows = [json.loads(line) for part in parts for line in part.read_text(encoding="utf-8").splitlines() if line]
    keys = [json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows]
    if len(set(keys)) != len(keys):
        print(f"duplicate records across parts of {name}")
        return 1
    rows.sort(key=order)
    target = DATA / f"{name}.jsonl"
    target.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print(f"{target.name}: {len(rows)} records from {len(parts)} parts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
