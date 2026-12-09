"""Tactic strings from the text of a human tactic proof.

One line is one tactic once indentation, a leading focus dot and a trailing comment are removed. Lines that only
open a block (ending in `by`, `=>`, `:=` or `with`), structural lines (`calc`, `_`, `case`, `next`, `|`), comment
lines, and lines with unbalanced brackets (parts of a tactic spread over several lines) are skipped.
"""

from __future__ import annotations

import re

PAIRS = {"(": ")", "[": "]", "{": "}", "⟨": "⟩"}
STRUCTURAL = re.compile(r"(calc|_|case|next|\|)(\s|$)")
OPENS_BLOCK = re.compile(r"(\bby|=>|:=|\bwith)$")


def balanced(text: str) -> bool:
    return all(text.count(o) == text.count(c) for o, c in PAIRS.items())


def tactic_lines(body: str) -> list[str]:
    out: list[str] = []
    for raw in body.split("\n"):
        line = raw.strip()
        line = re.sub(r"\s--.*$", "", line).strip()
        line = re.sub(r"^[·.]\s*", "", line)
        if not line or line.startswith("--") or STRUCTURAL.match(line) or OPENS_BLOCK.search(line):
            continue
        if not balanced(line):
            continue
        out.append(line)
    return out
