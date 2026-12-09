"""TF-IDF retrieval of the experience statements most similar to a goal, over the goal's mathematical content.

A goal as Lean prints it has hypothesis lines (`a b : α`, `inst✝ : LinearOrder α`) and a target after `⊢`. The
tokens are its identifiers and mathematical symbols, without the names the hypothesis lines declare (local names
such as `a`, `ha`), single-letter names with optional digits, primes or subscripts (bound variables and universes
such as `x`, `i₁`, `u`), punctuation and brackets, inaccessible-name marks (`✝`, superscripts), universe names
(`u_1`) and the words `Type`, `Sort`, `Prop`, `inst` and `⊢`. What remains is mostly constants, type classes and notation
(`LinearOrder`, `SuccOrder`, `Icc`, `succ`, `≤`), the mathematical content two statements can share.
"""

from __future__ import annotations

import math
import re
from collections import Counter

TOKEN = re.compile(r"[^\W\d][\w.'!?]*|\d+|\S")
NAME = re.compile(r"[^\W\d][\w.'!?]*")
MARKS = re.compile(r"[✝⁰¹²³⁴⁵⁶⁷⁸⁹]+")
UNIVERSE = re.compile(r"u_\d+$")
VARIABLE = re.compile(r"[A-Za-zα-ωΑ-Ω][0-9'₀-₉]*")  # bound variables and universe names by Mathlib convention
PUNCTUATION = set("()[]{}⟨⟩,:;|.`'\"")
STRUCTURAL = {"Type", "Sort", "Prop", "inst", "⊢"}


def local_names(text: str) -> set[str]:
    """Names declared by the hypothesis lines: unindented lines `names : type` before the `⊢` line."""
    lines = text.split("\n")
    if not any(line.startswith("⊢") for line in lines):
        return set()
    names: set[str] = set()
    for line in lines:
        if line.startswith("⊢"):
            break
        if line[:1].isspace() or " : " not in line:
            continue
        for name in line.split(" : ", 1)[0].split():
            name = MARKS.sub("", name)
            if NAME.fullmatch(name):
                names.add(name)
    return names


def tokens(text: str) -> list[str]:
    local = local_names(text)
    out = []
    for raw in TOKEN.findall(text):
        token = MARKS.sub("", raw).rstrip(".")
        if not token or token in local or token in STRUCTURAL or UNIVERSE.match(token) or VARIABLE.fullmatch(token):
            continue
        if all(ch in PUNCTUATION for ch in token):
            continue
        out.append(token)
    return out


class TfidfIndex:
    def __init__(self) -> None:
        self.docs: list[Counter[str]] = []
        self.df: Counter[str] = Counter()
        self._vectors: list[dict[str, float]] | None = None

    def add(self, text: str) -> None:
        counts = Counter(tokens(text))
        self.docs.append(counts)
        self.df.update(counts.keys())
        self._vectors = None

    def _idf(self, token: str) -> float:
        return math.log((1 + len(self.docs)) / (1 + self.df.get(token, 0))) + 1

    def _vector(self, counts: Counter[str]) -> dict[str, float]:
        vector = {t: c * self._idf(t) for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vector.values()))
        return {t: v / norm for t, v in vector.items()} if norm else {}

    def nearest(self, text: str, k: int) -> list[int]:
        """Indices of the k most similar documents; ties keep insertion order."""
        if self._vectors is None:
            self._vectors = [self._vector(d) for d in self.docs]
        query = self._vector(Counter(tokens(text)))
        scores = [sum(query.get(t, 0.0) * v for t, v in doc.items()) for doc in self._vectors]
        return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
