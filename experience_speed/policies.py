"""Proposers over one shared tactic pool: uniform, statement-similarity memory, and random-neighbour control.

Memory and control give (1 - lam) / |pool| to every tactic plus lam times q, where q averages, over k neighbours,
each neighbour proof's tactic frequencies within the pool. Neighbours whose proofs use no pool tactic are skipped;
with none left, q is uniform.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from dataclasses import dataclass

from experience_speed.checks import LeakError
from experience_speed.tfidf import TfidfIndex


@dataclass(frozen=True)
class ExperienceItem:
    theorem: str
    module: str
    statement: str
    tactics: tuple[str, ...]
    source: str  # "human": the Mathlib proof of a training theorem; "found": a proof the arm found


def uniform(pool: list[str]):
    share = 1 / len(pool)

    def policy(goals: tuple[str, ...]) -> dict[str, float]:
        return {t: share for t in pool}
    return policy


def mixture(pool: list[str], neighbours: list[ExperienceItem], lam: float) -> dict[str, float]:
    in_pool = set(pool)
    q: Counter[str] = Counter()
    used = 0
    for item in neighbours:
        counts = Counter(t for t in item.tactics if t in in_pool)
        total = sum(counts.values())
        if total:
            used += 1
            for tactic, count in counts.items():
                q[tactic] += count / total
    if not used:
        return {t: 1 / len(pool) for t in pool}
    return {t: (1 - lam) / len(pool) + lam * q[t] / used for t in pool}


def goal_text(goals: tuple[str, ...]) -> str:
    return goals[0] if goals else ""


class Memory:
    def __init__(self, pool: list[str], experience: list[ExperienceItem], k: int, lam: float) -> None:
        self.pool = list(pool)
        self.items: list[ExperienceItem] = []
        self.index = TfidfIndex()
        self.k = k
        self.lam = lam
        for item in experience:
            self._append(item)

    def _append(self, item: ExperienceItem) -> None:
        self.items.append(item)
        self.index.add(item.statement)

    def add(self, item: ExperienceItem) -> None:
        """Online memory: only proofs the arm found itself join during the test sequence."""
        if item.source != "found":
            raise LeakError(f"{item.theorem}: only found proofs may join the experience during the test sequence")
        self._append(item)

    def __call__(self, goals: tuple[str, ...]) -> dict[str, float]:
        neighbours = [self.items[i] for i in self.index.nearest(goal_text(goals), self.k)]
        return mixture(self.pool, neighbours, self.lam)


def stable_seed(*parts: object) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


class RandomNeighbors:
    """The control: the same mixture with k neighbours drawn at random for each state."""

    def __init__(self, pool: list[str], experience: list[ExperienceItem], k: int, lam: float, seed: int,
                 theorem: str) -> None:
        self.pool = list(pool)
        self.items = list(experience)
        self.k = k
        self.lam = lam
        self.seed = seed
        self.theorem = theorem

    def __call__(self, goals: tuple[str, ...]) -> dict[str, float]:
        rng = random.Random(stable_seed(self.seed, self.theorem, *goals))
        neighbours = rng.sample(self.items, min(self.k, len(self.items)))
        return mixture(self.pool, neighbours, self.lam)
