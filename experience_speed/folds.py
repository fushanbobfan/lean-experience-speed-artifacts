"""Module-level folds: each module's theorems are tested together, in one fold."""

from __future__ import annotations

import random


def module_folds(modules: list[str], k: int, seed: int) -> list[list[str]]:
    ordered = sorted(set(modules))
    random.Random(seed).shuffle(ordered)
    size, extra = divmod(len(ordered), k)
    folds: list[list[str]] = []
    start = 0
    for i in range(k):
        end = start + size + (1 if i < extra else 0)
        folds.append(ordered[start:end])
        start = end
    return folds
