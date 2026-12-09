"""The shared tactic pool: the menu, then training tactics that recur across modules."""

from __future__ import annotations

from collections import defaultdict


def build_pool(menu: list[str], experience, min_modules: int = 2) -> list[str]:
    modules: dict[str, set[str]] = defaultdict(set)
    for item in experience:
        for tactic in item.tactics:
            modules[tactic].add(item.module)
    extra = [t for t, ms in modules.items() if len(ms) >= min_modules and t not in menu]
    extra.sort(key=lambda t: (-len(modules[t]), t))
    return list(menu) + extra
