"""The fixed inputs of every fold: the tactic pool (the menu plus the tactic lines that recur in slice 3's human
proofs across at least two modules) and the experience (the proofs a uniform search with that pool found on the
experience slices, 3 and 4)."""

from __future__ import annotations

from pathlib import Path

from experience_speed.pool import build_pool
from experience_speed.study import human_items, load_found, load_theorems

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXPERIENCE_SLICES = (3, 4)


def slice3_pool(menu: list[str], min_modules: int = 2) -> list[str]:
    return build_pool(menu, human_items(load_theorems(DATA / "experience-slice3.jsonl")), min_modules=min_modules)


def experience(slices: tuple[int, ...] = EXPERIENCE_SLICES):
    items = []
    for number in slices:
        path = DATA / f"slice{number}-found.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path.name}: run scripts/search_experience.py --slice {number} first")
        items += load_found(path)
    return items
