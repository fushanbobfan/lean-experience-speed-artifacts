"""A whole fold without Lean: test theorems in families whose closing tactic the experience slice already shows."""

from __future__ import annotations

import json
import math

import pytest

from experience_speed.checks import LeakError
from experience_speed.policies import ExperienceItem
from experience_speed.search import Outcome
from experience_speed.study import ARMS, Theorem, fold_metrics, fold_of, run_fold, split, tie_order

MENU = ["simp", "omega", "ring", "rfl", "trivial", "decide"]
FAMILIES = {"Nat": "omega", "Ring": "ring", "Set": "simp", "Order": "exact le_rfl", "Group": "exact mul_one"}
POOL = MENU + ["exact le_rfl", "exact mul_one"]
ARM_CONFIG = {
    "uniform": {"budget_tactic_calls": 64},
    "memory": {"k": 3, "lambda": 0.5, "budget_tactic_calls": 64},
    "memory_online": {"k": 3, "lambda": 0.5, "budget_tactic_calls": 64},
    "control": {"k": 3, "lambda": 0.5, "budget_tactic_calls": 64},
}


def corpus() -> list[Theorem]:
    return [Theorem(f"M{m}", f"{family}.lemma{m}_{i}", 10 * i + 1, f"⊢ {family}.thing x{m} = y", (tactic,))
            for m in range(10) for i, (family, tactic) in enumerate(FAMILIES.items())]


def experience() -> list[ExperienceItem]:
    return [ExperienceItem(f"X{m}:{family}.old{m}", f"X{m}", f"⊢ {family}.thing z{m} = w", (tactic,), "experience")
            for m in range(4) for family, tactic in FAMILIES.items()]


class OneTacticTask:
    """Each theorem closes with its family's tactic and nothing else."""

    def __init__(self, theorem: Theorem) -> None:
        self.theorem = theorem

    def root_goals(self):
        return (self.theorem.goal,)

    def apply(self, path, tactic):
        return Outcome("closed") if not path and tactic == self.theorem.tactics[0] else Outcome("failed")

    def close(self):
        pass


class FakeRunner:
    def __init__(self, module, group):
        self.group = group
        self.closed = False

    def __iter__(self):
        for theorem in self.group:
            yield theorem.declaration, OneTacticTask(theorem)

    def close(self):
        self.closed = True


def fold(tmp_path, seed=1, **kwargs):
    return run_fold(seed, ARM_CONFIG, corpus(), experience(), POOL, FakeRunner, tmp_path / f"fold-{seed}.jsonl",
                    exclude=set(), **kwargs)


def test_seeds_map_to_folds():
    assert fold_of(1) == (1, 0) and fold_of(5) == (1, 4) and fold_of(101) == (2, 0)
    with pytest.raises(ValueError):
        fold_of(6)


def test_split_keeps_modules_apart():
    rest, test = split(corpus(), 0)
    assert {t.module for t in rest}.isdisjoint({t.module for t in test})
    assert len(rest) + len(test) == 50


def test_tie_order_is_a_fixed_shuffle_per_theorem():
    assert tie_order(POOL, "M1:a") == tie_order(POOL, "M1:a")
    assert sorted(tie_order(POOL, "M1:a")) == sorted(POOL)
    assert len({tuple(tie_order(POOL, f"M1:t{i}")) for i in range(10)}) > 1


def test_fold_runs_all_arms_and_resumes(tmp_path):
    rows = fold(tmp_path)
    assert rows and all(set(r["arms"]) == set(ARMS) for r in rows)
    assert [r["position"] for r in rows] == list(range(len(rows)))
    again = fold(tmp_path)
    assert again == rows
    assert len((tmp_path / "fold-1.jsonl").read_text(encoding="utf-8").splitlines()) == len(rows)


def test_memory_beats_uniform_and_control(tmp_path):
    rows = fold(tmp_path)
    uniform = fold_metrics(rows, "uniform", 64)
    memory = fold_metrics(rows, "memory", 64)
    control = fold_metrics(rows, "control", 64)
    assert memory["mean_log2_calls"] < control["mean_log2_calls"] < uniform["mean_log2_calls"] + 1e-9
    assert memory["mean_log2_speedup"] > 0 and memory["mean_bits_removed"] > 0
    assert math.isfinite(memory["proved_fraction_64"])


def test_experience_from_a_test_module_is_rejected(tmp_path):
    rest, test = split(corpus(), 0)
    leaked = experience() + [ExperienceItem("x", test[0].module, "⊢ g", ("simp",), "experience")]
    with pytest.raises(LeakError):
        run_fold(1, ARM_CONFIG, corpus(), leaked, POOL, FakeRunner, tmp_path / "f.jsonl", exclude=set())


def test_only_restricts_the_test_theorems(tmp_path):
    _, test = split(corpus(), 0)
    chosen = {test[0].id, test[-1].id}
    rows = fold(tmp_path, only=chosen)
    assert {r["theorem"] for r in rows} == chosen


def test_results_rows_are_json(tmp_path):
    fold(tmp_path)
    for line in (tmp_path / "fold-1.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        assert row["seed"] == 1 and row["poolSize"] == len(POOL)
