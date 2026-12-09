"""Proposer probabilities over the shared pool."""

from __future__ import annotations

import pytest

from experience_speed.policies import ExperienceItem, Memory, RandomNeighbors, uniform
from experience_speed.tfidf import tokens

POOL = ["a", "b", "c"]


def item(theorem, statement, tactics, module="M1"):
    return ExperienceItem(theorem=theorem, module=module, statement=statement, tactics=tuple(tactics), source="human")


def test_uniform_spreads_evenly():
    p = uniform(POOL)(("anything",))
    assert p == pytest.approx({"a": 1 / 3, "b": 1 / 3, "c": 1 / 3})


def test_memory_mixes_neighbour_tactics():
    experience = [item("t1", "Nat.add n 0 = n", ["a", "a", "b"]),
                  item("t2", "List.length (l ++ m)", ["c"])]
    memory = Memory(POOL, experience, k=1, lam=0.5)
    p = memory(("Nat.add k 0 = k",))
    assert p == pytest.approx({"a": 1 / 6 + 1 / 3, "b": 1 / 6 + 1 / 6, "c": 1 / 6})
    assert sum(p.values()) == pytest.approx(1.0)


def test_tactics_outside_the_pool_are_ignored():
    memory = Memory(POOL, [item("t1", "Nat.succ n", ["zzz", "a"])], k=1, lam=0.5)
    p = memory(("Nat.succ m",))
    assert p == pytest.approx({"a": 1 / 6 + 1 / 2, "b": 1 / 6, "c": 1 / 6})


def test_neighbour_without_pool_tactics_leaves_uniform():
    memory = Memory(POOL, [item("t1", "Nat.succ n", ["zzz"])], k=1, lam=0.5)
    assert memory(("Nat.succ m",)) == pytest.approx({"a": 1 / 3, "b": 1 / 3, "c": 1 / 3})


def test_random_neighbours_are_deterministic_and_ignore_similarity():
    experience = [item(f"t{i}", f"Thing{i} x", [POOL[i % 3]]) for i in range(30)]
    control = RandomNeighbors(POOL, experience, k=3, lam=0.5, seed=7, theorem="T")
    first = control(("Thing0 x",))
    assert control(("Thing0 x",)) == first
    other_seed = RandomNeighbors(POOL, experience, k=3, lam=0.5, seed=8, theorem="T")
    draws = {tuple(sorted(other_seed(("Thing0 x",)).items()))}
    draws |= {tuple(sorted(RandomNeighbors(POOL, experience, 3, 0.5, s, "T")(("Thing0 x",)).items()))
              for s in range(9, 20)}
    assert len(draws) > 1
    assert sum(first.values()) == pytest.approx(1.0)


def test_tokens_keep_mathematical_content():
    goal = ("α : Type u_1\ninst✝¹ : LinearOrder α\ninst✝ : SuccOrder α\na b✝ : α\nha : ¬IsMax a\nb : α\n"
            "⊢ Icc (succ a) b = Ioc a b")
    assert tokens(goal) == ["LinearOrder", "SuccOrder", "¬", "IsMax", "Icc", "succ", "=", "Ioc"]
    assert tokens("∀ (n : ℕ), Nat.add n 0 = n") == ["∀", "ℕ", "Nat.add", "0", "="]
    assert tokens("⊢ ∀ (x₁ y' : α), x₁ ≤ y' → Monotone f") == ["∀", "≤", "→", "Monotone"]
