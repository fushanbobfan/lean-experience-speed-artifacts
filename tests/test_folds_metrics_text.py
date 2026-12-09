"""Folds, metrics, the tactic pool and tactic lines of human proofs."""

from __future__ import annotations

import math

import pytest

from experience_speed.folds import module_folds
from experience_speed.metrics import lzma_shared_bits, mean_log2_calls, proved_fraction
from experience_speed.policies import ExperienceItem
from experience_speed.pool import build_pool
from experience_speed.proof_text import tactic_lines


def test_folds_partition_modules_deterministically():
    modules = [f"M{i}" for i in range(23)]
    folds = module_folds(modules, k=5, seed=20261022)
    assert sorted(m for fold in folds for m in fold) == sorted(modules)
    assert all(not set(a) & set(b) for i, a in enumerate(folds) for b in folds[i + 1:])
    assert sorted(len(f) for f in folds) == [4, 4, 5, 5, 5]
    assert module_folds(list(reversed(modules)), k=5, seed=20261022) == folds


def test_mean_log2_calls_censors_failures_at_the_budget():
    calls = {"t1": 4, "t2": None, "t3": 1}
    assert mean_log2_calls(calls, budget=16, analysis=["t1", "t2", "t3"]) == pytest.approx((2 + 4 + 0) / 3)


def test_proved_fraction_counts_within_budget():
    assert proved_fraction({"t1": 4, "t2": None, "t3": 20}, budget=16) == pytest.approx(1 / 3)


def test_shared_bits_are_larger_for_text_seen_before():
    proof = "simp only [Finset.sum_comm, Finset.mul_sum, mul_comm]"
    seen = lzma_shared_bits(proof, "intro x\n" + proof + "\nomega\n")
    unseen = lzma_shared_bits(proof, "intro x\nomega\nlinarith\npositivity\n")
    assert seen > unseen


def test_pool_keeps_menu_and_tactics_from_two_modules():
    experience = [ExperienceItem("t1", "M1", "s", ("simp", "ring_nf", "exact h1"), "human"),
                  ExperienceItem("t2", "M2", "s", ("ring_nf", "exact h2"), "human"),
                  ExperienceItem("t3", "M2", "s", ("exact h1",), "human")]
    pool = build_pool(["simp", "omega"], experience, min_modules=2)
    assert pool == ["simp", "omega", "exact h1", "ring_nf"]


PROOF = """intro x hx
  · simp [foo]
  · rcases h with ⟨a, b⟩
    exact a -- the left part
  -- a comment
  have h2 : x = 1 := by
    omega
  calc a = b := by rfl
    _ = c := hc
  exact h2"""


def test_tactic_lines():
    assert tactic_lines(PROOF) == ["intro x hx", "simp [foo]", "rcases h with ⟨a, b⟩", "exact a", "omega",
                                   "exact h2"]
