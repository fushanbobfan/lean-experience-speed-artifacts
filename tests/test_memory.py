"""The experience a fold's memory may use, and what may join it during the test sequence."""

from __future__ import annotations

import pytest

from experience_speed.checks import LeakError, check_no_leak
from experience_speed.policies import ExperienceItem, Memory


def item(theorem, module, tactics, statement="x", source="human"):
    return ExperienceItem(theorem=theorem, module=module, statement=statement, tactics=tuple(tactics), source=source)


TEST = [("M3", "M3.t1"), ("M3", "M3.t2")]


def test_training_experience_passes():
    experience = [item("M1.t1", "M1", ["simp"]), item("M2.t1", "M2", ["omega"])]
    check_no_leak(experience, TEST)


def test_test_proof_in_experience_is_rejected():
    """A planted defect: a test theorem's human proof in the static experience."""
    experience = [item("M1.t1", "M1", ["simp"]), item("M3.t2", "M3", ["ring"])]
    with pytest.raises(LeakError):
        check_no_leak(experience, TEST)


def test_test_module_in_experience_is_rejected():
    experience = [item("M3.helper", "M3", ["simp"])]
    with pytest.raises(LeakError):
        check_no_leak(experience, TEST)


def test_online_memory_accepts_found_proofs_of_earlier_test_theorems_only():
    memory = Memory(["simp", "ring"], [item("M1.t1", "M1", ["simp"])], k=1, lam=0.5)
    memory.add(item("M3.t1", "M3", ["ring"], source="found"))
    with pytest.raises(LeakError):
        memory.add(item("M3.t2", "M3", ["ring"], source="human"))
