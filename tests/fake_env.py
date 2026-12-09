"""A proof tree without Lean, for tests: outcomes are listed per (path, tactic)."""

from __future__ import annotations

from experience_speed.search import Outcome


class FakeEnv:
    def __init__(self, root_goals: tuple[str, ...], outcomes: dict[tuple[tuple[str, ...], str], Outcome]) -> None:
        self._root = root_goals
        self.outcomes = outcomes
        self.calls: list[tuple[tuple[str, ...], str]] = []

    def root_goals(self) -> tuple[str, ...]:
        return self._root

    def apply(self, path: tuple[str, ...], tactic: str) -> Outcome:
        self.calls.append((path, tactic))
        return self.outcomes.get((path, tactic), Outcome("failed"))


def child(*goals: str) -> Outcome:
    return Outcome("child", tuple(goals))


CLOSED = Outcome("closed")

# Root goal G. Tactics a, b, c. `a` leads to G1, where only `c` closes; `b` leads to G2, where only `a` closes.
TREE = {
    ((), "a"): child("G1"),
    ((), "b"): child("G2"),
    (("a",), "c"): CLOSED,
    (("b",), "a"): CLOSED,
}

# Probabilities a guided proposer gives at each goal.
GUIDED = {
    ("G",): {"a": 0.6, "b": 0.3, "c": 0.1},
    ("G1",): {"a": 0.5, "b": 0.4, "c": 0.1},
    ("G2",): {"a": 0.9, "b": 0.05, "c": 0.05},
}


def guided_policy(goals: tuple[str, ...]) -> dict[str, float]:
    return dict(GUIDED[goals])


def uniform_policy(goals: tuple[str, ...]) -> dict[str, float]:
    return {"a": 1 / 3, "b": 1 / 3, "c": 1 / 3}


def make_env() -> FakeEnv:
    return FakeEnv(("G",), dict(TREE))
