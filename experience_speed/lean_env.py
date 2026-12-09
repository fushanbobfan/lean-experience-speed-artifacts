"""Mathlib theorems posed by the proof-graphs harness, used read-only.

`LeanTask` poses one theorem with the harness's `ModuleSession` (the module elaborated up to the theorem, which
is restated as an `example`) and applies tactics through its `LeanRepl`. A closing tactic counts as closed only
when the whole script re-checks from the statement. After a timeout the REPL restarts; the theorem is posed again
and proof states are rebuilt by replaying their tactic paths, which are not counted as calls.

`module_experience` reads, for every task of one module, the root goal and the human proof's tactic lines.
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from typing import Any

from experience_speed.proof_text import tactic_lines
from experience_speed.search import Outcome

UPSTREAM = Path(r"D:\ucla\Rowling的神奇知识库\LEAN with Rowling!\proof-graphs")
UPSTREAM_FILES = ("scripts/search_harness.py", "scripts/lean_repl.py", "scripts/run_linearizations.py")
sys.path.insert(0, str(UPSTREAM / "scripts"))

import search_harness as harness  # noqa: E402
from lean_repl import LeanRepl, ReplTimeout  # noqa: E402
from run_linearizations import find_lake  # noqa: E402

MENU = list(harness.MENU)


class NotPosable(Exception):
    pass


class ReplayError(Exception):
    pass


def source_path(module: str) -> Path:
    return UPSTREAM / ".lake" / "packages" / "mathlib" / (module.replace(".", "/") + ".lean")


def lean_key(goals: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(harness.canonical_goal(g) for g in goals)


class LeanTask:
    """One theorem on a REPL session. Standalone, it starts its own REPL and poses the theorem; built by
    `ModuleRunner`, it starts from a theorem the module's session already posed and shares that REPL."""

    def __init__(self, module: str, declaration: str, line: int, timeout: float = 60.0,
                 shared: tuple[Any, Any, Any] | None = None) -> None:
        self.module = module
        self.declaration = declaration
        self.line = line
        self.poses = 0
        self.replays = 0
        self.replay_failures = 0
        if shared is None:
            self.repl = LeanRepl(find_lake(), timeout=timeout, imports=None)
            self.owns_repl = True
            self._pose()
        else:
            self.repl, self.session, made = shared
            self.owns_repl = False
            self._start(made)

    def _start(self, made: Any) -> None:
        self.task = made
        self.states: dict[tuple[str, ...], int] = {(): made.proof_state}
        self.generation = self.repl.restarts
        self.poses += 1

    def _pose(self) -> None:
        self.session = harness.ModuleSession(self.repl, self.module, source_path(self.module),
                                             [(self.declaration, self.line)])
        made = None
        for _, made in self.session.tasks_in_order():
            break
        if made is None:
            raise NotPosable(f"{self.module}.{self.declaration}")
        self._start(made)

    def root_goals(self) -> tuple[str, ...]:
        return (self.task.goal,)

    def _state(self, path: tuple[str, ...]) -> int:
        if self.repl.restarts != self.generation:
            self._pose()
        for i in range(len(path)):
            prefix = path[:i + 1]
            if prefix not in self.states:
                result = self.repl.tactic(self.states[path[:i]], path[i])
                self.replays += 1
                if result is None:
                    raise ReplayError(f"{path[:i + 1]} no longer applies")
                self.states[prefix] = result[1]
        return self.states[path]

    def apply(self, path: tuple[str, ...], tactic: str) -> Outcome:
        """A path that no longer replays after the theorem was posed again counts as a failed call."""
        try:
            state = self._state(path)
        except (ReplayError, ReplTimeout):
            self.replay_failures += 1
            if self.repl.restarts != self.generation:
                self._pose()
            return Outcome("failed")
        started = time.monotonic()
        try:
            result = self.repl.tactic(state, tactic)
        except ReplTimeout:
            seconds = time.monotonic() - started
            self._pose()
            return Outcome("timeout", seconds=seconds)
        if result is None:
            return Outcome("failed", seconds=time.monotonic() - started)
        goals, proof_state = result
        if not goals:
            accepted = self.session.verify(self.task, list(path) + [tactic])
            return Outcome("closed" if accepted else "failed", seconds=time.monotonic() - started)
        self.states[path + (tactic,)] = proof_state
        return Outcome("child", tuple(goals), seconds=time.monotonic() - started)

    def close(self) -> None:
        if self.owns_repl:
            self.repl.close()


class ModuleRunner:
    """The given theorems of one module, posed in source order on one REPL session, as `(declaration, task)`
    pairs; the task is None when the harness cannot pose the theorem. After a timeout restarts the REPL, the
    remaining theorems are posed on a fresh module session."""

    def __init__(self, module: str, tasks: list[tuple[str, int]], timeout: float = 60.0) -> None:
        self.module = module
        self.lines = dict(tasks)
        self.repl = LeanRepl(find_lake(), timeout=timeout, imports=None)
        self.sessions = 0

    def __iter__(self):
        remaining = list(self.lines)
        while remaining:
            session = harness.ModuleSession(self.repl, self.module, source_path(self.module),
                                            [(name, self.lines[name]) for name in remaining])
            self.sessions += 1
            generation = self.repl.restarts
            restarted = False
            for name, made in session.tasks_in_order():
                remaining.remove(name)
                if made is None:
                    yield name, None
                    continue
                yield name, LeanTask(self.module, name, self.lines[name], shared=(self.repl, session, made))
                if self.repl.restarts != generation:
                    restarted = True
                    break
            if not restarted:
                for name in remaining:
                    yield name, None
                return

    def close(self) -> None:
        self.repl.close()


def human_proof_body(session: Any, name: str, by_line: int) -> str | None:
    """The tactic block after `:= by` of a declaration, located as `ModuleSession.tasks_in_order` does."""
    if name not in session.ranges:
        return None
    line, column, end_line, end_column = session.ranges[name]
    start = session.with_modifiers(harness.offset_of(session.lines, line, column))
    end = harness.offset_of(session.lines, end_line, end_column)
    declaration = session.text[start:end]
    by_offset = harness.offset_of(session.lines, by_line, 0) - start
    for candidate in re.finditer(r":=\s*by\b", declaration):
        if candidate.end() > by_offset:
            return declaration[candidate.end():]
    return None


def module_experience(module: str, tasks: list[tuple[str, int]], timeout: float = 60.0) -> list[dict[str, Any]]:
    repl = LeanRepl(find_lake(), timeout=timeout, imports=None)
    try:
        session = harness.ModuleSession(repl, module, source_path(module), tasks)
        lines = dict(tasks)
        rows = []
        for name, made in session.tasks_in_order():
            body = human_proof_body(session, name, lines[name])
            rows.append({"module": module, "declaration": name, "line": lines[name], "posable": made is not None,
                         "goal": made.goal if made else None, "statement": made.statement if made else None,
                         "body": body, "tactics": tactic_lines(body) if body else []})
        return rows
    finally:
        repl.close()
