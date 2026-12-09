"""The forecaster: from a proof state and a tactic, the chance the tactic closes the state, the chance it makes a new
state, the chance that new state can be closed in one more step, and the seconds the call takes.

Everything it reads is known before the call: the state's goals as Lean prints them, the tactic, the state's depth,
the tactic that made the state, and the memory's probability for the tactic (the registered memory proposer). It is
trained on collected depth-two graphs (phase2/collect_depth2.py), where every tactic was tried at the root and at
every state one tactic reaches, so each label is observed, never inferred from a search that skipped the pair.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from experience_speed.tfidf import tokens

SYMBOLS = ("∀", "∃", "↔", "→", "¬", "∧", "∨", "=", "≠", "≤", "<", "∈", "∉", "⊆", "⊂", "∑", "∏", "∫", "⁻¹", "•", "∘",
           "fun", "Finset", "Set", "ℕ", "ℤ", "ℚ", "ℝ", "ℂ", "List", "Filter", "Tendsto", "deriv", "Continuous",
           "Measurable", "↑", "⊤", "⊥", "⊔", "⊓", "Function", "Nat", "Polynomial", "Matrix", "∣", "%", "^", "+", "*",
           "-", "/", "card", "Icc", "Ioo", "map", "comp", "id", "Prop", "Type", "Iff", "True", "False", "if", "match",
           "let", "∞", "‖", "|")
RELATIONS = ("↔", "=", "≠", "≤", "<", "≥", ">", "∈", "∉", "⊆", "⊂", "→", "∣")
NAMES = ("n", "f", "h", "x", "hx", "hp", "this", "a", "b", "i", "j", "s", "t", "g", "m", "y", "hy", "H", "hf", "hn")


def split_goal(goal: str) -> tuple[list[str], str]:
    lines = goal.split("\n")
    for i, line in enumerate(lines):
        if line.startswith("⊢"):
            return lines[:i], "\n".join(lines[i:])[1:].strip()
    return [], goal.strip()


def head(target: str) -> str:
    """The target's outermost connective: a binder at the front, else the first relation outside brackets."""
    for binder in ("∀", "∃", "¬"):
        if target.startswith(binder):
            return binder
    depth = 0
    for i, ch in enumerate(target):
        if ch in "([{⟨":
            depth += 1
        elif ch in ")]}⟩":
            depth -= 1
        elif depth == 0 and ch == " ":
            for rel in RELATIONS:
                if target.startswith(rel + " ", i + 1):
                    return rel
    return "atom"


def state_features(goals: tuple[str, ...], vocab: list[str]) -> dict[str, float]:
    first = goals[0] if goals else ""
    hyps, target = split_goal(first)
    hyp_lines = [h for h in hyps if h and not h[0].isspace() and " : " in h]
    f: dict[str, float] = {
        "n_goals": len(goals), "log_len": math.log1p(len(first)), "log_target": math.log1p(len(target)),
        "hyps": len(hyp_lines), "inst_hyps": sum(1 for h in hyp_lines if h.startswith("inst")),
        "parens": target.count("("), "log_all_goals": math.log1p(sum(len(g) for g in goals)),
        "hyp_props": sum(1 for h in hyp_lines if any(r in h.split(" : ", 1)[1] for r in RELATIONS)),
    }
    for s in SYMBOLS:
        f["has:" + s] = float(s in target)
    declared = set()
    for h in hyp_lines:
        declared.update(name.rstrip("✝⁰¹²³⁴⁵⁶⁷⁸⁹") for name in h.split(" : ", 1)[0].split())
    for name in NAMES:  # pool tactics that name a hypothesis (cases n, subst h, exact hp, simpa using this, ...)
        f["hyp:" + name] = float(name in declared)
    f["head"] = float(RELATIONS.index(head(target)) + 3 if head(target) in RELATIONS else
                      {"∀": 0, "∃": 1, "¬": 2}.get(head(target), -1))
    present = set(tokens("⊢ " + target))
    for tok in vocab:
        f["tok:" + tok] = float(tok in present)
    return f


def build_vocab(goal_texts: list[str], size: int = 150, min_count: int = 20) -> list[str]:
    counts: Counter[str] = Counter()
    for text in goal_texts:
        counts.update(set(tokens("⊢ " + split_goal(text)[1])))
    return [t for t, c in counts.most_common(size) if c >= min_count]


@dataclass
class PairTable:
    """One row per (state, tactic) of the training graphs, with the labels."""
    x: np.ndarray
    close: np.ndarray
    child: np.ndarray
    closable_child: np.ndarray  # only meaningful at the root
    log_seconds: np.ndarray
    depth: np.ndarray
    theorem: np.ndarray  # index of the theorem, for grouped folds
    columns: list[str]


def pair_rows(graph, si: int, sf: dict[str, float], memory_dist: dict[str, float], parent: int) -> list[dict]:
    rows = []
    pool = graph.pool
    ranks = {t: r for r, t in enumerate(sorted(pool, key=lambda t: -memory_dist.get(t, 0.0)))}
    for ti, tactic in enumerate(pool):
        # the tactic that made the state is left out: a state two tactics reach would get a feature that depends on
        # the route, and the route differs between the collection and the search
        rows.append(sf | {"tactic": float(ti), "depth": float(graph.states[si]["depth"]),
                          "mem_p": memory_dist.get(tactic, 0.0), "mem_rank": float(ranks[tactic])})
    return rows


class StateModel:
    """P(a state can be closed by some tactic of the pool), from the state's features and the memory's view of it."""

    def __init__(self, seed: int = 0) -> None:
        self.columns: list[str] | None = None
        self.seed = seed

    def _matrix(self, rows: list[dict]) -> np.ndarray:
        if self.columns is None:
            self.columns = list(rows[0])
        return np.array([[r.get(c, 0.0) for c in self.columns] for r in rows], dtype=np.float32)

    @staticmethod
    def row(sf: dict[str, float], depth: int, memory_dist: dict[str, float]) -> dict[str, float]:
        ps = np.sort(np.array(list(memory_dist.values())))[::-1]
        entropy = float(-(ps * np.log(np.clip(ps, 1e-12, 1))).sum())
        out = dict(sf)
        out.pop("head", None)
        out |= {"depth": float(depth), "mem_top1": float(ps[0]), "mem_top3": float(ps[:3].sum()), "mem_entropy": entropy}
        return out

    def fit(self, rows: list[dict], y) -> "StateModel":
        x = self._matrix(rows)
        self.model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                    l2_regularization=1.0, random_state=self.seed).fit(x, y)
        return self

    def predict(self, rows: list[dict]) -> np.ndarray:
        return self.model.predict_proba(self._matrix(rows))[:, 1]


class Forecaster:
    def __init__(self, vocab: list[str], seed: int = 0) -> None:
        self.vocab = vocab
        self.columns: list[str] | None = None
        self.seed = seed

    def _matrix(self, rows: list[dict]) -> np.ndarray:
        if self.columns is None:
            self.columns = list(rows[0])
        return np.array([[r.get(c, 0.0) for c in self.columns] for r in rows], dtype=np.float32)

    def _categorical(self) -> list[bool]:
        return [c in ("tactic", "head") for c in self.columns]

    def fit(self, rows: list[dict], close, child, closable_child, seconds, root_mask, weight) -> "Forecaster":
        """`weight` undoes the subsampling: a kept row of a subsampled group counts 1 / rate, a row kept always
        counts 1, so every model sees the population the graphs hold. Seconds use a Poisson loss, whose prediction is
        the mean duration, the cost the index needs."""
        x = self._shift_categories(self._matrix(rows))
        cat = self._categorical()
        common = dict(categorical_features=cat, max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                      l2_regularization=1.0, random_state=self.seed)
        self.m_close = HistGradientBoostingClassifier(**common).fit(x, close, sample_weight=weight)
        self.m_child = HistGradientBoostingClassifier(**common).fit(x, child, sample_weight=weight)
        self.m_closable = HistGradientBoostingClassifier(**common).fit(x[root_mask], closable_child[root_mask],
                                                                       sample_weight=weight[root_mask])
        self.m_seconds = HistGradientBoostingRegressor(loss="poisson", **common).fit(x, seconds, sample_weight=weight)
        return self

    def _shift_categories(self, x: np.ndarray) -> np.ndarray:
        """Categorical columns must be nonnegative integers below 255 for the gradient boosting trees."""
        x = x.copy()
        for j, c in enumerate(self.columns):
            if c in ("tactic", "head"):
                x[:, j] = x[:, j] + 1  # head -1 (an atom) becomes 0
        return x

    def predict(self, rows: list[dict]) -> dict[str, np.ndarray]:
        x = self._shift_categories(self._matrix(rows))
        return {"close": self.m_close.predict_proba(x)[:, 1], "child": self.m_child.predict_proba(x)[:, 1],
                "closable": self.m_closable.predict_proba(x)[:, 1], "seconds": self.m_seconds.predict(x)}
