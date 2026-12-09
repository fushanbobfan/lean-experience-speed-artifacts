"""Where the registered runs spend their tactic calls, and what deciding how long to search each theorem could save.

Reads the registered runs (results/fold-*.jsonl) and the experience slices' uniform searches
(data/slice{3,4}-found.jsonl); runs no Lean. Levin tree search is deterministic per theorem, so a search stopped
after b calls proves a theorem exactly when the logged search proved it within b calls: every frontier below is an
exact replay of logged searches, not a model.

  python phase2/offline_budget.py            # prints the report, writes phase2/out/offline_budget.json
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experience_speed.tfidf import TfidfIndex, tokens  # noqa: E402

ARMS = ("uniform", "memory", "memory_online", "control")
BUDGET = 512
EXPLORE = (1, 2, 3, 4, 5)
CONFIRM = (101, 102, 103, 104, 105)
EDGES = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
GRID = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
SYMBOLS = ("∀", "∃", "↔", "→", "¬", "∧", "∨", "=", "≠", "≤", "<", "∈", "∉", "⊆", "∑", "∏", "∫", "⁻¹", "•", "∘",
           "fun", "Finset", "Set", "ℕ", "ℤ", "ℚ", "ℝ", "ℂ", "List", "Filter", "Tendsto", "deriv", "Continuous",
           "Measurable", "↑", "⊤", "⊥", "⊔", "⊓", "Function", "Real", "Nat", "Polynomial", "Matrix")


def load(seeds) -> list[dict]:
    rows = []
    for seed in seeds:
        for line in (ROOT / "results" / f"fold-{seed}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if not row.get("skipped"):
                    rows.append(row)
    return rows


def load_found(number: int) -> list[dict]:
    rows = []
    for line in (ROOT / "data" / f"slice{number}-found.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if not row.get("skipped") and "calls" in row:
                rows.append(row)
    return rows


def outcome(row: dict, arm: str | None) -> tuple[int | None, int]:
    """(calls at proof or None, calls made) of one arm's logged search; arm None for an experience-slice row."""
    r = row if arm is None else row["arms"][arm]
    return r["callsAtProof"], r["calls"]


def cost_at(t: int | None, used: int, b: int) -> tuple[int, bool]:
    if t is not None and t <= b:
        return t, True
    return min(used, b), False


def frontier(pairs: list[tuple[int | None, int]], grid=GRID) -> list[dict]:
    out = []
    for b in grid:
        cost = proofs = 0
        for t, used in pairs:
            c, p = cost_at(t, used, b)
            cost += c
            proofs += p
        out.append({"budget": b, "calls": cost, "proofs": proofs})
    return out


def anatomy(pairs: list[tuple[int | None, int]]) -> dict:
    total = sum(used for _, used in pairs)
    on_proved = sum(t for t, _ in pairs if t is not None)
    unproved = [used for t, used in pairs if t is None]
    return {"theorems": len(pairs), "proved": sum(t is not None for t, _ in pairs), "calls": total,
            "calls_on_proved": on_proved, "share_on_unproved": (total - on_proved) / total,
            "unproved_full_budget": sum(u == BUDGET for u in unproved),
            "unproved_frontier_empty": sum(u < BUDGET for u in unproved),
            "oracle_calls": on_proved}


def hazard_table(pairs) -> list[dict]:
    """P(proved within the budget | not proved after c calls), the chance that searching on still pays."""
    out = []
    final = [t for t, _ in pairs if t is not None]
    for c in (0, 1, 2, 4, 8, 16, 32, 64, 128, 256):
        alive = sum(1 for t, used in pairs if (t is None or t > c) and used > c)
        later = sum(1 for t in final if t > c)
        out.append({"after_calls": c, "alive": alive, "proved_later": later,
                    "p_later": later / alive if alive else math.nan})
    return out


# ---------------------------------------------------------------- features of a goal, known before searching

def target(goal: str) -> str:
    lines = goal.split("\n")
    for i, line in enumerate(lines):
        if line.startswith("⊢"):
            return "\n".join(lines[i:])[1:].strip()
    return goal


def features(goal: str, module: str, memory: TfidfIndex, memory_items: list[dict], vocab_tokens: bool = True) -> dict:
    tgt = target(goal)
    hyps = [l for l in goal.split("\n") if l and not l[0].isspace() and " : " in l and not l.startswith("⊢")]
    toks = tokens(goal)
    tgt_toks = tokens("⊢ " + tgt)
    f: dict[str, float] = {
        "log_len": math.log1p(len(goal)), "log_target_len": math.log1p(len(tgt)), "hyps": len(hyps),
        "log_tokens": math.log1p(len(toks)), "log_target_tokens": math.log1p(len(tgt_toks)),
        "parens": tgt.count("("), "inst_hyps": sum(1 for l in hyps if l.startswith("inst")),
    }
    for s in SYMBOLS:
        f["has:" + s] = float(s in tgt)
    area = ".".join(module.split(".")[:2])
    f["area:" + area] = 1.0
    if vocab_tokens:
        for tok in set(tgt_toks):
            f["tok:" + tok] = 1.0
    # the memory: how close the nearest experience goals are, and how short their proofs
    sims = memory_similarities(memory, goal)
    order = sorted(range(len(sims)), key=lambda i: -sims[i])[:8]
    f["mem_sim_max"] = sims[order[0]] if order else 0.0
    f["mem_sim_mean8"] = statistics.fmean(sims[i] for i in order) if order else 0.0
    f["mem_onestep8"] = statistics.fmean(len(memory_items[i]["proof"]) == 1 for i in order) if order else 0.0
    return f


def memory_similarities(index: TfidfIndex, text: str) -> list[float]:
    if index._vectors is None:
        index._vectors = [index._vector(d) for d in index.docs]
    query = index._vector(Counter(tokens(text)))
    return [sum(query.get(t, 0.0) * v for t, v in doc.items()) for doc in index._vectors]


# ---------------------------------------------------------------- the stopping rule

def bins_of(t: int | None, used: int) -> list[tuple[int, int]]:
    """(bin index, event) rows of one theorem for a discrete-time hazard model on EDGES."""
    out = []
    for k in range(len(EDGES) - 1):
        lo, hi = EDGES[k], EDGES[k + 1]
        if used <= lo and (t is None or t > lo):
            break
        event = t is not None and lo < t <= hi
        out.append((k, int(event)))
        if event:
            break
    return out


class Hazard:
    """P(first proof in bin k | none before bin k, goal features), logistic in the features and the bin."""

    def __init__(self, c: float = 0.3) -> None:
        self.vec = DictVectorizer()
        self.model = LogisticRegression(C=c, max_iter=5000)

    def _rows(self, feats: list[dict], pairs) -> tuple[list[dict], list[int]]:
        xs, ys = [], []
        for f, (t, used) in zip(feats, pairs):
            for k, event in bins_of(t, used):
                xs.append(f | {f"bin{k}": 1.0})
                ys.append(event)
        return xs, ys

    def fit(self, feats, pairs) -> "Hazard":
        xs, ys = self._rows(feats, pairs)
        self.model.fit(self.vec.fit_transform(xs), ys)
        return self

    def hazards(self, f: dict) -> np.ndarray:
        xs = [f | {f"bin{k}": 1.0} for k in range(len(EDGES) - 1)]
        return self.model.predict_proba(self.vec.transform(xs))[:, 1]


def gittins(h: np.ndarray, k: int) -> tuple[float, int]:
    """Best ratio P(proof by EDGES[m]) / E[calls to stop at proof or EDGES[m]] from EDGES[k], with its m."""
    best, arg = 0.0, k + 1
    survive, p, cost = 1.0, 0.0, 0.0
    for j in range(k, len(EDGES) - 1):
        width = EDGES[j + 1] - EDGES[j]
        p += survive * h[j]
        cost += survive * (h[j] * (width + 1) / 2 + (1 - h[j]) * width)
        survive *= 1 - h[j]
        if cost > 0 and p / cost > best:
            best, arg = p / cost, j + 1
    return best, arg


def stop_rule(hz: list[np.ndarray], pairs, lam: float) -> tuple[int, int]:
    """Search each theorem while its index stays at least lam (Weitzman's rule with exchange rate 1/lam)."""
    cost = proofs = 0
    for h, (t, used) in zip(hz, pairs):
        k, spent = 0, 0
        while k < len(EDGES) - 1:
            g, m = gittins(h, k)
            if g < lam:
                break
            end = EDGES[m]
            if t is not None and t <= end:
                spent, proofs = t, proofs + 1
                break
            if used <= end:
                spent = used
                break
            spent, k = end, m
        cost += spent
    return cost, proofs


def at_matched(front: list[dict], calls: int) -> float:
    """Proofs a frontier reaches at a given number of calls, interpolated linearly in the calls."""
    pts = sorted((p["calls"], p["proofs"]) for p in front)
    if calls <= pts[0][0]:
        return pts[0][1] * calls / pts[0][0] if pts[0][0] else pts[0][1]
    for (c0, p0), (c1, p1) in zip(pts, pts[1:]):
        if c0 <= calls <= c1:
            return p0 + (p1 - p0) * (calls - c0) / (c1 - c0) if c1 > c0 else max(p0, p1)
    return pts[-1][1]


def calls_for(front: list[dict], proofs: int) -> float:
    pts = sorted((p["proofs"], p["calls"]) for p in front)
    best = math.inf
    for (p0, c0), (p1, c1) in zip(pts, pts[1:]):
        if p0 <= proofs <= p1 and p1 > p0:
            best = min(best, c0 + (c1 - c0) * (proofs - p0) / (p1 - p0))
    for p, c in pts:
        if p >= proofs:
            best = min(best, c)
    return best


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    explore, confirm = load(EXPLORE), load(CONFIRM)
    slices34 = load_found(3) + load_found(4)
    memory_items = [r for r in slices34 if r.get("proof")]
    index = TfidfIndex()
    for r in memory_items:
        index.add(r["goal"])
    report: dict = {"theorems": {"explore": len(explore), "confirm": len(confirm), "experience_slices": len(slices34)},
                    "experience_proofs": len(memory_items)}

    # 1. where the calls go; 2. the budget frontier; 3. the chance a long search still pays
    for stage, rows in (("explore", explore), ("confirm", confirm)):
        for arm in ARMS:
            pairs = [outcome(r, arm) for r in rows]
            report.setdefault("anatomy", {}).setdefault(stage, {})[arm] = anatomy(pairs)
            report.setdefault("frontier", {}).setdefault(stage, {})[arm] = frontier(pairs)
            report.setdefault("hazard", {}).setdefault(stage, {})[arm] = hazard_table(pairs)
    both = explore + confirm
    for arm in ARMS:
        pairs = [outcome(r, arm) for r in both]
        report.setdefault("anatomy", {}).setdefault("both", {})[arm] = anatomy(pairs)

    # 4. a forecaster from the goal alone, trained on explore, read on confirm
    feats = {id(r): features(r["goal"], r["module"], index, memory_items) for r in explore + confirm}
    results = {}
    for arm in ("memory", "uniform"):
        train_rows = explore
        train_pairs = [outcome(r, arm) for r in train_rows]
        test_pairs = [outcome(r, arm) for r in confirm]
        f_train = [feats[id(r)] for r in train_rows]
        f_test = [feats[id(r)] for r in confirm]
        # grouped choice of the regularization over the explore folds, by the hazard model's held-out log loss
        best_c, best_ll = None, math.inf
        for c in (0.03, 0.1, 0.3, 1.0):
            ll = n = 0.0
            for held in EXPLORE:
                tr = [i for i, r in enumerate(train_rows) if r["seed"] != held]
                te = [i for i, r in enumerate(train_rows) if r["seed"] == held]
                hz = Hazard(c).fit([f_train[i] for i in tr], [train_pairs[i] for i in tr])
                for i in te:
                    h = hz.hazards(f_train[i])
                    for k, event in bins_of(*train_pairs[i]):
                        p = min(max(h[k], 1e-6), 1 - 1e-6)
                        ll -= math.log(p if event else 1 - p)
                        n += 1
            if ll / n < best_ll:
                best_c, best_ll = c, ll / n
        hz = Hazard(best_c).fit(f_train, train_pairs)
        base = Hazard(best_c).fit([{} for _ in f_train], train_pairs)  # bins only: the same rule for every theorem
        h_test = [hz.hazards(f) for f in f_test]
        h_base = [base.hazards({}) for _ in f_test]
        # discrimination: P(proved within 512) from the hazards
        p512 = [1 - float(np.prod(1 - h)) for h in h_test]
        y512 = [int(t is not None and t <= BUDGET) for t, _ in test_pairs]
        auc = roc_auc_score(y512, p512) if 0 < sum(y512) < len(y512) else math.nan
        lams = [10 ** x for x in np.linspace(-5, 0, 61)]
        rule = [dict(zip(("calls", "proofs"), stop_rule(h_test, test_pairs, lam))) | {"lambda": lam} for lam in lams]
        rule_base = [dict(zip(("calls", "proofs"), stop_rule(h_base, test_pairs, lam))) | {"lambda": lam}
                     for lam in lams]
        fixed = frontier(test_pairs)
        matched = []
        for point in fixed:
            matched.append({"budget": point["budget"], "calls": point["calls"], "fixed_proofs": point["proofs"],
                            "rule_proofs_at_same_calls": round(at_matched(rule, point["calls"]), 1),
                            "rule_calls_for_same_proofs": round(calls_for(rule, point["proofs"]), 0)})
        results[arm] = {"C": best_c, "cv_logloss": best_ll, "auc_proved_512": auc, "rule": rule,
                        "rule_bins_only": rule_base, "fixed": fixed, "matched": matched,
                        "oracle_calls": sum(t for t, _ in test_pairs if t is not None)}
    report["forecaster"] = results

    # 5. bits the memory removes from the found proof against the log speed-up, pooled over theorems
    info = {}
    for stage, rows in (("explore", explore), ("confirm", confirm)):
        for arm in ("memory", "memory_online", "control"):
            removed, speed = [], []
            for r in rows:
                mine, base = r["arms"][arm], r["arms"]["uniform"]
                if mine["proved"] and base["proved"]:
                    removed.append(mine["log2Pi"] - mine["log2PiUniform"])
                    speed.append(math.log2(base["callsAtProof"] / mine["callsAtProof"]))
            info.setdefault(stage, {})[arm] = {
                "both_proved": len(removed), "mean_bits_removed": statistics.fmean(removed),
                "mean_log2_speedup": statistics.fmean(speed),
                "corr": statistics.correlation(removed, speed) if len(removed) > 2 else math.nan}
    report["bits_vs_speedup"] = info

    out = ROOT / "phase2" / "out"
    out.mkdir(parents=True, exist_ok=True)
    (out / "offline_budget.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

    for stage in ("explore", "confirm", "both"):
        for arm in ARMS:
            a = report["anatomy"][stage][arm]
            print(f"{stage:8s} {arm:14s} proved {a['proved']:3d}/{a['theorems']}  calls {a['calls']:7d}  "
                  f"on proved {a['calls_on_proved']:6d}  share on unproved {a['share_on_unproved']:.3f}  "
                  f"full-budget fails {a['unproved_full_budget']}  empty-frontier fails {a['unproved_frontier_empty']}")
    for arm in ("memory", "uniform"):
        r = results[arm]
        print(f"\nforecaster for {arm}: C {r['C']}, held-out log loss {r['cv_logloss']:.4f}, AUC(proved by 512) on "
              f"confirm {r['auc_proved_512']:.3f}, oracle calls {r['oracle_calls']}")
        for m in r["matched"]:
            print(f"  budget {m['budget']:3d}: fixed {m['fixed_proofs']:3d} proofs at {m['calls']:7d} calls | rule "
                  f"{m['rule_proofs_at_same_calls']:5.1f} proofs at the same calls | rule needs "
                  f"{m['rule_calls_for_same_proofs']:8.0f} calls for the same proofs")
    print()
    for stage in ("explore", "confirm"):
        for arm, v in info[stage].items():
            print(f"{stage:8s} {arm:14s} both proved {v['both_proved']:3d}: bits removed {v['mean_bits_removed']:.2f}, "
                  f"log2 speed-up {v['mean_log2_speedup']:.2f}, corr {v['corr']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
