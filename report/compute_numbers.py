"""Every number the CS 269 final report states, computed from the registered ledgers and outputs of the study
(the folder R below), written as LaTeX macros (numbers.tex) and JSON (numbers.json).
Each value is computed once from full precision and rounded once; cross-checks against the values recorded in the
project files stop the script when anything drifts.
usage: python report/compute_numbers.py"""
import json
import math
import re
import statistics
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
R = Path(__file__).resolve().parents[1]  # the archive root
HERE = Path(__file__).resolve().parent
M = {}


def put(name, value, source):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    assert name not in M, name
    M[name] = {"value": str(value), "source": source}


def rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def close(a, b, tol):
    assert abs(a - b) <= tol, (a, b)


def r1(x):
    return f"{x:.1f}"


def r2(x):
    return f"{x:.2f}"


def r3(x):
    return f"{x:.3f}"


def pval(p):
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def grp(n):
    return f"{n:,}"


# study 1 (registration fe70d7bcf4fc)
reg1 = json.load(open(R / "registration.json", encoding="utf-8"))
put("PoolSize", 99, "registration.json pool; results rows poolSize")
put("BudgetCalls", reg1["arms"]["uniform"]["budget_tactic_calls"], "registration.json arms.uniform")
put("Alpha", reg1["alpha"], "registration.json alpha")
put("MemK", reg1["arms"]["memory"]["k"], "registration.json arms.memory.k")
put("MemLambda", reg1["arms"]["memory"]["lambda"], "registration.json arms.memory.lambda")
assert reg1["arms"]["memory"]["lambda"] == 0.5 and reg1["arms"]["memory"]["k"] == 8

fold_rows = {s: rows(R / f"results/fold-{s}.jsonl") for s in (1, 2, 3, 4, 5, 101, 102, 103, 104, 105)}
assert {r["poolSize"] for f in fold_rows.values() for r in f} == {99}
ARMS1 = ("uniform", "memory", "memory_online", "control")


def calls_at_proof(arm_row, budget=512):
    return arm_row["callsAtProof"] if arm_row["proved"] else budget


stage_seeds = {"Ex": (1, 2, 3, 4, 5), "Co": (101, 102, 103, 104, 105)}
s1 = {}
for st, seeds in stage_seeds.items():
    th = [r for s in seeds for r in fold_rows[s]]
    analysis = [r for r in th if any(r["arms"][a]["proved"] for a in ARMS1)]
    s1[st] = {"theorems": th, "analysis": analysis}
    put(f"SoneTheorems{st}", grp(len(th)), f"results/fold-*.jsonl rows, stage {st}")
    put(f"SoneAnalysis{st}", len(analysis), "theorems proved by at least one arm")
assert len(s1["Ex"]["theorems"]) == 1141 and len(s1["Co"]["theorems"]) == 751
ob = json.load(open(R / "phase2/out/offline_budget.json", encoding="utf-8"))
assert ob["theorems"]["explore"] == 1141 and ob["theorems"]["confirm"] == 751
put("SoneExpTheorems", grp(ob["theorems"]["experience_slices"]), "offline_budget.json theorems.experience_slices")

# the registered metric, recomputed per fold, must equal the ledger
led1 = rows(R / "ledger.jsonl")
runs1 = [x for x in led1 if x["kind"] == "run"]
for x in runs1:
    seeds = fold_rows[x["seed"]]
    analysis = [r for r in seeds if any(r["arms"][a]["proved"] for a in ARMS1)]
    mine = statistics.fmean(math.log2(calls_at_proof(r["arms"][x["arm"]])) for r in analysis)
    close(mine, x["metrics"]["mean_log2_calls"], 1e-9)

gm = {}
for arm in ("uniform", "memory", "control"):
    logs = [x["metrics"]["mean_log2_calls"] for x in runs1 if x["stage"] == "confirm" and x["arm"] == arm]
    assert len(logs) == 5
    gm[arm] = 2 ** statistics.fmean(logs)
put("SoneGmUniform", f"{gm['uniform']:.0f}", "ledger confirm runs, 2^(mean over folds of mean_log2_calls)")
put("SoneGmMemory", f"{gm['memory']:.0f}", "same")
put("SoneGmControl", f"{gm['control']:.0f}", "same")
assert (round(gm["uniform"]), round(gm["memory"]), round(gm["control"])) == (58, 13, 9)
put("SoneFoldRatio", r1(gm["uniform"] / gm["memory"]), "fold-level geometric means, uniform over memory")

an = s1["Co"]["analysis"]
pooled = 2 ** statistics.fmean(math.log2(calls_at_proof(r["arms"]["uniform"])) - math.log2(calls_at_proof(r["arms"]["memory"])) for r in an)
put("SonePooledRatio", r1(pooled), "confirm analysis set pooled, geometric mean ratio uniform over memory")
assert r1(pooled) == "3.9"

common = [r for r in an if all(r["arms"][a]["proved"] for a in ("uniform", "memory", "control"))]
put("SoneCommonN", len(common), "confirm theorems proved by uniform, memory and control")
cg = {a: 2 ** statistics.fmean(math.log2(r["arms"][a]["callsAtProof"]) for r in common) for a in ("uniform", "memory", "control")}
put("SoneCommonUniform", f"{cg['uniform']:.0f}", "geometric mean calls on the common theorems")
put("SoneCommonMemory", f"{cg['memory']:.0f}", "same")
put("SoneCommonControl", f"{cg['control']:.0f}", "same")
put("SoneCommonRatio", f"{cg['uniform'] / cg['memory']:.0f}", "uniform over memory on the common theorems")

an1 = {x["stage"]: x for x in led1 if x["kind"] == "analysis"}
dec1 = {d["id"]: d["status"] for d in [x for x in led1 if x["kind"] == "decision"][-1]["decisions"]}
for h, word in (("H1", "Hone"), ("H2", "Htwo"), ("H3", "Hthree")):
    for st, key in (("Ex", "explore"), ("Co", "confirm")):
        res = [y for y in an1[key]["results"] if y["id"] == h][0]
        put(f"Sone{word}Eff{st}", r2(res["effect"]), f"ledger analysis {key} {h} effect (log2 calls)")
        put(f"Sone{word}Holm{st}", pval(res["p_holm"]), f"ledger analysis {key} {h} p_holm")
    put(f"Sone{word}Decision", dec1[h], "ledger decision")
assert dec1 == {"H1": "discovery", "H2": "not significant in explore", "H3": "not significant in explore"}

# where the calls go, both rounds
both = s1["Ex"]["theorems"] + s1["Co"]["theorems"]
shares = []
for a in ARMS1:
    tot = sum(r["arms"][a]["calls"] for r in both)
    unp = sum(r["arms"][a]["calls"] for r in both if not r["arms"][a]["proved"])
    shares.append(100 * unp / tot)
put("SoneUnprovedShareLo", r1(min(shares)), "percent of each arm's calls on theorems it never proved, both rounds")
put("SoneUnprovedShareFloor", int(min(shares)), "the same, whole percent below the smallest share (for 'over N percent')")
put("SoneUnprovedShareHi", r1(max(shares)), "same")
assert (r1(min(shares)), r1(max(shares))) == ("98.3", "98.6")
tot_u = sum(r["arms"]["uniform"]["calls"] for r in both)
tot_m = sum(r["arms"]["memory"]["calls"] for r in both)
put("SoneTotalCallCut", r1(100 * (1 - tot_m / tot_u)), "percent fewer total calls, memory against uniform, both rounds")
sec = {a: sum(r["arms"][a]["seconds"] for r in s1["Ex"]["theorems"]) / 3600 for a in ("uniform", "memory")}
put("SoneHoursUniform", r1(sec["uniform"]), "tactic hours, explore round")
put("SoneHoursMemory", r1(sec["memory"]), "same")

# experience: the proofs the uniform search found on slices 3 and 4
exp = [r for s in (3, 4) for r in rows(R / f"data/slice{s}-found.jsonl") if r.get("proof")]
assert len(exp) == ob["experience_proofs"] == 149
put("ExpProofs", len(exp), "data/slice3-found.jsonl and slice4-found.jsonl, proofs found")


def automation(tac):
    t = tac.strip()
    return t == "exact?" or t.split()[0] == "aesop" if t else False


auto = [r for r in exp if any(automation(t) for t in r["proof"])]
put("ExpAutomation", len(auto), "experience proofs with an aesop or exact? step")
one_step = [r for r in exp if len(r["proof"]) == 1]
put("ExpOneStep", len(one_step), "experience proofs of one tactic")
put("ExpOneStepAutomation", sum(1 for r in one_step if automation(r["proof"][0])), "one-tactic experience proofs that are aesop or exact?")

# fold by fold, the random control against the similarity memory
for st, key in (("Ex", "explore"), ("Co", "confirm")):
    by = {}
    for x in runs1:
        if x["stage"] == key and x["arm"] in ("memory", "control"):
            by.setdefault(x["seed"], {})[x["arm"]] = x["metrics"]["mean_log2_calls"]
    assert len(by) == 5
    _n = sum(1 for v in by.values() if v["control"] < v["memory"])
    put(f"ControlFasterFolds{st}", _n, "folds where the control needed fewer calls")
    put(f"ControlFasterFolds{st}Word", ["none", "one", "two", "three", "four", "all five"][_n], "the same count as a word")

# depth of the proofs the memory found in the first round (no depth limit there)
mem_proofs = [r["arms"]["memory"]["proof"] for r in s1["Ex"]["theorems"] if r["arms"]["memory"]["proved"]]
put("MemProofsEx", len(mem_proofs), "proofs the memory arm found in the first round")
put("DeepProofsEx", sum(1 for p in mem_proofs if len(p) >= 3), "of them, proofs of three or more tactics")

shared = [x["metrics"]["mean_shared_bits"] for x in runs1 if x["arm"] == "memory" and "mean_shared_bits" in x["metrics"]]
assert len(shared) == 10
put("SharedBitsLo", f"{min(shared):.0f}", "ledger runs, memory arm, fold means of the LZMA estimate of shared bits, both rounds")
put("SharedBitsHi", f"{max(shared):.0f}", "same")
# the registered compression estimate against each proof's own size, computed with the study's own code
sys.path.insert(0, str(R))
from experience_speed.metrics import compressed_bytes  # noqa: E402
from experience_speed.inputs import experience as _experience  # noqa: E402
from experience_speed.study import experience_text as _experience_text  # noqa: E402

_exp = _experience_text(_experience())
_base = compressed_bytes(_exp)
_est = []
for st in ("Ex", "Co"):
    for r_ in s1[st]["theorems"]:
        mine, uni = r_["arms"]["memory"], r_["arms"]["uniform"]
        if mine["proved"] and uni["proved"]:
            proof = "\n".join(mine["proof"]) + "\n"
            _est.append((8.0 * (compressed_bytes(proof) - compressed_bytes(_exp + proof) + _base), 8 * len(proof.encode("utf-8"))))
put("SharedN", len(_est), "theorems both the memory and the uniform search proved, both rounds")
put("SharedOverRaw", sum(1 for e, b in _est if e > b), "of them, the compression estimate exceeds the proof's raw size in bits")
_p = "aesop\n"
put("AesopRawBits", 8 * len(_p.encode("utf-8")), "a one-line aesop proof as text, bits")
put("AesopSharedBits", f"{8 * (compressed_bytes(_p) - compressed_bytes(_exp + _p) + _base):.0f}", "its compression estimate of shared bits")
assert (len(_est), M["SharedOverRaw"]["value"], M["AesopSharedBits"]["value"]) == (162, "145", "72")
reg1_row = [x for x in led1 if x["kind"] == "register"][0]
put("SoneRegHash", reg1_row["reg_hash"][:12], "ledger register row")
bvs = json.load(open(R / "phase2/out/bits-vs-speedup.json", encoding="utf-8"))
for st, key in (("Ex", "explore"), ("Co", "confirm")):
    b = bvs[key]
    put(f"BitsN{st}", b["theorems"], f"bits-vs-speedup.json {key}")
    put(f"BitsMean{st}", r1(b["mean_bits"]), "mean bits the memory adds to the found proof's log2 probability")
    put(f"BitsSpeedup{st}", r1(b["mean_log2_speedup"]), "mean log2 speed-up over uniform")
    put(f"BitsRatio{st}", r1(b["ratio_of_means"]), "ratio of the means")
    put(f"BitsCorr{st}", r2(b["corr"]), "correlation over theorems")

# study 2 (registration 3949fcb5efc1)
cj = json.load(open(R / "phase2/out/confirm.json", encoding="utf-8"))
put("StwoTheorems", grp(cj["theorems"]), "confirm.json theorems (sealed slice 5)")
assert cj["theorems"] == 1071
cf = json.load(open(R / "phase2/out/confirm-frontier.json", encoding="utf-8"))
put("StwoProvable", cf["provable_in_graph"], "confirm-frontier.json provable_in_graph")
led2 = rows(R / "phase2/study/ledger.jsonl")
runs2 = [x for x in led2 if x["kind"] == "run"]
fold_n = {x["seed"]: x["metrics"]["theorems"] for x in runs2 if x["stage"] == "confirm"}
assert sum(fold_n.values()) == 1071 and len(fold_n) == 10
put("StwoFoldMin", int(min(fold_n.values())), "confirm fold sizes")
put("StwoFoldMax", int(max(fold_n.values())), "confirm fold sizes")
dev_n = {x["seed"]: x["metrics"]["theorems"] for x in runs2 if x["stage"] == "explore"}
put("StwoDevTheorems", int(sum(dev_n.values())), "explore fold sizes summed (development, slice 1)")
s5 = [r for r in rows(R / "data/experience-slice5.jsonl")]
posable = [r for r in s5 if r.get("posable") in (True, "True")]
assert len(posable) == 1071, len(posable)
mods = {r["module"] for r in posable}
put("StwoModules", len(mods), "distinct modules of the posable slice-5 theorems")

H = {x["id"]: x for x in cj["ledger"]["decision"]}
for st, key in (("Ex", "explore"), ("Co", "confirm")):
    for res in cj["ledger"]["analyses"][key]:
        word = {"H1": "Hone", "H2": "Htwo", "H3": "Hthree", "H4": "Hfour", "H5": "Hfive", "H6": "Hsix"}[res["id"]]
        put(f"Stwo{word}Eff{st}", f"{res['effect']:+.4f}", f"confirm.json ledger {key} {res['id']} effect (fraction of the fold's theorems)")
        put(f"Stwo{word}Holm{st}", pval(res["p_holm"]), f"confirm.json ledger {key} {res['id']} p_holm")
for hid, d in H.items():
    word = {"H1": "Hone", "H2": "Htwo", "H3": "Hthree", "H4": "Hfour", "H5": "Hfive", "H6": "Hsix"}[hid]
    put(f"Stwo{word}Decision", d["status"], "confirm.json ledger decision")
assert H["H2"]["status"] == "discovery"

ARMS2 = {"lts_uniform": "Uniform", "lts_memory": "Memory", "lts_memory_tuned": "Tuned",
         "lts_tuned_theorem_stop": "TunedStop", "lts_memory_theorem_stop": "MemoryStop",
         "lts_memory_dynamic_stop": "DynamicStop", "pandora_bayes": "PandoraBayes", "pandora_calls": "PandoraCalls",
         "pandora_seconds": "PandoraSeconds", "pandora_split": "PandoraSplit", "luby_memory": "Luby",
         "lts_frequency": "Frequency", "lts_learned": "Learned", "lts_memory_stop": "PairStop",
         "lts_tuned_seconds": "TunedSeconds", "lts_tuned_seconds_theorem_stop": "TunedSecondsStop"}
for arm, w in ARMS2.items():
    a = cj["arms"][arm]
    put(f"HtCalls{w}", r1(a["height_calls"]), f"confirm.json arms.{arm}.height_calls (proofs, pooled sealed slice)")
    put(f"HtSeconds{w}", r1(a["height_seconds"]), f"confirm.json arms.{arm}.height_seconds")
    put(f"HtTriage{w}", r1(a["height_triage"]), f"confirm.json arms.{arm}.height_triage")

# development heights: the registered explore stage, summed over the five folds (theorems weighted)
for arm, w in ARMS2.items():
    xs = [x for x in runs2 if x["stage"] == "explore" and x["arm"] == arm]
    if len(xs) != 5:
        continue
    for met, short in (("height_calls", "Calls"), ("height_seconds", "Seconds"), ("height_triage", "Triage")):
        v = sum(x["metrics"][met] * x["metrics"]["theorems"] for x in xs)
        put(f"DevHt{short}{w}", r1(v), f"phase2 ledger explore runs, {met} times fold theorems, summed")

# design-stage development: the last out-of-fold evaluation before the registration (frontier-cv.json, written
# 2026-11-13 03:49 PST; registered 04:32 PST)
dv = json.load(open(R / "phase2/out/frontier-cv.json", encoding="utf-8"))
put("DesignTheorems", dv["theorems"], "frontier-cv.json theorems (slice-1 graphs collected by then)")
put("DesignProvable", dv["provable_in_graph"], "frontier-cv.json provable_in_graph")
for arm, w in (("lts_memory_theorem_stop", "MemoryStop"), ("lts_tuned_theorem_stop", "TunedStop"),
               ("pandora_bayes", "PandoraBayes"), ("pandora_calls", "PandoraCalls"), ("pandora_seconds", "PandoraSeconds"),
               ("pandora_split", "PandoraSplit"), ("lts_tuned_seconds_theorem_stop", "TunedSecondsStop"),
               ("lts_memory", "Memory"), ("luby_memory", "Luby"), ("lts_memory_dynamic_stop", "DynamicStop")):
    put(f"DesignCalls{w}", r1(dv["height_calls"][arm]), f"frontier-cv.json height_calls {arm}")
    put(f"DesignSeconds{w}", r1(dv["height_seconds"][arm]), f"frontier-cv.json height_seconds {arm}")
for arm in ("pandora_bayes", "pandora_calls", "pandora_seconds", "pandora_split"):
    assert dv["height_calls"][arm] < dv["height_calls"]["lts_memory_theorem_stop"]
    assert dv["height_seconds"][arm] < dv["height_seconds"]["lts_memory_theorem_stop"]
reg2 = json.load(open(R / "phase2/study/registration.json", encoding="utf-8"))
put("MenuSize", re.search(r"(\d+) tactics\)", reg1["pool"]).group(1), "registration.json pool")
ms = re.search(r"of (\d+) to (\d+) steps", reg1["slices"])
put("StepsLo", ms.group(1), "registration.json slices")
put("StepsHi", ms.group(2), "registration.json slices")
put("SliceStride", re.search(r"every (\d+)th", reg1["slices"]).group(1) + "th", "registration.json slices")
put("TunedK", reg2["arms"]["lts_memory_tuned"]["memory_k"], "phase2 registration arms.lts_memory_tuned")
put("TunedLambda", reg2["arms"]["lts_memory_tuned"]["memory_lambda"], "same")
mg = re.search(r"of (\d+) to (\d+) calls per theorem \((\d+) log-spaced points\)", reg2["metrics"]["height_calls"])
put("GridLo", mg.group(1), "phase2 registration metrics.height_calls")
put("GridTop", mg.group(2), "same")
put("GridPoints", mg.group(3), "same")
put("TriageLo", re.search(r"over ([\d.]+) to 1 call", reg2["metrics"]["height_triage"]).group(1), "phase2 registration metrics.height_triage")
put("TriagePoints", re.search(r"\((\d+) points\)", reg2["metrics"]["height_triage"]).group(1), "phase2 registration metrics.height_triage")
put("PairStopFrontier", re.search(r"next (\d+) frontier pairs", reg2["arms"]["lts_memory_stop"]["policy"]).group(1),
    "phase2 registration arms.lts_memory_stop")
import datetime as _dt


def _pacific(t):
    """Pacific time by the US rule since 2007, so no time-zone database is needed: daylight time from the second Sunday
    of March, 02:00 standard time (10:00 UTC), to the first Sunday of November, 02:00 daylight time (09:00 UTC)."""
    u = t.astimezone(_dt.timezone.utc).replace(tzinfo=None)
    second_sun_mar = _dt.datetime(u.year, 3, 8) + _dt.timedelta(days=(6 - _dt.date(u.year, 3, 8).weekday()) % 7)
    first_sun_nov = _dt.datetime(u.year, 11, 1) + _dt.timedelta(days=(6 - _dt.date(u.year, 11, 1).weekday()) % 7)
    dst = second_sun_mar.replace(hour=10) <= u < first_sun_nov.replace(hour=9)
    return u + _dt.timedelta(hours=-7 if dst else -8)


def _local_date(ts):
    d = _pacific(_dt.datetime.fromisoformat(ts))
    return f"{d.day} {d.strftime('%B')} {d.year}"


put("SoneRegDate", _local_date(reg1_row["ts"]), "ledger register row, Pacific time")
put("StwoRegDate", _local_date([x for x in led2 if x["kind"] == "register"][0]["ts"]), "phase2 ledger register row, Pacific time")
dvt = (R / "deviations.md").read_text(encoding="utf-8")
mdv = re.search(r"\(set (\d{4})-(\d{2})-(\d{2}),", dvt)
put("DeviationDate", f"{int(mdv.group(3))} {_dt.date(2000, int(mdv.group(2)), 1).strftime('%B')}", "deviations.md")
put("ForecasterTrain", grp(len(s1["Ex"]["theorems"]) + len(s1["Co"]["theorems"])), "registered study-1 theorems of slices 1 and 2")
put("ReplayTheorems", 27, "phase2/check_replay.py, run of 2026-11-12 (needs Lean to rerun)")
put("ReplaySearches", 81, "same")
mm = re.search(r"([\d,]+) modules", reg1["slices"])
put("MathlibModules", mm.group(1), "registration.json slices (proof-graphs run_mathlib_slice.population)")

# post hoc: where H2's gain lies, recomputed from the pooled sealed frontiers
SPC = 0.05
grid = [10 ** (math.log10(600) * i / 40) for i in range(41)]
assert abs(grid[-1] - 600) < 1e-9
budgets = [cj["theorems"] * SPC * g for g in grid]


def envelope(points, b):
    fit = [p["proofs"] for p in points if p["seconds"] <= b + 1e-9]
    return max(fit) if fit else 0


stop = cf["arms"]["lts_tuned_theorem_stop"]
tuned = cf["arms"]["lts_mem_k16_l0.9"]
hs = statistics.fmean(envelope(stop, b) for b in budgets)
ht = statistics.fmean(envelope(tuned, b) for b in budgets)
close(hs, cj["arms"]["lts_tuned_theorem_stop"]["height_seconds"], 1e-9)
close(ht, cj["arms"]["lts_mem_k16_l0.9"]["height_seconds"], 1e-9)
first = min(tuned, key=lambda p: p["seconds"])
assert first["calls"] == cj["theorems"]
t1, p1 = first["seconds"], first["proofs"]
put("FirstCallHours", r2(t1 / 3600), "tuned search, one call on every sealed theorem: tactic hours")
put("FirstCallSecPerThm", r1(t1 / cj["theorems"]), "same, seconds per theorem")
put("HtSecondsTunedStopTwo", r2(cj["arms"]["lts_tuned_theorem_stop"]["height_seconds"]), "confirm.json, two decimals so the gap adds up")
put("HtSecondsTunedTwo", r2(cj["arms"]["lts_mem_k16_l0.9"]["height_seconds"]), "same")
put("FirstCallProofs", p1, "proofs at one call per theorem")
gray = [b for b in budgets if b < t1]
put("GrayBudgets", len(gray), "registered seconds budgets below that time")
gap_gray = sum(envelope(stop, b) - envelope(tuned, b) for b in gray) / len(budgets)
gap = hs - ht
put("GapTotal", r2(gap), "seconds-height gap, stop minus tuned (proofs)")
put("GapGray", r2(gap_gray), "part of the gap from budgets below one call per theorem")
put("GapGrayShare", f"{100 * gap_gray / gap:.0f}", "percent of the pooled gap from those budgets")
ratios = [envelope(stop, b) / (p1 * b / t1) for b in gray]
put("RandomRatioLo", r1(min(ratios)), "stop proofs over a random subset of the same tactic time, gray budgets")
put("RandomRatioHi", r1(max(ratios)), "same")
assert (r1(min(ratios)), r1(max(ratios))) == ("1.4", "6.1")
# as phase2/posthoc_seconds_range.py: 41 log-spaced budgets from one call per theorem to the top of the grid
top = cj["theorems"] * SPC * 600
fair = [t1 * (top / t1) ** (i / 40) for i in range(41)]
above_s = statistics.fmean(envelope(stop, b) for b in fair)
above_t = statistics.fmean(envelope(tuned, b) for b in fair)
put("AboveStop", r1(above_s), "mean proofs over 41 log-spaced budgets from one call per theorem to the top (post hoc)")
put("AboveTuned", r1(above_t), "same, tuned search")
put("TopHours", r1(top / 3600), "largest registered seconds budget, hours")
put("SecondsPerCall", SPC, "registered seconds scale per call")
put("TopSecondsPerTheorem", f"{600 * SPC:.0f}", "top of the seconds grid per theorem")
txt = (R / "phase2/out/posthoc-seconds-range.txt").read_text(encoding="utf-8")
conf = txt.split("confirm:", 1)[1]
m1 = re.search(r"range [\d.]+ to 30 s per theorem: mean \+([\d.]+), t \+[\d.]+, one-sided p ([\d.]+), (\d+) of 10", conf)
m2 = re.findall(r"range [\d.]+ to 30 s per theorem: mean \+([\d.]+), t \+[\d.]+, one-sided p ([\d.]+), (\d+) of 10", conf)
assert m1 and len(m2) == 2
mr = re.findall(r"range ([\d.]+) to 30 s per theorem", conf)
put("AboveFoldStart", mr[0], "posthoc-seconds-range.txt confirm: the fold test's range starts at the median first-call time per theorem")
put("AboveFoldTwice", mr[1], "same, twice that time")
put("MaxBudgetTwo", grp(int(re.search(r"budgets 1 to (\d+) calls per theorem", reg2["arms"]["lts_memory"]["policy"]).group(1))),
    "phase2 registration arms.lts_memory")
put("AboveP", f"{float(m2[0][1]):.3f}", "posthoc-seconds-range.txt confirm, from the median first-call time up, one-sided p over folds")
put("AboveFoldsPositive", m2[0][2], "folds with a positive difference")
put("AboveTwiceP", f"{float(m2[1][1]):.3f}", "same range starting at twice that time")
# the folds' own times of one call on every theorem: from twice the median up every fold's search can make that call
mf = re.search(r"one call on every theorem: ([\d.]+) to ([\d.]+) s per theorem \(median ([\d.]+)\)", conf)
per_fold = [float(x) for x in re.search(r"per fold: ([\d. ]+) s per theorem", conf).group(1).split()]
assert len(per_fold) == 10 and f"{min(per_fold):.2f}" == mf.group(1) and f"{max(per_fold):.2f}" == mf.group(2)
assert f"{statistics.median(per_fold):.2f}" == mf.group(3) == mr[0]
assert max(per_fold) < 2 * statistics.median(per_fold)
put("FirstCallFoldMin", mf.group(1), "posthoc-seconds-range.txt confirm: least per-theorem time of one call on every theorem over the folds")
put("FirstCallFoldMax", mf.group(2), "same, greatest")
n_mixed = sum(x > statistics.median(per_fold) for x in per_fold)
put("AboveMixedFoldsWord", {4: "four", 5: "five", 6: "six"}[n_mixed],
    "folds whose own one-call time lies above the median, so the range from the median still holds budgets below it")
mt = re.search(r"heights from [\d.]+ h to [\d.]+ h: stop ([\d.]+), tuned ([\d.]+)", txt)
close(float(mt.group(1)), above_s, 0.005)
close(float(mt.group(2)), above_t, 0.005)

# post hoc (posthoc_simple_baselines.py): one call per theorem in a fixed order, at the budgets below one call on every theorem
sb = json.load(open(R / "phase2/out/posthoc-simple-baselines.json", encoding="utf-8"))
for st, key in (("Dev", "development"), ("Seal", "sealed")):
    m = sb[key]["mean"]
    put(f"Simple{st}Stop", r1(m["stop"]), f"posthoc-simple-baselines.json {key} mean proofs over the gray budgets, stop")
    put(f"Simple{st}Forecast", r1(m["forecast_one_call"]), "same, forecast order with one call each")
    put(f"Simple{st}Shortest", r1(m["shortest_one_call"]), "same, shortest goal first")
    put(f"Simple{st}Random", r1(m["random_order_one_call"]), "same, 2,000 random orders under the same one-call rule")
    ge = sum(1 for a, b in zip(sb[key]["forecast_one_call"], sb[key]["stop"]) if a >= b)
    put(f"Simple{st}ForecastAhead", ge, "gray budgets where the forecast order proves at least as many as the stop")
    put(f"Simple{st}Budgets", sb[key]["gray_budgets"], "gray budgets")
assert str(sb["sealed"]["gray_budgets"]) == M["GrayBudgets"]["value"]
_seal = sb["sealed"]
assert max(_seal["forecast_one_call"]) == _seal["first_call_proofs"]
put("StopTopA", _seal["stop"][-2], "posthoc-simple-baselines.json sealed: the stop at the second-largest gray budget")
put("StopTopB", _seal["stop"][-1], "the same at the largest gray budget")
assert _seal["stop"][-2] > _seal["first_call_proofs"] and _seal["stop"][-1] > _seal["first_call_proofs"]
_dev = sb["development"]
_dr = [s_ / q_ for s_, q_ in zip(_dev["stop"], _dev["proportional_subset_expected_time"])]
put("RandomRatioDevLo", r1(min(_dr)), "development: stop over the random subset of the same expected time, gray budgets")
put("RandomRatioDevHi", r1(max(_dr)), "same")
assert sb["sealed"]["first_call_proofs"] == p1

# forecasters
put("ThmAuc", r2(ob["forecaster"]["memory"]["auc_proved_512"]), "offline_budget.json forecaster.memory.auc_proved_512")
fq = json.load(open(R / "phase2/out/forecaster-quality.json", encoding="utf-8"))
put("PairAuc", r2(fq["auc_forecaster"]), "forecaster-quality.json")
put("PairAucMemory", r2(fq["auc_memory"]), "same")
put("PairRank", r2(fq["mean_log2_rank_forecaster"]), "mean log2 rank of the closing tactic, forecaster")
put("PairRankMemory", r2(fq["mean_log2_rank_memory"]), "same, memory")
put("PairGraphs", fq["graphs"], "development graphs in that evaluation")
put("PairPairs", grp(fq["pairs"]), "(state, tactic) pairs in that evaluation")

put("StwoRegHash", [x for x in led2 if x["kind"] == "register"][0]["reg_hash"][:12], "phase2 ledger register row")
out_tex = []
for k, v in M.items():
    out_tex.append(f"\\newcommand{{\\{k}}}{{{v['value']}}}")
(HERE / "numbers.tex").write_bytes(("\n".join(out_tex) + "\n").encode("utf-8"))
(HERE / "numbers.json").write_bytes(json.dumps(M, ensure_ascii=False, indent=1).encode("utf-8"))
print(len(M), "numbers")
for k, v in M.items():
    print(f"{k:28s} {v['value']}")
