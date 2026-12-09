"""After the confirm stage: every registered arm's frontier over all sealed slice-5 theorems (from the cached fold
replays of phase2/study/experiment.py, so the numbers are the ones the pipeline logged), the three heights per arm
pooled over the theorems, and the explore and confirm analyses and the decision read from the ledger.

  python phase2/confirm_report.py      # -> phase2/out/confirm.json, confirm-frontier.png
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "phase2" / "study"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "phase2"))
sys.path.insert(0, str(STUDY))

import importlib.util  # noqa: E402

import evaluate as ev  # noqa: E402  (it puts the repository root first, where study 1's experiment.py lives)

_spec = importlib.util.spec_from_file_location("phase2_experiment", STUDY / "experiment.py")
experiment = importlib.util.module_from_spec(_spec)  # the phase-2 entry point, loaded by path
_spec.loader.exec_module(experiment)


def pooled(seeds) -> tuple[dict[str, np.ndarray], list[str]]:
    arrays: dict[str, list] = {}
    theorems: list[str] = []
    for seed in seeds:
        out = experiment.fold_replay(seed)
        theorems += out["_meta"]["theorems"]
        for name, arr in out.items():
            if not name.startswith("_"):
                arrays.setdefault(name, []).append(arr)
    return {name: np.concatenate(parts, axis=1) for name, parts in arrays.items()}, theorems


def heights(arr: np.ndarray, n: int) -> dict[str, float]:
    pts_calls = [(float(arr[j, :, 1].sum()), int(arr[j, :, 0].sum())) for j in range(arr.shape[0])]
    pts_secs = [(float(arr[j, :, 2].sum()), int(arr[j, :, 0].sum())) for j in range(arr.shape[0])]
    return {"height_calls": float(ev.envelope(pts_calls, np.array(ev.GRID_PER_THEOREM) * n).mean()),
            "height_seconds": float(ev.envelope(pts_secs, np.array(ev.GRID_PER_THEOREM) * n * 0.05).mean()),
            "height_triage": float(ev.envelope(pts_calls, np.array(ev.GRID_TRIAGE) * n).mean()),
            "proved_max": int(max(p for _, p in pts_calls))}


def ledger_summary() -> dict:
    out = {"analyses": {}, "decision": None}
    for line in (STUDY / "ledger.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["kind"] == "analysis":
            out["analyses"][rec.get("stage")] = rec.get("results")
        elif rec["kind"] == "decision":
            out["decision"] = rec.get("decisions", rec)
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    arrays, theorems = pooled(experiment.TEST_SEEDS)
    n = len(theorems)
    report = {"theorems": n, "arms": {name: heights(arr, n) for name, arr in arrays.items()},
              "frontiers": {name: [{"calls": int(arr[j, :, 1].sum()), "proofs": int(arr[j, :, 0].sum()),
                                    "seconds": round(float(arr[j, :, 2].sum()), 1)} for j in range(arr.shape[0])]
                            for name, arr in arrays.items()},
              "ledger": ledger_summary()}
    out = ROOT / "phase2" / "out"
    (out / "confirm.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    frontier_file = out / "confirm-frontier.json"
    frontier_file.write_text(json.dumps({"theorems": n, "provable_in_graph": max(h["proved_max"] for h in
                                                                                report["arms"].values()),
                                         "arms": {k: [p | {"setting": i} for i, p in enumerate(v)]
                                                  for k, v in report["frontiers"].items()}}, indent=1),
                             encoding="utf-8", newline="\n")
    for name, h in sorted(report["arms"].items(), key=lambda kv: -kv[1]["height_calls"]):
        print(f"{name:32s} calls {h['height_calls']:7.2f}  seconds {h['height_seconds']:7.2f}  "
              f"triage {h['height_triage']:6.2f}  proved {h['proved_max']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
