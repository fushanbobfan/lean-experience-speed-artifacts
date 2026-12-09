# Artifacts for "Does Experience Shorten Proof Search in Lean?"

Bob Fan, COM SCI 269 Sem 3, Fall 2026.

This archive holds the code, the two registrations with their ledgers, the data and every result file behind the
report. The depth-two search graphs of the second study (112 MB) and its replay caches (19 MB)
are left out for size, and I can send them on request. The pilot runs made before the first registration and the raw
run logs are left out too.

## What is where

- `registration.json`, `ledger.jsonl`, `deviations.md` and `experiment.py`: the first study (registration
  fe70d7bcf4fc), its hash-chained ledger of runs, analyses and the decision, and its one recorded deviation.
- `experience_speed/`: the search, the memory and the Lean interface of the first study, with its tests in `tests/` and
  the extraction scripts in `scripts/`.
- `data/`: the theorems of every slice with their goals and human proofs, and the proofs the uniform search found on
  slices 3 and 4, which make up the memory.
- `results/`: every theorem of every fold of the first study, with each search's calls, seconds and found proof.
- `phase2/`: the second study's graph collection, replay, forecasters, evaluation and post hoc analyses. Its
  registration (3949fcb5efc1), ledger and entry point are in `phase2/study/`, and its result files in `phase2/out/`,
  where `frontier-explore.json` and `frontier-dev*.json` are development evaluations made before the registration;
  the `.npy` and `.npz` files hold their per-theorem arrays (`frontier-dev6.json` and `frontier-dev6-results.npz` are
  the same files as `frontier-cv.json` and `frontier-cv-results.npz`).
- The two `finalize_registration.py` scripts were run once, to write the registrations; they read the registration
  drafts, which are not in the archive.
- `report/compute_numbers.py` computes every number in the report from these files, except the two counts of the replay check
  (27 theorems, 81 searches), which come from a run in Lean; `report/figures.py` draws its two figures.

## Recomputing the report's numbers

`python report/compute_numbers.py` (Python 3.14; standard library only) writes `report/numbers.tex` and `report/numbers.json`.
`python report/figures.py` needs numpy and matplotlib. Running the searches again needs Lean, Mathlib and the
proof-graphs harness, as `README.md` describes.
