# Does Experience Shorten Proof Search in Lean?

Code, preregistrations, ledgers and results behind the report *Does Experience Shorten Proof Search in Lean?* (Bob Fan,
final project of COM SCI 269 Sem 3, UCLA, Fall 2026). The report is [`report/report.pdf`](report/report.pdf).

Achille and Soatto ([arXiv:2510.12066](https://arxiv.org/abs/2510.12066)) prove that the largest log speed-up a
universal task solver can get from past experience equals the algorithmic information the experience shares with the
solution. This project tests how much a memory of old proofs speeds up a Levin tree search in Lean, where every tactic
call is checked and can be counted, in two preregistered studies on Mathlib theorems.

- **Study 1** (registration `fe70d7bcf4fc`). On modules the memory never saw, it cut the tactic calls needed for a proof
  to about a quarter or fewer on the theorems that at least one search proved. Eight random old proofs in place of the
  eight most similar ones did about as well.
- **Study 2** (registration `3949fcb5efc1`). Following Alessandro Achille's suggestion to treat the search as a Pandora's
  box problem with a forecaster, a theorem-level stopping rule based on the Gittins index proved more theorems per second
  of tactic time on 1,071 sealed theorems (Holm-corrected p = 0.021). Most of the gain came at budgets too small to try
  every theorem once.

The report gives the full results, including the tests that did not hold.

## What is where

- `registration.json`, `ledger.jsonl`, `deviations.md` and `experiment.py`: study 1, its hash-chained ledger of runs,
  analyses and the decision, and its one recorded deviation.
- `experience_speed/`: the search (`search.py`), the proposers (`policies.py`, `tfidf.py`), the tactic pool, folds,
  metrics, checks, and the Lean adapter (`lean_env.py`). `tests/` holds its tests and `scripts/` the extraction scripts.
- `data/`: the theorems of every slice with their goals and human proofs, and the proofs the uniform search found on
  slices 3 and 4, which make up the memory.
- `results/`: every theorem of every fold of study 1, with each search's calls, seconds and found proof.
- `phase2/`: study 2's graph collection, replay, forecasters, evaluation and post hoc analyses. Its registration, ledger
  and entry point are in `phase2/study/`, its depth-two search graphs in `phase2/data/`, and its result files in
  `phase2/out/`. There, `frontier-explore.json` and `frontier-dev*.json` are development evaluations made before the
  registration, the `.npy` and `.npz` files hold their per-theorem arrays, and `frontier-dev6.json` and
  `frontier-dev6-results.npz` are the same files as `frontier-cv.json` and `frontier-cv-results.npz`.
- `report/`: `compute_numbers.py` computes every number in the report from these files, except the two counts of the
  replay check (27 theorems, 81 searches), which come from a run in Lean. `figures.py` draws the report's two figures.

## Recomputing the report's numbers

```bash
python report/compute_numbers.py   # Python 3.14, standard library only; writes report/numbers.tex and report/numbers.json
python report/figures.py           # needs numpy and matplotlib
```

## Replaying study 2

Every search of study 2 is replayed exactly on the depth-two graphs in `phase2/data/`, without Lean. The replays are
cached under `phase2/study/cache/`, which the code fills on first use. For example,
`python phase2/posthoc_seconds_range.py` (needs numpy and scipy) replays the ten sealed folds and prints the output kept
in `phase2/out/posthoc-seconds-range.txt`.

## Preregistration

Both studies were registered in a hash-chained ledger before any test theorem was searched. Each registration pins the
code and data it depends on by SHA-256 in its `dependencies` field, and the files here keep those hashes; the six pinned
files of the proof-graphs harness are in that repository. The studies ran under autoresearch, a preregistration tool that
keeps the registration and the ledger, runs every arm and seed, and applies the registered tests; it is not included
here. The two `finalize_registration.py` scripts were run once, to write the registrations, and read the registration
drafts, which are not included. The tag `submitted-2026-12-09` marks the archive as it was sent with the report.

## Running the searches in Lean

Theorems are posed by the [proof-graphs](https://github.com/fushanbobfan/proof-graphs) harness, which this project
imports read-only from a local checkout. Running the searches again needs Lean 4, Mathlib and that checkout with its
Lean toolchain, Mathlib cache and REPL, at the path `UPSTREAM` in `experience_speed/lean_env.py`. Study 1's inputs were
made with:

```bash
python scripts/extract_experience.py --slice 1            # test slice, explore (shard with --shard/--shards)
python scripts/extract_experience.py --slice 2            # test slice, confirm; merge parts with scripts/merge_parts.py
bash scripts/run_experience_chain.sh 3 10 pilot-v2        # experience slice 3: tasks, inputs, uniform search, a pilot
bash scripts/run_experience_chain.sh 4 35 pilot-v3        # experience slice 4
```

The `D:\` paths in the code, the data files and the registrations are the checkouts on the machine that ran the study;
the files pinned by SHA-256 keep them as registered.

## Left out

The replay caches (rebuilt by the code), the pilot runs made before the first registration, and the raw run logs.

## License

The code is released under the MIT License (`LICENSE`). The theorem statements, goals and proofs in `data/` and
`phase2/data/` come from [Mathlib](https://github.com/leanprover-community/mathlib4), which is released under the Apache
License 2.0 (`NOTICE`).

## Acknowledgments

The proof-graphs harness is earlier work with Zixin Yu. Alessandro Achille suggested the Pandora's box formulation behind
study 2. This was the final project of COM SCI 269 Sem 3, taught by Stefano Soatto and Alessandro Achille at UCLA in Fall
2026.
