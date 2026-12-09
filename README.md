# Does experience shorten proof search in Lean?

A test of "Information is Speed" (Achille and Soatto, arXiv:2510.12066) on Mathlib theorems. Levin tree search runs
over one shared tactic pool with four proposers: uniform; a memory that moves probability toward the tactics of the
training theorems whose statements are most similar to the current goal; the same memory growing with the proofs it
finds; and a control that moves the same probability toward the tactics of random training theorems. Cost is the
number of tactic calls to the first proof Lean accepts.

Theorems are posed by the proof-graphs harness (github.com/fushanbobfan/proof-graphs), which this project imports
read-only from a local checkout; its files are pinned by SHA-256 in the registration.

## Layout

- `experience_speed/`: the search (`search.py`), proposers (`policies.py`, `tfidf.py`), the tactic pool, folds,
  metrics, checks, and the Lean adapter (`lean_env.py`).
- `tests/`: `python -m pytest -q tests`. Three tests plant a defect and assert the checks reject it: first-in-first-out
  order passed off as Levin order, the harness's candidate-list count used as cost, and a test proof in the experience.
- `scripts/smoke_lean.py`: one theorem end to end in Lean. `scripts/extract_experience.py`: root goals and human
  proof tactics of every task of a slice.

## Reproducing

Inputs (done before registration):

```bash
python scripts/extract_experience.py --slice 1            # test slice, explore (shard with --shard/--shards)
python scripts/extract_experience.py --slice 2            # test slice, confirm; merge parts with scripts/merge_parts.py
bash scripts/run_experience_chain.sh 3 10 pilot-v2        # experience slice 3: tasks, inputs, uniform search, a pilot
bash scripts/run_experience_chain.sh 4 35 pilot-v3        # experience slice 4
python scripts/finalize_registration.py                    # run once at registration: pinned, validated, wrote registration.json
```

The study runs under autoresearch (not included here), a preregistration tool that keeps the registration and the hash-chained ledger, runs every arm and seed, and applies the registered tests. It uses one worker, since the online arm needs each fold in order:

```bash
python -m autoresearch register <project>
python -m autoresearch run <project> --stage explore
python -m autoresearch analyze <project> --stage explore
python -m autoresearch run <project> --stage confirm
python -m autoresearch analyze <project> --stage confirm
python -m autoresearch decide <project>
```

Pilots v1 to v3 shaped the design and are never analysed (their rows are not included); the `pilot` entry of
`registration.json` records what each one changed.

## Requirements

Python 3.14 and pytest; for Lean runs, the proof-graphs checkout with its Lean toolchain, Mathlib cache and REPL, at the
path `UPSTREAM` in `experience_speed/lean_env.py`. The `D:\` paths in the code, the data files and the registrations are the checkouts on
the machine that ran the study; the files pinned by SHA-256 keep them as registered.
