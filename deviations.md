# Deviations

## 1. Runs that fail on an undefined metric (set 2026-11-01, 01:58 PDT)

autoresearch logs a run as failed when any metric its experiment returns is NaN or infinite
(`autoresearch/runner.py`, `clean_metrics`), and a failed run keeps no metrics. `experience_speed/study.py`
`fold_metrics` returns NaN for reported-only metrics on sparse folds:
- `corr_bits_speedup` when an arm and the uniform arm prove fewer than 3 theorems in common, or when the bits removed
  or the speedups over those theorems are all equal;
- `mean_bits_removed`, `mean_log2_speedup` and `mean_shared_bits` when they prove none in common.

It also returns NaN for the tested `mean_log2_calls_second_half` when no analysis-set theorem lies in the fold's second
half, and for `mean_log2_calls` when no arm proves anything in the fold. A failed memory or uniform run removes that
seed from H1, and `decide` then reports H1's confirm stage as incomplete.

The explore folds had 8 to 44 uniform proofs each. Confirm fold 101 had 4 in 133 theorems.

The rule below was committed to auto-research as a498ec3 (2026-11-01 01:58:22 -0700), after reading the results of
confirm fold 101 and the first 80 rows of fold 102, and before the runs of folds 102 to 105 were logged:
1. When the confirm stage ends, its analysis and decision are recorded as run.
2. Every failed confirm run is rerun once with `python -m autoresearch run <project> --stage confirm --omit-undefined`,
   whatever its values. The rerun recomputes the metrics from the rows stored in `results/`; an undefined metric is
   left out of the run and named in its `undefined` list.
3. The confirm stage is analyzed and decided again. Both decisions stay in the ledger, and the report gives both.

The rule changes no metric value. The registration, experiment.py and the registered dependencies are unchanged.

Outcome: the confirm stage ended 2026-11-01 09:47 PST with 20 of 20 runs ok, no metric undefined in any run. No run
failed, so steps 2 and 3 had nothing to do and `--omit-undefined` was never used. Step 1 was recorded late, on
2026-11-05 at 00:11 PST (ledger seq 42 and 43), because nothing was set to start the analysis when the run ended.
The registered tests were computed read-only before that record, and the gap was noted then. The analysis has no
free choice in it: its numbers are a function of the logged runs.
