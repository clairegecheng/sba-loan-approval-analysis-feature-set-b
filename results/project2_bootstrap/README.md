# Project 2, Question 3(c): development bootstrap

Run from the repository root:

```bash
uv run python -m src.bootstrap_inference
```

Default: 1,000 ordinary pairs-bootstrap replicates, seed 226, two numerical
threads. Each replicate draws 405,870 development loans with replacement and
refits the fixed unpenalized logistic specification from `src/prediction_inference.py`.
The 35 coefficients include the intercept. Category references and sector pooling
stay fixed. The draw count of each loan is passed as an integer frequency weight,
which is equivalent to duplicating rows. Any missing employee values would be
median-imputed within the bootstrap; this sample has no missing employee values.

Newton-Cholesky solves the same likelihood efficiently for a large sample with
35 parameters. Each fit starts from a copy of the development MLE, is optimized
again for its resample, and is checked for convergence and a near-zero likelihood
score. The point refit differs from the saved 3(a) coefficients by at most 0.0013
standard errors, so the optimizer change has negligible inferential impact.

## Files

- `coefficient_intervals.csv`: all standard and bootstrap 95% intervals, log-odds
  and odds-ratio scales, width comparison, and whether intervals exclude zero.
- `focus_intervals.csv`: the pre-existing 3(a) focus terms.
- `bootstrap_coefficients.csv`: 1,000 coefficient vectors, not per-loan records.
- `fit_diagnostics.csv`: convergence diagnostics and timings.
- `interval_stability.csv`: endpoint movement from 500 to 1,000 replicates.
- `replicates/`: resumable coefficient checkpoints; no loan-level data.
- `run_metadata.json`, `completion.json`: inputs, specification, versions,
  source hashes, completion, and summary findings.

Intervals are the 2.5th and 97.5th coefficient percentiles, using linear quantile
interpolation. Odds-ratio endpoints are exponentiated coefficient endpoints.
The saved standard reference is the development portion of 3(a)'s regression
output; it is not recomputed or overwritten.

## Findings and limitations

All 1,000 fits converged. Bootstrap widths are 0.93–1.05 times standard widths.
The key loan/lender/program associations retain their conclusions. Only the
borderline accommodation/food indicator changes zero-exclusion status; its upper
endpoint is close to zero. The two 500-replicate halves fall on opposite sides
of zero for that endpoint, so this change should not be treated as robust new
evidence. Increasing the replicate count would reduce Monte Carlo uncertainty,
not correct model-selection bias or dependence among loans.

These are pointwise intervals under independent-loan resampling. They do not
correct for clustered borrowers/lenders, multiple testing, or prior selection.
No test-sample rows are loaded, and no existing prediction or inference artifacts
are replaced. The report text is in `report/project2_part3c.tex` (standalone LaTeX continuation, now including 3(d)-(e))
and `report/project2_part3c.md`.

A rerun with identical metadata resumes completed replicates. Use a separate
`--output` directory for a different seed, replicate count, or configuration;
metadata mismatches are rejected rather than mixing runs.
