# Final Question 6 results

`q6_hist_tuned_final/` contains the published aggregate results for the final
four-model comparison (logistic regression, decision tree, random forest, and
histogram boosting), each on A and B, plus the prior baseline.

| File | Contents |
|---|---|
| `comparison.csv` | Nine-row table: baseline and best setting for each algorithm/feature-set pair |
| `all_candidates.csv` | Baseline and all 70 reported candidate settings with validation metrics |
| `selected_fold_scores.csv` | Five validation-fold scores for the selected model |
| `selected_model.json` | Selected histogram boosting B parameters and eligibility window |
| `prediction_policy.json` | Ranking-only contract, positive class, eligibility window, and model identity; no classification cutoff |
| `run_metadata.json` | Feature definitions, versions, selection scope, and provenance hashes |
| `*_search_metadata.json`, `histogram_tuning_metadata.json` | Original search schedules and settings |
| `illustrative_review_capacity.json` | Historical workload example for report 7(b); not a recommended cutoff or active review policy |
| `completion.json` | Final artifact identity and completion record |
| `source_snapshot.zip`, `ranking_source_snapshot.zip`, `code_maintenance.json` | Historical fitted-run source, current scoring source, and maintenance record |

These are non-nested development tuning-CV results; adaptive selection can make
them optimistic. They are not holdout evaluation results. Historical metadata
and source hashes are retained unchanged, even where active code has since been
refactored. Historical search specifications and the original source snapshot
may contain earlier cutoff diagnostics; these do not define the current policy.
The active workflow returns risk scores only. Original cutoff outputs are
archived locally and remain in Git history.

The fitted `final_pipeline.joblib`, loan-level predictions, fold assignments,
and intermediate checkpoint files remain local. Preserve the complete local
final directory for Part 2. Published summaries alone cannot run the notebook's
artifact checks or resume the full experiment. See the root README for fresh
reproduction commands. Superseded experiment folders are not published here.

## Project Part 2 inference additions

- [`project2_bootstrap/`](project2_bootstrap/README.md): 1,000 development-only
  bootstrap fits, coefficient intervals, convergence diagnostics, and provenance
  for Question 3(c).
- [`project2_multiple_testing/`](project2_multiple_testing/README.md): development
  coefficient p-values adjusted by Bonferroni and Benjamini–Hochberg for 3(d).
- The 3(c–e) report is in [`report/project2_part3c.tex`](../report/project2_part3c.tex).

Published bootstrap coefficient draws are model-parameter estimates, not loan
records. Individual checkpoint files and fitted models remain local. Question
3(e) is a written discussion and has no separate statistical output.
