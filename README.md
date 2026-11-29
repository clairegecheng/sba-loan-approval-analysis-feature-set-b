# SBA Loan Approval Analysis

This class data project analyzes a large U.S. Small Business Administration (SBA) loan dataset from Kaggle to predict whether an already-approved SBA-guaranteed loan will later be charged off or paid in full. It does **not** model historical approval versus denial: denied applications are absent from the dataset.

## Data

The dataset is not committed to this repository because of its size. `notebooks/01_fetch_data.ipynb` downloads the public Kaggle dataset ["Should This Loan be Approved or Denied?"](https://www.kaggle.com/datasets/mirbektoktogaraev/should-this-loan-be-approved-or-denied) into `data/raw/` through `kagglehub` (no API token required) and records SHA-256 checksums.

## Getting started

Requires [uv](https://docs.astral.sh/uv/). Python version and all package versions are pinned in `.python-version` and `uv.lock`.

```bash
uv sync
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_fetch_data.ipynb   # download raw data to data/raw/
uv run python -m src.prepare_data                                                          # build data/processed/{dev,holdout}.parquet
```

For Part 1, verify only the development file against the saved manifest:

```bash
uv run python - <<'PYTHON'
import json
from src import config, prepare_data

manifest = json.loads(config.MANIFEST_PATH.read_text())
expected = manifest["output_sha256"][config.DEV_PATH.name]
assert prepare_data.sha256_of(config.DEV_PATH) == expected, "Development file differs from manifest"
print("Development file matches the saved split manifest.")
PYTHON
```

This checks the full saved development file before the loader applies the
FY 2001–2010 analysis restriction. It does not read the holdout or regenerate
the split. Avoid `verify_against_manifest()` in this workflow because that
helper also reads the holdout file to calculate its hash.

`notebooks/02_prepare_data.ipynb` runs the same stages interactively. To use the notebooks in VS Code or Jupyter, register the kernel once:

```bash
uv run python -m ipykernel install --user --name sba-loan --display-name "Python (sba-loan, uv)"
```

## Modeling

### Data to use in Part 1

Load data only through `prepare_data.load_development_data()`. It returns the **405,870 development loans approved in FY 2001–2010** (`config.ANALYSIS_FY_MIN = 2001`), the analysis population for all modeling. Loans approved before FY 2001 are recorded with different coding practices that let the covariates identify the approval era, so they are excluded (see `notebooks/03_eda.ipynb`, section 5(a)). `load_development_data(full_window=True)` returns every FY 1989–2010 development loan and is for descriptive analysis only.

```python
from sklearn.linear_model import LogisticRegression
from src import prepare_data, preprocessing

X, y = preprocessing.split_xy(prepare_data.load_development_data())
pipe = preprocessing.build_pipeline("B", LogisticRegression(max_iter=1000), model_family="linear")
```

- `build_pipeline` returns an unfitted pipeline covering cleaning, imputation, encoding, scaling and the estimator. Fit it on the training portion of each split so every learned statistic comes from that portion only.
- `model_family="linear"` log-transforms heavy-tailed counts and amounts and standardizes; `"tree"` imputes only.

### Feature sets

Defined in `src/feature_sets.py`; derived columns are created by `preprocessing.clean`.

| Set | Contents |
|---|---|
| `"A"` business profile | employees, jobs created, jobs retained, franchise flag, borrower state, two-digit industry sector, new vs. existing business, urban/rural |
| `"B"` business + loan + lender | everything in A, plus gross approved amount, SBA-guaranteed share as categorical bands (`guarantee_band`), revolving-credit and LowDoc flags, lender state, and whether the lender is in the borrower's state |

### Holdout rules

- Never read `data/processed/holdout.parquet` in Part 1. Tests keep holdout references out of Part 1 and bootstrap code; the Part 2 evaluation script is explicitly permitted to use it.
- Keep `config.SEED` and the FY 1989–2010 split window unchanged. Use the development-only hash check above to confirm that your development file matches the saved manifest; do not regenerate the split or read the holdout for verification in Part 1.
- In Part 2, apply `prepare_data.apply_analysis_window(holdout)` before scoring, so the holdout matches the FY 2001–2010 analysis population.
- Before the split is saved, `02_prepare_data.ipynb` displays only schema and eligibility/duplicate counts; row previews and descriptive summaries use development rows afterwards. Source-dataset summaries for Question 3 do not determine the random assignments.
- EDA uses the development-only loader and does not reload raw loan records.
- These notebook edits preserve the existing split, manifest, features and model inputs. Do not rerun preparation to apply this cleanup.

## Layout

```
src/config.py          seed, split and analysis year windows, column roles, paths
src/prepare_data.py    sample definition, duplicate check, 80/20 split, manifest
src/preprocessing.py   row-wise cleaning rules and scikit-learn pipeline constructors
src/feature_sets.py    shared feature-set definitions
src/evaluate.py        Part 1 cross-validation, tuning, and saved prediction pipeline
src/prediction_inference.py   Part 2 holdout prediction and development/test regression
src/bootstrap_inference.py   development bootstrap confidence intervals, Question 3(c)
src/multiple_testing.py      development p-value corrections, Question 3(d)
notebooks/             01 download, 02 preparation, 03 EDA, 04 prediction (6a-f)
tests/                 leakage and holdout-isolation guards
data/processed/split_manifest.json   counts, seed and file hashes of the committed split
```

## Prediction

Implementation: [`src/evaluate.py`](src/evaluate.py). Run commands from the
repository root. The workflow compares logistic regression, decision tree,
random forest, and histogram gradient boosting on feature sets A and B using
shared stratified five-fold development CV (seed 226), selecting by mean AP.

### Run the modeling stages

After initial data preparation, run these stages in order for a **fresh run**.
The repository includes aggregate results from the completed run. Before a new
run, preserve and move the existing `results/` directory outside the repository
so the runner can create new outputs; do not overwrite the frozen artifacts:

```bash
uv sync --locked
uv run python -m src.evaluate --stage search --jobs 2
uv run python -m src.evaluate --stage followup
uv run python -m src.evaluate --stage finalize
uv run python -m src.evaluate --stage boost
uv run python -m src.evaluate --stage finalize-hist
uv run python -m src.evaluate --stage tune-hist
uv run python -m src.evaluate --stage finalize-hist-tuned
```

The intermediate finalization stages supply reference artifacts for later
searches. Keep their output directories. Completed checkpoints can resume only
with matching run metadata; preserve existing frozen outputs before changing
code, dependencies, data, or settings. Do not regenerate the data split for a
modeling rerun.

### Run the prediction notebook and checks

Notebook 04 requires the local experiment outputs and fitted pipeline.

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/04_prediction.ipynb
uv run pytest
```

Tests cover preprocessing, split reproducibility, holdout isolation, and score-only prediction output.

The notebook displays the comparison tables. Detailed interpretation and
stakeholder recommendations belong in the project report.

### Saved outputs and prediction use

The final artifact directory is `results/q6_hist_tuned_final/`:

| File | Purpose |
|---|---|
| `final_pipeline.joblib` | Fitted cleaning, preprocessing, and selected estimator |
| `selected_model.json` | Selected algorithm, feature set, and hyperparameters |
| `prediction_policy.json` | Positive class, eligibility window, model identity, and ranking-only output contract |
| `comparison.csv` | Validation comparison including the baseline |
| `all_candidates.csv` | Candidate settings and validation metrics |
| `run_metadata.json` | Data, feature, source, and environment provenance |
| `initial_search_metadata.json`, `followup_search_metadata.json`, `histogram_search_metadata.json`, `histogram_tuning_metadata.json` | Search specifications and tuning choices |
| `source_snapshot.zip` | Historical fitted-run source and pinned dependencies |
| `ranking_source_snapshot.zip` | Current score-only prediction source, tests, and pinned dependencies |

The complete fitted pipeline was refitted on all 405,870 eligible FY 2001–2010
development loans before saving. Feature definitions are recorded in
`run_metadata.json` (`feature_sets`) and the archived `src/feature_sets.py`.
No classification threshold is selected. `prediction_policy.json` explicitly
records `classification_threshold: null`; review volume requires bank capacity
and error costs. Historical search metadata and `source_snapshot.zip` retain
earlier diagnostic conventions, not an active review policy.

To generate charge-off scores on eligible development rows with the saved
pipeline (no fitting):

```python
from pathlib import Path
import joblib
from src import prepare_data, preprocessing
from src.evaluate import predict_risk

artifacts = Path("results/q6_hist_tuned_final")
pipeline = joblib.load(artifacts / "final_pipeline.joblib")
X, _ = preprocessing.split_xy(prepare_data.load_development_data())
predictions = predict_risk(X, pipeline)
review_queue = predictions.sort_values("charge_off_probability", ascending=False)
```

`predict_risk` returns `charge_off_probability` while preserving row indices.
It does not produce review flags. Use scores rather than the estimator's default
`.predict()`, which would impose a classification cutoff. Predictions on these refit development rows are not
independent validation results. Use saved cross-validation outputs for reporting.

Fitted binaries, data, fold assignments, and per-loan predictions stay local
and are ignored by Git. Preserve the final pipeline, policy, metadata, source
snapshot, and pinned environment for Part 2. Do not load, hash, or evaluate the
holdout during Part 1. [`results/README.md`](results/README.md) maps the local
experiment folders.


## Project Part 2: holdout prediction and inference

Use the pinned seed-226 split and FY 2001–2010 analysis window. In a fresh
checkout, download the original SBA dataset as described above, place it at
`data/raw/SBAnational.csv`, and regenerate the split with
`uv run python -m src.prepare_data`. Its `split_ids.csv` SHA-256 should equal
`18402dc1e0f7fbdd5ab55eb98c55eccfccc0960fa6df153cca7165850a82d992`.
Run from the repository root:

```bash
uv sync --locked
uv run python -m src.prediction_inference --inference-only
uv run python -m src.bootstrap_inference --output results/project2_feature_b/bootstrap_rerun
uv run python -m src.multiple_testing
uv run pytest
```

| Questions | Script | Saved outputs |
|---|---|---|
| 3(a–b): separate unpenalized Set B regression fits | [`src/prediction_inference.py`](src/prediction_inference.py) | `results/project2_feature_b/inference/` |
| 3(c): 1,000 development bootstrap refits and confidence intervals | [`src/bootstrap_inference.py`](src/bootstrap_inference.py) | `results/project2_feature_b/bootstrap/` |
| 3(d): Bonferroni and Benjamini–Hochberg corrections | [`src/multiple_testing.py`](src/multiple_testing.py) | `results/project2_feature_b/multiple_testing/` |

The regression uses all 14 inputs from Part 1 Feature Set B. It reuses the
Part 1 linear preprocessing, fitting imputation, log scales, and rare
category grouping on development loans. Both fits use that same encoding.
The intercept and one reference per categorical predictor make the
model identifiable. Numeric odds ratios in the output describe doubling
one plus the original value, with all other predictors held fixed.
This is an exploratory rerun on the previously examined holdout.

The bootstrap and multiple-testing scripts require the saved 3(a) regression
results and use development data/results only. Bootstrap resamples loans and
keeps the fitted development encoding fixed. Checkpoints resume when the run
specification matches. Use the explicit `bootstrap_rerun` destination to
reproduce the analysis alongside the published bootstrap tables, including
when the runtime or regenerated point-estimate CSV differs.
Question 3(e) is a written discussion and requires no additional model fitting.

Omit `--inference-only` to also run Question 2 with the saved Part 1 fitted
pipeline when available. Question 2 writes to `results/project2_parts_2_3ab/`.
If its Git-ignored binary is missing, it reconstructs the frozen specification
on development data without retuning.

The [Set B report source](report/project2_feature_set_b.tex) uses the
[fresh Question 2 scores](results/project2_feature_set_b_prediction.json)
and the Set B inference tables above.

Upstream report drafts:

- [Questions 2 and 3(a–b)](report/project2_parts_2_3ab.tex).
- [Questions 3(c–e)](report/project2_part3c.tex).
