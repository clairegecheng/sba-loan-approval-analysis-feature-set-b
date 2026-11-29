"""Development-only cross-validation, model comparison, and final pipeline fitting.

`make_folds` defines the validation splits shared by the baseline and every
algorithm/feature-set combination. `evaluate_pipeline` fits a fresh pipeline
within each training fold, so preprocessing learns only from those rows.
`run` executes the initial search; `run_followup` compares six additional
forest settings; `finalize_model` saves the expanded-search winner for risk
ranking. `predict_risk` returns charge-off scores without classification flags.
All stages share the same development-only loader, feature definitions, and
validation folds.

Run from the repository root with `python -m src.evaluate --stage search`,
then follow the documented forest/histogram stages through
`--stage finalize-hist-tuned`. These are tuning-CV
results used for selection; independent evaluation is reserved for Part 2.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from src import config, feature_sets, prepare_data, preprocessing

# Compare ranking and probability quality without selecting a classification cutoff.
METRICS = ('average_precision', 'roc_auc', 'log_loss')


def make_folds(y):
    """Return five reproducible stratified train/validation index pairs.

    Stratification approximately preserves the class proportions within each
    fold. Construct these pairs once and reuse them for every comparison.
    """
    return list(StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED).split(np.zeros(len(y)), y))


def score_predictions(y, probabilities):
    """Measure charge-off ranking and probability quality without a cutoff.

    `probabilities` contains the predicted probability of class 1 (CHGOFF).
    Higher average precision and ROC-AUC are better; lower log loss is better.
    """
    return dict(average_precision=average_precision_score(y, probabilities),
                roc_auc=roc_auc_score(y, probabilities),
                log_loss=log_loss(y, probabilities, labels=[0, 1]))


def candidates(jobs=2, smoke=False):
    """Yield each algorithm, feature set, and tuning setting as an unfitted pipeline.

    Both feature sets receive the same search budget: six logistic regression,
    twelve decision tree, and eight random forest settings. Linear models use
    the shared log-transform/scaling path; trees use the imputation-only path.
    Smoke mode restricts the search for an execution check, not report evidence.
    """
    # Vary regularization and tree complexity within a fixed, reproducible budget.
    models = {
        'logistic': ('linear', LogisticRegression(solver='lbfgs', max_iter=2000, random_state=config.SEED),
                     {'C': [0.01, 0.1, 1, 10, 100, 1000]}),
        'tree': ('tree', DecisionTreeClassifier(random_state=config.SEED),
                 {'max_depth': [4, 8, 12, 20], 'min_samples_leaf': [20, 100, 500]}),
        'forest': ('tree', RandomForestClassifier(n_estimators=100, n_jobs=jobs, random_state=config.SEED),
                   {'max_depth': [12, None], 'min_samples_leaf': [5, 50], 'max_features': ['sqrt', 0.5]}),
    }
    # Compare business characteristics alone (A) with added loan terms (B).
    for fs in ('A', 'B'):
        for name, (family, estimator, grid) in models.items():
            settings = list(ParameterGrid(grid))
            if smoke:
                settings = settings[:1]
            for i, params in enumerate(settings):
                model = clone(estimator).set_params(**params)
                if smoke and name == 'forest':
                    model.set_params(n_estimators=5)
                yield f'{fs}_{name}_{i:02d}', fs, name, preprocessing.build_pipeline(fs, model, model_family=family), params


def evaluate_pipeline(pipe, X, y, folds):
    """Fit and score one candidate on the supplied development-data folds.

    Clone the complete pipeline for each fold so no fitted imputer, encoder,
    scaler, or estimator carries information from another split. Return one
    metric record per validation fold; do not fit on its validation rows.
    """
    records = []
    for fold, (train, validation) in enumerate(folds):
        fitted = clone(pipe)
        start = time.perf_counter()
        # A nonconverged logistic candidate must not silently enter selection.
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            fitted.fit(X.iloc[train], y.iloc[train])
        probabilities = fitted.predict_proba(X.iloc[validation])[:, 1]
        records.append({'fold': fold, 'fit_seconds': time.perf_counter() - start,
                        **score_predictions(y.iloc[validation], probabilities)})
    return records


def run(output, jobs=2, smoke=False):
    """Compare candidates, save validation results, and refit the selected pipeline.

    Read only the development loader and verify that file against its manifest
    hash. Save fold assignments and run settings for reproducibility. Completed
    candidates can be resumed only when the recorded run specification matches.
    The final artifact includes fitted cleaning, preprocessing, and estimation.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    df = prepare_data.load_development_data()
    # Verify the development file directly rather than invoking the full manifest verifier.
    digest = prepare_data.sha256_of(config.DEV_PATH)
    manifest = json.loads(config.MANIFEST_PATH.read_text())
    if digest != manifest['output_sha256'][config.DEV_PATH.name]:
        raise ValueError('Development file differs from split manifest')
    # The loader narrows the saved split to the agreed analysis population.
    if not df["ApprovalFY"].between(config.ANALYSIS_FY_MIN, config.APPROVAL_FY_MAX).all():
        raise ValueError("Development loader returned rows outside the analysis window")
    n_analysis = len(df)
    analysis_signature = hashlib.sha256(
        pd.util.hash_pandas_object(
            df[[config.ID_COLUMN, config.TARGET]], index=False
        ).to_numpy().tobytes()
    ).hexdigest()
    if set(df[config.TARGET].unique()) != {0, 1}:
        raise ValueError('Expected binary target with positive class 1')
    if smoke:
        # Execution check only; never presented as project evidence.
        df = df.sample(n=min(2000, len(df)), random_state=config.SEED).reset_index(drop=True)
    X, y = preprocessing.split_xy(df)
    # Preserve one validation partition across all algorithms and feature sets.
    folds = make_folds(y)
    assignment = np.empty(len(y), dtype=int)
    for fold, (_, validation) in enumerate(folds):
        assignment[validation] = fold

    schedule = list(candidates(jobs, smoke))
    # Record feature definitions, estimator defaults, versions, and source identity.
    metadata = dict(seed=config.SEED, n_folds=5, n_dev=len(df),
                    analysis_fy_min=config.ANALYSIS_FY_MIN, analysis_fy_max=config.APPROVAL_FY_MAX,
                    n_saved_development=manifest['stages']['6_split']['n_dev'],
                    n_analysis_development=n_analysis, analysis_rows_sha256=analysis_signature, positive_class='CHGOFF = 1',
                    positive_rate=float(y.mean()), prediction_mode="risk_ranking", classification_threshold=None, smoke=smoke,
                    primary_metric='average_precision', comparison='non-nested tuning CV; selection optimism applies',
                    dev_sha256=digest, python=platform.python_version(), sklearn=sklearn.__version__,
                    pandas=pd.__version__, numpy=np.__version__,
                    feature_sets={name: asdict(fs) for name, fs in feature_sets.FEATURE_SETS.items()},
                    candidates=[{'id': cid, 'feature_set': fs, 'algorithm': name,
                                 'parameters': pipe.named_steps['model'].get_params()} for cid, fs, name, pipe, _ in schedule],
                    source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path('src').glob('*.py'))})
    meta_path = output / 'run_metadata.json'
    if meta_path.exists() and json.loads(meta_path.read_text()) != metadata:
        raise ValueError('Output directory belongs to a different run; choose another directory')
    meta_path.write_text(json.dumps(metadata, indent=2))
    pd.DataFrame({'row_position': np.arange(len(y)), config.ID_COLUMN: df[config.ID_COLUMN], 'fold': assignment}).to_csv(output / 'cv_folds.csv', index=False)
    # Predict each training fold's class proportion without using any predictors.
    baseline = ('baseline', '-', 'prior', DummyClassifier(strategy='prior'), {})
    summaries, all_folds = [], []
    for cid, fs, name, pipe, params in [baseline] + schedule:
        # Checkpoint a candidate only after all five validation fits have completed.
        checkpoint = output / f'{cid}.json'
        if checkpoint.exists():
            records = json.loads(checkpoint.read_text())
            print(f'Resumed {cid}', flush=True)
        else:
            print(f'Evaluating {cid}: {params}', flush=True)
            records = evaluate_pipeline(pipe, X, y, folds)
            checkpoint.write_text(json.dumps(records, indent=2))
        row = dict(candidate=cid, feature_set=fs, algorithm=name, parameters=json.dumps(params, sort_keys=True))
        # Fold SD describes variation across splits; it is not a confidence interval.
        for metric in METRICS:
            values = [r[metric] for r in records]
            row[metric + '_mean'] = float(np.mean(values))
            row[metric + '_sd'] = float(np.std(values, ddof=1))
        summaries.append(row)
        all_folds.extend([dict(candidate=cid, **r) for r in records])
        pd.DataFrame(summaries).to_csv(output / 'all_candidates.csv', index=False)
        pd.DataFrame(all_folds).to_csv(output / 'fold_scores.csv', index=False)
    results = pd.DataFrame(summaries)
    # Select by mean AP; break exact ties by candidate identifier.
    ranked = results[results.algorithm != 'prior'].sort_values(['average_precision_mean', 'candidate'], ascending=[False, True], kind='stable')
    # Keep the baseline and the best setting for each of the six combinations.
    comparison = pd.concat([results[results.algorithm == 'prior'], ranked.groupby(['feature_set', 'algorithm'], sort=False).head(1)])
    comparison.to_csv(output / 'comparison.csv', index=False)
    # Refit only the winning pipeline on all development rows for later use.
    winner = ranked.iloc[0]
    chosen = next(pipe for cid, _, _, pipe, _ in schedule if cid == winner.candidate)
    print(f'Refitting selected {winner.candidate} on {len(y)} development rows', flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        chosen.fit(X, y)
    joblib.dump(chosen, output / 'final_pipeline.joblib', compress=3)
    # Confirm serialization preserves predictions on a few development rows.
    restored = joblib.load(output / 'final_pipeline.joblib')
    np.testing.assert_allclose(chosen.predict_proba(X.iloc[:100]), restored.predict_proba(X.iloc[:100]))
    (output / 'selected_model.json').write_text(json.dumps(dict(candidate=winner.candidate, feature_set=winner.feature_set,
        algorithm=winner.algorithm, parameters=json.loads(winner.parameters),
        prediction_mode="risk_ranking", classification_threshold=None,
        analysis_fy_min=config.ANALYSIS_FY_MIN, analysis_fy_max=config.APPROVAL_FY_MAX,
        n_development=len(y), analysis_rows_sha256=analysis_signature,
        mean_validation_average_precision=winner.average_precision_mean, smoke=smoke), indent=2))
    print(comparison.to_string(index=False), flush=True)


# Fixed output locations preserve the original and follow-up search audit trail.
INITIAL_RESULTS_DIR = config.PROJECT_ROOT / "results" / "q6_2001_2010"
FOLLOWUP_RESULTS_DIR = config.PROJECT_ROOT / "results" / "q6_forest_improvement"
FINAL_RESULTS_DIR = config.PROJECT_ROOT / "results" / "q6_final"

# Six targeted variants retain the original candidate budgets and settings.
FOREST_VARIANTS = {
    "leaf10_sqrt": {"min_samples_leaf": 10},
    "leaf20_sqrt": {"min_samples_leaf": 20},
    "leaf5_quarter": {"max_features": 0.25},
    "leaf10_quarter": {"min_samples_leaf": 10, "max_features": 0.25},
    "leaf5_balanced": {"class_weight": "balanced"},
    "leaf10_balanced_subsample": {
        "min_samples_leaf": 10, "class_weight": "balanced_subsample"
    },
}


def predict_risk(X: pd.DataFrame, pipeline) -> pd.DataFrame:
    """Return charge-off scores for ranking eligible loans, without review flags.

    Rows must already satisfy the saved analysis-population rule. The fitted
    pipeline applies cleaning, imputation, and encoding without relearning them.
    Review capacity and error costs determine any later operating policy.
    """
    classes = np.asarray(pipeline.classes_)
    positive = np.flatnonzero(classes == 1)
    if len(positive) != 1:
        raise ValueError("Expected charge-off class 1 in the fitted pipeline")
    scores = pipeline.predict_proba(X)[:, positive[0]]
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Invalid predicted probabilities")
    return pd.DataFrame({"charge_off_probability": scores}, index=X.index)


def summarize_candidate(name, records, parameters):
    """Summarize fold ranking and probability metrics for one candidate."""
    row = {"candidate": name, "parameters": json.dumps(parameters, sort_keys=True)}
    for metric in METRICS:
        values = [record[metric] for record in records]
        row[metric + "_mean"] = float(np.mean(values))
        row[metric + "_sd"] = float(np.std(values, ddof=1))
    return row


def ensure_reference_predictions(template, X, y, folds, loan_ids):
    """Load or generate the initial winner's development-only OOF predictions.

    Clone the
    full pipeline for each training fold, predict its validation rows, and save
    the reference probabilities locally for the follow-up comparison.
    """
    path = INITIAL_RESULTS_DIR / "development_oof_predictions.parquet"
    if path.exists():
        reference = pd.read_parquet(path)
    else:
        probabilities = np.full(len(y), np.nan)
        assignment = np.empty(len(y), dtype=int)
        for fold, (train, validation) in enumerate(folds):
            print(f"Reference OOF predictions: fold {fold + 1}/5", flush=True)
            fitted = clone(template).fit(X.iloc[train], y.iloc[train])
            np.testing.assert_array_equal(fitted.classes_, [0, 1])
            probabilities[validation] = fitted.predict_proba(X.iloc[validation])[:, 1]
            assignment[validation] = fold
        assert np.isfinite(probabilities).all()
        reference = pd.DataFrame({config.ID_COLUMN: np.asarray(loan_ids),
                                  "fold": assignment, "actual": np.asarray(y),
                                  "charge_off_probability": probabilities})
        reference.to_parquet(path, index=False)
    np.testing.assert_array_equal(reference[config.ID_COLUMN], loan_ids)
    np.testing.assert_array_equal(reference["actual"], y)
    for fold, (_, validation) in enumerate(folds):
        np.testing.assert_array_equal(reference.loc[validation, "fold"], fold)
    return reference


def run_followup() -> None:
    """Verify provenance, checkpoint fold predictions, and compare six variants."""
    original = json.loads((INITIAL_RESULTS_DIR / "run_metadata.json").read_text())
    selected = json.loads((INITIAL_RESULTS_DIR / "selected_model.json").read_text())
    df = prepare_data.load_development_data()
    X, y = preprocessing.split_xy(df)
    signature = hashlib.sha256(pd.util.hash_pandas_object(
        df[[config.ID_COLUMN, config.TARGET]], index=False
    ).to_numpy().tobytes()).hexdigest()
    assert signature == original["analysis_rows_sha256"]
    assert prepare_data.sha256_of(config.DEV_PATH) == original["dev_sha256"]
    assert not original["smoke"] and len(y) == original["n_dev"]
    folds = make_folds(y)
    assignment = pd.read_csv(INITIAL_RESULTS_DIR / "cv_folds.csv")
    np.testing.assert_array_equal(assignment[config.ID_COLUMN], df[config.ID_COLUMN])
    for fold, (_, validation) in enumerate(folds):
        np.testing.assert_array_equal(assignment.loc[validation, "fold"], fold)
    template = joblib.load(INITIAL_RESULTS_DIR / "final_pipeline.joblib")
    assert template.named_steps["model"].n_estimators == 100
    assert template.named_steps["model"].min_samples_leaf == 5
    assert template.named_steps["model"].max_features == "sqrt"
    metadata = {
        "analysis_rows_sha256": signature,
        "dev_sha256": original["dev_sha256"],
        "pipeline_sha256": hashlib.sha256((INITIAL_RESULTS_DIR / "final_pipeline.joblib").read_bytes()).hexdigest(),
        "primary_metric": "mean five-fold validation average precision",
        "secondary_metrics": ["roc_auc", "log_loss"],
        "seed": config.SEED, "variants": FOREST_VARIANTS,
        "reference_parameters": template.named_steps["model"].get_params(),
        "source_sha256": {str(p.relative_to(config.PROJECT_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted((config.PROJECT_ROOT / "src").glob("*.py"))},
        "caveat": "Additional search on existing development folds increases selection optimism",
    }
    FOLLOWUP_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = FOLLOWUP_RESULTS_DIR / "run_metadata.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != metadata:
        raise ValueError("Follow-up run_followup specification changed; preserve previous output before restarting")
    meta_path.write_text(json.dumps(metadata, indent=2))
    private = FOLLOWUP_RESULTS_DIR / "private"
    private.mkdir(exist_ok=True)
    reference = ensure_reference_predictions(template, X, y, folds, df[config.ID_COLUMN])
    np.testing.assert_array_equal(reference[config.ID_COLUMN], df[config.ID_COLUMN])
    np.testing.assert_array_equal(reference["actual"], y)
    records = json.loads((INITIAL_RESULTS_DIR / (selected["candidate"] + ".json")).read_text())
    rows = [summarize_candidate("current_reference", records,
                      template.named_steps["model"].get_params())]
    pd.DataFrame(rows).to_csv(FOLLOWUP_RESULTS_DIR / "comparison.csv", index=False)
    for name, overrides in FOREST_VARIANTS.items():
        model = clone(template)
        model.set_params(**{"model__" + key: value for key, value in overrides.items()})
        probabilities = np.full(len(y), np.nan)
        records = []
        for fold, (train, validation) in enumerate(folds):
            probability_path = private / f"{name}_fold{fold}.npy"
            score_path = FOLLOWUP_RESULTS_DIR / f"{name}_fold{fold}.json"
            if probability_path.exists() and score_path.exists():
                predicted = np.load(probability_path, allow_pickle=False)
                assert len(predicted) == len(validation)
                record = json.loads(score_path.read_text())
                print(f"Resumed {name}, fold {fold + 1}/5", flush=True)
            else:
                print(f"Fitting {name}, fold {fold + 1}/5: {overrides}", flush=True)
                start = time.perf_counter()
                fitted = clone(model).fit(X.iloc[train], y.iloc[train])
                np.testing.assert_array_equal(fitted.classes_, [0, 1])
                predicted = fitted.predict_proba(X.iloc[validation])[:, 1]
                record = {"fold": fold, "seconds": time.perf_counter() - start,
                          **score_predictions(y.iloc[validation], predicted)}
                np.save(probability_path, predicted, allow_pickle=False)
                score_path.write_text(json.dumps(record, indent=2))
            probabilities[validation] = predicted
            records.append(record)
        assert np.isfinite(probabilities).all()
        rows.append(summarize_candidate(name, records, model.named_steps["model"].get_params()))
        table = pd.DataFrame(rows)
        table.to_csv(FOLLOWUP_RESULTS_DIR / "comparison.csv", index=False)
        print(table[["candidate", "average_precision_mean", "roc_auc_mean", "log_loss_mean"]].tail(1).to_string(index=False), flush=True)
    ranked = pd.DataFrame(rows).sort_values(["average_precision_mean", "candidate"], ascending=[False, True])
    (FOLLOWUP_RESULTS_DIR / "completion.json").write_text(json.dumps({
        "complete": True, "additional_candidates": len(FOREST_VARIANTS), "additional_fits": 5 * len(FOREST_VARIANTS),
        "highest_ap_candidate": ranked.iloc[0]["candidate"], "final_model_changed": False,
        "prediction_mode": "risk_ranking",
    }, indent=2))
    print(ranked.to_string(index=False), flush=True)


def finalize_model(include_histogram: bool = False, include_histogram_tuning: bool = False) -> None:
    """Freeze the expanded-search winner, ranking policy, and reproducibility metadata."""
    if include_histogram_tuning:
        include_histogram = True
    tuning_dir = config.PROJECT_ROOT / "results" / "q6_hist_tuning"
    final_dir = (config.PROJECT_ROOT / "results" / "q6_hist_final") if include_histogram else FINAL_RESULTS_DIR
    if include_histogram_tuning:
        final_dir = config.PROJECT_ROOT / "results" / "q6_hist_tuned_final"
    boost_dir = config.PROJECT_ROOT / "results" / "q6_boosting"
    completion = json.loads((FOLLOWUP_RESULTS_DIR / "completion.json").read_text())
    assert completion["complete"] and completion["additional_candidates"] == 6
    initial = pd.read_csv(INITIAL_RESULTS_DIR / "all_candidates.csv")
    extra = pd.read_csv(FOLLOWUP_RESULTS_DIR / "comparison.csv")
    initial_models = initial[initial["algorithm"] != "prior"]
    # Compare identical mean-fold AP criteria across all 58 tested settings.
    extra_models = extra[extra["candidate"] != "current_reference"].copy()
    combined = pd.concat([initial_models, extra_models], ignore_index=True)
    if include_histogram:
        assert json.loads((boost_dir / "completion.json").read_text())["complete"]
        boost_results = pd.read_csv(boost_dir / "comparison.csv")
        boost_results = boost_results[boost_results["algorithm"] == "hist_gradient_boosting"]
        assert len(boost_results) == 4
        combined = pd.concat([combined, boost_results], ignore_index=True)
    if include_histogram_tuning:
        assert json.loads((tuning_dir / "completion.json").read_text())["complete"]
        tuning_results = pd.read_csv(tuning_dir / "comparison.csv")
        tuning_results = tuning_results[tuning_results["candidate"] != "frozen_histogram_reference"]
        assert len(tuning_results) == 8
        combined = pd.concat([combined, tuning_results], ignore_index=True)
    winner = combined.sort_values(
        ["average_precision_mean", "candidate"], ascending=[False, True], kind="stable"
    ).iloc[0]
    assert len(combined) == (70 if include_histogram_tuning else 62 if include_histogram else 58)
    assert winner["candidate"] == ("B_hist_regularized" if include_histogram_tuning else "B_boost_leaf63" if include_histogram else "leaf10_quarter")
    score_dir = tuning_dir if include_histogram_tuning else boost_dir if include_histogram else FOLLOWUP_RESULTS_DIR
    parameters = json.loads(winner["parameters"])
    original_meta = json.loads((INITIAL_RESULTS_DIR / "run_metadata.json").read_text())
    df = prepare_data.load_development_data()
    X, y = preprocessing.split_xy(df)
    signature = hashlib.sha256(pd.util.hash_pandas_object(
        df[[config.ID_COLUMN, config.TARGET]], index=False
    ).to_numpy().tobytes()).hexdigest()
    assert signature == original_meta["analysis_rows_sha256"]
    assert prepare_data.sha256_of(config.DEV_PATH) == original_meta["dev_sha256"]
    assert len(y) == original_meta["n_dev"] == 405870
    assignments = pd.read_csv(INITIAL_RESULTS_DIR / "cv_folds.csv")
    np.testing.assert_array_equal(assignments[config.ID_COLUMN], df[config.ID_COLUMN])
    probabilities = np.full(len(y), np.nan)
    selected_scores = []
    for fold, (_, validation) in enumerate(make_folds(y)):
        np.testing.assert_array_equal(assignments.loc[validation, "fold"], fold)
        predicted = np.load(score_dir / "private" / f"{winner['candidate']}_fold{fold}.npy", allow_pickle=False)
        probabilities[validation] = predicted
        scores = score_predictions(y.iloc[validation], predicted)
        record = json.loads((score_dir / f"{winner['candidate']}_fold{fold}.json").read_text())
        for metric, value in scores.items():
            assert np.isclose(value, record[metric])
        selected_scores.append({"candidate": winner["candidate"], "fold": fold, **scores})
    assert np.isclose(np.mean([s["average_precision"] for s in selected_scores]), winner["average_precision_mean"])
    final_dir.mkdir(exist_ok=True, parents=True)
    metadata = {
        **{key: original_meta[key] for key in ("seed", "n_folds", "dev_sha256", "feature_sets", "python", "sklearn", "pandas", "numpy")},
        "candidate": winner["candidate"], "n_dev": len(y),
        "analysis_fy_min": config.ANALYSIS_FY_MIN, "analysis_fy_max": config.APPROVAL_FY_MAX,
        "analysis_rows_sha256": signature, "primary_metric": "mean validation average precision",
        "initial_candidates": 52, "additional_candidates": len(combined) - 52, "total_candidates": len(combined),
        "model_validation_fits": 5 * len(combined), "baseline_validation_fits": 5,
        "estimator_parameters": parameters,
        "selection_caveat": "Adaptive non-nested development search may increase selection optimism",
        "prediction_mode": "risk_ranking", "classification_threshold": None,
        "source_sha256": {str(p.relative_to(config.PROJECT_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted((config.PROJECT_ROOT / "src").glob("*.py"))},
    }
    metadata_path = final_dir / "run_metadata.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
        raise ValueError("Finalization specification changed; preserve existing final artifacts first")
    metadata_path.write_text(json.dumps(metadata, indent=2))
    if include_histogram:
        pipeline = build_boosting_pipeline("B", parameters["max_leaf_nodes"], parameters["max_iter"])
        pipeline.set_params(**{"model__" + key: value for key, value in parameters.items()})
    else:
        template = joblib.load(INITIAL_RESULTS_DIR / "final_pipeline.joblib")
        pipeline = clone(template).set_params(**{"model__" + key: value for key, value in parameters.items()})
    artifact = final_dir / "final_pipeline.joblib"
    if not artifact.exists():
        print(f"Refitting {winner['candidate']} on {len(y):,} development rows", flush=True)
        with threadpool_limits(limits=2):
            pipeline.fit(X, y)
        temporary = final_dir / "final_pipeline.pending.joblib"
        joblib.dump(pipeline, temporary, compress=3)
        temporary.replace(artifact)
    else:
        print("Reusing completed final refit", flush=True)
        pipeline = joblib.load(artifact)
    assert pipeline.named_steps["model"].get_params() == parameters
    np.testing.assert_allclose(pipeline.predict_proba(X.iloc[:10]), joblib.load(artifact).predict_proba(X.iloc[:10]))
    pipeline_digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    policy = {
        "candidate": winner["candidate"], "prediction_mode": "risk_ranking",
        "positive_class": 1, "classification_threshold": None,
        "action": "Rank loans by descending charge-off score for underwriting review",
        "operating_policy": "Review volume requires bank capacity and error costs",
        "analysis_fy_min": config.ANALYSIS_FY_MIN, "analysis_fy_max": config.APPROVAL_FY_MAX,
        "analysis_rows_sha256": signature, "pipeline_sha256": pipeline_digest,
        "evaluation_caveat": metadata["selection_caveat"],
    }
    (final_dir / "prediction_policy.json").write_text(json.dumps(policy, indent=2))
    selection = {
        "candidate": winner["candidate"], "feature_set": "B", "algorithm": ("hist_gradient_boosting" if include_histogram else "forest"),
        "parameters": parameters,
        "selection_scope": "initial + forest follow-up + histogram comparison + histogram tuning" if include_histogram_tuning else "initial + forest follow-up + histogram comparison" if include_histogram else "initial + forest follow-up",
        "prediction_mode": "risk_ranking", "classification_threshold": None,
        "prediction_policy_file": "prediction_policy.json",
        "analysis_fy_min": config.ANALYSIS_FY_MIN, "analysis_fy_max": config.APPROVAL_FY_MAX,
        "n_development": len(y), "analysis_rows_sha256": signature,
        "mean_validation_average_precision": float(winner["average_precision_mean"]), "smoke": False,
    }
    (final_dir / "selected_model.json").write_text(json.dumps(selection, indent=2))
    predictions = pd.DataFrame({config.ID_COLUMN: df[config.ID_COLUMN], "fold": assignments["fold"],
                                "actual": y, "charge_off_probability": probabilities})
    predictions.to_parquet(final_dir / "development_oof_predictions.parquet", index=False)
    assignments.to_csv(final_dir / "cv_folds.csv", index=False)
    extra_models["feature_set"] = "B"
    extra_models["algorithm"] = "forest"
    all_results = pd.concat([initial, extra_models] + ([boost_results] if include_histogram else []) + ([tuning_results] if include_histogram_tuning else []), ignore_index=True)
    # Historical input tables may contain retired cutoff diagnostics.
    all_results = all_results.drop(columns=[c for c in all_results if
        c.startswith(("precision_05", "recall_05")) or "at_70_recall" in c], errors="ignore")
    all_results.to_csv(final_dir / "all_candidates.csv", index=False)
    best = all_results[all_results["algorithm"] != "prior"].sort_values(
        ["average_precision_mean", "candidate"], ascending=[False, True], kind="stable"
    ).groupby(["feature_set", "algorithm"], sort=False).head(1)
    pd.concat([initial[initial["algorithm"] == "prior"], best]).to_csv(final_dir / "comparison.csv", index=False)
    pd.DataFrame(selected_scores).to_csv(final_dir / "selected_fold_scores.csv", index=False)
    for filename, directory in (("initial_search_metadata.json", INITIAL_RESULTS_DIR), ("followup_search_metadata.json", FOLLOWUP_RESULTS_DIR)):
        (final_dir / filename).write_text((directory / "run_metadata.json").read_text())
    if include_histogram:
        (final_dir / "histogram_search_metadata.json").write_text((boost_dir / "run_metadata.json").read_text())
    if include_histogram_tuning:
        (final_dir / "histogram_tuning_metadata.json").write_text((tuning_dir / "run_metadata.json").read_text())
    (final_dir / "completion.json").write_text(json.dumps({"complete": True, "candidate": winner["candidate"], "pipeline_sha256": pipeline_digest}, indent=2))
    print(json.dumps(selection, indent=2), flush=True)


def build_boosting_pipeline(feature_set: str, max_leaf_nodes: int, max_iter: int = 200):
    """Reuse shared tree preprocessing with dense output for histogram boosting.

    Encoding/imputation still learn only inside each training fold. Disable
    estimator-internal early stopping to retain the fixed iteration budget;
    the shared validation fold is used for scoring only.
    """
    estimator = HistGradientBoostingClassifier(
        learning_rate=0.1, max_iter=max_iter, max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=50, l2_regularization=1.0, early_stopping=False,
        categorical_features=None, random_state=config.SEED,
    )
    pipeline = preprocessing.build_pipeline(feature_set, estimator, model_family="tree")
    pipeline.set_params(preprocess__sparse_threshold=0.0,
                        preprocess__cat__onehotencoder__sparse_output=False)
    return pipeline


def histogram_tuning_candidates():
    """Yield four predeclared follow-up settings for each unchanged feature set.

    Compare slower learning with more iterations, smaller leaves, stronger
    regularization with larger leaves, and a more regularized 31-leaf model.
    Existing 31/63-leaf results remain reference points, not new fits.
    """
    settings = {
        "slow": {"learning_rate": 0.05, "max_iter": 400,
                 "max_leaf_nodes": 63, "min_samples_leaf": 50, "l2_regularization": 1.0},
        "small_leaves": {"learning_rate": 0.1, "max_iter": 200,
                         "max_leaf_nodes": 63, "min_samples_leaf": 20, "l2_regularization": 1.0},
        "regularized": {"learning_rate": 0.1, "max_iter": 200,
                        "max_leaf_nodes": 63, "min_samples_leaf": 100, "l2_regularization": 10.0},
        "compact_regularized": {"learning_rate": 0.1, "max_iter": 200,
                                "max_leaf_nodes": 31, "min_samples_leaf": 50, "l2_regularization": 10.0},
    }
    for fs in ("B", "A"):
        for name, parameters in settings.items():
            pipeline = build_boosting_pipeline(fs, parameters["max_leaf_nodes"], parameters["max_iter"])
            pipeline.set_params(**{"model__" + key: value for key, value in parameters.items()})
            yield f"{fs}_hist_{name}", fs, pipeline


def run_boosting(tuning: bool = False) -> None:
    """Compare a bounded boosted-tree schedule against the frozen forest reference.

    Tuning: four predeclared histogram configurations per feature set.
    Default: two histogram-boosting leaf settings per feature set. Keep all
    development rows, seed, folds, features, and scoring conventions fixed.
    Checkpoint fold probabilities locally; do not replace the final artifact.
    """
    output = config.PROJECT_ROOT / "results" / ("q6_hist_tuning" if tuning else "q6_boosting")
    reference_dir = config.PROJECT_ROOT / "results" / "q6_hist_final" if tuning else FINAL_RESULTS_DIR
    metadata = json.loads((reference_dir / "run_metadata.json").read_text())
    selection = json.loads((reference_dir / "selected_model.json").read_text())
    df = prepare_data.load_development_data()
    X, y = preprocessing.split_xy(df)
    signature = hashlib.sha256(pd.util.hash_pandas_object(
        df[[config.ID_COLUMN, config.TARGET]], index=False
    ).to_numpy().tobytes()).hexdigest()
    assert signature == metadata["analysis_rows_sha256"]
    assert prepare_data.sha256_of(config.DEV_PATH) == metadata["dev_sha256"]
    folds = make_folds(y)
    assignments = pd.read_csv(reference_dir / "cv_folds.csv")
    np.testing.assert_array_equal(assignments[config.ID_COLUMN], df[config.ID_COLUMN])
    for fold, (_, validation) in enumerate(folds):
        np.testing.assert_array_equal(assignments.loc[validation, "fold"], fold)
    schedule = [(f"{fs}_boost_leaf{leaves}", fs, build_boosting_pipeline(fs, leaves))
                for fs in ("B", "A") for leaves in (31, 63)]
    if tuning:
        schedule = list(histogram_tuning_candidates())
    specification = {
        "analysis_rows_sha256": signature, "dev_sha256": metadata["dev_sha256"],
        "seed": config.SEED, "folds": 5, "threads": 2,
        "reference": selection["candidate"],
        "reference_pipeline_sha256": hashlib.sha256((reference_dir / "final_pipeline.joblib").read_bytes()).hexdigest(),
        "primary_metric": "mean validation average precision",
        "secondary_metrics": ["roc_auc", "log_loss"],
        "candidates": [{"candidate": name, "feature_set": fs, "parameters": pipe.named_steps["model"].get_params()}
                       for name, fs, pipe in schedule],
        "preprocessing": "shared tree cleaning/imputation/one-hot encoding; dense output only",
        "feature_definitions": {name: asdict(fs) for name, fs in feature_sets.FEATURE_SETS.items()},
        "package_versions": {"scikit-learn": sklearn.__version__,
                             "numpy": np.__version__, "pandas": pd.__version__},
        "source_sha256": {str(p.relative_to(config.PROJECT_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted((config.PROJECT_ROOT / "src").glob("*.py"))},
        "caveat": "Additional adaptive search on existing development folds increases selection optimism",
    }
    output.mkdir(parents=True, exist_ok=True)
    meta_path = output / "run_metadata.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != specification:
        raise ValueError("Boosting specification changed; preserve previous run before restarting")
    meta_path.write_text(json.dumps(specification, indent=2))
    private = output / "private"
    private.mkdir(exist_ok=True)
    reference = pd.read_parquet(reference_dir / "development_oof_predictions.parquet")
    np.testing.assert_array_equal(reference[config.ID_COLUMN], df[config.ID_COLUMN])
    np.testing.assert_array_equal(reference["actual"], y)
    records = pd.read_csv(reference_dir / "selected_fold_scores.csv").to_dict("records")
    rows = [{**summarize_candidate(("frozen_histogram_reference" if tuning else "frozen_forest_reference"), records, selection["parameters"]),
             "feature_set": "B", "algorithm": selection["algorithm"]}]
    pd.DataFrame(rows).to_csv(output / "comparison.csv", index=False)
    for name, fs, pipeline in schedule:
        probabilities = np.full(len(y), np.nan)
        records = []
        for fold, (train, validation) in enumerate(folds):
            score_path = output / f"{name}_fold{fold}.json"
            probability_path = private / f"{name}_fold{fold}.npy"
            if score_path.exists() and probability_path.exists():
                record = json.loads(score_path.read_text())
                predicted = np.load(probability_path, allow_pickle=False)
                print(f"Resumed {name}, fold {fold + 1}/5", flush=True)
            else:
                print(f"Fitting {name}, fold {fold + 1}/5", flush=True)
                start = time.perf_counter()
                with threadpool_limits(limits=2):
                    fitted = clone(pipeline).fit(X.iloc[train], y.iloc[train])
                    np.testing.assert_array_equal(fitted.classes_, [0, 1])
                    predicted = fitted.predict_proba(X.iloc[validation])[:, 1]
                record = {"candidate": name, "fold": fold,
                          "seconds": time.perf_counter() - start,
                          **score_predictions(y.iloc[validation], predicted)}
                np.save(probability_path, predicted, allow_pickle=False)
                score_path.write_text(json.dumps(record, indent=2))
            assert len(predicted) == len(validation)
            probabilities[validation] = predicted
            records.append(record)
        assert np.isfinite(probabilities).all()
        rows.append({**summarize_candidate(name, records,
                                          pipeline.named_steps["model"].get_params()),
                     "feature_set": fs, "algorithm": "hist_gradient_boosting"})
        pd.DataFrame(rows).to_csv(output / "comparison.csv", index=False)
        print(pd.DataFrame(rows)[["candidate", "average_precision_mean", "roc_auc_mean", "log_loss_mean"]].tail(1).to_string(index=False), flush=True)
    ranked = pd.DataFrame(rows).sort_values(["average_precision_mean", "candidate"], ascending=[False, True])
    (output / "completion.json").write_text(json.dumps({
        "complete": True, "additional_candidates": len(schedule), "additional_fits": 5 * len(schedule),
        "highest_ap_candidate": ranked.iloc[0]["candidate"],
        "final_model_changed": False, "prediction_mode": "risk_ranking",
    }, indent=2))
    print(ranked.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="search", choices=[
        "search", "followup", "finalize", "boost", "finalize-hist",
        "tune-hist", "finalize-hist-tuned",
    ])
    parser.add_argument("--output", default="results/q6_2001_2010")
    parser.add_argument("--jobs", type=int, default=2, help="Forest workers for initial search")
    parser.add_argument("--smoke", action="store_true", help="Initial-search execution check only")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.smoke and args.output == "results/q6_2001_2010":
        parser.error("Use a separate --output directory for smoke checks")
    if args.stage != "search" and (args.smoke or args.output != "results/q6_2001_2010"):
        parser.error("Custom outputs and smoke checks apply only to --stage search")
    stages = {
        "search": lambda: run(args.output, args.jobs, args.smoke),
        "followup": run_followup,
        "finalize": finalize_model,
        "boost": run_boosting,
        "finalize-hist": lambda: finalize_model(include_histogram=True),
        "tune-hist": lambda: run_boosting(tuning=True),
        "finalize-hist-tuned": lambda: finalize_model(include_histogram_tuning=True),
    }
    stages[args.stage]()
