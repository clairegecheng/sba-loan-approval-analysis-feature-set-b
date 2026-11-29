"""Project 2 Parts 2 and 3(a)-(b): holdout prediction and fixed-spec inference.

The inference specification is intentionally declared as constants below. It was
chosen from Part 1 development-only findings before the holdout was examined.
Both samples use identical transformations, reference levels, and columns.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from src import config, evaluate, prepare_data, preprocessing


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PART1_DIR = PROJECT_ROOT / "results" / "q6_hist_tuned_final"
OUTPUT_DIR = PROJECT_ROOT / "results" / "project2_parts_2_3ab"
PIPELINE_PATH = OUTPUT_DIR / "final_pipeline_reconstructed.joblib"
ALPHA = 0.05

# Fixed before holdout access. The reference sector is retail trade (44-45).
# Sectors with fewer than 500 development observations were prospectively
# pooled to avoid unstable, near-empty indicator estimates.
COMMON_SECTORS = (
    "44", "11", "21", "23", "31", "42", "48", "51", "52",
    "53", "54", "56", "61", "62", "71", "72", "81",
)
CATEGORY_LEVELS = {
    "NewExist": ("existing", "new", "unknown"),
    "UrbanRural": ("urban", "rural", "unknown"),
    "guarantee_band": ("0.75", "0.50", "0.85", "0.90", "1.00", "other"),
    "RevLineCr": ("N", "Y", "unknown"),
    "LowDoc": ("N", "Y", "unknown"),
    "naics_sector_group": (*COMMON_SECTORS, "other"),
}
REFERENCE_LEVELS = {name: levels[0] for name, levels in CATEGORY_LEVELS.items()}
FOCUS_TERMS = (
    "log2_GrAppv", "log2_NoEmp_plus1", "lender_in_state", "is_franchise",
    "NewExist_new", "UrbanRural_rural", "guarantee_band_0.50",
    "guarantee_band_0.85", "guarantee_band_0.90", "guarantee_band_1.00",
    "RevLineCr_Y", "RevLineCr_unknown", "LowDoc_Y",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_samples() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load the frozen split and apply the same FY 2001-2010 rule to both sides."""
    manifest = json.loads(config.MANIFEST_PATH.read_text())
    if sha256(config.RAW_CSV) != manifest["raw_sha256"]:
        raise ValueError("Raw SBA file differs from the committed split manifest.")
    if sha256(config.SPLIT_IDS_PATH) != manifest["output_sha256"][config.SPLIT_IDS_PATH.name]:
        raise ValueError("Split assignments differ from the committed split manifest.")

    development = prepare_data.load_development_data()
    holdout = prepare_data.apply_analysis_window(pd.read_parquet(config.HOLDOUT_PATH))
    if len(development) != 405_870 or len(holdout) != 101_701:
        raise ValueError("Unexpected analysis-window sample sizes.")
    if set(development[config.ID_COLUMN]) & set(holdout[config.ID_COLUMN]):
        raise ValueError("Development and holdout loan IDs overlap.")
    metadata = {
        "seed": config.SEED,
        "analysis_fy": [config.ANALYSIS_FY_MIN, config.APPROVAL_FY_MAX],
        "development_rows": len(development),
        "holdout_rows": len(holdout),
        "development_charge_off_rate": float(development[config.TARGET].mean()),
        "holdout_charge_off_rate": float(holdout[config.TARGET].mean()),
        "raw_sha256": sha256(config.RAW_CSV),
        "split_ids_sha256": sha256(config.SPLIT_IDS_PATH),
    }
    return development, holdout, metadata


def fit_or_load_prediction_pipeline(development: pd.DataFrame, force_refit: bool = False):
    """Use a local saved Part 1 pipeline or deterministically reconstruct it.

    The Git repository intentionally ignores the fitted joblib binary. When it is
    absent, this uses the frozen selected-model JSON and Part 1 preprocessing to
    refit the same deterministic specification on all development observations.
    """
    original = PART1_DIR / "final_pipeline.joblib"
    if original.exists() and not force_refit:
        return joblib.load(original), "original_saved_pipeline", original
    if PIPELINE_PATH.exists() and not force_refit:
        return joblib.load(PIPELINE_PATH), "cached_deterministic_reconstruction", PIPELINE_PATH

    selection = json.loads((PART1_DIR / "selected_model.json").read_text())
    if selection["candidate"] != "B_hist_regularized":
        raise ValueError("Frozen Part 1 selection is not the expected model.")
    pipe = evaluate.build_boosting_pipeline(
        selection["feature_set"], selection["parameters"]["max_leaf_nodes"],
        selection["parameters"]["max_iter"],
    )
    tune = ("learning_rate", "min_samples_leaf", "l2_regularization")
    pipe.set_params(**{f"model__{name}": selection["parameters"][name] for name in tune})
    X_dev, y_dev = preprocessing.split_xy(development)
    with evaluate.threadpool_limits(limits=2):
        pipe.fit(X_dev, y_dev)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, PIPELINE_PATH)
    return pipe, "deterministic_reconstruction_from_frozen_spec", PIPELINE_PATH


def evaluate_holdout(development: pd.DataFrame, holdout: pd.DataFrame, force_refit: bool) -> dict:
    pipeline, source, path = fit_or_load_prediction_pipeline(development, force_refit=force_refit)
    X_test, y_test = preprocessing.split_xy(holdout)
    with evaluate.threadpool_limits(limits=2):
        probabilities = pipeline.predict_proba(X_test)[:, 1]
    test_metrics = evaluate.score_predictions(y_test, probabilities)
    comparison = pd.read_csv(PART1_DIR / "comparison.csv")
    selected = comparison.loc[comparison["candidate"] == "B_hist_regularized"].iloc[0]
    result = {
        "pipeline_source": source,
        "pipeline_path": str(path.relative_to(PROJECT_ROOT)),
        "n_holdout": len(y_test),
        "holdout_prevalence": float(y_test.mean()),
        "validation": {
            metric: {"mean": float(selected[f"{metric}_mean"]),
                     "fold_sd": float(selected[f"{metric}_sd"])}
            for metric in evaluate.METRICS
        },
        "holdout": {metric: float(test_metrics[metric]) for metric in evaluate.METRICS},
        "holdout_minus_validation": {
            metric: float(test_metrics[metric] - selected[f"{metric}_mean"])
            for metric in evaluate.METRICS
        },
    }
    return result


def inference_design(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Build the predeclared inference design matrix with fixed references."""
    clean = preprocessing.clean(frame)
    design = pd.DataFrame(index=clean.index)
    design["log2_GrAppv"] = np.log2(clean["GrAppv"].clip(lower=0) + 1)
    no_emp = clean["NoEmp"].fillna(clean["NoEmp"].median())
    design["log2_NoEmp_plus1"] = np.log2(no_emp.clip(lower=0) + 1)
    design["lender_in_state"] = clean["lender_in_state"].astype(float)
    design["is_franchise"] = clean["is_franchise"].astype(float)

    clean["naics_sector_group"] = clean["naics_sector"].where(
        clean["naics_sector"].isin(COMMON_SECTORS), "other"
    )
    for name, levels in CATEGORY_LEVELS.items():
        values = clean[name].fillna("unknown")
        if name == "naics_sector_group":
            values = values.where(values.isin(levels), "other")
        categorical = pd.Categorical(values, categories=levels)
        dummies = pd.get_dummies(categorical, prefix=name, dtype=float)
        dummies.index = design.index
        reference = f"{name}_{levels[0]}"
        design = pd.concat([design, dummies.drop(columns=reference)], axis=1)
    design.insert(0, "const", 1.0)
    return design.astype(float), frame[config.TARGET].astype(float)


def fit_inference(frame: pd.DataFrame, sample: str) -> pd.DataFrame:
    X, y = inference_design(frame)
    model = LogisticRegression(
        penalty=None, fit_intercept=False, solver="lbfgs", max_iter=1_000,
        tol=1e-10,
    ).fit(X, y)
    coefficients = model.coef_.ravel()
    probabilities = expit(X.to_numpy() @ coefficients)
    weights = probabilities * (1 - probabilities)
    information = X.to_numpy().T @ (X.to_numpy() * weights[:, None])
    std_errors = np.sqrt(np.diag(np.linalg.inv(information)))
    z_scores = coefficients / std_errors
    p_values = 2 * norm.sf(np.abs(z_scores))
    critical = norm.ppf(1 - ALPHA / 2)
    ci_low = coefficients - critical * std_errors
    ci_high = coefficients + critical * std_errors
    table = pd.DataFrame({
        "term": X.columns,
        "coefficient": coefficients,
        "std_error": std_errors,
        "p_value": p_values,
        "ci_low": ci_low,
        "ci_high": ci_high,
    })
    table["odds_ratio"] = np.exp(table["coefficient"])
    table["or_ci_low"] = np.exp(table["ci_low"])
    table["or_ci_high"] = np.exp(table["ci_high"])
    table["significant_0_05"] = table["p_value"] < ALPHA
    table["sample"] = sample
    table["n"] = len(y)
    table["converged"] = bool(model.n_iter_[0] < model.max_iter)
    return table


def compare_inference(
    dev: pd.DataFrame, holdout: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dev_table = fit_inference(dev, "development")
    test_table = fit_inference(holdout, "holdout")
    all_coefficients = pd.concat([dev_table, test_table], ignore_index=True)
    cols = ["term", "coefficient", "std_error", "p_value", "ci_low", "ci_high",
            "odds_ratio", "or_ci_low", "or_ci_high", "significant_0_05"]
    comparison = dev_table[cols].merge(test_table[cols], on="term", suffixes=("_dev", "_holdout"))
    comparison["coefficient_change_holdout_minus_dev"] = (
        comparison["coefficient_holdout"] - comparison["coefficient_dev"]
    )
    comparison["significance_changed"] = (
        comparison["significant_0_05_dev"] != comparison["significant_0_05_holdout"]
    )
    comparison["ci_overlap"] = (
        comparison[["ci_high_dev", "ci_high_holdout"]].min(axis=1)
        >= comparison[["ci_low_dev", "ci_low_holdout"]].max(axis=1)
    )
    comparison["z_difference_independent_samples"] = (
        comparison["coefficient_holdout"] - comparison["coefficient_dev"]
    ) / np.sqrt(comparison["std_error_dev"] ** 2 + comparison["std_error_holdout"] ** 2)
    comparison["p_difference_independent_samples"] = 2 * norm.sf(
        comparison["z_difference_independent_samples"].abs()
    )
    focus = comparison.loc[comparison["term"].isin(FOCUS_TERMS)].copy()
    return all_coefficients, comparison, focus


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-refit-pipeline", action="store_true")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    development, holdout, metadata = load_samples()
    prediction = evaluate_holdout(development, holdout, args.force_refit_pipeline)
    coefficients, comparison, focus = compare_inference(development, holdout)
    coefficients.to_csv(OUTPUT_DIR / "inference_coefficients.csv", index=False)
    comparison.to_csv(OUTPUT_DIR / "inference_full_comparison.csv", index=False)
    focus.to_csv(OUTPUT_DIR / "inference_focus_comparison.csv", index=False)
    (OUTPUT_DIR / "holdout_metrics.json").write_text(json.dumps(prediction, indent=2))
    metadata.update({
        "alpha": ALPHA,
        "inference_model": "unpenalized logistic regression",
        "inference_specification_fixed_before_holdout": True,
        "reference_levels": REFERENCE_LEVELS,
        "common_sectors": list(COMMON_SECTORS),
        "pipeline_source": prediction["pipeline_source"],
    })
    (OUTPUT_DIR / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(prediction, indent=2))
    print("\nFocus inference comparison:\n")
    print(focus.to_string(index=False))


if __name__ == "__main__":
    main()
