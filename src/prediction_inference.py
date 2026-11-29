"""Project 2 holdout prediction and full Feature Set B inference."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import LinAlgWarning, cho_factor, cho_solve
from scipy.stats import norm
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from src import config, evaluate, feature_sets, prepare_data, preprocessing


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PART1_DIR = PROJECT_ROOT / "results" / "q6_hist_tuned_final"
OUTPUT_DIR = PROJECT_ROOT / "results" / "project2_parts_2_3ab"
PIPELINE_PATH = OUTPUT_DIR / "final_pipeline_reconstructed.joblib"
FEATURE_B_OUTPUT_DIR = PROJECT_ROOT / "results" / "project2_feature_b"
INFERENCE_OUTPUT_DIR = FEATURE_B_OUTPUT_DIR / "inference"
ALPHA = 0.05
MAX_ITER = 100
TOL = 1e-10

# Re-express the Part 1 full one-hot design as an intercept plus contrasts.
REFERENCE_LEVELS = {
    "State": "CA",
    "naics_sector": "44",
    "NewExist": "existing",
    "UrbanRural": "urban",
    "guarantee_band": "0.75",
    "RevLineCr": "N",
    "LowDoc": "N",
    "BankState": "CA",
}
FOCUS_TERMS = (
    "GrAppv", "NoEmp", "CreateJob", "RetainedJob", "lender_in_state", "is_franchise",
    "NewExist_new", "UrbanRural_rural", "guarantee_band_0.50",
    "guarantee_band_0.85", "guarantee_band_0.90", "guarantee_band_1.00",
    "RevLineCr_Y", "RevLineCr_unknown", "LowDoc_Y",
)


@dataclass(frozen=True)
class InferenceEncoding:
    """The Part 1 linear Set B encoder fitted once on development loans."""

    preprocessor: ColumnTransformer
    keep_columns: list[int]
    terms: list[str]
    odds_ratio_multipliers: np.ndarray

    @classmethod
    def fit(cls, development: pd.DataFrame) -> InferenceEncoding:
        preprocessor = preprocessing.build_preprocessor("B", model_family="linear")
        predictors, _ = preprocessing.split_xy(development)
        preprocessor.fit(preprocessing.clean(predictors))
        names = preprocessor.get_feature_names_out().tolist()
        references = {f"{name}_{value}" for name, value in REFERENCE_LEVELS.items()}
        if not references.issubset(names):
            raise ValueError(f"Development encoding is missing reference levels: {sorted(references - set(names))}")
        keep = [i for i, name in enumerate(names) if name not in references]
        terms = ["const", *(names[i] for i in keep)]
        scales = preprocessor.named_transformers_["lognum"].named_steps["standardscaler"].scale_
        multipliers = dict(zip(feature_sets.SET_B.log_numeric, np.log(2) / scales, strict=True))
        return cls(preprocessor, keep, terms, np.array([multipliers.get(term, 1.0) for term in terms]))

    def design(self, frame: pd.DataFrame) -> tuple[sparse.csr_matrix, np.ndarray]:
        predictors, outcome = preprocessing.split_xy(frame)
        encoded = self.preprocessor.transform(preprocessing.clean(predictors))
        intercept = sparse.csr_matrix(np.ones((len(frame), 1)))
        matrix = sparse.hstack((intercept, encoded[:, self.keep_columns]), format="csr")
        return matrix, outcome.to_numpy()

    def metadata(self) -> dict:
        encoder = self.preprocessor.named_transformers_["cat"].named_steps["onehotencoder"]
        return {
            "feature_set": "B",
            "predictors": feature_sets.SET_B.columns,
            "preprocessing": "Part 1 linear Set B pipeline, fitted on development and frozen",
            "category_pooling_min_frequency": encoder.min_frequency,
            "infrequent_categories": {
                name: [] if levels is None else levels.tolist()
                for name, levels in zip(feature_sets.SET_B.categorical, encoder.infrequent_categories_, strict=True)
            },
            "reference_levels": REFERENCE_LEVELS,
            "terms": self.terms,
            "numeric_odds_ratios": "Doubling one plus the raw value, holding other predictors fixed",
        }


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


def fit_logistic(
    design: sparse.csr_matrix | np.ndarray,
    outcome: np.ndarray,
    counts: np.ndarray | None = None,
    start: LogisticRegression | None = None,
) -> tuple[LogisticRegression, float]:
    """Fit the unpenalized likelihood with a score check, including bootstrap weights."""
    model = deepcopy(start) if start is not None else LogisticRegression(
        C=np.inf, fit_intercept=False, solver="newton-cholesky", warm_start=True,
        max_iter=MAX_ITER, tol=TOL,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        warnings.simplefilter("error", LinAlgWarning)
        model.fit(design, outcome, sample_weight=counts)
    if model.n_iter_[0] >= MAX_ITER:
        raise RuntimeError("Logistic fit reached its iteration limit")
    np.testing.assert_array_equal(model.classes_, [0, 1])
    coefficients = model.coef_.ravel()
    if not np.isfinite(coefficients).all():
        raise RuntimeError("Logistic fit returned nonfinite coefficients")
    residual = expit(design @ coefficients) - outcome
    weights = np.ones(len(outcome)) if counts is None else counts
    gradient = design.T @ (weights * residual) / weights.sum()
    max_gradient = float(np.abs(gradient).max())
    if max_gradient > 1e-8:
        raise RuntimeError(f"Logistic score equation did not converge: {max_gradient}")
    return model, max_gradient


def fit_inference(frame: pd.DataFrame, sample: str, encoding: InferenceEncoding) -> pd.DataFrame:
    X, y = encoding.design(frame)
    with threadpool_limits(limits=2):
        model, _ = fit_logistic(X, y)
    coefficients = model.coef_.ravel()
    probabilities = expit(X @ coefficients)
    weights = probabilities * (1 - probabilities)
    information = (X.T @ X.multiply(weights[:, None])).toarray()
    covariance = cho_solve(cho_factor(information), np.eye(information.shape[0]))
    std_errors = np.sqrt(np.diag(covariance))
    z_scores = coefficients / std_errors
    p_values = 2 * norm.sf(np.abs(z_scores))
    critical = norm.ppf(1 - ALPHA / 2)
    ci_low = coefficients - critical * std_errors
    ci_high = coefficients + critical * std_errors
    table = pd.DataFrame({
        "term": encoding.terms,
        "coefficient": coefficients,
        "std_error": std_errors,
        "p_value": p_values,
        "ci_low": ci_low,
        "ci_high": ci_high,
    })
    table["odds_ratio_multiplier"] = encoding.odds_ratio_multipliers
    table["odds_ratio"] = np.exp(table["coefficient"] * table["odds_ratio_multiplier"])
    table["or_ci_low"] = np.exp(table["ci_low"] * table["odds_ratio_multiplier"])
    table["or_ci_high"] = np.exp(table["ci_high"] * table["odds_ratio_multiplier"])
    table["significant_0_05"] = table["p_value"] < ALPHA
    table["sample"] = sample
    table["n"] = len(y)
    table["converged"] = bool(model.n_iter_[0] < model.max_iter)
    return table


def compare_inference(
    dev: pd.DataFrame, holdout: pd.DataFrame, encoding: InferenceEncoding | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    encoding = InferenceEncoding.fit(dev) if encoding is None else encoding
    dev_table = fit_inference(dev, "development", encoding)
    test_table = fit_inference(holdout, "holdout", encoding)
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
    parser.add_argument("--inference-only", action="store_true", help="Run 3(a–b) without the Question 2 prediction")
    args = parser.parse_args()
    development, holdout, metadata = load_samples()
    if not args.inference_only:
        prediction = evaluate_holdout(development, holdout, args.force_refit_pipeline)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "holdout_metrics.json").write_text(json.dumps(prediction, indent=2))
        print(json.dumps(prediction, indent=2))

    encoding = InferenceEncoding.fit(development)
    coefficients, comparison, focus = compare_inference(development, holdout, encoding)
    INFERENCE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    coefficients.to_csv(INFERENCE_OUTPUT_DIR / "inference_coefficients.csv", index=False)
    comparison.to_csv(INFERENCE_OUTPUT_DIR / "inference_full_comparison.csv", index=False)
    focus.to_csv(INFERENCE_OUTPUT_DIR / "inference_focus_comparison.csv", index=False)
    metadata.update({
        **encoding.metadata(),
        "alpha": ALPHA,
        "inference_model": "unpenalized logistic regression",
        "n_predictor_coefficients": len(encoding.terms) - 1,
        "timing": "Exploratory rerun after this holdout was examined in earlier project analyses",
    })
    (INFERENCE_OUTPUT_DIR / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("\nFocus inference comparison:\n")
    print(focus.to_string(index=False))


if __name__ == "__main__":
    main()
