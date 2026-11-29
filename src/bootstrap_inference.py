"""Development-only Feature Set B bootstrap intervals for Question 3(c).

Reuse the fixed inference formula from `prediction_inference`. Resample whole loans,
refit the same unpenalized logistic model, and compare percentile intervals with
the saved standard regression intervals. Draw counts are frequency weights, so
fitting them is equivalent to fitting physically duplicated bootstrap rows.

The Newton-Cholesky solver accelerates repeated fits without changing the
likelihood or coefficient interpretation. No model selection, prediction-model
refitting, or access to the other split occurs here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from src import config, prepare_data, prediction_inference
from src.prediction_inference import MAX_ITER, TOL, fit_logistic

OUTPUT_DIR = prediction_inference.FEATURE_B_OUTPUT_DIR / "bootstrap"
REFERENCE_PATH = prediction_inference.INFERENCE_OUTPUT_DIR / "inference_coefficients.csv"
REPLICATES = 1000
ALPHA = 0.05


def bootstrap_counts(n: int, seed: int, replicate: int) -> np.ndarray:
    """Draw n loans with replacement, using a reproducible stream per replicate.

    Frequency weights retain predictor-outcome pairs and allow checkpointed runs
    to resume without depending on how many earlier draws were already fitted.
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, replicate]))
    return np.bincount(rng.integers(0, n, size=n), minlength=n)


def compare_intervals(reference: pd.DataFrame, draws: np.ndarray) -> pd.DataFrame:
    """Compare pointwise percentile intervals with the saved 3(a) Wald intervals.

    Keep all coefficients, including the intercept. Odds-ratio intervals are
    exponentiated log-odds endpoints; they exclude one exactly when coefficient
    intervals exclude zero. These are not simultaneous or selection-adjusted CIs.
    """
    if draws.ndim != 2 or draws.shape[1] != len(reference) or not np.isfinite(draws).all():
        raise ValueError("Expected a finite bootstrap coefficient matrix matching the reference")
    low, high = np.quantile(draws, [ALPHA / 2, 1 - ALPHA / 2], axis=0, method="linear")
    out = reference[["term", "coefficient", "std_error", "ci_low", "ci_high"]].copy()
    out = out.rename(columns={"std_error": "standard_se", "ci_low": "standard_ci_low", "ci_high": "standard_ci_high"})
    out["bootstrap_mean"] = draws.mean(axis=0)
    out["bootstrap_se"] = draws.std(axis=0, ddof=1)
    out["bootstrap_ci_low"], out["bootstrap_ci_high"] = low, high
    out["standard_width"] = out.standard_ci_high - out.standard_ci_low
    out["bootstrap_width"] = high - low
    out["width_ratio_bootstrap_to_standard"] = out.bootstrap_width / out.standard_width
    out["standard_excludes_zero"] = (out.standard_ci_low > 0) | (out.standard_ci_high < 0)
    out["bootstrap_excludes_zero"] = (low > 0) | (high < 0)
    out["zero_exclusion_changed"] = out.standard_excludes_zero != out.bootstrap_excludes_zero
    out["odds_ratio_multiplier"] = reference.get("odds_ratio_multiplier", 1.0)
    out["odds_ratio"] = np.exp(out.coefficient * out.odds_ratio_multiplier)
    for kind in ("standard", "bootstrap"):
        for bound in ("low", "high"):
            out[f"{kind}_or_ci_{bound}"] = np.exp(out[f"{kind}_ci_{bound}"] * out.odds_ratio_multiplier)
    return out


def interval_stability(draws: np.ndarray, terms: list[str]) -> pd.DataFrame:
    """Show endpoint movement from the first half to all replicates.

    This is a Monte Carlo sensitivity diagnostic, not a new confidence interval
    or a test that bootstrap endpoints have stopped varying.
    """
    if len(draws) < 20:
        return pd.DataFrame()
    first = np.quantile(draws[:len(draws) // 2], [.025, .975], axis=0)
    full = np.quantile(draws, [.025, .975], axis=0)
    return pd.DataFrame({
        "term": terms, "first_half_low": first[0], "first_half_high": first[1],
        "full_low": full[0], "full_high": full[1],
        "max_endpoint_change_as_fraction_of_full_width": np.max(np.abs(first - full), axis=0) / (full[1] - full[0]),
    })


def run(output: Path = OUTPUT_DIR, replicates: int = REPLICATES, seed: int = config.SEED, threads: int = 2) -> None:
    """Checkpoint independent development bootstrap fits and save comparison tables."""
    if replicates < 20 or seed < 0 or threads < 1:
        raise ValueError("Use at least 20 replicates, a nonnegative seed, and positive threads")
    development = prepare_data.load_development_data()
    manifest = json.loads(config.MANIFEST_PATH.read_text())
    digest = prepare_data.sha256_of(config.DEV_PATH)
    if digest != manifest["output_sha256"][config.DEV_PATH.name]:
        raise ValueError("Development file differs from its saved split manifest")
    encoding = prediction_inference.InferenceEncoding.fit(development)
    design, outcome = encoding.design(development)
    terms = encoding.terms
    reference = pd.read_csv(REFERENCE_PATH)
    reference = reference.loc[reference["sample"] == "development"].set_index("term").loc[terms].reset_index()
    if not reference["converged"].all() or not (reference["n"] == len(outcome)).all():
        raise ValueError("Saved development inference reference is incompatible")

    source_paths = [Path(__file__).resolve(), config.PROJECT_ROOT / "src/prediction_inference.py",
                    config.PROJECT_ROOT / "src/preprocessing.py", config.PROJECT_ROOT / "src/feature_sets.py",
                    config.PROJECT_ROOT / "src/config.py"]
    specification = {
        **encoding.metadata(),
        "replicates": replicates, "seed": seed, "threads": threads, "n_development": len(outcome),
        "n_coefficients": len(terms), "alpha": ALPHA,
        "method": "Ordinary nonparametric pairs bootstrap of development loans; percentile intervals",
        "sampling": "n draws with replacement per replicate; independent SeedSequence([seed, replicate])",
        "frequency_weight_equivalence": "Integer draw counts equal duplicated-row fits",
        "solver": "newton-cholesky", "unpenalized": True, "tol": TOL, "max_iter": MAX_ITER,
        "resampled_encoding": "Keep development-fitted imputation, scales, grouping and contrasts fixed",
        "dev_sha256": digest, "reference_results_sha256": prepare_data.sha256_of(REFERENCE_PATH),
        "source_sha256": {str(p.relative_to(config.PROJECT_ROOT)): prepare_data.sha256_of(p) for p in source_paths},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "sklearn": sklearn.__version__},
        "limitations": "IID loans assumed; fixed specification; no cluster or post-selection adjustment",
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    metadata_path = output / "run_metadata.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != specification:
        raise ValueError("Bootstrap specification changed; preserve existing outputs before restarting")
    metadata_path.write_text(json.dumps(specification, indent=2) + "\n")
    checkpoints = output / "replicates"
    checkpoints.mkdir(exist_ok=True)
    started = time.perf_counter()
    with threadpool_limits(limits=threads):
        point_model, _ = fit_logistic(design, outcome)
        difference_se = np.abs(point_model.coef_.ravel() - reference.coefficient.to_numpy()) / reference.std_error.to_numpy()
        if difference_se.max() > 0.01:
            raise ValueError("Refit differs from saved coefficients by more than 0.01 standard errors")
        draws, diagnostics = [], []
        for replicate in range(replicates):
            path = checkpoints / f"replicate_{replicate:04d}.json"
            if path.exists():
                record = json.loads(path.read_text())
                if record["replicate"] != replicate or len(record["coefficients"]) != len(terms):
                    raise ValueError("Invalid bootstrap checkpoint")
            else:
                counts = bootstrap_counts(len(outcome), seed, replicate)
                start = time.perf_counter()
                fitted, gradient = fit_logistic(design, outcome, counts, start=point_model)
                record = {
                    "replicate": replicate, "coefficients": fitted.coef_.ravel().tolist(),
                    "iterations": int(fitted.n_iter_[0]), "max_abs_score": gradient,
                    "seconds": time.perf_counter() - start,
                }
                pending = path.with_suffix(".pending")
                pending.write_text(json.dumps(record) + "\n")
                pending.replace(path)
            draws.append(record["coefficients"])
            diagnostics.append({k: v for k, v in record.items() if k != "coefficients"})
            if (replicate + 1) % 100 == 0 or replicate == 0:
                print(f"Completed {replicate + 1}/{replicates} bootstrap fits ({time.perf_counter() - started:.1f}s)", flush=True)

    draws = np.asarray(draws)
    comparison = compare_intervals(reference, draws)
    comparison.to_csv(output / "coefficient_intervals.csv", index=False)
    comparison.loc[comparison.term.isin(prediction_inference.FOCUS_TERMS)].to_csv(output / "focus_intervals.csv", index=False)
    pd.DataFrame(draws, columns=terms).rename_axis("replicate").to_csv(output / "bootstrap_coefficients.csv")
    pd.DataFrame(diagnostics).to_csv(output / "fit_diagnostics.csv", index=False)
    stability = interval_stability(draws, terms)
    stability.to_csv(output / "interval_stability.csv", index=False)
    non_intercept = comparison[comparison.term != "const"]
    summary = {
        "complete": True, "replicates": replicates, "n_coefficients": len(terms),
        "successful_fits": len(draws), "failed_fits": 0,
        "point_refit_max_difference_in_standard_se": float(difference_se.max()),
        "standard_intervals_excluding_zero_nonintercept": int(non_intercept.standard_excludes_zero.sum()),
        "bootstrap_intervals_excluding_zero_nonintercept": int(non_intercept.bootstrap_excludes_zero.sum()),
        "zero_exclusion_changed_terms": non_intercept.loc[non_intercept.zero_exclusion_changed, "term"].tolist(),
        "width_ratio_min": float(comparison.width_ratio_bootstrap_to_standard.min()),
        "width_ratio_median": float(comparison.width_ratio_bootstrap_to_standard.median()),
        "width_ratio_max": float(comparison.width_ratio_bootstrap_to_standard.max()),
        "max_endpoint_change_first_half_to_full_as_fraction_of_width": float(stability.max_endpoint_change_as_fraction_of_full_width.max()),
        "elapsed_seconds": time.perf_counter() - started,
    }
    (output / "completion.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=REPLICATES)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    run(args.output, args.replicates, args.seed, args.threads)
