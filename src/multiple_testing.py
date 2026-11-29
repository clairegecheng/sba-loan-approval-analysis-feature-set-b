"""Development-data multiple-testing adjustments for Project 2, Question 3(d).

Reuse the saved two-sided regression p-values from 3(a), treating the predictor
coefficients as one family and excluding the intercept. Compare Bonferroni
family-wise error control with Benjamini-Hochberg false-discovery-rate control.
No regressions are refitted and no original inference results are overwritten.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import false_discovery_control

from src import config, prediction_inference, prepare_data

REFERENCE_PATH = prediction_inference.INFERENCE_OUTPUT_DIR / "inference_coefficients.csv"
OUTPUT_DIR = prediction_inference.FEATURE_B_OUTPUT_DIR / "multiple_testing"
ALPHA = 0.05


def adjust_coefficients(coefficients: pd.DataFrame, alpha: float = ALPHA) -> pd.DataFrame:
    """Correct one family of development predictor tests, leaving estimates intact.

    Bonferroni multiplies each p-value by the number of tests, capped at one.
    Benjamini-Hochberg uses the ordered p-values, then returns adjustments in
    the original coefficient order. Both decisions use adjusted p-value < alpha,
    matching the strict significance convention used in Question 3(a).
    """
    if not 0 < alpha < 1:
        raise ValueError("The significance level must lie between zero and one")
    table = coefficients.loc[
        (coefficients["sample"] == "development") & (coefficients["term"] != "const")
    ].copy().reset_index(drop=True)
    if table.empty or table["term"].duplicated().any():
        raise ValueError("Expected one development result per predictor coefficient")
    p_values = table["p_value"].to_numpy(dtype=float)
    if not np.isfinite(p_values).all() or ((p_values < 0) | (p_values > 1)).any():
        raise ValueError("Expected finite p-values between zero and one")
    table["bonferroni_p_value"] = np.minimum(len(table) * p_values, 1.0)
    table["bh_p_value"] = false_discovery_control(p_values, method="bh")
    table["reject_unadjusted"] = p_values < alpha
    table["reject_bonferroni"] = table["bonferroni_p_value"] < alpha
    table["reject_bh"] = table["bh_p_value"] < alpha
    table["bonferroni_significance_changed"] = table.reject_unadjusted != table.reject_bonferroni
    table["bh_significance_changed"] = table.reject_unadjusted != table.reject_bh
    return table


def run(output: Path = OUTPUT_DIR, alpha: float = ALPHA) -> None:
    """Save adjustments, decision changes, and provenance without loading loan rows."""
    reference = pd.read_csv(REFERENCE_PATH)
    adjusted = adjust_coefficients(reference, alpha)
    spec = json.loads(REFERENCE_PATH.with_name("run_metadata.json").read_text())
    expected = set(spec["terms"]) - {"const"}
    if spec["feature_set"] != "B" or set(adjusted["term"]) != expected or not adjusted["converged"].all():
        raise ValueError("Expected all converged Feature Set B development predictor estimates from 3(a)")
    changed = adjusted.loc[
        adjusted.bonferroni_significance_changed | adjusted.bh_significance_changed
    ]
    summary = {
        "complete": True, "alpha": alpha, "n_tests": len(adjusted),
        "family": "All non-intercept development-data coefficient tests from Question 3(a)",
        "bonferroni_raw_p_threshold": alpha / len(adjusted),
        "unadjusted_rejections": int(adjusted.reject_unadjusted.sum()),
        "bonferroni_rejections": int(adjusted.reject_bonferroni.sum()),
        "bh_rejections": int(adjusted.reject_bh.sum()),
        "no_longer_significant_bonferroni": adjusted.loc[
            adjusted.reject_unadjusted & ~adjusted.reject_bonferroni, "term"
        ].tolist(),
        "no_longer_significant_bh": adjusted.loc[
            adjusted.reject_unadjusted & ~adjusted.reject_bh, "term"
        ].tolist(),
        "caveat": "These adjustments do not correct earlier model selection or invalid individual p-values",
    }
    metadata = {
        "source_results": str(REFERENCE_PATH.relative_to(config.PROJECT_ROOT)),
        "source_results_sha256": prepare_data.sha256_of(REFERENCE_PATH),
        "code_sha256": prepare_data.sha256_of(Path(__file__)),
        "alpha": alpha, "intercept_excluded": True,
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    adjusted.to_csv(output / "adjusted_coefficients.csv", index=False)
    changed.to_csv(output / "changed_coefficients.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(changed[["term", "p_value", "bonferroni_p_value", "bh_p_value"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    run(args.output, args.alpha)
