"""Build the analysis sample and the fixed development/holdout split.

Each stage is a pure function returning the transformed frame and a dict of
counts, so a notebook can run and inspect the stages one at a time. The
holdout frame is written to disk and must not be inspected afterwards.
"""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import date

import numpy as np
import pandas as pd
import sklearn

from src import config


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def load_raw(path=config.RAW_CSV) -> pd.DataFrame:
    """Read the raw CSV with every column as pandas infers it; verify the schema."""
    df = pd.read_csv(path, low_memory=False)
    missing = set(config.EXPECTED_RAW_COLUMNS) - set(df.columns)
    extra = set(df.columns) - set(config.EXPECTED_RAW_COLUMNS)
    if missing or extra:
        raise ValueError(f"Unexpected schema. missing={sorted(missing)} extra={sorted(extra)}")
    return df


def parse_types(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Convert currency strings to floats and ApprovalFY to an integer year."""
    out = df.copy()
    for col in config.CURRENCY_COLUMNS:
        out[col] = out[col].str.replace(r"[\$,\s]", "", regex=True).astype(float)
    fy_raw = out["ApprovalFY"].astype(str)
    out["ApprovalFY"] = pd.to_numeric(fy_raw.str.extract(r"(\d{4})")[0], errors="raise").astype(int)
    counts = {
        "rows": len(out),
        "approval_fy_values_with_nonnumeric_suffix": int((~fy_raw.str.fullmatch(r"\d{4}")).sum()),
    }
    return out, counts


def standardize_outcome(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Map MIS_Status to a 0/1 `default` column and drop rows without a recorded outcome."""
    status = df[config.RAW_TARGET].str.replace(" ", "", regex=False).str.upper()
    label_counts = status.fillna("<missing>").value_counts().to_dict()
    unexpected = set(status.dropna().unique()) - set(config.TARGET_MAP)
    if unexpected:
        raise ValueError(f"Unexpected MIS_Status labels: {sorted(unexpected)}")
    keep = status.notna()
    out = df.loc[keep].copy()
    out[config.TARGET] = status[keep].map(config.TARGET_MAP).astype(int)
    out = out.drop(columns=[config.RAW_TARGET])
    counts = {
        "raw_label_counts": label_counts,
        "rows_before": len(df),
        "rows_dropped_missing_outcome": int((~keep).sum()),
        "rows_after": len(out),
        "default_rate": round(float(out[config.TARGET].mean()), 4),
    }
    return out, counts


def apply_sample_window(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep loans approved within the configured fiscal-year window."""
    fy = df["ApprovalFY"]
    keep = fy.between(config.APPROVAL_FY_MIN, config.APPROVAL_FY_MAX)
    out = df.loc[keep].copy()
    counts = {
        "window": [config.APPROVAL_FY_MIN, config.APPROVAL_FY_MAX],
        "rows_before": len(df),
        "rows_dropped_before_window": int((fy < config.APPROVAL_FY_MIN).sum()),
        "rows_dropped_after_window": int((fy > config.APPROVAL_FY_MAX).sum()),
        "rows_after": len(out),
        "default_rate": round(float(out[config.TARGET].mean()), 4),
    }
    return out, counts


def check_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove exact duplicate rows and repeated loan IDs; report near-duplicates that are kept.

    Rows identical on every field except the loan ID are distinct SBA loan
    numbers for the same borrower and are retained as separate observations.
    """
    n_exact = int(df.duplicated().sum())
    out = df.drop_duplicates()
    n_dup_id = int(out[config.ID_COLUMN].duplicated().sum())
    out = out.drop_duplicates(subset=[config.ID_COLUMN], keep="first")
    non_id = [c for c in out.columns if c != config.ID_COLUMN]
    near_mask = out.duplicated(subset=non_id, keep=False)
    counts = {
        "rows_before": len(df),
        "exact_duplicate_rows_removed": n_exact,
        "repeated_loan_ids_removed": n_dup_id,
        "near_duplicate_rows_kept": int(near_mask.sum()),
        "near_duplicate_groups_kept": int(out.loc[near_mask].groupby(non_id, dropna=False).ngroups),
        "rows_after": len(out),
    }
    return out, counts


def drop_excluded_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove post-approval (leakage) fields and the prohibited time column."""
    out = df.drop(columns=config.LEAKAGE_COLUMNS + config.TIME_COLUMNS)
    counts = {
        "leakage_columns_dropped": config.LEAKAGE_COLUMNS,
        "time_columns_dropped": config.TIME_COLUMNS,
        "columns_remaining": list(out.columns),
    }
    return out, counts


def split_dev_holdout(df: pd.DataFrame, seed: int = config.SEED, holdout_fraction: float = config.HOLDOUT_FRACTION):
    """Simple random split into development and holdout frames.

    Returns (dev, holdout, counts). Callers write `holdout` to disk immediately
    and never display or summarize it.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(df))
    n_holdout = int(round(holdout_fraction * len(df)))
    holdout_pos, dev_pos = perm[:n_holdout], perm[n_holdout:]
    dev = df.iloc[np.sort(dev_pos)].reset_index(drop=True)
    holdout = df.iloc[np.sort(holdout_pos)].reset_index(drop=True)
    counts = {
        "seed": seed,
        "holdout_fraction": holdout_fraction,
        "n_total": len(df),
        "n_dev": len(dev),
        "n_holdout": len(holdout),
    }
    return dev, holdout, counts


def write_outputs(dev: pd.DataFrame, holdout: pd.DataFrame, stage_counts: dict, raw_path=config.RAW_CSV) -> dict:
    """Persist dev, holdout, the ID-to-split assignment, and a manifest of counts and versions."""
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    dev.to_parquet(config.DEV_PATH, index=False)
    holdout.to_parquet(config.HOLDOUT_PATH, index=False)
    ids = pd.concat([
        pd.DataFrame({config.ID_COLUMN: dev[config.ID_COLUMN], "split": "dev"}),
        pd.DataFrame({config.ID_COLUMN: holdout[config.ID_COLUMN], "split": "holdout"}),
    ]).sort_values(config.ID_COLUMN)
    ids.to_csv(config.SPLIT_IDS_PATH, index=False)
    manifest = {
        "created": date.today().isoformat(),
        "raw_file": raw_path.name,
        "raw_sha256": sha256_of(raw_path),
        "output_sha256": {
            p.name: sha256_of(p) for p in (config.DEV_PATH, config.HOLDOUT_PATH, config.SPLIT_IDS_PATH)
        },
        "stages": stage_counts,
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }
    config.MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    return manifest


def run(raw_path=config.RAW_CSV) -> dict:
    """Execute every stage end to end and write the outputs."""
    stages = {}
    df = load_raw(raw_path)
    stages["0_raw"] = {"rows": len(df), "columns": len(df.columns)}
    df, stages["1_parse_types"] = parse_types(df)
    df, stages["2_outcome"] = standardize_outcome(df)
    df, stages["3_sample_window"] = apply_sample_window(df)
    df, stages["4_duplicates"] = check_duplicates(df)
    df, stages["5_excluded_columns"] = drop_excluded_columns(df)
    dev, holdout, stages["6_split"] = split_dev_holdout(df)
    return write_outputs(dev, holdout, stages, raw_path)


def verify_against_manifest(manifest_path=config.MANIFEST_PATH) -> dict:
    """Compare on-disk raw and processed files with the hashes recorded in the committed manifest."""
    manifest = json.loads(manifest_path.read_text())
    expected = {config.RAW_CSV.name: manifest["raw_sha256"], **manifest["output_sha256"]}
    paths = {p.name: p for p in (config.RAW_CSV, config.DEV_PATH, config.HOLDOUT_PATH, config.SPLIT_IDS_PATH)}
    return {name: sha256_of(paths[name]) == digest for name, digest in expected.items()}


def apply_analysis_window(df: pd.DataFrame) -> pd.DataFrame:
    """Keep loans approved in the analysis years; the same rule applies to development and holdout rows."""
    return df.loc[df["ApprovalFY"] >= config.ANALYSIS_FY_MIN].reset_index(drop=True)


def load_development_data(full_window: bool = False) -> pd.DataFrame:
    """Read the development set restricted to the analysis years. This is the only loader analysis code should use.

    full_window=True returns every development loan in the FY 1989–2010 split, for descriptive
    analysis of how recording practices changed across approval years.
    """
    dev = pd.read_parquet(config.DEV_PATH)
    return dev if full_window else apply_analysis_window(dev)


if __name__ == "__main__":
    manifest = run()
    print(json.dumps(manifest["stages"], indent=2))
