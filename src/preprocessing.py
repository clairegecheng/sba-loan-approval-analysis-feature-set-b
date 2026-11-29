"""Row-wise cleaning rules and scikit-learn pipeline constructors.

`clean` applies deterministic recodes that depend on no data statistic, so it is
safe anywhere. `build_preprocessor` returns an unfitted ColumnTransformer whose
imputers, encoders and scalers learn only from the rows it is fitted on; fit it
inside each training fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import feature_sets

UNKNOWN = "unknown"
NOEMP_SENTINEL = 9999

# Two-digit NAICS sectors that the U.S. Census Bureau publishes as merged ranges.
NAICS_SECTOR_MERGE = {"32": "31", "33": "31", "45": "44", "49": "48"}

# SBA-guaranteed shares that each cover at least 2% of analysis-window development loans; other shares form one level.
GUARANTEE_LEVELS = (0.50, 0.75, 0.85, 0.90, 1.00)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Recode raw codes into labelled categories and add approval-time derived features.

    Every rule is a function of the individual row only.
    """
    out = df.copy()

    for col in ("RevLineCr", "LowDoc"):
        out[col] = out[col].where(out[col].isin(["Y", "N"]), UNKNOWN)

    out["NewExist"] = out["NewExist"].map({1: "existing", 2: "new"}).fillna(UNKNOWN)
    out["UrbanRural"] = out["UrbanRural"].map({1: "urban", 2: "rural"}).fillna(UNKNOWN)

    sector = (out["NAICS"] // 10_000).astype(int).astype(str)
    sector = sector.replace(NAICS_SECTOR_MERGE)
    out["naics_sector"] = sector.where(out["NAICS"] > 0, UNKNOWN)

    out["is_franchise"] = (~out["FranchiseCode"].isin([0, 1])).astype(int)
    out["lender_in_state"] = (out["BankState"] == out["State"]).fillna(False).astype(int)
    out["sba_guarantee_ratio"] = out["SBA_Appv"] / out["GrAppv"]
    share = out["sba_guarantee_ratio"].round(2)
    out["guarantee_band"] = share.map(lambda v: f"{v:.2f}" if v in GUARANTEE_LEVELS else "other")

    out["NoEmp"] = out["NoEmp"].mask(out["NoEmp"] >= NOEMP_SENTINEL).astype(float)

    categorical = {c for fs in feature_sets.FEATURE_SETS.values() for c in fs.categorical}
    for col in categorical & set(out.columns):
        out[col] = out[col].astype(object).where(out[col].notna(), np.nan)
    return out


def build_preprocessor(
    feature_set: str | feature_sets.FeatureSet,
    model_family: str = "linear",
    min_frequency: float = 0.001,
) -> ColumnTransformer:
    """Unfitted ColumnTransformer for one feature set.

    model_family="linear": log1p heavy-tailed columns and standardize all numerics.
    model_family="tree": impute only; trees are invariant to monotone rescaling.
    Unseen categories at transform time fall into the encoder's infrequent bucket.
    """
    fs = feature_sets.get(feature_set) if isinstance(feature_set, str) else feature_set
    if model_family not in ("linear", "tree"):
        raise ValueError("model_family must be 'linear' or 'tree'")
    scale = model_family == "linear"

    numeric_steps = [SimpleImputer(strategy="median")] + ([StandardScaler()] if scale else [])
    log_steps = [SimpleImputer(strategy="median")]
    if scale:
        log_steps += [FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler()]

    transformers = [
        ("num", make_pipeline(*numeric_steps), fs.numeric),
        ("lognum", make_pipeline(*log_steps), fs.log_numeric),
        ("bin", SimpleImputer(strategy="constant", fill_value=0), fs.binary),
        ("cat", make_pipeline(
            SimpleImputer(strategy="constant", fill_value=UNKNOWN),
            OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency, sparse_output=True),
        ), fs.categorical),
    ]
    return ColumnTransformer([t for t in transformers if t[2]], remainder="drop", verbose_feature_names_out=False)


def build_pipeline(feature_set, estimator, model_family: str = "linear", **kwargs) -> Pipeline:
    """Raw development rows -> clean -> preprocess -> estimator, as one fit/predict object."""
    return Pipeline([
        ("clean", FunctionTransformer(clean)),
        ("preprocess", build_preprocessor(feature_set, model_family=model_family, **kwargs)),
        ("model", estimator),
    ])


def split_xy(df: pd.DataFrame):
    """Separate predictors from the target column without altering either."""
    from src import config
    return df.drop(columns=[config.TARGET]), df[config.TARGET]
