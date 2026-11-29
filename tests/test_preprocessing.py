"""Guards for leakage-free preprocessing and holdout isolation. Runs on synthetic rows; no data files needed."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.model_selection import train_test_split

from src import config, feature_sets, prediction_inference, prepare_data, preprocessing

ROOT = Path(__file__).resolve().parents[1]


def synthetic_rows(n=400, seed=0) -> pd.DataFrame:
    """Rows shaped like the processed development data, with realistic code noise."""
    rng = np.random.default_rng(seed)
    states = np.array(["CA", "TX", "NY", "OH", "WA"])
    gr = rng.integers(5_000, 500_000, n).astype(float)
    df = pd.DataFrame({
        config.ID_COLUMN: np.arange(n),
        "Name": [f"biz {i}" for i in range(n)],
        "City": "X", "State": rng.choice(states, n), "Zip": 10000,
        "Bank": rng.choice(["B1", "B2", "B3", "RARE"], n, p=[0.5, 0.3, 0.19, 0.01]),
        "BankState": rng.choice(states, n),
        "NAICS": rng.choice([0, 451120, 722410, 331000, 453000], n),
        "ApprovalFY": 2000,
        "Term": rng.choice([36, 84, 120, 240, 300], n),
        "NoEmp": rng.choice([1, 4, 10, 9999], n, p=[0.4, 0.4, 0.19, 0.01]),
        "NewExist": rng.choice([1.0, 2.0, 0.0, np.nan], n, p=[0.6, 0.3, 0.05, 0.05]),
        "CreateJob": rng.integers(0, 5, n), "RetainedJob": rng.integers(0, 5, n),
        "FranchiseCode": rng.choice([0, 1, 50000], n),
        "UrbanRural": rng.choice([0, 1, 2], n),
        "RevLineCr": rng.choice(["Y", "N", "0", "T", None], n),
        "LowDoc": rng.choice(["Y", "N", "C", None], n),
        "GrAppv": gr, "SBA_Appv": gr * rng.choice([0.5, 0.75, 0.85, 0.63], n),
        config.TARGET: rng.integers(0, 2, n),
    })
    return df


def test_feature_sets_exclude_forbidden_columns():
    for fs in feature_sets.FEATURE_SETS.values():
        assert not feature_sets.FORBIDDEN_AS_FEATURES & set(fs.columns)
        assert len(fs.columns) >= 8
    assert set(feature_sets.SET_A.columns) < set(feature_sets.SET_B.columns)


def test_clean_is_row_independent():
    df = synthetic_rows()
    whole = preprocessing.clean(df)
    parts = pd.concat([preprocessing.clean(df.iloc[:100]), preprocessing.clean(df.iloc[100:])])
    pd.testing.assert_frame_equal(whole, parts)


def test_clean_recodes_and_derives():
    out = preprocessing.clean(synthetic_rows())
    assert set(out["RevLineCr"].unique()) <= {"Y", "N", "unknown"}
    assert set(out["LowDoc"].unique()) <= {"Y", "N", "unknown"}
    assert set(out["NewExist"].unique()) <= {"existing", "new", "unknown"}
    assert out.loc[out["NAICS"] == 0, "naics_sector"].eq("unknown").all()
    assert out.loc[out["NAICS"] == 331000, "naics_sector"].eq("31").all()
    assert out.loc[out["NAICS"] == 453000, "naics_sector"].eq("44").all()
    assert out["NoEmp"].isna().sum() == (synthetic_rows()["NoEmp"] >= 9999).sum()
    assert ((out["sba_guarantee_ratio"] > 0) & (out["sba_guarantee_ratio"] <= 1)).all()
    on_level = out["sba_guarantee_ratio"].round(2).isin(preprocessing.GUARANTEE_LEVELS)
    assert out.loc[~on_level, "guarantee_band"].eq("other").all()
    assert out.loc[on_level, "guarantee_band"].isin([f"{v:.2f}" for v in preprocessing.GUARANTEE_LEVELS]).all()


@pytest.mark.parametrize("name", ["A", "B"])
@pytest.mark.parametrize("family", ["linear", "tree"])
def test_preprocessor_fits_on_train_and_handles_unseen_levels(name, family):
    df = preprocessing.clean(synthetic_rows())
    X, y = preprocessing.split_xy(df)
    X_tr, X_va = train_test_split(X, test_size=0.3, random_state=1)
    X_va = X_va.copy()
    X_va.iloc[0, X_va.columns.get_loc("State")] = "ZZ"      # level never seen in training
    pre = preprocessing.build_preprocessor(name, model_family=family)
    Xt_tr = pre.fit_transform(X_tr)
    Xt_va = pre.transform(X_va)
    assert Xt_tr.shape[1] == Xt_va.shape[1]
    assert Xt_va.shape[0] == len(X_va)
    assert not np.isnan(Xt_va.toarray() if hasattr(Xt_va, "toarray") else Xt_va).any()


def test_learned_statistics_come_from_training_fold_only():
    df = preprocessing.clean(synthetic_rows())
    X, _ = preprocessing.split_xy(df)
    X_tr, X_va = X.iloc[:250], X.iloc[250:]
    pre = preprocessing.build_preprocessor("B", model_family="tree").fit(X_tr)
    imputer = pre.named_transformers_["lognum"].named_steps["simpleimputer"]
    train_medians = X_tr[feature_sets.SET_B.log_numeric].median().to_numpy()
    full_medians = X[feature_sets.SET_B.log_numeric].median().to_numpy()
    np.testing.assert_allclose(imputer.statistics_, train_medians)
    assert not np.allclose(imputer.statistics_, full_medians)


def test_full_pipeline_runs_end_to_end_on_raw_rows():
    from sklearn.dummy import DummyClassifier
    df = synthetic_rows()
    X, y = preprocessing.split_xy(df)
    pipe = preprocessing.build_pipeline("B", DummyClassifier(strategy="prior"))
    pipe.fit(X.iloc[:300], y.iloc[:300])
    assert pipe.predict(X.iloc[300:]).shape == (100,)


def test_split_is_reproducible_and_disjoint():
    df = synthetic_rows(1000)
    dev1, hold1, c1 = prepare_data.split_dev_holdout(df)
    dev2, hold2, _ = prepare_data.split_dev_holdout(df)
    pd.testing.assert_frame_equal(dev1, dev2)
    pd.testing.assert_frame_equal(hold1, hold2)
    assert c1["n_dev"] + c1["n_holdout"] == 1000 and c1["n_holdout"] == 200
    assert not set(dev1[config.ID_COLUMN]) & set(hold1[config.ID_COLUMN])


def test_holdout_references_stay_out_of_part1_and_bootstrap_code():
    """Only the explicit Part 2 evaluation entry point may inspect the holdout.

    Keep the Part 1 and development-bootstrap restriction; prediction_inference.py
    now legitimately loads the saved test sample for Questions 2 and 3(b).
    """
    reader = re.compile(r"HOLDOUT_PATH|holdout\.parquet|holdout", re.IGNORECASE)
    allowed = {"config.py", "prepare_data.py", "prediction_inference.py"}
    files = [p for p in (ROOT / "src").glob("*.py") if p.name not in allowed]
    files += list((ROOT / "notebooks").glob("*.ipynb"))
    for path in files:
        text = path.read_text()
        if path.suffix == ".ipynb":
            cells = json.loads(text)["cells"]
            text = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
            text = "\n".join(line for line in text.splitlines() if "split_dev_holdout" not in line and "write_outputs" not in line and "del holdout" not in line)
        hits = [m.group(0) for m in reader.finditer(text)]
        assert not hits, f"{path.name} references holdout data: {hits}"
    prep = (ROOT / "src" / "prepare_data.py").read_text()
    assert "holdout.to_parquet(config.HOLDOUT_PATH" in prep
    assert not re.search(r"read_parquet\(\s*config\.HOLDOUT_PATH", prep)


@pytest.mark.skipif(not config.DEV_PATH.exists(), reason="processed development data not built")
def test_development_data_matches_manifest():
    dev = prepare_data.load_development_data(full_window=True)
    manifest = json.loads(config.MANIFEST_PATH.read_text())
    assert len(dev) == manifest["stages"]["6_split"]["n_dev"]
    assert not set(config.LEAKAGE_COLUMNS + config.TIME_COLUMNS) & set(dev.columns)
    assert set(dev[config.TARGET].unique()) <= {0, 1}


def test_inference_reuses_exact_development_fitted_set_b_encoding():
    development = synthetic_rows(800)
    evaluation = synthetic_rows(200, seed=1)
    evaluation[["GrAppv", "SBA_Appv"]] *= 100
    encoding = prediction_inference.InferenceEncoding.fit(development)

    direct = preprocessing.build_preprocessor("B", model_family="linear")
    development_x, _ = preprocessing.split_xy(development)
    evaluation_x, outcome = preprocessing.split_xy(evaluation)
    direct.fit(preprocessing.clean(development_x))
    names = direct.get_feature_names_out().tolist()
    references = prediction_inference.REFERENCE_LEVELS
    excluded = {f"{name}_{value}" for name, value in references.items()}
    assert set(references) == set(feature_sets.SET_B.categorical)
    assert excluded.issubset(names)
    keep = [i for i, name in enumerate(names) if name not in excluded]

    matrix, target = encoding.design(evaluation)
    expected = sparse.csr_matrix(direct.transform(preprocessing.clean(evaluation_x))[:, keep])
    assert sparse.isspmatrix_csr(matrix)
    assert encoding.terms == ["const", *(names[i] for i in keep)]
    np.testing.assert_array_equal(matrix[:, 0].toarray().ravel(), np.ones(len(evaluation)))
    np.testing.assert_allclose(matrix[:, 1:].toarray(), expected.toarray())
    np.testing.assert_array_equal(target, outcome)
    log_scales = direct.named_transformers_["lognum"].named_steps["standardscaler"].scale_
    indices = [encoding.terms.index(name) for name in feature_sets.SET_B.log_numeric]
    np.testing.assert_allclose(encoding.odds_ratio_multipliers[indices], np.log(2) / log_scales)


def test_analysis_window_keeps_only_analysis_years():
    df = synthetic_rows()
    df["ApprovalFY"] = np.resize(np.arange(1995, 2011), len(df))
    out = prepare_data.apply_analysis_window(df)
    assert out["ApprovalFY"].min() >= config.ANALYSIS_FY_MIN
    assert len(out) == (df["ApprovalFY"] >= config.ANALYSIS_FY_MIN).sum()


@pytest.mark.skipif(not config.DEV_PATH.exists(), reason="processed development data not built")
def test_default_loader_applies_analysis_window():
    assert prepare_data.load_development_data()["ApprovalFY"].min() >= config.ANALYSIS_FY_MIN
