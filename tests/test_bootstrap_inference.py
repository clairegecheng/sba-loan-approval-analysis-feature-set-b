"""Check bootstrap resampling, imputation, and unpenalized refitting."""
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from src import bootstrap_inference as bootstrap


def test_frequency_weights_match_duplicated_row_logistic_fit():
    rng = np.random.default_rng(123)
    X = np.column_stack([np.ones(300), rng.normal(size=(300, 2))])
    y = rng.binomial(1, expit(X @ np.array([-.4, .5, -.3])))
    counts = bootstrap.bootstrap_counts(len(y), 226, 0)
    duplicated = np.repeat(np.arange(len(y)), counts)
    with threadpool_limits(limits=2):
        weighted, score = bootstrap.fit_logistic(X, y, counts)
        expanded, _ = bootstrap.fit_logistic(X[duplicated], y[duplicated])
    np.testing.assert_allclose(weighted.coef_, expanded.coef_, atol=1e-8)
    assert score < 1e-8


def test_bootstrap_draws_reproduce_independently_of_resume_order():
    first = bootstrap.bootstrap_counts(1000, 226, 7)
    bootstrap.bootstrap_counts(1000, 226, 2)
    np.testing.assert_array_equal(first, bootstrap.bootstrap_counts(1000, 226, 7))
    assert first.sum() == 1000 and (first == 0).any() and (first > 1).any()
    assert not np.array_equal(first, bootstrap.bootstrap_counts(1000, 226, 8))


def test_weighted_median_matches_bootstrap_rows_with_missing_values():
    values = np.array([1., np.nan, 3., 9., 20.])
    for counts in [np.array([1, 2, 2, 1, 0]), np.array([1, 1, 1, 1, 2])]:
        expected = np.nanmedian(np.repeat(values, counts))
        assert bootstrap.weighted_median(values, counts) == expected


def test_employee_imputation_is_relearned_without_mutating_original_design():
    employees = np.array([1., np.nan, 3., 9.])
    design = np.column_stack([np.ones(4), np.log2(np.nan_to_num(employees, nan=3.) + 1)])
    before = design.copy()
    counts = np.array([0, 1, 0, 3])
    resampled = bootstrap.resampled_design(design, employees, counts, 1)
    assert resampled[1, 1] == np.log2(10)
    np.testing.assert_array_equal(design, before)
    np.testing.assert_array_equal(resampled[:, 0], before[:, 0])


def test_intervals_keep_reference_coefficients_and_correct_odds_ratio_null():
    reference = pd.DataFrame({
        'term': ['const', 'x'], 'coefficient': [0., 1.],
        'std_error': [.1, .2], 'ci_low': [-.2, .6], 'ci_high': [.2, 1.4],
    })
    draws = np.column_stack([np.linspace(-.3, .3, 1000), np.linspace(.5, 1.5, 1000)])
    table = bootstrap.compare_intervals(reference, draws)
    np.testing.assert_array_equal(table.coefficient, reference.coefficient)
    assert table.bootstrap_excludes_zero.tolist() == [False, True]
    assert table.loc[0, 'bootstrap_or_ci_low'] < 1 < table.loc[0, 'bootstrap_or_ci_high']
    assert table.loc[1, 'bootstrap_or_ci_low'] > 1
