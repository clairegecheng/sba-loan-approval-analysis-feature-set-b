"""Check correction values and the development-only hypothesis family."""
import numpy as np
import pandas as pd
import pytest

from src.multiple_testing import adjust_coefficients


def example_results():
    return pd.DataFrame({
        'term': ['const', 'a', 'b', 'c', 'd', 'a'],
        'sample': ['development'] * 5 + ['test'],
        'p_value': [0., .01, .03, .001, .2, 0.],
        'coefficient': [1., 2., 3., 4., 5., 100.],
    })


def test_adjustments_match_known_values_and_preserve_coefficient_order():
    result = adjust_coefficients(example_results())
    assert result.term.tolist() == ['a', 'b', 'c', 'd']
    assert result.coefficient.tolist() == [2., 3., 4., 5.]
    np.testing.assert_allclose(result.bonferroni_p_value, [.04, .12, .004, .8])
    np.testing.assert_allclose(result.bh_p_value, [.02, .04, .004, .2])
    assert result.reject_unadjusted.sum() == 3
    assert result.reject_bonferroni.sum() == 2
    assert result.reject_bh.sum() == 3


def test_other_sample_and_intercept_do_not_change_the_testing_family():
    source = example_results()
    result = adjust_coefficients(source)
    source.loc[source['sample'] == 'test', 'p_value'] = 1.
    source.loc[source['term'] == 'const', 'p_value'] = 1.
    pd.testing.assert_frame_equal(result, adjust_coefficients(source))


@pytest.mark.parametrize('invalid', [np.nan, -.01, 1.1])
def test_invalid_p_values_are_rejected(invalid):
    source = example_results()
    source.loc[1, 'p_value'] = invalid
    with pytest.raises(ValueError, match='finite p-values'):
        adjust_coefficients(source)


def test_duplicate_predictor_results_are_rejected():
    source = example_results()
    source.loc[2, 'term'] = 'a'
    with pytest.raises(ValueError, match='one development result'):
        adjust_coefficients(source)
