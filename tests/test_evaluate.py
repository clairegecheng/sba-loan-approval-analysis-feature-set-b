"""Check development CV, model artifacts, risk scores, and OOF reproduction."""
import joblib
import numpy as np
import pandas as pd
import pytest
from src.evaluate import predict_risk
from sklearn.dummy import DummyClassifier
from src import evaluate, preprocessing
from test_preprocessing import synthetic_rows


def test_folds_partition_and_reproduce():
    _, y = preprocessing.split_xy(synthetic_rows())
    a, b = evaluate.make_folds(y), evaluate.make_folds(y)
    seen = []
    for (tr, va), (tr2, va2) in zip(a, b):
        np.testing.assert_array_equal(tr, tr2)
        np.testing.assert_array_equal(va, va2)
        assert not set(tr) & set(va)
        assert set(y.iloc[va]) == {0, 1}
        seen.extend(va)
    assert sorted(seen) == list(range(len(y)))


def test_prior_metrics_and_pipeline_serialization(tmp_path):
    X, y = preprocessing.split_xy(synthetic_rows())
    pipe = preprocessing.build_pipeline('B', DummyClassifier(strategy='prior'))
    scores = evaluate.evaluate_pipeline(pipe, X, y, evaluate.make_folds(y))
    for record, (_, va) in zip(scores, evaluate.make_folds(y)):
        assert np.isclose(record['average_precision'], y.iloc[va].mean())
        assert record['roc_auc'] == 0.5
        assert record['log_loss'] > 0
    pipe.fit(X, y)
    path = tmp_path / 'pipeline.joblib'
    joblib.dump(pipe, path)
    np.testing.assert_allclose(pipe.predict_proba(X), joblib.load(path).predict_proba(X))


def test_search_scope_and_both_feature_sets():
    schedule = list(evaluate.candidates())
    assert len(schedule) == 52
    for fs in ['A', 'B']:
        assert sum(f == fs and name == 'logistic' for _, f, name, _, _ in schedule) == 6
        assert sum(f == fs and name == 'tree' for _, f, name, _, _ in schedule) == 12
        assert sum(f == fs and name == 'forest' for _, f, name, _, _ in schedule) == 8


def test_run_uses_development_loader_and_writes_complete_artifacts(tmp_path, monkeypatch):
    import json
    from src import config, prepare_data

    df = synthetic_rows(100)
    df["ApprovalFY"] = 2005
    calls = []

    def load_development():
        calls.append('development')
        return df.copy()

    monkeypatch.setattr(prepare_data, 'load_development_data', load_development)
    monkeypatch.setattr(prepare_data, 'sha256_of', lambda path: 'synthetic-digest')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'output_sha256': {config.DEV_PATH.name: 'synthetic-digest'}, 'stages': {'6_split': {'n_dev': 100}}}))
    monkeypatch.setattr(config, 'MANIFEST_PATH', manifest)
    output = tmp_path / 'results'
    evaluate.run(output, jobs=1, smoke=True)
    assert calls == ['development']
    comparison = __import__('pandas').read_csv(output / 'comparison.csv')
    assert len(comparison) == 7
    assert comparison.average_precision_mean.between(0, 1).all()
    chosen = json.loads((output / 'selected_model.json').read_text())
    assert chosen['mean_validation_average_precision'] == comparison.loc[
        comparison.algorithm != 'prior', 'average_precision_mean'].max()
    assert chosen['prediction_mode'] == 'risk_ranking'
    assert chosen['classification_threshold'] is None
    assert list(evaluate.METRICS) == ['average_precision', 'roc_auc', 'log_loss']
    assert (output / 'cv_folds.csv').exists()
    metadata = json.loads((output / 'run_metadata.json').read_text())
    assert metadata['analysis_fy_min'] == 2001
    assert metadata['n_analysis_development'] == 100
    assert metadata['n_saved_development'] == 100
    assert len(metadata['analysis_rows_sha256']) == 64
    restored = joblib.load(output / 'final_pipeline.joblib')
    X, _ = preprocessing.split_xy(df)
    assert restored.predict_proba(X).shape == (len(df), 2)


def test_reference_predictions_are_out_of_fold_and_reused(tmp_path, monkeypatch):
    import pandas as pd

    X = pd.DataFrame({'value': np.arange(100)})
    y = pd.Series(([0] * 7 + [1] * 3) * 10)
    ids = np.arange(100)
    folds = evaluate.make_folds(y)
    monkeypatch.setattr(evaluate, 'INITIAL_RESULTS_DIR', tmp_path)
    reference = evaluate.ensure_reference_predictions(
        DummyClassifier(strategy='prior'), X, y, folds, ids
    )
    for _, (train, validation) in enumerate(folds):
        np.testing.assert_allclose(
            reference.loc[validation, 'charge_off_probability'], y.iloc[train].mean()
        )
    reused = evaluate.ensure_reference_predictions(None, X, y, folds, ids)
    pd.testing.assert_frame_equal(reference, reused)


class ScoredPipeline:
    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        scores = X['score'].to_numpy()
        return np.column_stack([1 - scores, scores])


def test_risk_predictions_preserve_scores_and_index_without_flags():
    X = pd.DataFrame({'score': [0.2, 0.25, 0.3, 0.8]}, index=[10, 20, 30, 40])
    result = predict_risk(X, ScoredPipeline())
    assert list(result.columns) == ['charge_off_probability']
    assert result.index.equals(X.index)
    np.testing.assert_array_equal(result.charge_off_probability, X.score)


def test_risk_predictions_find_positive_class_when_classes_are_reversed():
    class ReversedPipeline:
        classes_ = np.array([1, 0])

        def predict_proba(self, X):
            return np.array([[0.8, 0.2], [0.1, 0.9]])

    X = pd.DataFrame({'value': [0, 1]})
    np.testing.assert_array_equal(predict_risk(X, ReversedPipeline()).charge_off_probability, [0.8, 0.1])


@pytest.mark.parametrize('scores', [[0.2, np.nan], [-0.1, 0.5], [0.1, 1.1]])
def test_invalid_risk_probabilities_are_rejected(scores):
    with pytest.raises(ValueError, match='Invalid predicted probabilities'):
        predict_risk(pd.DataFrame({'score': scores}), ScoredPipeline())


def test_candidate_summary_has_no_classification_policy():
    records = [{'average_precision': 0.5, 'roc_auc': 0.7, 'log_loss': 0.4},
               {'average_precision': 0.6, 'roc_auc': 0.8, 'log_loss': 0.5}]
    summary = evaluate.summarize_candidate('example', records, {'C': 1})
    assert np.isclose(summary['average_precision_mean'], 0.55)
    assert set(summary) == {'candidate', 'parameters'} | {
        metric + suffix for metric in evaluate.METRICS for suffix in ('_mean', '_sd')
    }


def test_boosting_pipeline_preserves_shared_features_and_accepts_dense_encoding():
    from threadpoolctl import threadpool_limits

    X, y = preprocessing.split_xy(synthetic_rows(200))
    pipeline = evaluate.build_boosting_pipeline('B', max_leaf_nodes=31, max_iter=2)
    with threadpool_limits(limits=2):
        pipeline.fit(X.iloc[:150], y.iloc[:150])
        probabilities = pipeline.predict_proba(X.iloc[150:])
    encoded = pipeline.named_steps['preprocess'].transform(preprocessing.clean(X.iloc[150:]))
    assert isinstance(encoded, np.ndarray)
    assert probabilities.shape == (50, 2)
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    assert pipeline.named_steps['model'].early_stopping is False


def test_histogram_followup_has_equal_predeclared_search_for_a_and_b():
    schedule = list(evaluate.histogram_tuning_candidates())
    assert len(schedule) == 8
    for fs in ('A', 'B'):
        models = [pipe.named_steps['model'] for _, name, pipe in schedule if name == fs]
        assert len(models) == 4
        assert sorted(model.max_iter for model in models) == [200, 200, 200, 400]
        assert all(model.early_stopping is False for model in models)
        assert {model.min_samples_leaf for model in models} == {20, 50, 100}
        assert {model.l2_regularization for model in models} == {1.0, 10.0}
