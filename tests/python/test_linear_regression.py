import numpy as np
import pytest
from sklearn import linear_model as sk

import kittenlearn as kl
from kittenlearn.datasets import make_regression
from kittenlearn.exceptions import NotFittedError, TaskMismatchError
from kittenlearn.linear_model import LinearRegression
from kittenlearn.preprocessing import StandardScaler


def standardised():
    return (
        make_regression(300, n_features=4, noise=0.5, seed=3)
        .split(seed=3)
        .preprocess(StandardScaler())
    )


def test_predictions_match_sklearn_on_standardised_data():
    ds = standardised()
    ours = LinearRegression().fit(ds)
    reference = sk.LinearRegression().fit(ds.train.X, ds.train.y)
    np.testing.assert_allclose(
        ours.predict(ds.test), reference.predict(ds.test.X), rtol=1e-2, atol=1e-2
    )


def test_coefficients_match_sklearn():
    ds = standardised()
    ours = LinearRegression().fit(ds)
    reference = sk.LinearRegression().fit(ds.train.X, ds.train.y)
    np.testing.assert_allclose(ours.coef_, reference.coef_, rtol=1e-2)
    assert ours.intercept_ == pytest.approx(reference.intercept_, rel=1e-2)


def test_predict_returns_one_value_per_row():
    ds = standardised()
    prediction = LinearRegression().fit(ds).predict(ds.val)
    assert prediction.shape == (len(ds.val),)
    assert prediction.dtype == np.float32


def test_same_data_gives_identical_weights():
    ds = standardised()
    np.testing.assert_array_equal(
        LinearRegression().fit(ds).coef_, LinearRegression().fit(ds).coef_
    )


def test_save_and_load_predicts_identically(tmp_path):
    ds = standardised()
    model = LinearRegression().fit(ds)
    model.save(tmp_path / "linear.kl")
    loaded = kl.load(tmp_path / "linear.kl")
    np.testing.assert_array_equal(loaded.predict(ds.test), model.predict(ds.test))


def test_features_in_very_different_units_are_all_used():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(200, 3)) * [1e5, 1.0, 1e-3] + [3e5, 0.0, 0.0]
    weights = [2e-5, -1.0, 500.0]
    y = X @ weights + rng.normal(scale=0.1, size=200)
    model = LinearRegression().fit(X, y)
    np.testing.assert_allclose(model.coef_, weights, rtol=0.05)


def test_collinear_columns_share_the_weight():
    column = np.random.default_rng(6).normal(size=(100, 1))
    model = LinearRegression().fit(np.hstack([column, column]), 4 * column[:, 0])
    np.testing.assert_allclose(model.coef_, [2, 2], rtol=1e-5)


def test_one_hot_columns_do_not_blow_up_the_weights():
    rng = np.random.default_rng(7)
    group = rng.integers(3, size=300)
    X = np.eye(3)[group]
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    model = LinearRegression().fit(X, group + rng.normal(scale=0.1, size=300))
    assert np.abs(model.coef_).max() < 2


def test_coef_before_fit_raises_not_fitted():
    with pytest.raises(NotFittedError):
        LinearRegression().coef_


def test_classification_dataset_is_refused():
    with pytest.raises(TaskMismatchError):
        LinearRegression().fit(kl.datasets.make_blobs(30, centers=2))
