import warnings

import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn.datasets import make_moons, make_regression
from kittenlearn.exceptions import (
    DataError,
    RepeatedTestEvaluationWarning,
    ShapeError,
    TaskMismatchError,
)
from kittenlearn.linear_model import LinearRegression, LogisticRegression


class Fitted:
    """Stands for a model that was fitted before kitten-learn saw it."""

    def __init__(self, labels=(0, 1)):
        self.classes_ = np.array(labels)

    def predict(self, X):
        return self.classes_[(X[:, 0] > 0).astype(int)]


def moons():
    return make_moons(200, noise=0.2, seed=5).split(seed=5)


@pytest.mark.guard("G18")
def test_a_model_fitted_elsewhere_is_marked_as_unchecked():
    ds = moons()
    report = kl.compare([Fitted(), LogisticRegression().fit(ds)], ds.val)
    assert report.rows == ("Fitted", "LogisticRegression")
    assert report.notes == {"Fitted": "training rows not checked"}
    assert repr(report).endswith("\nFitted: training rows not checked")
    assert np.isnan(report["Fitted", "fit_seconds"])
    assert report["Fitted", "accuracy"] == np.mean(
        Fitted().predict(ds.val.X) == ds.val.y
    )


def test_it_predicts_the_labels_it_was_fitted_with():
    X = np.linspace(-1, 1, 40).reshape(-1, 1)
    ds = kl.Dataset(X, np.where(X[:, 0] > 0, "yes", "no")).split()
    report = kl.compare([Fitted(["no", "yes"])], ds.val)
    assert report["accuracy"] == 1


def test_classes_the_split_does_not_hold_are_refused():
    X = np.linspace(-1, 1, 40).reshape(-1, 1)
    ds = kl.Dataset(X, np.where(X[:, 0] > 0, "yes", "no")).split()
    with pytest.raises(DataError, match="original labels"):
        kl.compare([Fitted()], ds.val)


def test_a_fitted_regressor_is_scored_too():
    class Zero:
        def predict(self, X):
            return np.zeros(len(X))

    ds = make_regression(60, seed=5).split()
    report = kl.compare([Zero(), LinearRegression().fit(ds)], ds.val)
    assert report["Zero", "mse"] == pytest.approx(np.mean(ds.val.y**2))


def test_a_second_look_at_the_test_rows_warns_without_changing_the_model():
    ds = moons()
    model = Fitted()
    before = dict(vars(model))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kl.compare([model], ds.test)
    with pytest.warns(RepeatedTestEvaluationWarning, match="Fitted") as record:
        kl.compare([model], ds.test)
    assert record[0].filename == __file__
    assert vars(model).keys() == before.keys()


def test_a_different_number_of_columns_is_refused():
    model = Fitted()
    model.n_features_in_ = 3
    with pytest.raises(ShapeError):
        kl.compare([model], moons().val)


def test_a_model_of_the_wrong_kind_is_refused():
    class Regressor(Fitted):
        _estimator_type = "regressor"

    with pytest.raises(TaskMismatchError):
        kl.compare([Regressor()], moons().val)


def test_an_object_without_predict_is_refused():
    with pytest.raises(TypeError, match="predict"):
        kl.compare([object()], moons().val)


def test_a_whole_dataset_is_refused():
    with pytest.raises(DataError, match="one split"):
        kl.compare([Fitted()], moons())
