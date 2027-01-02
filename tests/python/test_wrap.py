import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn.datasets import make_moons, make_regression
from kittenlearn.exceptions import DataError, TaskMismatchError
from kittenlearn.linear_model import LogisticRegression
from kittenlearn.preprocessing import StandardScaler


class Recorder:
    """A model from nowhere: no tags, no get_params, only fit and predict."""

    def fit(self, X, y):
        self.X, self.y = X, y

    def predict(self, X):
        return np.zeros(len(X))


def moons():
    return make_moons(200, noise=0.2, seed=3).split(seed=3).preprocess(StandardScaler())


def test_fit_trains_a_copy_on_the_training_split_only():
    ds = moons()
    original = Recorder()
    model = kl.wrap(original).fit(ds)
    np.testing.assert_array_equal(model.estimator_.X, ds.train.X)
    np.testing.assert_array_equal(model.estimator_.y, ds.train.y_encoded)
    assert not hasattr(original, "X")
    assert model.fit_seconds_ > 0


def test_fit_keeps_the_preprocessing():
    ds = moons()
    assert kl.wrap(Recorder()).fit(ds).preprocessing_ == ds.preprocessing


def test_labels_reach_the_estimator_as_class_indices():
    X = np.arange(8.0).reshape(-1, 1)
    model = kl.wrap(Recorder()).fit(X, ["no", "yes"] * 4)
    assert model.estimator_.y.tolist() == [0, 1] * 4
    assert model.classes_.tolist() == ["no", "yes"]


def test_the_task_of_plain_arrays_is_inferred_as_by_dataset():
    X = np.arange(40.0).reshape(-1, 1)
    model = kl.wrap(Recorder()).fit(X, X[:, 0] / 2)
    assert not hasattr(model, "classes_")


def test_a_failed_fit_leaves_the_wrapper_unfitted():
    class Broken(Recorder):
        def fit(self, X, y):
            raise RuntimeError("no")

    model = kl.wrap(Broken())
    with pytest.raises(RuntimeError):
        model.fit(moons())
    assert not hasattr(model, "estimator_")
    assert not hasattr(model, "classes_")


def test_a_dataset_without_a_target_is_refused():
    with pytest.raises(TaskMismatchError, match="target"):
        kl.wrap(Recorder()).fit(kl.Dataset(np.ones((4, 2))))


def test_arrays_without_a_target_are_refused():
    with pytest.raises(DataError, match="needs y"):
        kl.wrap(Recorder()).fit(np.ones((4, 2)))


@pytest.mark.parametrize(
    "estimator, message",
    [
        (Recorder, "not the class"),
        (LogisticRegression(), "needs no wrap"),
        (object(), "fit and predict"),
    ],
)
def test_wrap_refuses_what_it_cannot_train(estimator, message):
    with pytest.raises(TypeError, match=message):
        kl.wrap(estimator)


def test_a_declared_kind_must_match_the_task():
    class Regressor(Recorder):
        _estimator_type = "regressor"

    with pytest.raises(TaskMismatchError):
        kl.wrap(Regressor()).fit(moons())
    assert kl.wrap(Regressor()).fit(make_regression(40, seed=3)).estimator_
