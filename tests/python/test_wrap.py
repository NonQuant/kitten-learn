import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn.datasets import make_moons, make_regression
from kittenlearn.exceptions import (
    DataError,
    DataLeakageError,
    FeatureMismatchError,
    NotFittedError,
    RepeatedTestEvaluationWarning,
    ShapeError,
    TaskMismatchError,
)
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


class Threshold:
    """Predicts class 1 where the first column is positive."""

    def fit(self, X, y):
        pass

    def predict(self, X):
        return (X[:, 0] > 0).astype(int)


class Margins(Threshold):
    def decision_function(self, X):
        return X[:, 0]


def test_predict_returns_the_original_labels_from_raw_rows():
    X = np.array([[-1.0], [1.0]] * 4)
    model = kl.wrap(Threshold()).fit(X, ["no", "yes"] * 4)
    assert model.predict([[2.0], [-2.0]]).tolist() == ["yes", "no"]
    assert model.score(X, ["no", "yes"] * 4) == 1


def test_a_wrapped_model_reports_the_metrics_of_our_own():
    ds = moons()
    wrapped = kl.wrap(Margins()).fit(ds).evaluate(ds.val)
    own = LogisticRegression().fit(ds).evaluate(ds.val)
    assert wrapped.metrics == own.metrics
    assert wrapped.rows == ("Margins",)
    assert wrapped["roc_auc"] == kl.metrics.roc_auc_score(ds.val.y, ds.val.X[:, 0])


def test_roc_auc_is_nan_without_scores():
    ds = moons()
    assert np.isnan(kl.wrap(Threshold()).fit(ds).evaluate(ds.val)["roc_auc"])


def test_evaluating_on_the_training_rows_is_refused():
    ds = moons()
    with pytest.raises(DataLeakageError, match="Threshold"):
        kl.wrap(Threshold()).fit(ds).evaluate(ds.train)


def test_a_second_test_evaluation_warns():
    ds = moons()
    model = kl.wrap(Threshold()).fit(ds)
    model.evaluate(ds.test)
    with pytest.warns(RepeatedTestEvaluationWarning, match="Threshold"):
        model.evaluate(ds.test)


def test_predict_refuses_columns_in_another_order():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"a": [-1.0, 1.0] * 4, "b": [0.0, 1.0] * 4})
    model = kl.wrap(Threshold()).fit(frame, [0, 1] * 4)
    with pytest.raises(FeatureMismatchError):
        model.predict(frame[["b", "a"]])


@pytest.mark.parametrize(
    "output, error",
    [
        (lambda X: np.full(len(X), 2), DataError),
        (lambda X: np.full(len(X), 0.5), DataError),
        (lambda X: np.zeros((len(X), 2)), ShapeError),
    ],
)
def test_output_that_is_not_one_label_per_row_is_refused(output, error):
    class Broken(Threshold):
        def predict(self, X):
            return output(X)

    ds = moons()
    with pytest.raises(error):
        kl.wrap(Broken()).fit(ds).predict(ds.val)


def test_an_estimator_without_probabilities_says_so():
    ds = moons()
    with pytest.raises(TaskMismatchError, match="no predict_proba"):
        kl.wrap(Threshold()).fit(ds).predict_proba(ds.val)


def test_a_wrapped_model_cannot_be_saved(tmp_path):
    model = kl.wrap(Threshold()).fit(moons())
    with pytest.raises(TypeError, match="no pickle"):
        model.save(tmp_path / "model.kl")
    assert not list(tmp_path.iterdir())


def test_an_unfitted_wrapped_model_is_named_after_its_estimator():
    with pytest.raises(NotFittedError, match="Threshold is not fitted"):
        kl.wrap(Threshold()).predict([[1.0]])


def test_compare_takes_our_models_and_wrapped_ones_together():
    ds = moons()
    models = [kl.wrap(Margins()).fit(ds), LogisticRegression().fit(ds)]
    report = kl.compare(models, ds.val)
    assert report.rows == ("Margins", "LogisticRegression")
    assert all(seconds > 0 for seconds in report["fit_seconds"].values())


def test_a_wrapped_model_sharing_a_name_is_told_apart_by_its_library():
    class Namesake(Threshold):
        def __repr__(self):
            return "LogisticRegression(\n    C=2)"

    Namesake.__name__ = "LogisticRegression"
    ds = moons()
    models = [
        LogisticRegression().fit(ds),
        kl.wrap(Namesake()).fit(ds),
    ]
    assert kl.compare(models, ds.val).rows == (
        "LogisticRegression()",
        "test_wrap.LogisticRegression( C=2)",
    )
