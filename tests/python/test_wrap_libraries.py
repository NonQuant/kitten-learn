"""kl.wrap and compare with the models people actually bring."""

import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn.datasets import make_blobs, make_moons, make_regression
from kittenlearn.exceptions import FeatureMismatchError, NotFittedError

ensemble = pytest.importorskip("sklearn.ensemble")
linear = pytest.importorskip("sklearn.linear_model")
pipeline = pytest.importorskip("sklearn.pipeline")
preprocessing = pytest.importorskip("sklearn.preprocessing")
svm = pytest.importorskip("sklearn.svm")


def moons():
    return make_moons(300, noise=0.2, seed=8).split(seed=8)


def blobs():
    return make_blobs(300, centers=3, seed=8).split(seed=8)


CLASSIFIERS = {
    "forest": lambda: ensemble.RandomForestClassifier(n_estimators=20, random_state=0),
    "pipeline": lambda: pipeline.make_pipeline(
        preprocessing.StandardScaler(), linear.LogisticRegression()
    ),
    "svc": lambda: svm.SVC(),
}
REGRESSORS = {
    "forest": lambda: ensemble.RandomForestRegressor(n_estimators=20, random_state=0),
    "linear": lambda: linear.LinearRegression(),
}


@pytest.mark.parametrize("data", [moons, blobs])
@pytest.mark.parametrize("name", CLASSIFIERS)
def test_a_sklearn_classifier_is_scored_as_sklearn_would(name, data):
    ds = data()
    report = kl.wrap(CLASSIFIERS[name]()).fit(ds).evaluate(ds.val)
    own = CLASSIFIERS[name]().fit(ds.train.X, ds.train.y)
    assert report["accuracy"] == own.score(ds.val.X, ds.val.y)
    # SVC has no probabilities, so only its two-class margins can be ranked.
    if name == "svc" and ds.n_outputs > 2:
        assert np.isnan(report["roc_auc"])
    else:
        assert report["roc_auc"] > 0.9


@pytest.mark.parametrize("name", REGRESSORS)
def test_a_sklearn_regressor_is_scored_as_sklearn_would(name):
    ds = make_regression(200, n_features=3, noise=0.1, seed=8).split(seed=8)
    report = kl.wrap(REGRESSORS[name]()).fit(ds).evaluate(ds.val)
    own = REGRESSORS[name]().fit(ds.train.X, ds.train.y)
    assert report["r2"] == pytest.approx(own.score(ds.val.X, ds.val.y))


def test_a_warm_start_estimator_keeps_nothing_it_already_learned():
    ds = moons()
    fitted = ensemble.RandomForestClassifier(n_estimators=5, warm_start=True)
    fitted.fit(ds.test.X, ds.test.y)
    model = kl.wrap(fitted).fit(ds)
    assert model.estimator_ is not fitted
    assert model.estimator_.estimators_[0] is not fitted.estimators_[0]


def test_wrapped_models_work_in_sklearn_clone():
    base = pytest.importorskip("sklearn.base")
    model = kl.wrap(linear.Ridge(alpha=2.0))
    copy = base.clone(model)
    assert copy.estimator.alpha == 2.0
    assert copy.estimator is not model.estimator


def test_an_unfitted_estimator_cannot_be_compared():
    with pytest.raises(ValueError, match="not fitted"):
        kl.compare([ensemble.RandomForestClassifier()], moons().val)
    with pytest.raises(NotFittedError):
        kl.compare([kl.wrap(ensemble.RandomForestClassifier())], moons().val)


def test_a_model_fitted_on_a_dataframe_is_scored_without_warnings():
    pd = pytest.importorskip("pandas")
    ds = moons()
    frame = pd.DataFrame(ds.train.X.copy(), columns=ds.train.feature_names)
    fitted = linear.LogisticRegression().fit(frame, ds.train.y)
    assert kl.compare([fitted], ds.val)["accuracy"] > 0.8
    swapped = linear.LogisticRegression().fit(frame[["x1", "x0"]], ds.train.y)
    with pytest.raises(FeatureMismatchError):
        kl.compare([swapped], ds.val)


def test_missing_values_reach_an_estimator_that_the_dataset_allows_them_for():
    rows = np.arange(200.0)
    X = np.column_stack((rows, np.where(rows % 7 == 0, np.nan, rows)))
    ds = kl.Dataset(X, np.arange(200) % 2, allow_nan=True).split()
    forest = ensemble.HistGradientBoostingClassifier()
    assert kl.wrap(forest).fit(ds).predict(ds.val).shape == ds.val.y.shape


@pytest.mark.parametrize("data", [moons, blobs])
def test_xgboost_classifier_takes_text_labels(data):
    xgboost = pytest.importorskip("xgboost")
    ds = data()
    y = np.array(["a", "b", "c"])[ds.train.y.astype(int)]
    model = kl.wrap(xgboost.XGBClassifier(n_estimators=20)).fit(ds.train.X, y)
    assert set(model.predict(ds.val.X)) <= set(y)
    assert model.predict_proba(ds.val.X).shape == (len(ds.val), len(model.classes_))


def test_xgboost_regressor_is_scored():
    xgboost = pytest.importorskip("xgboost")
    ds = make_regression(200, n_features=3, noise=0.1, seed=8).split(seed=8)
    report = kl.wrap(xgboost.XGBRegressor(n_estimators=50)).fit(ds).evaluate(ds.val)
    assert report["r2"] > 0.5
