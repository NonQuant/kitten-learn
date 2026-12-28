import numpy as np
import pytest

from kittenlearn.datasets import make_blobs, make_regression
from kittenlearn.linear_model import LogisticRegression, Ridge

sklearn_pipeline = pytest.importorskip("sklearn.pipeline")
selection = pytest.importorskip("sklearn.model_selection")
preprocessing = pytest.importorskip("sklearn.preprocessing")


@pytest.fixture
def blobs():
    ds = make_blobs(200, centers=3, cluster_std=2.0, seed=4)
    return ds.train.X, ds.train.y


def pipeline(model):
    return sklearn_pipeline.make_pipeline(preprocessing.StandardScaler(), model)


def test_a_classifier_works_inside_a_pipeline(blobs):
    X, y = blobs
    fitted = pipeline(LogisticRegression()).fit(X, y)
    assert fitted.score(X, y) > 0.9
    assert fitted.predict_proba(X).shape == (len(X), 3)


def test_cross_val_score_scores_every_fold(blobs):
    scores = selection.cross_val_score(pipeline(LogisticRegression()), *blobs, cv=4)
    assert len(scores) == 4
    assert scores.min() > 0.85


def test_grid_search_sets_parameters_and_refits(blobs):
    search = selection.GridSearchCV(
        pipeline(LogisticRegression()),
        {"logisticregression__C": [1e-4, 1.0]},
        cv=3,
    ).fit(*blobs)
    assert search.best_params_ == {"logisticregression__C": 1.0}
    assert search.predict(blobs[0]).shape == blobs[1].shape


def test_a_regressor_is_scored_by_r2_in_cross_validation():
    ds = make_regression(200, n_features=3, noise=0.1, seed=4)
    scores = selection.cross_val_score(
        pipeline(Ridge()), ds.train.X, np.asarray(ds.train.y), cv=4
    )
    assert scores.min() > 0.9
