"""Models from other libraries, trained and checked like our own."""

import copy
import os
import weakref
from typing import Any, Self

import numpy as np

from kittenlearn.base import BaseEstimator, Model
from kittenlearn.datasets import Split
from kittenlearn.exceptions import DataError, ShapeError, TaskMismatchError
from kittenlearn.metrics import accuracy_score, r2_score
from kittenlearn.utils.validation import check_is_fitted

_TEST_EVALUATIONS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


class WrappedModel(Model):
    """A model from another library, such as scikit-learn or XGBoost.

    ``fit`` trains a copy of ``estimator`` on the training rows, so it goes
    through the same guards as our own models and keeps the preprocessing.
    Create it with ``kittenlearn.wrap``.

    Parameters
    ----------
    estimator : object with ``fit(X, y)`` and ``predict(X)``
        It is not changed. Class labels reach it as indices into ``classes_``,
        ``0 .. n_classes - 1``.

    Attributes
    ----------
    estimator_ : object
        The fitted copy.
    classes_ : ndarray of shape (n_classes,), for classification
    n_features_in_ : int
    feature_names_in_ : ndarray of str

    Notes
    -----
    ROC AUC uses ``predict_proba``, or ``decision_function`` for two classes,
    and is NaN for an estimator with neither.
    """

    # Missing values reach the estimator only if the Dataset allows them.
    supports_nan = True

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    @property
    def _estimator_type(self) -> str | None:
        return _declared_kind(self.estimator) or vars(self).get("_fitted_kind")

    @property
    def _name(self) -> str:
        return type(self.estimator).__name__

    @property
    def _label(self) -> str:
        library = type(self.estimator).__module__.split(".")[0]
        # A scikit-learn pipeline spreads its repr over several lines.
        return f"{library}.{' '.join(repr(self.estimator).split())}"

    def clone(self) -> Self:
        return type(self)(_unfitted_copy(self.estimator))

    def fit(self, X: Any, y: Any = None) -> Self:
        """Fit a copy of the estimator on a Dataset, or on ``(X, y)``.

        Parameters
        ----------
        X : Dataset or array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,), default=None
            Needed with an array ``X``.

        Raises
        ------
        TaskMismatchError
            If the dataset has no target, or a classifier is given a
            regression task or the other way round.
        """
        # Left over from the last fit, which may have had another task.
        vars(self).pop("_fitted_kind", None)
        vars(self).pop("classes_", None)
        dataset = self._as_dataset(X, y)
        if dataset.task == "unsupervised":
            raise TaskMismatchError(
                "a wrapped model learns a target; give the Dataset a y"
            )
        self._fitted_kind = (
            "regressor" if dataset.task == "regression" else "classifier"
        )
        data = self._fit_input(dataset)
        estimator = _unfitted_copy(self.estimator)
        estimator.fit(data.X.copy(), data.y.copy())
        self.estimator_ = estimator
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict for raw rows (preprocessed as at fit) or a Split.

        Returns
        -------
        ndarray of shape (n_samples,)
            Values of ``classes_`` for classification, float32 for regression.

        Raises
        ------
        DataError
            If the estimator returns something that is not a class index.
        ShapeError
            If the estimator does not return one value per row.
        """
        features = self._predict_input(X)
        predicted = np.asarray(self.estimator_.predict(self._rows(features)))
        if predicted.shape not in ((len(features),), (len(features), 1)):
            raise ShapeError(
                f"{self._name}.predict returned shape {predicted.shape} for "
                f"{len(features)} rows; expected one value per row"
            )
        predicted = predicted.reshape(-1)
        if self._estimator_type == "regressor":
            return predicted.astype(np.float32)
        return self._to_labels(predicted)

    def _rows(self, features: np.ndarray) -> Any:
        # What the estimator is given: a copy it may freely change.
        return features.copy()

    def _to_labels(self, predicted: np.ndarray) -> np.ndarray:
        codes = predicted.astype(np.int64)
        known = (codes == predicted) & (codes >= 0) & (codes < len(self.classes_))
        if not known.all():
            raise DataError(
                f"{self._name}.predict returned {predicted[~known][0]!r}, which "
                f"is not a class index from 0 to {len(self.classes_) - 1}"
            )
        return self.classes_[codes]

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict class probabilities, one column per class in ``classes_``.

        Raises
        ------
        TaskMismatchError
            If the model was fitted on a regression task, or the estimator has
            no ``predict_proba``.
        """
        check_is_fitted(self)
        if self._estimator_type == "regressor" or not hasattr(
            self.estimator_, "predict_proba"
        ):
            raise TaskMismatchError(f"this {self._name} has no predict_proba")
        features = self._predict_input(X)
        probabilities = np.asarray(self.estimator_.predict_proba(self._rows(features)))
        self._check_score_shape(probabilities, (len(features), len(self.classes_)))
        return probabilities

    def score(self, X: Any, y: Any) -> float:
        """Return the accuracy or R² of ``predict(X)``, for scikit-learn interop."""
        predicted = self.predict(X)
        metric = r2_score if self._estimator_type == "regressor" else accuracy_score
        return metric(y, predicted)

    def save(self, path: str | os.PathLike[str]) -> None:
        """Refuse: a kitten-learn file never holds another library's object.

        Raises
        ------
        TypeError
            Always.
        """
        raise TypeError(
            f"{self._name} cannot be saved by kitten-learn, whose files hold no "
            "pickle; save estimator_ and its preprocessing_ with that library's tools"
        )

    def _class_scores(self, split: Split) -> np.ndarray | None:
        if hasattr(self.estimator_, "predict_proba"):
            return self.predict_proba(split)
        if len(self.classes_) != 2 or not hasattr(self.estimator_, "decision_function"):
            return None
        features = self._predict_input(split)
        margins = np.asarray(self.estimator_.decision_function(self._rows(features)))
        self._check_score_shape(margins, (len(features),))
        return np.column_stack((-margins, margins))

    def _check_score_shape(self, scores: np.ndarray, expected: tuple) -> None:
        if scores.shape != expected:
            raise ShapeError(
                f"{self._name} returned scores of shape {scores.shape}, expected "
                f"{expected}"
            )

    def _raw_task(self, y: Any) -> str | None:
        # An estimator that says nothing about itself leaves the task to Dataset.
        return super()._raw_task(y) if self._estimator_type else None

    def _is_unsupervised(self) -> bool:
        return False


class _FittedElsewhere(WrappedModel):
    """A model someone else fitted, whose training rows are unknown.

    It takes what it does not say about itself from the split it is scored on,
    and predicts the labels it was fitted with.
    """

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    def adopt(self, split: Split) -> None:
        if split.y is None:
            raise TaskMismatchError("this split has no target to score against")
        regression = split.y_encoded.dtype.kind == "f"
        self._fitted_kind = "regressor" if regression else "classifier"
        if regression:
            task = "regression"
        else:
            task = "binary" if len(np.unique(split.y_encoded)) == 2 else "multiclass"
        self._check_task(task)
        if not regression:
            self.classes_ = self._classes_of(split)
        self.estimator_ = self.estimator
        self.n_features_in_ = getattr(
            self.estimator, "n_features_in_", split.X.shape[1]
        )
        self.feature_names_in_ = np.asarray(
            getattr(self.estimator, "feature_names_in_", split.feature_names),
            dtype=object,
        )
        self.preprocessing_ = split.preprocessing
        self.fit_seconds_ = np.nan
        self._allow_nan = True
        self._train_fingerprint = None
        self._test_evaluations = _test_evaluations_of(self.estimator)

    def _classes_of(self, split: Split) -> np.ndarray:
        labels = np.unique(split.y)
        classes = np.asarray(getattr(self.estimator, "classes_", labels))
        if not np.isin(labels, classes).all():
            raise DataError(
                f"{self._name} predicts the classes {classes.tolist()}, but the "
                f"{split.name} split holds {labels.tolist()}; fit it on the "
                "original labels, or fit it through kl.wrap"
            )
        return classes

    def _rows(self, features: np.ndarray) -> Any:
        # A model fitted on a DataFrame expects its column names again.
        if not hasattr(self.estimator, "feature_names_in_"):
            return features.copy()
        import pandas as pd

        return pd.DataFrame(features.copy(), columns=self.feature_names_in_)

    def _to_labels(self, predicted: np.ndarray) -> np.ndarray:
        known = np.isin(predicted, self.classes_)
        if not known.all():
            raise DataError(
                f"{self._name}.predict returned {predicted[~known][0]!r}, which "
                f"is not one of the classes {self.classes_.tolist()}"
            )
        return predicted


def fitted_elsewhere(estimator: Any, split: Split) -> WrappedModel:
    """Prepare a model fitted outside kitten-learn for scoring on ``split``."""
    if not callable(getattr(estimator, "predict", None)):
        raise TypeError(
            f"compare takes models with predict, got {type(estimator).__name__}"
        )
    model = _FittedElsewhere(estimator)
    model.adopt(split)
    return model


def _test_evaluations_of(estimator: Any) -> dict[str, int]:
    # Kept here, not on the caller's object, so that a repeated look at the test
    # rows is noticed without changing that object.
    try:
        return _TEST_EVALUATIONS.setdefault(estimator, {})
    except TypeError:
        return {}


def wrap(estimator: Any) -> WrappedModel:
    """Give a model from another library the guards of kitten-learn.

    Parameters
    ----------
    estimator : object with ``fit(X, y)`` and ``predict(X)``
        For example ``RandomForestClassifier()`` or ``XGBRegressor()``.

    Returns
    -------
    WrappedModel
        Fit it with ``fit(ds)``, then use it like any other model.

    Raises
    ------
    TypeError
        If ``estimator`` is a class, lacks ``fit`` or ``predict``, or already
        is a kitten-learn model.
    """
    if isinstance(estimator, type):
        raise TypeError(
            f"wrap takes a model, not the class {estimator.__name__}; "
            f"call wrap({estimator.__name__}())"
        )
    if isinstance(estimator, BaseEstimator):
        raise TypeError(
            f"{type(estimator).__name__} is a kitten-learn estimator and needs no wrap"
        )
    if not all(callable(getattr(estimator, name, None)) for name in ("fit", "predict")):
        raise TypeError(
            f"wrap takes a model with fit and predict, got {type(estimator).__name__}"
        )
    return WrappedModel(estimator)


def _declared_kind(estimator: Any) -> str | None:
    kind = getattr(estimator, "_estimator_type", None)
    if kind is None and hasattr(estimator, "__sklearn_tags__"):
        from sklearn.utils import get_tags

        kind = get_tags(estimator).estimator_type
    return kind if kind in ("classifier", "regressor") else None


def _unfitted_copy(estimator: Any) -> Any:
    # A plain deepcopy would keep what a warm_start estimator already learned.
    try:
        from sklearn.base import clone
    except ImportError:
        return copy.deepcopy(estimator)
    return clone(estimator, safe=False)
