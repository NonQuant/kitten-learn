"""Models from other libraries, trained and checked like our own."""

import copy
from typing import Any, Self

from kittenlearn.base import BaseEstimator, Model
from kittenlearn.exceptions import TaskMismatchError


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
    """

    # Missing values reach the estimator only if the Dataset allows them.
    supports_nan = True

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    @property
    def _estimator_type(self) -> str | None:
        return _declared_kind(self.estimator) or vars(self).get("_fitted_kind")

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

    def _raw_task(self, y: Any) -> str | None:
        # An estimator that says nothing about itself leaves the task to Dataset.
        return super()._raw_task(y) if self._estimator_type else None

    def _is_unsupervised(self) -> bool:
        return False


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
