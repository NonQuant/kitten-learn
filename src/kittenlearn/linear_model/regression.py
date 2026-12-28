from typing import Any, Self

import numpy as np

from kittenlearn import _core
from kittenlearn.base import Model, RegressorMixin
from kittenlearn.utils.validation import check_number


class LinearRegression(RegressorMixin, Model):
    """Least-squares linear regression, solved directly.

    Features do not need to be standardised. When columns are collinear, the
    smallest of the equally good solutions is returned.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
    intercept_ : float
    n_features_in_ : int
    feature_names_in_ : ndarray of str
    """

    def fit(self, X: Any, y: Any = None) -> Self:
        """Fit on the training split of a Dataset, or on ``(X, y)``."""
        data = self._fit_input(X, y)
        self._fit_core(data.X, data.y.reshape(-1, 1))
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict targets for raw rows (preprocessed as at fit) or a Split.

        Returns
        -------
        ndarray of float32, shape (n_samples,)
        """
        return self._fitted_core().predict(self._predict_input(X))[:, 0]

    @property
    def coef_(self) -> np.ndarray:
        return self._core_state()["coef"][:, 0]

    @property
    def intercept_(self) -> float:
        return float(self._core_state()["intercept"][0, 0])

    def _make_core(self, l2: float = 0.0) -> Any:
        return _core.LinearRegression(l2)


class Ridge(LinearRegression):
    """Linear regression with an L2 penalty on the coefficients.

    The objective is the mean squared error plus ``alpha / n_samples`` times
    the squared norm of ``coef_``. It is scikit-learn's objective divided by
    ``n_samples``, so both have the same minimiser. The intercept is not
    penalised. Solved directly, as ``LinearRegression``.

    Parameters
    ----------
    alpha : float, default=1.0
        Penalty strength; 0 gives ``LinearRegression``.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
    intercept_ : float
    n_features_in_ : int
    feature_names_in_ : ndarray of str
    """

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha

    def fit(self, X: Any, y: Any = None) -> Self:
        """Fit on the training split of a Dataset, or on ``(X, y)``."""
        check_number("alpha", self.alpha, minimum=0)
        data = self._fit_input(X, y)
        # The core adds l2 / 2 * ||coef||^2 to the loss.
        l2 = 2 * self.alpha / len(data.X)
        self._fit_core(data.X, data.y.reshape(-1, 1), l2=l2)
        return self
