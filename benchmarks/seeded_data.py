"""Seeded NumPy data, so every machine benchmarks the same rows."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Data:
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


def binary(n_rows: int, n_features: int = 20, seed: int = 0) -> Data:
    """Two classes divided by a noisy, slightly curved boundary."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows, n_features))
    score = X @ rng.normal(size=n_features) + X[:, 0] * X[:, 1]
    y = (score + rng.normal(scale=1.0, size=n_rows) > 0).astype(np.int64)
    return _split("binary", X, y)


def multiclass(n_rows: int, n_features: int = 20, seed: int = 1) -> Data:
    """Four overlapping Gaussian clusters."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(scale=0.8, size=(4, n_features))
    y = rng.integers(4, size=n_rows)
    X = centres[y] + rng.normal(scale=1.5, size=(n_rows, n_features))
    return _split("multiclass", X, y)


def regression(n_rows: int, n_features: int = 20, seed: int = 2) -> Data:
    """A linear target with one interaction and noise."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows, n_features))
    y = X @ rng.normal(size=n_features) + 2 * X[:, 0] * X[:, 1]
    y += rng.normal(scale=1.0, size=n_rows)
    return _split("regression", X, y.astype(np.float32))


def _split(name: str, X: np.ndarray, y: np.ndarray) -> Data:
    cut = len(X) * 4 // 5
    mean, scale = X[:cut].mean(axis=0), X[:cut].std(axis=0)
    X = ((X - mean) / scale).astype(np.float32)
    return Data(name, X[:cut], y[:cut], X[cut:], y[cut:])
