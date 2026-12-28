import sys

import numpy as np
import pytest

from kittenlearn import Dataset
from kittenlearn.datasets import load_heart


def test_it_loads_without_pandas(monkeypatch):
    monkeypatch.setitem(sys.modules, "pandas", None)
    ds = load_heart()
    assert (ds.task, ds.n_samples, ds.n_features) == ("binary", 300, 7)
    assert list(ds.classes_) == ["no", "yes"]


def test_it_matches_reading_the_file_with_pandas():
    pytest.importorskip("pandas")
    from importlib import resources

    path = resources.files("kittenlearn.datasets") / "heart.csv"
    expected = Dataset.from_csv(path, target="disease")
    ds = load_heart()
    assert ds.feature_names == expected.feature_names
    np.testing.assert_array_equal(ds.train.y, expected.train.y)
    for ours, theirs in zip(ds.train.X.T, expected.train.X.T, strict=True):
        if isinstance(ours[0], str):
            np.testing.assert_array_equal(ours, theirs)
        else:
            np.testing.assert_array_equal(
                ours.astype(np.float32), theirs.astype(np.float32)
            )
