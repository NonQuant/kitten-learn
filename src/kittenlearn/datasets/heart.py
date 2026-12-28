import csv
from importlib import resources

import numpy as np

from kittenlearn.datasets.dataset import Dataset

TARGET = "disease"


def load_heart() -> Dataset:
    """A small synthetic heart-disease table that ships with the library.

    300 randomly generated rows with numeric and text columns and some missing
    cholesterol values. It describes no real patients.

    Returns
    -------
    Dataset
        Unsplit binary dataset with the target ``disease``.
    """
    file = resources.files("kittenlearn.datasets") / "heart.csv"
    header, *rows = csv.reader(file.read_text().splitlines())
    table = np.array(rows, dtype=object)
    for column in table.T:
        try:
            column[:] = [float(value) if value else np.nan for value in column]
        except ValueError:
            pass  # a text column
    target = header.index(TARGET)
    return Dataset(
        np.delete(table, target, axis=1),
        table[:, target].astype(str),
        feature_names=header[:target] + header[target + 1 :],
    )
