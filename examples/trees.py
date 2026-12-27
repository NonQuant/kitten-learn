"""Decision trees take missing values and unscaled features as they are."""

import numpy as np

import kittenlearn as kl
from kittenlearn.tree import DecisionTreeClassifier

rng = np.random.default_rng(0)
X = rng.uniform(0, 100, size=(400, 3))
y = np.where((X[:, 0] > 50) ^ (X[:, 1] > 30), "accept", "reject")
X[rng.random(X.shape) < 0.05] = np.nan

ds = kl.Dataset(X, y, feature_names=["income", "age", "debt"], allow_nan=True)
ds = ds.split(seed=0)

models = [DecisionTreeClassifier(max_depth=depth).fit(ds) for depth in (1, 3, None)]

print(kl.compare(models, ds.val))
