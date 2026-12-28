"""Logistic regression: labels, probabilities, saving and loading."""

import kittenlearn as kl
from kittenlearn.datasets import make_blobs
from kittenlearn.linear_model import LogisticRegression
from kittenlearn.preprocessing import StandardScaler

ds = make_blobs(600, centers=3, n_features=4, cluster_std=3.0, seed=1)
ds = ds.split(seed=1).preprocess(StandardScaler())

model = LogisticRegression().fit(ds)

print(model.evaluate(ds.val))
print("labels:       ", model.predict(ds.val[:3]))
print("probabilities:", model.predict_proba(ds.val[:3]).round(3), sep="\n")

model.save("logistic.kl")
loaded = kl.load("logistic.kl")
print("same after loading:", (loaded.predict(ds.val) == model.predict(ds.val)).all())
