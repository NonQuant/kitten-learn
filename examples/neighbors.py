"""k-nearest neighbours, on two classes no straight line can separate."""

import kittenlearn as kl
from kittenlearn.datasets import make_moons
from kittenlearn.neighbors import KNeighborsClassifier
from kittenlearn.preprocessing import StandardScaler

ds = make_moons(500, noise=0.25, seed=0)
ds = ds.split(seed=0).preprocess(StandardScaler())

models = [KNeighborsClassifier(n_neighbors=k).fit(ds) for k in (1, 5, 25)]

print(kl.compare(models, ds.val))
