"""k-means finds groups without looking at any labels."""

import numpy as np

from kittenlearn.cluster import KMeans
from kittenlearn.datasets import make_blobs

blobs = make_blobs(300, centers=3, cluster_std=0.8, seed=2)
X, true_group = blobs.train.X, blobs.train.y

model = KMeans(n_clusters=3, random_state=0).fit(X)

print("inertia:", round(model.inertia_, 1))
print("centres:", model.cluster_centers_.round(1), sep="\n")
for cluster in range(3):
    print(f"cluster {cluster}:", np.bincount(true_group[model.labels_ == cluster]))
