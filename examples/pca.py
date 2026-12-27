"""PCA compresses correlated features into a few components."""

import numpy as np

from kittenlearn.decomposition import PCA

rng = np.random.default_rng(0)
hidden = rng.normal(size=(200, 2))
X = hidden @ rng.normal(size=(2, 6)) + 0.05 * rng.normal(size=(200, 6))

pca = PCA(n_components=2).fit(X)
compressed = pca.transform(X)
restored = pca.inverse_transform(compressed)

print("shape:", X.shape, "->", compressed.shape)
print("variance explained:", pca.explained_variance_ratio_.round(3))
print("mean reconstruction error:", round(float(np.abs(restored - X).mean()), 3))
