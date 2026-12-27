"""Linear and ridge regression on a numeric target."""

import kittenlearn as kl
from kittenlearn.datasets import make_regression
from kittenlearn.linear_model import LinearRegression, Ridge
from kittenlearn.preprocessing import StandardScaler

ds = make_regression(500, n_features=5, noise=0.5, seed=0)
ds = ds.split(seed=0).preprocess(StandardScaler())

linear = LinearRegression().fit(ds)
ridge = Ridge(alpha=10.0).fit(ds)

print(kl.compare([linear, ridge], ds.val))
print("linear coefficients:", linear.coef_.round(2))
print("ridge coefficients: ", ridge.coef_.round(2))
