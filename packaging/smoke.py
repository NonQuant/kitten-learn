"""Check an installed wheel: import it, then fit and predict on the bundled data."""

import kittenlearn as kl
from kittenlearn import nn
from kittenlearn.datasets import load_heart
from kittenlearn.linear_model import LogisticRegression
from kittenlearn.neighbors import KNeighborsClassifier
from kittenlearn.neural_network import NeuralNet
from kittenlearn.preprocessing import OneHotEncoder, SimpleImputer, StandardScaler
from kittenlearn.tree import DecisionTreeClassifier

ds = load_heart().split(seed=42)
ds = ds.preprocess(SimpleImputer(strategy="median"), OneHotEncoder(), StandardScaler())
models = [LogisticRegression(), KNeighborsClassifier(), DecisionTreeClassifier()]
for model in models:
    model.fit(ds)
net = NeuralNet(nn.mlp(hidden=[16]))
net.fit(ds, epochs=2, verbose=0)
for model in [*models, net]:
    assert len(model.predict(ds.test)) == len(ds.test)
print("kitten-learn", kl.__version__, "works")
