"""One dataset for classical models and a neural network, start to finish."""

from pathlib import Path

import kittenlearn as kl
from kittenlearn import nn
from kittenlearn.linear_model import LogisticRegression
from kittenlearn.neural_network import EarlyStopping, NeuralNet
from kittenlearn.preprocessing import OneHotEncoder, SimpleImputer, StandardScaler
from kittenlearn.tree import DecisionTreeClassifier

HEART = Path(__file__).parent / "data" / "heart.csv"

ds = kl.Dataset.from_csv(HEART, target="disease")
ds = ds.split(test=0.2, val=0.1, seed=42).preprocess(
    SimpleImputer(strategy="median"),
    OneHotEncoder(),
    StandardScaler(),
)
print(ds)

logreg = LogisticRegression().fit(ds)
tree = DecisionTreeClassifier(max_depth=5).fit(ds)
print(tree.evaluate(ds.val))


class MLP(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_in, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, n_out),
        )

    def forward(self, x):
        return self.layers(x)


net = NeuralNet(MLP(ds.n_features, ds.n_outputs), lr=1e-3)
net.fit(ds, epochs=100, callbacks=[EarlyStopping(patience=10)])

print(kl.compare([logreg, tree, net], ds.val))
print(kl.compare([logreg, tree, net], ds.test))
net.save("heart_mlp.kl")
