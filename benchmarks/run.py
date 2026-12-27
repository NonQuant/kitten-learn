"""Compare fit time, predict time and quality with scikit-learn and PyTorch.

Every library runs on one thread, on the same float32 arrays, with the same
hyperparameters. Run from the repository root:

    python benchmarks/run.py
"""

import argparse
import platform
import statistics
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import seeded_data
import sklearn
from sklearn import cluster, decomposition, linear_model, neighbors, tree
from threadpoolctl import threadpool_limits

import kittenlearn as kl
from kittenlearn import nn
from kittenlearn.cluster import KMeans
from kittenlearn.decomposition import PCA
from kittenlearn.linear_model import LinearRegression, LogisticRegression, Ridge
from kittenlearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from kittenlearn.neural_network import NeuralNet
from kittenlearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

try:
    import torch
except ImportError:
    torch = None

HEADER = (
    "| model | data | metric | kitten-learn | reference | fit ms | ref fit ms "
    "| predict ms | ref predict ms |"
)
EPOCHS = 20


def timed(run: Callable[[], Any], repeats: int) -> tuple[Any, float]:
    """Return the last result of ``run`` and its median time in milliseconds."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = run()
        times.append(time.perf_counter() - start)
    return result, 1000 * statistics.median(times)


def supervised(
    name: str,
    data: seeded_data.Data,
    ours: Callable[[], Any],
    reference: Callable[[], Any],
    repeats: int,
) -> str:
    metric = "R²" if data.name == "regression" else "accuracy"
    cells = []
    for make in (ours, reference):
        model, fit = timed(lambda: make().fit(data.X_train, data.y_train), repeats)
        predicted, predict = timed(lambda: model.predict(data.X_test), repeats)
        cells.append((quality(data, predicted), fit, predict))
    return row(name, data.name, metric, *cells)


def quality(data: seeded_data.Data, predicted: np.ndarray) -> float:
    if data.name != "regression":
        return float(np.mean(predicted == data.y_test))
    residual = np.sum((data.y_test - predicted) ** 2)
    return float(1 - residual / np.sum((data.y_test - data.y_test.mean()) ** 2))


def row(name: str, data: str, metric: str, ours: tuple, reference: tuple) -> str:
    return (
        f"| {name} | {data} | {metric} | {ours[0]:.4f} | {reference[0]:.4f} "
        f"| {ours[1]:.1f} | {reference[1]:.1f} | {ours[2]:.1f} "
        f"| {reference[2]:.1f} |"
    )


def classifier_rows(data: seeded_data.Data, repeats: int) -> list[str]:
    pairs = [
        ("LogisticRegression", LogisticRegression, linear_model.LogisticRegression),
        (
            "KNeighborsClassifier",
            KNeighborsClassifier,
            lambda: neighbors.KNeighborsClassifier(algorithm="brute", n_jobs=1),
        ),
        (
            "DecisionTreeClassifier",
            lambda: DecisionTreeClassifier(max_depth=8),
            lambda: tree.DecisionTreeClassifier(max_depth=8, random_state=0),
        ),
    ]
    return [supervised(name, data, a, b, repeats) for name, a, b in pairs]


def regressor_rows(data: seeded_data.Data, repeats: int) -> list[str]:
    pairs = [
        ("LinearRegression", LinearRegression, linear_model.LinearRegression),
        ("Ridge", Ridge, linear_model.Ridge),
        (
            "KNeighborsRegressor",
            KNeighborsRegressor,
            lambda: neighbors.KNeighborsRegressor(algorithm="brute", n_jobs=1),
        ),
        (
            "DecisionTreeRegressor",
            lambda: DecisionTreeRegressor(max_depth=8),
            lambda: tree.DecisionTreeRegressor(max_depth=8, random_state=0),
        ),
    ]
    return [supervised(name, data, a, b, repeats) for name, a, b in pairs]


def kmeans_row(data: seeded_data.Data, repeats: int) -> str:
    cells = []
    for make in (
        lambda: KMeans(n_clusters=4),
        lambda: cluster.KMeans(n_clusters=4, n_init=10, random_state=0),
    ):
        model, fit = timed(lambda: make().fit(data.X_train), repeats)
        _, predict = timed(lambda: model.predict(data.X_test), repeats)
        cells.append((model.inertia_ / len(data.X_train), fit, predict))
    return row("KMeans", data.name, "inertia per row", *cells)


def pca_row(data: seeded_data.Data, repeats: int) -> str:
    cells = []
    for make in (PCA, decomposition.PCA):
        model, fit = timed(lambda: make(n_components=5).fit(data.X_train), repeats)
        _, predict = timed(lambda: model.transform(data.X_test), repeats)
        cells.append((float(model.explained_variance_ratio_.sum()), fit, predict))
    return row("PCA (transform)", data.name, "variance kept", *cells)


def network_row(data: seeded_data.Data, repeats: int) -> str:
    def fit_ours() -> NeuralNet:
        kl.manual_seed(0)
        net = NeuralNet(nn.mlp(hidden=[64, 32]))
        return net.fit(data.X_train, data.y_train, epochs=EPOCHS, verbose=0)

    model, fit = timed(fit_ours, repeats)
    predicted, predict = timed(lambda: model.predict(data.X_test), repeats)
    ours = (quality(data, predicted), fit, predict)
    reference, fit = timed(lambda: fit_torch(data), repeats)
    X_test = torch.from_numpy(data.X_test)
    with torch.no_grad():
        predicted, predict = timed(lambda: reference(X_test).argmax(1), repeats)
    theirs = (quality(data, predicted.numpy()), fit, predict)
    return row("NeuralNet vs PyTorch", data.name, "accuracy", ours, theirs)


def fit_torch(data: seeded_data.Data) -> Any:
    torch.manual_seed(0)
    n_features, n_classes = data.X_train.shape[1], int(data.y_train.max()) + 1
    model = torch.nn.Sequential(
        torch.nn.Linear(n_features, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, n_classes),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss = torch.nn.CrossEntropyLoss()
    X, y = torch.from_numpy(data.X_train), torch.from_numpy(data.y_train)
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(X)).split(32):
            optimizer.zero_grad()
            loss(model(X[batch]), y[batch]).backward()
            optimizer.step()
    return model


def benchmark(n_rows: int, repeats: int) -> str:
    binary = seeded_data.binary(n_rows)
    multiclass = seeded_data.multiclass(n_rows)
    regression = seeded_data.regression(n_rows)
    rows = [
        *classifier_rows(binary, repeats),
        *classifier_rows(multiclass, repeats),
        *regressor_rows(regression, repeats),
        kmeans_row(multiclass, repeats),
        pca_row(regression, repeats),
    ]
    if torch is not None:
        rows += [network_row(binary, repeats), network_row(multiclass, repeats)]
    return "\n".join([HEADER, "|---" * 9 + "|", *rows])


def versions() -> str:
    found = [
        f"Python {platform.python_version()}",
        f"NumPy {np.__version__}",
        f"scikit-learn {sklearn.__version__}",
    ]
    if torch is not None:
        found.append(f"PyTorch {torch.__version__}")
    return ", ".join(found)


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=10_000, help="rows per dataset")
    parser.add_argument("--repeats", type=int, default=3, help="runs per timing")
    options = parser.parse_args(arguments)
    if torch is not None:
        torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        table = benchmark(options.rows, options.repeats)
    print(f"{platform.system()} {platform.machine()}, one thread. {versions()}.")
    print(f"{options.rows} rows (80% train), 20 features.\n")
    print(table)


if __name__ == "__main__":
    main()
