# kitten-learn

kitten-learn is a small, sklearn-flavored ML library for Python with a C++
engine and an autograd core. One `Dataset` feeds classical models and neural
networks alike, and the common ways of fooling yourself are errors or warnings.

## Install

The package is not on PyPI yet. Install it from a clone; you need Python 3.11 or
newer, CMake and a C++ compiler:

```sh
git clone https://github.com/NonQuant/kitten-ml.git
cd kitten-ml
pip install -e '.[dev]'
```

Linux and macOS are supported; Windows is planned after v0.1.

## Quickstart

Run this from the repository root:

```python
import kittenlearn as kl
from kittenlearn import nn
from kittenlearn.linear_model import LogisticRegression
from kittenlearn.neural_network import EarlyStopping, NeuralNet
from kittenlearn.preprocessing import OneHotEncoder, SimpleImputer, StandardScaler

ds = kl.Dataset.from_csv("examples/data/heart.csv", target="disease")
ds = ds.split(test=0.2, val=0.1, seed=42).preprocess(
    SimpleImputer(strategy="median"), OneHotEncoder(), StandardScaler()
)

logreg = LogisticRegression().fit(ds)
net = NeuralNet(nn.mlp(hidden=[64, 32]))
net.fit(ds, epochs=100, callbacks=[EarlyStopping(patience=10)], verbose=0)

print(kl.compare([logreg, net], ds.val))  # choose a model here
print(logreg.evaluate(ds.test))  # and look at test once
logreg.save("heart.kl")
print(kl.load("heart.kl").predict(ds.test[:3]))
```

More scripts, one per model family and one with a hand-written training loop,
are in [examples/](examples). The CSV there is synthetic.

## The dataset comes first

A `Dataset` holds the features and the target, is split once, and fits its
preprocessing on the training rows only. Every model takes the same object:
`fit(ds)` trains on `ds.train` (networks also watch `ds.val`), and the fitted
model keeps the preprocessing, so `predict` accepts raw rows later.

Text labels are encoded for you, `predict` returns the original labels, and a
saved model carries its preprocessing with it.

## Guards

| If you | kitten-learn |
|---|---|
| fit a scaler or encoder on validation or test rows | raises `DataLeakageError` |
| preprocess before splitting, or split twice | raises `SplitError` |
| evaluate a model on the rows it trained on | raises `DataLeakageError` |
| evaluate on the same test split again | warns |
| have the same rows in train and test | warns with the count |
| have a class too rare to appear in every split | raises `SplitError` |
| pass missing values to a model that cannot use them | raises an error naming the column |
| pass columns in another order | raises `FeatureMismatchError` |
| train with a learning rate that blows up | raises `DivergenceError` |

The full list, with the test behind each promise, is in
[docs/GUARDS.md](docs/GUARDS.md).

## Coming from scikit-learn

Class and parameter names are the same. The differences:

| scikit-learn | kitten-learn |
|---|---|
| `train_test_split(X, y, stratify=y)` | `ds.split()`, stratified for classification |
| `make_pipeline(StandardScaler(), model)` | `ds.preprocess(StandardScaler())`, then `model.fit(ds)` |
| `model.fit(X_train, y_train)` | `model.fit(ds)`; `fit(X, y)` also works |
| `classification_report(y_test, model.predict(X_test))` | `model.evaluate(ds.test)` |
| `joblib.dump(model, path)` | `model.save(path)`, `kl.load(path)`, no pickle |
| `MLPClassifier(hidden_layer_sizes=(64, 32))` | `NeuralNet(nn.mlp(hidden=[64, 32]))` |
| closed-form or L-BFGS solvers | gradient descent: scale the features; `learning_rate` and `max_iter` matter |

## Benchmarks

`python benchmarks/run.py` (needs the `dev` extra, and PyTorch for the network
rows) compares kitten-learn with scikit-learn and PyTorch on seeded data, with
matching hyperparameters and one thread. These numbers are from a 4-vCPU Intel
Xeon at 2.60 GHz, Linux x86_64, with Python 3.13, NumPy 2.5.5, scikit-learn
1.10.0 and PyTorch 2.16.0 on the CPU; 10,000 rows (80% train), 20 features,
median of three runs.

| model | data | metric | kitten-learn | reference | fit ms | ref fit ms | predict ms | ref predict ms |
|---|---|---|---|---|---|---|---|---|
| LogisticRegression | binary | accuracy | 0.9115 | 0.9115 | 1133.6 | 6.9 | 0.3 | 0.2 |
| KNeighborsClassifier | binary | accuracy | 0.8055 | 0.8055 | 2.7 | 1.5 | 451.5 | 44.2 |
| DecisionTreeClassifier | binary | accuracy | 0.7475 | 0.7455 | 113.8 | 106.2 | 0.3 | 0.4 |
| LogisticRegression | multiclass | accuracy | 0.7855 | 0.7855 | 1812.6 | 19.4 | 0.4 | 0.3 |
| KNeighborsClassifier | multiclass | accuracy | 0.7075 | 0.7075 | 2.5 | 1.2 | 449.8 | 44.1 |
| DecisionTreeClassifier | multiclass | accuracy | 0.6155 | 0.6155 | 118.0 | 110.3 | 0.3 | 0.3 |
| LinearRegression | regression | R² | 0.8366 | 0.8366 | 306.7 | 3.1 | 0.1 | 0.1 |
| Ridge | regression | R² | 0.8366 | 0.8366 | 306.3 | 2.1 | 0.1 | 0.2 |
| KNeighborsRegressor | regression | R² | 0.6670 | 0.6670 | 1.8 | 0.3 | 442.0 | 43.6 |
| DecisionTreeRegressor | regression | R² | 0.6338 | 0.6336 | 110.7 | 80.7 | 0.3 | 0.3 |
| KMeans | multiclass | inertia per row | 17.0760 | 17.0760 | 323.9 | 53.7 | 0.3 | 0.3 |
| PCA (transform) | regression | variance kept | 0.2640 | 0.2640 | 3.5 | 1.3 | 0.3 | 0.2 |
| NeuralNet vs PyTorch | binary | accuracy | 0.9155 | 0.9185 | 801.7 | 3850.5 | 2.4 | 0.8 |
| NeuralNet vs PyTorch | multiclass | accuracy | 0.7725 | 0.7780 | 809.7 | 3869.2 | 2.4 | 0.8 |

- **Quality** matches scikit-learn to within 0.002 on every classical model. The
  network is within 0.006 of PyTorch, with different random weights and batches.
- **Linear models are much slower to fit** (about 100 times or more). They run
  1000 full-batch gradient steps where scikit-learn uses L-BFGS or a direct solve.
- **kNN prediction is about 10 times slower** than scikit-learn's brute force, and
  k-means fitting about 6 times slower.
- **The network trains several times faster than PyTorch here**, on a small model
  with batches of 32 on one CPU thread. This says nothing about large models or GPUs.

## Roadmap

| Milestone | Deliverable                                             | Status      |
| --------- | ------------------------------------------------------- | ----------- |
| M0        | C++ engine: autograd, classical estimators, optimizers  | Done        |
| M1        | Compiled library and Python bindings                    | Done        |
| M2        | `Dataset` with splitting and preprocessing              | Done        |
| M3        | Metrics and classical models                            | Done        |
| M4        | Neural networks on the same `Dataset`                   | Done        |
| M5        | Docs, examples and benchmarks                           | Done        |
| M6        | Wheels and PyPI release                                 | Not started |

The plan for v0.1 is in [docs/PLAN.md](docs/PLAN.md).

## Developing the engine

### Public headers

All supported headers live below `cpp/include/kittenlearn` and mirror their C++
namespaces:

```text
cpp/include/kittenlearn/
├── core/            # storage, shapes, dtype, device, RNG, split indices
├── autograd/        # gradient recording guard
├── kernels/         # CPU numeric kernel interface
├── classical/       # classifiers, regression, clustering, and PCA
├── datasets/        # synthetic data generators
├── detail/          # internal validation and distance helpers
├── metrics/         # classification and regression metrics
├── nn/              # layers, losses, and optimizers
├── preprocessing/   # NaN-aware column statistics
├── classical.hpp    # classical ML umbrella header
├── metrics.hpp      # metrics umbrella header
├── nn.hpp           # neural-network umbrella header
├── preprocessing.hpp # preprocessing umbrella header
└── kittenlearn.hpp     # complete public API
```

Prefer namespaced includes in new code:

```cpp
#include <kittenlearn/classical/knn.hpp>

kittenlearn::classical::KNNClassifier<> model(3);
model.fit(X_train, y_train, n_classes);
Eigen::VectorXi predictions = model.predict(X_test);
```

The engine uses `MatRM<T>` (row-major matrices) and `Eigen::Ref` inputs.
Numeric engines default to `float` and are instantiated for `float` and `double`.
Classifiers take `Labels` (int32 indices in `0..n_classes-1`) and an explicit
`n_classes` argument to `fit`. Encoding arbitrary labels belongs to the
Python front end. `predict_proba` returns one column per class; `predict` chooses
the largest probability, resolving ties toward the lowest class index.

| Estimator | Training | Inference |
| --- | --- | --- |
| KNNClassifier, DecisionTreeClassifier, LogisticRegression | `fit(X, y, n_classes)` | `predict(X)`, `predict_proba(X)` |
| LinearRegression, KNNRegressor, DecisionTreeRegressor | `fit(X, y)` | `predict(X)` |
| KMeans | `fit(X)`, `fit_predict(X)` | `predict(X)` |
| PCA | `fit(X)`, `fit_transform(X)` | `transform(X)` |

Logistic regression uses multinomial softmax cross-entropy, including the binary
case. Regression targets can have multiple output columns. KMeans uses k-means++
and `n_init` seeded restarts, retaining the lowest inertia. PCA accumulates
covariance in double and exposes `explained_variance_ratio()`. Each algorithm
exposes plain fitted `State` data with validated `set_state` for restoration.

`Tensor<T>` is a shared handle with private storage, lazy gradients, and N-D
shapes; numerical ops currently support at most two dimensions. `.eigen()` and
`.grad()` provide CPU maps. Create tensors with `requires_grad=true` to record
operations. `NoGradGuard` suppresses recording within its scope. `backward()`
accumulates leaf gradients; `zero_grad()` releases them. `nn::SGD` and `nn::Adam`
update parameters without clearing gradients. Layers use seeded Kaiming normal
initialization. `mse_loss`, `cross_entropy`, and `bce_with_logits` use fused kernels.
Datasets, splitting and preprocessing live in Python; the engine provides their
numeric kernels: seeded and stratified split indices, NaN-aware column
statistics, and the `make_blobs`, `make_moons`, `make_xor` and `make_regression`
generators in `kittenlearn::datasets`.

### Evaluation metrics

Accuracy and confusion matrices accept integer label vectors:

```cpp
double accuracy = kittenlearn::metrics::accuracy(y_true, y_pred);
auto confusion = kittenlearn::metrics::confusion_matrix(y_true, y_pred);
// confusion.labels holds the sorted union of true and predicted labels.
// confusion.counts(i, j) counts true label i predicted as label j.
```

MSE averages squared errors over all samples and output columns. R² computes
a score for each output column and returns their uniform average; it requires
at least two samples. Constant targets score 1 for perfect predictions and 0
otherwise. Negative R² values are valid. `class_scores` gives per-class
precision, recall and F1, `roc_auc` and `roc_auc_ovr` count tied scores as one
half, and `mean_absolute_error` and `root_mean_squared_error` average over
outputs like scikit-learn.

### Prerequisites

    brew install cmake

Eigen and Catch2 are downloaded by CMake on the first configure.

### Build & run

    mkdir build && cd build
    cmake .. -DKITTENLEARN_BUILD_TESTS=ON
    make
    ctest --output-on-failure
