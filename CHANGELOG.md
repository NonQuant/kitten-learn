# Changelog

## 0.2.0

### Added

- `kl.wrap` fits a model from scikit-learn, XGBoost or any library with `fit`
  and `predict` on a `Dataset`, with the same metrics and guards as our models.
- `compare` also takes a model that was fitted without `kl.wrap`.
- `Report.notes`, printed below the table.

### Guards

- A model fitted elsewhere is marked `training rows not checked`.

## 0.1.0

The first release.

### Added

- `Dataset`, built from arrays, pandas, CSV or torch tensors, split once, with
  preprocessing fitted on the training rows only.
- `load_heart`, `make_blobs`, `make_moons`, `make_regression` and `make_xor`.
- Preprocessing: `SimpleImputer`, `OneHotEncoder`, `StandardScaler`,
  `MinMaxScaler`.
- Models: `LinearRegression`, `Ridge`, `LogisticRegression`,
  `KNeighborsClassifier`, `KNeighborsRegressor`, `DecisionTreeClassifier`,
  `DecisionTreeRegressor`, `KMeans`, `PCA`.
- Neural networks: `NeuralNet` with `EarlyStopping`, callbacks and history;
  `nn` layers and losses, `SGD` and `Adam`, and an autograd `Tensor` for
  hand-written training loops.
- Metrics, `evaluate`, `compare`, and `save` and `load` without pickle.

### Guards

kitten-learn stops or warns about these mistakes; each is tested.

- Preprocessing is fitted on the training rows only.
- A dataset is split once, and preprocessing needs a split.
- `fit` never reads the test rows.
- Duplicate rows across train and test are reported.
- Classification splits are stratified and keep every class.
- Labels are encoded in one place.
- Inputs are validated at one gate.
- Models refuse mismatched columns, and splits preprocessed differently.
- A model or step that is not fitted refuses to run.
- The caller's data is never changed.
- Results are reproducible from a seed.
- Diverging training is an error.
- The task type is never guessed when it is ambiguous.
- Saved models are complete, and loading them runs no code.
- Evaluating on the training split is refused, and reusing the test split warns.
  Part of the training split, or other data that repeats its rows, is not
  detected.
- Missing values must be allowed explicitly.
- Preprocessing travels with the model.

The public API is every name exported by the `kittenlearn` package and its
subpackages.
