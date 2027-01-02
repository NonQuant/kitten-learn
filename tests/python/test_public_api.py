import pytest

# The documented names of each package; adding one is a deliberate change here.
PUBLIC = {
    "kittenlearn": (
        "Dataset Tensor __version__ compare load manual_seed nn no_grad optim wrap"
    ),
    "kittenlearn.cluster": "KMeans",
    "kittenlearn.datasets": (
        "Dataset Split load_heart make_blobs make_moons make_regression make_xor"
    ),
    "kittenlearn.decomposition": "PCA",
    "kittenlearn.exceptions": (
        "DataError DataLeakageError DivergenceError DuplicateRowsWarning "
        "FeatureMismatchError FormatVersionError KittenLearnError "
        "KittenLearnWarning NaNError NaNNotSupportedError NotFittedError "
        "RepeatedTestEvaluationWarning ShapeError SplitError TaskMismatchError"
    ),
    "kittenlearn.linear_model": "LinearRegression LogisticRegression Ridge",
    "kittenlearn.metrics": (
        "Report accuracy_score confusion_matrix f1_score mean_absolute_error "
        "mean_squared_error precision_score r2_score recall_score roc_auc_score "
        "root_mean_squared_error"
    ),
    "kittenlearn.neighbors": "KNeighborsClassifier KNeighborsRegressor",
    "kittenlearn.neural_network": "Callback EarlyStopping History NeuralNet",
    "kittenlearn.nn": (
        "BCEWithLogitsLoss CrossEntropyLoss Linear MLPBuilder MSELoss Module "
        "Parameter ReLU Sequential Sigmoid Tanh functional manual_seed mlp"
    ),
    "kittenlearn.nn.functional": "log_softmax relu sigmoid softmax tanh",
    "kittenlearn.optim": "Adam Optimizer SGD",
    "kittenlearn.preprocessing": (
        "MinMaxScaler OneHotEncoder SimpleImputer StandardScaler"
    ),
    "kittenlearn.tree": "DecisionTreeClassifier DecisionTreeRegressor",
    "kittenlearn.utils": "check_X_y check_array check_is_fitted",
}


@pytest.mark.parametrize("package", PUBLIC)
def test_star_import_gives_exactly_the_documented_names(package):
    namespace = {}
    exec(f"from {package} import *", namespace)
    namespace.pop("__builtins__")
    assert sorted(namespace) == sorted(PUBLIC[package].split())


@pytest.mark.parametrize("package", PUBLIC)
def test_no_private_name_is_exported(package):
    private = [
        name
        for name in PUBLIC[package].split()
        if name.startswith("_") and name != "__version__"
    ]
    assert private == []
