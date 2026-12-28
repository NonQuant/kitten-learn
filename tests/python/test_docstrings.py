import importlib
import inspect

import pytest

PACKAGES = (
    "kittenlearn",
    "kittenlearn.cluster",
    "kittenlearn.datasets",
    "kittenlearn.decomposition",
    "kittenlearn.linear_model",
    "kittenlearn.metrics",
    "kittenlearn.neighbors",
    "kittenlearn.neural_network",
    "kittenlearn.nn",
    "kittenlearn.nn.functional",
    "kittenlearn.optim",
    "kittenlearn.preprocessing",
    "kittenlearn.tree",
    "kittenlearn.utils",
)


def public_objects(package):
    module = importlib.import_module(package)
    names = getattr(module, "__all__", None) or [
        name
        for name, value in vars(module).items()
        if not name.startswith("_") and getattr(value, "__module__", None) == package
    ]
    for name in names:
        value = getattr(module, name)
        if inspect.isclass(value) or inspect.isfunction(value):
            yield f"{package}.{name}", value


@pytest.mark.parametrize("package", PACKAGES)
def test_every_public_class_and_function_has_a_docstring(package):
    missing = [name for name, value in public_objects(package) if not value.__doc__]
    assert missing == []
