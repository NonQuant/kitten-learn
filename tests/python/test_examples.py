import runpy
from pathlib import Path

import numpy as np
import pytest

import kittenlearn as kl

pytest.importorskip("pandas")
EXAMPLES = Path(__file__).parents[2] / "examples"


@pytest.fixture(autouse=True)
def in_empty_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def test_showcase_runs_and_the_net_beats_chance():
    names = runpy.run_path(str(EXAMPLES / "showcase.py"))
    test, net = names["ds"].test, names["net"]
    majority = max(np.mean(test.y == label) for label in names["ds"].classes_)
    assert np.mean(net.predict(test) == test.y) > majority + 0.1
    loaded = kl.load("heart_mlp.kl", module=names["MLP"](12, 2))
    np.testing.assert_array_equal(loaded.predict(test), net.predict(test))


@pytest.mark.parametrize(
    "script", sorted(EXAMPLES.glob("*.py")), ids=lambda path: path.stem
)
def test_example_runs_and_stays_short(script):
    runpy.run_path(str(script))
    if script.name != "showcase.py":
        assert len(script.read_text().splitlines()) < 60


def test_readme_quickstart_runs_as_written():
    root = EXAMPLES.parent
    readme = (root / "README.md").read_text()
    quickstart = readme.split("## Quickstart")[1].split("```python\n")[1]
    code = quickstart.split("```")[0]
    path = "examples/data/heart.csv"
    assert path in code
    exec(code.replace(path, str(root / path)), {})
