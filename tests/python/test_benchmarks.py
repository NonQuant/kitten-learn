import runpy
import sys
from pathlib import Path

import pytest

pytest.importorskip("sklearn")
BENCHMARKS = Path(__file__).parents[2] / "benchmarks"


@pytest.fixture
def benchmarks(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    yield runpy.run_path(str(BENCHMARKS / "run.py"))
    sys.modules.pop("seeded_data", None)


def test_every_model_gets_a_row_comparable_to_its_reference(benchmarks, capsys):
    benchmarks["main"](["--rows", "300", "--repeats", "1"])
    table = [line for line in capsys.readouterr().out.splitlines() if line[:1] == "|"]
    models = {line.split("|")[1].strip() for line in table[2:]}
    assert {"LogisticRegression", "Ridge", "KMeans", "PCA (transform)"} <= models
    assert all(line.count("|") == 10 for line in table)


def test_a_rows_argument_that_is_not_a_number_is_refused(benchmarks):
    with pytest.raises(SystemExit):
        benchmarks["main"](["--rows", "many"])
