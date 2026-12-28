import re
from importlib.metadata import version
from pathlib import Path

import kittenlearn


def test_version_matches_the_installed_distribution():
    assert kittenlearn.__version__ == version("kitten-learn")


def test_version_from_git_is_one_that_pypi_accepts():
    release = r"\d+\.\d+(\.\d+)?((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?"
    assert re.fullmatch(release, kittenlearn.__version__)


def test_star_import_does_not_leak_the_extension_module():
    namespace = {}
    exec("from kittenlearn import *", namespace)
    assert "_core" not in namespace


def test_readme_links_work_outside_the_repository():
    # PyPI shows the README, where a relative link leads nowhere.
    readme = (Path(__file__).parents[2] / "README.md").read_text()
    targets = re.findall(r"\]\(([^)]+)\)", readme)
    assert targets
    assert all(target.startswith(("https://", "#")) for target in targets)
