import tomllib
from pathlib import Path

import astroreduce


def test_version_matches_pyproject():
    """__version__ and pyproject.toml are bumped together."""
    pyproject = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    assert astroreduce.__version__ == pyproject["project"]["version"]
