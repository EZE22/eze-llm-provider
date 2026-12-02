"""Tests for the eze_llm_provider package itself."""

import tomllib
from pathlib import Path

import eze_llm_provider

# Path to pyproject.toml, found from this test file's location
# so the test works no matter which folder pytest is run from.
PYPROJECT_PATH = Path(__file__).parent.parent / "pyproject.toml"


def test_version_matches_pyproject() -> None:
    """The package version must match the version in pyproject.toml.

    Protects builds that pin a Git tag: the tag, pyproject.toml and the
    version the package reports must all agree, or logs will mislead.
    """
    with PYPROJECT_PATH.open("rb") as file:
        pyproject = tomllib.load(file)

    assert eze_llm_provider.__version__ == pyproject["project"]["version"]


def test_package_ships_type_marker() -> None:
    """The package must include a py.typed marker file.

    Protects every build that runs mypy: without this file, mypy treats
    the whole package as untyped and stops checking calls into it.
    """
    marker = Path(eze_llm_provider.__file__).parent / "py.typed"

    assert marker.exists()
