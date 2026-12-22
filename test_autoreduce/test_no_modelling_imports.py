"""
PyAutoReduce writes FITS datasets that modelling codes read; it never imports
them (rule R2 of the data-reduction epic, PyAutoReduce#102).

This test parses every Python file under the library, its scripts, its tests
and any remaining prototypes, and fails if one imports autolens, autogalaxy,
autoarray or autofit, at any depth (module level, inside a function, or under
a try/except). Downstream fits of PyAutoReduce products live in
autolens_workspace_test `scripts/imaging/data_preparation/reduce_parity/`.
`autonerves` is allowed, as an optional extra (ruling D4, PyAutoReduce#161).
"""

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

SCANNED_DIRS = ("autoreduce", "scripts", "test_autoreduce", "prototypes")

BANNED = ("autolens", "autogalaxy", "autoarray", "autofit")


def _python_files():
    for name in SCANNED_DIRS:
        folder = REPO / name
        if folder.is_dir():
            yield from sorted(folder.rglob("*.py"))


def banned_imports(source: str) -> list:
    """Return (line, module) for every banned import in ``source``."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules = [node.module]
        else:
            continue
        for module in modules:
            if module.split(".")[0] in BANNED:
                found.append((node.lineno, module))
    return found


@pytest.mark.parametrize(
    "source, expected",
    [
        ("import autolens as al", ["autolens"]),
        ("import autoarray.plot as aplt", ["autoarray.plot"]),
        ("from autogalaxy import Galaxy", ["autogalaxy"]),
        ("def f():\n    try:\n        import autofit\n    except ImportError:\n        pass", ["autofit"]),
        ("import autonerves", []),
        ("import autoreduce.noise", []),
        ("from . import autolens", []),
        ("import autolensing_helper", []),
    ],
)
def test_banned_imports_detects_only_the_four_packages(source, expected):
    assert [module for _, module in banned_imports(source)] == expected


def test_no_modelling_imports():
    files = list(_python_files())
    assert files, "no Python files found to scan"

    offenders = [
        f"{path.relative_to(REPO)}:{line}: import {module}"
        for path in files
        for line, module in banned_imports(path.read_text(encoding="utf-8"))
    ]

    assert not offenders, (
        "PyAutoReduce must not import autolens, autogalaxy, autoarray or "
        "autofit (PyAutoReduce#102). Offending imports:\n" + "\n".join(offenders)
    )
