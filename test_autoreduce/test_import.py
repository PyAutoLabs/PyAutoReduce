import autoreduce


def test_import():
    assert autoreduce.__version__


def test_subpackages_import():
    from autoreduce import acquire, align, drizzle, noise, psf, package, instruments

    for module in (acquire, align, drizzle, noise, psf, package, instruments):
        assert module.__doc__


def _import_with(prelude):
    """Import autoreduce in a fresh interpreter, after running ``prelude``."""
    import subprocess
    import sys

    code = f"import sys, types\n{prelude}\nimport autoreduce\nprint('imported', autoreduce.__version__)"
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def test_import_works_without_autonerves():
    result = _import_with("sys.modules['autonerves'] = None")
    assert result.returncode == 0, result.stderr
    assert "imported" in result.stdout


def test_import_runs_the_workspace_version_check_when_autonerves_is_installed():
    result = _import_with(
        "stub = types.ModuleType('autonerves')\n"
        "stub.check_version = lambda version: print('checked', version)\n"
        "sys.modules['autonerves'] = stub"
    )
    assert result.returncode == 0, result.stderr
    checked, imported = result.stdout.split("\n")[:2]
    assert checked.replace("checked", "imported") == imported
