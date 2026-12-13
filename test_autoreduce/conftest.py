"""Suite-wide fixtures."""

import pytest


@pytest.fixture(autouse=True)
def _no_gaia_network(monkeypatch):
    """No test queries Gaia: route A's star identity reads only a cache."""
    monkeypatch.setenv("AUTOREDUCE_OFFLINE", "1")


@pytest.fixture(autouse=True)
def _no_stdpsf_download(monkeypatch):
    """No test downloads an STScI library PSF file (the HST default route, #117)."""
    from autoreduce.psf import stdpsf

    def refuse(url, dest, timeout=120.0):
        raise AssertionError(f"a test tried to download {url}")

    monkeypatch.setattr(stdpsf, "_download", refuse)
