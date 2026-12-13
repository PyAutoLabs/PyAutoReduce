"""Suite-wide fixtures."""

import pytest


@pytest.fixture(autouse=True)
def _no_gaia_network(monkeypatch):
    """No test queries Gaia: route A's star identity reads only a cache."""
    monkeypatch.setenv("AUTOREDUCE_OFFLINE", "1")
