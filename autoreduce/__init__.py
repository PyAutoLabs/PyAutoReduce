"""
autoreduce — data reduction of HST (and future JWST/other) imaging into
modeling-ready datasets for PyAutoLens and PyAutoGalaxy.

The pipeline turns archival exposures into the per-lens products the modeling
stack loads via ``al.Imaging.from_fits``: ``data.fits``, ``noise_map.fits``,
``psf.fits`` and ``psf_full.fits``, plus a ``reduction.json`` provenance record
and its two human companions, ``reduction.png`` and ``reduction.md``
(:func:`autoreduce.report`).

Status: design phase — see ``docs/design/hst_acs_pipeline.md`` for the HST/ACS
pipeline design and ``docs/design/roadmap.md`` for what comes after.
"""

from importlib.metadata import version as _version, PackageNotFoundError

try:
    # The distribution is `pyautoreduce`; the import package is `autoreduce`
    # (PyAutoReduce#71). Looking up "autoreduce" here would resolve to the
    # unrelated PyPI project of that name when it happens to be installed, and
    # fall back to "0.0.dev0" when it is not.
    __version__ = _version("pyautoreduce")
except PackageNotFoundError:
    __version__ = "0.0.dev0"

from .target import TargetSpec
from .pipeline import reduce_target

# Rebinds the ``autoreduce.maturity`` attribute to the reader function; import
# the module's helpers with ``from autoreduce.maturity import ...``.
from .maturity import maturity

# Same pattern: ``autoreduce.report`` is the function that writes a dataset's
# reduction.png and reduction.md (matplotlib is imported only when it runs).
from .report import report
