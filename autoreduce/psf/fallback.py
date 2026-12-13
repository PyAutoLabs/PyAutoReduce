"""
Tier-2 model PSF (design doc stage 5): the PSF from a model rather than the
field's own stars, made drizzle-consistent by drizzling it through the same
exposures and keywords as the science mosaic.

HST (ACS/WFC, WFC3/UVIS, WFC3/IR): the STScI HST1PASS library PSF
(:mod:`autoreduce.psf.stdpsf`, ``psf_backend="stdpsf"``), focus-fitted per
exposure on ACS/WFC. Every other instrument has no tier-2 library here and
stops hard: a reduction never degrades silently to a different PSF.
"""

from typing import Dict, Tuple

import numpy as np


class ModelPSFUnavailableError(NotImplementedError):
    """No tier-2 back-end for this instrument; the caller must not degrade silently."""


def model_psf(exposures, spec, adapter, header, work_dir, **kwargs) -> Tuple[np.ndarray, np.ndarray, Dict, Dict]:
    """
    ``(psf, psf_full, record, native)`` from the instrument's tier-2 library
    (see :func:`autoreduce.psf.stdpsf.build_stdpsf` for ``kwargs`` and
    ``native``); :class:`ModelPSFUnavailableError` when there is none.
    """
    from . import stdpsf

    key = getattr(adapter, "key", None)
    if key not in stdpsf.SUPPORTED_INSTRUMENTS:
        raise ModelPSFUnavailableError(
            f"tier-2 model PSF requested for {spec.name} ({key}, {spec.filter_name}) but no "
            f"model-PSF library exists for this instrument (STScI library PSFs: "
            f"{', '.join(stdpsf.SUPPORTED_INSTRUMENTS)}); this is a hard stop, not a warning"
        )
    return stdpsf.build_stdpsf(exposures, spec, adapter, header, work_dir, **kwargs)
