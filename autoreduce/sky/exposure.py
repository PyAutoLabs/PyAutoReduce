"""
The sky level of one calibrated HST exposure chip, measured on the chip.

Why measure it: the per-exposure frame products and the frame ePSF need the
blank-sky level of each native chip, and the ``MDRIZSKY`` keyword in a
calibrated file is not it. Measured on slacs1430+4105 WFC3/IR F160W
(drizzlepac 3.11, stsci.skypac 1.0.12, spherical_geometry 1.4):

- The ``MDRIZSKY`` in the files is the one MAST's own pipeline wrote. Its
  MDRIZTAB (``3562021pi_mdz``) runs WFC3/IR with ``skymethod="match"``,
  which records only each exposure's offset from the faintest one (that one
  gets 0): 0.096, 0.013, 0.014 and 0.000 e-/s here, against a blank sky of
  0.44-0.54 e-/s.
- The library's own AstroDrizzle run does not write ``MDRIZSKY`` back into
  its inputs: on copies with the keyword removed, a full science drizzle
  left it absent, and six logged library science drizzles of the slacs1430 files
  left MAST's values in place.
- The mosaic's sky is near zero for a different reason. The library asks
  for ``"globalmin+match"``, but the matching step raises inside
  stsci.skypac (``'SphericalPolygon' object has no attribute
  'iter_polygons_flat'``) and drizzlepac falls back to ``"globalmin"``
  (its log says 'Reverting sky computation'). Every exposure then has the
  same global minimum, 0.450 e-/s, subtracted in memory before drizzling,
  so the mosaic's sky is close to zero, and the noise model measures the
  remaining pedestal (exposure c3q's extra 0.09 e-/s, averaged in).

So the frame products measure the sky directly, the way the F160W
exposure-level project (``reduce_hst_f160w``, ``flt_imaging.py``) does: a
sigma-clipped median (2.5 sigma, 10 iterations) of the chip's good pixels
outside a radius about the target, here with detected sources masked too.
"""

from typing import Dict, Optional, Tuple

import numpy as np

from ..noise.rms import InsufficientBlankSkyError, blank_sky_mask

# Pixels nearer the target than this are never sky. The F160W project measured
# its sky 15-45 arcsec from the lens: closer in (8-20 arcsec) the lens wings
# read about 0.025 e-/s high on WFC3/IR.
EXCLUDE_RADIUS_ARCSEC = 15.0

SIGMA = 2.5
MAXITERS = 10

# Fewer sky pixels than this is a measurement nobody should trust.
MIN_SKY_PIXELS = 1000

METHOD = (
    "sigma-clipped median (2.5 sigma, 10 iterations) of DQ-good chip pixels "
    "outside the target exclusion radius, detected sources masked "
    "(3-sigma segmentation dilated by 5 px)"
)


class InsufficientSkyPixelsError(InsufficientBlankSkyError):
    """Too few good, source-free pixels on a chip to measure its sky."""


def measure_chip_sky(
    sci: np.ndarray,
    dq: Optional[np.ndarray] = None,
    err: Optional[np.ndarray] = None,
    target_xy: Optional[Tuple[float, float]] = None,
    exclude_radius_pix: float = 0.0,
    good_bits: int = 0,
    mask_sources: bool = True,
    min_pixels: int = MIN_SKY_PIXELS,
) -> Dict:
    """
    The blank-sky level of one full chip, in the chip's own data units.

    Parameters
    ----------
    sci
        The chip's full SCI array (not a cutout: a cutout about the target is
        mostly target light).
    dq
        The chip's DQ array. A pixel with any DQ bit outside ``good_bits`` is
        not sky. ``None`` means no DQ.
    err
        The chip's ERR array. Pixels with non-finite or non-positive ERR are
        not sky. ``None`` skips the check.
    target_xy
        The target's (x, y) pixel position on the chip, 0-based. With
        ``exclude_radius_pix`` it removes a disc of pixels about the target.
    exclude_radius_pix
        Radius of that disc in chip pixels.
    good_bits
        DQ bits that still count as good (0: any nonzero DQ is bad, the frame
        products' own HST rule).
    mask_sources
        Mask detected sources (:func:`autoreduce.noise.rms.blank_sky_mask`)
        before clipping.
    min_pixels
        Raise :class:`InsufficientSkyPixelsError` if fewer sky pixels remain.

    Returns
    -------
    ``{"level", "scatter", "n_pixels", "method"}``: the clipped median, the
    clipped standard deviation, the number of pixels that entered the clip
    and a one-line description of the method.
    """
    from astropy.stats import sigma_clipped_stats

    sci = np.asarray(sci, dtype=float)
    if sci.ndim != 2:
        raise ValueError(f"sci must be 2D, got shape {sci.shape}")
    valid = np.isfinite(sci)
    if dq is not None:
        dq = np.asarray(dq)
        if dq.shape != sci.shape:
            raise ValueError(f"shape mismatch: dq {dq.shape} vs sci {sci.shape}")
        valid &= (dq.astype(np.int64) & ~int(good_bits)) == 0
    if err is not None:
        err = np.asarray(err, dtype=float)
        if err.shape != sci.shape:
            raise ValueError(f"shape mismatch: err {err.shape} vs sci {sci.shape}")
        valid &= np.isfinite(err) & (err > 0.0)
    if target_xy is not None and exclude_radius_pix > 0.0:
        yy, xx = np.indices(sci.shape)
        r = np.hypot(xx - float(target_xy[0]), yy - float(target_xy[1]))
        valid &= r > float(exclude_radius_pix)

    if int(valid.sum()) < min_pixels:
        raise InsufficientSkyPixelsError(
            f"only {int(valid.sum())} good pixels outside {exclude_radius_pix:.0f} px "
            f"of the target on a {sci.shape} chip (need {min_pixels}) - the "
            "sky cannot be measured"
        )

    sky = valid
    if mask_sources:
        sky = valid & ~blank_sky_mask(sci, valid)
    n_pixels = int(sky.sum())
    if n_pixels < min_pixels:
        raise InsufficientSkyPixelsError(
            f"only {n_pixels} source-free good pixels on a {sci.shape} chip "
            f"(need {min_pixels}) - the sky cannot be measured"
        )

    _, median, std = sigma_clipped_stats(sci[sky], sigma=SIGMA, maxiters=MAXITERS)
    return {
        "level": float(median),
        "scatter": float(std),
        "n_pixels": n_pixels,
        "method": METHOD if mask_sources else METHOD.split(", detected")[0],
    }


def hst_chip_sky(hdul, extver: int, target_xy, native_scale: float) -> Dict:
    """
    :func:`measure_chip_sky` for one SCI chip of an open HST calibrated file
    (``_flt``/``_flc``), with the frame products' DQ rule (any nonzero bit is
    bad) and :data:`EXCLUDE_RADIUS_ARCSEC` about ``target_xy``. Adds the
    chip's ``MDRIZSKY`` (``None`` if absent) for the record.
    """
    hdr = hdul["SCI", extver].header
    try:
        err = hdul["ERR", extver].data
    except KeyError:
        err = None
    record = measure_chip_sky(
        hdul["SCI", extver].data,
        dq=hdul["DQ", extver].data,
        err=err,
        target_xy=target_xy,
        exclude_radius_pix=EXCLUDE_RADIUS_ARCSEC / float(native_scale),
    )
    record["exclude_radius_arcsec"] = EXCLUDE_RADIUS_ARCSEC
    record["mdrizsky"] = float(hdr["MDRIZSKY"]) if "MDRIZSKY" in hdr else None
    return record
