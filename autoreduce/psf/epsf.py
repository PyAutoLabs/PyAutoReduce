"""
Tier-1 empirical ePSF (design doc stage 5): Anderson & King-style effective
PSF built from selected stars on the drizzled mosaic via photutils.

Emits the two modeling kernels — compact (`psf.fits`) and extended
(`psf_full.fits`) — odd-shaped, centred, unit-normalised, plus diagnostics
for the provenance record. If too few stars survive selection the build
fails loudly; tier 2 (model-PSF fallback) is a deliberate choice recorded in
provenance, never a silent degradation.
"""

from typing import Dict, Tuple

import numpy as np

MIN_STARS = 8


class InsufficientStarsError(RuntimeError):
    """Tier 1 is not viable for this field; choose tier 2 explicitly."""


def normalise_kernel(psf: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """Centre-crop to the requested odd shape and normalise to unit sum."""
    if any(s % 2 == 0 for s in shape):
        raise ValueError(f"kernel shape must be odd: {shape}")
    ny, nx = psf.shape
    cy, cx = ny // 2, nx // 2
    hy, hx = shape[0] // 2, shape[1] // 2
    if hy > cy or hx > cx:
        raise ValueError(f"requested shape {shape} exceeds built PSF {psf.shape}")
    cut = psf[cy - hy : cy + hy + 1, cx - hx : cx + hx + 1].astype(np.float64)
    total = cut.sum()
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("PSF kernel has non-positive total flux")
    return cut / total


def build_epsf(
    sci: np.ndarray,
    stars_table,
    psf_shape: Tuple[int, int],
    psf_full_shape: Tuple[int, int],
    oversampling: int = 2,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Build the ePSF and return (psf, psf_full, diagnostics)."""
    from astropy.nddata import NDData
    from astropy.table import Table
    from photutils.psf import EPSFBuilder, extract_stars

    if stars_table is None or len(stars_table) < MIN_STARS:
        n = 0 if stars_table is None else len(stars_table)
        raise InsufficientStarsError(
            f"{n} usable stars (< {MIN_STARS}); tier 1 ePSF is not viable — "
            f"select tier 2 (model PSF) explicitly"
        )

    positions = Table(
        {"x": stars_table["xcentroid"], "y": stars_table["ycentroid"]}
    )
    # Extraction window comfortably larger than the extended kernel — the
    # +20 pad gives EPSFBuilder's recentering iterations room; with only +10,
    # drifting stars trip a photutils 2.3 internal crash (malformed
    # overlap_slices) instead of its designed warn-and-skip handling.
    size = max(psf_full_shape) + 20
    if size % 2 == 0:
        size += 1
    stars = extract_stars(NDData(sci), positions, size=size)

    # Reject stars whose window contains non-finite pixels (coverage edges,
    # DQ holes — routine in JWST mosaics): EPSFBuilder's fitter refuses NaN.
    from photutils.psf import EPSFStars

    stars = EPSFStars([s for s in stars.all_stars if np.isfinite(s.data).all()])

    # The stamps still carry the mosaic's local sky pedestal (star finding
    # subtracts a global median for detection only). Left in, it enters the
    # ePSF and normalise_kernel divides by a sum that is mostly pedestal
    # (PyAutoReduce#98). The annulus lies outside the extended kernel, so no
    # kernel pixel is used to estimate the level it is corrected by.
    annulus = (max(psf_full_shape) // 2 + 1, size // 2)
    stars, levels = subtract_local_background(stars, *annulus)

    # Detection cuts (sharpness, roundness) still pass compact galaxies, which
    # broaden the stacked core (PyAutoReduce#98: on slacs0946+1006 the
    # per-stamp FWHM has a tail to twice the stellar value). Keep the stellar
    # locus only.
    n_before_size_cut = len(stars)
    stars, size_cut = reject_extended_stars(stars, psf_shape)

    # extract_stars drops stars whose window overruns the mosaic edge and the
    # finite, annulus and size cuts above drop more, so the minimum-star
    # contract must be re-checked on what actually survived.
    if len(stars) < MIN_STARS:
        raise InsufficientStarsError(
            f"{len(stars)} stars survived cutout extraction + finite-window "
            f"+ background-annulus + stellar-size cuts (< {MIN_STARS}); tier 1 "
            f"ePSF is not viable — select tier 2 (model PSF) explicitly"
        )

    builder = EPSFBuilder(oversampling=oversampling, maxiters=10, progress_bar=False)
    epsf_model, fitted = builder(stars)

    # Evaluate the oversampled model back onto the native mosaic pixel grid.
    full = _evaluate_native(epsf_model, psf_full_shape)
    psf_full = normalise_kernel(full, psf_full_shape)
    psf = normalise_kernel(full, psf_shape)

    diagnostics = {
        "method": "epsf-tier1",
        "n_stars_used": int(len(fitted)),
        "oversampling": oversampling,
        "local_background": {
            "annulus_pix": [int(annulus[0]), int(annulus[1])],
            "median_level": float(np.median(levels)),
        },
        "stellar_size_cut": {
            **size_cut,
            "n_rejected": int(n_before_size_cut - len(stars)),
        },
        **fit_moffat_fwhm(psf),
    }
    return psf, psf_full, diagnostics


def subtract_local_background(stars, r_in: float, r_out: float, min_pixels: int = 50):
    """
    Subtract each star stamp's local sky level before the ePSF is built.

    The level is the 3-sigma-clipped median of the stamp's finite pixels with
    ``r_in <= r < r_out`` from the star's cutout centre; clipping rejects
    neighbouring sources in the annulus. Each star is rebuilt from the
    subtracted stamp so photutils' flux estimate is also pedestal-free.
    Stars with fewer than ``min_pixels`` usable annulus pixels are dropped.

    Returns ``(EPSFStars, levels)``.
    """
    from astropy.stats import sigma_clipped_stats
    from photutils.psf import EPSFStar, EPSFStars

    kept, levels = [], []
    for star in stars.all_stars:
        data = np.asarray(star.data, dtype=np.float64)
        yy, xx = np.indices(data.shape)
        cx, cy = star.cutout_center
        r = np.hypot(xx - cx, yy - cy)
        ring = data[(r >= r_in) & (r < r_out) & np.isfinite(data)]
        if ring.size < min_pixels:
            continue
        _, level, _ = sigma_clipped_stats(ring, sigma=3.0)
        kept.append(
            EPSFStar(
                data - level,
                weights=star.weights,
                cutout_center=star.cutout_center,
                origin=star.origin,
                wcs_large=star.wcs_large,
                id_label=star.id_label,
            )
        )
        levels.append(float(level))
    return EPSFStars(kept), np.asarray(levels, dtype=np.float64)


def _evaluate_native(epsf_model, shape: Tuple[int, int]) -> np.ndarray:
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    return epsf_model.evaluate(
        xx, yy, flux=1.0, x_0=shape[1] // 2, y_0=shape[0] // 2
    )


def reject_extended_stars(stars, box_shape: Tuple[int, int], nsigma: float = 3.0):
    """
    Keep only stamps on the stellar size locus.

    Each stamp's FWHM comes from :func:`fit_moffat_fwhm` on a ``box_shape``
    box at its cutout centre. Stars are the narrowest sources in the field,
    so the locus is estimated from the narrower half of the sample: its
    median ``m`` and robust scatter ``s = 1.4826 MAD`` (floored at 5 % of
    ``m`` so a perfectly uniform sample is not cut to nothing). Stamps wider
    than ``m + nsigma * s``, or whose fit fails, are rejected.

    Returns ``(EPSFStars, record)`` with the locus and the cut in the record.
    """
    from photutils.psf import EPSFStars

    all_stars = list(stars.all_stars)
    hy, hx = box_shape[0] // 2, box_shape[1] // 2
    fwhm = np.full(len(all_stars), np.nan)
    for i, star in enumerate(all_stars):
        data = np.asarray(star.data, dtype=np.float64)
        cx, cy = (int(round(c)) for c in star.cutout_center)
        if cy - hy < 0 or cx - hx < 0 or cy + hy >= data.shape[0] or cx + hx >= data.shape[1]:
            continue
        fwhm[i] = fit_moffat_fwhm(data[cy - hy : cy + hy + 1, cx - hx : cx + hx + 1])["fwhm_pix"]

    finite = np.sort(fwhm[np.isfinite(fwhm)])
    if finite.size == 0:
        return EPSFStars([]), {"locus_fwhm_pix": float("nan"), "max_fwhm_pix": float("nan")}
    narrow = finite[: max(1, finite.size // 2)]
    locus = float(np.median(narrow))
    scatter = max(1.4826 * float(np.median(np.abs(narrow - locus))), 0.05 * locus)
    limit = locus + nsigma * scatter
    kept = [s for s, w in zip(all_stars, fwhm) if np.isfinite(w) and w <= limit]
    return EPSFStars(kept), {
        "locus_fwhm_pix": locus,
        "max_fwhm_pix": float(limit),
        "nsigma": float(nsigma),
    }


def fit_moffat_fwhm(psf: np.ndarray) -> Dict[str, float]:
    """
    FWHM and shape of a kernel from an elliptical 2D Moffat least-squares fit.

    Free centre, amplitude, two scale radii, position angle, beta and a
    constant offset. ``fwhm_pix`` is the geometric mean of the major and minor
    FWHM, continuous rather than snapped to the pixel grid; ``ellipticity`` is
    ``1 - minor / major``. A failed fit gives NaN entries — a diagnostic, never
    a reason to abort the reduction.
    """
    from scipy.optimize import least_squares

    keys = ("fwhm_pix", "fwhm_major_pix", "fwhm_minor_pix", "ellipticity", "moffat_beta")
    ny, nx = psf.shape
    yy, xx = np.indices(psf.shape, dtype=np.float64)
    data = np.asarray(psf, dtype=np.float64)
    peak = float(np.nanmax(data))
    if not np.isfinite(peak) or peak <= 0.0:
        return {k: float("nan") for k in keys}

    def model(p):
        amp, x0, y0, ax, ay, theta, beta, const = p
        c, s = np.cos(theta), np.sin(theta)
        u = (c * (xx - x0) + s * (yy - y0)) / ax
        v = (-s * (xx - x0) + c * (yy - y0)) / ay
        return amp * (1.0 + u * u + v * v) ** (-beta) + const

    p0 = [peak, (nx - 1) / 2, (ny - 1) / 2, 1.5, 1.5, 0.0, 2.5, 0.0]
    lo = [0.0, 0.0, 0.0, 0.05, 0.05, -np.pi, 0.5, -peak]
    hi = [10.0 * peak, nx - 1.0, ny - 1.0, float(max(nx, ny)), float(max(nx, ny)), np.pi, 20.0, peak]
    try:
        fit = least_squares(lambda p: (model(p) - data).ravel(), p0, bounds=(lo, hi))
    except (ValueError, RuntimeError):
        return {k: float("nan") for k in keys}
    if not fit.success:
        return {k: float("nan") for k in keys}
    _, _, _, ax, ay, _, beta, _ = fit.x
    k = 2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0)
    major, minor = sorted((k * ax, k * ay), reverse=True)
    return {
        "fwhm_pix": float(np.sqrt(major * minor)),
        "fwhm_major_pix": float(major),
        "fwhm_minor_pix": float(minor),
        "ellipticity": float(1.0 - minor / major),
        "moffat_beta": float(beta),
    }
