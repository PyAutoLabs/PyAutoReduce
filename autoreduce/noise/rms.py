"""
RMS noise-map construction (design doc stage 4).

HST AstroDrizzle path (``TargetSpec.noise_calibration``):

    "empirical" (default)   sigma_i = sqrt( k^2 / W_i + max(N_i - S, 0) / t_exp )
    "ivm"                   sigma_i = sqrt(       1 / W_i + max(N_i - S, 0) / t_exp )
    "ivm_times_r"           sigma_i = R * sqrt(   1 / W_i + max(N_i, 0) / t_exp )

with N_i the counts/s of the sky-subtracted mosaic in pixel i, t_exp the total
exposure time, W_i the IVM drizzle weight and R the Casertano et al. (2000)
factor for the drizzle pixfrac and scale.

S is the residual sky pedestal: the median of the blank-sky pixels that
`measure_background_scale` selects (``sky_level``). AstroDrizzle's
``skymethod="globalmin+match"`` leaves a small positive pedestal, and sky
photons are not source photons: their noise is already in the weight-map
term. Without S the source term counted the pedestal on every blank-sky
pixel. On the three SLACS mosaics (pedestal 0.0066, 0.0091, 0.0022 e-/s)
the blank-sky map sat 1.4%, 3.1% and 1.0% above the background term alone;
with S it sits 0.5 to 0.7% above, the positive half of the background noise
that ``max(., 0)`` keeps. A 2D sky (photutils Background2D, 128 px boxes)
gained nothing over the single level. "ivm_times_r" keeps the legacy recipe
bit for bit (no S). A negative S (an over-subtracted sky) is applied as
measured: the source counts are then ``sci - S``, above ``sci``. The
shipped data are not changed.

``k`` (`measure_background_scale`) is measured on blank sky of the full
mosaic: the ratio of the uncorrelated-equivalent noise from 5 x 5 block sums
(``sigma_5``, the noise a chi-squared sees at the drizzle-correlation scale)
to ``1/sqrt(W)``. It scales the background term only; the source Poisson
term is already at the uncorrelated-equivalent level.

Why not R x IVM (the pre-2026-12 recipe, kept as "ivm_times_r"): R converts a
*measured* drizzled pixel scatter into the uncorrelated-equivalent noise, but
``1/sqrt(W)`` is not that scatter. On three real ACS/WFC F814W mosaics
(slacs0946+1006, slacs1430+4105, slacs0252+0039; pixfrac 0.8, R = 1.364)
``1/sqrt(W)`` is already 1.21 to 1.27 x the blank-sky pixel RMS and
``sigma_5`` is 1.37 to 1.39 x, so R x IVM sat about 23% above ``sigma_5`` and
plain IVM about 11% below it (k = 1.08 to 1.15). Noise power keeps rising at
10 and 20 px (background structure); that is recorded, not calibrated to.
The earlier spike reading ("legacy applies R") is withdrawn; see the parity
appendix of docs/design/hst_acs_pipeline.md.
"""

import warnings
from typing import Dict, Optional, Tuple

import numpy as np

NOISE_CALIBRATIONS = ("empirical", "ivm", "ivm_times_r")


class InsufficientBlankSkyError(ValueError):
    """Too few clean blank-sky blocks to measure the background scale k."""


def casertano_r(pixfrac: float, scale_ratio: float) -> float:
    """
    Correlated-noise correction factor R = 1/r.

    r is the variance-reduction factor of Casertano et al. (2000) for drizzle
    drop size ``pixfrac`` (p) onto an output grid ``scale_ratio`` (s) times
    the native pixel. Smaller p reduces correlation (R -> 1 in the
    interlacing limit); p = 1 at s = 1 is shift-and-add (R = 1.5).
    """
    if not 0.0 < pixfrac <= 1.0:
        raise ValueError(f"pixfrac must be in (0, 1]: {pixfrac}")
    if scale_ratio <= 0.0:
        raise ValueError(f"scale_ratio must be positive: {scale_ratio}")
    p, s = pixfrac, scale_ratio
    if s < p:
        # Finer output grid than the drop: correlation grows without bound
        # as s -> 0 (r -> 0, R -> inf); continuous with the s >= p branch
        # at s = p (r = 2/3).
        r = (s / p) * (1.0 - s / (3.0 * p))
    else:
        r = 1.0 - p / (3.0 * s)
    return 1.0 / r


def noise_map_from(
    sci: np.ndarray,
    wht: np.ndarray,
    exptime: float,
    correlated_noise_factor: float = 1.0,
    background_scale: float = 1.0,
    sky_level: float = 0.0,
) -> np.ndarray:
    """
    Per-pixel RMS from a cps science mosaic and its IVM weight map.

    ``background_scale`` (k) multiplies the background term ``1/sqrt(W)``
    only; ``correlated_noise_factor`` (R) multiplies the whole RMS. The
    HST modes use one or the other, never both (module docstring).
    ``sky_level`` (S, counts/s) is subtracted from ``sci`` before the source
    Poisson term ``max(sci - S, 0) / t`` is formed, so a residual sky
    pedestal is not counted as source flux.

    Zero/negative/NaN weights are propagated as NaN; callers packaging a
    cutout must fail loudly if any land inside it (`assert_finite_within`),
    never patch them silently.
    """
    if sci.shape != wht.shape:
        raise ValueError(f"shape mismatch: sci {sci.shape} vs wht {wht.shape}")
    if not np.isfinite(exptime) or exptime <= 0.0:
        raise ValueError(f"exptime must be positive and finite: {exptime}")
    if correlated_noise_factor < 1.0:
        raise ValueError(
            f"correlated-noise factor must be >= 1: {correlated_noise_factor}"
        )
    if not np.isfinite(background_scale) or background_scale <= 0.0:
        raise ValueError(
            f"background scale must be positive and finite: {background_scale}"
        )
    if not np.isfinite(sky_level):
        raise ValueError(f"sky level must be finite: {sky_level}")

    with np.errstate(divide="ignore", invalid="ignore"):
        var_bkg = np.where(wht > 0.0, background_scale**2 / wht, np.nan)
    var_src = np.clip(sci - sky_level, 0.0, None) / exptime
    return correlated_noise_factor * np.sqrt(var_src + var_bkg)


def assert_finite_within(noise_map: np.ndarray, region_name: str) -> None:
    """Loud failure if the noise map carries NaN/inf/zero inside a cutout."""
    bad = ~np.isfinite(noise_map) | (noise_map <= 0.0)
    if bad.any():
        raise ValueError(
            f"noise map has {int(bad.sum())} non-finite or non-positive pixels "
            f"inside {region_name}; refusing to package — fix the reduction "
            f"(coverage, weights) rather than patching the noise map"
        )


# Masked-by-noise convention: bad pixels carry effectively infinite noise so
# any chi^2 ignores them — the same treatment the legacy noise-scaled
# datasets use for artifacts and contaminants.
MASKED_NOISE_VALUE = 1.0e8


def mask_isolated_bad_pixels(
    data_cut: np.ndarray,
    noise_cut: np.ndarray,
    center_xy,
    pixel_scale: float,
    max_bad_fraction: float = 0.005,
    protect_radius_arcsec: float = 1.5,
    region_name: str = "cutout",
):
    """
    Apply the bad-pixel policy to a cutout pair.

    Isolated non-finite/non-positive noise pixels (fully-rejected or dead
    pixels — routine in deep resampled stacks) are set to `MASKED_NOISE_VALUE`
    with the data zeroed, and the count/positions are returned for provenance.
    The failure stays loud where it matters: more than `max_bad_fraction` of
    the cutout bad, or any bad pixel within `protect_radius_arcsec` of the
    target centre (the lens itself must be clean).
    """
    bad = ~np.isfinite(noise_cut) | (noise_cut <= 0.0)
    n_bad = int(bad.sum())
    if n_bad == 0:
        return data_cut, noise_cut, {"n_masked_pixels": 0}

    # "Isolated" is enforced: a bad pixel with two or more bad 4-neighbours
    # marks a structured defect (blob/column), which must fail loudly — only
    # scattered singletons and pairs are maskable.
    neighbours = sum(
        np.roll(bad, shift, axis) for shift, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1))
    )
    if (bad & (neighbours >= 2)).any():
        raise ValueError(
            f"structured bad-pixel region in {region_name} ({n_bad} bad px with "
            f"contiguous clustering) — fix the reduction, don't mask a defect"
        )

    fraction = n_bad / bad.size
    if fraction > max_bad_fraction:
        raise ValueError(
            f"{n_bad} bad noise pixels ({fraction:.2%}) in {region_name} exceed "
            f"the {max_bad_fraction:.2%} policy limit — fix the reduction "
            f"(coverage, weights), don't mask wholesale"
        )
    ys, xs = np.where(bad)
    cx, cy = center_xy
    r_arcsec = np.hypot(ys - cy, xs - cx) * pixel_scale
    if (r_arcsec < protect_radius_arcsec).any():
        raise ValueError(
            f"bad noise pixel within {protect_radius_arcsec}\" of the target "
            f"centre in {region_name} — the lens region must reduce cleanly"
        )

    data_out = np.where(bad, 0.0, data_cut)
    noise_out = np.where(bad, MASKED_NOISE_VALUE, noise_cut)
    diagnostics = {
        "n_masked_pixels": n_bad,
        "masked_fraction": fraction,
        "masked_noise_value": MASKED_NOISE_VALUE,
        "min_masked_radius_arcsec": float(r_arcsec.min()),
    }
    return data_out, noise_out, diagnostics


def mad_sigma(values: np.ndarray) -> float:
    """
    Robust sigma via the median absolute deviation (1.4826 x MAD), NaN-safe.
    The one shared implementation — bad-pixel finding, object masking and
    PSF vetting all threshold on this.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0
    centre = np.median(finite)
    return float(1.4826 * np.median(np.abs(finite - centre)))


def empirical_background_rms(sci: np.ndarray, n_sigma: float = 3.0) -> float:
    """Sigma-clipped RMS of the mosaic — the blank-sky validation check."""
    from astropy.stats import sigma_clipped_stats

    _, _, std = sigma_clipped_stats(sci[np.isfinite(sci)], sigma=n_sigma)
    return float(std)


def noise_map_from_error(
    err: np.ndarray,
    sci: np.ndarray,
    correlated_noise_factor: float = 1.0,
) -> Tuple[np.ndarray, Dict]:
    """
    RMS map from a propagated ERR array (the JWST path: *read, don't
    construct* — the resampled ``_i2d`` already carries Poisson + read
    noise + flat, so stage 4 reads it and applies the same correlated-
    noise factor R the HST path uses). NaN/zero stay NaN (loud later).

    The consistency block compares against the empirical blank-sky RMS;
    large disagreement means the upstream error model and the sky
    disagree and must be investigated, not absorbed.
    """
    if err.shape != sci.shape:
        raise ValueError(f"shape mismatch: err {err.shape} vs sci {sci.shape}")
    if correlated_noise_factor < 1.0:
        raise ValueError(
            f"correlated-noise factor must be >= 1: {correlated_noise_factor}"
        )
    noise = np.where(
        np.isfinite(err) & (err > 0.0), correlated_noise_factor * err, np.nan
    )

    sky_rms = empirical_background_rms(sci[np.isfinite(noise)])
    err_floor = float(np.nanpercentile(noise, 5)) / correlated_noise_factor
    consistency = {
        "empirical_sky_rms": sky_rms,
        "err_5th_percentile_pre_R": err_floor,
        "sky_over_err_floor": sky_rms / err_floor if err_floor > 0 else float("inf"),
    }
    return noise, consistency


# ---------------------------------------------------------------------------
# Empirical background scale (noise_calibration="empirical")
# ---------------------------------------------------------------------------


def blank_sky_mask(
    sci: np.ndarray,
    valid: np.ndarray,
    n_sigma: float = 3.0,
    smooth_sigma_pix: float = 1.5,
    n_pixels: int = 8,
    dilate_pix: int = 5,
) -> np.ndarray:
    """
    True where a source (or an invalid pixel) is.

    Segmentation of the mosaic smoothed by a Gaussian of ``smooth_sigma_pix``
    (normalised convolution, so invalid pixels do not drag the smoothed sky
    down), thresholded at ``n_sigma`` times the clipped sigma *of the
    smoothed image*, then dilated by ``dilate_pix`` to swallow faint wings.

    The threshold is set on the smoothed image's own noise, not a fixed
    fraction of the raw-pixel sigma, because how much smoothing lowers the
    noise depends on the drizzle correlation. A threshold that bites on
    noise peaks masks the upward fluctuations and biases the blank-sky
    variance low: on synthetic correlated noise with adjacent-pixel
    correlation 0.48, thresholding at 0.75 x raw sigma masked 75% of blocks
    and read k 6% low; 3 x smoothed sigma reads it within about 1% at
    correlation 0.2 and 0.48, with and without injected faint galaxies.

    A field with no source above the threshold is an expected result (a short
    exposure, a sparse field): the mask is then only the invalid pixels, which
    is how the caller sees it, so photutils' own no-detections warning is
    suppressed here.
    """
    from astropy.stats import sigma_clipped_stats
    from photutils.segmentation import detect_sources
    from photutils.utils.exceptions import NoDetectionsWarning
    from scipy import ndimage

    if not valid.any():
        raise InsufficientBlankSkyError("mosaic has no valid pixels")
    _, med, _ = sigma_clipped_stats(sci[valid], sigma=3.0, maxiters=10)
    num = ndimage.gaussian_filter(
        np.where(valid, sci - med, 0.0), smooth_sigma_pix, truncate=4.0
    )
    den = ndimage.gaussian_filter(valid.astype(float), smooth_sigma_pix, truncate=4.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        smoothed = np.where(den > 0.0, num / den, 0.0)
    _, _, smoothed_std = sigma_clipped_stats(smoothed[valid], sigma=3.0, maxiters=10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NoDetectionsWarning)
        seg = detect_sources(smoothed, n_sigma * smoothed_std, n_pixels, mask=~valid)
    sources = np.zeros(sci.shape, bool) if seg is None else seg.data > 0
    if dilate_pix > 0:
        sources = ndimage.binary_dilation(sources, iterations=dilate_pix)
    return sources | ~valid


def _tiles(a: np.ndarray, block: int) -> np.ndarray:
    """(n_blocks, block, block) view-copy of the full blocks of a 2D array."""
    ny = (a.shape[0] // block) * block
    nx = (a.shape[1] // block) * block
    return (
        a[:ny, :nx]
        .reshape(ny // block, block, nx // block, block)
        .swapaxes(1, 2)
        .reshape(-1, block, block)
    )


def _sum_variance(d: np.ndarray, n: int) -> np.ndarray:
    """
    Per block: variance of the n x n sums of a mean-subtracted block,
    corrected for the one degree of freedom the block mean removed.
    """
    nb, block, _ = d.shape
    kk = block // n
    sums = d.reshape(nb, kk, n, kk, n).sum(axis=(2, 4))
    return (sums**2).sum(axis=(1, 2)) / (kk * kk - 1)


def _autocorrelation(d: np.ndarray, max_lag: int) -> np.ndarray:
    """
    Pooled autocovariance of mean-subtracted blocks for lags up to
    ``max_lag`` in y and x; returns a (2L+1, 2L+1) array centred on lag 0.
    """
    _, block, _ = d.shape
    size = 2 * max_lag + 1
    cov = np.zeros((size, size))
    for dy in range(0, max_lag + 1):
        for dx in range(-max_lag, max_lag + 1):
            if dy == 0 and dx < 0:
                continue
            if dx >= 0:
                a = d[:, : block - dy, : block - dx]
                b = d[:, dy:, dx:]
            else:
                a = d[:, : block - dy, -dx:]
                b = d[:, dy:, : block + dx]
            c = float(np.mean(a * b))
            cov[max_lag + dy, max_lag + dx] = c
            cov[max_lag - dy, max_lag - dx] = c
    return cov


def measure_background_scale(
    sci: np.ndarray,
    wht: np.ndarray,
    target_xy: Tuple[float, float],
    pixel_scale: float,
    exclude_radius_arcsec: float = 6.0,
    block: int = 20,
    sum_size: int = 5,
    min_blocks: int = 200,
    max_weight_variation: float = 0.1,
    min_depth_fraction: float = 0.8,
    source_mask: Optional[np.ndarray] = None,
) -> Dict:
    """
    Measure k, the scale that brings the weight-map noise ``1/sqrt(W)`` to
    the measured blank-sky noise at the drizzle-correlation scale.

    Blank sky: sources masked (`blank_sky_mask`, or ``source_mask`` if
    given), plus a circle of ``exclude_radius_arcsec`` on the target. The
    mosaic is tiled into ``block`` x ``block`` px blocks; a block is kept
    only if it holds no masked pixel, its weight varies by at most
    ``max_weight_variation`` (std / mean) and its median weight is at least
    ``min_depth_fraction`` of the mosaic median (full depth).

    Per kept block b, with S5 the variance of its ``sum_size`` x
    ``sum_size`` sums (mean-subtracted, dof-corrected) and B the RMS of
    ``1/sqrt(W)`` over the block:

        k^2 = mean_b [ S5_b / (sum_size^2 * B_b^2) ]

    pooled (a mean of variances) rather than a median of per-block ratios:
    a 20 x 20 block holds only 16 sums of 5 x 5, and the median of so noisy
    a ratio reads about 2% low.

    Also returned: ``sky_level``, the median of the kept blank-sky pixels
    (the residual sky pedestal the source Poisson term subtracts, see
    `noise_map_from`), and, for provenance and cross-checks: pixel RMS,
    ``sigma_5`` and ``sigma_10`` in data units, adjacent-pixel correlation,
    and the correlation factor from the pooled blank-sky autocorrelation —
    summed flat over lags within 3 px, and with the 5 x 5-sum triangle
    weights (the like-for-like comparison with ``sigma_5 / pixel_std``).
    Removing each block's mean biases every autocovariance lag by the same
    amount (minus the variance of the block mean); that offset is measured
    at lags 6 to 8 px, where the drizzle correlation is zero, and removed.

    Raises `InsufficientBlankSkyError` if fewer than ``min_blocks`` blocks
    survive.
    """
    if sci.shape != wht.shape:
        raise ValueError(f"shape mismatch: sci {sci.shape} vs wht {wht.shape}")
    if block % sum_size or block % 10 or block < 20:
        raise ValueError(
            f"block ({block}) must be a multiple of 10 (>= 20) and of sum_size ({sum_size})"
        )
    if pixel_scale <= 0.0:
        raise ValueError(f"pixel_scale must be positive: {pixel_scale}")

    sci = np.asarray(sci, dtype=float)
    wht = np.asarray(wht, dtype=float)
    valid = np.isfinite(sci) & np.isfinite(wht) & (wht > 0.0)
    if source_mask is None:
        masked = blank_sky_mask(sci, valid)
    else:
        masked = np.asarray(source_mask, bool) | ~valid

    yy, xx = np.ogrid[: sci.shape[0], : sci.shape[1]]
    cx, cy = target_xy
    r_pix = exclude_radius_arcsec / pixel_scale
    masked = masked | ((yy - cy) ** 2 + (xx - cx) ** 2 < r_pix**2)

    any_masked = _tiles(masked, block).any(axis=(1, 2))
    candidates = np.flatnonzero(~any_masked)
    w_tiles = _tiles(wht, block)[candidates]
    w_mean = w_tiles.mean(axis=(1, 2))
    w_var = w_tiles.std(axis=(1, 2)) / w_mean
    depth_ref = float(np.median(wht[valid]))
    full_depth = np.median(w_tiles, axis=(1, 2)) >= min_depth_fraction * depth_ref
    keep = (w_var <= max_weight_variation) & full_depth
    n_blocks = int(keep.sum())
    if n_blocks < min_blocks:
        raise InsufficientBlankSkyError(
            f"only {n_blocks} clean blank-sky blocks of {block} x {block} px "
            f"(need {min_blocks}) to measure the background scale k; the "
            f"field is too crowded or too small for noise_calibration="
            f"'empirical'. Set noise_calibration='ivm' to ship the uncalibrated "
            f"weight-map noise explicitly."
        )

    idx = candidates[keep]
    s = _tiles(sci, block)[idx]
    w = w_tiles[keep]
    d = s - s.mean(axis=(1, 2), keepdims=True)
    n_pix = block * block

    bkg_rms = np.sqrt(np.mean(1.0 / w, axis=(1, 2)))
    var_plain = (d**2).sum(axis=(1, 2)) / (n_pix - 1)
    s5 = _sum_variance(d, sum_size)
    s10 = _sum_variance(d, 10)

    k = float(np.sqrt(np.mean(s5 / (sum_size**2 * bkg_rms**2))))
    sigma_5 = float(np.sqrt(np.mean(s5)) / sum_size)
    sigma_10 = float(np.sqrt(np.mean(s10)) / 10)
    pixel_std = float(np.sqrt(np.mean(var_plain)))

    from astropy.stats import sigma_clipped_stats

    _, _, clipped = sigma_clipped_stats(s, sigma=3.0, maxiters=5, axis=(1, 2))
    pixel_rms = float(np.median(clipped))

    corr_x = float(np.median((d[:, :, :-1] * d[:, :, 1:]).mean(axis=(1, 2)) / var_plain))
    corr_y = float(np.median((d[:, :-1, :] * d[:, 1:, :]).mean(axis=(1, 2)) / var_plain))

    max_lag = 8
    cov = _autocorrelation(d, max_lag)
    lag = np.arange(-max_lag, max_lag + 1)
    cheb = np.maximum(np.abs(lag)[:, None], np.abs(lag)[None, :])
    baseline = float(cov[(cheb >= 6) & (cheb <= max_lag)].mean())
    cov_c = cov - baseline
    rho = cov_c / cov_c[max_lag, max_lag]
    r_flat = float(np.sqrt(rho[cheb <= 3].sum()))
    tri = np.clip(1.0 - np.abs(lag) / sum_size, 0.0, None)
    r_tri = float(np.sqrt((rho * tri[:, None] * tri[None, :]).sum()))

    return {
        "background_scale": k,
        "sky_level": float(np.median(s)),
        "n_blocks": n_blocks,
        "block_size_pix": block,
        "sum_size_pix": sum_size,
        "exclude_radius_arcsec": exclude_radius_arcsec,
        "pixel_rms": pixel_rms,
        "pixel_std": pixel_std,
        "median_inv_sqrt_weight": float(np.median(1.0 / np.sqrt(w))),
        "sigma_5": sigma_5,
        "sigma_10": sigma_10,
        "sigma_5_over_pixel_rms": sigma_5 / pixel_rms,
        "sigma_10_over_pixel_rms": sigma_10 / pixel_rms,
        "adjacent_corr_x": corr_x,
        "adjacent_corr_y": corr_y,
        "autocorr_r_flat_3pix": r_flat,
        "autocorr_r_sum5_weighted": r_tri,
        "sigma_5_over_pixel_std": sigma_5 / pixel_std,
        "autocorr_baseline_over_variance": baseline / cov[max_lag, max_lag],
    }
