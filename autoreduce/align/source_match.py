"""
Exposure-to-exposure registration from matched compact sources
(PyAutoReduce#136).

Each exposure's compact sources are detected over every chip, centroided and
projected to the sky through the chip's full distortion model (SIP plus the
NPOL/D2IM tables). The same sources in two exposures then give the offset
between the two WCS solutions: the median over the sources, with a standard
error and a count, so a caller can tell a measurement from noise.

Stars and compact galaxies both count. The same object is measured in both
exposures, so its shape cancels; no star list or PSF is needed. Cosmic-ray
flags are ignored, because the stack rejection that sets them also clips star
cores on undersampled detectors. A cosmic ray does not repeat at one sky
position, but a CCD exposure holds thousands, and enough of them pair up by
chance to look like a match. So the agreeing pairs must outnumber what chance
gives at that density, or there is no measurement.

That level assumes chance pairs fill the search disc evenly. Several bright
detector columns that the DQ does not flag, on a field with few stars, put
theirs on one line and can still pass as a match. Saturated columns are flagged
and do not.

This replaces phase correlation of small cutouts around the target, which
locks onto noise when the cutout is mostly blank sky.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np

# Cosmic-ray DQ bits ignored at detection: AstroDrizzle's (4096) and calwf3's
# up-the-ramp flag (8192).
CR_BITS = 4096 | 8192
# Peak significance of a source on the PSF-smoothed image.
DETECT_NSIGMA = 15.0
# Sources further apart than this on the sky are never the same object.
SEARCH_RADIUS_ARCSEC = 1.0
# Matches within this many native pixels of the commonest offset are kept.
CLUMP_RADIUS_PX = 0.5
# Fewer sources than this is not a measurement.
MIN_SOURCES = 5
# The largest accepted probability that unrelated pairs alone form the clump,
# over every position it could have been found at.
MAX_CHANCE = 1e-4
# Centroid error floor, native pixels: pixel-phase bias on undersampled data.
ERROR_FLOOR_PX = 0.02


@dataclass
class SourceList:
    """Compact sources of one exposure: sky positions in degrees."""

    ra: np.ndarray
    dec: np.ndarray

    def __len__(self):
        return len(self.ra)


def centroid_sigma_px(adapter) -> float:
    """The Gaussian centroid window, native pixels: the PSF's, at least one pixel."""
    fwhm = getattr(adapter, "expected_psf_fwhm_arcsec", None)
    return max(1.0, float(fwhm) / 2.3548 / adapter.native_scale) if fwhm else 1.0


def windowed_centroids(image: np.ndarray, xy: np.ndarray, sigma: float) -> np.ndarray:
    """
    Gaussian-windowed centroids of the sources near ``xy`` (the SExtractor
    XWIN iteration), ``(n, 2)``. A row is NaN when the source's window holds a
    bad (NaN) pixel or leaves the image, or the iteration wanders or does not
    settle.
    """
    half = int(np.ceil(4 * sigma))
    ky, kx = np.mgrid[-half: half + 1, -half: half + 1]
    out = np.full((len(xy), 2), np.nan)
    start = np.asarray(xy, dtype=float)
    pos, live = start.copy(), np.arange(len(xy))
    for _ in range(15):
        if not live.size:
            break
        x, y = pos[live, 0], pos[live, 1]
        ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
        inside = (
            (ix >= half) & (ix < image.shape[1] - half)
            & (iy >= half) & (iy < image.shape[0] - half)
        )
        live, x, y, ix, iy = live[inside], x[inside], y[inside], ix[inside], iy[inside]
        box = image[iy[:, None, None] + ky, ix[:, None, None] + kx]
        ddx = (ix - x)[:, None, None] + kx
        ddy = (iy - y)[:, None, None] + ky
        w = box * np.exp(-0.5 * (ddx**2 + ddy**2) / sigma**2)
        total = w.sum(axis=(1, 2))
        # A NaN pixel in the window makes the total NaN, so the source is dropped.
        with np.errstate(divide="ignore", invalid="ignore"):
            dx = 2.0 * (w * ddx).sum(axis=(1, 2)) / total
            dy = 2.0 * (w * ddy).sum(axis=(1, 2)) / total
        pos[live] += np.column_stack([dx, dy])
        near = np.hypot(*(pos[live] - start[live]).T) < 2.0 * sigma
        ok = (total > 0.0) & near
        done = ok & (np.hypot(dx, dy) < 1.0e-3)
        out[live[done]] = pos[live[done]]
        live = live[ok & ~done]
    return out


def chip_sources(sci, bad, sigma: float, nsigma: float = DETECT_NSIGMA) -> np.ndarray:
    """``(n, 2)`` centroids (x, y) of the compact sources on one chip."""
    from astropy.stats import sigma_clipped_stats
    from scipy import ndimage

    sci = np.asarray(sci, dtype=float)
    bad = np.asarray(bad, bool) | ~np.isfinite(sci)
    if bad.all():
        return np.empty((0, 2))
    good = sci[~bad]
    _mean, median, std = sigma_clipped_stats(good[:: max(1, good.size // 500_000)])
    if not std > 0.0:
        return np.empty((0, 2))
    image = np.where(bad, np.nan, sci - median)
    smooth = ndimage.gaussian_filter(np.where(bad, 0.0, image), sigma)
    noise = std / (2.0 * np.sqrt(np.pi) * sigma)
    peaks = (smooth == ndimage.maximum_filter(smooth, size=2 * int(round(3 * sigma)) + 1)) & (
        smooth > nsigma * noise
    )
    y, x = np.nonzero(peaks)
    xy = windowed_centroids(image, np.column_stack([x, y]), sigma)
    return xy[np.isfinite(xy).all(axis=1)]


def exposure_sources(path, ok_bits: int, sigma: float, nsigma: float = DETECT_NSIGMA) -> SourceList:
    """
    The compact sources on every SCI chip of one calibrated exposure, on the
    sky through the full distortion model. ``ok_bits`` are the DQ bits that
    still mean a good pixel; the cosmic-ray bits are always ignored.
    """
    import warnings

    from astropy.io import fits
    from astropy.wcs import WCS, FITSFixedWarning

    keep = ~np.int64(int(ok_bits) | CR_BITS)
    ra, dec = [], []
    with fits.open(Path(path)) as hdul, warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        for hdu in [h for h in hdul if h.name == "SCI"]:
            bad = (np.asarray(hdul["DQ", hdu.ver].data).astype(np.int64) & keep) != 0
            xy = chip_sources(hdu.data, bad, sigma, nsigma)
            if not len(xy):
                continue
            r, d = WCS(hdu.header, fobj=hdul, naxis=2).pixel_to_world_values(xy[:, 0], xy[:, 1])
            ok = np.isfinite(r) & np.isfinite(d)
            ra.append(np.asarray(r)[ok])
            dec.append(np.asarray(d)[ok])
    cat = (lambda v: np.concatenate(v) if v else np.empty(0))
    return SourceList(cat(ra), cat(dec))


def match_offset(
    reference: SourceList,
    sources: SourceList,
    native_scale: float,
    search_arcsec: float = SEARCH_RADIUS_ARCSEC,
    min_sources: int = MIN_SOURCES,
) -> Optional[Dict]:
    """
    The sky offset of ``sources`` from ``reference``: where one exposure's WCS
    puts the common sources, minus where the reference's does.

    Returns ``east_arcsec``, ``north_arcsec``, their standard errors
    (``*_err_arcsec``, never below ``ERROR_FLOOR_PX``) and ``n_sources``; None
    when fewer than ``min_sources`` common sources agree on one offset, or no
    more agree than chance pairs would (``MAX_CHANCE``).
    """
    from scipy.spatial import cKDTree
    from scipy.stats import poisson

    if min(len(reference), len(sources)) < min_sources:
        return None
    ra0, dec0 = float(reference.ra[0]), float(np.median(reference.dec))
    cosd = np.cos(np.deg2rad(dec0))

    def plane(s):
        dra = (s.ra - ra0 + 180.0) % 360.0 - 180.0
        return np.column_stack([dra * cosd, s.dec - dec0]) * 3600.0

    ref, obj = plane(reference), plane(sources)
    # Every pair inside the search radius votes, so a close neighbour or a
    # cosmic ray beside a source cannot displace the true match.
    pairs = cKDTree(obj).query_ball_tree(cKDTree(ref), search_arcsec)
    i = np.asarray([k for k, p in enumerate(pairs) for _ in p], dtype=int)
    j = np.asarray([q for p in pairs for q in p], dtype=int)
    if i.size < min_sources:
        return None
    diff = obj[i] - ref[j]
    clump = CLUMP_RADIUS_PX * native_scale
    votes = cKDTree(diff)
    counts = [len(v) for v in votes.query_ball_point(diff, clump)]
    peak = int(np.argmax(counts))
    # Unrelated pairs fill the search disc evenly. The clump is centred on one
    # of its own pairs, so it is the others that chance has to supply.
    expected = (i.size - counts[peak]) * (clump / search_arcsec) ** 2
    if i.size * poisson.sf(counts[peak] - 2, expected) > MAX_CHANCE:
        return None
    centre = diff[peak]
    floor = ERROR_FLOOR_PX * native_scale
    # The clip only ever works inside the clump: left free, it grows over the
    # chance pairs until it covers the whole search disc.
    inside = np.hypot(*(diff - centre).T) < clump
    keep = inside
    for _ in range(10):
        centre = np.median(diff[keep], axis=0)
        sigma = 1.4826 * np.median(np.abs(diff[keep] - centre), axis=0)
        new = inside & (np.abs(diff - centre) < 3.0 * np.maximum(sigma, floor)).all(axis=1)
        if new.sum() < min_sources:
            return None
        if (new == keep).all():
            break
        keep = new
    n = int(keep.sum())
    offset = np.median(diff[keep], axis=0)
    sigma = 1.4826 * np.median(np.abs(diff[keep] - offset), axis=0)
    error = np.maximum(1.2533 * sigma / np.sqrt(n), floor)
    return {
        "east_arcsec": float(offset[0]),
        "north_arcsec": float(offset[1]),
        "east_err_arcsec": float(error[0]),
        "north_err_arcsec": float(error[1]),
        "n_sources": n,
    }
