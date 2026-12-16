"""
Is the cutout centred on the lens light? (PyAutoReduce#139)

The cutout is cut on the target's RA / Dec as given, and a catalogue position
can sit a few tenths of an arcsec off the lens light. Modelling then assumes a
lens at (0, 0) that is not there. This module measures where the light is and
says how far that is from the cutout's centre.

The measurement can be fooled (a companion, a saturated core), so it is made
twice, at two smoothing scales, and is *trusted* only when the
two agree, the peak is inside the search radius and it stands above the noise.
Only a trusted measurement may move a cutout, and only when asked to
(``TargetSpec.recentre``).

It finds light, not the lens: an arc brighter than the lens and inside the
search radius gives a steady, trusted centre on the arc.
"""

from typing import Dict, Tuple

import numpy as np

SEARCH_RADIUS_ARCSEC = 0.5
# (smoothing sigma for the peak, window sigma for the centroid), arcsec.
SCALES_ARCSEC = ((0.05, 0.10), (0.10, 0.20))
# The two centres may differ by this much, or half a pixel if that is larger.
STABLE_ARCSEC = 0.03
MIN_PEAK_SIGNIFICANCE = 5.0
WARN_ARCSEC = 0.1


def _centroid(image, y, x, sigma, n_iter=50):
    """Gaussian-windowed, flux-weighted centroid, iterated from ``(y, x)``."""
    yy, xx = np.indices(image.shape)
    for _ in range(n_iter):
        w = image * np.exp(-0.5 * ((yy - y) ** 2 + (xx - x) ** 2) / sigma**2)
        total = w.sum()
        if not total > 0:
            return np.nan, np.nan
        # Twice the step: the window halves a Gaussian source's displacement.
        dy, dx = 2 * (w * (yy - y)).sum() / total, 2 * (w * (xx - x)).sum() / total
        y, x = y + dy, x + dx
        if not (0 <= y < image.shape[0] and 0 <= x < image.shape[1]):
            return np.nan, np.nan
        if np.hypot(dy, dx) < 1e-4:
            break
    return float(y), float(x)


def measure_light_centre(sci, header, ra: float, dec: float, pixel_scale: float) -> Dict:
    """
    The centre of the light nearest ``(ra, dec)`` on the mosaic, with whether
    it can be trusted and, if not, why.
    """
    from astropy.wcs import WCS
    from scipy.ndimage import gaussian_filter

    wcs = WCS(header)
    x0, y0 = (float(v) for v in wcs.world_to_pixel_values(ra, dec))
    record: Dict = {
        "method": (
            "peak of the smoothed mosaic within the search radius, then a "
            "Gaussian-windowed flux-weighted centroid, at two scales"
        ),
        "search_radius_arcsec": SEARCH_RADIUS_ARCSEC,
        "target_radec": [float(ra), float(dec)],
    }
    half = int(np.ceil(2.0 / pixel_scale))
    iy, ix = int(round(y0)), int(round(x0))
    if iy - half < 0 or ix - half < 0 or iy + half >= sci.shape[0] or ix + half >= sci.shape[1]:
        return {**record, "trusted": False, "reason": "the target is too close to the mosaic's edge"}
    stamp = np.asarray(sci[iy - half : iy + half + 1, ix - half : ix + half + 1], dtype=float)
    good = np.isfinite(stamp)
    yy, xx = np.indices(stamp.shape)
    r = np.hypot(yy - (y0 - iy + half), xx - (x0 - ix + half)) * pixel_scale
    if not good[r <= SEARCH_RADIUS_ARCSEC].all():
        return {**record, "trusted": False, "reason": "pixels without data inside the search radius"}
    ring = stamp[(r > 1.5) & good]
    sky = float(np.median(ring))
    # Neighbouring-pixel differences see the noise and not the galaxy's slope.
    noise = 1.4826 * float(np.median(np.abs(np.diff(np.where(good, stamp, sky), axis=1)))) / np.sqrt(2)
    image = np.where(good, stamp, sky) - sky

    centres = []
    for smooth, window in SCALES_ARCSEC:
        s = gaussian_filter(image, max(smooth / pixel_scale, 0.7))
        inside = np.where(r <= SEARCH_RADIUS_ARCSEC, s, -np.inf)
        py, px = np.unravel_index(int(np.argmax(inside)), inside.shape)
        if r[py, px] > SEARCH_RADIUS_ARCSEC - pixel_scale:
            return {**record, "trusted": False, "reason": "the brightest light is at the edge of the search radius"}
        if not inside[py, px] > MIN_PEAK_SIGNIFICANCE * noise:
            return {**record, "trusted": False, "reason": "no significant light within the search radius"}
        centres.append(_centroid(image, float(py), float(px), max(window / pixel_scale, 1.5)))
    centres = np.asarray(centres)
    if not np.isfinite(centres).all():
        return {**record, "trusted": False, "reason": "the centroid did not converge"}
    spread = float(np.hypot(*(centres[0] - centres[1]))) * pixel_scale
    y, x = centres[0] + (iy - half, ix - half)
    light = [float(v) for v in wcs.pixel_to_world_values(x, y)]
    distance = float(np.hypot(y - y0, x - x0)) * pixel_scale
    record.update(light_radec=light, light_to_target_arcsec=distance, scale_spread_arcsec=spread)
    if distance > SEARCH_RADIUS_ARCSEC:
        return {**record, "trusted": False, "reason": "the centroid left the search radius"}
    if spread > max(STABLE_ARCSEC, 0.5 * pixel_scale):
        return {**record, "trusted": False,
                "reason": f"the centre moves by {spread:.3f} arcsec between the two smoothing scales"}
    return {**record, "trusted": True}


def offset_from_cutout_centre(
    sci, header, light_radec, ra: float, dec: float, shape: Tuple[int, int], pixel_scale: float
) -> Dict:
    """How far the light sits from the centre of the cutout made at ``(ra, dec)``."""
    from astropy.wcs import WCS

    from .cutout import make_cutout

    _cut, cut_header, _xy = make_cutout(sci, header, ra, dec, shape)
    x, y = (float(v) for v in WCS(cut_header).world_to_pixel_values(*light_radec))
    dy, dx = y - (shape[0] - 1) / 2, x - (shape[1] - 1) / 2
    return {
        "offset_px_yx": [dy, dx],
        "offset_arcsec": float(np.hypot(dy, dx)) * pixel_scale,
        "warn_above_arcsec": max(WARN_ARCSEC, pixel_scale),
    }
