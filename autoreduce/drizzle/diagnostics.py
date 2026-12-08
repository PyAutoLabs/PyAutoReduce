"""
Drizzle-quality diagnostics reported with every reduction, so the
user-facing ``pixfrac``/``kernel`` dials are auditable per dataset
(design doc stage 3).
"""

from typing import Iterable, Sequence

import numpy as np


def weight_uniformity(wht: np.ndarray) -> float:
    """
    STScI rule-of-thumb statistic: RMS/median of the (positive) weight map
    over the science region. Values above ~0.2 mean the pixfrac is too small
    for the dither pattern (coverage speckle/holes).
    """
    good = wht[np.isfinite(wht) & (wht > 0.0)]
    if good.size == 0:
        raise ValueError("weight map has no positive pixels — empty coverage")
    return float(good.std() / np.median(good))


WEIGHT_UNIFORMITY_LIMIT = 0.2


def check_weight_uniformity(wht: np.ndarray) -> dict:
    """Compute the diagnostic and its verdict for the provenance record."""
    value = weight_uniformity(wht)
    return {
        "wht_rms_over_median": value,
        "limit": WEIGHT_UNIFORMITY_LIMIT,
        "acceptable": value <= WEIGHT_UNIFORMITY_LIMIT,
    }


# The science region the local diagnostic below interrogates — deliberately
# the same 1.5" as `noise.rms.mask_isolated_bad_pixels`'s
# `protect_radius_arcsec`, because the two guards answer the same question
# ("is the lens itself clean?") about different failure modes.
SCIENCE_RADIUS_ARCSEC = 1.5

# A line whose weight falls below this fraction of the cutout median is
# flagged. Derivation: losing one exposure of N along a column leaves IVM
# weight (N-1)/N, so 0.9 detects a single lost exposure for any N <= 9 —
# exactly the few-exposure regime where the sqrt(N/(N-1)) noise inflation
# is visible (x1.41 at N=2 ... x1.06 at N=9).
#
# Calibrated on three SLACS ACS/WFC F814W reductions (4 exposures, pixfrac
# 0.8, north-up; issue #65 control test, PyAutoReduce#91). Worst line at the
# detector-column angle, as a fraction of the cutout median:
#   slacs1430+4105  0.79  stripe through the lens      -> flagged
#   slacs0946+1006  0.78  stripe through the lens      -> flagged
#   slacs0252+0039  1.00  stripe misses the 1.5" region -> clean
# A real stripe (one exposure of four lost, smoothed by pixfrac) sits near
# 0.8 and a clean region near 1.0, so 0.9 separates them with room on
# both sides. Still recorded, never raised: three lenses calibrate a
# threshold, not a guard that refuses data.
LOCAL_WEIGHT_DEFICIT_LIMIT = 0.9


def local_weight_deficit(
    wht: np.ndarray,
    center_xy,
    pixel_scale: float,
    radius_arcsec: float = SCIENCE_RADIUS_ARCSEC,
    line_angles_deg: Sequence[float] = (),
) -> dict:
    """
    Local coverage deficit inside the science region (issue #65 leg 2).

    `weight_uniformity` is a *global* RMS/median over the whole cutout, so a
    handful of degraded columns cannot move it (the slacs0008 spike measured
    0.066 against a 0.2 limit); `mask_isolated_bad_pixels` only sees weight
    that has gone non-finite or non-positive. Neither can see the failure
    mode this reports: coverage that is finite and positive but materially
    *reduced* along a line running through the lens — the ACS/WFC stripe
    class, where rejecting hot/warm pixels on column-organised CCD defects
    drops one exposure's contribution along a column rather than zeroing it.

    Reports, as fractions of the cutout's median positive weight:

    - ``science_median_ratio`` — median weight inside `radius_arcsec`. Catches
      a uniformly-degraded science region.
    - ``min_line_ratio`` — the worst line median, over lines crossing the
      science region. Catches the stripe: a single degraded column barely
      shifts the region median but drives this down to (N-1)/N.

    A detector-column defect lands on an image column only when the output
    grid shares the detector's orientation. On a north-up mosaic it runs at
    the frame's ORIENTAT-dependent angle, and a row/column median averages
    it away (slacs1430+4105: 0.99 on rows/columns, 0.79 at 40.6 deg). So
    lines are tested along image rows (0 deg), image columns (90 deg) and
    every angle in `line_angles_deg` — the detector-column angles on this
    grid, from `detector_column_angles`. Angles are degrees counter-clockwise
    from the cutout +x axis.

    A line is the band of pixels whose centres lie within half a pixel of
    it, binned by perpendicular offset from the science centre, at two band
    phases half a pixel apart. No interpolation: resampling would blend a
    thin stripe into its neighbours and read it shallower than it is. At 0
    and 90 deg a band is exactly one image row or column.

    The worst line is reported as ``min_line_axis`` ("row", "column" or
    "detector") and ``min_line_angle_deg``. A row or column carries its
    image index in ``min_line_index``; a detector line carries
    ``min_line_offset_px`` instead, its perpendicular offset in pixels from
    the science centre (``min_line_index`` is then None).
    """
    wht = np.asarray(wht, dtype=float)
    if wht.ndim != 2:
        raise ValueError(f"weight map must be 2D, got shape {wht.shape}")
    good = np.isfinite(wht) & (wht > 0.0)
    if not good.any():
        raise ValueError("weight map has no positive pixels — empty coverage")
    median_all = float(np.median(wht[good]))

    cx, cy = center_xy
    ys, xs = np.indices(wht.shape)
    r_arcsec = np.hypot(ys - cy, xs - cx) * pixel_scale
    science = r_arcsec < radius_arcsec
    if not science.any():
        raise ValueError(
            f"science region (r < {radius_arcsec}\") falls outside the weight "
            f"map — centre {center_xy} is off the cutout"
        )

    # Zero/non-finite weight inside the science region is a *total* loss, not
    # a deficit; report it as ratio 0 rather than dropping it from the median,
    # so a hole cannot masquerade as clean coverage.
    science_weights = np.where(good, wht, 0.0)[science]
    science_median_ratio = float(np.median(science_weights) / median_all)

    dx, dy = xs - cx, ys - cy
    angles = [0.0, 90.0]
    for angle in line_angles_deg:
        angle = round(float(angle) % 180.0, 1) % 180.0
        if all(abs(angle - a) > 0.05 for a in angles):
            angles.append(angle)

    min_line_ratio = np.inf
    min_line_axis, min_line_index, min_line_angle = None, None, None
    min_line_offset = None
    for angle in angles:
        if angle == 0.0:
            # Rows: indexed by image row, as the axis-aligned test always was.
            bandings = [(ys, "row", None)]
        elif angle == 90.0:
            bandings = [(xs, "column", None)]
        else:
            phi = np.radians(angle)
            offset = -dx * np.sin(phi) + dy * np.cos(phi)
            # Two band phases half a pixel apart. With one phase, a stripe
            # one pixel wide lying half a pixel off a band's centre splits
            # evenly between two bands and neither median sees it; with two,
            # one band always holds >= 3/4 of the stripe. floor(), not
            # np.round, whose banker's rounding would merge bands.
            bandings = [
                (np.floor(offset + 0.5).astype(int), "detector", 0.0),
                (np.floor(offset).astype(int), "detector", 0.5),
            ]
        for line_id, name, phase in bandings:
            science_ids = line_id[science]
            for index in np.unique(science_ids):
                values = science_weights[science_ids == index]
                ratio = float(np.median(values) / median_all)
                if ratio < min_line_ratio:
                    min_line_ratio = ratio
                    min_line_axis, min_line_angle = name, angle
                    if phase is None:
                        min_line_index, min_line_offset = int(index), None
                    else:
                        min_line_index = None
                        min_line_offset = float(index) + phase

    return {
        "science_median_ratio": science_median_ratio,
        "min_line_ratio": min_line_ratio,
        "min_line_axis": min_line_axis,
        "min_line_index": min_line_index,
        "min_line_angle_deg": min_line_angle,
        "min_line_offset_px": min_line_offset,
        "line_angles_deg": angles,
        "radius_arcsec": radius_arcsec,
        "n_science_pixels": int(science.sum()),
    }


def check_local_weight_deficit(
    wht: np.ndarray,
    center_xy,
    pixel_scale: float,
    radius_arcsec: float = SCIENCE_RADIUS_ARCSEC,
    line_angles_deg: Sequence[float] = (),
) -> dict:
    """
    Compute the local deficit and its verdict for the provenance record.

    **Records, never raises.** The limit is calibrated on three lenses only
    (see `LOCAL_WEIGHT_DEFICIT_LIMIT`), so a fatal guard here would refuse
    datasets on too little evidence. `acceptable=False` in `reduction.json`
    is the signal.
    """
    stats = local_weight_deficit(
        wht, center_xy, pixel_scale, radius_arcsec, line_angles_deg
    )
    worst = min(stats["science_median_ratio"], stats["min_line_ratio"])
    return {
        **stats,
        "limit": LOCAL_WEIGHT_DEFICIT_LIMIT,
        "acceptable": worst >= LOCAL_WEIGHT_DEFICIT_LIMIT,
    }


def detector_column_angle(frame_wcs, frame_shape, grid_wcs) -> float:
    """
    The angle a detector column makes on another pixel grid.

    Maps two points along the detector column through the middle of the
    frame (`frame_shape` is the frame's numpy (ny, nx)) to sky with
    `frame_wcs`, then to `grid_wcs` pixels. Returns degrees counter-clockwise
    from the grid's +x axis, in [0, 180). Using the WCS rather than ORIENTAT
    alone carries any flip or skew in either grid.
    """
    ny, nx = frame_shape
    x0, y0 = 0.5 * (nx - 1), 0.5 * (ny - 1)
    step = 0.25 * ny
    sky = frame_wcs.pixel_to_world_values([x0, x0], [y0 - step, y0 + step])
    gx, gy = grid_wcs.world_to_pixel_values(*sky)
    angle = np.degrees(np.arctan2(gy[1] - gy[0], gx[1] - gx[0]))
    return float(angle % 180.0)


def detector_column_angles(frame_paths: Iterable, grid_header) -> list:
    """
    Detector-column angles on a grid, one per SCI extension of each frame.

    Feeds `local_weight_deficit(line_angles_deg=...)`. Returns them rounded
    to 0.1 deg and deduplicated (a dithered visit shares one roll, so four
    exposures of two chips give two angles).
    """
    from astropy.io import fits
    from astropy.wcs import WCS

    grid_wcs = WCS(grid_header).celestial
    angles = []
    for path in frame_paths:
        with fits.open(path) as hdul:
            for hdu in hdul:
                if hdu.name != "SCI" or hdu.header.get("NAXIS", 0) != 2:
                    continue
                shape = (hdu.header["NAXIS2"], hdu.header["NAXIS1"])
                frame_wcs = WCS(hdu.header, hdul)
                angle = round(
                    detector_column_angle(frame_wcs, shape, grid_wcs), 1
                ) % 180.0
                if all(abs(angle - a) > 0.05 for a in angles):
                    angles.append(angle)
    return sorted(angles)
