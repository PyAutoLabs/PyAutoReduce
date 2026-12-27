"""
Star selection for empirical ePSF construction (design doc stage 5, tier 1).

Selection cuts, applied to detections on the *drizzled* mosaic so the
resulting PSF is drizzle-consistent by construction: point-like (DAOFind
sharpness/roundness), unsaturated, uncrowded, away from the mosaic edge and
from the lens itself.

Star *identity* (is this point-like source a star or a compact galaxy?) is
decided afterwards, from Gaia DR3 or an anchored stellar locus
(:mod:`autoreduce.psf.star_identity`, PyAutoReduce#97).
"""

import warnings
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class StarSelection:
    """Cuts for ePSF star candidates; defaults tuned for ACS-like mosaics."""

    detection_sigma: float = 10.0
    fwhm_pix: float = 2.0
    sharp_range: Tuple[float, float] = (0.4, 1.0)
    round_limit: float = 0.3
    saturation_fraction: float = 0.7  # of adapter.saturation_dn, in counts
    min_separation_pix: float = 25.0
    # A detection within min_separation_pix counts as a neighbour only when
    # its peak is at least this fraction of the candidate's. DAOFind detects a
    # bright star's own Airy ring and diffraction spikes as separate sources
    # (peaks 0.1 to 1.4% of the star's on WFC3/IR, #97), so without this every
    # bright star had "neighbours" and was dropped. Ring detections are still
    # rejected: their bright star is their neighbour.
    neighbour_peak_ratio: float = 0.05
    # Must exceed half the ePSF extraction window (psf_full 61 + 20 pad ->
    # half-window 41), plus headroom for EPSFBuilder recentering drift.
    edge_margin_pix: int = 46
    exclusion_radius_pix: float = 50.0  # around the target itself


def reject_crowded(
    x: np.ndarray,
    y: np.ndarray,
    min_separation: float,
    peak: Optional[np.ndarray] = None,
    neighbour_peak_ratio: float = 0.0,
    neighbour: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Boolean mask keeping sources with no neighbour within min_separation.

    With ``peak`` given, a source j counts as a neighbour of i only when
    ``peak[j] >= neighbour_peak_ratio * peak[i]`` (ring-aware crowding).
    ``neighbour`` restricts which sources can act as neighbours at all.

    Only the close pairs are held in memory, not every pair: a mosaic that
    keeps its cosmic rays (``psf_star_pass="no_cr"``) has tens of thousands of
    sources.
    """
    from scipy.spatial import cKDTree

    # A non-finite position is close to nothing.
    finite = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
    tree = cKDTree(np.column_stack([x[finite], y[finite]]))
    # The tree's radius is inclusive, so search slightly wider and let the
    # strict cut below decide.
    pairs = tree.query_pairs(min_separation * (1.0 + 1.0e-6), output_type="ndarray")
    i, j = finite[pairs[:, 0]], finite[pairs[:, 1]]
    close = (x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2 < min_separation**2
    i, j = i[close], j[close]

    # Each pair both ways round: `other` as a neighbour of `source`.
    source, other = np.concatenate([i, j]), np.concatenate([j, i])
    counts = np.ones(len(source), dtype=bool)
    if peak is not None and neighbour_peak_ratio > 0.0:
        peak = np.asarray(peak, dtype=float)
        counts &= peak[other] >= neighbour_peak_ratio * peak[source]
    if neighbour is not None:
        counts &= np.asarray(neighbour, dtype=bool)[other]
    keep = np.ones(len(x), dtype=bool)
    keep[source[counts]] = False
    return keep


def reject_edges(
    x: np.ndarray, y: np.ndarray, shape: Tuple[int, int], margin: int
) -> np.ndarray:
    ny, nx = shape
    return (
        (x >= margin) & (x < nx - margin) & (y >= margin) & (y < ny - margin)
    )


def reject_near(
    x: np.ndarray, y: np.ndarray, x0: float, y0: float, radius: float
) -> np.ndarray:
    return (x - x0) ** 2 + (y - y0) ** 2 > radius**2


def detect_sources(
    sci: np.ndarray, selection: StarSelection, round_limit: Optional[float] = None
):
    """
    DAOStarFinder detections with the sharpness cut only.

    Roundness is opened to ``round_limit`` (default: no practical limit) and
    the saturation cut is not applied here, so :func:`apply_cuts` can let a
    star confirmed by Gaia through the roundness cut and count saturated
    stars as neighbours (their rings must not become candidates).

    Returns None when nothing is detected, or when no detection passes the
    finder's sharpness and roundness cuts. The callers report that (the
    ``star_selection`` record, or :class:`~autoreduce.psf.epsf.InsufficientStarsError`),
    so photutils' own no-detections warning is suppressed here.
    """
    from astropy.stats import sigma_clipped_stats
    from photutils.detection import DAOStarFinder
    from photutils.utils.exceptions import NoDetectionsWarning

    # Mosaics carry NaN outside the coverage footprint (JWST especially).
    finite = np.isfinite(sci)
    _, median, std = sigma_clipped_stats(sci[finite], sigma=3.0)
    limit = 1.0e3 if round_limit is None else round_limit
    finder = DAOStarFinder(
        fwhm=selection.fwhm_pix,
        threshold=selection.detection_sigma * std,
        sharpness_range=tuple(selection.sharp_range),
        roundness_range=(-limit, limit),
        peak_max=None,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NoDetectionsWarning)
        sources = finder(np.nan_to_num(sci - median), mask=~finite)
    if sources is None or len(sources) == 0:
        return None
    return _with_our_column_names(sources)


def _with_our_column_names(sources):
    """
    A plain table of the finder's output with our position column names.

    The star tables of this package carry ``xcentroid`` / ``ycentroid``.
    photutils 3.0 renamed its own columns to ``x_centroid`` / ``y_centroid``
    and removes the old names in 4.0, so they are translated here, the only
    place a photutils star table enters the package.
    """
    from astropy.table import QTable

    table = QTable(sources)
    table.rename_columns(("x_centroid", "y_centroid"), ("xcentroid", "ycentroid"))
    return table


def round_mask(sources, round_limit: float) -> np.ndarray:
    """DAOFind's roundness cut (both roundness statistics), as a mask."""
    r1 = np.asarray(sources["roundness1"], dtype=float)
    r2 = np.asarray(sources["roundness2"], dtype=float)
    return (np.abs(r1) <= round_limit) & (np.abs(r2) <= round_limit)


def apply_cuts(
    sources,
    selection: StarSelection,
    shape: Tuple[int, int],
    target_xy: Tuple[float, float],
    peak_max: Optional[float] = None,
    protected: Optional[np.ndarray] = None,
):
    """
    Every selection cut on :func:`detect_sources` output, as a dict of masks.

    ``protected`` marks sources whose identity is already known (Gaia stars):
    they skip the roundness cut, which on undersampled cores rejects real
    stars (#97). Crowding is ring-aware and counts as neighbours the
    sources DAOFind's roundness cut would have kept (plus protected ones),
    saturated or not. Returns ``{"keep", "round", "saturated", "crowded",
    "edge", "target"}`` (``keep`` is the conjunction).
    """
    x = np.asarray(sources["xcentroid"], dtype=float)
    y = np.asarray(sources["ycentroid"], dtype=float)
    peak = np.asarray(sources["peak"], dtype=float)
    protected = (
        np.zeros(len(x), dtype=bool) if protected is None else np.asarray(protected, bool)
    )
    round_ok = round_mask(sources, selection.round_limit) | protected
    unsaturated = np.ones(len(x), dtype=bool) if peak_max is None else peak <= peak_max
    uncrowded = reject_crowded(
        x,
        y,
        selection.min_separation_pix,
        peak=peak,
        neighbour_peak_ratio=selection.neighbour_peak_ratio,
        neighbour=round_ok,
    )
    edge = reject_edges(x, y, shape, selection.edge_margin_pix)
    target = reject_near(x, y, *target_xy, selection.exclusion_radius_pix)
    return {
        "keep": round_ok & unsaturated & uncrowded & edge & target,
        "round": round_ok,
        "saturated": ~unsaturated,
        "crowded": ~uncrowded,
        "edge": edge,
        "target": target,
    }


def find_stars(
    sci: np.ndarray,
    selection: StarSelection,
    target_xy: Tuple[float, float],
    peak_max: Optional[float],
):
    """DAOStarFinder detections filtered through every selection cut.

    ``peak_max=None`` disables the saturation cut (surface-brightness-unit
    mosaics where a full-well cap is meaningless; saturated cores arrive
    blanked from the upstream pipeline; up-the-ramp detectors, judged from
    the exposures' DQ instead).
    """
    sources = detect_sources(sci, selection)
    if sources is None:
        return None
    cuts = apply_cuts(sources, selection, sci.shape, target_xy, peak_max=peak_max)
    return sources[cuts["keep"]]
