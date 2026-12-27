"""
Star identity for route A's ePSF star selection (PyAutoReduce#97, #108).

DAOFind's sharpness and roundness cuts cannot tell an undersampled star from a
compact galaxy: on WFC3/IR F160W the selected list was mostly galaxies and the
ePSF came out 50 to 75% broader than the STScI library PSF. Star identity is
therefore taken from an external reference whenever one is available:

1. **Gaia DR3** (the human's ruling, 2026-12-08): a cone query over the mosaic
   footprint, filtered to point sources, is the star-identity prior on every
   imaging adapter. The query result is cached as ``gaia_dr3.ecsv`` next to
   the dataset, so a rerun (or a RAL node with no outbound network) reuses it
   and never queries again, provided the cached query cone contains the
   current footprint (:func:`cache_problem`). With no usable cache and no
   network the reduction falls back quietly; it never fails because Gaia is
   unreachable, and a hung request is abandoned on a daemon thread.
2. **An anchored stellar locus** (fallback, the 2026-12-08 18:47 evidence on
   #97): when Gaia is unreachable or the field has too few Gaia stars, the
   point-source size comes from the adapter's expected PSF FWHM in arcsec,
   not from the field's own median, which locks onto the compact-galaxy
   population whenever real stars are lost upstream. A guard compares the
   field's own locus with the expected size and records (or refuses) a locus
   more than 30% broader.

``astroquery`` is imported lazily, inside :func:`gaia_stars`, so importing this
module needs neither the package nor a network.

Setting ``AUTOREDUCE_OFFLINE=1`` in the environment forbids the network query
(the cache is still read); the test suite sets it so no test touches Gaia.
"""

import os
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

CACHE_NAME = "gaia_dr3.ecsv"

# Columns fetched from gaiadr3.gaia_source. Positions are at the DR3 reference
# epoch (J2016.0) and are propagated to the observation epoch with the proper
# motion before matching (nearby halo stars move ~0.3" between 2009 and 2016).
GAIA_COLUMNS = (
    "source_id",
    "ra",
    "dec",
    "phot_g_mean_mag",
    "parallax",
    "pmra",
    "pmdec",
    "pmra_error",
    "pmdec_error",
    "astrometric_params_solved",
    "astrometric_excess_noise_sig",
    "ruwe",
)
GAIA_EPOCH = 2016.0

# Point-source filter (documented choice, #108 step 1). A Gaia DR3 source is
# kept as a star when it has a 5- or 6-parameter astrometric solution
# (astrometric_params_solved 31 or 95; most galaxies and poorly measured
# sources only get the 2-parameter solution, 3) AND either its astrometric
# excess noise is not significant (astrometric_excess_noise_sig <= 2, the
# Gaia documentation's threshold; extended sources centroid inconsistently
# scan to scan and pick up a large excess noise) or it moves (total proper
# motion significance >= 5; galaxies have none). A missing column cannot
# reject a row (a hand-written cache may carry positions and G only); a
# masked value in a present column fails that criterion.
MAX_EXCESS_NOISE_SIG = 2.0
MIN_PM_SIGNIFICANCE = 5.0
# Gaia's completeness and our stellar use both end near G ~ 21.
MAX_G = 21.0

LOCUS_TOLERANCE = 0.30


def _offline() -> bool:
    return os.environ.get("AUTOREDUCE_OFFLINE", "").strip().lower() in ("1", "true", "yes")


def footprint_cone(wcs, shape: Tuple[int, int], valid=None) -> Tuple[float, float, float]:
    """
    (ra, dec, radius_deg) of a cone covering the mosaic footprint.

    ``valid`` (a boolean image) restricts the footprint to covered pixels, so
    a mosaic padded with NaN does not widen the query.
    """
    ny, nx = shape
    if valid is not None and valid.any():
        rows = np.flatnonzero(valid.any(axis=1))
        cols = np.flatnonzero(valid.any(axis=0))
        y0, y1, x0, x1 = rows[0], rows[-1], cols[0], cols[-1]
    else:
        y0, y1, x0, x1 = 0, ny - 1, 0, nx - 1
    xc, yc = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    ra, dec = wcs.pixel_to_world_values(xc, yc)
    corners = np.array([[x0, y0], [x0, y1], [x1, y0], [x1, y1]], dtype=float)
    cra, cdec = wcs.pixel_to_world_values(corners[:, 0], corners[:, 1])
    d = _angular_sep_deg(float(ra), float(dec), np.asarray(cra), np.asarray(cdec))
    return float(ra), float(dec), float(d.max()) * 1.02


def _angular_sep_deg(ra0, dec0, ra, dec):
    r0, d0, r, d = map(np.radians, (ra0, dec0, ra, dec))
    c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(r - r0)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def _query_gaia(ra: float, dec: float, radius_deg: float, timeout_s: float):
    """
    The DR3 cone query (network), bounded by ``timeout_s``.

    The whole request, the lazy ``astroquery`` import included, runs on a
    **daemon** thread that is abandoned on timeout (PyAutoReduce#111, Astra
    finding 8): a ``ThreadPoolExecutor`` worker is joined at interpreter exit,
    so a connection that opens but never answers kept a finished batch
    reduction alive. A daemon thread is not waited for. Exceptions from the
    request (ImportError included) are re-raised here; a timeout raises
    ``TimeoutError``.
    """
    import threading

    adql = (
        f"SELECT {', '.join(GAIA_COLUMNS)} FROM gaiadr3.gaia_source "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra:.8f}, {dec:.8f}, {radius_deg:.8f})) = 1"
    )
    box: Dict = {}

    def work():
        try:
            from astroquery.gaia import Gaia  # noqa: lazy, optional at runtime

            box["table"] = Gaia.launch_job(adql).get_results()
        except BaseException as exc:  # noqa: BLE001 - handed to the caller
            box["error"] = exc

    thread = threading.Thread(target=work, name="autoreduce-gaia-query", daemon=True)
    thread.start()
    thread.join(timeout_s)
    if thread.is_alive():
        raise TimeoutError(
            f"no Gaia answer within {timeout_s:g} s (request abandoned on a daemon thread)"
        )
    if "error" in box:
        raise box["error"]
    return box["table"]


# Columns a cached catalogue must carry for matching (positions); the
# point-source filter tolerates the others missing.
REQUIRED_CACHE_COLUMNS = ("ra", "dec")
# Columns read from the table when present (point_sources, gaia_pixel_positions):
# a cache holding any of them must hold them as numbers (PyAutoReduce#119, finding 15).
OPTIONAL_CACHE_COLUMNS = ("phot_g_mean_mag", "astrometric_params_solved", "astrometric_excess_noise_sig",
                          "pmra", "pmdec", "pmra_error", "pmdec_error")
GAIA_RELEASE = "DR3"
# Slack on cone containment, degrees (~0.4 mas): float round-trip of the cache.
_CONE_SLACK_DEG = 1.0e-7


def cache_problem(table, cone: Tuple[float, float, float]) -> Optional[str]:
    """
    Why a cached Gaia table cannot serve the requested ``cone`` (ra, dec,
    radius_deg), or None when it can (PyAutoReduce#111, Astra finding 7).

    The cache must carry numeric ``ra``/``dec`` columns, the release it was
    written from (when recorded) must be DR3, and its recorded query cone
    (``meta["cone_deg"]``) must contain the requested cone: the cache is keyed
    by dataset name, so a rerun with a larger footprint or another pointing
    would otherwise accept a catalogue missing part of the field. A cache with
    no recorded cone cannot prove coverage and is not used.
    """
    for name in REQUIRED_CACHE_COLUMNS:
        if name not in table.colnames:
            return f"cached Gaia table lacks the {name!r} column"
    for name in REQUIRED_CACHE_COLUMNS + OPTIONAL_CACHE_COLUMNS:
        if name not in table.colnames:
            continue
        try:
            np.ma.asarray(table[name], dtype=float)
        except (TypeError, ValueError):
            return f"cached Gaia column {name!r} is not numeric"
    release = table.meta.get("gaia_release")
    if release is not None and str(release).upper() != GAIA_RELEASE:
        return f"cached Gaia release {release!r} is not {GAIA_RELEASE}"
    cached = table.meta.get("cone_deg")
    try:
        cra, cdec, cr = (float(v) for v in cached)
    except (TypeError, ValueError):
        return "cached Gaia table records no query cone (meta cone_deg): coverage unknown"
    if not (np.isfinite(cra) and np.isfinite(cdec) and -90.0 <= cdec <= 90.0 and np.isfinite(cr) and cr > 0):
        return f"cached Gaia query cone ({cra}, {cdec}, r={cr}) is not a finite cone with a positive radius"
    ra, dec, radius = cone
    sep = float(_angular_sep_deg(cra, cdec, ra, dec))
    if sep + radius > cr + _CONE_SLACK_DEG:
        return (
            f"cached Gaia cone ({cra:.6f}, {cdec:.6f}, r={cr:.5f} deg) does not contain "
            f"the footprint cone ({ra:.6f}, {dec:.6f}, r={radius:.5f} deg)"
        )
    return None


def gaia_stars(
    wcs,
    shape: Tuple[int, int],
    cache_dir,
    valid=None,
    timeout_s: float = 60.0,
):
    """
    Gaia DR3 sources over the mosaic footprint, cached next to the dataset.

    Returns ``(table, info)``. ``table`` is the raw cached query (an astropy
    Table, all sources; apply :func:`point_sources` for stars) or ``None``
    when Gaia is unavailable. ``info`` records ``source`` ("cache" | "query" |
    None) and, when ``table`` is None, the ``reason`` (no astroquery, offline,
    network or service error, unusable cache). A cache is used only when
    :func:`cache_problem` finds none; otherwise it is re-queried (online,
    ``info["cache_rejected"]`` says why) or the reason is returned (offline).
    Never raises for an unreachable Gaia.
    """
    from astropy.table import Table

    cone = footprint_cone(wcs, shape, valid)
    cache_path = Path(cache_dir) / CACHE_NAME if cache_dir is not None else None
    rejected = None
    if cache_path is not None and cache_path.exists():
        try:
            cached = Table.read(cache_path, format="ascii.ecsv")
            rejected = cache_problem(cached, cone)
        except Exception as exc:  # noqa: BLE001 - a corrupt cache is re-queried
            rejected = f"cache unreadable: {type(exc).__name__}: {exc}"
        if rejected is None:
            return cached, {"source": "cache", "cache_path": str(cache_path)}

    if _offline():
        reason = "offline (AUTOREDUCE_OFFLINE set) and no cached Gaia query"
        if rejected:
            reason = f"offline (AUTOREDUCE_OFFLINE set) and the Gaia cache is unusable: {rejected}"
        return None, {"source": None, "reason": reason}
    ra, dec, radius = cone
    try:
        table = _query_gaia(ra, dec, radius, timeout_s)
    except ImportError as exc:
        return None, {"source": None, "reason": f"astroquery unavailable: {exc}"}
    except Exception as exc:  # noqa: BLE001 - network/service errors fall back quietly
        return None, {
            "source": None,
            "reason": f"Gaia query failed ({type(exc).__name__}: {exc})"
            + (f"; cache unusable: {rejected}" if rejected else ""),
        }
    info = {"source": "query", "cone_deg": [ra, dec, radius]}
    if rejected:
        info["cache_rejected"] = rejected
    if cache_path is not None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            table.meta["cone_deg"] = [ra, dec, radius]
            table.meta["gaia_release"] = GAIA_RELEASE
            table.write(cache_path, format="ascii.ecsv", overwrite=True)
            info["cache_path"] = str(cache_path)
        except Exception as exc:  # noqa: BLE001 - an unwritable cache is not fatal
            info["cache_error"] = f"{type(exc).__name__}: {exc}"
    return table, info


def _col(table, name):
    """A float column with masked/missing entries as NaN, or None if absent."""
    if name not in table.colnames:
        return None
    col = table[name]
    data = np.ma.filled(np.ma.asarray(col, dtype=float), np.nan)
    return np.asarray(data, dtype=float)


def point_sources(table, max_g: float = MAX_G) -> np.ndarray:
    """Boolean mask of Gaia rows kept as stars (the filter documented above)."""
    n = len(table)
    keep = np.ones(n, dtype=bool)
    g = _col(table, "phot_g_mean_mag")
    if g is not None:
        keep &= np.isfinite(g) & (g <= max_g)
    solved = _col(table, "astrometric_params_solved")
    if solved is not None:
        keep &= np.isfinite(solved) & (solved >= 31)
    aen = _col(table, "astrometric_excess_noise_sig")
    pm_sig = _pm_significance(table)
    quiet = None if aen is None else (np.isfinite(aen) & (aen <= MAX_EXCESS_NOISE_SIG))
    moving = None if pm_sig is None else (np.isfinite(pm_sig) & (pm_sig >= MIN_PM_SIGNIFICANCE))
    if quiet is not None and moving is not None:
        keep &= quiet | moving
    elif quiet is not None:
        keep &= quiet
    elif moving is not None:
        keep &= moving
    return keep


def _pm_significance(table):
    cols = [_col(table, c) for c in ("pmra", "pmdec", "pmra_error", "pmdec_error")]
    if any(c is None for c in cols):
        return None
    pmra, pmdec, era, edec = cols
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.hypot(pmra / era, pmdec / edec)


def gaia_pixel_positions(table, wcs, epoch: Optional[float] = None):
    """
    Pixel positions of Gaia rows on the mosaic, propagated to ``epoch``
    (decimal year) with the proper motion when both are known.
    """
    ra = _col(table, "ra")
    dec = _col(table, "dec")
    if epoch is not None:
        pmra, pmdec = _col(table, "pmra"), _col(table, "pmdec")
        if pmra is not None and pmdec is not None:
            dt = float(epoch) - GAIA_EPOCH
            pmra = np.nan_to_num(pmra)
            pmdec = np.nan_to_num(pmdec)
            # pmra already includes cos(dec) (mas/yr on the sky).
            ra = ra + pmra * dt / 3.6e6 / np.cos(np.radians(dec))
            dec = dec + pmdec * dt / 3.6e6
    x, y = wcs.world_to_pixel_values(ra, dec)
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float)


def match_candidates(
    cand_xy: np.ndarray,
    gaia_xy: np.ndarray,
    radius_pix: float,
    search_radius_pix: Optional[float] = None,
    min_pairs_for_offset: int = 3,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Match candidates to Gaia positions on the mosaic grid.

    The mosaic WCS may carry a bulk offset from Gaia (HST absolute pointing,
    pre-Gaia guide-star catalogues). When ``search_radius_pix`` is given, the
    median offset of nearest pairs within it is measured first (if at least
    ``min_pairs_for_offset`` pairs exist) and applied to the Gaia positions.
    Each candidate is then matched to its nearest Gaia position within
    ``radius_pix``, one candidate per Gaia source (the nearest).

    Only the nearest candidates are held in memory, not every distance: a
    mosaic that keeps its cosmic rays (``psf_star_pass="no_cr"``) has tens of
    thousands of candidates.

    Returns ``(cand_index, gaia_index, info)`` for the matched pairs.
    """
    cand_xy = np.asarray(cand_xy, dtype=float).reshape(-1, 2)
    gaia_xy = np.asarray(gaia_xy, dtype=float).reshape(-1, 2)
    info = {"offset_pix": [0.0, 0.0], "offset_pairs": 0}
    if len(cand_xy) == 0 or len(gaia_xy) == 0:
        return np.zeros(0, int), np.zeros(0, int), info

    from scipy.spatial import cKDTree

    # A non-finite position is close to nothing.
    finite = np.flatnonzero(np.isfinite(cand_xy).all(axis=1))
    tree = cKDTree(cand_xy[finite])

    def nearest(g, radius):
        """
        Indices of the Gaia positions ``g`` with a candidate closer than
        ``radius``, of the nearest candidate of each (the first of a tie) and
        their distances.
        """
        gi = np.flatnonzero(np.isfinite(g).all(axis=1))
        d, j = tree.query(g[gi], k=2)
        found = np.isfinite(d[:, 0])  # False only without finite candidates
        gi, d, j = gi[found], d[found], j[found]
        ci = finite[j[:, 0]]
        # The tree rounds its distances differently from `np.hypot`, which decides:
        # with two candidates (almost) equally near, compare every distance.
        for k in np.flatnonzero(d[:, 1] <= d[:, 0] * (1.0 + 1.0e-9)):
            gx, gy = g[gi[k]]
            ci[k] = finite[np.argmin(np.hypot(cand_xy[finite, 0] - gx, cand_xy[finite, 1] - gy))]
        d = np.hypot(cand_xy[ci, 0] - g[gi, 0], cand_xy[ci, 1] - g[gi, 1])
        ok = d < radius
        return ci[ok], gi[ok], d[ok]

    g = gaia_xy
    if search_radius_pix:
        ci, gi, _ = nearest(g, search_radius_pix)
        if len(gi) >= min_pairs_for_offset:
            off = np.median(cand_xy[ci] - g[gi], axis=0)
            g = g + off
            info = {"offset_pix": [float(off[0]), float(off[1])], "offset_pairs": int(len(gi))}
    ci, gi, d = nearest(g, radius_pix)
    # One Gaia source per candidate: keep the nearest when two Gaia sources
    # share a candidate.
    order = np.argsort(d)
    seen, keep = set(), []
    for k in order:
        if ci[k] not in seen:
            seen.add(ci[k])
            keep.append(k)
    keep = np.sort(np.asarray(keep, dtype=int))
    return ci[keep], gi[keep], info


def stamp_fwhm_pix(sci: np.ndarray, x: Sequence[float], y: Sequence[float], box: int = 15) -> np.ndarray:
    """
    Moffat FWHM (pixels) of each source on the mosaic, from a ``box`` stamp
    with its local sky (sigma-clipped median of the stamp border) removed.
    NaN where the stamp leaves the image, holds non-finite pixels or the fit
    fails.
    """
    from astropy.stats import sigma_clipped_stats

    from .epsf import fit_moffat_fwhm

    h = box // 2
    ny, nx = sci.shape
    out = np.full(len(x), np.nan)
    for i, (xi, yi) in enumerate(zip(x, y)):
        cx, cy = int(round(xi)), int(round(yi))
        if cx - h < 0 or cy - h < 0 or cx + h >= nx or cy + h >= ny:
            continue
        stamp = np.asarray(sci[cy - h : cy + h + 1, cx - h : cx + h + 1], dtype=np.float64)
        if not np.isfinite(stamp).all():
            continue
        border = np.concatenate([stamp[0], stamp[-1], stamp[1:-1, 0], stamp[1:-1, -1]])
        _, sky, _ = sigma_clipped_stats(border, sigma=3.0)
        out[i] = fit_moffat_fwhm(stamp - sky)["fwhm_pix"]
    return out


def field_locus(fwhm_pix: np.ndarray, nsigma: float = 3.0) -> float:
    """
    The field's own locus: the upper-clipped median of the candidates' FWHM
    (the rule :func:`autoreduce.psf.epsf.reject_extended_stars` applies). On a
    galaxy-dominated candidate list this sits on the galaxies; it is used here
    only for the guard, never to select.
    """
    from astropy.stats import sigma_clipped_stats

    finite = fwhm_pix[np.isfinite(fwhm_pix)]
    if finite.size < 3:
        return float(np.median(finite)) if finite.size else float("nan")
    _, locus, _ = sigma_clipped_stats(
        finite, sigma_lower=1e6, sigma_upper=nsigma, maxiters=None, stdfunc="mad_std"
    )
    return float(locus)


def locus_fallback(
    fwhm_pix: np.ndarray,
    expected_fwhm_arcsec: Optional[float],
    pixel_scale: float,
    min_stars: int,
    tolerance: float = LOCUS_TOLERANCE,
    always_keep: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict]:
    """
    Select point sources on a stellar locus anchored on the expected PSF size.

    ``fwhm_pix`` holds each candidate's FWHM on the mosaic (from
    :func:`stamp_fwhm_pix`). A candidate is kept when its FWHM is at most
    ``(1 + tolerance)`` times the adapter's expected FWHM; a failed fit (NaN)
    is not kept, because on this route there is no other evidence it is a
    star. ``always_keep`` marks candidates kept regardless (Gaia stars, when
    too few for the Gaia route alone). ``locus_fwhm_arcsec`` is the median
    FWHM of the candidates the anchored cut keeps.

    The guard compares the field's own (unanchored) locus with the expected
    size:

    - ``"ok"``: the field locus is within ``tolerance`` of the expected size;
    - ``"broad_recorded"``: the field locus is more than ``tolerance`` broader
      (a compact-galaxy population dominates the candidates, as on WFC3/IR in
      #97), but the anchored selection still has ``min_stars`` candidates; the
      anchored selection is used and the field locus recorded;
    - ``"refused"``: fewer than ``min_stars`` candidates are kept. Nothing
      broader is substituted: the caller raises the pipeline's existing
      too-few-stars error (``InsufficientStarsError``: choose tier 2
      explicitly) rather than build a PSF from galaxies.

    With no expected FWHM on the adapter the field locus is the only
    reference: every candidate is kept and the guard reads ``"unanchored"``.

    Returns ``(keep_mask, record)``.
    """
    fwhm_pix = np.asarray(fwhm_pix, dtype=float)
    always = (
        np.zeros(fwhm_pix.size, dtype=bool)
        if always_keep is None
        else np.asarray(always_keep, dtype=bool)
    )
    field = field_locus(fwhm_pix)
    record = {
        "field_locus_fwhm_arcsec": field * pixel_scale if np.isfinite(field) else None,
        "expected_fwhm_arcsec": expected_fwhm_arcsec,
        "tolerance": tolerance,
    }
    if expected_fwhm_arcsec is None:
        keep = np.ones(fwhm_pix.size, dtype=bool)
        record.update(
            guard="unanchored" if keep.sum() >= min_stars else "refused",
            locus_fwhm_arcsec=record["field_locus_fwhm_arcsec"],
            n_on_locus=int(keep.sum()),
        )
        return keep, record

    limit_pix = (1.0 + tolerance) * expected_fwhm_arcsec / pixel_scale
    on_locus = np.isfinite(fwhm_pix) & (fwhm_pix <= limit_pix)
    keep = on_locus | always
    locus = float(np.median(fwhm_pix[on_locus])) * pixel_scale if on_locus.any() else None
    ratio = (field * pixel_scale / expected_fwhm_arcsec) if np.isfinite(field) else None
    record.update(
        locus_fwhm_arcsec=locus,
        max_fwhm_arcsec=limit_pix * pixel_scale,
        field_over_expected=ratio,
        n_on_locus=int(on_locus.sum()),
    )
    if keep.sum() < min_stars:
        record["guard"] = "refused"
    elif ratio is not None and ratio > 1.0 + tolerance:
        record["guard"] = "broad_recorded"
    else:
        record["guard"] = "ok"
    return keep, record


def epoch_from_header(header) -> Optional[float]:
    """Observation epoch (decimal year) from a mosaic header, or None."""
    for key in ("EXPSTART", "MJD-OBS", "MJD-AVG", "MJD-BEG"):
        value = header.get(key)
        if value is not None:
            try:
                return 2000.0 + (float(value) - 51544.5) / 365.25
            except (TypeError, ValueError):
                continue
    date = header.get("DATE-OBS")
    if date:
        try:
            from astropy.time import Time

            return float(Time(str(date)).decimalyear)
        except Exception:  # noqa: BLE001
            return None
    return None


def select_stars(
    sci: np.ndarray,
    wcs,
    selection,
    target_xy: Tuple[float, float],
    adapter,
    pixel_scale: float,
    peak_max: Optional[float],
    min_stars: int,
    exposures: Sequence = (),
    cache_dir=None,
    epoch: Optional[float] = None,
):
    """
    Route A's star list: detection cuts, saturation, then star identity.

    1. Detection and cuts (:mod:`autoreduce.psf.stars`). On up-the-ramp
       adapters the full-well rate cut ``peak_max`` is dropped and saturation
       is read from the exposures' DQ at each candidate instead (when the
       exposures can be read; otherwise no saturation cut, recorded).
    2. Gaia DR3 (cached next to the dataset): point sources matched to the
       candidates. Gaia-confirmed stars skip the roundness cut.
    3. With at least ``min_stars`` usable Gaia stars, the list is the Gaia
       stars (``reference="gaia"``). Otherwise the anchored locus
       (:func:`locus_fallback`) selects, always keeping the Gaia stars there
       are (``reference="locus"``), with the reason recorded.

    Returns ``(stars_table_or_None, record)``; ``record`` is
    ``reduction.json``'s ``psf.star_selection``.
    """
    from . import stars as stars_mod

    record: Dict = {
        "reference": None,
        "reason": None,
        "n_gaia": 0,
        "n_candidates": 0,
        "n_removed_by_saturation_cut": 0,
        "locus_fwhm_arcsec": None,
        "expected_fwhm_arcsec": getattr(adapter, "expected_psf_fwhm_arcsec", None),
        "guard": None,
    }
    sources = stars_mod.detect_sources(sci, selection)
    if sources is None:
        record.update(reference="none", reason="no star-like detections on the star-pass mosaic")
        return None, record
    x = np.asarray(sources["xcentroid"], dtype=float)
    y = np.asarray(sources["ycentroid"], dtype=float)
    ny, nx = sci.shape

    # --- Gaia --------------------------------------------------------------
    table, gaia_info = gaia_stars(wcs, sci.shape, cache_dir, valid=np.isfinite(sci))
    protected = np.zeros(len(x), dtype=bool)
    gaia_record = {k: v for k, v in gaia_info.items() if k != "cone_deg"}
    if table is not None and len(table):
        try:
            stars_rows = table[point_sources(table)]
            gx, gy = gaia_pixel_positions(stars_rows, wcs, epoch)
        except Exception as exc:  # noqa: BLE001 - an uninterpretable table: the no-Gaia route
            table = None
            gaia_record = {"source": None, "reason": f"Gaia table could not be interpreted "
                                                     f"({type(exc).__name__}: {exc})"}
    if table is not None and len(table):
        inside = np.isfinite(gx) & np.isfinite(gy) & (gx >= 0) & (gx < nx) & (gy >= 0) & (gy < ny)
        idx = np.flatnonzero(inside)
        covered = np.isfinite(sci[gy[idx].astype(int), gx[idx].astype(int)])
        idx = idx[covered]
        record["n_gaia"] = int(idx.size)
        radius = max(2.0, 0.15 / pixel_scale)
        ci, gi, match_info = match_candidates(
            np.column_stack([x, y]),
            np.column_stack([gx[idx], gy[idx]]),
            radius_pix=radius,
            search_radius_pix=1.0 / pixel_scale,
        )
        protected[ci] = True
        gaia_record.update(
            n_point_sources_in_query=int(len(stars_rows)),
            n_matched=int(ci.size),
            match_radius_pix=float(radius),
            epoch=epoch,
            **match_info,
        )

    # --- detection cuts + saturation -----------------------------------------
    up_the_ramp = bool(getattr(adapter, "up_the_ramp", False))
    cuts = stars_mod.apply_cuts(
        sources,
        selection,
        sci.shape,
        target_xy,
        peak_max=None if up_the_ramp else peak_max,
        protected=protected,
    )
    keep = cuts["keep"]
    others = cuts["round"] & ~cuts["crowded"] & cuts["edge"] & cuts["target"]
    if not up_the_ramp:
        saturation = {"method": "rate_cut" if peak_max is not None else "none", "peak_max": peak_max}
        record["n_removed_by_saturation_cut"] = int((cuts["saturated"] & others).sum())
    else:
        bits = int(getattr(adapter, "saturation_dq_bits", 0))
        saturation = {"method": "none", "peak_max": None,
                      "rate_cut_dropped": "up-the-ramp detector: the rate is fit from unsaturated reads"}
        if bits and len(exposures) and keep.any():
            ki = np.flatnonzero(keep)
            ra, dec = wcs.pixel_to_world_values(x[ki], y[ki])
            flagged, dq_info = saturated_in_exposures(ra, dec, exposures, bits)
            saturation.update(dq_info)
            if dq_info["n_exposures_read"]:
                saturation["method"] = "exposure_dq"
                keep = keep.copy()
                keep[ki[flagged]] = False
                record["n_removed_by_saturation_cut"] = int(flagged.sum())
            else:
                saturation["reason"] = "no exposure DQ could be read: no saturation cut"
        else:
            saturation["reason"] = (
                "no exposures available: no saturation cut"
                if not len(exposures)
                else ("adapter declares no saturation DQ bits" if not bits else "no candidates")
            )
    record["saturation"] = saturation
    record["n_candidates"] = int(keep.sum())
    gaia_usable = keep & protected
    record["n_gaia_usable"] = int(gaia_usable.sum())
    record["gaia"] = gaia_record

    # --- star identity -----------------------------------------------------
    if gaia_usable.sum() >= min_stars:
        record.update(
            reference="gaia",
            reason=f"{int(gaia_usable.sum())} usable Gaia DR3 stars (>= {min_stars})",
            guard="not_used",
        )
        final = gaia_usable
    else:
        if table is None:
            reason = gaia_info.get("reason", "Gaia unavailable")
        else:
            reason = f"{int(gaia_usable.sum())} usable Gaia DR3 stars (< {min_stars})"
        ki = np.flatnonzero(keep)
        fwhm = stamp_fwhm_pix(sci, x[ki], y[ki])
        on, locus = locus_fallback(
            fwhm,
            record["expected_fwhm_arcsec"],
            pixel_scale,
            min_stars,
            always_keep=protected[ki],
        )
        final = np.zeros(len(x), dtype=bool)
        final[ki[on]] = True
        record.update(
            reference="locus",
            reason=reason,
            guard=locus["guard"],
            locus_fwhm_arcsec=locus["locus_fwhm_arcsec"],
            locus=locus,
        )
    record["n_selected"] = int(final.sum())
    record["n_gaia_selected"] = int((final & protected).sum())
    return sources[final], record


def saturated_in_exposures(
    ra: np.ndarray,
    dec: np.ndarray,
    exposures: Sequence,
    dq_bits: int,
    radius_pix: float = 1.5,
) -> Tuple[np.ndarray, Dict]:
    """
    Flag sources whose core carries a saturation DQ bit in any exposure.

    Up-the-ramp detectors (WFC3/IR, NIRCam) fit the count rate from the
    unsaturated reads, so a full-well cut on the mosaic count rate rejects
    stars that are perfectly usable (#97: peaks of 108 to 1,620 e-/s against a
    91 e-/s cut). Whether a star's core really saturated is recorded per pixel
    in each calibrated exposure's DQ array; this reads it there. Each sky
    position is mapped through every SCI extension's WCS and the DQ pixels
    within ``radius_pix`` are tested against ``dq_bits``.

    Returns ``(flagged, info)``; ``info["n_exposures_read"]`` counts the
    exposures whose DQ could be read (0 means no evidence either way).
    """
    from astropy.io import fits
    from astropy.wcs import WCS

    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    flagged = np.zeros(ra.size, dtype=bool)
    n_read, errors = 0, []
    for path in exposures:
        try:
            with fits.open(path) as hdul:
                read_any = False
                for hdu in hdul:
                    if hdu.header.get("EXTNAME") != "SCI" or hdu.data is None:
                        continue
                    ver = hdu.header.get("EXTVER", 1)
                    try:
                        dq = hdul["DQ", ver].data
                    except KeyError:
                        continue
                    if dq is None:
                        continue
                    wcs = WCS(hdu.header, hdul)
                    x, y = wcs.world_to_pixel_values(ra, dec)
                    flagged |= saturated_at_pixels(dq, x, y, dq_bits, radius_pix)
                    read_any = True
                n_read += int(read_any)
        except Exception as exc:  # noqa: BLE001 - recorded; the cut then has no evidence
            errors.append(f"{Path(str(path)).name}: {type(exc).__name__}: {exc}")
    info = {"n_exposures_read": n_read, "dq_bits": int(dq_bits)}
    if errors:
        info["errors"] = errors[:5]
    return flagged, info


def saturated_at_pixels(
    dq: np.ndarray,
    x: Sequence[float],
    y: Sequence[float],
    dq_bits: int,
    radius_pix: float = 1.5,
) -> np.ndarray:
    """
    Flag pixel positions ``(x, y)`` (0-based) whose DQ pixels within
    ``radius_pix`` carry any of ``dq_bits``: the per-exposure test behind
    :func:`saturated_in_exposures`, also used directly on a single native frame
    (:mod:`autoreduce.psf.frame_epsf`). Non-finite or off-array positions are
    not flagged.
    """
    dq = np.asarray(dq)
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.atleast_1d(np.asarray(y, dtype=float))
    flagged = np.zeros(x.size, dtype=bool)
    r = int(np.ceil(radius_pix))
    oy, ox = np.mgrid[-r : r + 1, -r : r + 1]
    disc = np.hypot(ox, oy) <= radius_pix
    oy, ox = oy[disc], ox[disc]
    ny, nx = dq.shape
    for i in range(x.size):
        if not (np.isfinite(x[i]) and np.isfinite(y[i])):
            continue
        xs, ys = int(round(float(x[i]))) + ox, int(round(float(y[i]))) + oy
        inside = (xs >= 0) & (xs < nx) & (ys >= 0) & (ys < ny)
        if inside.any() and (dq[ys[inside], xs[inside]] & int(dq_bits)).any():
            flagged[i] = True
    return flagged
