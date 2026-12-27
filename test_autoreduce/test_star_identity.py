"""
Route A star identity (PyAutoReduce#97, #108): Gaia DR3 prior, cached query,
quiet offline fallback, anchored stellar locus and its guard, ring-aware
crowding and the up-the-ramp saturation path.

Synthetic fields only; no test touches the network (conftest sets
AUTOREDUCE_OFFLINE, and the query function is monkeypatched where a query is
the point).
"""

import dataclasses
import sys
import warnings

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from autoreduce import instruments
from autoreduce.psf import star_identity as si
from autoreduce.psf import stars as stars_mod
from autoreduce.psf.epsf import MIN_STARS

SCALE = 0.05  # arcsec / pix, the ACS-like synthetic grid
N = 600
GRID = [(80 + i * 110, 80 + j * 110) for j in range(5) for i in range(5)]
STAR_XY = [(x + 0.3, y - 0.2) for x, y in GRID[:10]]
GALAXY_XY = [(float(x), float(y)) for x, y in GRID[10:]]


def _moffat(xx, yy, x0, y0, fwhm, amp, beta=2.5):
    a = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    return amp * (1.0 + ((xx - x0) ** 2 + (yy - y0) ** 2) / a**2) ** (-beta)


def _wcs(scale=SCALE):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [150.0, 2.0]
    w.wcs.crpix = [N / 2, N / 2]
    w.wcs.cdelt = [-scale / 3600.0, scale / 3600.0]
    return w


def _field(star_xy=STAR_XY, galaxy_xy=GALAXY_XY, star_amp=400.0, star_fwhm=2.0, seed=1):
    """Stars (Moffat FWHM 2 px = 0.10") and compact galaxies (FWHM 3.5 px)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((N, N), dtype=float)
    img = rng.normal(0.0, 1.0, (N, N))
    amps = np.broadcast_to(np.asarray(star_amp, dtype=float), (len(star_xy),))
    for (x, y), a in zip(star_xy, amps):
        img += _moffat(xx, yy, x, y, star_fwhm, a)
    for x, y in galaxy_xy:
        img += _moffat(xx, yy, x, y, 3.5, 150.0)
    return img


def _gaia_table(wcs, xy, g=19.0):
    """A Gaia-like table (cache format) at the given pixel positions."""
    ra, dec = wcs.pixel_to_world_values(
        np.array([p[0] for p in xy]), np.array([p[1] for p in xy])
    )
    n = len(xy)
    return Table(
        {
            "source_id": np.arange(n, dtype=np.int64) + 1,
            "ra": ra,
            "dec": dec,
            "phot_g_mean_mag": np.full(n, g),
            "parallax": np.full(n, 0.5),
            "pmra": np.full(n, -4.0),
            "pmdec": np.full(n, -6.0),
            "pmra_error": np.full(n, 0.3),
            "pmdec_error": np.full(n, 0.3),
            "astrometric_params_solved": np.full(n, 31, dtype=np.int16),
            "astrometric_excess_noise_sig": np.full(n, 0.5),
            "ruwe": np.full(n, 1.0),
        }
    )


def _write_cache(table, cache_dir, wcs=None, shape=(N, N), cone=None):
    """Write ``table`` as the Gaia cache, recording a cone covering the footprint."""
    table.meta["cone_deg"] = list(cone) if cone is not None else list(
        si.footprint_cone(wcs if wcs is not None else _wcs(), shape)
    )
    table.write(cache_dir / si.CACHE_NAME, format="ascii.ecsv", overwrite=True)


def _acs():
    return instruments.get("acs_wfc")


def _select(img, adapter, cache_dir, exposures=(), peak_max=None, scale=SCALE, wcs=None):
    return si.select_stars(
        img,
        wcs if wcs is not None else _wcs(scale),
        stars_mod.StarSelection(),
        target_xy=(-1000.0, -1000.0),
        adapter=adapter,
        pixel_scale=scale,
        peak_max=peak_max,
        min_stars=MIN_STARS,
        exposures=exposures,
        cache_dir=cache_dir,
    )


def _xy(table):
    return {
        (round(float(x)), round(float(y)))
        for x, y in zip(table["xcentroid"], table["ycentroid"])
    }


def _expected(xy):
    return {(round(x), round(y)) for x, y in xy}


# ---------------------------------------------------------------------------
# Gaia prior and cache


def test_gaia_prior_keeps_the_stars_and_drops_the_galaxies(tmp_path):
    img = _field()
    # Gaia's reference epoch differs from the observation; no epoch is given
    # here, so positions are used as cached.
    _write_cache(_gaia_table(_wcs(), STAR_XY), tmp_path)
    table, rec = _select(img, _acs(), tmp_path)
    assert rec["reference"] == "gaia"
    assert rec["gaia"]["source"] == "cache"
    assert rec["n_gaia"] == len(STAR_XY)
    assert rec["n_gaia_usable"] == len(STAR_XY)
    assert _xy(table) == _expected(STAR_XY)


def test_gaia_galaxies_are_not_stars():
    """The documented point-source filter: 2-parameter solutions and noisy,
    non-moving sources are dropped; a missing column cannot reject."""
    t = _gaia_table(_wcs(), STAR_XY[:4])
    t["astrometric_params_solved"][1] = 3  # 2-parameter solution
    t["astrometric_excess_noise_sig"][2] = 8.0  # extended: large excess noise...
    t["pmra"][2], t["pmdec"][2] = 0.1, 0.1  # ...and not moving
    t["astrometric_excess_noise_sig"][3] = 8.0  # noisy but clearly moving: a star
    assert si.point_sources(t).tolist() == [True, False, False, True]
    minimal = t["ra", "dec", "phot_g_mean_mag"]
    assert si.point_sources(minimal).all()


def test_offline_without_cache_falls_back_quietly(tmp_path):
    img = _field()
    table, info = si.gaia_stars(_wcs(), img.shape, tmp_path)
    assert table is None and info["source"] is None
    assert "offline" in info["reason"]
    stars, rec = _select(img, _acs(), tmp_path)
    assert rec["reference"] == "locus"
    assert "offline" in rec["reason"]
    assert not (tmp_path / si.CACHE_NAME).exists()


def test_missing_astroquery_falls_back_quietly(tmp_path, monkeypatch):
    monkeypatch.delenv("AUTOREDUCE_OFFLINE", raising=False)
    monkeypatch.setitem(sys.modules, "astroquery.gaia", None)  # import fails
    img = _field()
    table, info = si.gaia_stars(_wcs(), img.shape, tmp_path)
    assert table is None
    assert "astroquery unavailable" in info["reason"]
    _, rec = _select(img, _acs(), tmp_path)
    assert rec["reference"] == "locus" and "astroquery" in rec["reason"]


def test_network_error_falls_back_quietly(tmp_path, monkeypatch):
    monkeypatch.delenv("AUTOREDUCE_OFFLINE", raising=False)

    def boom(*a, **k):
        raise ConnectionError("no route to host")

    monkeypatch.setattr(si, "_query_gaia", boom)
    table, info = si.gaia_stars(_wcs(), (N, N), tmp_path)
    assert table is None and "ConnectionError" in info["reason"]


def test_query_is_cached_and_reused(tmp_path, monkeypatch):
    monkeypatch.delenv("AUTOREDUCE_OFFLINE", raising=False)
    calls = []

    def fake_query(ra, dec, radius, timeout_s):
        calls.append((ra, dec, radius))
        return _gaia_table(_wcs(), STAR_XY)

    monkeypatch.setattr(si, "_query_gaia", fake_query)
    first, info1 = si.gaia_stars(_wcs(), (N, N), tmp_path)
    assert info1["source"] == "query" and len(calls) == 1
    assert (tmp_path / si.CACHE_NAME).exists()
    # The cone covers the footprint: centre near the grid centre, radius at
    # least the half-diagonal.
    ra, dec, radius = calls[0]
    assert radius >= 0.5 * np.hypot(N, N) * SCALE / 3600.0
    second, info2 = si.gaia_stars(_wcs(), (N, N), tmp_path)
    assert info2["source"] == "cache" and len(calls) == 1
    assert len(second) == len(first)
    # An offline rerun still reads the cache.
    monkeypatch.setenv("AUTOREDUCE_OFFLINE", "1")
    third, info3 = si.gaia_stars(_wcs(), (N, N), tmp_path)
    assert info3["source"] == "cache" and len(third) == len(first)


def test_cache_not_covering_the_footprint_is_requeried_online(tmp_path, monkeypatch):
    """#111 Astra finding 7: a cache from a smaller cone is not accepted as complete."""
    small = _wcs()
    _write_cache(_gaia_table(small, STAR_XY[:3]), tmp_path, shape=(N // 4, N // 4))
    monkeypatch.delenv("AUTOREDUCE_OFFLINE", raising=False)
    calls = []

    def fake_query(ra, dec, radius, timeout_s):
        calls.append(radius)
        return _gaia_table(_wcs(), STAR_XY)

    monkeypatch.setattr(si, "_query_gaia", fake_query)
    table, info = si.gaia_stars(_wcs(), (N, N), tmp_path)
    assert info["source"] == "query" and len(calls) == 1
    assert "does not contain" in info["cache_rejected"]
    assert len(table) == len(STAR_XY)
    # The rewritten cache now covers the footprint and is reused.
    again, info2 = si.gaia_stars(_wcs(), (N, N), tmp_path)
    assert info2["source"] == "cache" and len(calls) == 1 and len(again) == len(STAR_XY)


def test_cache_not_covering_the_footprint_offline_falls_back_with_reason(tmp_path):
    _write_cache(_gaia_table(_wcs(), STAR_XY[:3]), tmp_path, shape=(N // 4, N // 4))
    table, info = si.gaia_stars(_wcs(), (N, N), tmp_path)
    assert table is None and info["source"] is None
    assert "offline" in info["reason"] and "does not contain" in info["reason"]
    # Another pointing under the same dataset name: also refused.
    ra, dec, r = si.footprint_cone(_wcs(), (N, N))
    _write_cache(_gaia_table(_wcs(), STAR_XY), tmp_path, cone=(ra + 1.0, dec, r))
    table, info = si.gaia_stars(_wcs(), (N, N), tmp_path)
    assert table is None and "does not contain" in info["reason"]


def test_cache_without_a_recorded_cone_is_not_trusted(tmp_path):
    _gaia_table(_wcs(), STAR_XY).write(tmp_path / si.CACHE_NAME, format="ascii.ecsv")
    table, info = si.gaia_stars(_wcs(), (N, N), tmp_path)
    assert table is None and "no query cone" in info["reason"]


def test_malformed_cache_is_rejected_and_matching_never_raises(tmp_path):
    bad = _gaia_table(_wcs(), STAR_XY)
    bad.remove_column("ra")
    _write_cache(bad, tmp_path)
    table, info = si.gaia_stars(_wcs(), (N, N), tmp_path)
    assert table is None and "'ra'" in info["reason"]
    stars, rec = _select(_field(), _acs(), tmp_path)
    assert rec["reference"] == "locus" and "'ra'" in rec["reason"]


@pytest.mark.parametrize("cone", [
    lambda ra, dec, r: (ra, dec, float("nan")),
    lambda ra, dec, r: (ra, dec, -r),
    lambda ra, dec, r: (float("nan"), dec, r),
    lambda ra, dec, r: (ra, float("inf"), r),
])
def test_cache_with_a_malformed_cone_is_not_trusted(tmp_path, cone):
    """Finding 15: a NaN or non-positive radius (or centre) never passes the containment check."""
    _write_cache(_gaia_table(_wcs(), STAR_XY), tmp_path, cone=cone(*si.footprint_cone(_wcs(), (N, N))))
    table, info = si.gaia_stars(_wcs(), (N, N), tmp_path)
    assert table is None and "not a finite cone" in info["reason"]


def test_cache_with_a_malformed_optional_column_falls_back(tmp_path):
    """Finding 15: a non-numeric optional column rejects the cache; selection takes the normal fallback."""
    bad = _gaia_table(_wcs(), STAR_XY)
    bad["phot_g_mean_mag"] = bad["phot_g_mean_mag"].astype(str)
    bad["phot_g_mean_mag"][0] = "bright"
    _write_cache(bad, tmp_path)
    table, info = si.gaia_stars(_wcs(), (N, N), tmp_path)
    assert table is None and "'phot_g_mean_mag'" in info["reason"]
    stars, rec = _select(_field(), _acs(), tmp_path)
    assert rec["reference"] == "locus"


def test_uninterpretable_gaia_table_takes_the_fallback(tmp_path, monkeypatch):
    _write_cache(_gaia_table(_wcs(), STAR_XY), tmp_path)

    def broken(table, max_g=si.MAX_G):
        raise ValueError("cannot interpret")

    monkeypatch.setattr(si, "point_sources", broken)
    stars, rec = _select(_field(), _acs(), tmp_path)
    assert rec["reference"] == "locus" and "could not be interpreted" in rec["gaia"]["reason"]


def test_gaia_query_is_bounded_and_leaves_no_blocking_thread(monkeypatch):
    """#111 Astra finding 8: a hung request returns at the timeout on a daemon thread."""
    import threading
    import time
    import types

    release = threading.Event()

    class HungGaia:
        @staticmethod
        def launch_job(adql):
            release.wait(30)
            raise ConnectionError("released")

    module = types.ModuleType("astroquery.gaia")
    module.Gaia = HungGaia
    monkeypatch.setitem(sys.modules, "astroquery.gaia", module)
    before = set(threading.enumerate())
    t0 = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            si._query_gaia(150.0, 2.0, 0.01, timeout_s=0.3)
        assert time.monotonic() - t0 < 5.0
        new = [t for t in threading.enumerate() if t not in before and t.is_alive()]
        assert new and all(t.daemon for t in new)  # interpreter exit does not wait
    finally:
        release.set()


def test_gaia_query_errors_in_the_worker_reach_the_caller(monkeypatch):
    import types

    class DeadGaia:
        @staticmethod
        def launch_job(adql):
            raise ConnectionError("refused")

    module = types.ModuleType("astroquery.gaia")
    module.Gaia = DeadGaia
    monkeypatch.setitem(sys.modules, "astroquery.gaia", module)
    with pytest.raises(ConnectionError, match="refused"):
        si._query_gaia(150.0, 2.0, 0.01, timeout_s=5.0)


def test_match_candidates_measures_a_bulk_offset():
    rng = np.random.default_rng(3)
    truth = rng.uniform(50, 550, (12, 2))
    gaia = truth - np.array([4.0, -3.0])  # WCS off by (4, -3) px
    cand = np.vstack([truth, rng.uniform(50, 550, (30, 2))])
    ci, gi, info = si.match_candidates(cand, gaia, radius_pix=1.5, search_radius_pix=10.0)
    assert sorted(ci.tolist()) == list(range(12))
    assert np.allclose(info["offset_pix"], [4.0, -3.0], atol=0.2)
    # Without the offset search nothing matches within 1.5 px.
    ci0, _, _ = si.match_candidates(cand, gaia, radius_pix=1.5)
    assert ci0.size == 0


def _match_all_pairs(cand_xy, gaia_xy, radius, search_radius=None, min_pairs=3):
    """The original match, which held every distance, and how many ties, pairs
    exactly at a radius and shared candidates it met."""
    info = {"offset_pix": [0.0, 0.0], "offset_pairs": 0}
    if len(cand_xy) == 0 or len(gaia_xy) == 0:
        return np.zeros(0, int), np.zeros(0, int), info, (0, 0, 0)

    def nearest(g):
        d = np.hypot(cand_xy[:, None, 0] - g[None, :, 0], cand_xy[:, None, 1] - g[None, :, 1])
        j = np.argmin(d, axis=0)  # the first candidate of a tie
        d_min = d[j, np.arange(len(g))]
        return j, d_min, int(((d == d_min).sum(axis=0) > 1).sum())

    g, on_limit = gaia_xy, 0
    if search_radius:
        j, d, _ = nearest(g)
        ok = d < search_radius
        on_limit += int((d == search_radius).sum())
        if ok.sum() >= min_pairs:
            off = np.median(cand_xy[j[ok]] - g[ok], axis=0)
            g = g + off
            info = {"offset_pix": off.tolist(), "offset_pairs": int(ok.sum())}
    j, d, n_tied = nearest(g)
    on_limit += int((d == radius).sum())
    gi = np.flatnonzero(d < radius)
    ci = j[gi]
    seen, keep = set(), []
    for k in np.argsort(d[gi]):
        if ci[k] not in seen:
            seen.add(ci[k])
            keep.append(k)
    keep = np.sort(np.asarray(keep, dtype=int))
    return ci[keep], gi[keep], info, (n_tied, on_limit, len(gi) - len(keep))


def test_match_candidates_is_the_match_over_all_pairs():
    """Identical to the last bit on random catalogues. Whole-pixel positions
    give candidates at equal distances from a star, stars which share a
    candidate and pairs exactly at the radius, which do not match."""
    rng = np.random.default_rng(5)
    n_special = np.zeros(3, int)
    for trial in range(300):
        size = int(rng.integers(10, 80))
        cand = rng.uniform(0, size, (int(rng.integers(0, 60)), 2))
        gaia = rng.uniform(0, size, (int(rng.integers(0, 25)), 2))
        if trial % 3:
            cand, gaia = np.round(cand), np.round(gaia)
        radius = float(rng.choice([1.0, 2.0, 5.0, 7.3]))
        search = [None, 5.0, 13.0][int(rng.integers(3))]
        ci, gi, info = si.match_candidates(cand, gaia, radius, search_radius_pix=search)
        ci0, gi0, info0, special = _match_all_pairs(cand, gaia, radius, search)
        assert ci.tolist() == ci0.tolist() and gi.tolist() == gi0.tolist(), trial
        assert info == info0, trial
        n_special += special
    assert (n_special > 50).all(), n_special


def test_match_candidates_ignores_non_finite_positions():
    cand = np.array([[np.nan, 5.0], [10.0, 10.0], [np.inf, 30.0], [30.0, 30.0]])
    gaia = np.array([[10.5, 10.0], [np.nan, np.nan], [30.0, 30.5]])
    ci, gi, info = si.match_candidates(cand, gaia, 1.5, search_radius_pix=2.0, min_pairs_for_offset=2)
    assert ci.tolist() == [1, 3] and gi.tolist() == [0, 2]
    assert info == {"offset_pix": [-0.25, -0.25], "offset_pairs": 2}
    ci, gi, _ = si.match_candidates(np.full((2, 2), np.nan), gaia, 1.5)
    assert ci.size == gi.size == 0


def test_match_candidates_does_not_hold_every_distance():
    """All 10,000 x 1,000 distances would take 80 MB."""
    import tracemalloc

    rng = np.random.default_rng(6)
    cand, gaia = rng.uniform(0, 4000, (10_000, 2)), rng.uniform(0, 4000, (1_000, 2))
    si.match_candidates(cand[:5], gaia[:5], 1.5)  # imports
    tracemalloc.start()
    try:
        si.match_candidates(cand, gaia, 1.5, search_radius_pix=20.0)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 10e6


def test_proper_motion_is_propagated_to_the_epoch():
    w = _wcs()
    t = _gaia_table(w, [(300.0, 300.0)])
    t["pmra"][0], t["pmdec"][0] = 0.0, 500.0  # mas/yr
    x0, y0 = si.gaia_pixel_positions(t, w, epoch=None)
    x1, y1 = si.gaia_pixel_positions(t, w, epoch=si.GAIA_EPOCH - 10.0)
    # 10 yr x 0.5"/yr = 5" = 100 px south at 0.05"/px
    assert abs(x1[0] - x0[0]) < 0.01
    assert y1[0] - y0[0] == pytest.approx(-100.0, abs=0.1)


# ---------------------------------------------------------------------------
# Anchored locus and guard


def test_locus_anchored_on_expected_fwhm_rejects_a_galaxy_dominated_population(tmp_path):
    """15 compact galaxies outnumber 10 stars: the field's own locus sits on
    the galaxies, the anchored locus keeps only the stars, and the guard
    records the broad field locus."""
    img = _field()
    table, rec = _select(img, _acs(), tmp_path)
    assert rec["reference"] == "locus"
    assert _xy(table) == _expected(STAR_XY)
    assert rec["guard"] == "broad_recorded"
    assert rec["locus"]["field_over_expected"] > 1.3
    assert rec["locus_fwhm_arcsec"] == pytest.approx(2.0 * SCALE, rel=0.05)


def test_field_median_locus_would_have_kept_the_galaxies(tmp_path):
    """The defect being fixed: the unanchored (field) locus keeps them all."""
    img = _field()
    adapter = dataclasses.replace(_acs(), expected_psf_fwhm_arcsec=None)
    table, rec = _select(img, adapter, tmp_path)
    assert rec["guard"] == "unanchored"
    assert len(table) == len(STAR_XY) + len(GALAXY_XY)


def test_gaia_stars_are_kept_by_the_locus_when_too_few_for_the_gaia_route(tmp_path):
    """Three Gaia stars (< MIN_STARS) are kept even off the anchored locus."""
    broad = [(x, y) for x, y in GALAXY_XY[:3]]
    img = _field()
    _write_cache(_gaia_table(_wcs(), broad), tmp_path)
    table, rec = _select(img, _acs(), tmp_path)
    assert rec["reference"] == "locus"
    assert "3 usable Gaia DR3 stars" in rec["reason"]
    assert rec["n_gaia_selected"] == 3
    assert _xy(table) == _expected(STAR_XY) | _expected(broad)


@pytest.mark.parametrize(
    "fwhm, guard",
    [
        ([2.0] * 10 + [2.3] * 5, "ok"),
        ([2.0] * 9 + [3.5] * 15, "broad_recorded"),
        ([2.0] * 3 + [3.5] * 20, "refused"),
    ],
)
def test_guard(fwhm, guard):
    keep, rec = si.locus_fallback(np.array(fwhm), 0.10, SCALE, MIN_STARS)
    assert rec["guard"] == guard
    assert rec["max_fwhm_arcsec"] == pytest.approx(0.13)
    assert keep.sum() == sum(f <= 2.6 for f in fwhm)


def test_guard_counts_gaia_stars_towards_min_stars():
    fwhm = np.array([2.0] * 5 + [3.5] * 20)
    always = np.zeros(fwhm.size, dtype=bool)
    always[5:8] = True
    keep, rec = si.locus_fallback(fwhm, 0.10, SCALE, MIN_STARS, always_keep=always)
    assert keep.sum() == 8 and rec["guard"] != "refused"


def test_refused_guard_raises_in_the_pipeline(tmp_path, monkeypatch):
    """A refused locus is the existing too-few-stars contract, never a PSF
    built from galaxies. Route A only: the HST default (stdpsf) needs no stars."""
    from autoreduce import pipeline as pl
    from autoreduce.psf.epsf import InsufficientStarsError
    from autoreduce.target import TargetSpec

    img = _field(star_xy=STAR_XY[:3])
    w = _wcs()
    header = w.to_header()
    spec = TargetSpec(name="synthetic", ra=150.0, dec=2.0, final_scale=SCALE, psf_backend="epsf")
    ctx = pl._StageContext(
        spec=spec, adapter=_acs(), cache=None, out_dir=tmp_path, work_dir=tmp_path
    )
    ctx.record["drizzle"] = {"single_exposure_branch": True}
    exp = tmp_path / "exp_flc.fits"
    fits.PrimaryHDU(header=fits.Header({"EXPTIME": 400.0})).writeto(exp)
    ctx.exposures = [exp]
    with pytest.raises(InsufficientStarsError, match="anchored"):
        pl._psf(ctx, img, header)


def test_refused_guard_does_not_stop_the_hst_default(tmp_path, monkeypatch):
    """The HST default (psf_backend=None -> "stdpsf") takes the library PSF
    even when the field is too star-poor for route A (#117)."""
    from autoreduce import pipeline as pl
    from autoreduce.psf import fallback
    from autoreduce.target import TargetSpec

    img = _field(star_xy=STAR_XY[:3])
    header = _wcs().to_header()
    spec = TargetSpec(name="synthetic", ra=150.0, dec=2.0, final_scale=SCALE)
    ctx = pl._StageContext(spec=spec, adapter=_acs(), cache=None, out_dir=tmp_path, work_dir=tmp_path)
    assert ctx.spec.psf_backend == "stdpsf"
    ctx.record["drizzle"] = {"single_exposure_branch": True}
    exp = tmp_path / "exp_flc.fits"
    fits.PrimaryHDU(header=fits.Header({"EXPTIME": 400.0})).writeto(exp)
    ctx.exposures = [exp]
    called = {}

    def fake_model_psf(exposures, spec, adapter, header, work_dir, **kw):
        called["stars"] = kw.get("stars")
        k = np.zeros((21, 21)); k[10, 10] = 1.0
        f = np.zeros((61, 61)); f[30, 30] = 1.0
        return k, f, {"method": "stdpsf"}, {"models": {}}

    monkeypatch.setattr(fallback, "model_psf", fake_model_psf)
    psf, _full = pl._psf(ctx, img, header)
    assert "stars" in called and ctx.record["psf"]["method"] == "stdpsf"
    assert ctx.record["psf"]["star_selection"]["guard"] == "refused"


# ---------------------------------------------------------------------------
# Crowding and the up-the-ramp saturation path


def test_ring_detections_do_not_crowd_out_their_star():
    x = np.array([100.0, 110.0, 117.0, 300.0, 310.0])
    y = np.array([100.0, 100.0, 100.0, 300.0, 300.0])
    peak = np.array([1000.0, 5.0, 3.0, 100.0, 80.0])
    keep = stars_mod.reject_crowded(x, y, 25.0, peak=peak, neighbour_peak_ratio=0.05)
    # The bright star survives its faint ring detections; the ring detections
    # are dropped (the star is their neighbour); a real pair is dropped.
    assert keep.tolist() == [True, False, False, False, False]
    old = stars_mod.reject_crowded(x, y, 25.0)
    assert not old.any()


def _flt(path, wcs, saturated_xy=(), bits=256):
    sci = fits.ImageHDU(np.zeros((N, N), np.float32), header=wcs.to_header(), name="SCI")
    dq = np.zeros((N, N), np.int16)
    for x, y in saturated_xy:
        dq[int(round(y)), int(round(x))] = bits
    hdul = fits.HDUList(
        [fits.PrimaryHDU(), sci, fits.ImageHDU(dq, header=wcs.to_header(), name="DQ")]
    )
    hdul[1].header["EXTVER"] = 1
    hdul[2].header["EXTVER"] = 1
    hdul.writeto(path)
    return path


def test_up_the_ramp_keeps_bright_unsaturated_stars_and_reads_saturation_from_dq(tmp_path):
    """Up-the-ramp: stars brighter than the old full-well rate cut are kept,
    and only the star whose core is DQ-flagged saturated is removed."""
    bright = 3000.0
    img = _field(galaxy_xy=[], star_amp=bright)
    peak_max = 0.5 * bright  # the old rate cut rejects every star
    old = stars_mod.find_stars(img, stars_mod.StarSelection(), (-1000.0, -1000.0), peak_max)
    assert old is None or len(old) == 0

    ir_like = dataclasses.replace(
        instruments.get("wfc3_ir"), expected_psf_fwhm_arcsec=2.0 * SCALE
    )
    w = _wcs()
    flagged = STAR_XY[0]
    flt = _flt(tmp_path / "x_flt.fits", w, saturated_xy=[flagged], bits=2048)
    table, rec = _select(img, ir_like, tmp_path, exposures=[flt], peak_max=peak_max)
    assert rec["saturation"]["method"] == "exposure_dq"
    assert rec["saturation"]["peak_max"] is None
    assert rec["n_removed_by_saturation_cut"] == 1
    assert _xy(table) == _expected(STAR_XY[1:])


def test_star_table_keeps_our_column_names():
    """photutils 3 calls the positions ``x_centroid`` / ``y_centroid``; our
    tables keep ``xcentroid`` / ``ycentroid`` and read without a deprecation
    warning (photutils 4 removes its old names)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = stars_mod.detect_sources(_field(galaxy_xy=[]), stars_mod.StarSelection())
        assert _xy(table) == _expected(STAR_XY)
    assert {"xcentroid", "ycentroid"} <= set(table.colnames)
    assert not {"x_centroid", "y_centroid"} & set(table.colnames)


def test_no_detections_is_recorded_not_warned(tmp_path):
    """An empty field is reported once, in the star_selection record."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table, rec = _select(_field(star_xy=[], galaxy_xy=[]), _acs(), tmp_path)
    assert table is None
    assert rec["reference"] == "none"
    assert rec["reason"] == "no star-like detections on the star-pass mosaic"


def test_up_the_ramp_without_exposures_records_no_saturation_cut(tmp_path):
    img = _field(galaxy_xy=[], star_amp=3000.0)
    ir_like = dataclasses.replace(
        instruments.get("wfc3_ir"), expected_psf_fwhm_arcsec=2.0 * SCALE
    )
    table, rec = _select(img, ir_like, tmp_path, exposures=[], peak_max=10.0)
    assert rec["saturation"]["method"] == "none"
    assert "no exposures" in rec["saturation"]["reason"]
    assert len(table) == len(STAR_XY)


def test_rate_cut_still_applies_off_the_ramp_and_is_counted(tmp_path):
    amps = [3000.0] * 2 + [400.0] * 8
    img = _field(galaxy_xy=[], star_amp=amps)
    table, rec = _select(img, _acs(), tmp_path, peak_max=1000.0)
    assert rec["saturation"]["method"] == "rate_cut"
    assert rec["n_removed_by_saturation_cut"] == 2
    assert _xy(table) == _expected(STAR_XY[2:])


def test_adapters_declare_star_identity_facts():
    assert instruments.get("wfc3_ir").up_the_ramp
    assert instruments.get("wfc3_ir").saturation_dq_bits == 256 | 2048
    assert instruments.get("nircam_sw").up_the_ramp
    assert not instruments.get("acs_wfc").up_the_ramp
    assert not instruments.get("wfc3_uvis").up_the_ramp
    for key in ("acs_wfc", "wfc3_uvis", "wfc3_ir", "nircam_sw", "nircam_lw"):
        fwhm = instruments.get(key).expected_psf_fwhm_arcsec
        assert fwhm is not None and 0.03 < fwhm < 0.3
    assert instruments.get("nirc2_narrow").expected_psf_fwhm_arcsec is None
