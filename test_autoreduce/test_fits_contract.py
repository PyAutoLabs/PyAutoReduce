"""
FITS output contract conformance (docs/design/fits_contract.md).

Known-answer and pure astropy (rule R2: no PyAuto* import). A star at a
known RA/Dec, a known offset east and north of the target, must land on the
pixel the contract predicts, worked out by hand rather than read from the
product's WCS: on a north-up, east-left grid with the target on the cutout's
central pixel, a star ``e`` arcsec east and ``n`` arcsec north sits at
``x = xc - e / scale`` and ``y = yc + n / scale`` (FITS order, row index
increasing north). Each product's WCS must agree with that pixel, the star's
light must be there, the CD signs must be CD1_1 < 0 and CD2_2 > 0 with no
rotation, and data.fits and noise_map.fits must carry the same WCS.

Every adapter that writes an image product has an entry in
``CONFORMANCE_TABLE``; a new adapter fails `test_every_adapter_is_covered`
until it is given one.
"""

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from autoreduce import instruments, pipeline
from autoreduce.drizzle import combine as combine_mod
from autoreduce.package import frame_facts
from autoreduce.surveys import fetch as fetch_mod
from autoreduce.surveys import pipeline as survey_pipeline
from autoreduce.target import TargetSpec

RA, DEC = 150.1, 2.2

# How each adapter is held to the contract. "mosaic": the pipeline writes a
# north-up mosaic (AstroDrizzle final_rot=0, calwebb_image3 rotation=0).
# "mosaic_xfail": writes a mosaic that does not conform yet (see the
# contract's known deviations). "survey": a service cutout passed through.
# "no_image": writes no sky image (uv tables) or cannot combine at all.
CONFORMANCE_TABLE = {
    "acs_wfc": "mosaic",
    "wfc3_uvis": "mosaic",
    "wfc3_ir": "mosaic",
    "nircam_sw": "mosaic",
    "nircam_lw": "mosaic",
    "nirc2_narrow": "mosaic_xfail",  # rotated honest WCS (known deviation 1)
    "nirc2_wide": "no_image",  # nirc2_native refuses the wide camera
    "legacy_surveys": "survey",
    "panstarrs": "survey",
    "sdss": "survey",
    "alma": "no_image",  # interferometer products are (N, 2) uv tables
}

HST_KEYS = ("acs_wfc", "wfc3_uvis", "wfc3_ir")
JWST_KEYS = ("nircam_sw", "nircam_lw")


def test_every_adapter_is_covered():
    assert set(instruments.registered_keys()) == set(CONFORMANCE_TABLE)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _star_coord(east_arcsec, north_arcsec, ra=RA, dec=DEC):
    """The sky position ``east``/``north`` arcsec from (ra, dec)."""
    import astropy.units as u

    return SkyCoord(ra, dec, unit="deg").spherical_offsets_by(
        east_arcsec * u.arcsec, north_arcsec * u.arcsec
    )


def _gaussian(shape, x, y, flux=1.0e4, sigma=1.5):
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    g = np.exp(-(((yy - y) ** 2 + (xx - x) ** 2) / (2.0 * sigma**2)))
    return flux * g / g.sum()


def _centroid(data, x0, y0, half=5):
    """Flux-weighted centroid (x, y) in a box around the guess."""
    xi, yi = int(round(x0)), int(round(y0))
    box = data[yi - half : yi + half + 1, xi - half : xi + half + 1].astype(float)
    box = box - np.median(data)
    box = np.clip(box, 0.0, None)
    yy, xx = np.mgrid[yi - half : yi + half + 1, xi - half : xi + half + 1]
    return float((xx * box).sum() / box.sum()), float((yy * box).sum() / box.sum())


def _north_up_header(scale, crpix, form, offdiag=0.0):
    """
    A mosaic header north-up at `scale` arcsec/pixel with CRVAL at the
    target. form="cd": CDi_j cards; form="pc": PCi_j with CDELTi (what
    astropy's to_header and the JWST i2d write). `offdiag` adds the
    ~1e-22-degree off-diagonal round-off real AstroDrizzle output carries.
    """
    s = scale / 3600.0
    header = fits.Header()
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CRVAL1"] = RA
    header["CRVAL2"] = DEC
    header["CRPIX1"] = crpix[0]
    header["CRPIX2"] = crpix[1]
    header["RADESYS"] = "ICRS"
    if form == "cd":
        header["CD1_1"] = -s
        header["CD1_2"] = offdiag
        header["CD2_1"] = offdiag
        header["CD2_2"] = s
    else:
        header["CDELT1"] = s
        header["CDELT2"] = s
        header["PC1_1"] = -1.0
        header["PC1_2"] = 0.0
        header["PC2_1"] = 0.0
        header["PC2_2"] = 1.0
    header["BUNIT"] = "ELECTRONS/S"
    header["EXPTIME"] = 1000.0
    return header


def _mosaic_with_star(header, shape, east, north, rng_seed=0):
    """A mosaic with a faint target and a star placed through `header`."""
    wcs = WCS(header)
    rng = np.random.default_rng(rng_seed)
    data = rng.normal(0.0, 0.01, shape)
    tx, ty = wcs.world_to_pixel_values(RA, DEC)
    data += _gaussian(shape, float(tx), float(ty), flux=200.0)
    star = _star_coord(east, north)
    sx, sy = wcs.world_to_pixel_values(star.ra.deg, star.dec.deg)
    data += _gaussian(shape, float(sx), float(sy))
    return data


def _package(tmp_path, adapter, spec, sci, header, noise=None, drizzle=None):
    """Run the pipeline's real package stage on an in-memory mosaic;
    `drizzle` is the combine provenance (the record's ``drizzle`` block)."""
    ctx = SimpleNamespace(
        spec=spec,
        adapter=adapter,
        out_dir=tmp_path,
        record={"drizzle": dict(drizzle or {}), "psf": {"method": "test"}},
        exposures=[],
    )
    if noise is None:
        noise = np.full(sci.shape, 0.01)
    wht = np.ones(sci.shape)
    psf = _gaussian(spec.psf_shape, spec.psf_shape[1] // 2, spec.psf_shape[0] // 2, 1.0)
    psf_full = _gaussian(
        spec.psf_full_shape, spec.psf_full_shape[1] // 2, spec.psf_full_shape[0] // 2, 1.0
    )
    pipeline._package(ctx, sci, header, wht, noise, psf, psf_full)
    return ctx.record


def _assert_known_answer(path, east, north, scale, tol=0.05):
    """
    The star lands on the hand-computed pixel, by WCS and by light: ``east``
    arcsec east is ``east / scale`` pixels to the LEFT of the target (lower
    x) and ``north`` arcsec north is ``north / scale`` pixels UP (higher
    FITS row). The target's own light must sit where the WCS puts the
    target, so the WCS is anchored on the image, not only self-consistent.
    """
    header = fits.getheader(path)
    data = fits.getdata(path).astype(float)
    wcs = WCS(header)
    tx, ty = (float(v) for v in wcs.world_to_pixel_values(RA, DEC))
    expected = (tx - east / scale, ty + north / scale)

    star = _star_coord(east, north)
    wx, wy = wcs.world_to_pixel_values(star.ra.deg, star.dec.deg)
    assert float(wx) == pytest.approx(expected[0], abs=0.01)
    assert float(wy) == pytest.approx(expected[1], abs=0.01)

    cx, cy = _centroid(data, *expected)
    assert cx == pytest.approx(expected[0], abs=tol)
    assert cy == pytest.approx(expected[1], abs=tol)
    lx, ly = _centroid(data, tx, ty, half=3)
    assert lx == pytest.approx(tx, abs=tol)
    assert ly == pytest.approx(ty, abs=tol)


def _assert_header_contract(path):
    header = fits.getheader(path)
    facts = frame_facts.frame_facts_from(header)
    assert facts["orientation"] == frame_facts.ORIENTATION_NORTH_UP
    assert facts["cd1_1_negative"] and facts["cd2_2_positive"]
    assert facts["y_axis_pa_deg"] == pytest.approx(0.0, abs=1e-6) or facts[
        "y_axis_pa_deg"
    ] == pytest.approx(360.0, abs=1e-6)
    assert frame_facts.PYROWS_KEY not in header
    assert header.get("BUNIT") not in (None, "")


def _assert_dataset_contract(out_dir, east, north, scale):
    data_path, noise_path = out_dir / "data.fits", out_dir / "noise_map.fits"
    for path in (data_path, noise_path):
        _assert_header_contract(path)
    _assert_known_answer(data_path, east, north, scale)
    assert fits.getdata(data_path).shape == fits.getdata(noise_path).shape
    assert frame_facts.headers_agree(
        fits.getheader(data_path), fits.getheader(noise_path)
    )
    # The PSFs are kernels on the mosaic pixel grid: no WCS, the pixel scale
    # recorded, never the PYROWS card.
    for name in ("psf.fits", "psf_full.fits"):
        header = fits.getheader(out_dir / name)
        assert "CTYPE1" not in header
        assert header["PIXSCALE"] == pytest.approx(scale)
        assert frame_facts.PYROWS_KEY not in header


# --------------------------------------------------------------------------
# HST: AstroDrizzle backend
# --------------------------------------------------------------------------


@pytest.mark.parametrize("key", HST_KEYS)
def test_hst_drizzle_grid_is_north_up(key):
    """final_rot=0 is what makes AstroDrizzle's output grid north-up (passing
    it switches on final_wcs); the adapter must never lose it."""
    adapter = instruments.get(key)
    spec = TargetSpec(name="t", ra=RA, dec=DEC, instrument=key)
    for n in (1, 2, 4):
        assert combine_mod.drizzle_kwargs_for(spec, adapter, n)["final_rot"] == 0.0


@pytest.mark.parametrize("key", HST_KEYS)
@pytest.mark.parametrize("form", ["cd", "pc"])
def test_hst_mosaic_products_conform(tmp_path, key, form):
    adapter = instruments.get(key)
    spec = TargetSpec(
        name="t", ra=RA, dec=DEC, instrument=key, cutout_shape=(61, 61)
    ).resolve_final_scale(adapter)[0]
    scale = spec.final_scale
    # CRPIX deliberately far from the cutout, as in real drizzled mosaics.
    header = _north_up_header(scale, crpix=(171.0, 93.0), form=form, offdiag=3e-22)
    header["INSTRUME"] = "ACS" if key == "acs_wfc" else "WFC3"
    east, north = 0.5, 1.0
    sci = _mosaic_with_star(header, (240, 300), east, north)

    record = _package(tmp_path, adapter, spec, sci, header)

    _assert_dataset_contract(tmp_path, east, north, scale)
    frame = record["sky_frame"]
    assert frame["conforms"] is True
    assert frame["pixel_scale_arcsec"] == pytest.approx([scale, scale])


# --------------------------------------------------------------------------
# JWST: calwebb_image3 backend (the jwst stack faked; the normalisation and
# packaging code under test is real)
# --------------------------------------------------------------------------


def _fake_jwst(monkeypatch, scale, shape, east, north, captured):
    class _Asn:
        def dump(self, format):
            return None, "{}"

    def asn_from_list(paths, rule, product_name):
        captured["product_name"] = product_name
        return _Asn()

    class Image3Pipeline:
        @staticmethod
        def call(asn_path, output_dir, save_results, in_memory, steps):
            captured["steps"] = steps
            header = _north_up_header(scale, crpix=(88.0, 140.0), form="pc")
            header["BUNIT"] = "MJy/sr"
            header["XPOSURE"] = 500.0
            sci = _mosaic_with_star(header, shape, east, north).astype(np.float32)
            hdul = fits.HDUList(
                [
                    fits.PrimaryHDU(header=fits.Header({"XPOSURE": 500.0})),
                    fits.ImageHDU(sci, header=header, name="SCI"),
                    fits.ImageHDU(np.full(shape, 0.01, np.float32), header=header, name="ERR"),
                    fits.ImageHDU(np.ones(shape, np.float32), header=header, name="WHT"),
                ]
            )
            name = captured["product_name"]
            hdul.writeto(Path(output_dir) / f"{name}_i2d.fits", overwrite=True)

    modules = {
        "jwst": types.ModuleType("jwst"),
        "jwst.associations": types.ModuleType("jwst.associations"),
        "jwst.associations.asn_from_list": types.ModuleType("jwst.associations.asn_from_list"),
        "jwst.associations.lib": types.ModuleType("jwst.associations.lib"),
        "jwst.associations.lib.rules_level3_base": types.ModuleType(
            "jwst.associations.lib.rules_level3_base"
        ),
        "jwst.pipeline": types.ModuleType("jwst.pipeline"),
    }
    modules["jwst.associations.asn_from_list"].asn_from_list = asn_from_list
    modules["jwst.associations.lib.rules_level3_base"].DMS_Level3_Base = object
    modules["jwst.pipeline"].Image3Pipeline = Image3Pipeline
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


@pytest.mark.parametrize("key", JWST_KEYS)
def test_jwst_mosaic_products_conform(tmp_path, monkeypatch, key):
    from autoreduce.drizzle import jwst_combine

    adapter = instruments.get(key)
    spec = TargetSpec(
        name="t", ra=RA, dec=DEC, instrument=key, filter_name="F150W",
        cutout_shape=(61, 61),
    ).resolve_final_scale(adapter)[0]
    scale = spec.final_scale
    east, north = 0.3, 0.6
    captured = {}
    _fake_jwst(monkeypatch, scale, (220, 260), east, north, captured)

    work = tmp_path / "work"
    sci_path, _, prov = jwst_combine.combine([], spec, adapter, work)
    # The resample is asked for a north-up grid.
    assert captured["steps"]["resample"]["rotation"] == 0.0
    assert prov["resample_kwargs"]["rotation"] == 0.0

    out = tmp_path / "out"
    out.mkdir()
    header = fits.getheader(sci_path)
    record = _package(out, adapter, spec, fits.getdata(sci_path).astype(float), header)

    _assert_dataset_contract(out, east, north, scale)
    assert record["sky_frame"]["conforms"] is True


# --------------------------------------------------------------------------
# Keck/NIRC2: native backend (known deviation)
# --------------------------------------------------------------------------


# The post-2015 narrow-camera PA offset (Service et al. 2016); the frames
# below are at MJD 59000 (2020).
_NIRC2_PA_OFFSET_DEG = 0.262
_NIRC2_INSTANGL = 0.7


def _nirc2_frames(tmp_path, rotation_deg, east, north, scale, rotator="consistent"):
    """
    Two undithered prepared frames with the target off the frame centre, at
    detector (x, y) = (25, 37), and a star `east`/`north` arcsec away, the
    detector's +y axis at `rotation_deg` east of north (0 = north up, east
    left). `rotator`: "consistent" writes ROTPOSN/INSTANGL/ROTMODE giving
    that PA; "missing" writes none; "disagree" turns the second frame's
    ROTPOSN by 1 degree.
    """
    shape = (64, 64)
    dist = []
    for axis in "XY":
        p = tmp_path / f"dist_{axis}.fits"
        fits.PrimaryHDU(np.zeros(shape, dtype=np.float32)).writeto(p)
        dist.append(p)
    theta = np.deg2rad(rotation_deg)
    # Sky offset (west, north) in pixels -> detector (dx, dy).
    west_px, north_px = -east / scale, north / scale
    dx = west_px * np.cos(theta) + north_px * np.sin(theta)
    dy = -west_px * np.sin(theta) + north_px * np.cos(theta)
    paths = []
    rng = np.random.default_rng(5)
    for i in range(2):
        data = (
            _gaussian(shape, 25.0, 37.0, flux=3.0e4)
            + _gaussian(shape, 25.0 + dx, 37.0 + dy, flux=6.0e4)
            + rng.normal(0.0, 1.0, shape)
        )
        header = fits.Header()
        header["ITIME"] = 10.0
        header["COADDS"] = 6
        header["MJD-OBS"] = 59000.0 + i * 1e-3
        header["SKYLEV"] = 1000.0
        header["DISTX"] = str(dist[0])
        header["DISTY"] = str(dist[1])
        if rotator in ("consistent", "disagree"):
            # PA = ROTPOSN - INSTANGL + offset (instruments/nirc2.py).
            rotposn = rotation_deg + _NIRC2_INSTANGL - _NIRC2_PA_OFFSET_DEG
            if rotator == "disagree" and i == 1:
                rotposn += 1.0
            header["ROTPOSN"] = rotposn
            header["INSTANGL"] = _NIRC2_INSTANGL
            header["ROTMODE"] = "position angle"
        path = tmp_path / f"f{i}.fits"
        fits.PrimaryHDU(data.astype(np.float32), header=header).writeto(path)
        paths.append(path)
    return paths


_NIRC2_XFAIL_ROTATED = (
    "known deviation 1 (fits_contract.md): nirc2_native keeps detector-frame "
    "pixels and writes an honest WCS rotated by the rotator PA, so a rotated "
    "frame is not north-up (resampling north-up is a later task)"
)
_NIRC2_XFAIL_CRVAL = (
    "known deviation 1 (fits_contract.md): nirc2_native puts CRVAL = target "
    "at the grid centre by assumption, not by locating the target, so the "
    "target's light is not where the WCS puts the target"
)


def _nirc2_mosaic(tmp_path, rotation_deg, rotator="consistent"):
    pytest.importorskip("drizzle")
    from autoreduce.drizzle import nirc2_combine

    adapter = instruments.get("nirc2_narrow")
    scale = adapter.native_scale
    spec = TargetSpec(
        name="t", ra=RA, dec=DEC, instrument="nirc2_narrow", filter_name="Kp",
        final_scale=scale, final_pixfrac=1.0, cutout_shape=(41, 41),
        psf_shape=(11, 11), psf_full_shape=(21, 21),
    )
    east, north = 0.10, 0.12
    paths = _nirc2_frames(tmp_path, rotation_deg, east, north, scale, rotator=rotator)
    work = tmp_path / "work"
    work.mkdir()
    sci_path, _, prov = nirc2_combine.combine(paths, spec, adapter, work)

    out = tmp_path / "out"
    out.mkdir()
    sci = fits.getdata(sci_path).astype(float)
    record = _package(
        out, adapter, spec, sci, fits.getheader(sci_path), drizzle=prov
    )
    return SimpleNamespace(
        out=out, record=record, prov=prov, sci_path=sci_path,
        east=east, north=north, scale=scale,
    )


@pytest.mark.parametrize("rotation_deg", [0.0, 30.0], ids=["detector_north_up", "detector_rotated"])
def test_nirc2_wcs_label_matches_the_rotator(tmp_path, rotation_deg):
    """
    The honest label (PyAutoReduce#123): the products' celestial matrix
    carries the injected rotator PA, the record says the label came from the
    rotator and names its source.
    """
    m = _nirc2_mosaic(tmp_path, rotation_deg)
    assert m.prov["wcs_from_rotator"] is True
    assert m.prov["sky_pa_deg"] == pytest.approx(rotation_deg, abs=1e-6)
    for name in ("data.fits", "noise_map.fits", "weight.fits"):
        header = fits.getheader(m.out / name)
        facts = frame_facts.frame_facts_from(header)
        pa_error = (facts["y_axis_pa_deg"] - rotation_deg + 180.0) % 360.0 - 180.0
        assert pa_error == pytest.approx(0.0, abs=1e-6)
        assert facts["cd1_1_negative"] is True  # east-left parity kept
        assert frame_facts.PYROWS_KEY not in header
    frame = m.record["sky_frame"]
    assert frame["wcs_from_rotator"] is True
    assert frame["pixels_follow_wcs"] is True
    assert frame["hdus_agree"] is True
    assert "ROTPOSN-INSTANGL+0.262 (Service et al. 2016)" == frame["pa_source"]
    assert "not verified against astrometry" in frame["caveat"]
    assert "orientation='native'" in frame["caveat"]
    if rotation_deg == 0.0:
        assert frame["orientation"] == frame_facts.ORIENTATION_NORTH_UP
    else:
        # Rotated beyond PyAutoArray's 1e-6 relative tolerance (the same
        # frame_facts.ROTATION_TOLERANCE): orientation="wcs" refuses it.
        assert frame["orientation"] == frame_facts.ORIENTATION_ROTATED
        assert frame["conforms"] is False


@pytest.mark.parametrize("rotation_deg", [0.0, 30.0, -50.0])
def test_nirc2_cd_convention_recovers_the_sky_offset(tmp_path, rotation_deg):
    """
    The CD formula checked against the light, not trusted: the measured pixel
    offset from the target to the star, mapped through the mosaic's CD
    matrix, is the injected sky offset (east, north). CRVAL is not used (it is
    at the grid centre by assumption), only the linear part.
    """
    m = _nirc2_mosaic(tmp_path, rotation_deg)
    header = fits.getheader(m.sci_path)
    data = fits.getdata(m.sci_path).astype(float)
    cd = frame_facts.celestial_matrix_from(header) * 3600.0  # arcsec / pixel
    # The star (twice the target's flux) is the brightest source.
    sy, sx = np.unravel_index(np.nanargmax(data), data.shape)
    sx, sy = _centroid(data, sx, sy, half=4)
    expected_pix = np.linalg.solve(cd, [m.east, m.north])
    tx, ty = _centroid(data, sx - expected_pix[0], sy - expected_pix[1], half=4)
    east, north = cd @ np.array([sx - tx, sy - ty])
    assert east == pytest.approx(m.east, abs=0.003)
    assert north == pytest.approx(m.north, abs=0.003)


@pytest.mark.parametrize("rotator", ["missing", "disagree"])
def test_nirc2_without_a_rotator_pa_ships_no_wcs(tmp_path, rotator):
    """
    Fallback (PyAutoReduce#123): with no derivable PA the internal mosaic keeps
    its placeholder WCS, but the delivered products carry no celestial WCS
    (so an orientation-resolving load refuses them) and the record says why.
    """
    m = _nirc2_mosaic(tmp_path, 30.0, rotator=rotator)
    assert m.prov["wcs_from_rotator"] is False
    assert m.prov["sky_pa_deg"] is None
    assert m.prov["wcs_fallback_reason"]
    for name in ("data.fits", "noise_map.fits", "weight.fits"):
        header = fits.getheader(m.out / name)
        assert frame_facts.celestial_matrix_from(header) is None
        assert not any(k.startswith(("CTYPE", "CRVAL", "CD1_", "PC1_")) for k in header)
        assert frame_facts.PYROWS_KEY not in header
    frame = m.record["sky_frame"]
    assert frame["orientation"] == frame_facts.ORIENTATION_NO_WCS
    assert frame["wcs_from_rotator"] is False
    assert frame["pixels_follow_wcs"] is False
    assert frame["conforms"] is False
    assert frame["no_wcs_reason"] == m.prov["wcs_fallback_reason"]
    assert ("lacks ROTPOSN" if rotator == "missing" else "disagree") in frame["no_wcs_reason"]
    # The pixels are today's: the delivered data are the mosaic cutout.
    assert fits.getdata(m.out / "data.fits").shape == (41, 41)


@pytest.mark.parametrize(
    "rotation_deg",
    [
        pytest.param(
            0.0, id="detector_north_up",
            marks=pytest.mark.xfail(strict=True, reason=_NIRC2_XFAIL_CRVAL),
        ),
        pytest.param(
            30.0, id="detector_rotated",
            marks=pytest.mark.xfail(strict=True, reason=_NIRC2_XFAIL_ROTATED),
        ),
    ],
)
def test_nirc2_mosaic_products(tmp_path, rotation_deg):
    """
    The final contract only (PyAutoReduce#111, Astra finding 14): pixels that
    follow the north-up header and the known sky offset recovered. Fails
    today; a real fix shows as an unexpected pass, which strict xfail turns
    into a failure asking for the marker to go.
    """
    m = _nirc2_mosaic(tmp_path, rotation_deg)
    _assert_header_contract(m.out / "data.fits")
    assert m.record["sky_frame"]["pixels_follow_wcs"] is True
    assert m.record["sky_frame"]["conforms"] is True
    _assert_known_answer(m.out / "data.fits", m.east, m.north, m.scale, tol=0.1)


# --------------------------------------------------------------------------
# Survey cutouts: the service's WCS passed through
# --------------------------------------------------------------------------


def _legacy_header(size):
    """The Legacy Surveys fits-cutout WCS form (checked 2026-12-12): CD cards,
    north-up at the requested position."""
    s = 0.262 / 3600.0
    return fits.Header(
        {
            "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
            "CRVAL1": RA, "CRVAL2": DEC,
            "CRPIX1": (size + 1) / 2.0, "CRPIX2": (size + 1) / 2.0,
            "CD1_1": -s, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": s,
            "BUNIT": "nanomaggy",
        }
    )


def _sdss_like_header(size):
    """A scan-aligned frame WCS: SDSS frames are not north-up (rotated)."""
    s = 0.396 / 3600.0
    theta = np.deg2rad(60.0)
    return fits.Header(
        {
            "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
            "CRVAL1": RA, "CRVAL2": DEC,
            "CRPIX1": (size + 1) / 2.0, "CRPIX2": (size + 1) / 2.0,
            "CD1_1": -s * np.cos(theta), "CD1_2": s * np.sin(theta),
            "CD2_1": s * np.sin(theta), "CD2_2": s * np.cos(theta),
            "BUNIT": "nanomaggy",
        }
    )


def _survey_fetcher(header_from, scale, east, north, with_ivar):
    def fetcher(ra, dec, size, bands):
        out = {}
        for band in bands:
            header = header_from(size)
            data = _mosaic_with_star(header, (size, size), east, north)
            payload = {"data": data, "header": header}
            if with_ivar:
                payload["ivar"] = np.full((size, size), 1.0e4)
            out[band] = payload
        return out

    return fetcher


@pytest.mark.parametrize(
    "key, observatory, header_from, scale",
    [
        pytest.param("legacy_surveys", "legacy", _legacy_header, 0.262, id="legacy_surveys"),
        pytest.param(
            "sdss", "sdss", _sdss_like_header, 0.396, id="sdss",
            marks=pytest.mark.xfail(
                strict=True,
                reason=(
                    "known deviation (fits_contract.md): survey cutouts pass the "
                    "service WCS through; SDSS frames are scan-aligned, not "
                    "north-up"
                ),
            ),
        ),
    ],
)
def test_survey_cutouts(tmp_path, monkeypatch, key, observatory, header_from, scale):
    adapter = instruments.get(key)
    east, north = 2.0, 4.0
    monkeypatch.setitem(
        fetch_mod.FETCHERS,
        observatory,
        _survey_fetcher(header_from, scale, east, north, adapter.noise_available),
    )
    spec = TargetSpec(
        name="t", ra=RA, dec=DEC, instrument=key, cutout_shape=(41, 41),
        survey_bands=("g",),
    )
    record = survey_pipeline.reduce_survey_target(spec, adapter, tmp_path)
    band_dir = tmp_path / key / "g"
    assert record["sky_frame"]["pass_through"] is True
    assert record["sky_frame"]["bands"]["g"]["orientation"] == (
        frame_facts.ORIENTATION_NORTH_UP
    )
    _assert_header_contract(band_dir / "data.fits")
    _assert_known_answer(band_dir / "data.fits", east, north, scale, tol=0.1)
    if adapter.noise_available:
        assert frame_facts.headers_agree(
            fits.getheader(band_dir / "data.fits"),
            fits.getheader(band_dir / "noise_map.fits"),
        )


def test_panstarrs_header_form_reads_north_up():
    """PS1 fitscut headers (checked 2026-12-12) use the deprecated
    PC001001-style cards with positive CDELTs; astropy reads them as
    north-up, east-left at the skycell's reference pixel."""
    s = 0.25 / 3600.0
    header = fits.Header(
        {
            "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
            "CRVAL1": RA, "CRVAL2": DEC, "CRPIX1": -2000.0, "CRPIX2": 3000.0,
            "CDELT1": s, "CDELT2": s,
            "PC001001": -1.0, "PC001002": 0.0, "PC002001": 0.0, "PC002002": 1.0,
        }
    )
    assert frame_facts.frame_facts_from(header)["orientation"] == (
        frame_facts.ORIENTATION_NORTH_UP
    )


# --------------------------------------------------------------------------
# reduction.json sky_frame block: schema
# --------------------------------------------------------------------------

FRAME_FACT_KEYS = {
    "contract": str,
    "contract_version": int,
    "orientation": str,
    "units": str,
    "pyrows_written": bool,
    "cd_matrix_deg": list,
    "cd1_1_negative": bool,
    "cd2_2_positive": bool,
    "y_axis_pa_deg": float,
    "pixel_scale_arcsec": list,
    "ctype": list,
}

MOSAIC_RECORD_KEYS = {
    "wcs_products": list,
    "hdus_agree": bool,
    "kernel_products": dict,
    "combine_backend": str,
    "pixels_follow_wcs": bool,
    "conforms": bool,
}


def test_sky_frame_record_schema():
    import json

    header = _north_up_header(0.05, crpix=(10.0, 10.0), form="cd")
    record = frame_facts.mosaic_frame_record(header, header.copy(), "astrodrizzle")
    for key, kind in {**FRAME_FACT_KEYS, **MOSAIC_RECORD_KEYS}.items():
        assert isinstance(record[key], kind), key
    assert record["contract"] == "docs/design/fits_contract.md"
    assert record["orientation"] == "north_up_east_left"
    assert record["units"] == "ELECTRONS/S"
    assert record["pyrows_written"] is False
    assert record["pixel_scale_arcsec"] == pytest.approx([0.05, 0.05])
    assert record["cd_matrix_deg"][0][0] == pytest.approx(-0.05 / 3600.0)
    assert record["conforms"] is True
    assert "caveat" not in record
    json.dumps(record)  # JSON-safe as written to reduction.json


@pytest.mark.parametrize(
    "cd, orientation, pa",
    [
        ([[-1.0, 0.0], [0.0, 1.0]], "north_up_east_left", 0.0),
        ([[1.0, 0.0], [0.0, 1.0]], "east_right", 0.0),
        ([[-1.0, 0.0], [0.0, -1.0]], "south_up", 180.0),
        # rot90(north_up, 3)-style legacy SLACS frame: +y points east.
        ([[0.0, 1.0], [1.0, 0.0]], "rotated", 90.0),
        # Legacy F160W-style free-angle frame.
        (None, "rotated", 306.77),
    ],
)
def test_orientation_names(cd, orientation, pa):
    s = 0.05 / 3600.0
    if cd is None:
        t = np.deg2rad(306.77)
        # +y steps (east, north) = (sin t, cos t), PA t; +x steps
        # (cos t, -sin t): the flipped (east-right) parity of the legacy F160W.
        cd = [[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]
    m = np.asarray(cd, dtype=float) * s
    header = fits.Header(
        {
            "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": RA, "CRVAL2": DEC,
            "CRPIX1": 1.0, "CRPIX2": 1.0,
            "CD1_1": m[0, 0], "CD1_2": m[0, 1], "CD2_1": m[1, 0], "CD2_2": m[1, 1],
        }
    )
    facts = frame_facts.frame_facts_from(header)
    assert facts["orientation"] == orientation
    assert facts["y_axis_pa_deg"] == pytest.approx(pa, abs=1e-6)


def test_no_wcs_and_pyrows_are_recorded():
    facts = frame_facts.frame_facts_from(fits.Header({"BUNIT": "e/s"}))
    assert facts["orientation"] == "no_wcs"
    assert facts["cd_matrix_deg"] is None
    header = _north_up_header(0.05, crpix=(10.0, 10.0), form="cd")
    header["PYROWS"] = "NATIVE"
    record = frame_facts.mosaic_frame_record(header, header.copy(), "astrodrizzle")
    assert record["pyrows_written"] is True
    assert record["conforms"] is False


def test_rotation_within_pyautoarray_tolerance_is_north_up():
    s = 0.05 / 3600.0
    m = [[-s, 0.5e-6 * s], [0.5e-6 * s, s]]
    assert frame_facts.orientation_from(np.asarray(m)) == "north_up_east_left"
    m = [[-s, 5e-6 * s], [5e-6 * s, s]]
    assert frame_facts.orientation_from(np.asarray(m)) == "rotated"


def test_hdus_disagree_on_a_shifted_crpix():
    a = _north_up_header(0.05, crpix=(10.0, 10.0), form="cd")
    b = a.copy()
    b["CRPIX1"] = 11.0
    assert not frame_facts.headers_agree(a, b)
    record = frame_facts.mosaic_frame_record(a, b, "astrodrizzle")
    assert record["hdus_agree"] is False and record["conforms"] is False


def test_nirc2_record_carries_caveat():
    header = _north_up_header(0.01, crpix=(10.0, 10.0), form="cd")
    record = frame_facts.mosaic_frame_record(header, header.copy(), "nirc2_native")
    assert record["orientation"] == "north_up_east_left"  # what the header says
    assert record["pixels_follow_wcs"] is False
    assert record["conforms"] is False
    assert "caveat" in record
