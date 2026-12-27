"""
``TargetSpec.final_ra`` / ``final_dec``: a chosen sky position on the centre
pixel of the drizzled grid. AstroDrizzle is replaced by a stand-in that writes
the grid drizzlepac's ``wcs_functions.mergeWCS`` makes of the keywords.
"""

import sys
import types

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from autoreduce import instruments, pipeline
from autoreduce.drizzle import combine as combine_mod
from autoreduce.psf import stdpsf
from autoreduce.report import text as text_mod
from autoreduce.target import TargetSpec

RA, DEC = 0.001, 41.1  # the exposures straddle RA 0
CENTRE = (RA + 6.0 / 3600.0, DEC - 9.0 / 3600.0)
GRID_KEYS = {"final_ra", "final_dec", "final_outnx", "final_outny"}


def _spec(**extra):
    extra.setdefault("instrument", "wfc3_ir")
    return TargetSpec(name="t", ra=RA, dec=DEC, **extra)


def _exposure(path, dra=0.0, roll=0.0, shape=(300, 260)):
    """One chip with rolled, non-square, distorted pixels."""
    scale, t = 0.13 / 3600.0, np.deg2rad(roll)
    hdr = fits.Header()
    hdr["CTYPE1"], hdr["CTYPE2"] = "RA---TAN-SIP", "DEC--TAN-SIP"
    hdr["CRVAL1"], hdr["CRVAL2"] = RA + dra / 3600.0, DEC
    hdr["CRPIX1"], hdr["CRPIX2"] = shape[1] / 2.0, shape[0] / 2.0
    hdr["CD1_1"], hdr["CD1_2"] = -scale * np.cos(t), 0.9 * scale * np.sin(t)
    hdr["CD2_1"], hdr["CD2_2"] = scale * np.sin(t), 0.9 * scale * np.cos(t)
    hdr["A_ORDER"] = hdr["B_ORDER"] = 2
    hdr["A_0_2"], hdr["B_2_0"] = 2.0e-4, 3.0e-4  # bows the edges
    hdr["BUNIT"] = "ELECTRONS/S"
    primary = fits.PrimaryHDU()
    primary.header["EXPTIME"] = 500.0
    fits.HDUList(
        [primary]
        + [
            fits.ImageHDU(np.zeros(shape, dtype), header=hdr, name=name, ver=1)
            for name, dtype in (("SCI", np.float32), ("ERR", np.float32), ("DQ", np.int16))
        ]
    ).writeto(path)
    return path


@pytest.fixture
def exposures(tmp_path):
    return [
        _exposure(tmp_path / "a_flt.fits", roll=20.0),
        _exposure(tmp_path / "b_flt.fits", dra=2.3, roll=24.0),
    ]


def _output_header(kwargs):
    nx, ny = kwargs["final_outnx"], kwargs["final_outny"]
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [kwargs["final_ra"], kwargs["final_dec"]]
    wcs.wcs.crpix = [(nx + 1.0) / 2.0, (ny + 1.0) / 2.0]
    s = kwargs["final_scale"] / 3600.0
    wcs.wcs.cdelt = [-s, s]
    return wcs.to_header()


@pytest.fixture
def drizzle_calls(monkeypatch):
    calls = []

    def AstroDrizzle(input, output, **kwargs):
        calls.append(kwargs)
        header, shape = None, (20, 20)
        if "final_outnx" in kwargs:
            header = _output_header(kwargs)
            shape = (kwargs["final_outny"], kwargs["final_outnx"])
        for suffix in ("_sci.fits", "_wht.fits"):
            fits.PrimaryHDU(np.ones(shape, np.float32), header=header).writeto(
                f"{output}{suffix}"
            )

    module = types.ModuleType("drizzlepac.astrodrizzle")
    module.AstroDrizzle = AstroDrizzle
    package = types.ModuleType("drizzlepac")
    package.astrodrizzle = module
    monkeypatch.setitem(sys.modules, "drizzlepac", package)
    monkeypatch.setitem(sys.modules, "drizzlepac.astrodrizzle", module)
    return calls


@pytest.mark.parametrize("key", ["acs_wfc", "wfc3_uvis", "wfc3_ir"])
def test_unset_leaves_the_drizzle_keywords_alone(key, exposures):
    for n in (1, 4):
        kwargs = combine_mod.drizzle_kwargs_for(_spec(instrument=key), instruments.get(key), n)
        assert not GRID_KEYS & set(kwargs)
        assert combine_mod.grid_size_kwargs(kwargs, exposures) == {}


def test_unset_reaches_astrodrizzle_unchanged(tmp_path, exposures, drizzle_calls):
    spec, adapter = _spec(), instruments.get("wfc3_ir")
    _, _, prov = combine_mod.combine(exposures, spec, adapter, tmp_path / "work")
    assert drizzle_calls == [combine_mod.drizzle_kwargs_for(spec, adapter, 2)]
    assert "grid_centre" not in prov


@pytest.mark.parametrize(
    "given", [{"final_ra": 1.0}, {"final_dec": 1.0}, {"final_ra": 0.0}, {"final_dec": 0.0}]
)
def test_one_without_the_other_is_loud(given):
    with pytest.raises(ValueError, match="final_ra and final_dec must be set together"):
        _spec(**given)


@pytest.mark.parametrize(
    "ra, dec, field", [(400.0, 0.0, "final_ra"), (0.0, 91.0, "final_dec"), (float("nan"), 0.0, "final_ra")]
)
def test_out_of_range_is_loud(ra, dec, field):
    with pytest.raises(ValueError, match=f"{field} out of range"):
        _spec(final_ra=ra, final_dec=dec)


def test_the_position_is_the_centre_pixel_and_no_exposure_is_cut(exposures):
    spec = _spec(final_ra=CENTRE[0], final_dec=CENTRE[1])
    kwargs = combine_mod.drizzle_kwargs_for(spec, instruments.get("wfc3_ir"), 2)
    assert (kwargs["final_ra"], kwargs["final_dec"]) == CENTRE
    size = combine_mod.grid_size_kwargs(kwargs, exposures)
    nx, ny = size["final_outnx"], size["final_outny"]
    assert nx % 2 == 1 and ny % 2 == 1

    out = WCS(_output_header({**kwargs, **size}))
    x, y = out.world_to_pixel_values(*CENTRE)
    assert (float(x), float(y)) == pytest.approx(((nx - 1) / 2, (ny - 1) / 2), abs=1e-6)

    # Every pixel of every exposure, not the corners alone.
    reach = []
    for path in exposures:
        with fits.open(path) as hdul:
            shape = hdul["SCI", 1].data.shape
            wcs = WCS(hdul["SCI", 1].header)
        yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
        px, py = out.all_world2pix(*wcs.all_pix2world(xx.ravel(), yy.ravel(), 0), 0)
        assert px.min() > 0 and px.max() < nx - 1 and py.min() > 0 and py.max() < ny - 1
        reach.append([np.abs(px - x).max(), np.abs(py - y).max()])
    # ... and no larger than that needs.
    assert (np.array([nx, ny]) / 2 - np.max(reach, axis=0)).max() < 5.0


def test_a_position_off_the_exposures_is_loud(exposures):
    spec = _spec(final_ra=RA + 1.0, final_dec=DEC)
    kwargs = combine_mod.drizzle_kwargs_for(spec, instruments.get("wfc3_ir"), 2)
    with pytest.raises(ValueError, match="outside the area the exposures cover"):
        combine_mod.grid_size_kwargs(kwargs, exposures)


def test_science_and_star_pass_share_the_grid_and_it_is_recorded(
    tmp_path, exposures, drizzle_calls
):
    spec = _spec(final_ra=CENTRE[0], final_dec=CENTRE[1])
    adapter = instruments.get("wfc3_ir")
    _, _, prov = combine_mod.combine(exposures, spec, adapter, tmp_path / "work")
    combine_mod.combine_star_pass(exposures, spec, adapter, tmp_path / "work")
    science, star = drizzle_calls
    assert GRID_KEYS <= set(science)
    assert {k: science[k] for k in GRID_KEYS} == {k: star[k] for k in GRID_KEYS}
    centre = prov["grid_centre"]
    assert (centre["ra"], centre["dec"]) == CENTRE
    assert centre["grid_shape"] == [science["final_outny"], science["final_outnx"]]
    assert np.abs(centre["offset_from_centre_px_yx"]).max() < 0.01
    section = "\n".join(text_mod._drizzle_section({"drizzle": prov}))
    assert f"centred on RA {CENTRE[0]:.7f}, Dec {CENTRE[1]:.7f}" in section


def test_the_library_psf_drizzle_uses_the_science_grid(tmp_path, exposures):
    """Its grid must match the science mosaic's (_check_same_grid)."""
    spec = _spec(final_ra=CENTRE[0], final_dec=CENTRE[1])
    adapter = instruments.get("wfc3_ir")
    science = combine_mod.drizzle_kwargs_for(spec, adapter, 2)
    science.update(combine_mod.grid_size_kwargs(science, exposures))

    class _Point:
        def evaluate(self, xx, yy, flux, x_0, y_0):
            return flux * np.exp(-((xx - x_0) ** 2 + (yy - y_0) ** 2) / 2.0)

    def drizzle(input, output, **kwargs):
        shape = (kwargs["final_outny"], kwargs["final_outnx"])
        fits.PrimaryHDU(np.ones(shape, np.float32), header=_output_header(kwargs)).writeto(
            f"{output}_drz_sci.fits"
        )

    header = _output_header(science)
    header["NAXIS1"], header["NAXIS2"] = science["final_outnx"], science["final_outny"]
    _, _, kwargs, offset = stdpsf.drizzle_library_psf(
        exposures, spec, adapter, header, lambda name, ext: _Point(), (RA, DEC),
        tmp_path / "psf", drizzle_fn=drizzle,
        ivm_sky=[{"file": p.name, "extver": 1, "sky": 0.5} for p in exposures],
    )
    assert {k: kwargs[k] for k in GRID_KEYS} == {k: science[k] for k in GRID_KEYS}
    assert offset < 1e-6


@pytest.mark.parametrize("instrument", ["nircam_lw", "nirc2_narrow"])
def test_other_backends_are_loud_before_any_stage(tmp_path, instrument):
    spec = _spec(instrument=instrument, final_ra=RA, final_dec=DEC)
    with pytest.raises(ValueError, match="astrodrizzle path only"):
        pipeline.reduce_target(spec, cache_root=tmp_path / "c", output_root=tmp_path / "o")
    assert not (tmp_path / "o").exists()


def test_the_settings_table_keeps_the_decimals():
    target = _spec(final_ra=217.5011454, final_dec=41.0990398).as_dict()
    changed, _ = text_mod.settings_rows({"target": target, "instrument": "wfc3_ir"})
    rows = {r[0]: r for r in changed}
    assert rows["final_ra"][1:3] == ("217.501145", "none")
    assert rows["final_dec"][1] == "41.0990398"
