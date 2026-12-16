"""The alignment trigger and the shift-only refinement (PyAutoReduce#137)."""

from types import SimpleNamespace

import numpy as np
import pytest

from autoreduce import instruments
from autoreduce.align import diagnostics as align
from autoreduce.align import source_match
from autoreduce.drizzle.combine import drizzle_kwargs_for
from autoreduce.target import TargetSpec

RA, DEC, SCALE = 150.0, 40.0, 0.128
IR = instruments.get("wfc3_ir")


def _exposure(path, shift_px=(0.0, 0.0), dither=(0.0, 0.0), n_stars=12, seed=0):
    """One IR-like exposure whose stars sit ``shift_px`` (x, y) from where its WCS says."""
    from astropy.io import fits
    from astropy.wcs import WCS

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [RA, DEC]
    w.wcs.crpix = [100.5 + dither[0], 100.5 + dither[1]]
    w.wcs.cdelt = [-SCALE / 3600, SCALE / 3600]
    rng = np.random.default_rng(42)
    sky = rng.uniform(-9.5, 9.5, size=(n_stars, 2)) / 3600
    x, y = w.world_to_pixel_values(RA + sky[:, 0] / np.cos(np.deg2rad(DEC)), DEC + sky[:, 1])
    yy, xx = np.mgrid[:200, :200]
    sci = np.random.default_rng(seed).normal(0.5, 0.02, (200, 200))
    for a, b in zip(x, y):
        sci += 20 * np.exp(-0.5 * ((xx - a - shift_px[0]) ** 2 + (yy - b - shift_px[1]) ** 2))
    h = w.to_header()
    fits.HDUList([
        fits.PrimaryHDU(),
        fits.ImageHDU(sci, h, name="SCI", ver=1),
        fits.ImageHDU(np.full(sci.shape, 0.02), h, name="ERR", ver=1),
        fits.ImageHDU(np.zeros(sci.shape, np.int16), h, name="DQ", ver=1),
    ]).writeto(path)
    return path


def _set(tmp_path, shifts, **kw):
    return [
        _exposure(tmp_path / f"e{i}_flt.fits", shift_px=s, dither=(1.5 * i, -2.5 * i), seed=i, **kw)
        for i, s in enumerate(shifts)
    ]


def test_aligned_exposures_are_used_as_delivered(tmp_path):
    paths = _set(tmp_path, [(0, 0), (0.03, 0), (0, -0.03)])
    (tmp_path / "aligned").mkdir()  # left by an earlier run
    out, rec = align.refine(paths, IR, 528, 0.1, tmp_path / "aligned")
    assert out == paths and rec["refined"] is False
    assert rec["a_priori"]["measured"] and rec["a_priori"]["max_offset_px"] < 0.1
    assert not (tmp_path / "aligned").exists()


def test_misaligned_exposures_are_shifted_on_copies(tmp_path):
    paths = _set(tmp_path, [(0.3, 0), (-0.3, 0.2), (0, -0.2)])
    before = [p.read_bytes() for p in paths]
    out, rec = align.refine(paths, IR, 528, 0.1, tmp_path / "aligned")
    assert rec["refined"] is True
    # +x is west here: the first exposure's stars sit 0.3 px west of the mean.
    east, north = rec["a_priori"]["offsets_px"]["e0_flt.fits"]
    assert east == pytest.approx(-0.3, abs=0.03) and north == pytest.approx(0.0, abs=0.03)
    assert rec["after"]["max_offset_px"] < 0.02
    assert [p.name for p in out] == [p.name for p in paths]
    assert all(p.parent.name == "aligned" for p in out)
    assert [p.read_bytes() for p in paths] == before  # the cache is untouched


def test_the_mean_position_is_kept(tmp_path):
    """The offsets sum to zero, so the absolute frame does not move."""
    rec = align.measure_offsets(_set(tmp_path, [(0.5, 0), (0, 0), (0.1, 0.3)]), IR, 528)
    assert np.allclose(np.sum(list(rec["offsets_px"].values()), axis=0), 0.0, atol=1e-9)


def test_one_unmeasurable_exposure_stops_the_refinement(tmp_path):
    paths = _set(tmp_path, [(0.4, 0), (-0.4, 0)])
    paths.append(_exposure(tmp_path / "blank_flt.fits", n_stars=0))
    out, rec = align.refine(paths, IR, 528, 0.1, tmp_path / "aligned")
    assert out == paths and rec["refined"] is False
    assert "blank_flt.fits" in rec["decision"]


def test_insignificant_offsets_are_not_removed(tmp_path, monkeypatch):
    paths = _set(tmp_path, [(0.06, 0), (-0.06, 0)])
    monkeypatch.setattr(source_match, "ERROR_FLOOR_PX", 0.2)
    out, rec = align.refine(paths, IR, 528, 0.01, tmp_path / "aligned")
    assert out == paths and "standard errors" in rec["decision"]


def test_single_exposure(tmp_path):
    out, rec = align.refine(_set(tmp_path, [(0, 0)]), IR, 528, 0.1, tmp_path / "a")
    assert len(out) == 1 and "one exposure" in rec["decision"]


def test_align_stage_replaces_the_exposures(tmp_path):
    from autoreduce import pipeline

    ctx = SimpleNamespace(
        adapter=IR, work_dir=tmp_path / "work", record={},
        exposures=_set(tmp_path, [(0.3, 0), (-0.3, 0)]),
        spec=TargetSpec(name="t", ra=RA, dec=DEC, instrument="wfc3_ir"),
    )
    pipeline._align(ctx)
    assert ctx.record["align"]["refined"] is True
    assert {p.parent for p in ctx.exposures} == {tmp_path / "work" / "aligned"}


class TestNoStackRejection:
    def test_kwargs(self):
        spec = TargetSpec(name="t", ra=RA, dec=DEC, instrument="wfc3_ir", cr_method="none")
        kw = drizzle_kwargs_for(spec, IR, 4)
        assert not (kw["driz_cr"] or kw["median"] or kw["blot"])
        # The default resetbits clears flags an earlier drizzle left behind.
        assert "resetbits" not in kw
        asked = TargetSpec(name="t", ra=RA, dec=DEC, instrument="wfc3_ir", cr_method="driz_cr")
        assert drizzle_kwargs_for(asked, IR, 4)["driz_cr"] is True

    @pytest.mark.parametrize("key, method", [
        ("wfc3_ir", "none"), ("acs_wfc", "driz_cr"), ("wfc3_uvis", "driz_cr"), ("nircam_lw", "driz_cr"),
    ])
    def test_instrument_default(self, key, method):
        adapter = instruments.get(key)
        spec = TargetSpec(name="t", ra=RA, dec=DEC, instrument=key)
        resolved, source = spec.resolve_cr_method(adapter)
        assert (resolved.cr_method, source) == (method, "adapter")
        assert resolved.resolve_cr_method(adapter)[1] == "user"
        if key != "nircam_lw":
            assert drizzle_kwargs_for(spec, adapter, 4)["driz_cr"] is (method == "driz_cr")

    def test_refused_without_up_the_ramp_rejection(self, tmp_path):
        from autoreduce.pipeline import reduce_target

        spec = TargetSpec(name="t", ra=RA, dec=DEC, instrument="acs_wfc", cr_method="none")
        with pytest.raises(ValueError, match="up the ramp"):
            reduce_target(spec, tmp_path / "cache", tmp_path / "out")
