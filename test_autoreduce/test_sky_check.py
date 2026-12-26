"""
AstroDrizzle's silent sky-matching fallback (PyAutoReduce#127): detection
from synthetic drizzlepac logs, the drizzle stage raising on it, and the
environment guard for the polygon API stsci.skypac's matcher needs.
"""

import logging
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from autoreduce import instruments
from autoreduce.drizzle import combine as combine_mod
from autoreduce.drizzle import sky_check
from autoreduce.target import TargetSpec

# What drizzlepac 3.11 writes when skypac's matcher raises (drizzlepac/sky.py).
FALLBACK_LINE = (
    '[WARNING ] Reverting sky computation to "localmin" from "globalmin+match'
)
MATCH_KWARGS = {"skysub": True, "skymethod": "globalmin+match"}


class TestDetection:
    def test_fallback_line_is_detected(self):
        lines = ["[INFO    ] ***** skymatch started", FALLBACK_LINE]
        assert sky_check.sky_fallback_detected(lines)

    def test_clean_log_is_not_flagged(self):
        lines = [
            "[INFO    ] -----  Computing differences in sky values  -----",
            "[INFO    ]        -  EXT = 'SCI',1   delta(MDRIZSKY) = 0.0946453",
        ]
        assert not sky_check.sky_fallback_detected(lines)

    def test_fallback_method(self):
        assert sky_check.fallback_method("globalmin+match") == "globalmin"
        assert sky_check.fallback_method("match") == "localmin"


class TestCheckSkyMethod:
    def test_match_with_fallback_raises_naming_the_polygon_api(self):
        with pytest.raises(sky_check.SkyMatchFallbackError) as err:
            sky_check.check_sky_method(MATCH_KWARGS, [FALLBACK_LINE], api_present=False)
        msg = str(err.value)
        assert "globalmin+match" in msg and "'globalmin'" in msg
        assert "iter_polygons_flat" in msg and "spherical_geometry" in msg

    def test_match_with_fallback_and_api_present_still_raises(self):
        with pytest.raises(sky_check.SkyMatchFallbackError, match="not known"):
            sky_check.check_sky_method(MATCH_KWARGS, [FALLBACK_LINE], api_present=True)

    def test_match_without_fallback_records_match(self):
        record = sky_check.check_sky_method(MATCH_KWARGS, ["[INFO    ] fine"])
        assert record == {
            "skysub": True,
            "skymethod_configured": "globalmin+match",
            "skymethod_used": "globalmin+match",
            "sky_match_fallback": False,
        }

    def test_non_match_method_never_raises(self):
        kwargs = {"skysub": True, "skymethod": "localmin"}
        record = sky_check.check_sky_method(kwargs, [FALLBACK_LINE])
        assert record["skymethod_used"] == "localmin"

    def test_skysub_off_uses_no_method(self):
        kwargs = {"skysub": False, "skymethod": "globalmin+match"}
        record = sky_check.check_sky_method(kwargs, [FALLBACK_LINE])
        assert record["skymethod_used"] is None


class TestWatchLog:
    def test_python_logging_is_captured(self, tmp_path):
        with sky_check.watch_drizzlepac_log(tmp_path / "astrodrizzle.log") as lines:
            logging.getLogger("drizzlepac.sky").warning(
                'Reverting sky computation to "localmin" from "globalmin+match'
            )
        assert sky_check.sky_fallback_detected(lines)
        # The handler is removed afterwards.
        logging.getLogger("drizzlepac.sky").warning("Reverting sky computation")
        assert len([l for l in lines if "Reverting" in l]) == 1

    def test_only_runfile_text_from_this_run_counts(self, tmp_path):
        runfile = tmp_path / "astrodrizzle.log"
        # An earlier run's fallback, appended-to by drizzlepac, must not count.
        runfile.write_text(FALLBACK_LINE + "\n")
        with sky_check.watch_drizzlepac_log(runfile) as lines:
            with open(runfile, "a") as f:
                f.write("[INFO    ] skymatch ended\n")
        assert lines == ["[INFO    ] skymatch ended"]
        with sky_check.watch_drizzlepac_log(runfile) as lines:
            with open(runfile, "a") as f:
                f.write(FALLBACK_LINE + "\n")
        assert sky_check.sky_fallback_detected(lines)


class _FakeChip:
    def __init__(self, sky):
        self.subtractedSky = sky


class _FakeImageObject:
    """drizzlepac.imageObject.baseImageObject's shape: ``_image[ext, chip].subtractedSky``."""

    def __init__(self, filename, skies):
        self._filename = filename
        self.scienceExt = "SCI"
        self._image = {("SCI", c): _FakeChip(v) for c, v in skies.items()}

    def buildIVMmask(self, chip, dqarr, scale):
        return np.ones((2, 2), np.float32)


def _fake_drizzlepac(monkeypatch, fallback: bool, calls: list, ivm_sky=None, missing_flat=None):
    """
    A drizzlepac stand-in that writes _sci/_wht products. With ``ivm_sky``
    (``{file name: {chip: sky}}``) and an IVM weight type it builds each
    input's IVM weight map through ``imageObject.baseImageObject`` with that
    ``subtractedSky``, as drizzlepac's final drizzle does.
    """
    image_object = types.ModuleType("drizzlepac.imageObject")
    image_object.baseImageObject = _FakeImageObject

    def AstroDrizzle(input, output, **kwargs):
        calls.append(kwargs)
        if fallback:
            logging.getLogger("drizzlepac.sky").warning(
                'Reverting sky computation to "localmin" from "%s', kwargs["skymethod"]
            )
        if missing_flat is not None:
            log = logging.getLogger("drizzlepac.imageObject")
            log.warning(f"Cannot find flat field file '{missing_flat}'")
            log.warning("Treating flatfield as a constant value of '1'.")
        if ivm_sky is not None and kwargs.get("final_wht_type") == "IVM":
            for path in input:
                skies = ivm_sky[str(path).split("/")[-1]]
                img = image_object.baseImageObject(path, skies)
                for chip in skies:
                    img.buildIVMmask(chip, None, 1.0)
        for suffix in ("_sci.fits", "_wht.fits"):
            fits.PrimaryHDU(np.ones((20, 20), np.float32)).writeto(f"{output}{suffix}")

    astrodrizzle = types.ModuleType("drizzlepac.astrodrizzle")
    astrodrizzle.AstroDrizzle = AstroDrizzle
    pkg = types.ModuleType("drizzlepac")
    pkg.astrodrizzle = astrodrizzle
    pkg.imageObject = image_object
    monkeypatch.setitem(sys.modules, "drizzlepac", pkg)
    monkeypatch.setitem(sys.modules, "drizzlepac.astrodrizzle", astrodrizzle)
    monkeypatch.setitem(sys.modules, "drizzlepac.imageObject", image_object)


def _write_flt(path, mdrizsky):
    """A one-chip exposure whose SCI header carries ``mdrizsky`` (None: no keyword)."""
    sci = fits.ImageHDU(np.zeros((4, 4), np.float32), name="SCI", ver=1)
    if mdrizsky is not None:
        sci.header["MDRIZSKY"] = mdrizsky
    fits.HDUList([fits.PrimaryHDU(), sci]).writeto(path)
    return path


def _ir_spec():
    return TargetSpec(
        name="t", ra=217.517017, dec=41.099223, instrument="wfc3_ir", filter_name="F160W"
    )


class TestCombineStage:
    @pytest.mark.parametrize("key", ["acs_wfc", "wfc3_uvis", "wfc3_ir"])
    def test_hst_adapters_ask_for_matching(self, key):
        assert "match" in instruments.get(key).default_drizzle_kwargs["skymethod"]

    def test_combine_raises_on_fallback(self, tmp_path, monkeypatch):
        calls = []
        _fake_drizzlepac(monkeypatch, fallback=True, calls=calls)
        adapter = instruments.get("wfc3_ir")
        exposures = [tmp_path / "a_flt.fits", tmp_path / "b_flt.fits"]
        with pytest.raises(sky_check.SkyMatchFallbackError, match="globalmin"):
            combine_mod.combine(exposures, _ir_spec(), adapter, tmp_path / "work")
        assert calls and calls[0]["skymethod"] == "globalmin+match"

    @pytest.mark.parametrize("run", [combine_mod.combine, combine_mod.combine_star_pass])
    def test_missing_flat_stops_the_drizzle(self, tmp_path, monkeypatch, run):
        """PyAutoReduce#132: no science or star-pass mosaic is returned with a flat of 1."""
        calls = []
        _fake_drizzlepac(monkeypatch, fallback=False, calls=calls, missing_flat="cache/x_pfl.fits")
        exposures = [_write_flt(tmp_path / f"{n}_flt.fits", 0.0) for n in "ab"]
        with pytest.raises(sky_check.MissingFlatFieldError, match="cache/x_pfl.fits"):
            run(exposures, _ir_spec(), instruments.get("wfc3_ir"), tmp_path / "work")
        assert len(calls) == 1

    @pytest.mark.parametrize("run", [combine_mod.combine, combine_mod.combine_star_pass])
    def test_a_failed_drizzle_restores_the_process(self, tmp_path, monkeypatch, run):
        """
        Relative exposures reach AstroDrizzle as absolute paths, the run is
        inside the scratch directory, and only the science run records the IVM
        sky. An exception puts the working directory and drizzlepac back.
        """
        _fake_drizzlepac(monkeypatch, fallback=False, calls=[])
        original = _FakeImageObject.buildIVMmask
        seen = {}

        def fail(input, output, **kwargs):
            seen.update(input=list(input), cwd=os.getcwd(),
                        captured=_FakeImageObject.buildIVMmask is not original)
            raise ValueError("drizzle failed")

        monkeypatch.setattr(sys.modules["drizzlepac.astrodrizzle"], "AstroDrizzle", fail)
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ValueError, match="drizzle failed"):
            run([Path("a_flt.fits")], _ir_spec(), instruments.get("wfc3_ir"), Path("work"))
        assert seen["input"] == [str(tmp_path / "a_flt.fits")]
        assert Path(seen["cwd"]) == (tmp_path / "work").resolve()
        assert seen["captured"] is (run is combine_mod.combine)
        assert Path(os.getcwd()) == tmp_path.resolve()
        assert _FakeImageObject.buildIVMmask is original

    def test_combine_records_the_sky_method(self, tmp_path, monkeypatch):
        _fake_drizzlepac(monkeypatch, fallback=False, calls=[])
        adapter = instruments.get("wfc3_ir")
        exposures = [_write_flt(tmp_path / f"{n}_flt.fits", 0.0) for n in "ab"]
        _, _, prov = combine_mod.combine(exposures, _ir_spec(), adapter, tmp_path / "work")
        assert prov["sky"]["skymethod_used"] == "globalmin+match"
        assert prov["sky"]["sky_match_fallback"] is False

    def test_combine_records_the_ivm_sky_per_chip(self, tmp_path, monkeypatch):
        """
        PyAutoReduce#129: ``drizzle.sky.chips`` holds the sky each chip's
        science IVM used (``subtractedSky``), not the header MDRIZSKY, which
        on WFC3/IR is MAST's match offset (0 on one exposure).
        """
        ivm = {"a_flt.fits": {1: 0.5447}, "b_flt.fits": {1: 0.4501}}
        _fake_drizzlepac(monkeypatch, fallback=False, calls=[], ivm_sky=ivm)
        exposures = [_write_flt(tmp_path / "a_flt.fits", 0.0946),
                     _write_flt(tmp_path / "b_flt.fits", 0.0)]
        _, _, prov = combine_mod.combine(
            exposures, _ir_spec(), instruments.get("wfc3_ir"), tmp_path / "work"
        )
        assert prov["sky"]["chips"] == [
            {"file": "a_flt.fits", "extver": 1, "sky": 0.5447, "header_mdrizsky": 0.0946},
            {"file": "b_flt.fits", "extver": 1, "sky": 0.4501, "header_mdrizsky": 0.0},
        ]
        assert prov["sky"]["chips_source"] == sky_check.CHIP_SKY_FROM_IVM
        # The wrapper is gone after the run.
        assert sys.modules["drizzlepac.imageObject"].baseImageObject.buildIVMmask is (
            _FakeImageObject.buildIVMmask
        )

    def test_combine_without_ivm_records_the_header_sky(self, tmp_path, monkeypatch):
        """Another weight type builds no IVM: the post-run header MDRIZSKY, said so."""
        _fake_drizzlepac(monkeypatch, fallback=False, calls=[], ivm_sky={})
        spec = _ir_spec()
        adapter = instruments.get("wfc3_ir")
        monkeypatch.setitem(adapter.default_drizzle_kwargs, "final_wht_type", "EXP")
        exposures = [_write_flt(tmp_path / "a_flt.fits", 0.3),
                     _write_flt(tmp_path / "b_flt.fits", None)]
        _, _, prov = combine_mod.combine(exposures, spec, adapter, tmp_path / "work")
        assert [c["sky"] for c in prov["sky"]["chips"]] == [0.3, 0.0]
        assert prov["sky"]["chips_source"] == sky_check.CHIP_SKY_FROM_HEADER


class TestChipSkyRecord:
    def test_ivm_values_win_over_headers(self):
        rec = sky_check.chip_sky_record({("a", 1): 1.5, ("a", 2): 1.5}, {("a", 1): 0.1, ("a", 2): None})
        assert [(c["extver"], c["sky"], c["header_mdrizsky"]) for c in rec["chips"]] == [
            (1, 1.5, 0.1), (2, 1.5, None)]
        assert rec["chips_source"] == sky_check.CHIP_SKY_FROM_IVM

    def test_headers_when_no_ivm_was_built(self):
        rec = sky_check.chip_sky_record({}, {("a", 1): 0.2, ("b", 1): None})
        assert [c["sky"] for c in rec["chips"]] == [0.2, 0.0]  # drizzlepac reads a missing keyword as 0
        assert rec["chips_source"] == sky_check.CHIP_SKY_FROM_HEADER

    def test_capture_restores_drizzlepac(self):
        pytest.importorskip("drizzlepac.imageObject")
        from drizzlepac import imageObject

        original = imageObject.baseImageObject.buildIVMmask
        with sky_check.capture_ivm_sky() as captured:
            assert imageObject.baseImageObject.buildIVMmask is not original
        assert imageObject.baseImageObject.buildIVMmask is original
        assert captured == {}

    def test_star_pass_raises_on_fallback(self, tmp_path, monkeypatch):
        _fake_drizzlepac(monkeypatch, fallback=True, calls=[])
        adapter = instruments.get("wfc3_ir")
        exposures = [tmp_path / "a_flt.fits", tmp_path / "b_flt.fits"]
        with pytest.raises(sky_check.SkyMatchFallbackError):
            combine_mod.combine_star_pass(exposures, _ir_spec(), adapter, tmp_path / "w")


def test_installed_spherical_geometry_has_the_api_skypac_needs():
    """
    Environment guard: where the HST stack is installed, the matcher must be
    able to run. Fails on spherical_geometry 1.4.0 with stsci.skypac 1.0.12;
    fix with the `hst` extra's pin (spherical_geometry>=1.3.5,<1.4).
    """
    pytest.importorskip("drizzlepac")
    pytest.importorskip("stsci.skypac")
    assert sky_check.skypac_polygon_api_present() is True
