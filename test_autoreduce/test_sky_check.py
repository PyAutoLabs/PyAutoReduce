"""
AstroDrizzle's silent sky-matching fallback (PyAutoReduce#127): detection
from synthetic drizzlepac logs, the drizzle stage raising on it, and the
environment guard for the polygon API stsci.skypac's matcher needs.
"""

import logging
import sys
import types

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


def _fake_drizzlepac(monkeypatch, fallback: bool, calls: list):
    """A drizzlepac.astrodrizzle stand-in that writes _sci/_wht products."""

    def AstroDrizzle(input, output, **kwargs):
        calls.append(kwargs)
        if fallback:
            logging.getLogger("drizzlepac.sky").warning(
                'Reverting sky computation to "localmin" from "%s', kwargs["skymethod"]
            )
        for suffix in ("_sci.fits", "_wht.fits"):
            fits.PrimaryHDU(np.ones((20, 20), np.float32)).writeto(f"{output}{suffix}")

    astrodrizzle = types.ModuleType("drizzlepac.astrodrizzle")
    astrodrizzle.AstroDrizzle = AstroDrizzle
    pkg = types.ModuleType("drizzlepac")
    pkg.astrodrizzle = astrodrizzle
    monkeypatch.setitem(sys.modules, "drizzlepac", pkg)
    monkeypatch.setitem(sys.modules, "drizzlepac.astrodrizzle", astrodrizzle)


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

    def test_combine_records_the_sky_method(self, tmp_path, monkeypatch):
        _fake_drizzlepac(monkeypatch, fallback=False, calls=[])
        adapter = instruments.get("wfc3_ir")
        exposures = [tmp_path / "a_flt.fits", tmp_path / "b_flt.fits"]
        _, _, prov = combine_mod.combine(exposures, _ir_spec(), adapter, tmp_path / "work")
        assert prov["sky"]["skymethod_used"] == "globalmin+match"
        assert prov["sky"]["sky_match_fallback"] is False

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
