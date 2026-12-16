"""Keck ground stages: adapters, calibrate, sky, registration (numpy/astropy)."""

import numpy as np
import pytest

from autoreduce import instruments
from autoreduce.align.registration import offsets_to_reference, phase_offset
from autoreduce.calibrate import build_calibrations, calibrate_frame
from autoreduce.instruments.nirc2 import (
    DISTORTION_EPOCH_BOUNDARY_MJD,
    NIRC2_DETECTOR,
    distortion_solution_for_mjd,
)
from autoreduce.sky import running_sky_subtract


class TestNirc2Adapters:
    def test_registered(self):
        narrow = instruments.get("nirc2_narrow")
        wide = instruments.get("nirc2_wide")
        assert narrow.archive == "koa"
        assert narrow.observatory == "keck"
        assert narrow.combine_backend == "nirc2_native"
        assert narrow.native_scale == pytest.approx(0.009942)
        assert wide.native_scale == pytest.approx(0.039686)

    def test_space_adapters_unaffected(self):
        assert instruments.get("acs_wfc").archive == "mast"
        assert instruments.get("nircam_sw").archive == "mast"

    def test_distortion_epoch_routing(self):
        assert distortion_solution_for_mjd(56000.0) == "yelda2010"
        assert (
            distortion_solution_for_mjd(DISTORTION_EPOCH_BOUNDARY_MJD + 1)
            == "service2016"
        )
        with pytest.raises(ValueError):
            distortion_solution_for_mjd(0.0)

    def test_sharp_scale_convention(self):
        # 10 mas narrow / 40 mas wide (Chen et al. 2019).
        assert instruments.get("nirc2_narrow").recommended_final_scale == 0.010
        assert instruments.get("nirc2_wide").recommended_final_scale == 0.040


class TestCalibrate:
    def _calib(self, shape=(32, 32)):
        rng = np.random.default_rng(1)
        darks = [np.full(shape, 10.0) + rng.normal(0, 0.1, shape) for _ in range(3)]
        flat_on = [np.full(shape, 2000.0) + rng.normal(0, 5.0, shape) for _ in range(3)]
        flat_off = [np.full(shape, 500.0) + rng.normal(0, 5.0, shape) for _ in range(3)]
        return darks, flat_on, flat_off

    def test_flat_normalised_and_lamp_off_subtracted(self):
        darks, flat_on, flat_off = self._calib()
        calib = build_calibrations(darks, flat_on, flat_off)
        assert np.median(calib.master_flat) == pytest.approx(1.0, abs=1e-6)
        assert calib.provenance["n_flat_off_frames"] == 3

    def test_dead_and_hot_pixels_flagged(self):
        darks, flat_on, flat_off = self._calib()
        for f in flat_on:
            f[5, 5] = 500.0  # dead: no lamp response above the off level
        for d in darks:
            d[7, 7] = 500.0  # hot
        calib = build_calibrations(darks, flat_on, flat_off)
        assert calib.bad_pixel_mask[5, 5]
        assert calib.bad_pixel_mask[7, 7]
        assert calib.provenance["n_bad_pixels"] >= 2

    def test_calibrate_frame_units_and_bads(self):
        darks, flat_on, flat_off = self._calib()
        for f in flat_on:
            f[5, 5] = 500.0
        calib = build_calibrations(darks, flat_on, flat_off)
        raw = np.full((32, 32), 100.0)  # per-coadd DN
        out = calibrate_frame(raw, calib, gain_e_per_dn=4.0, coadds=6)
        # (100 - 10 dark) DN * 4 e-/DN * 6 coadds, flat ~ 1.
        finite = out[np.isfinite(out)]
        assert np.median(finite) == pytest.approx(90.0 * 4.0 * 6.0, rel=0.01)
        assert np.isnan(out[5, 5])

    def test_no_darks_is_allowed_and_recorded(self):
        _, flat_on, flat_off = self._calib()
        calib = build_calibrations([], flat_on, flat_off)
        assert calib.master_dark is None
        assert calib.provenance["dark_subtraction"] is False
        raw = np.full((32, 32), 100.0)
        out = calibrate_frame(raw, calib, gain_e_per_dn=4.0, coadds=1)
        assert np.median(out[np.isfinite(out)]) == pytest.approx(400.0, rel=0.01)

    def test_garbage_flat_fails_loudly(self):
        with pytest.raises(ValueError, match="non-positive median"):
            build_calibrations([], [np.zeros((8, 8))], None)


class TestRunningSky:
    def _frames(self, n=8, shape=(48, 48), source=True):
        rng = np.random.default_rng(2)
        frames = []
        for i in range(n):
            sky = 1000.0 + 50.0 * i  # K'-band sky drifting in time
            frame = sky + rng.normal(0, 3.0, shape)
            if source:
                frame[20:28, 20:28] += 500.0  # the target, same dither spot
            frames.append(frame)
        return frames

    def test_removes_time_varying_sky(self):
        subtracted, prov = running_sky_subtract(self._frames(), window=4)
        for sub in subtracted:
            background = np.concatenate([sub[:10].ravel(), sub[-10:].ravel()])
            assert abs(np.median(background)) < 5.0
        assert len(prov["sky_levels_e"]) == 8
        assert prov["sky_levels_e"][-1] > prov["sky_levels_e"][0]

    def test_source_survives_subtraction(self):
        subtracted, _ = running_sky_subtract(self._frames(), window=4)
        # An un-dithered source is the worst case for in-field sky (it sits
        # in every window frame); the object mask is what protects it.
        core = subtracted[4][22:26, 22:26]
        assert np.median(core) > 400.0

    def test_single_frame_uses_own_median(self):
        # A lone frame (short PSF-star visit) gets its own sigma-clipped
        # median as the sky, with the fallback recipe recorded.
        subtracted, prov = running_sky_subtract(self._frames(n=1), window=4)
        assert "own sigma-clipped median" in prov["recipe"]
        background = np.concatenate(
            [subtracted[0][:10].ravel(), subtracted[0][-10:].ravel()]
        )
        assert abs(np.median(background)) < 5.0

    def test_time_gap_grouping(self):
        from autoreduce.sky import group_by_time_gaps

        mjds = [59000.0, 59000.001, 59000.5, 59000.501, 59001.5]
        groups = group_by_time_gaps(mjds, gap_s=600.0)
        assert [sorted(g) for g in groups] == [[0, 1], [2, 3], [4]]


class TestRegistration:
    def _frame(self, shape=(64, 64), at=(32.0, 32.0)):
        yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
        return np.exp(-(((yy - at[0]) ** 2 + (xx - at[1]) ** 2) / (2 * 2.0**2)))

    def test_recovers_integer_shift(self):
        # Convention (what nirc2_combine subtracts in the pixmap):
        # offset = source position in frame minus position in reference.
        ref = self._frame()
        shifted = self._frame(at=(35.0, 30.0))
        dy, dx = phase_offset(ref, shifted)
        assert dy == pytest.approx(3.0, abs=0.05)
        assert dx == pytest.approx(-2.0, abs=0.05)

    def test_subpixel_shift(self):
        ref = self._frame()
        shifted = self._frame(at=(32.6, 31.7))
        dy, dx = phase_offset(ref, shifted)
        assert dy == pytest.approx(0.6, abs=0.15)
        assert dx == pytest.approx(-0.3, abs=0.15)

    def test_first_frame_is_reference(self):
        frames = [self._frame(), self._frame(at=(30.0, 34.0))]
        offsets = offsets_to_reference(frames)
        assert offsets[0] == (0.0, 0.0)

    def test_nan_tolerant(self):
        ref = self._frame()
        shifted = self._frame(at=(36.0, 28.0))
        shifted[0:4, 0:4] = np.nan
        dy, dx = phase_offset(ref, shifted)
        assert np.isfinite(dy) and np.isfinite(dx)

    def test_gain_read_noise_constants_sane(self):
        # The blank-sky closure validates these on real data; here just pin
        # the adapter-owned values the noise model uses.
        assert NIRC2_DETECTOR.gain_e_per_dn == 4.0
        assert NIRC2_DETECTOR.read_noise_e_cds == 38.0


class TestRotatorKeywords:
    """ROTPOSN/INSTANGL/ROTMODE are read when present and never required
    (PyAutoReduce#123)."""

    def _raw(self, tmp_path, name, **extra):
        from astropy.io import fits

        header = fits.Header()
        header["MJD-OBS"] = 59000.0
        header["ITIME"] = 10.0
        header["COADDS"] = 6
        header["DATE-OBS"] = "2020-05-31"
        for key, value in extra.items():
            header[key] = value
        path = tmp_path / name
        fits.PrimaryHDU(np.zeros((4, 4), np.float32), header=header).writeto(path)
        return path

    def test_read_when_present(self, tmp_path):
        from autoreduce.acquire.koa import frame_facts_from_headers

        path = self._raw(
            tmp_path, "a.fits", ROTPOSN=31.5, INSTANGL=0.7, ROTMODE="position angle"
        )
        (fact,) = frame_facts_from_headers([path])
        assert fact["rotposn"] == pytest.approx(31.5)
        assert fact["instangl"] == pytest.approx(0.7)
        assert fact["rotmode"] == "position angle"

    def test_missing_keys_are_none(self, tmp_path):
        from autoreduce.acquire.koa import frame_facts_from_headers

        (fact,) = frame_facts_from_headers([self._raw(tmp_path, "b.fits")])
        assert fact["rotposn"] is None
        assert fact["instangl"] is None
        assert fact["rotmode"] is None

    def test_narrow_camera_offset_by_epoch(self):
        from autoreduce.instruments.nirc2 import narrow_camera_rotation_for_mjd

        before = narrow_camera_rotation_for_mjd(DISTORTION_EPOCH_BOUNDARY_MJD - 1.0)
        assert before == (0.252, "Yelda et al. 2010")
        # 2015-2018: nobody knows whether the further turn had begun.
        for mjd in (DISTORTION_EPOCH_BOUNDARY_MJD, 58483.9):
            offset, source = narrow_camera_rotation_for_mjd(mjd)
            assert offset == 0.262 and source.startswith("Service et al. 2016; uncertain")
        offset, source = narrow_camera_rotation_for_mjd(58484.0)  # 2019-01-01
        assert offset == pytest.approx(0.380) and "uncertain" not in source

    @pytest.mark.parametrize("mjd, rotator, measured", [
        (53433.6, 0.0, -0.256),  # M5, 2005
        (58624.6, 0.0, -0.372),  # M92, 2019
        (58625.6, 0.0, -0.377),
        (59531.2, 90.0, 89.567),  # M15, 2021
        (59531.2, 90.0, 89.523),
        (59531.3, 45.0, 44.654),
        (59531.3, 45.0, 44.599),
        (59531.3, 45.0, 44.638),
    ])
    def test_sky_position_angle_matches_gaia(self, mjd, rotator, measured):
        """The PA of +y solved against Gaia DR3 on KOA cluster frames (PyAutoReduce#145)."""
        from astropy.io import fits

        from autoreduce.drizzle.nirc2_combine import sky_position_angle

        h = fits.Header({"MJD-OBS": mjd, "ROTPOSN": rotator + 0.7, "INSTANGL": 0.7})
        error = (sky_position_angle([h])["sky_pa_deg"] - measured + 180.0) % 360.0 - 180.0
        assert abs(error) < 0.12

    def test_sky_position_angle_from_headers(self):
        from astropy.io import fits

        from autoreduce.drizzle.nirc2_combine import sky_position_angle

        def header(rotposn, mjd=59000.0, **extra):
            h = fits.Header()
            h["MJD-OBS"] = mjd
            h["ROTPOSN"] = rotposn
            h["INSTANGL"] = 0.7
            for key, value in extra.items():
                h[key] = value
            return h

        got = sky_position_angle([header(30.7), header(30.705)])
        assert got["wcs_from_rotator"] is True
        assert got["sky_pa_deg"] == pytest.approx(29.6225, abs=1e-9)
        assert "Service et al. 2016" in got["pa_source"]
        # Pre-2015 offset.
        early = sky_position_angle([header(30.7, mjd=56000.0)])
        assert early["sky_pa_deg"] == pytest.approx(29.748)
        # Wrap-around agreement: 359.999 and 0.001 are 0.002 deg apart.
        wrap = sky_position_angle([header(0.7 + 0.379), header(0.7 + 0.381)])
        assert wrap["wcs_from_rotator"] is True
        assert wrap["sky_pa_deg"] == pytest.approx(0.0, abs=1e-9)
        # Disagreeing, missing and non-PA-mode frames fall back with a reason.
        bad = sky_position_angle([header(30.7), header(31.7)])
        assert bad["wcs_from_rotator"] is False and "disagree" in bad["reason"]
        missing = fits.Header({"MJD-OBS": 59000.0})
        lack = sky_position_angle([header(30.7), missing])
        assert lack["wcs_from_rotator"] is False and "ROTPOSN" in lack["reason"]
        vert = sky_position_angle([header(30.7, ROTMODE="vertical angle")])
        assert vert["wcs_from_rotator"] is False and "ROTMODE" in vert["reason"]
        ok = sky_position_angle([header(30.7, ROTMODE="Position Angle")])
        assert ok["wcs_from_rotator"] is True
