"""
Empirical noise calibration (TargetSpec.noise_calibration, rms.py).

Synthetic fields only: white noise through a small separable kernel (the
drizzle-like correlation), with a weight map deliberately off by a known
factor k. Every expected number is exact for that kernel, so the estimator
is tested against truth, not against a previous run.
"""

import warnings
from pathlib import Path

import numpy as np
import pytest

from autoreduce.noise.rms import (
    InsufficientBlankSkyError,
    blank_sky_mask,
    measure_background_scale,
    noise_map_from,
)

PIXEL_SCALE = 0.05


def _kernel(edge: float) -> np.ndarray:
    v = np.array([edge, 1.0, edge])
    h = np.outer(v, v)
    return h / h.sum()


def _correlated_noise(shape, kernel, seed, sigma0=1.0):
    """White noise convolved (periodically) with a 3 x 3 kernel."""
    rng = np.random.default_rng(seed)
    white = rng.normal(0.0, sigma0, shape)
    return sum(
        kernel[i, j] * np.roll(np.roll(white, i - 1, 0), j - 1, 1)
        for i in range(3)
        for j in range(3)
    )


def _truth(kernel, sigma0=1.0, n=5):
    """Exact pixel sigma, n x n-sum sigma (per pixel) and flat lag sum."""
    g = np.zeros((n + 2, n + 2))
    for i in range(3):
        for j in range(3):
            g[i : i + n, j : j + n] += kernel[i, j]
    pixel = sigma0 * np.sqrt((kernel**2).sum())
    sigma_n = sigma0 * np.sqrt((g**2).sum()) / n
    r_flat = kernel.sum() / np.sqrt((kernel**2).sum())  # all lags within 2 px
    return pixel, sigma_n, r_flat


def _field(k_true, shape=(1000, 1000), edge=0.1, seed=0):
    kernel = _kernel(edge)
    sci = _correlated_noise(shape, kernel, seed)
    pixel, sigma_5, r_flat = _truth(kernel)
    # 1/sqrt(W) = sigma_5 / k_true: the weight map understates the noise
    # a chi-squared sees at the 5 x 5 scale by exactly k_true.
    wht = np.full(shape, (k_true / sigma_5) ** 2)
    return sci, wht, dict(pixel=pixel, sigma_5=sigma_5, r_flat=r_flat)


def _no_sources(shape):
    return np.zeros(shape, bool)


class TestMeasureBackgroundScale:
    @pytest.mark.parametrize("k_true", [0.9, 1.12, 1.4])
    def test_recovers_known_k(self, k_true):
        sci, wht, _ = _field(k_true)
        out = measure_background_scale(
            sci, wht, (500, 500), PIXEL_SCALE, source_mask=_no_sources(sci.shape)
        )
        assert out["background_scale"] == pytest.approx(k_true, rel=0.02)

    @pytest.mark.parametrize("pedestal", [-0.3, 0.0, 0.4])
    def test_sky_level_is_the_blank_sky_pedestal(self, pedestal):
        sci, wht, _ = _field(1.12)
        flat = measure_background_scale(
            sci, wht, (500, 500), PIXEL_SCALE, source_mask=_no_sources(sci.shape)
        )
        out = measure_background_scale(
            sci + pedestal, wht, (500, 500), PIXEL_SCALE,
            source_mask=_no_sources(sci.shape),
        )
        assert out["sky_level"] == pytest.approx(pedestal, abs=0.01)
        # A constant pedestal does not move k (blocks are mean-subtracted).
        assert out["background_scale"] == pytest.approx(flat["background_scale"], rel=1e-9)

    def test_sigma_5_and_autocorrelation_match_truth(self):
        sci, wht, truth = _field(1.12, edge=0.1)
        out = measure_background_scale(
            sci, wht, (500, 500), PIXEL_SCALE, source_mask=_no_sources(sci.shape)
        )
        r_true = truth["sigma_5"] / truth["pixel"]
        assert out["sigma_5"] == pytest.approx(truth["sigma_5"], rel=0.02)
        assert out["sigma_5_over_pixel_std"] == pytest.approx(r_true, rel=0.02)
        # Triangle-weighted lag sum is the like-for-like estimate of
        # sigma_5 / pixel sigma; the block-mean baseline must be removed for
        # it to land (uncorrected it reads several % low).
        assert out["autocorr_r_sum5_weighted"] == pytest.approx(r_true, rel=0.02)
        assert out["autocorr_r_flat_3pix"] == pytest.approx(truth["r_flat"], rel=0.02)
        assert 0.15 < out["adjacent_corr_x"] < 0.25
        assert 0.15 < out["adjacent_corr_y"] < 0.25

    def test_default_source_mask_does_not_bias_k(self):
        """Masking must not select against upward noise fluctuations."""
        sci, wht, _ = _field(1.12, shape=(1200, 1200), edge=0.1)
        out = measure_background_scale(sci, wht, (600, 600), PIXEL_SCALE)
        assert out["background_scale"] == pytest.approx(1.12, rel=0.02)
        assert (
            out["n_blocks"] > 0.7 * (1200 // 20) ** 2
        )  # noise peaks not masked wholesale

    def test_bright_sources_are_masked(self):
        sci, wht, _ = _field(1.12, shape=(1000, 1000))
        yy, xx = np.mgrid[:1000, :1000]
        rng = np.random.default_rng(7)
        for _ in range(60):
            y, x = rng.uniform(0, 1000, 2)
            sci = sci + 20.0 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 3.0**2))
        valid = np.ones(sci.shape, bool)
        mask = blank_sky_mask(sci, valid)
        assert mask.mean() < 0.5
        out = measure_background_scale(
            sci, wht, (500, 500), PIXEL_SCALE, source_mask=mask
        )
        assert out["background_scale"] == pytest.approx(1.12, rel=0.03)
        unmasked = measure_background_scale(
            sci, wht, (500, 500), PIXEL_SCALE, source_mask=_no_sources(sci.shape)
        )
        assert unmasked["background_scale"] > 1.2  # sources would inflate k

    def test_field_without_sources_masks_only_invalid_pixels(self):
        """Finding no source is a result the mask itself reports, not a warning."""
        sci, _, _ = _field(1.12, shape=(60, 60), seed=1)
        valid = np.ones(sci.shape, bool)
        valid[:10] = False
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            mask = blank_sky_mask(sci, valid)
        np.testing.assert_array_equal(mask, ~valid)

    def test_target_circle_and_shallow_blocks_excluded(self):
        sci, wht, _ = _field(1.12)
        full = measure_background_scale(
            sci,
            wht,
            (500, 500),
            PIXEL_SCALE,
            source_mask=_no_sources(sci.shape),
            exclude_radius_arcsec=0.0,
        )
        assert full["n_blocks"] == 2500
        cut = measure_background_scale(
            sci, wht, (500, 500), PIXEL_SCALE, source_mask=_no_sources(sci.shape)
        )
        # 6" = 120 px radius removes roughly pi * 6^2 blocks of 20 px.
        assert 2500 - 140 < cut["n_blocks"] < 2500 - 100
        shallow = wht.copy()
        shallow[:, :500] *= 0.5  # half-depth half of the field
        half = measure_background_scale(
            sci,
            shallow,
            (500, 500),
            PIXEL_SCALE,
            source_mask=_no_sources(sci.shape),
            exclude_radius_arcsec=0.0,
        )
        assert half["n_blocks"] == 1250

    def test_too_few_blocks_raises_naming_the_opt_out(self):
        sci, wht, _ = _field(1.12, shape=(200, 200))
        with pytest.raises(InsufficientBlankSkyError, match="noise_calibration='ivm'"):
            measure_background_scale(
                sci, wht, (100, 100), PIXEL_SCALE, source_mask=_no_sources(sci.shape)
            )

    def test_crowded_field_raises(self):
        sci, wht, _ = _field(1.12)
        mask = np.zeros(sci.shape, bool)
        mask[::15, :] = True  # every block crossed by a masked row
        with pytest.raises(InsufficientBlankSkyError):
            measure_background_scale(
                sci, wht, (500, 500), PIXEL_SCALE, source_mask=mask
            )

    def test_bad_block_size_raises(self):
        sci, wht, _ = _field(1.12, shape=(400, 400))
        with pytest.raises(ValueError, match="block"):
            measure_background_scale(sci, wht, (0, 0), PIXEL_SCALE, block=25)


def _old_recipe(sci, wht, exptime, r):
    """The pre-2026-12 HST recipe, verbatim."""
    with np.errstate(divide="ignore", invalid="ignore"):
        var_bkg = np.where(wht > 0.0, 1.0 / wht, np.nan)
    var_src = np.clip(sci, 0.0, None) / exptime
    return r * np.sqrt(var_src + var_bkg)


class TestNoiseMapBackgroundScale:
    def _arrays(self):
        rng = np.random.default_rng(3)
        sci = rng.normal(0.0, 1.0, (64, 64)) * 5.0
        wht = rng.uniform(0.5, 2.0, (64, 64))
        wht[0, :5] = 0.0
        return sci, wht

    def test_unit_scale_is_bit_identical_to_old_recipe(self):
        sci, wht = self._arrays()
        for r in (1.0, 1.3636363636363635, 1.5):
            new = noise_map_from(sci, wht, 2096.0, correlated_noise_factor=r)
            assert np.array_equal(new, _old_recipe(sci, wht, 2096.0, r), equal_nan=True)

    def test_scale_multiplies_background_term_only(self):
        sci, wht = self._arrays()
        k = 1.12
        out = noise_map_from(sci, wht, 100.0, background_scale=k)
        with np.errstate(divide="ignore", invalid="ignore"):
            expected = np.sqrt(
                k**2 / np.where(wht > 0, wht, np.nan) + np.clip(sci, 0, None) / 100.0
            )
        np.testing.assert_allclose(out, expected, rtol=1e-14, equal_nan=True)
        # Pure-background pixel: exactly k / sqrt(W).
        bkg = noise_map_from(
            np.zeros((1, 1)), np.full((1, 1), 4.0), 1.0, background_scale=k
        )
        assert bkg[0, 0] == pytest.approx(k / 2.0)

    def test_sky_level_shifts_the_source_term_only(self):
        sci, wht = self._arrays()
        out = noise_map_from(sci, wht, 100.0, background_scale=1.12, sky_level=2.0)
        expected = noise_map_from(sci - 2.0, wht, 100.0, background_scale=1.12)
        np.testing.assert_array_equal(out, expected)
        # Blank sky at the pedestal: background term alone, exactly.
        bkg = noise_map_from(
            np.full((1, 1), 0.3), np.full((1, 1), 4.0), 1.0, sky_level=0.3
        )
        assert bkg[0, 0] == pytest.approx(0.5)

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_bad_sky_level_raises(self, bad):
        with pytest.raises(ValueError, match="sky level"):
            noise_map_from(np.zeros((2, 2)), np.ones((2, 2)), 1.0, sky_level=bad)

    @pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
    def test_bad_scale_raises(self, bad):
        with pytest.raises(ValueError, match="background scale"):
            noise_map_from(np.zeros((2, 2)), np.ones((2, 2)), 1.0, background_scale=bad)


class TestNoiseCalibrationDial:
    def test_default_is_empirical(self):
        from autoreduce.target import TargetSpec

        assert TargetSpec(name="t", ra=1.0, dec=1.0).noise_calibration == "empirical"

    def test_unknown_mode_raises(self):
        from autoreduce.target import TargetSpec

        with pytest.raises(ValueError, match="noise_calibration"):
            TargetSpec(name="t", ra=1.0, dec=1.0, noise_calibration="R")


class TestNoiseStageModes:
    """`_noise` on the AstroDrizzle backend, one test per mode."""

    R = 1.3636363636363635

    def _run(self, mode, shape=(800, 800), k_true=1.12, pedestal=0.0):
        from astropy.wcs import WCS

        from autoreduce import instruments
        from autoreduce.pipeline import _StageContext, _noise
        from autoreduce.target import TargetSpec

        spec = TargetSpec(name="lens", ra=150.0, dec=2.0, noise_calibration=mode)
        ctx = _StageContext(
            spec=spec,
            adapter=instruments.get("acs_wfc"),
            cache=None,
            out_dir=Path("."),
            work_dir=Path("."),
        )
        ctx.record["drizzle"] = {"correlated_noise_factor": self.R}
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crval = [150.0, 2.0]
        w.wcs.crpix = [shape[1] / 2 + 1, shape[0] / 2 + 1]
        w.wcs.cdelt = [-PIXEL_SCALE / 3600.0, PIXEL_SCALE / 3600.0]
        sci, wht, _ = _field(k_true, shape=shape)
        sci = sci + pedestal
        noise = _noise(ctx, sci, wht, 2096.0, w.to_header())
        return sci, wht, noise, ctx.record["noise"]

    def test_empirical(self):
        sci, wht, noise, rec = self._run("empirical")
        k = rec["background_scale"]
        assert k == pytest.approx(1.12, rel=0.02)
        assert rec["mode"] == "empirical"
        assert rec["correlated_noise_factor"] == 1.0
        assert rec["casertano_r_reference"] == self.R
        assert rec["blank_sky"]["background_scale"] == k
        sky = rec["source_sky_level"]
        assert sky == rec["blank_sky"]["sky_level"]
        assert np.array_equal(
            noise,
            noise_map_from(sci, wht, 2096.0, background_scale=k, sky_level=sky),
            equal_nan=True,
        )

    def test_ivm(self):
        sci, wht, noise, rec = self._run("ivm")
        assert rec["background_scale"] == 1.0 and rec["correlated_noise_factor"] == 1.0
        sky = rec["source_sky_level"]
        assert sky == rec["blank_sky"]["sky_level"]
        assert np.array_equal(
            noise, _old_recipe(sci - sky, wht, 2096.0, 1.0), equal_nan=True
        )
        assert "background_scale" in rec["blank_sky"]  # measured for the record

    @pytest.mark.parametrize("mode", ["empirical", "ivm"])
    def test_sky_pedestal_is_not_counted_as_source(self, mode):
        """
        A residual sky pedestal (the SLACS mosaics keep 0.002 to 0.009 e-/s
        after globalmin+match) is measured on blank sky and taken out of the
        source Poisson term: the map is the one the pedestal-free field gets,
        to the precision of the measured level.
        """
        pedestal = 0.5  # in units of the field's pixel noise
        sci, _, noise, rec = self._run(mode, pedestal=pedestal)
        assert rec["source_sky_level"] == pytest.approx(pedestal, abs=0.01)
        _, _, clean, _ = self._run(mode)
        np.testing.assert_allclose(noise, clean, rtol=2e-3)

    def test_ivm_times_r_reproduces_old_output(self):
        sci, wht, noise, rec = self._run("ivm_times_r", pedestal=0.5)
        assert rec["correlated_noise_factor"] == self.R
        assert rec["source_sky_level"] == 0.0  # legacy recipe: no sky term
        assert np.array_equal(
            noise, _old_recipe(sci, wht, 2096.0, self.R), equal_nan=True
        )

    def test_empirical_fails_loudly_on_a_small_field(self):
        with pytest.raises(InsufficientBlankSkyError):
            self._run("empirical", shape=(240, 240))

    def test_ivm_modes_record_the_failed_measurement_and_continue(self):
        _, _, noise, rec = self._run("ivm", shape=(240, 240))
        assert "measurement_failed" in rec["blank_sky"]
        assert rec["source_sky_level"] == 0.0
        assert np.isfinite(noise).all()
