"""The per-exposure chip sky (autoreduce.sky.exposure, PyAutoReduce#125)."""

import numpy as np
import pytest

from autoreduce.sky import exposure as exposure_mod
from autoreduce.sky.exposure import InsufficientSkyPixelsError, measure_chip_sky


def _gaussian(shape, x0, y0, sigma, amp):
    yy, xx = np.indices(shape)
    return amp * np.exp(-0.5 * ((xx - x0) ** 2 + (yy - y0) ** 2) / sigma**2)


def _chip(sky=0.45, noise=0.04, shape=(400, 400), seed=1):
    rng = np.random.default_rng(seed)
    return sky + rng.normal(0.0, noise, shape)


class TestMeasureChipSky:
    def test_known_sky_with_sources(self):
        """Sources bias an unmasked median high; masked, the sky comes back."""
        shape = (400, 400)
        sci = _chip(shape=shape)
        rng = np.random.default_rng(7)
        for _ in range(60):
            x, y = rng.uniform(10, 390, 2)
            sci += _gaussian(shape, x, y, rng.uniform(1.5, 4.0), rng.uniform(0.3, 5.0))
        # A bright extended target in the middle.
        sci += _gaussian(shape, 200, 200, 15.0, 20.0)

        rec = measure_chip_sky(sci, target_xy=(200, 200), exclude_radius_pix=60)
        unmasked = measure_chip_sky(
            sci, target_xy=(200, 200), exclude_radius_pix=60, mask_sources=False
        )
        assert rec["level"] == pytest.approx(0.45, abs=0.004)
        assert rec["scatter"] == pytest.approx(0.04, rel=0.1)
        assert unmasked["level"] > rec["level"]
        assert rec["n_pixels"] < unmasked["n_pixels"]
        assert "sources masked" in rec["method"]
        assert "sources masked" not in unmasked["method"]

    def test_dq_flagged_and_bad_err_pixels_are_not_sky(self):
        sci = _chip()
        dq = np.zeros(sci.shape, dtype=np.int16)
        err = np.full(sci.shape, 0.04)
        # Half the chip is flagged and wildly high: it must not count.
        sci[:, :200] += 10.0
        dq[:, :100] = 4
        err[:, 100:200] = 0.0
        rec = measure_chip_sky(sci, dq=dq, err=err, mask_sources=False)
        assert rec["level"] == pytest.approx(0.45, abs=0.003)
        assert rec["n_pixels"] == 400 * 200

    def test_good_bits_count_as_sky(self):
        sci = _chip()
        dq = np.full(sci.shape, 16, dtype=np.int16)
        with pytest.raises(InsufficientSkyPixelsError):
            measure_chip_sky(sci, dq=dq)
        rec = measure_chip_sky(sci, dq=dq, good_bits=16 | 512)
        assert rec["level"] == pytest.approx(0.45, abs=0.003)

    def test_gradient_gives_the_median_level(self):
        """A linear gradient across the chip: the clipped median is the
        mean level, the scatter grows with the gradient."""
        sci = _chip()
        ramp = np.linspace(-0.05, 0.05, sci.shape[1])[None, :]
        rec = measure_chip_sky(sci + ramp)
        flat = measure_chip_sky(sci)
        assert rec["level"] == pytest.approx(0.45, abs=0.004)
        assert rec["scatter"] > flat["scatter"]

    def test_exclusion_disc_removes_the_target(self):
        sci = _chip()
        sci += _gaussian(sci.shape, 200, 200, 40.0, 0.2)  # faint, very extended
        near = measure_chip_sky(sci, mask_sources=False)
        far = measure_chip_sky(
            sci, target_xy=(200, 200), exclude_radius_pix=150, mask_sources=False
        )
        assert far["level"] == pytest.approx(0.45, abs=0.004)
        assert near["level"] > far["level"]
        assert far["n_pixels"] == int((np.hypot(*np.indices(sci.shape) - 200) > 150).sum())

    def test_too_few_pixels_raise(self):
        sci = _chip(shape=(60, 60))
        with pytest.raises(InsufficientSkyPixelsError, match="cannot be measured"):
            measure_chip_sky(sci, target_xy=(30, 30), exclude_radius_pix=40)

    def test_too_few_after_source_masking_raise(self):
        # A crowded field: dilated stars every 10 px leave almost no sky.
        sci = _chip(shape=(40, 40))
        for y in range(5, 40, 10):
            for x in range(5, 40, 10):
                sci += _gaussian(sci.shape, x, y, 1.5, 5.0)
        with pytest.raises(InsufficientSkyPixelsError, match="source-free"):
            measure_chip_sky(sci, min_pixels=1000)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="shape mismatch"):
            measure_chip_sky(np.zeros((10, 10)), dq=np.zeros((5, 5)))

    def test_is_an_insufficient_blank_sky_error(self):
        from autoreduce.noise.rms import InsufficientBlankSkyError

        assert issubclass(InsufficientSkyPixelsError, InsufficientBlankSkyError)


def test_hst_chip_sky_reads_an_open_file():
    from astropy.io import fits

    sci = _chip(shape=(300, 300))
    sci_hdu = fits.ImageHDU(sci, name="SCI", ver=1)
    sci_hdu.header["MDRIZSKY"] = 0.012
    hdul = fits.HDUList(
        [
            fits.PrimaryHDU(),
            sci_hdu,
            fits.ImageHDU(np.full(sci.shape, 0.04), name="ERR", ver=1),
            fits.ImageHDU(np.zeros(sci.shape, np.int16), name="DQ", ver=1),
        ]
    )
    rec = exposure_mod.hst_chip_sky(hdul, 1, (150.0, 150.0), native_scale=0.128)
    assert rec["level"] == pytest.approx(0.45, abs=0.003)
    assert rec["mdrizsky"] == pytest.approx(0.012)
    assert rec["exclude_radius_arcsec"] == exposure_mod.EXCLUDE_RADIUS_ARCSEC
    # 15" at 0.128"/pix is ~117 px: the disc is excluded.
    assert rec["n_pixels"] < 300 * 300 - 3.0 * 117**2
