"""Registration from matched compact sources (PyAutoReduce#136)."""

import numpy as np
import pytest

from autoreduce.align import source_match as sm

SCALE = 0.05  # arcsec per pixel


def _catalogue(rng, n=40, ra=30.0, dec=20.0, half_arcsec=60.0):
    d = rng.uniform(-half_arcsec, half_arcsec, size=(n, 2)) / 3600.0
    return ra + d[:, 0] / np.cos(np.deg2rad(dec)), dec + d[:, 1]


def _shifted(ra, dec, east_px, north_px, rng=None, noise_px=0.0):
    e, n = np.full(len(ra), east_px), np.full(len(ra), north_px)
    if rng is not None:
        e, n = e + rng.normal(0, noise_px, len(ra)), n + rng.normal(0, noise_px, len(ra))
    return sm.SourceList(ra + e * SCALE / 3600.0 / np.cos(np.deg2rad(20.0)), dec + n * SCALE / 3600.0)


class TestMatchOffset:
    def test_offset_sign_and_size(self):
        rng = np.random.default_rng(0)
        ra, dec = _catalogue(rng)
        m = sm.match_offset(sm.SourceList(ra, dec), _shifted(ra, dec, 1.5, -0.4), SCALE)
        assert m["east_arcsec"] / SCALE == pytest.approx(1.5, abs=1e-3)
        assert m["north_arcsec"] / SCALE == pytest.approx(-0.4, abs=1e-3)
        assert m["n_sources"] == 40

    def test_unmatched_detections_do_not_bias(self):
        """Thousands of cosmic rays per exposure, at unrelated positions."""
        rng = np.random.default_rng(1)
        ra, dec = _catalogue(rng)
        a, b = sm.SourceList(ra, dec), _shifted(ra, dec, 0.3, 0.2, rng, 0.05)
        for s in (a, b):
            r, d = _catalogue(rng, n=4000)
            s.ra, s.dec = np.append(s.ra, r), np.append(s.dec, d)
        m = sm.match_offset(a, b, SCALE)
        assert m["east_arcsec"] / SCALE == pytest.approx(0.3, abs=0.05)
        assert m["north_arcsec"] / SCALE == pytest.approx(0.2, abs=0.05)

    def test_error_has_a_floor(self):
        ra, dec = _catalogue(np.random.default_rng(2))
        m = sm.match_offset(sm.SourceList(ra, dec), _shifted(ra, dec, 0.0, 0.0), SCALE)
        assert m["east_err_arcsec"] == pytest.approx(sm.ERROR_FLOOR_PX * SCALE)

    def test_too_few_is_none(self):
        ra, dec = _catalogue(np.random.default_rng(3), n=4)
        s = sm.SourceList(ra, dec)
        assert sm.match_offset(s, s, SCALE) is None
        assert sm.match_offset(s, sm.SourceList(np.empty(0), np.empty(0)), SCALE) is None

    def test_unrelated_fields_are_none(self):
        rng = np.random.default_rng(4)
        a, b = sm.SourceList(*_catalogue(rng)), sm.SourceList(*_catalogue(rng))
        assert sm.match_offset(a, b, SCALE) is None

    @pytest.mark.parametrize("n_common", [0, 6, 10, 40])
    def test_cosmic_rays_alone_are_never_a_match(self, n_common):
        """
        CCD densities: 8000 unrelated detections per exposure over 200". The
        offset of the few common stars is found or declined, never replaced by
        one the chance pairs make up.
        """
        for seed in range(5):
            rng = np.random.default_rng(100 + seed)
            ra, dec = _catalogue(rng, n=n_common, half_arcsec=100.0)
            a, b = sm.SourceList(ra, dec), _shifted(ra, dec, 4.0, -3.0, rng, 0.05)
            for s in (a, b):
                r, d = _catalogue(rng, n=8000, half_arcsec=100.0)
                s.ra, s.dec = np.append(s.ra, r), np.append(s.dec, d)
            m = sm.match_offset(a, b, SCALE)
            if n_common == 0:
                assert m is None
            if n_common == 40:
                assert m is not None
            if m is not None:
                assert m["east_arcsec"] / SCALE == pytest.approx(4.0, abs=0.1)
                assert m["north_arcsec"] / SCALE == pytest.approx(-3.0, abs=0.1)
                assert m["n_sources"] < 2 * n_common + 10

    def test_ra_wrap(self):
        rng = np.random.default_rng(5)
        ra, dec = _catalogue(rng, ra=0.0)
        a = sm.SourceList(ra % 360.0, dec)
        b = _shifted(ra, dec, 0.5, 0.0)
        b.ra %= 360.0
        assert sm.match_offset(a, b, SCALE)["east_arcsec"] / SCALE == pytest.approx(0.5, abs=1e-3)


class TestChipSources:
    def _image(self, xy, sigma=1.0, amp=500.0, shape=(120, 120)):
        yy, xx = np.mgrid[: shape[0], : shape[1]]
        img = np.random.default_rng(6).normal(10.0, 1.0, shape)
        for x, y in xy:
            img += amp * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / sigma**2)
        return img

    def test_centroids(self):
        xy = [(30.3, 40.7), (80.1, 60.5), (50.0, 90.25)]
        out = sm.chip_sources(self._image(xy), np.zeros((120, 120), bool), 1.0)
        assert len(out) == 3
        for x, y in xy:
            assert np.hypot(*(out - [x, y]).T).min() < 0.02

    def test_bad_core_edge_and_blank_dropped(self):
        img = self._image([(30.0, 40.0), (2.0, 60.0)])
        bad = np.zeros(img.shape, bool)
        bad[40, 31] = True
        assert len(sm.chip_sources(img, bad, 1.0)) == 0
        assert len(sm.chip_sources(np.zeros((50, 50)), np.ones((50, 50), bool), 1.0)) == 0
