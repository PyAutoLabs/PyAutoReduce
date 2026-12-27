import numpy as np
import pytest

from autoreduce.psf.epsf import (
    InsufficientStarsError,
    build_epsf,
    fit_moffat_fwhm,
    normalise_kernel,
)
from autoreduce.psf.stars import (
    StarSelection,
    reject_crowded,
    reject_edges,
    reject_near,
)
from autoreduce.psf.fallback import ModelPSFUnavailableError, model_psf
from autoreduce.psf.starred_epsf import (
    StarredUnavailableError,
    _core_centroid,
    _deliver,
    _downsample_box,
    build_starred_epsf,
)


class TestStarCuts:
    def test_reject_crowded_pairs(self):
        x = np.array([10.0, 12.0, 100.0])
        y = np.array([10.0, 10.0, 100.0])
        keep = reject_crowded(x, y, min_separation=5.0)
        assert keep.tolist() == [False, False, True]

    def test_reject_edges(self):
        x = np.array([5.0, 50.0])
        y = np.array([50.0, 50.0])
        keep = reject_edges(x, y, shape=(100, 100), margin=10)
        assert keep.tolist() == [False, True]

    def test_reject_near_target(self):
        x = np.array([50.0, 90.0])
        y = np.array([50.0, 90.0])
        keep = reject_near(x, y, 50.0, 50.0, radius=10.0)
        assert keep.tolist() == [False, True]


class TestNormaliseKernel:
    def test_unit_sum_and_shape(self):
        psf = np.random.default_rng(0).random((61, 61)) + 1.0
        kernel = normalise_kernel(psf, (21, 21))
        assert kernel.shape == (21, 21)
        assert kernel.sum() == pytest.approx(1.0)

    def test_even_shape_rejected(self):
        with pytest.raises(ValueError, match="odd"):
            normalise_kernel(np.ones((61, 61)), (20, 20))

    def test_oversized_request_rejected(self):
        with pytest.raises(ValueError, match="exceeds"):
            normalise_kernel(np.ones((21, 21)), (61, 61))

    def test_zero_flux_rejected(self):
        with pytest.raises(ValueError, match="flux"):
            normalise_kernel(np.zeros((21, 21)), (11, 11))


def _moffat(shape, x0, y0, fwhm_major, fwhm_minor=None, beta=2.5, theta=0.0, flux=1.0):
    """Elliptical Moffat image of total flux ~``flux`` (integral to infinity)."""
    fwhm_minor = fwhm_major if fwhm_minor is None else fwhm_minor
    k = 2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0)
    ax, ay = fwhm_major / k, fwhm_minor / k
    yy, xx = np.indices(shape, dtype=np.float64)
    c, s = np.cos(theta), np.sin(theta)
    u = (c * (xx - x0) + s * (yy - y0)) / ax
    v = (-s * (xx - x0) + c * (yy - y0)) / ay
    norm = (beta - 1.0) / (np.pi * ax * ay)
    return flux * norm * (1.0 + u * u + v * v) ** (-beta)


class TestMoffatFwhm:
    def test_recovers_non_integer_fwhm_and_ellipticity(self):
        psf = _moffat((21, 21), 10.2, 9.8, 2.6, 2.2, beta=2.0, theta=0.4)
        fit = fit_moffat_fwhm(psf)
        assert fit["fwhm_major_pix"] == pytest.approx(2.6, rel=1e-3)
        assert fit["fwhm_minor_pix"] == pytest.approx(2.2, rel=1e-3)
        assert fit["fwhm_pix"] == pytest.approx(np.sqrt(2.6 * 2.2), rel=1e-3)
        assert fit["ellipticity"] == pytest.approx(1 - 2.2 / 2.6, abs=1e-3)
        assert fit["moffat_beta"] == pytest.approx(2.0, rel=1e-2)

    def test_empty_kernel_gives_nan(self):
        assert np.isnan(fit_moffat_fwhm(np.zeros((11, 11)))["fwhm_pix"])


class TestEpsfLocalBackground:
    """PyAutoReduce#98: a sky pedestal in the star stamps must not enter the
    ePSF, and compact extended sources must not broaden its core."""

    FWHM = 2.0
    PEDESTAL = 0.05

    def _field(self, n_galaxies=0, n_stars=25, fwhm_scatter=0.0):
        from astropy.table import Table

        shape = (600, 600)
        rng = np.random.default_rng(3)
        sci = np.full(shape, self.PEDESTAL) + rng.normal(0.0, 1e-4, shape)
        grid = [(x, y) for y in range(60, 560, 100) for x in range(60, 560, 100)]
        xs, ys = [], []
        for i, (x, y) in enumerate(grid[:n_stars]):
            x0, y0 = x + rng.uniform(-0.5, 0.5), y + rng.uniform(-0.5, 0.5)
            width = self.FWHM * (1.0 + fwhm_scatter * rng.standard_normal())
            if i < n_galaxies:
                width = 2.2 * self.FWHM
            sci += _moffat(shape, x0, y0, width, flux=50.0)
            xs.append(x0)
            ys.append(y0)
        return sci, Table({"xcentroid": xs, "ycentroid": ys})

    def test_pedestal_removed_from_kernel(self):
        sci, stars = self._field()
        psf, psf_full, diag = build_epsf(sci, stars, (21, 21), (61, 61))
        ny, nx = psf_full.shape
        yy, xx = np.indices(psf_full.shape)
        ring = psf_full[np.hypot(yy - ny // 2, xx - nx // 2) >= 28]
        truth = _moffat((61, 61), 30, 30, self.FWHM)
        assert abs(np.median(ring)) < 1e-4 * psf_full.max()
        assert psf_full.max() == pytest.approx(truth.max() / truth.sum(), rel=0.05)
        assert diag["local_background"]["median_level"] == pytest.approx(
            self.PEDESTAL, rel=0.02
        )
        assert diag["fwhm_pix"] == pytest.approx(self.FWHM, rel=0.05)

    def test_extended_sources_rejected(self):
        sci, stars = self._field(n_galaxies=6)
        _, _, diag = build_epsf(sci, stars, (21, 21), (61, 61))
        assert diag["stellar_size_cut"]["applied"]
        assert diag["stellar_size_cut"]["n_rejected"] == 6
        assert diag["n_stars_used"] <= 19
        assert diag["fwhm_pix"] == pytest.approx(self.FWHM, rel=0.05)

    def test_pure_stars_with_scatter_not_cut_near_min_stars(self):
        # 10 genuine stars with 10 % FWHM scatter: none is an extended source,
        # so the purity cut must not push the field under MIN_STARS.
        sci, stars = self._field(n_stars=10, fwhm_scatter=0.10)
        _, _, diag = build_epsf(sci, stars, (21, 21), (61, 61))
        assert diag["stellar_size_cut"]["n_rejected"] == 0


class TestTierFailuresAreLoud:
    def test_too_few_stars_raises(self):
        with pytest.raises(InsufficientStarsError, match="tier 2"):
            build_epsf(np.zeros((100, 100)), None, (21, 21), (61, 61))

    def test_tier2_without_a_library_is_hard_stop(self):
        from types import SimpleNamespace

        spec = SimpleNamespace(name="lens", filter_name="F200W")
        with pytest.raises(ModelPSFUnavailableError, match="hard stop"):
            model_psf([], spec, SimpleNamespace(key="nircam"), None, None)


class TestStarredTier1bSeam:
    """The optional Tier-1b STARRED back-end (PyAutoReduce#35). The star guard
    and the centroid-preserving delivery are numpy-only and tested here; the
    STARRED reconstruction itself needs the GPL/JAX extra (importorskip)."""

    def _star_table(self, n, shape=(200, 200)):
        from astropy.table import Table

        rng = np.random.default_rng(1)
        ny, nx = shape
        return Table(
            {
                "xcentroid": rng.uniform(40, nx - 40, n),
                "ycentroid": rng.uniform(40, ny - 40, n),
            }
        )

    def test_too_few_stars_is_a_loud_hard_stop(self):
        # Runs before the STARRED import, so it is loud with or without the
        # extra — never a silent degradation to Tier 1.
        with pytest.raises(InsufficientStarsError, match="STARRED Tier-1b"):
            build_starred_epsf(
                np.zeros((200, 200)), np.ones((200, 200)), self._star_table(3),
                (21, 21), (61, 61),
            )

    def test_missing_extra_is_a_hard_stop_with_enough_stars(self):
        try:
            import starred  # noqa: F401
        except ImportError:
            with pytest.raises(StarredUnavailableError, match="not installed"):
                build_starred_epsf(
                    np.zeros((200, 200)), np.ones((200, 200)), self._star_table(12),
                    (21, 21), (61, 61),
                )
        else:
            pytest.skip("starred installed; install-guard path not exercised")

    def test_delivery_recenters_onto_the_central_pixel(self):
        # An ASYMMETRIC PSF (core + off-centre wing) deliberately off the
        # super-grid centre: naive cropping leaves it off-centre, and a *global*
        # centre of mass is biased by the wing (the 0.69px failure the #35
        # end-to-end run exposed). _deliver must centre on the core -> peak on
        # the odd kernel's central pixel.
        n = 140  # matches the real super-grid size (stamp 70 * subsampling 2)
        yy, xx = np.mgrid[0:n, 0:n].astype(float)
        cy, cx = n / 2 + 5.3, n / 2 - 3.6  # core off-centre by a non-integer amount
        core = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 4.0**2))
        wing = 0.15 * np.exp(-((yy - cy - 22) ** 2 + (xx - cx - 16) ** 2) / (2 * 9.0**2))
        kernel = _deliver(core + wing, subsampling=2, shape=(21, 21))
        assert kernel.shape == (21, 21)
        assert np.isclose(kernel.sum(), 1.0)
        # The PSF is centred on its CORE (peak on the central pixel; core
        # centroid ~0) — NOT its global centre of mass, which the wing offsets
        # by >1px and which it would be wrong to force to the middle.
        assert np.unravel_index(int(np.argmax(kernel)), kernel.shape) == (10, 10)
        cy, cx = _core_centroid(kernel)
        assert np.hypot(cy - 10, cx - 10) < 0.1  # this wing is deliberately harsh; real PSFs land ~0.01

    def test_downsample_box_shape_and_mean(self):
        img = np.arange(64, dtype=float).reshape(8, 8)
        ds = _downsample_box(img, 2)
        assert ds.shape == (4, 4)
        assert np.isclose(ds[0, 0], img[:2, :2].mean())


class TestCutout:
    def _mosaic(self):
        from astropy.io import fits
        from astropy.wcs import WCS

        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [2.0, -0.1]
        wcs.wcs.crpix = [100.5, 100.5]
        wcs.wcs.cdelt = [-0.05 / 3600.0, 0.05 / 3600.0]
        header = wcs.to_header()
        header["BUNIT"] = "ELECTRONS/S"
        header["EXPTIME"] = 1566.0
        data = np.arange(200 * 200, dtype=float).reshape(200, 200)
        return data, header

    def test_cutout_preserves_wcs_and_metadata(self, tmp_path):
        from astropy.io import fits
        from astropy.wcs import WCS

        from autoreduce.package.cutout import cutout_to_fits

        data, header = self._mosaic()
        out = tmp_path / "data.fits"
        cut = cutout_to_fits(data, header, ra=2.0, dec=-0.1, shape=(51, 51), out_path=out)
        assert cut.shape == (51, 51)

        with fits.open(out) as hdul:
            out_header = hdul[0].header
            assert out_header["BUNIT"] == "ELECTRONS/S"
            assert out_header["EXPTIME"] == 1566.0
            scales = np.abs(np.diag(WCS(out_header).pixel_scale_matrix)) * 3600
            assert scales == pytest.approx([0.05, 0.05])
            # The cutout centre maps back to the requested sky position.
            x, y = WCS(out_header).world_to_pixel_values(2.0, -0.1)
            assert float(x) == pytest.approx(25.0, abs=0.51)
            assert float(y) == pytest.approx(25.0, abs=0.51)

    def test_cutout_off_mosaic_fails(self, tmp_path):
        from autoreduce.package.cutout import cutout_to_fits

        data, header = self._mosaic()
        with pytest.raises(Exception):
            cutout_to_fits(
                data, header, ra=50.0, dec=50.0, shape=(51, 51),
                out_path=tmp_path / "data.fits",
            )


def test_weight_uniformity_diagnostic():
    from autoreduce.drizzle.diagnostics import check_weight_uniformity, weight_uniformity

    flat = np.full((50, 50), 100.0)
    assert weight_uniformity(flat) == pytest.approx(0.0)
    rng = np.random.default_rng(1)
    speckled = np.abs(rng.normal(100.0, 40.0, size=(50, 50)))
    verdict = check_weight_uniformity(speckled)
    assert not verdict["acceptable"]
    with pytest.raises(ValueError, match="coverage"):
        weight_uniformity(np.zeros((5, 5)))


class TestLocalWeightDeficit:
    """
    The local coverage guard (issue #65 leg 2) — the detector for the ACS
    stripe class that both pre-existing guards pass silently.
    """

    # 0.05"/pix, so the 1.5" science radius is 30 px around the centre.
    PIXEL_SCALE = 0.05
    CENTER = (60.0, 60.0)

    def _striped(self, n_exposures=4):
        """
        Uniform coverage with one column through the lens core down to
        (N-1)/N — one exposure lost along a CCD column, finite and positive
        throughout, exactly the reported failure.
        """
        wht = np.full((121, 121), 100.0)
        wht[:, 60] = 100.0 * (n_exposures - 1) / n_exposures
        return wht

    def test_flat_coverage_is_clean(self):
        from autoreduce.drizzle.diagnostics import check_local_weight_deficit

        verdict = check_local_weight_deficit(
            np.full((121, 121), 100.0), self.CENTER, self.PIXEL_SCALE
        )
        assert verdict["acceptable"]
        assert verdict["science_median_ratio"] == pytest.approx(1.0)
        assert verdict["min_line_ratio"] == pytest.approx(1.0)

    def test_stripe_through_the_core_is_caught(self):
        from autoreduce.drizzle.diagnostics import check_local_weight_deficit

        verdict = check_local_weight_deficit(
            self._striped(4), self.CENTER, self.PIXEL_SCALE
        )
        assert not verdict["acceptable"]
        # One lost exposure of four: the column sits at 3/4 of the median...
        assert verdict["min_line_ratio"] == pytest.approx(0.75)
        assert verdict["min_line_axis"] == "column"
        assert verdict["min_line_index"] == 60
        # ...while the science region as a whole barely notices it, which is
        # precisely why a region-median test alone would not do.
        assert verdict["science_median_ratio"] == pytest.approx(1.0)

    def test_the_existing_guards_are_blind_to_the_same_map(self):
        # The regression this leg exists for: without the diagnostic above,
        # a striped reduction ships clean.
        from autoreduce.drizzle.diagnostics import check_weight_uniformity
        from autoreduce.noise.rms import mask_isolated_bad_pixels

        wht = self._striped(4)
        assert check_weight_uniformity(wht)["acceptable"]

        # The bad-pixel policy sees the noise map, so mirror the stripe into
        # noise space: reduced IVM weight -> elevated but finite noise.
        noise = np.full((121, 121), 1.0)
        noise[:, 60] = np.sqrt(4.0 / 3.0)
        _, _, diag = mask_isolated_bad_pixels(
            np.zeros_like(noise),
            noise,
            center_xy=self.CENTER,
            pixel_scale=self.PIXEL_SCALE,
        )
        # No pixel is non-finite or <= 0, so nothing is even a candidate —
        # not the clustering check, not the 1.5" lens-core protection.
        assert diag["n_masked_pixels"] == 0

    def test_row_oriented_stripe_is_caught_too(self):
        # Image rows are always tested, alongside columns and any
        # detector-column angles.
        from autoreduce.drizzle.diagnostics import check_local_weight_deficit

        wht = np.full((121, 121), 100.0)
        wht[60, :] = 50.0
        verdict = check_local_weight_deficit(wht, self.CENTER, self.PIXEL_SCALE)
        assert not verdict["acceptable"]
        assert verdict["min_line_axis"] == "row"
        assert verdict["min_line_ratio"] == pytest.approx(0.5)

    def _diagonal_stripe(self, angle_deg, depth=0.75, shift=0.0):
        """A one-pixel band at `angle_deg` from +x, `shift` px off the centre."""
        ys, xs = np.indices((121, 121))
        phi = np.radians(angle_deg)
        offset = -(xs - self.CENTER[0]) * np.sin(phi) + (
            ys - self.CENTER[1]
        ) * np.cos(phi)
        wht = np.full((121, 121), 100.0)
        wht[np.abs(offset - shift) < 0.5] = 100.0 * depth
        return wht

    @pytest.mark.parametrize("angle", [12.9, 16.4, 40.6, 45.0, 135.0])
    @pytest.mark.parametrize("shift", [0.0, 0.25, 0.5, 0.75, 3.5])
    def test_stripe_between_bands_is_still_caught(self, angle, shift):
        # A one-pixel stripe half a pixel off a band centre splits between two
        # bands of one phase; the second phase must still see it.
        from autoreduce.drizzle.diagnostics import check_local_weight_deficit

        verdict = check_local_weight_deficit(
            self._diagonal_stripe(angle, shift=shift),
            self.CENTER,
            self.PIXEL_SCALE,
            line_angles_deg=[angle],
        )
        assert not verdict["acceptable"]
        assert verdict["min_line_axis"] == "detector"
        assert abs(verdict["min_line_offset_px"] - shift) <= 0.5

    def test_stripe_at_the_detector_angle_is_missed_by_rows_and_columns(self):
        # The north-up failure (PyAutoReduce#91): slacs1430+4105's detector
        # columns run at 40.6 deg on the grid, and a row/column median
        # averages the stripe away.
        from autoreduce.drizzle.diagnostics import check_local_weight_deficit

        wht = self._diagonal_stripe(40.6)
        blind = check_local_weight_deficit(wht, self.CENTER, self.PIXEL_SCALE)
        assert blind["acceptable"]
        assert blind["min_line_ratio"] > 0.95

        verdict = check_local_weight_deficit(
            wht, self.CENTER, self.PIXEL_SCALE, line_angles_deg=[40.6]
        )
        assert not verdict["acceptable"]
        assert verdict["min_line_ratio"] == pytest.approx(0.75)
        assert verdict["min_line_axis"] == "detector"
        assert verdict["min_line_angle_deg"] == pytest.approx(40.6)
        assert verdict["min_line_index"] is None
        assert verdict["min_line_offset_px"] == pytest.approx(0.0)
        assert verdict["line_angles_deg"] == [0.0, 90.0, 40.6]

    def test_axis_angles_are_not_tested_twice(self):
        from autoreduce.drizzle.diagnostics import local_weight_deficit

        stats = local_weight_deficit(
            self._striped(4),
            self.CENTER,
            self.PIXEL_SCALE,
            line_angles_deg=[90.0, 180.0, 220.6, 40.6, 40.62],
        )
        assert stats["line_angles_deg"] == [0.0, 90.0, 40.6]
        assert stats["min_line_axis"] == "column"
        assert stats["min_line_index"] == 60
        assert stats["min_line_angle_deg"] == 90.0

    def test_zero_coverage_inside_the_region_reads_as_total_loss(self):
        from autoreduce.drizzle.diagnostics import check_local_weight_deficit

        wht = np.full((121, 121), 100.0)
        wht[:, 60] = 0.0
        verdict = check_local_weight_deficit(wht, self.CENTER, self.PIXEL_SCALE)
        assert verdict["min_line_ratio"] == pytest.approx(0.0)
        assert not verdict["acceptable"]

    def test_uniformly_degraded_science_region_is_caught(self):
        # The complementary failure: no stripe, but the whole lens region
        # sits below the cutout median — min_line_ratio and the region
        # median agree here.
        from autoreduce.drizzle.diagnostics import check_local_weight_deficit

        wht = np.full((121, 121), 100.0)
        # The 1.5" radius is 30 px here, so the region spans 30..90.
        wht[30:91, 30:91] = 70.0
        verdict = check_local_weight_deficit(wht, self.CENTER, self.PIXEL_SCALE)
        assert not verdict["acceptable"]
        assert verdict["science_median_ratio"] == pytest.approx(0.7)

    def test_empty_and_off_cutout_inputs_raise(self):
        from autoreduce.drizzle.diagnostics import local_weight_deficit

        with pytest.raises(ValueError, match="coverage"):
            local_weight_deficit(np.zeros((10, 10)), (5.0, 5.0), self.PIXEL_SCALE)
        with pytest.raises(ValueError, match="off the cutout"):
            local_weight_deficit(
                np.full((10, 10), 1.0), (500.0, 500.0), self.PIXEL_SCALE
            )


def _tan_header(orientat_deg, crpix=(50.0, 50.0), naxis=None):
    """A TAN header (east-left) whose +y axis sits at ORIENTAT east of north."""
    from astropy.io import fits

    scale = 0.05 / 3600.0
    theta = np.radians(orientat_deg)
    header = fits.Header()
    if naxis is not None:
        header["NAXIS"] = 2
        header["NAXIS1"], header["NAXIS2"] = naxis
    header["CTYPE1"], header["CTYPE2"] = "RA---TAN", "DEC--TAN"
    header["CRVAL1"], header["CRVAL2"] = 217.5, 41.1
    header["CRPIX1"], header["CRPIX2"] = crpix
    # Pixel +y -> (east, north) = scale * (sin, cos) of ORIENTAT.
    header["CD1_1"] = -scale * np.cos(theta)
    header["CD1_2"] = scale * np.sin(theta)
    header["CD2_1"] = scale * np.sin(theta)
    header["CD2_2"] = scale * np.cos(theta)
    return header


class TestDetectorColumnAngle:
    def test_north_up_grid_puts_a_column_at_90_plus_orientat(self):
        from astropy.wcs import WCS

        from autoreduce.drizzle.diagnostics import detector_column_angle

        grid = WCS(_tan_header(0.0))
        for orientat, expected in ((-49.4, 40.6), (-73.6, 16.4), (0.0, 90.0)):
            frame = WCS(_tan_header(orientat))
            assert detector_column_angle(frame, (100, 100), grid) == pytest.approx(
                expected, abs=0.05
            )

    def test_angles_from_frames_one_per_distinct_chip_roll(self, tmp_path):
        from astropy.io import fits

        from autoreduce.drizzle.diagnostics import detector_column_angles

        paths = []
        for i, orientats in enumerate(((-49.4, -49.9), (-49.4, -49.9))):
            hdus = [fits.PrimaryHDU()]
            for extver, orientat in enumerate(orientats, start=1):
                header = _tan_header(orientat, naxis=(100, 100))
                hdu = fits.ImageHDU(
                    np.zeros((100, 100), np.float32), header=header, name="SCI"
                )
                hdu.ver = extver
                hdus.append(hdu)
            hdus.append(fits.ImageHDU(np.zeros((100, 100)), name="ERR"))
            path = tmp_path / f"frame{i}_flc.fits"
            fits.HDUList(hdus).writeto(path)
            paths.append(path)

        angles = detector_column_angles(paths, _tan_header(0.0))
        assert angles == pytest.approx([40.1, 40.6], abs=1e-9)


def test_provenance_record(tmp_path):
    import json

    from autoreduce.package.provenance import write_reduction_json

    path = write_reduction_json(tmp_path, {"target": {"name": "lens"}})
    payload = json.loads(path.read_text())
    assert payload["target"]["name"] == "lens"
    assert "astropy" in payload["software"]
    assert payload["written_at"].endswith("Z")

    assert "crds" in payload["software"]
    # A git checkout pins the code; a wheel install records None.
    commit = payload["software"]["autoreduce_git_commit"]
    assert commit is None or len(commit) == 40



def test_git_state_ignores_a_repository_that_does_not_track_the_package(tmp_path):
    import subprocess

    from autoreduce.package.provenance import _git_state

    # A wheel installed into a virtualenv inside someone else's repository.
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    site = tmp_path / ".venv" / "autoreduce" / "package"
    site.mkdir(parents=True)
    (site / "provenance.py").write_text("")
    assert _git_state(site) == {"commit": None, "dirty": None}
    assert _git_state(tmp_path.parent) == {"commit": None, "dirty": None}

def _synthetic_flc(path, rootname, postarg1, mdrizsky, ctx="hst_1377.pmap"):
    """A two-chip ACS/WFC-like FLC with the headers the record reads."""
    from astropy.io import fits

    primary = fits.PrimaryHDU()
    h0 = primary.header
    h0["ROOTNAME"] = rootname
    h0["ASN_ID"] = "J9OP14010"
    h0["EXPTIME"] = 524.0
    h0["DATE-OBS"] = "2006-11-03"
    h0["TIME-OBS"] = "03:04:51"
    h0["POSTARG1"] = postarg1
    h0["POSTARG2"] = -0.116668
    h0["PATTERN1"] = "ACS-WFC-DITHER-BOX"
    h0["PATTSTEP"] = 1
    h0["FILTER1"] = "CLEAR1L"
    h0["FILTER2"] = "F814W"
    h0["CRDS_CTX"] = ctx
    h0["CRDS_VER"] = "14.1.0, b11.4.0, 64d96076"
    h0["BIASFILE"] = "jref$a1b2c3d4j_bia.fits"
    h0["IDCTAB"] = "jref$4bb1536oj_idc.fits"
    h0["ASN_TAB"] = "j9op14010_asn.fits"
    hdus = [primary]
    for extver, chip in ((1, 2), (2, 1)):
        sci = fits.ImageHDU(np.zeros((4, 4), np.float32), name="SCI", ver=extver)
        sci.header["CCDCHIP"] = chip
        sci.header["ORIENTAT"] = -73.587
        sci.header["WCSNAME"] = "IDC_4bb1536oj-FIT_REL_GSC242"
        sci.header["MDRIZSKY"] = mdrizsky + extver
        sci.header["PHOTFLAM"] = 7.1313412e-20
        hdus.append(sci)
        hdus.append(fits.ImageHDU(np.zeros((4, 4), np.int16), name="DQ", ver=extver))
    fits.HDUList(hdus).writeto(path)
    return path


def test_exposure_facts_read_from_the_exposure_headers(tmp_path):
    import json

    from autoreduce.package.provenance import exposure_facts

    paths = [
        _synthetic_flc(tmp_path / "a_flc.fits", "j9op14ohq", -0.061869, 87.0),
        _synthetic_flc(tmp_path / "b_flc.fits", "j9op14oiq", 0.06, 90.0),
    ]
    facts = exposure_facts(paths)
    json.dumps(facts)  # JSON-safe as written to reduction.json
    assert [f["rootname"] for f in facts] == ["j9op14ohq", "j9op14oiq"]
    first = facts[0]
    assert first["file"] == "a_flc.fits"
    assert first["asn_id"] == "J9OP14010"
    assert first["exptime"] == 524.0
    assert first["postarg1"] == pytest.approx(-0.061869)
    assert first["postarg2"] == pytest.approx(-0.116668)
    assert first["orientat"] == pytest.approx(-73.587)
    assert first["wcsname"] == "IDC_4bb1536oj-FIT_REL_GSC242"
    assert [c["mdrizsky"] for c in first["chips"]] == [88.0, 89.0]
    assert [c["ccdchip"] for c in first["chips"]] == [2, 1]


def test_exposure_facts_measure_each_hst_chip_sky(tmp_path):
    """PyAutoReduce#125: given the target and an HST adapter, each chip
    records the sky measured on it beside the file's MDRIZSKY."""
    from astropy.io import fits
    from astropy.wcs import WCS

    from autoreduce import instruments
    from autoreduce.package.provenance import exposure_facts
    from autoreduce.target import TargetSpec

    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [150.0, 2.0]
    wcs.wcs.crpix = [100.5, 100.5]
    wcs.wcs.cdelt = [-0.128 / 3600.0, 0.128 / 3600.0]
    rng = np.random.default_rng(5)
    hdus = [fits.PrimaryHDU()]
    sci = fits.ImageHDU(0.45 + rng.normal(0.0, 0.04, (400, 400)), header=wcs.to_header(),
                        name="SCI", ver=1)
    sci.header["MDRIZSKY"] = 0.0
    sci.header["BUNIT"] = "ELECTRONS/S"
    hdus += [sci, fits.ImageHDU(np.full((400, 400), 0.04), name="ERR", ver=1),
             fits.ImageHDU(np.zeros((400, 400), np.int16), name="DQ", ver=1)]
    path = tmp_path / "ia1l99cbq_flt.fits"
    fits.HDUList(hdus).writeto(path)

    spec = TargetSpec(name="t", ra=150.0, dec=2.0, instrument="wfc3_ir", filter_name="F160W")
    (fact,) = exposure_facts([path], spec, instruments.get("wfc3_ir"))
    (chip,) = fact["chips"]
    assert chip["mdrizsky"] == 0.0
    assert chip["sky_measured"] == pytest.approx(0.45, abs=0.003)
    assert chip["sky_scatter"] == pytest.approx(0.04, rel=0.1)
    assert chip["n_sky_pixels"] > 1000
    assert chip["bunit"] == "ELECTRONS/S"
    assert "sigma-clipped median" in chip["sky_method"]

    # A chip with too little sky records why, and the facts are still written.
    (fact,) = exposure_facts(
        [_synthetic_flc(tmp_path / "small_flc.fits", "j9op14ohq", 0.0, 87.0)],
        spec,
        instruments.get("acs_wfc"),
    )
    assert all("sky_error" in c and "sky_measured" not in c for c in fact["chips"])


def test_exposure_facts_record_missing_keys_as_none(tmp_path):
    from astropy.io import fits

    from autoreduce.package.provenance import exposure_facts

    path = tmp_path / "bare.fits"
    fits.HDUList(
        [fits.PrimaryHDU(), fits.ImageHDU(np.zeros((2, 2)), name="SCI")]
    ).writeto(path)
    (fact,) = exposure_facts([path])
    assert fact["postarg1"] is None and fact["orientat"] is None
    assert fact["chips"] == [
        {"extver": 1, "ccdchip": None, "mdrizsky": None, "photflam": None}
    ]


def test_calibration_state_records_crds_and_photometry(tmp_path):
    from astropy.io import fits

    from autoreduce.package.provenance import calibration_state

    paths = [
        _synthetic_flc(tmp_path / "a_flc.fits", "j9op14ohq", 0.0, 87.0),
        _synthetic_flc(tmp_path / "b_flc.fits", "j9op14oiq", 0.0, 90.0),
    ]
    mosaic = fits.Header()
    mosaic["PHOTFLAM"] = 7.131341675e-20
    mosaic["PHOTPLAM"] = 8045.1919
    mosaic["PHOTZPT"] = -21.1
    state = calibration_state(paths, mosaic_header=mosaic, references_synced=True)
    assert state["crds_context"] == "hst_1377.pmap"
    assert state["crds_version"].startswith("14.1.0")
    assert state["references_synced"] is True
    assert state["photflam"] == pytest.approx(7.131341675e-20)
    assert state["photplam"] == pytest.approx(8045.1919)
    assert state["photzpt"] == pytest.approx(-21.1)
    assert state["photmode"] is None
    refs = state["bestrefs"]["a_flc.fits"]
    assert refs == {
        "BIASFILE": "jref$a1b2c3d4j_bia.fits",
        "IDCTAB": "jref$4bb1536oj_idc.fits",
    }


def test_calibration_state_lists_disagreeing_contexts(tmp_path):
    from autoreduce.package.provenance import calibration_state

    paths = [
        _synthetic_flc(tmp_path / "a_flc.fits", "a", 0.0, 1.0, ctx="hst_1377.pmap"),
        _synthetic_flc(tmp_path / "b_flc.fits", "b", 0.0, 1.0, ctx="hst_1380.pmap"),
    ]
    state = calibration_state(paths)
    assert state["crds_context"] == ["hst_1377.pmap", "hst_1380.pmap"]
    assert state["photflam"] is None


def _acs_mosaic_header():
    from astropy.io import fits
    from astropy.wcs import WCS

    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [146.76, 10.1]
    wcs.wcs.crpix = [50.5, 50.5]
    wcs.wcs.cdelt = [-0.05 / 3600, 0.05 / 3600]
    header = wcs.to_header()
    header["BUNIT"] = "ELECTRONS/S"
    header["INSTRUME"] = "ACS"
    header["DETECTOR"] = "WFC"
    header["FILTER1"] = "CLEAR1L"
    header["FILTER2"] = "F814W"
    header["PHOTFLAM"] = 7.131341675e-20
    assert "FILTER" not in header and isinstance(header, fits.Header)
    return header


def test_cutout_header_keeps_the_acs_filter():
    from autoreduce.package.cutout import make_cutout

    header = _acs_mosaic_header()
    _, out, _ = make_cutout(np.zeros((100, 100)), header, 146.76, 10.1, (20, 20))
    assert out["FILTER2"] == "F814W"
    assert out["FILTER1"] == "CLEAR1L"
    assert out["DETECTOR"] == "WFC"
    assert out["PHOTFLAM"] == pytest.approx(7.131341675e-20)


def test_psf_header_names_instrument_filter_and_method():
    from autoreduce.package.cutout import psf_header

    out = psf_header(_acs_mosaic_header(), 0.05, "epsf-tier1")
    assert out["FILTER2"] == "F814W"
    assert out["INSTRUME"] == "ACS"
    assert out["PIXSCALE"] == pytest.approx(0.05)
    assert out["PSFMETH"] == "epsf-tier1"
    assert "CTYPE1" not in out  # a kernel, not a sky image
    assert "PSFMETH" not in psf_header(_acs_mosaic_header(), 0.05)


def test_mast_query_hygiene():
    from autoreduce.acquire.mast import is_direct_observation

    assert is_direct_observation("j9op01010", "10886")
    assert not is_direct_observation("hst_skycell-p1322x03y02_acs_wfc_f814w_all", "--")
    assert not is_direct_observation("j9op01010", "--")
    # HAP visit-level associations carry numeric proposals but re-deliver
    # renamed copies of the member exposures — ingesting them alongside the
    # direct rows drizzles every exposure twice.
    assert not is_direct_observation("hst_10886_01_acs_wfc_f814w_j9op01l7", "10886")

    # MAST also attaches the HAP copies to the member exposure's own product
    # list, so the product table needs the same hygiene.
    from autoreduce.acquire.mast import is_direct_product

    assert is_direct_product("j9op01l7q_flc.fits")
    assert not is_direct_product("hst_10886_01_acs_wfc_f814w_j9op01l7_flc.fits")


def test_reject_crowded_matches_reference_loop():
    """Randomized equivalence vs the original O(N^2) loop implementation."""
    from autoreduce.psf.stars import reject_crowded

    def reference(x, y, min_separation):
        keep = np.ones(len(x), dtype=bool)
        for i in range(len(x)):
            d2 = (x - x[i]) ** 2 + (y - y[i]) ** 2
            d2[i] = np.inf
            if (d2 < min_separation**2).any():
                keep[i] = False
        return keep

    rng = np.random.default_rng(7)
    for n in (0, 1, 2, 50, 300):
        x = rng.uniform(0, 500, n)
        y = rng.uniform(0, 500, n)
        for sep in (1.0, 25.0, 100.0):
            assert (
                reject_crowded(x, y, sep) == reference(x, y, sep)
            ).all(), (n, sep)


def test_reject_crowded_matches_all_pairs_with_every_option():
    """Every option, against the definition written out over all pairs; whole
    pixels and separations of 5, 13 and 25 put many pairs exactly on the
    limit, which must not count as close."""
    from autoreduce.psf.stars import reject_crowded

    def all_pairs(x, y, sep, peak, ratio, neighbour):
        d2 = (x[:, None] - x[None, :]) ** 2 + (y[:, None] - y[None, :]) ** 2
        np.fill_diagonal(d2, np.inf)
        on_limit = int((d2 == sep**2).sum())
        close = d2 < sep**2
        if peak is not None and ratio > 0.0:
            close &= peak[None, :] >= ratio * peak[:, None]
        if neighbour is not None:
            close &= neighbour[None, :]
        return ~close.any(axis=1), on_limit

    rng = np.random.default_rng(11)
    n_on_limit = 0
    for trial in range(200):
        n = int(rng.integers(0, 200))
        size = int(rng.integers(30, 500))
        if trial % 2:
            x, y = rng.integers(0, size, (2, n)).astype(float)
        else:
            x, y = rng.uniform(0, size, (2, n))
        if n:
            x[0] = np.nan  # close to nothing
        sep = float(rng.choice([5.0, 13.0, 25.0]))
        peak = np.round(rng.lognormal(0.0, 2.0, n) * 4.0)  # ties and zeros
        neighbour = rng.random(n) < 0.5
        for args in (
            (None, 0.0, None),
            (peak, 0.05, None),
            (None, 0.0, neighbour),
            (peak, 0.5, neighbour),
        ):
            expected, on_limit = all_pairs(x, y, sep, *args)
            np.testing.assert_array_equal(
                reject_crowded(
                    x, y, sep, peak=args[0], neighbour_peak_ratio=args[1], neighbour=args[2]
                ),
                expected,
            )
        n_on_limit += on_limit
    assert n_on_limit > 100


def test_reject_crowded_memory_does_not_grow_with_every_pair():
    """A star mosaic that keeps its cosmic rays has ~50,000 sources, for which
    an n by n comparison needs 41 GB (16 bytes a pair)."""
    import tracemalloc

    from autoreduce.psf.stars import reject_crowded

    rng = np.random.default_rng(3)
    n = 3000  # 16 bytes a pair is 144 MB here
    x, y = rng.uniform(0, 1000, (2, n))
    reject_crowded(x[:5], y[:5], 25.0)  # imports are not what is measured
    tracemalloc.start()
    try:
        reject_crowded(x, y, 25.0, peak=np.ones(n), neighbour_peak_ratio=0.05)
        peak_bytes = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak_bytes < 20e6


def test_registered_ratios_recovers_known_shift_and_scale():
    from scipy.ndimage import shift as nd_shift

    from autoreduce.validation import registered_ratios

    rng = np.random.default_rng(3)
    ref_data = rng.normal(0.0, 0.01, (120, 120))
    yy, xx = np.mgrid[0:120, 0:120]
    ref_data += 8.0 * np.exp(-(((xx - 60) ** 2 + (yy - 60) ** 2) / (2 * 3.0**2)))
    ref_noise = np.full((120, 120), 0.01)

    new_data = 1.5 * nd_shift(ref_data, (1.25, -0.75), order=3)
    new_noise = 2.0 * ref_noise
    out = registered_ratios(new_data, new_noise, ref_data, ref_noise)
    # The offset is the shift applied to `new` to register it onto `ref` —
    # the negative of new's displacement.
    assert out["offset"][0] == pytest.approx(-1.25, abs=0.15)
    assert out["offset"][1] == pytest.approx(0.75, abs=0.15)
    assert out["data_ratio_median"] == pytest.approx(1.5, rel=0.05)
    assert out["noise_ratio_median"] == pytest.approx(2.0, rel=0.05)

    # Masked-by-noise pixels are excluded from the noise statistics.
    new_noise_masked = new_noise.copy()
    new_noise_masked[5, 5] = 1.0e8
    out2 = registered_ratios(new_data, new_noise_masked, ref_data, ref_noise)
    assert out2["noise_ratio_median"] == pytest.approx(2.0, rel=0.05)

    with pytest.raises(ValueError, match="shape mismatch"):
        registered_ratios(new_data[:100], new_noise[:100], ref_data, ref_noise)


class TestStarPassDecoupling:
    """_psf's star-source pass selection (issue #62): star finding is
    decoupled from the shipped science mosaic, and provenance always
    records which pass fed the stars."""

    def _ctx(self, spec, single_exposure, work_dir=None):
        from pathlib import Path

        from autoreduce import instruments
        from autoreduce.pipeline import _StageContext

        ctx = _StageContext(
            spec=spec,
            adapter=instruments.get("acs_wfc"),
            cache=None,
            out_dir=Path("."),
            work_dir=work_dir or Path("."),
        )
        ctx.record["drizzle"] = {"single_exposure_branch": single_exposure}
        return ctx

    def _spec(self, **overrides):
        from autoreduce.target import TargetSpec

        return TargetSpec(name="lens", ra=2.0, dec=-0.1, **overrides)

    def test_auto_default_uses_science_mosaic_and_records_why(self):
        from autoreduce.pipeline import _star_pass_image

        ctx = self._ctx(self._spec(), single_exposure=False)
        sci, header = np.zeros((5, 5)), object()
        star_sci, star_header, prov = _star_pass_image(ctx, sci, header)
        assert star_sci is sci and star_header is header
        assert prov["star_source_pass"] == "science"
        assert "no_cr" in prov["star_source_reason"]

    def test_single_exposure_branch_is_already_least_rejected(self):
        from autoreduce.pipeline import _star_pass_image

        ctx = self._ctx(self._spec(psf_star_pass="no_cr"), single_exposure=True)
        sci, header = np.zeros((5, 5)), object()
        star_sci, _, prov = _star_pass_image(ctx, sci, header)
        # "no_cr" on the single-exposure branch never drizzles again: the
        # science mosaic had no CR rejection to begin with.
        assert star_sci is sci
        assert prov["star_source_pass"] == "science"
        assert "single-exposure" in prov["star_source_reason"]

    def test_deepcr_route_records_per_frame_reason(self):
        from autoreduce.pipeline import _star_pass_image

        ctx = self._ctx(self._spec(cr_method="deepcr"), single_exposure=False)
        _, _, prov = _star_pass_image(ctx, np.zeros((5, 5)), object())
        assert prov["star_source_pass"] == "science"
        assert "deepcr" in prov["star_source_reason"]

    def test_no_cr_opt_in_builds_the_dedicated_pass(self, monkeypatch, tmp_path):
        from astropy.io import fits

        from autoreduce import pipeline as pipeline_mod
        from autoreduce.pipeline import _star_pass_image

        star_path = tmp_path / "lens_f814w_starpass_sci.fits"
        fits.PrimaryHDU(np.full((4, 4), 7.0, dtype=np.float32)).writeto(star_path)
        calls = {}

        def fake_star_pass(exposures, spec, adapter, output_dir):
            calls["output_dir"] = output_dir
            return star_path, {"resetbits": 0, "driz_cr": False}

        monkeypatch.setattr(
            pipeline_mod.combine_mod, "combine_star_pass", fake_star_pass
        )
        ctx = self._ctx(
            self._spec(psf_star_pass="no_cr"),
            single_exposure=False,
            work_dir=tmp_path,
        )
        science = np.zeros((5, 5))
        star_sci, star_header, prov = _star_pass_image(ctx, science, object())
        assert calls["output_dir"] == tmp_path
        assert star_sci is not science
        assert star_sci[0, 0] == pytest.approx(7.0)
        assert prov["star_source_pass"] == "no_cr_drizzle"
        assert prov["star_pass_kwargs"]["resetbits"] == 0


class TestCrDialFailFast:
    """reduce_target rejects unsupported dial/instrument combinations
    before any download (issues #61/#62)."""

    def _reduce(self, tmp_path, **spec_overrides):
        from autoreduce.pipeline import reduce_target
        from autoreduce.target import TargetSpec

        spec = TargetSpec(name="x", ra=2.0, dec=-0.1, **spec_overrides)
        return reduce_target(
            spec, cache_root=tmp_path / "cache", output_root=tmp_path / "out"
        )

    def test_deepcr_needs_the_astrodrizzle_backend(self, tmp_path):
        with pytest.raises(ValueError, match="astrodrizzle"):
            self._reduce(tmp_path, instrument="nircam_lw", cr_method="deepcr")

    def test_deepcr_needs_a_registered_model(self, tmp_path):
        # wfc3_ir is astrodrizzle-combined but has no deepCR model — its
        # cosmic rays are already per-frame flagged by calwf3 ramp fitting.
        with pytest.raises(ValueError, match="deepCR model"):
            self._reduce(tmp_path, instrument="wfc3_ir", cr_method="deepcr")

    def test_no_cr_star_pass_needs_the_astrodrizzle_backend(self, tmp_path):
        with pytest.raises(ValueError, match="psf_star_pass"):
            self._reduce(tmp_path, instrument="nircam_lw", psf_star_pass="no_cr")

    def test_no_cr_star_pass_conflicts_with_psf_from_frames(self, tmp_path):
        # psf_from_frames never finds stars on the mosaic; a silent no-op of
        # an explicitly requested second drizzle would hide the mistake.
        with pytest.raises(ValueError, match="psf_star_pass"):
            self._reduce(
                tmp_path, psf_star_pass="no_cr", psf_from_frames=True
            )
