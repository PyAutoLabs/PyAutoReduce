import json
import sys

import numpy as np
import pytest

from autoreduce import instruments
from autoreduce.package import cosmic_rays as cr_mod
from autoreduce.package import frames as frames_mod
from autoreduce.target import TargetSpec

RA, DEC = 2.0, -0.1


def _frame_hdul(
    nchips=2,
    bunit="ELECTRONS",
    exptime=500.0,
    mdrizsky=40.0,
    sci_value=140.0,
    err_value=5.0,
    sip=False,
    chip2_far=False,
    shape=(200, 200),
    target_value=None,
):
    """Synthetic calibrated MEF: PRIMARY + (SCI, ERR, DQ) per chip, TAN WCS.

    SCI is ``sci_value`` everywhere (the chip's sky, which the frame products
    measure), except a 53 x 53 px box about the target at ``target_value``
    when given. ``mdrizsky`` only sets the header keyword."""
    from astropy.io import fits
    from astropy.wcs import WCS

    primary = fits.PrimaryHDU()
    primary.header["ROOTNAME"] = "j8pu42vlq"
    primary.header["EXPTIME"] = exptime
    primary.header["EXPSTART"] = 52345.1
    primary.header["INSTRUME"] = "ACS"
    primary.header["TELESCOP"] = "HST"
    hdus = [primary]
    for chip in range(1, nchips + 1):
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [50.0, 50.0] if (chip == 2 and chip2_far) else [RA, DEC]
        wcs.wcs.crpix = [100.5, 100.5]
        wcs.wcs.cdelt = [-0.05 / 3600.0, 0.05 / 3600.0]
        hdr = wcs.to_header()
        hdr["BUNIT"] = bunit
        hdr["MDRIZSKY"] = mdrizsky
        hdr["CCDCHIP"] = 3 - chip
        if sip:
            hdr["CTYPE1"] = "RA---TAN-SIP"
            hdr["CTYPE2"] = "DEC--TAN-SIP"
            hdr["A_ORDER"] = 2
            hdr["B_ORDER"] = 2
            hdr["A_2_0"] = 1.0e-8
            hdr["B_0_2"] = 1.0e-8
        sci = np.full(shape, sci_value)
        if target_value is not None:
            # The target projects to 0-based pixel (99.5, 99.5) (crpix 100.5).
            sci[73:127, 73:127] = target_value
        err = np.full(shape, err_value)
        dq = np.zeros(shape, dtype=np.int32)
        hdus += [
            fits.ImageHDU(data=sci, header=hdr, name="SCI", ver=chip),
            fits.ImageHDU(data=err, header=hdr.copy(), name="ERR", ver=chip),
            fits.ImageHDU(data=dq, header=hdr.copy(), name="DQ", ver=chip),
        ]
    return fits.HDUList(hdus)


def _write_exposure(tmp_path, name="j8pu42vlq_flc.fits", **kwargs):
    path = tmp_path / name
    _frame_hdul(**kwargs).writeto(path)
    return path


@pytest.fixture(autouse=True)
def small_sky_exclusion(monkeypatch):
    """The synthetic chips are 10-20 arcsec across, smaller than the 15 arcsec
    sky exclusion radius real chips use; shrink it so the sky is measurable."""
    from autoreduce.sky import exposure as exposure_mod

    monkeypatch.setattr(exposure_mod, "EXCLUDE_RADIUS_ARCSEC", 1.5)


def _spec(**extra):
    return TargetSpec(
        name="t", ra=RA, dec=DEC, cutout_shape=(51, 51), frame_products=True, **extra
    )


@pytest.fixture
def no_stpsf(monkeypatch):
    """Tier-2b stubbed out: unit tests never run real STPSF (data files +
    ~10s/frame); the fallback records an unavailable outcome instead."""
    from autoreduce.psf import stpsf_model

    def unavailable(*args, **kwargs):
        raise ImportError("stpsf stubbed out in unit tests")

    monkeypatch.setattr(stpsf_model, "model_frame_psf", unavailable)


@pytest.fixture
def no_cr(monkeypatch):
    """deepCR replaced by an all-clear masker (torch never imported)."""
    monkeypatch.setattr(
        cr_mod, "masker_for", lambda key: lambda sci: np.zeros(sci.shape, dtype=bool)
    )


def _run(tmp_path, exposures, spec=None, driz_cr_run=True):
    return frames_mod.package_frame_products(
        exposures,
        spec or _spec(),
        instruments.get("acs_wfc"),
        tmp_path / "out",
        driz_cr_run=driz_cr_run,
    )


def _manifest(tmp_path):
    with open(tmp_path / "out" / "frames" / "manifest.json") as f:
        return json.load(f)


class TestFrameCutoutShape:
    def test_equal_scales_pass_through_odd(self):
        assert frames_mod.frame_cutout_shape((281, 281), 0.05, 0.05) == (281, 281)

    def test_coarser_native_scale_shrinks(self):
        # Same sky footprint at 0.128"/pix native from a 0.065"/pix mosaic.
        assert frames_mod.frame_cutout_shape((281, 281), 0.065, 0.128) == (143, 143)

    def test_even_result_is_bumped_odd(self):
        assert frames_mod.frame_cutout_shape((50, 50), 0.05, 0.05) == (51, 51)

    def test_bad_scales_rejected(self):
        with pytest.raises(ValueError, match="positive"):
            frames_mod.frame_cutout_shape((51, 51), 0.05, 0.0)


class TestFrameProducts:
    def test_products_written_per_chip(self, no_cr, tmp_path):
        _run(tmp_path, [_write_exposure(tmp_path)])
        frames_dir = tmp_path / "out" / "frames"
        for chip in (1, 2):
            chip_dir = frames_dir / f"j8pu42vlq_chip{chip}"
            for product in ("data.fits", "noise_map.fits", "dq.fits", "cr_mask.fits"):
                assert (chip_dir / product).exists()
        manifest = _manifest(tmp_path)
        assert manifest["frame_cutout_shape"] == [51, 51]
        assert len(manifest["frames"]) == 2
        assert manifest["frames"][0]["source_file"] == "j8pu42vlq_flc.fits"
        assert manifest["frames"][0]["ccdchip"] == 2

    def test_fragment_counts_and_products(self, no_cr, tmp_path):
        fragment = _run(tmp_path, [_write_exposure(tmp_path)])
        assert fragment["n_exposures"] == 1
        assert fragment["n_chips_written"] == 2
        assert fragment["n_chips_skipped"] == 0
        assert fragment["data_units"] == "ELECTRONS/S"
        assert fragment["manifest"] == "frames/manifest.json"

    def test_units_electrons_divided_by_exptime(self, no_cr, tmp_path):
        from astropy.io import fits

        # The chip's sky is 40 e-; MDRIZSKY says 3 e- (a matching offset).
        exposure = _write_exposure(
            tmp_path, sci_value=40.0, target_value=140.0, mdrizsky=3.0
        )
        _run(tmp_path, [exposure])
        chip_dir = tmp_path / "out" / "frames" / "j8pu42vlq_chip1"
        with fits.open(chip_dir / "data.fits") as hdul:
            # (140 e- - 40 e- measured sky) / 500 s
            assert hdul[0].data[25, 25] == pytest.approx(0.2)
            assert hdul[0].header["BUNIT"] == "ELECTRONS/S"
        with fits.open(chip_dir / "noise_map.fits") as hdul:
            assert hdul[0].data[25, 25] == pytest.approx(5.0 / 500.0)
        entry = _manifest(tmp_path)["frames"][0]
        assert entry["unit_conversion"] == "SCI,ERR / EXPTIME"
        assert entry["sky_subtracted"] == pytest.approx(40.0)
        assert entry["sky_measured"] == pytest.approx(40.0)
        assert entry["sky_scatter"] == pytest.approx(0.0)
        assert entry["n_sky_pixels"] > 1000
        assert entry["mdrizsky"] == pytest.approx(3.0)
        assert entry["sky_keyword"] is None
        assert "sigma-clipped median" in entry["sky_method"]

    def test_measured_sky_not_mdrizsky_is_subtracted(self, no_cr, tmp_path):
        """The F160W case: MDRIZSKY 0 (the faintest exposure's matching
        offset) on a chip whose blank sky is 0.45 e-/s with noise."""
        from astropy.io import fits

        hdul = _frame_hdul(
            nchips=1, bunit="ELECTRONS/S", sci_value=0.45, err_value=0.04,
            mdrizsky=0.0, target_value=1.45,
        )
        rng = np.random.default_rng(3)
        hdul["SCI", 1].data = hdul["SCI", 1].data + rng.normal(0.0, 0.04, (200, 200))
        path = tmp_path / "j8pu42vlq_flc.fits"
        hdul.writeto(path)
        _run(tmp_path, [path])
        entry = _manifest(tmp_path)["frames"][0]
        assert entry["mdrizsky"] == 0.0
        assert entry["sky_measured"] == pytest.approx(0.45, abs=0.002)
        assert entry["sky_scatter"] == pytest.approx(0.04, rel=0.1)
        with fits.open(tmp_path / "out" / "frames" / "j8pu42vlq_chip1" / "data.fits") as f:
            assert np.median(f[0].data[20:31, 20:31]) == pytest.approx(1.0, abs=0.02)

    def test_cps_input_needs_no_conversion(self, no_cr, tmp_path):
        from astropy.io import fits

        exposure = _write_exposure(
            tmp_path,
            bunit="ELECTRONS/S",
            sci_value=0.05,
            target_value=0.25,
            err_value=0.01,
            mdrizsky=0.0,
        )
        _run(tmp_path, [exposure])
        chip_dir = tmp_path / "out" / "frames" / "j8pu42vlq_chip1"
        with fits.open(chip_dir / "data.fits") as hdul:
            assert hdul[0].data[25, 25] == pytest.approx(0.2)
        assert _manifest(tmp_path)["frames"][0]["unit_conversion"] == (
            "none (already e-/s)"
        )

    def test_unknown_bunit_is_loud(self, no_cr, tmp_path):
        exposure = _write_exposure(tmp_path, bunit="COUNTS")
        with pytest.raises(ValueError, match="BUNIT"):
            _run(tmp_path, [exposure])

    def test_structured_cr_trail_masked_by_noise_dq_raw(self, no_cr, tmp_path):
        from astropy.io import fits

        path = tmp_path / "j8pu42vlq_flc.fits"
        hdul = _frame_hdul()
        # A contiguous driz_cr trail through the cutout — the mosaic's
        # isolated-bad-pixel policy would refuse this; frames must not.
        hdul["DQ", 1].data[95:106, 100] = 4096
        hdul.writeto(path)
        _run(tmp_path, [path])
        chip_dir = tmp_path / "out" / "frames" / "j8pu42vlq_chip1"
        with fits.open(chip_dir / "dq.fits") as f:
            dq = f[0].data
        with fits.open(chip_dir / "noise_map.fits") as f:
            noise = f[0].data
        with fits.open(chip_dir / "data.fits") as f:
            data = f[0].data
        trail = dq == 4096
        assert trail.sum() == 11
        assert noise[trail] == pytest.approx(1.0e8)
        assert (data[trail] == 0.0).all()
        assert _manifest(tmp_path)["frames"][0]["n_masked_pixels"] == 11

    def test_cr_mask_is_ord_in_and_written(self, monkeypatch, tmp_path):
        from astropy.io import fits

        def fake_masker(key):
            def mask(sci):
                out = np.zeros(sci.shape, dtype=bool)
                out[10:13, 10:13] = True
                return out

            return mask

        monkeypatch.setattr(cr_mod, "masker_for", fake_masker)
        _run(tmp_path, [_write_exposure(tmp_path)])
        chip_dir = tmp_path / "out" / "frames" / "j8pu42vlq_chip1"
        with fits.open(chip_dir / "cr_mask.fits") as f:
            assert f[0].data.sum() == 9
        with fits.open(chip_dir / "noise_map.fits") as f:
            assert f[0].data[10:13, 10:13] == pytest.approx(1.0e8)
        entry = _manifest(tmp_path)["frames"][0]
        assert entry["n_cr_pixels"] == 9
        assert entry["n_masked_pixels"] == 9

    def test_partial_overlap_masked_and_recorded(self, no_cr, tmp_path):
        from astropy.io import fits
        from astropy.wcs import WCS

        path = _write_exposure(tmp_path, nchips=1)
        # Aim the cutout at a pixel near the chip edge so it hangs off.
        with fits.open(path) as hdul:
            ra, dec = WCS(hdul["SCI", 1].header).pixel_to_world_values(5.0, 100.0)
        spec = TargetSpec(
            name="t",
            ra=float(ra),
            dec=float(dec),
            cutout_shape=(51, 51),
            frame_products=True,
        )
        _run(tmp_path, [path], spec=spec)
        entry = _manifest(tmp_path)["frames"][0]
        assert entry["offchip_fraction"] > 0.0
        chip_dir = tmp_path / "out" / "frames" / "j8pu42vlq_chip1"
        with fits.open(chip_dir / "noise_map.fits") as f:
            assert float(f[0].data.max()) == pytest.approx(1.0e8)

    def test_chip_without_overlap_skipped(self, no_cr, tmp_path):
        fragment = _run(tmp_path, [_write_exposure(tmp_path, chip2_far=True)])
        assert fragment["n_chips_written"] == 1
        assert fragment["n_chips_skipped"] == 1
        manifest = _manifest(tmp_path)
        assert manifest["skipped_chips"][0]["chip"] == 2
        assert not (tmp_path / "out" / "frames" / "j8pu42vlq_chip2").exists()

    def test_zero_chips_is_loud(self, no_cr, tmp_path):
        path = _write_exposure(tmp_path, nchips=1, chip2_far=False)
        spec = TargetSpec(
            name="t", ra=180.0, dec=50.0, cutout_shape=(51, 51), frame_products=True
        )
        with pytest.raises(ValueError, match="no chips"):
            _run(tmp_path, [path], spec=spec)

    def test_sip_survives_to_header(self, no_cr, tmp_path):
        from astropy.io import fits

        _run(tmp_path, [_write_exposure(tmp_path, nchips=1, sip=True)])
        chip_dir = tmp_path / "out" / "frames" / "j8pu42vlq_chip1"
        with fits.open(chip_dir / "data.fits") as f:
            assert f[0].header["A_ORDER"] == 2

    def test_lookup_distortion_keywords_stripped(self):
        # Real _flc SCI headers carry CPDIS/DP (NPOL) and D2IM lookup-table
        # distortion; astropy raises if WCS parses them without the open
        # HDUList, so the SIP-only cutout header must strip them (found by
        # the slacs0008 validation run). Synthetic files cannot carry fake
        # lookup keywords through the full-WCS path (no WCSDVARR extensions
        # to resolve), so the helper is tested directly.
        from astropy.wcs import WCS

        hdr = _frame_hdul(nchips=1)["SCI", 1].header
        hdr["CPDIS1"] = "Lookup"
        hdr["CPDIS2"] = "Lookup"
        for axis in (1, 2):
            hdr[f"DP{axis}.EXTVER"] = float(axis)
            hdr[f"DP{axis}.NAXES"] = 2.0
            hdr[f"DP{axis}.AXIS.1"] = 1.0
            hdr[f"DP{axis}.AXIS.2"] = 2.0
        with pytest.raises(ValueError, match="HDUList is required"):
            WCS(hdr, naxis=2)  # the crash the helper exists to prevent
        stripped = frames_mod._sip_only_header(hdr)
        for key in stripped:
            assert not str(key).startswith(("CPDIS", "CPERR", "DP1", "DP2", "D2IM"))
        assert WCS(stripped, naxis=2).has_celestial

    def test_target_pixel_roundtrip(self, no_cr, tmp_path):
        from astropy.io import fits
        from astropy.wcs import WCS

        _run(tmp_path, [_write_exposure(tmp_path, nchips=1)])
        entry = _manifest(tmp_path)["frames"][0]
        chip_dir = tmp_path / "out" / "frames" / "j8pu42vlq_chip1"
        with fits.open(chip_dir / "data.fits") as f:
            x, y = WCS(f[0].header).world_to_pixel_values(RA, DEC)
        assert float(x) == pytest.approx(entry["target_pixel"][0], abs=0.01)
        assert float(y) == pytest.approx(entry["target_pixel"][1], abs=0.01)
        # Odd shape: the target sits on the centre pixel.
        assert entry["target_pixel"][0] == pytest.approx(25.0, abs=0.51)

    def test_single_exposure_caveat_recorded(self, no_cr, tmp_path):
        _run(tmp_path, [_write_exposure(tmp_path)], driz_cr_run=False)
        manifest = _manifest(tmp_path)
        assert manifest["driz_cr_run"] is False
        assert "driz_cr_note" in manifest["dq_semantics"]

    def test_deepcr_reduction_describes_its_dq_bit(self, no_cr, tmp_path):
        from astropy.io import fits

        exposures = []
        for root in ("j8pu42v1q", "j8pu42v2q"):
            exposures.append(_write_exposure(tmp_path, name=f"{root}_flc.fits"))
            fits.setval(exposures[-1], "ROOTNAME", value=root)
        spec = _spec(cr_method="deepcr")
        fragment = _run(tmp_path, exposures, spec=spec, driz_cr_run=False)
        manifest = _manifest(tmp_path)
        assert fragment["driz_cr_run"] is False and manifest["driz_cr_run"] is False
        semantics = manifest["dq_semantics"]
        assert "deepCR" in semantics["4096"]
        assert "per-frame deepCR masks" in semantics["driz_cr_note"]
        # One exposure: combine wrote no masks into the DQ bit.
        _run(tmp_path, exposures[:1], spec=spec, driz_cr_run=False)
        semantics = _manifest(tmp_path)["dq_semantics"]
        assert semantics["4096"] == "AstroDrizzle driz_cr cosmic ray"
        assert "carries no driz_cr" in semantics["driz_cr_note"]

    def test_rerun_clears_stale_frame_dirs(self, no_cr, tmp_path):
        exposure = _write_exposure(tmp_path)
        _run(tmp_path, [exposure])
        stale = tmp_path / "out" / "frames" / "stale_chip9"
        stale.mkdir()
        _run(tmp_path, [exposure])
        assert not stale.exists()


class TestCosmicRays:
    def test_missing_deepcr_is_loud(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "deepCR", None)
        with pytest.raises(ImportError, match=r"autoreduce\[frames\]"):
            cr_mod.masker_for("acs_wfc")

    def test_unknown_instrument_is_loud(self):
        with pytest.raises(KeyError, match="no deepCR model"):
            cr_mod.masker_for("nirc2")

    def test_cr_method_records(self):
        assert cr_mod.cr_method_record("acs_wfc")["method"] == "deepCR"
        assert cr_mod.cr_method_record("wfc3_uvis")["threshold"] == 0.5
        assert "ramp-fitting" in cr_mod.cr_method_record("wfc3_ir")["method"]
        with pytest.raises(KeyError, match="CR method"):
            cr_mod.cr_method_record("nircam")


class TestPipelinePlumbing:
    def _run_pipeline(
        self, monkeypatch, tmp_path, frame_products, single=False, **spec_kwargs
    ):
        from autoreduce import pipeline as pipeline_mod

        order = []

        def stage(name, result=None):
            def _stage(ctx, *args):
                order.append(name)
                return result

            return _stage

        monkeypatch.setattr(pipeline_mod, "_acquire", stage("acquire"))
        monkeypatch.setattr(pipeline_mod, "_align", stage("align"))
        monkeypatch.setattr(pipeline_mod, "_ground_prepare", stage("ground"))

        def fake_combine(ctx):
            order.append("combine")
            ctx.record["drizzle"] = {"single_exposure_branch": single}
            return np.ones((5, 5)), {}, np.ones((5, 5)), 100.0

        monkeypatch.setattr(pipeline_mod, "_combine", fake_combine)
        monkeypatch.setattr(
            pipeline_mod,
            "_noise",
            lambda ctx, *a: (order.append("noise"), np.ones((5, 5)))[1],
        )
        monkeypatch.setattr(
            pipeline_mod,
            "_psf",
            lambda ctx, *a: (order.append("psf"), (np.ones((3, 3)), np.ones((5, 5))))[
                1
            ],
        )

        def fake_package(ctx, *args):
            order.append("package")
            ctx.record["package"] = {"products": ["data.fits"]}

        monkeypatch.setattr(pipeline_mod, "_package", fake_package)
        monkeypatch.setattr(
            pipeline_mod, "_evict", lambda *a, **k: order.append("evict")
        )
        monkeypatch.setattr(
            pipeline_mod,
            "_record_exposure_state",
            lambda ctx, header: order.append("exposure_state"),
        )

        def fake_frames(
            exposures, spec, adapter, out_dir, driz_cr_run, source_note=None,
            library_models=None,
        ):
            order.append("frames")
            return {
                "n_chips_written": 2,
                "driz_cr_run": driz_cr_run,
                "source_note": source_note,
            }

        monkeypatch.setattr(
            pipeline_mod.frames_mod, "package_frame_products", fake_frames
        )
        spec = TargetSpec(
            name="t", ra=RA, dec=DEC, frame_products=frame_products, **spec_kwargs
        )
        record = pipeline_mod.reduce_target(
            spec, cache_root=tmp_path / "cache", output_root=tmp_path / "out"
        )
        return order, record

    def test_flag_off_never_packages_frames(self, monkeypatch, tmp_path):
        order, record = self._run_pipeline(monkeypatch, tmp_path, frame_products=False)
        assert "frames" not in order
        assert "frames" not in record

    def test_flag_on_runs_after_package_before_evict(self, monkeypatch, tmp_path):
        order, record = self._run_pipeline(monkeypatch, tmp_path, frame_products=True)
        assert order.index("frames") == order.index("package") + 1
        assert order.index("frames") < order.index("evict")
        # Exposure facts are read straight after the science drizzle wrote
        # MDRIZSKY, before the PSF star pass can drizzle the inputs again.
        assert order.index("exposure_state") == order.index("combine") + 1
        assert order.index("exposure_state") < order.index("psf")
        assert record["frames"]["n_chips_written"] == 2
        assert record["frames"]["driz_cr_run"] is True
        assert "frames/manifest.json" in record["package"]["products"]

    @pytest.mark.parametrize(
        "spec_kwargs, single, run, note",
        [
            ({}, False, True, "driz_cr-flagged _flc/_flt exposures (flags in place)"),
            ({}, True, False, "no driz_cr flags"),
            ({"cr_method": "deepcr"}, False, False, "per-frame deepCR"),
            ({"cr_method": "deepcr"}, True, False, "no driz_cr flags"),
            ({"instrument": "wfc3_ir"}, False, False, "no driz_cr flags"),
        ],
    )
    def test_stack_rejection_is_recorded_only_when_it_ran(
        self, monkeypatch, tmp_path, spec_kwargs, single, run, note
    ):
        _, record = self._run_pipeline(
            monkeypatch, tmp_path, frame_products=True, single=single, **spec_kwargs
        )
        assert record["frames"]["driz_cr_run"] is run
        assert note in record["frames"]["source_note"]

    @pytest.mark.parametrize(
        "instrument, method", [("wfc3_ir", "none"), ("acs_wfc", "driz_cr")]
    )
    def test_stage_context_resolves_cr_method(self, tmp_path, instrument, method):
        from autoreduce import pipeline as pipeline_mod

        ctx = pipeline_mod._StageContext(
            spec=TargetSpec(name="t", ra=RA, dec=DEC, instrument=instrument),
            adapter=instruments.get(instrument),
            cache=None,
            out_dir=tmp_path,
            work_dir=tmp_path,
        )
        assert ctx.spec.cr_method == method

    def test_non_hst_flag_is_loud_before_any_stage(self, tmp_path):
        from autoreduce import pipeline as pipeline_mod

        spec = TargetSpec(
            name="t",
            ra=RA,
            dec=DEC,
            instrument="alma",
            alma_uids=("A1",),
            alma_field="F",
            alma_spws=("1",),
            frame_products=True,
        )
        with pytest.raises(ValueError, match="HST, JWST and Keck"):
            pipeline_mod.reduce_target(
                spec, cache_root=tmp_path / "cache", output_root=tmp_path / "out"
            )
        assert not (tmp_path / "cache").exists()


class TestSpecField:
    def test_default_off(self):
        assert TargetSpec(name="t", ra=RA, dec=DEC).frame_products is False

    def test_yaml_round_trip(self, tmp_path):
        path = tmp_path / "spec.yaml"
        path.write_text("name: t\nra: 2.0\ndec: -0.1\nframe_products: true\n")
        spec = TargetSpec.from_yaml(path)
        assert spec.frame_products is True
        assert spec.as_dict()["frame_products"] is True


def _paint_blob(hdul, chip, ra, dec, sigma=3.0, amp=200.0, offset_px=(0.0, 0.0)):
    """Add a Gaussian blob at sky position (ra, dec) via the chip's own WCS,
    optionally offset in pixels to simulate data misregistered vs its WCS."""
    from astropy.wcs import WCS

    sci = hdul["SCI", chip].data
    x, y = WCS(hdul["SCI", chip].header).world_to_pixel_values(ra, dec)
    y = float(y) + offset_px[0]
    x = float(x) + offset_px[1]
    yy, xx = np.mgrid[0 : sci.shape[0], 0 : sci.shape[1]]
    sci += amp * np.exp(-(((yy - y) ** 2 + (xx - x) ** 2) / (2.0 * sigma**2)))


# Field stars (east, north) in arcsec, on the 10" synthetic chip.
_FIELD_STARS = (
    (-3.6, -3.4), (-3.1, 2.9), (-1.9, -2.6), (-1.2, 3.5), (0.3, -3.7),
    (0.9, 2.8), (2.0, -2.9), (2.7, 3.3), (3.5, -1.2), (3.4, 1.1),
)


class TestRegistration:
    def _dithered_pair(
        self, tmp_path, offset_px=(0.0, 0.0), n_stars=10, detector_pattern=False
    ):
        """Two 1-chip exposures of the same sky blob; the second is dithered
        by (3, 2) whole pixels, which its WCS records exactly. offset_px
        additionally shifts the second frame's *data* relative to what its
        WCS claims (a registration error)."""
        paths = []
        for name, crpix_shift, off in (
            ("j8aaaaaaq_flc.fits", (0.0, 0.0), (0.0, 0.0)),
            ("j8bbbbbbq_flc.fits", (3.0, 2.0), offset_px),
        ):
            hdul = _frame_hdul(nchips=1, sci_value=40.0)
            hdul[0].header["ROOTNAME"] = name.split("_")[0]
            hdr = hdul["SCI", 1].header
            hdr["CRPIX1"] += crpix_shift[1]
            hdr["CRPIX2"] += crpix_shift[0]
            # The target's structure, and field stars outside its cutout: the
            # registration comes from sources over the whole exposure.
            arcsec = 1.0 / 3600.0
            for dra, ddec, sigma, amp in (
                (0.0, 0.0, 3.0, 300.0),
                (0.4 * arcsec, 0.3 * arcsec, 1.5, 250.0),
                (-0.5 * arcsec, 0.2 * arcsec, 1.0, 200.0),
                (0.2 * arcsec, -0.6 * arcsec, 2.0, 150.0),
                (-0.3 * arcsec, -0.4 * arcsec, 1.2, 220.0),
            ):
                _paint_blob(
                    hdul,
                    1,
                    RA + dra,
                    DEC + ddec,
                    sigma=sigma,
                    amp=amp,
                    offset_px=off,
                )
            for dra, ddec in _FIELD_STARS[:n_stars]:
                _paint_blob(
                    hdul, 1, RA + dra * arcsec, DEC + ddec * arcsec,
                    sigma=1.0, amp=800.0, offset_px=off,
                )
            rng = np.random.default_rng(len(paths))
            hdul["SCI", 1].data += rng.normal(0.0, 2.0, hdul["SCI", 1].data.shape)
            if detector_pattern:
                # The same bad-pixel structure at the same detector pixels in
                # both exposures, as flat-field residuals and hot pixels are.
                fixed = np.random.default_rng(99).random(hdul["SCI", 1].data.shape)
                hdul["SCI", 1].data += np.where(fixed > 0.98, 40.0, 0.0)
            path = tmp_path / name
            hdul.writeto(path)
            paths.append(path)
        return paths

    def test_registered_frames_have_near_zero_residual(self, no_cr, tmp_path):
        _run(tmp_path, self._dithered_pair(tmp_path))
        manifest = _manifest(tmp_path)
        ref, other = manifest["frames"]
        assert ref["registration"]["reference"] is None
        assert other["registration"]["reference"] == ref["dir"]
        assert abs(other["registration"]["residual_dy_px"]) < 0.05
        assert abs(other["registration"]["residual_dx_px"]) < 0.05
        assert manifest["max_registration_residual_px"] < 0.05

    def test_misregistered_frame_residual_is_recovered(self, no_cr, tmp_path):
        # Second frame's data sits 2 px off in y from what its WCS claims —
        # a genuine registration error the manifest must report.
        _run(tmp_path, self._dithered_pair(tmp_path, offset_px=(2.0, 0.0)))
        manifest = _manifest(tmp_path)
        other = manifest["frames"][1]
        assert other["registration"]["residual_dy_px"] == pytest.approx(2.0, abs=0.05)
        assert abs(other["registration"]["residual_dx_px"]) < 0.05
        assert other["registration"]["n_registration_sources"] >= 10
        assert other["registration"]["residual_error_px"] < 0.05
        assert manifest["max_registration_residual_px"] == pytest.approx(
            np.hypot(
                other["registration"]["residual_dy_px"],
                other["registration"]["residual_dx_px"],
            )
        )

    def test_detector_fixed_structure_is_not_the_registration(self, no_cr, tmp_path):
        """PyAutoReduce#136: structure fixed to the detector moves with the
        dither on the sky; the old cutout correlation returned that (3, 2)."""
        _run(tmp_path, self._dithered_pair(tmp_path, detector_pattern=True))
        reg = _manifest(tmp_path)["frames"][1]["registration"]
        assert reg["residual_reliable"] is True
        assert abs(reg["residual_dy_px"]) < 0.1 and abs(reg["residual_dx_px"]) < 0.1

    def test_too_few_common_sources_is_unmeasured(self, no_cr, tmp_path, capsys):
        _run(tmp_path, self._dithered_pair(tmp_path, n_stars=0, detector_pattern=True))
        manifest = _manifest(tmp_path)
        assert manifest["max_registration_residual_px"] is None
        for e in manifest["frames"]:
            assert e["registration"]["residual_reliable"] is False
        assert manifest["frames"][1]["registration"]["residual_dy_px"] is None
        assert "UNMEASURED" in capsys.readouterr().out

    def test_registration_notice_printed(self, no_cr, tmp_path, capsys):
        # Deliberately loud during use (user request, issue #19) — pin it so
        # it isn't silently dropped until deliberately retired.
        _run(tmp_path, self._dithered_pair(tmp_path))
        out = capsys.readouterr().out
        assert "[frames] inter-exposure registration" in out
        assert "ABSOLUTE catalog alignment" in out
        assert "max relative residual" in out

    def test_header_solution_recorded(self, no_cr, tmp_path):
        path = tmp_path / "j8ccccccq_flc.fits"
        hdul = _frame_hdul(nchips=1)
        hdr = hdul["SCI", 1].header
        hdr["WCSNAME"] = "IDC_x-FIT_REL_GSC242"
        hdr["WCSTYPE"] = (
            "undistorted a posteriori solution relatively aligned to GSC242"
        )
        hdr["RMS_RA"] = 44.5
        hdr["RMS_DEC"] = 42.0
        hdr["NMATCHES"] = 30
        _paint_blob(hdul, 1, RA, DEC)
        hdul.writeto(path)
        _run(tmp_path, [path])
        reg = _manifest(tmp_path)["frames"][0]["registration"]
        assert reg["wcsname"] == "IDC_x-FIT_REL_GSC242"
        assert reg["rms_ra_mas"] == pytest.approx(44.5)
        assert reg["nmatches"] == 30
        assert reg["residual_dy_px"] == 0.0 and reg["reference"] is None


class TestLocalJacobian:
    """PyAutoReduce#134: the linear pixel-to-sky map and roll in the manifest."""

    @staticmethod
    def _wcs(roll_deg=0.0, sx=0.13567, sy=0.12141, skew_deg=0.4, mirrored=True, dec=DEC):
        """A distortion-free WCS from an explicit [[east/dx, east/dy], [north/dx, north/dy]]."""
        from astropy.wcs import WCS

        def axis(pa_deg):  # unit (east, north) at a position angle east of north
            return np.array([np.sin(np.radians(pa_deg)), np.cos(np.radians(pa_deg))])

        x_pa = roll_deg + (270.0 if mirrored else 90.0) + skew_deg
        jac = np.stack([sx * axis(x_pa), sy * axis(roll_deg)], axis=1)
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [RA, dec]
        wcs.wcs.crpix = [100.5, 100.5]
        wcs.wcs.cd = jac / 3600.0
        return wcs, jac

    @pytest.mark.parametrize("dec", [DEC, 60.0])
    @pytest.mark.parametrize("mirrored", [True, False])
    def test_known_map_is_recovered(self, mirrored, dec):
        wcs, truth = self._wcs(roll_deg=-16.96, mirrored=mirrored, dec=dec)
        jac, error = frames_mod.local_jacobian(wcs, 99.5, 99.5, (141, 141))
        assert jac == pytest.approx(truth, abs=1e-8)
        assert (np.linalg.det(jac) < 0) == mirrored
        assert error["within_radius"] < 1e-4 and error["cutout_corner"] < 1e-4

    def test_corner_offsets_match_astropy(self):
        """Independent of the code's own tangent plane: SkyCoord offsets at the cutout corners."""
        from astropy.coordinates import SkyCoord

        wcs, _ = self._wcs(roll_deg=31.0, dec=41.1)
        # Off the reference pixel, where the map differs from the CD matrix.
        x, y = 140.3, 61.8
        jac, _ = frames_mod.local_jacobian(wcs, x, y, (141, 141))
        dx, dy = np.array([[-70.0, 70.0, -70.0, 70.0], [-70.0, -70.0, 70.0, 70.0]])
        centre = SkyCoord(*wcs.pixel_to_world_values(x, y), unit="deg")
        corners = SkyCoord(*wcs.pixel_to_world_values(x + dx, y + dy), unit="deg")
        truth = np.stack([v.arcsec for v in centre.spherical_offsets_to(corners)])
        miss_px = np.linalg.inv(jac) @ (jac @ np.stack([dx, dy]) - truth)
        assert np.hypot(*miss_px).max() < 0.01

    def test_distortion_is_reported_not_hidden(self):
        from astropy.wcs import WCS

        wcs = WCS(_frame_hdul(sip=True)["SCI", 1].header)
        wcs.sip.a[2, 0] = wcs.sip.b[0, 2] = 1.0e-5  # u, v are zero at the target
        _, error = frames_mod.local_jacobian(wcs, 99.5, 99.5, (101, 101), radius_arcsec=1.0)
        assert error["radius_arcsec"] == 1.0
        # u**2 * 1e-5 along each axis: 20 px at 1 arcsec, 50 px at the corner.
        assert error["within_radius"] == pytest.approx(20.0 ** 2 * 1e-5, rel=0.02)
        assert error["cutout_corner"] == pytest.approx(np.hypot(0.025, 0.025), rel=0.02)

    @pytest.mark.parametrize("mirrored", [True, False])
    def test_roll_is_the_change_in_position_angle(self, mirrored):
        _, ref = self._wcs(roll_deg=10.0, mirrored=mirrored)
        _, jac = self._wcs(roll_deg=12.5, mirrored=mirrored)
        assert frames_mod.relative_roll_deg(jac, ref) == pytest.approx(2.5, abs=1e-9)
        assert frames_mod.relative_roll_deg(ref, jac) == pytest.approx(-2.5, abs=1e-9)

    def test_mirrored_frames_have_no_roll(self):
        _, ref = self._wcs(mirrored=True)
        _, jac = self._wcs(mirrored=False)
        assert frames_mod.relative_roll_deg(jac, ref) is None

    @pytest.mark.parametrize("skew_deg", [0.0, 5.0, -5.0])
    @pytest.mark.parametrize("mirrored", [True, False])
    def test_pixel_geometry_is_y_then_x(self, mirrored, skew_deg):
        """The scales are (y, x) whatever the roll or skew; only the skew moves the angle."""
        _, jac = self._wcs(roll_deg=31.0, skew_deg=skew_deg, mirrored=mirrored)
        geometry = frames_mod.pixel_geometry(jac)
        assert geometry["pixel_scales_arcsec"] == pytest.approx([0.12141, 0.13567])
        expected = 90.0 - skew_deg if mirrored else 90.0 + skew_deg
        assert geometry["pixel_axes_angle_deg"] == pytest.approx(expected)

    def test_manifest_fields(self, no_cr, tmp_path):
        """Two exposures, the second rolled by 3 deg: both fields land in every entry."""
        paths = []
        for i, roll in enumerate((0.0, 3.0)):
            hdul = _frame_hdul(nchips=1)
            hdul[0].header["ROOTNAME"] = f"j8pu42v{i}q"
            wcs, _ = self._wcs(roll_deg=roll, sx=0.05, sy=0.049, skew_deg=0.0)
            for ext in ("SCI", "ERR", "DQ"):
                for key in ("CDELT1", "CDELT2", "PC1_1", "PC1_2", "PC2_1", "PC2_2"):
                    hdul[ext, 1].header.remove(key, ignore_missing=True)
                for a in (1, 2):
                    for b in (1, 2):
                        hdul[ext, 1].header[f"CD{a}_{b}"] = wcs.wcs.cd[a - 1, b - 1]
            paths.append(tmp_path / f"j8pu42v{i}q_flc.fits")
            hdul.writeto(paths[-1])
        _run(tmp_path, paths)
        manifest = _manifest(tmp_path)
        assert manifest["version"] == 7 and "jacobian_note" in manifest
        assert "not for loading" in manifest["native_scale_note"]
        assert "skewed" in manifest["pixel_scales_note"]
        for e in manifest["frames"]:
            assert e["pixel_scales_arcsec"] == pytest.approx([0.049, 0.05])  # (y, x)
            assert e["pixel_axes_angle_deg"] == pytest.approx(90.0, abs=1e-3)
        ref, other = (e["registration"] for e in manifest["frames"])
        assert ref["roll_deg"] == 0.0
        assert other["roll_deg"] == pytest.approx(3.0, abs=1e-5)
        assert np.hypot(*np.array(ref["jacobian_arcsec_per_px"])) == pytest.approx([0.05, 0.049])
        assert ref["jacobian_error_px"]["cutout_corner"] < 0.01


class TestFramePsf:
    def test_insufficient_stars_is_recorded_not_fatal(self, no_cr, tmp_path, capsys):
        # A starless frame ships its data products, records the PSF outcome,
        # and says so loudly — it must not hard-stop the reduction.
        fragment = _run(tmp_path, [_write_exposure(tmp_path, nchips=1)])
        entry = _manifest(tmp_path)["frames"][0]
        assert entry["psf"]["method"] == "none"
        assert "usable stars" in entry["psf"]["reason"]
        chip_dir = tmp_path / "out" / "frames" / "j8pu42vlq_chip1"
        assert not (chip_dir / "psf.fits").exists()
        assert fragment["n_frames_with_psf"] == 0
        assert "per-frame ePSF NOT viable" in capsys.readouterr().out

    def test_peak_max_native_units(self):
        from autoreduce.psf.frame_epsf import _native_peak_max
        from autoreduce.psf.stars import StarSelection

        adapter = instruments.get("acs_wfc")
        selection = StarSelection()
        cap = selection.saturation_fraction * adapter.saturation_dn
        assert _native_peak_max("ELECTRONS", 522.0, adapter, selection) == (
            pytest.approx(cap)
        )
        assert _native_peak_max("ELECTRONS/S", 500.0, adapter, selection) == (
            pytest.approx(cap / 500.0)
        )
        with pytest.raises(ValueError, match="EXPTIME"):
            _native_peak_max("ELECTRONS/S", 0.0, adapter, selection)
        with pytest.raises(ValueError, match="BUNIT"):
            _native_peak_max("COUNTS", 522.0, adapter, selection)

    def test_starry_frame_builds_native_epsf(self, no_cr, tmp_path):
        # A frame with a usable star field gets psf.fits/psf_full.fits on
        # its native pixel grid, with tier-1 diagnostics in the manifest.
        rng = np.random.default_rng(3)
        hdul = _frame_hdul(nchips=1, shape=(400, 400))
        hdr = hdul["SCI", 1].header
        # Star ring outside the target-exclusion radius (50 px), inside the
        # edge margin (46 px), separated by > 25 px.
        sci = hdul["SCI", 1].data
        yy, xx = np.mgrid[0 : sci.shape[0], 0 : sci.shape[1]]
        n_stars = 12
        for k in range(n_stars):
            ang = 2.0 * np.pi * k / n_stars
            r = 90.0 + 20.0 * (k % 2)
            cy, cx = 199.5 + r * np.sin(ang), 199.5 + r * np.cos(ang)
            sci += 5000.0 * np.exp(
                -(((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 1.5**2))
            )
        sci += rng.normal(0.0, 2.0, sci.shape)
        path = tmp_path / "j8pu42vlq_flc.fits"
        hdul.writeto(path)

        fragment = _run(tmp_path, [path])
        entry = _manifest(tmp_path)["frames"][0]
        assert entry["psf"]["method"] == "epsf-frame-tier1"
        assert entry["psf"]["n_stars_used"] >= 8
        assert fragment["n_frames_with_psf"] == 1

        from astropy.io import fits

        chip_dir = tmp_path / "out" / "frames" / "j8pu42vlq_chip1"
        psf = fits.getdata(chip_dir / "psf.fits").astype(float)
        assert psf.shape == (21, 21)
        assert psf.sum() == pytest.approx(1.0, abs=1e-4)
        assert (
            tmp_path / "out" / "frames" / "j8pu42vlq_chip1" / "psf_full.fits"
        ).exists()

    def test_dq_flagged_spike_is_patched_away(self, no_cr, tmp_path):
        # A CR-like flagged spike is local-median patched out of the
        # estimator's working image — it must not enter the star list, and
        # the patch is recorded in the diagnostics.
        from autoreduce.psf.frame_epsf import build_frame_epsf

        hdul = _frame_hdul(nchips=1, shape=(400, 400))
        sci = hdul["SCI", 1].data
        cy, cx = 289, 199
        sci[cy - 1 : cy + 2, cx - 1 : cx + 2] += 30000.0
        hdul["DQ", 1].data[cy - 1 : cy + 2, cx - 1 : cx + 2] = 4096
        psf, psf_full, diag = build_frame_epsf(
            hdul, 1, _spec(), instruments.get("acs_wfc")
        )
        assert psf is None
        assert diag["method"] == "none"
        assert diag["n_candidates"] == 0
        assert diag["n_patched_pixels"] == 9
        assert diag["cr_screen"] == "DQ-patched"


class TestUpTheRampFrameSaturation:
    """Native-frame star selection on up-the-ramp detectors (#111, Astra
    finding 4): saturation from the frame's DQ, not full well / EXPTIME."""

    @staticmethod
    def _ir_frame(sat_dq_at=None):
        hdul = _frame_hdul(
            nchips=1, bunit="ELECTRONS/S", exptime=599.0, mdrizsky=0.0,
            sci_value=0.0, err_value=1.0, shape=(300, 300),
        )
        rng = np.random.default_rng(7)
        yy, xx = np.mgrid[0:300, 0:300]
        sci = rng.normal(size=(300, 300))
        # (x, y, peak e-/s): two bright ramp-fitted stars far above the
        # 0.7 * 78000 / 599 = 91 e-/s rate cut, one faint star below it.
        stars = [(200.3, 200.6, 2000.0), (200.2, 80.4, 1500.0), (80.7, 200.1, 60.0)]
        for x0, y0, peak in stars:
            sci += peak * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * 1.1**2))
        hdul["SCI", 1].data = sci
        if sat_dq_at is not None:
            hdul["DQ", 1].data[sat_dq_at[1], sat_dq_at[0]] = 256
        return hdul, stars

    @staticmethod
    def _found_xy(found):
        return np.column_stack([np.asarray(found["xcentroid"]), np.asarray(found["ycentroid"])])

    def test_bright_unsaturated_ramp_star_is_kept(self):
        from autoreduce.psf.frame_epsf import _prepare_frame

        hdul, stars = self._ir_frame()
        _w, _e, found, *_ = _prepare_frame(hdul, 1, _spec(), instruments.get("wfc3_ir"))
        xy = self._found_xy(found)
        for x0, y0, _peak in stars:
            assert np.hypot(xy[:, 0] - x0, xy[:, 1] - y0).min() < 1.0
        assert found.meta["saturation"]["method"] == "frame_dq"
        assert found.meta["saturation"]["n_removed_by_saturation_cut"] == 0

    def test_saturation_dq_bit_rejects_the_star(self):
        from autoreduce.psf.frame_epsf import _prepare_frame

        # Bit 256 on a diagonal neighbour of the second star's centre.
        hdul, stars = self._ir_frame(sat_dq_at=(201, 81))
        _w, _e, found, *_ = _prepare_frame(hdul, 1, _spec(), instruments.get("wfc3_ir"))
        xy = self._found_xy(found)
        d = [np.hypot(xy[:, 0] - x0, xy[:, 1] - y0).min() for x0, y0, _p in stars]
        assert d[0] < 1.0 and d[2] < 1.0
        assert d[1] > 5.0
        assert found.meta["saturation"]["n_removed_by_saturation_cut"] == 1

    def test_ccd_keeps_the_full_well_rate_cut(self):
        from autoreduce.psf.frame_epsf import _prepare_frame

        hdul, stars = self._ir_frame()
        _w, _e, found, *_ = _prepare_frame(hdul, 1, _spec(), instruments.get("acs_wfc"))
        assert found.meta["saturation"]["method"] == "rate_cut"
        xy = self._found_xy(found)
        # ACS cap 0.7 * 80000 / 599 = 93 e-/s: only the faint star survives.
        assert len(xy) == 1 and np.hypot(xy[0, 0] - 80.7, xy[0, 1] - 200.1) < 1.0


class TestPsfFromFrames:
    def _starry_exposure(self, tmp_path):
        hdul = _frame_hdul(nchips=1, shape=(400, 400))
        sci = hdul["SCI", 1].data
        yy, xx = np.mgrid[0 : sci.shape[0], 0 : sci.shape[1]]
        for k in range(12):
            ang = 2.0 * np.pi * k / 12
            r = 90.0 + 20.0 * (k % 2)
            cy, cx = 199.5 + r * np.sin(ang), 199.5 + r * np.cos(ang)
            sci += 5000.0 * np.exp(
                -(((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 1.5**2))
            )
        sci += np.random.default_rng(3).normal(0.0, 2.0, sci.shape)
        # The default WCS puts the target at (99.5, 99.5) — on-chip, as the
        # combination requires.
        path = tmp_path / "j8pu42vlq_flc.fits"
        hdul.writeto(path)
        return path, hdul["SCI", 1].header

    def test_drop_convolve_preserves_flux_and_widens(self):
        from autoreduce.psf.frame_combine import _drop_convolve

        kernel = np.zeros((31, 31))
        yy, xx = np.mgrid[0:31, 0:31]
        kernel = np.exp(-(((yy - 15) ** 2 + (xx - 15) ** 2) / (2.0 * 1.5**2)))
        kernel /= kernel.sum()
        out = _drop_convolve(kernel, pixfrac=0.8)
        assert out.sum() == pytest.approx(1.0, abs=1e-8)

        # Second moment grows by the box variance pixfrac^2/12 per axis.
        def var_y(k):
            return float((k * (yy - 15) ** 2).sum() / k.sum())

        assert var_y(out) - var_y(kernel) == pytest.approx(0.8**2 / 12.0, rel=0.05)

    def test_local_jacobian_scale(self):
        from astropy.wcs import WCS
        from autoreduce.psf.frame_combine import _local_jacobian

        def tan_wcs(scale_deg):
            w = WCS(naxis=2)
            w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
            w.wcs.crval = [RA, DEC]
            w.wcs.crpix = [100.5, 100.5]
            w.wcs.cdelt = [-scale_deg, scale_deg]
            return w

        frame = tan_wcs(0.05 / 3600.0)
        mosaic = tan_wcs(0.10 / 3600.0)  # 2x coarser
        jac = _local_jacobian(frame, (99.5, 99.5), mosaic)
        assert jac == pytest.approx(0.5 * np.eye(2), abs=1e-6)

    def test_combined_psf_identity_geometry(self, no_cr, tmp_path):
        # Mosaic grid == frame grid: the combination reduces to the (drop-
        # convolved) frame ePSF — normalized, centred, method recorded.
        from autoreduce.psf.frame_combine import combined_mosaic_psf

        path, hdr = self._starry_exposure(tmp_path)
        psf, psf_full, diag = combined_mosaic_psf(
            [path], _spec(), instruments.get("acs_wfc"), hdr
        )
        assert diag["method"] == "epsf-frames-combined"
        assert diag["n_frames_combined"] == 1
        assert diag["frames"][0]["weight_exptime"] == pytest.approx(500.0)
        assert psf.shape == (21, 21)
        assert psf.sum() == pytest.approx(1.0, abs=1e-4)
        peak = np.unravel_index(np.argmax(psf), psf.shape)
        assert peak == (10, 10)

    def test_no_viable_frames_is_loud(self, no_cr, tmp_path):
        from autoreduce.psf.frame_combine import combined_mosaic_psf

        path = _write_exposure(tmp_path, nchips=1)  # starless
        from astropy.io import fits

        hdr = fits.open(path)["SCI", 1].header
        with pytest.raises(ValueError, match="no frame yields"):
            combined_mosaic_psf([path], _spec(), instruments.get("acs_wfc"), hdr)

    def test_non_hst_guard_covers_psf_from_frames(self, tmp_path):
        from autoreduce import pipeline as pipeline_mod

        spec = TargetSpec(
            name="t", ra=RA, dec=DEC, instrument="nirc2_narrow", psf_from_frames=True
        )
        with pytest.raises(ValueError, match="HST and JWST only"):
            pipeline_mod.reduce_target(
                spec, cache_root=tmp_path / "c", output_root=tmp_path / "o"
            )

    def test_spec_default_off(self):
        assert TargetSpec(name="t", ra=RA, dec=DEC).psf_from_frames is False


def _jwst_hdul(bunit="MJy/sr", xposure=515.4, bkglevel=0.21, shape=(200, 200)):
    """Synthetic JWST _cal/_crf-shaped file: no ROOTNAME, XPOSURE exposure
    time, single SCI/ERR/DQ (EXTVER 1), MJy/sr units, skymatch BKGLEVEL."""
    from astropy.io import fits
    from astropy.wcs import WCS

    primary = fits.PrimaryHDU()
    primary.header["XPOSURE"] = xposure
    primary.header["EFFEXPTM"] = xposure
    primary.header["INSTRUME"] = "NIRCAM"
    primary.header["TELESCOP"] = "JWST"
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [RA, DEC]
    wcs.wcs.crpix = [100.5, 100.5]
    wcs.wcs.cdelt = [-0.063 / 3600.0, 0.063 / 3600.0]
    hdr = wcs.to_header()
    hdr["BUNIT"] = bunit
    hdr["BKGLEVEL"] = bkglevel
    sci = np.full(shape, 0.75)
    err = np.full(shape, 0.02)
    dq = np.zeros(shape, dtype=np.int32)
    return fits.HDUList(
        [
            primary,
            fits.ImageHDU(data=sci, header=hdr, name="SCI", ver=1),
            fits.ImageHDU(data=err, header=hdr.copy(), name="ERR", ver=1),
            fits.ImageHDU(data=dq, header=hdr.copy(), name="DQ", ver=1),
        ]
    )


@pytest.mark.usefixtures("no_stpsf")
class TestJwstFrames:
    def _run_jwst(
        self,
        tmp_path,
        hdul,
        name="jw01727043001_02101_00001_nrcb1_crf.fits",
        driz_cr_run=True,
    ):
        path = tmp_path / name
        hdul.writeto(path)
        spec = TargetSpec(
            name="t",
            ra=RA,
            dec=DEC,
            cutout_shape=(51, 51),
            instrument="nircam_lw",
            frame_products=True,
        )
        return frames_mod.package_frame_products(
            [path],
            spec,
            instruments.get("nircam_lw"),
            tmp_path / "out",
            driz_cr_run=driz_cr_run,
            source_note="image3 _crf products (outlier-flagged, tweakreg WCS)",
        )

    def test_native_units_kept_and_recorded(self, no_cr, tmp_path):
        from astropy.io import fits

        fragment = self._run_jwst(tmp_path, _jwst_hdul())
        assert fragment["data_units"] == "MJy/sr"
        manifest = _manifest(tmp_path)
        assert manifest["data_units"] == "MJy/sr"
        entry = manifest["frames"][0]
        assert entry["unit_conversion"] == "none (native MJy/sr)"
        # rootname derived from the filename stem (no ROOTNAME keyword).
        assert entry["dir"] == "jw01727043001_02101_00001_nrcb1_chip1"
        chip_dir = tmp_path / "out" / "frames" / entry["dir"]
        with fits.open(chip_dir / "data.fits") as h:
            assert h[0].header["BUNIT"] == "MJy/sr"
            # 0.75 MJy/sr − 0.21 BKGLEVEL, no exptime division
            assert h[0].data[20, 20] == pytest.approx(0.54)
        assert entry["sky_subtracted"] == pytest.approx(0.21)
        assert entry["sky_keyword"] == "BKGLEVEL"
        assert entry["exptime"] == pytest.approx(515.4)

    def test_dq_policy_do_not_use_only(self, no_cr, tmp_path):
        from astropy.io import fits

        hdul = _jwst_hdul()
        # JUMP_DET (4) alone = good data (CR removed at ramp level);
        # DO_NOT_USE (1, e.g. set by image3 outlier_detection) = bad.
        hdul["DQ", 1].data[95, 95] = 4
        hdul["DQ", 1].data[105, 105] = 1 | 4
        fragment = self._run_jwst(tmp_path, hdul)
        entry = _manifest(tmp_path)["frames"][0]
        chip_dir = tmp_path / "out" / "frames" / entry["dir"]
        noise = fits.getdata(chip_dir / "noise_map.fits").astype(float)
        dq = fits.getdata(chip_dir / "dq.fits")
        jump_only = np.argwhere(dq == 4)
        do_not_use = np.argwhere((dq & 1) != 0)
        assert len(jump_only) == 1 and len(do_not_use) == 1
        y, x = jump_only[0]
        assert noise[y, x] < 1.0  # good pixel keeps its ERR
        y, x = do_not_use[0]
        assert noise[y, x] == pytest.approx(1.0e8)
        assert entry["n_masked_pixels"] == 1
        semantics = _manifest(tmp_path)["dq_semantics"]
        assert "DO_NOT_USE" in semantics["1"]
        assert "good data" in semantics["4"]

    def test_cr_method_and_source_recorded(self, no_cr, tmp_path):
        fragment = self._run_jwst(tmp_path, _jwst_hdul())
        assert "ramp-jump" in fragment["cr_method"]["method"]
        assert fragment["cr_method"]["model"] is None
        manifest = _manifest(tmp_path)
        assert manifest["source"].startswith("image3 _crf")
        assert manifest["version"] == 7

    def test_mjy_sr_peak_max_is_none(self):
        from autoreduce.psf.frame_epsf import _native_peak_max
        from autoreduce.psf.stars import StarSelection

        assert (
            _native_peak_max(
                "MJy/sr", 515.4, instruments.get("nircam_lw"), StarSelection()
            )
            is None
        )

    def test_mixed_units_is_loud(self, no_cr, tmp_path):
        from astropy.io import fits

        p1 = tmp_path / "jw0001_nrcb1_crf.fits"
        _jwst_hdul().writeto(p1)
        hdul2 = _jwst_hdul(bunit="ELECTRONS")
        p2 = tmp_path / "jw0002_nrcb1_crf.fits"
        hdul2.writeto(p2)
        spec = TargetSpec(
            name="t",
            ra=RA,
            dec=DEC,
            cutout_shape=(51, 51),
            instrument="nircam_lw",
            frame_products=True,
        )
        with pytest.raises(ValueError, match="heterogeneous"):
            frames_mod.package_frame_products(
                [p1, p2],
                spec,
                instruments.get("nircam_lw"),
                tmp_path / "out",
                driz_cr_run=True,
            )


class TestRegistrationReliability:
    def test_heavily_masked_pairs_flagged_and_excluded(self, no_cr, tmp_path, capsys):
        # Both frames' cutouts hang mostly off-chip (JWST-style edge dithers)
        # and the exposures hold one source: the residual is unmeasured and
        # the headline max an honest None.
        from astropy.io import fits
        from astropy.wcs import WCS

        paths = []
        for name, crpix_shift in (
            ("j8aaaaaaq_flc.fits", (0.0, 0.0)),
            ("j8bbbbbbq_flc.fits", (3.0, 2.0)),
        ):
            hdul = _frame_hdul(nchips=1, sci_value=40.0)
            hdul[0].header["ROOTNAME"] = name.split("_")[0]
            hdr = hdul["SCI", 1].header
            hdr["CRPIX1"] += crpix_shift[1]
            hdr["CRPIX2"] += crpix_shift[0]
            _paint_blob(hdul, 1, RA, DEC)
            rng = np.random.default_rng(len(paths))
            hdul["SCI", 1].data += rng.normal(0.0, 2.0, hdul["SCI", 1].data.shape)
            paths.append(tmp_path / name)
            hdul.writeto(paths[-1])
        # Aim the cutout near the chip corner: most of it is off-chip.
        with fits.open(paths[0]) as hdul:
            ra, dec = WCS(hdul["SCI", 1].header).pixel_to_world_values(3.0, 3.0)
        spec = TargetSpec(
            name="t",
            ra=float(ra),
            dec=float(dec),
            cutout_shape=(51, 51),
            frame_products=True,
        )
        _run(tmp_path, paths, spec=spec)
        manifest = _manifest(tmp_path)
        assert manifest["max_registration_residual_px"] is None
        assert all(
            e["registration"]["residual_reliable"] is False for e in manifest["frames"]
        )
        assert "UNMEASURED" in capsys.readouterr().out

    def test_clean_pair_is_reliable(self, no_cr, tmp_path):
        # The existing well-covered dithered pair: reliable flags set, and
        # the headline max is numeric.
        pair = TestRegistration()._dithered_pair(tmp_path)
        _run(tmp_path, pair)
        manifest = _manifest(tmp_path)
        assert manifest["max_registration_residual_px"] is not None
        assert all(
            e["registration"]["residual_reliable"] is True for e in manifest["frames"]
        )


class TestStpsfTier2b:
    def _starless_jwst(self, tmp_path):
        hdul = _jwst_hdul()
        hdul[0].header["DETECTOR"] = "NRCB1"
        path = tmp_path / "jw0009_nrcb1_crf.fits"
        hdul.writeto(path)
        return path

    def test_jwst_fallback_to_stpsf_model(self, no_cr, monkeypatch, tmp_path):
        from autoreduce.psf import frame_epsf, stpsf_model

        kernel21 = np.zeros((21, 21))
        kernel21[10, 10] = 1.0
        kernel61 = np.zeros((61, 61))
        kernel61[30, 30] = 1.0

        def fake_model(primary, target_xy, spec, adapter, det_shape=None):
            assert primary["DETECTOR"] == "NRCB1"
            return (
                kernel21,
                kernel61,
                {
                    "method": "stpsf-tier2b",
                    "detector": "NRCB1",
                    "detector_position": list(target_xy),
                    "caveat": "model-PSF fallback",
                },
            )

        monkeypatch.setattr(stpsf_model, "model_frame_psf", fake_model)
        from astropy.io import fits

        path = self._starless_jwst(tmp_path)
        with fits.open(path) as hdul:
            psf, psf_full, diag = frame_epsf.build_frame_epsf(
                hdul, 1, _spec(instrument="nircam_lw"), instruments.get("nircam_lw")
            )
        assert diag["method"] == "stpsf-tier2b"
        assert "usable stars" in diag["tier1_reason"]
        assert psf.shape == (21, 21) and psf_full.shape == (61, 61)

    def test_missing_stpsf_recorded_not_fatal(self, no_cr, monkeypatch, tmp_path):
        import sys

        from astropy.io import fits
        from autoreduce.psf import frame_epsf

        monkeypatch.setitem(sys.modules, "stpsf", None)
        path = self._starless_jwst(tmp_path)
        with fits.open(path) as hdul:
            psf, psf_full, diag = frame_epsf.build_frame_epsf(
                hdul, 1, _spec(instrument="nircam_lw"), instruments.get("nircam_lw")
            )
        assert psf is None
        assert diag["method"] == "none"
        assert "unavailable" in diag["tier2b"]
        assert "usable stars" in diag["reason"]

    def test_hst_starless_stays_none(self, no_cr, tmp_path):
        from astropy.io import fits
        from autoreduce.psf import frame_epsf

        path = _write_exposure(tmp_path, nchips=1)
        with fits.open(path) as hdul:
            psf, _, diag = frame_epsf.build_frame_epsf(
                hdul, 1, _spec(), instruments.get("acs_wfc")
            )
        assert psf is None
        assert diag["method"] == "none"
        assert "tier2b" not in diag


class TestKeckFrames:
    def _prepared_frame(
        self, tmp_path, name, dy=0.0, dx=0.0, spike=None, shape=(200, 200), mjd=55376.44
    ):
        """Prepared-NIRC2-like frame: single HDU, ELECTRONS, sky-subtracted,
        NaN bad pixels, per-frame facts in the header. A Gaussian blob sits
        at frame centre + (dy, dx) so the recorded offsets are truth."""
        from astropy.io import fits

        yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
        cy, cx = (shape[0] - 1) / 2.0 + dy, (shape[1] - 1) / 2.0 + dx
        frame = 3000.0 * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 3.0**2)))
        frame += np.random.default_rng(hash(name) % 2**32).normal(0, 12.0, shape)
        frame[5, 5] = np.nan  # a bad pixel
        if spike is not None:
            frame[spike] += 30000.0
        header = fits.Header()
        header["ITIME"] = 60.0
        header["COADDS"] = 1
        header["MJD-OBS"] = mjd
        header["SAMPMODE"] = 3
        header["MULTISAM"] = 16
        header["SKYLEV"] = 1500.0
        # Identity distortion tables, shared by all frames.
        for key, fname in (("DISTX", "dist_x.fits"), ("DISTY", "dist_y.fits")):
            p = tmp_path / fname
            if not p.exists():
                fits.PrimaryHDU(np.zeros(shape, dtype=np.float32)).writeto(p)
            header[key] = str(p)
        path = tmp_path / name
        fits.PrimaryHDU(frame.astype(np.float32), header=header).writeto(path)
        return path

    def _run_keck(
        self,
        tmp_path,
        spike=None,
        psf_frames=(),
        psf_mjds=(),
        psf_record=None,
        target_offset=(0.0, 0.0),
    ):
        from astropy.io import fits
        from astropy.wcs import WCS
        from autoreduce.package import keck_frames as keck_mod

        offsets = [(0.0, 0.0), (3.0, -2.0)]
        paths = [
            self._prepared_frame(tmp_path, "N2.1_prep.fits", 0.0, 0.0),
            self._prepared_frame(
                tmp_path, "N2.2_prep.fits", 3.0, -2.0, spike=spike, mjd=55376.45
            ),
        ]
        # Mosaic: the blob at the grid centre, cps units, WCS TAN at target.
        shape = (240, 240)
        yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
        cy = cx = (shape[0] - 1) / 2.0
        mosaic = (3000.0 / 60.0) * np.exp(
            -(((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 3.0**2))
        )
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [RA, DEC]
        # The blob is the target, unless target_offset moves the target
        # (dy, dx) pixels off it.
        wcs.wcs.crpix = [cx + 1.0 + target_offset[1], cy + 1.0 + target_offset[0]]
        scale_deg = 0.009942 / 3600.0
        wcs.wcs.cd = [[-scale_deg, 0.0], [0.0, scale_deg]]
        hdr = wcs.to_header()
        sci_path = tmp_path / "mosaic_sci.fits"
        fits.PrimaryHDU(mosaic.astype(np.float32), header=hdr).writeto(sci_path)
        # Mapping constants: frame centre -> mosaic centre for offset (0,0):
        # mosaic = (frame - offset - origin) * 1.0, so origin places the
        # frame centre at the mosaic centre.
        origin = ((200 - 1) / 2.0 - cy, (200 - 1) / 2.0 - cx)
        drizzle_prov = {
            "registration_offsets_native_pix": offsets,
            "origin": list(origin),
            "scale_ratio": 1.0,
            "sci_path": str(sci_path),
            "distortion_files": ["dist_x.fits", "dist_y.fits"],
        }
        spec = TargetSpec(
            name="t",
            ra=RA,
            dec=DEC,
            cutout_shape=(51, 51),
            instrument="nirc2_narrow",
            final_scale=0.009942,
            frame_products=True,
        )
        return keck_mod.package_keck_frame_products(
            paths,
            spec,
            instruments.get("nirc2_narrow"),
            tmp_path / "out",
            drizzle_prov=drizzle_prov,
            psf_star_frames=list(psf_frames),
            psf_star_mjds=list(psf_mjds),
            psf_record=psf_record or {},
        )

    def test_frames_packaged_with_offset_registration(self, tmp_path):
        from astropy.io import fits

        fragment = self._run_keck(tmp_path)
        assert fragment["n_frames"] == 2
        manifest = _manifest(tmp_path)
        e2 = manifest["frames"][1]
        assert e2["registration"]["offset_dy_px"] == pytest.approx(3.0)
        assert e2["registration"]["offset_dx_px"] == pytest.approx(-2.0)
        assert e2["registration"]["jacobian_arcsec_per_px"] is None  # untrusted WCS (#134)
        assert e2["registration"]["roll_deg"] is None
        assert e2["pixel_scales_arcsec"] is None and e2["pixel_axes_angle_deg"] is None
        assert "not for loading" in manifest["native_scale_note"]
        assert e2["sky_subtracted_e"] == pytest.approx(1500.0)
        assert manifest["data_units"] == "ELECTRONS/S"
        # The blob lands centred in every stamp: offsets undone correctly.
        for e in manifest["frames"]:
            data = fits.getdata(
                tmp_path / "out" / "frames" / e["dir"] / "data.fits"
            ).astype(float)
            peak = np.unravel_index(np.argmax(data), data.shape)
            # Half-pixel centring ambiguity: the discrete peak may land on
            # either neighbour of the true (fractional) centre.
            assert abs(peak[0] - 25) <= 1 and abs(peak[1] - 25) <= 1
            # cps conversion: ~3000 e- / 60 s at the blob peak
            assert data[peak] == pytest.approx(50.0, rel=0.06)

    def test_target_pixel_is_x_then_y(self, tmp_path):
        from astropy.io import fits

        # Off the blob by a different amount in each axis, whole and
        # fractional, so a swapped pair fails.
        dy, dx = 4.3, -7.1
        self._run_keck(tmp_path, target_offset=(dy, dx))
        manifest = _manifest(tmp_path)
        for e in manifest["frames"]:
            data = fits.getdata(tmp_path / "out" / "frames" / e["dir"] / "data.fits")
            yy, xx = np.mgrid[0 : data.shape[0], 0 : data.shape[1]]
            core = np.where(data > 0.1 * data.max(), data, 0.0).astype(float)
            blob_y = (yy * core).sum() / core.sum()
            blob_x = (xx * core).sum() / core.sum()
            assert e["target_pixel"][0] == pytest.approx(blob_x + dx, abs=0.05)
            assert e["target_pixel"][1] == pytest.approx(blob_y + dy, abs=0.05)
        assert manifest["version"] == 7  # the version that changed the order

    def test_outlier_pass_flags_cr(self, tmp_path):
        from astropy.io import fits

        # Spike inside frame 2's stamp: frame centre offset (3,-2), stamp
        # spans centre±25 in frame coords.
        fragment = self._run_keck(tmp_path, spike=(105, 90))
        manifest = _manifest(tmp_path)
        e2 = manifest["frames"][1]
        assert e2["n_outlier_pixels"] >= 1
        mask = fits.getdata(
            tmp_path / "out" / "frames" / e2["dir"] / "outlier_mask.fits"
        )
        assert mask.sum() >= 1
        noise = fits.getdata(
            tmp_path / "out" / "frames" / e2["dir"] / "noise_map.fits"
        ).astype(float)
        assert noise.max() == pytest.approx(rms_masked := 1.0e8, rel=1e-3)

    def test_psf_stamp_epoch_matched(self, tmp_path):
        from astropy.io import fits

        yy, xx = np.mgrid[0:200, 0:200]
        star = 5.0e4 * np.exp(
            -(((yy - 99.0) ** 2 + (xx - 101.0) ** 2) / (2.0 * 2.0**2))
        )
        fragment = self._run_keck(
            tmp_path,
            psf_frames=[star],
            psf_mjds=[55376.4391],
            psf_record={"candidates": [{"epoch": 0, "mjd_start": 55376.4391}]},
        )
        assert fragment["n_frames_with_psf"] == 2
        e = _manifest(tmp_path)["frames"][0]
        assert e["psf"]["method"].startswith("tier-A star frame stamp")
        assert e["psf"]["psf_provisional"] is True
        psf = fits.getdata(tmp_path / "out" / "frames" / e["dir"] / "psf.fits").astype(
            float
        )
        assert psf.shape == (21, 21)
        assert psf.sum() == pytest.approx(1.0, abs=1e-4)

    def test_no_accepted_epoch_recorded(self, tmp_path):
        fragment = self._run_keck(tmp_path)
        assert fragment["n_frames_with_psf"] == 0
        e = _manifest(tmp_path)["frames"][0]
        assert e["psf"]["method"] == "none"

    def test_psf_from_frames_stays_hst_jwst(self, tmp_path):
        from autoreduce import pipeline as pipeline_mod

        spec = TargetSpec(
            name="t", ra=RA, dec=DEC, instrument="nirc2_narrow", psf_from_frames=True
        )
        with pytest.raises(ValueError, match="HST and JWST only"):
            pipeline_mod.reduce_target(
                spec, cache_root=tmp_path / "c", output_root=tmp_path / "o"
            )


class TestStarredFrameBackend:
    """Tier-1b native-pixel STARRED frame back-end (psf_backend='starred', #41).

    The star selection and delivery are shared with the mosaic back-end and
    exercised there; here we cover the frame plumbing — the shared preprocessing
    exposes an ERR array, and selecting the back-end without the optional extra
    is a loud hard stop (never a silent fall-through to the photutils Tier-1)."""

    def test_prepare_frame_exposes_err_and_context(self, tmp_path):
        from astropy.io import fits

        from autoreduce.psf.frame_epsf import _prepare_frame

        path = _write_exposure(tmp_path, nchips=1)
        with fits.open(path) as hdul:
            work, err, found, n_patched, primary, target_xy, det_shape = _prepare_frame(
                hdul, 1, _spec(), instruments.get("acs_wfc")
            )
        assert err is not None and err.shape == work.shape  # STARRED noise source
        assert det_shape == work.shape
        assert len(target_xy) == 2 and n_patched >= 0

    def test_frame_backend_missing_extra_is_hard_stop(self, tmp_path):
        try:
            import starred  # noqa: F401
        except ImportError:
            from astropy.io import fits

            from autoreduce.psf.starred_epsf import (
                StarredUnavailableError,
                build_starred_frame_epsf,
            )

            path = _write_exposure(tmp_path, nchips=1)
            with fits.open(path) as hdul:
                with pytest.raises(StarredUnavailableError, match="not installed"):
                    build_starred_frame_epsf(
                        hdul, 1, _spec(), instruments.get("acs_wfc")
                    )
        else:
            pytest.skip("starred installed; guard path not exercised")

    def test_dispatch_routes_to_starred_backend(self, tmp_path):
        # _frame_psf must honour spec.psf_backend='starred'; with the extra
        # absent that surfaces as the loud StarredUnavailableError, proving the
        # route (a photutils fall-through would instead build or return None).
        try:
            import starred  # noqa: F401
        except ImportError:
            from astropy.io import fits

            from autoreduce.psf.starred_epsf import StarredUnavailableError

            path = _write_exposure(tmp_path, nchips=1)
            with fits.open(path) as hdul:
                with pytest.raises(StarredUnavailableError):
                    frames_mod._frame_psf(
                        hdul,
                        1,
                        _spec(psf_backend="starred"),
                        instruments.get("acs_wfc"),
                        tmp_path,
                    )
        else:
            pytest.skip("starred installed; guard path not exercised")


class _Gaussian:
    """A library-model stand-in: a unit-flux Gaussian, wider to the right of the chip."""

    def evaluate(self, x, y, flux, x_0, y_0):
        sigma = 1.0 + 0.001 * x_0
        r2 = (np.asarray(x) - x_0) ** 2 + (np.asarray(y) - y_0) ** 2
        return flux * np.exp(-0.5 * r2 / sigma**2) / (2 * np.pi * sigma**2)


class TestLibraryFramePsf:
    """The STScI library PSF as the frame PSF (PyAutoReduce#138)."""

    def test_kernels(self):
        from autoreduce.psf.stdpsf import frame_kernels

        psf, full, fine = frame_kernels(_Gaussian(), 100.3, 50.7, (21, 21), (31, 31))
        assert psf.shape == (21, 21) and full.shape == (31, 31) and fine.shape == (99, 99)
        for k in (psf, full, fine):
            assert k.sum() == pytest.approx(1.0)
            assert np.unravel_index(k.argmax(), k.shape) == tuple(s // 2 for s in k.shape)
        # Every fourth fine sample from the centre is the native kernel.
        native = fine[49 - 40 : 49 + 41 : 4, 49 - 40 : 49 + 41 : 4]
        assert np.allclose(native / native.sum(), psf, atol=1e-7)

    def test_written_from_the_library_model(self, no_cr, tmp_path):
        from astropy.io import fits

        exposure = _write_exposure(tmp_path)
        frames_mod.package_frame_products(
            [exposure], _spec(), instruments.get("acs_wfc"), tmp_path / "out",
            driz_cr_run=True, library_models={"j8pu42vlq_1": _Gaussian()},
        )
        with_model, without = (e["psf"] for e in _manifest(tmp_path)["frames"])
        assert with_model["method"] == "stdpsf-frame"
        assert with_model["detector_xy"] == pytest.approx([99.5, 99.5], abs=0.01)
        chip = tmp_path / "out" / "frames" / "j8pu42vlq_chip1"
        assert fits.getheader(chip / with_model["oversampled_file"])["OVERSAMP"] == 4
        assert fits.getdata(chip / "psf.fits").sum() == pytest.approx(1.0)
        # No model for a chip: the frame ePSF route, as before.
        assert without["method"] == "none"
        assert not (chip.parent / "j8pu42vlq_chip2" / "psf_oversampled.fits").exists()

    @pytest.mark.parametrize("key, masked", [("wfc3_ir", 1), ("acs_wfc", 3)])
    def test_dq_policy(self, no_cr, tmp_path, key, masked):
        """WFC3/IR keeps blobs (512) and hot pixels (16), as its drizzle does."""
        hdul = _frame_hdul(nchips=1, bunit="ELECTRONS/S")
        for dx, bit in ((0, 512), (2, 16), (4, 4)):
            hdul["DQ", 1].data[95, 95 + dx] = bit
        path = tmp_path / "j8pu42vlq_flt.fits"
        hdul.writeto(path)
        real = instruments.get(key)
        assert real.frame_ok_dq_bits == (528 if key == "wfc3_ir" else 0)
        frames_mod.package_frame_products(
            [path], _spec(instrument=key), real, tmp_path / "out",
            driz_cr_run=True, library_models={"j8pu42vlq_1": _Gaussian()},
        )
        manifest = _manifest(tmp_path)
        assert manifest["frames"][0]["n_masked_pixels"] == masked
        assert manifest["dq_semantics"]["ok_bits"] == real.frame_ok_dq_bits
