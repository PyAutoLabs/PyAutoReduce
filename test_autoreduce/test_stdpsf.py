"""
The STScI library PSF route, ``psf_backend="stdpsf"`` (PyAutoReduce#117).

Synthetic and offline: a Gaussian STDPSF-format grid on a synthetic
full-frame WFC3/IR exposure. AstroDrizzle is replaced by an identity drizzle
(equal scale, pixfrac 1, aligned grid: the output pixels are the input
pixels), so the test checks everything around the drizzle: library lookup,
per-chip grid evaluation, pixel-centred placement, the cuts and the record.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from autoreduce import instruments
from autoreduce.psf import stdpsf
from autoreduce.target import TargetSpec

# Captured at import, before conftest's autouse guard replaces it.
_REAL_DOWNLOAD = stdpsf._download

SCALE = 0.128
SHAPE = (1014, 1014)
CRVAL = (150.0, 2.0)


def _gaussian_epsf(sigma_native: float) -> np.ndarray:
    """A 101 x 101, 4x-oversampled ePSF whose native-pixel samples are a unit Gaussian."""
    r = (np.arange(101) - 50) / 4.0
    yy, xx = np.meshgrid(r, r, indexing="ij")
    g = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma_native ** 2)) / (2 * np.pi * sigma_native ** 2)
    return g


def _library_header(nx=3, ny=3, xs=(0, 507, 1014), ys=(0, 507, 1014)):
    from astropy.io import fits

    h = fits.Header()
    h["NXPSFS"], h["NYPSFS"] = nx, ny
    for i, x in enumerate(xs, 1):
        h[f"IPSFX{i:02d}"] = x
    for i, y in enumerate(ys, 1):
        h[f"JPSFY{i:02d}"] = y
    return h


def _write_ir_library(directory, sigma=1.0):
    from astropy.io import fits

    cube = np.repeat(_gaussian_epsf(sigma)[None], 9, axis=0).astype(np.float32)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "STDPSF_WFC3IR_F160W.fits"
    fits.PrimaryHDU(cube, header=_library_header()).writeto(path)
    return path


def _wcs_header():
    from astropy.io import fits

    h = fits.Header()
    h["NAXIS"] = 2
    h["NAXIS1"], h["NAXIS2"] = SHAPE[1], SHAPE[0]
    h["CTYPE1"], h["CTYPE2"] = "RA---TAN", "DEC--TAN"
    h["CRPIX1"], h["CRPIX2"] = 507.0, 507.0
    h["CRVAL1"], h["CRVAL2"] = CRVAL
    h["CD1_1"], h["CD1_2"], h["CD2_1"], h["CD2_2"] = -SCALE / 3600, 0.0, 0.0, SCALE / 3600
    return h


def _write_exposure(path, exptime=500.0, bunit="ELECTRONS/S", mdrizsky=None, rootname="ia1l00aaq"):
    from astropy.io import fits

    primary = fits.PrimaryHDU()
    primary.header["ROOTNAME"] = rootname
    primary.header["EXPSTART"] = 55174.0
    primary.header["EXPTIME"] = exptime
    sci_h = _wcs_header()
    sci_h["BUNIT"] = bunit
    if mdrizsky is not None:
        sci_h["MDRIZSKY"] = mdrizsky
    hdus = [primary,
            fits.ImageHDU(np.zeros(SHAPE, np.float32), header=sci_h, name="SCI", ver=1),
            fits.ImageHDU(np.full(SHAPE, 7.0, np.float32), name="ERR", ver=1),
            fits.ImageHDU(np.full(SHAPE, 4096, np.int16), name="DQ", ver=1)]
    fits.HDUList(hdus).writeto(path)
    return path


READ_NOISE = 5.0


def _identity_drizzle(input, output, **kwargs):
    """
    A stand-in for AstroDrizzle at equal scale, pixfrac 1 on the exposure's own
    grid: the ``final_units="cps"`` IVM-weighted mean of the inputs, built as
    drizzlepac builds it (``imageObject.buildIVMmask``): count rate = SCI /
    EXPTIME for electron-valued SCI, SCI for e-/s; weight = EXPTIME**2 /
    (sky + readnoise**2) with flat = 1 and no dark, where the sky is the
    chip's MDRIZSKY when ``skysub=False`` and what the sky step measures on
    the (blank) frame, ~0, otherwise.
    """
    from astropy.io import fits

    num = den = header = None
    for p in input:
        with fits.open(p) as hdul:
            data = np.asarray(hdul["SCI", 1].data, dtype=float)
            header = hdul["SCI", 1].header.copy()
            exptime = float(hdul[0].header["EXPTIME"])
        electrons = header.get("BUNIT", "").upper() == "ELECTRONS"
        rate = data / exptime if electrons else data
        sky = float(header.get("MDRIZSKY", 0.0)) if kwargs.get("skysub", True) is False else 0.0
        if not electrons:
            sky *= exptime
        w = exptime ** 2 / (sky + READ_NOISE ** 2)
        num = w * rate if num is None else num + w * rate
        den = w if den is None else den + w
    fits.PrimaryHDU((num / den).astype(np.float32), header=header).writeto(f"{output}_drz_sci.fits")


def _sky_record(skies):
    """A science ``drizzle`` record whose ``sky.chips`` holds ``{(file, extver): sky}`` (PyAutoReduce#129)."""
    return {"sky": {"chips": [{"file": f, "extver": e, "sky": v, "header_mdrizsky": None}
                              for (f, e), v in skies.items()]}}


def _zero_sky(paths, n_chips=1):
    return _sky_record({(Path(p).name, e): 0.0 for p in paths for e in range(1, n_chips + 1)})


@pytest.fixture
def ir_setup(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOREDUCE_OFFLINE", "1")
    monkeypatch.delenv(stdpsf.ENV_DIR, raising=False)
    _write_ir_library(tmp_path / "cache" / stdpsf.DEFAULT_SUBDIR)
    exposure = _write_exposure(tmp_path / "ia1l00aaq_flt.fits")
    from astropy.wcs import WCS

    ra, dec = (float(v) for v in WCS(_wcs_header()).pixel_to_world_values(600.3, 400.7))
    spec = TargetSpec(name="synth", ra=ra, dec=dec, instrument="wfc3_ir", filter_name="F160W",
                      final_scale=SCALE, final_pixfrac=1.0, psf_backend="stdpsf")
    return spec, exposure, tmp_path


def _build(spec, exposure, tmp_path):
    return stdpsf.build_stdpsf(
        [exposure], spec, instruments.get("wfc3_ir"), _wcs_header(), tmp_path / "work",
        cache_root=tmp_path / "cache", drizzle_record=_zero_sky([exposure]), drizzle_fn=_identity_drizzle)


class TestDrizzledGrid:
    def test_gaussian_grid_returns_its_own_psf(self, ir_setup):
        spec, exposure, tmp_path = ir_setup
        psf, psf_full, record, native = _build(spec, exposure, tmp_path)

        assert psf.shape == (21, 21) and psf_full.shape == (61, 61)
        assert psf.sum() == pytest.approx(1.0) and psf_full.sum() == pytest.approx(1.0)
        # Placed on the mosaic pixel centre nearest the target: centred, no recentring.
        assert record["psf_pixel"] == [600, 401]
        assert np.abs(record["centroid_offset_px_yx"]).max() < 0.01
        assert np.unravel_index(np.argmax(psf), psf.shape) == (10, 10)
        # The cut is the grid's own (Gaussian) PSF.
        r = np.arange(61) - 30
        yy, xx = np.meshgrid(r, r, indexing="ij")
        expected = np.exp(-(xx ** 2 + yy ** 2) / 2.0)
        expected /= expected.sum()
        assert np.abs(psf_full - expected).max() < 1e-4
        assert record["fwhm_pix"] == pytest.approx(2.3548, rel=0.08)

    def test_record_fields(self, ir_setup):
        spec, exposure, tmp_path = ir_setup
        _psf, _full, record, native = _build(spec, exposure, tmp_path)

        assert record["method"] == record["backend"] == "stdpsf"
        lib = record["library"]
        assert lib["file"] == "STDPSF_WFC3IR_F160W.fits"
        assert lib["kind"] == "STDPSF" and lib["epoch"] is None
        assert "epoch_per_exposure" not in record
        assert len(lib["sha256"]) == 64 and lib["source"] == "local"
        assert lib["grid"] == [3, 3]
        assert record["frames"][0]["file"] == "ia1l00aaq_flt.fits"
        assert record["frames"][0]["rendered_sum"] == pytest.approx(1.0, rel=1e-3)
        for k in ("final_scale", "final_pixfrac", "final_kernel"):
            assert k in record["dials"]
        assert record["drizzle_kwargs"]["driz_cr"] is False
        assert record["same_grid_as_science"] is True
        assert record["grid_max_offset_px"] < 1e-6
        assert "focus_per_exposure" not in record  # WFC3/IR: no focus fit
        json.dumps(record)  # reduction.json-serialisable
        # The native per-chip model for the exposure-side star tests.
        assert set(native["models"]) == {"ia1l00aaq_1"}
        assert set(native["fwhm_models"]) == {"ia1l00aaq_1"}

    def test_cosmic_ray_bit_cleared_in_the_copies_only(self, ir_setup):
        from astropy.io import fits

        spec, exposure, tmp_path = ir_setup
        _build(spec, exposure, tmp_path)
        assert (fits.getdata(exposure, ("DQ", 1)) == 4096).all()  # the input is never written
        copy = tmp_path / "work" / "frames" / exposure.name
        assert (fits.getdata(copy, ("DQ", 1)) == 0).all()

    def test_unequal_exposures_weighted_as_the_science_drizzle(self, tmp_path):
        """
        PyAutoReduce#119 (second Astra review, finding 1): a 100 s and a 1000 s
        electron-valued exposure with different PSFs and skies give the kernel
        the science mosaic's IVM-weighted mean of their PSFs, not a mix that
        over-weights the short exposure (a common injected count) or uses a
        re-measured blank-frame sky. The IVM sky is the per-exposure sky the
        science IVM used (``drizzle.sky.chips``, PyAutoReduce#129: under
        globalmin+match the global minimum plus each exposure's offset), never
        the header MDRIZSKY of the inputs.
        """
        from astropy.wcs import WCS

        t = {"a_flt.fits": 100.0, "b_flt.fits": 1000.0}
        sky = {"a_flt.fits": 60.0, "b_flt.fits": 600.0}  # electrons: sky grows with exposure time
        header_sky = {"a_flt.fits": 3.0, "b_flt.fits": 0.0}  # e.g. MAST's match offsets: must be ignored
        sigma = {"a_flt.fits": 1.0, "b_flt.fits": 1.8}
        paths = [_write_exposure(tmp_path / n, exptime=t[n], bunit="ELECTRONS", mdrizsky=header_sky[n],
                                 rootname=n[:1]) for n in t]
        lib = {"xgrid": np.array([0, 507, 1014]), "ygrid": np.array([0, 507, 1014])}
        models = {n: stdpsf.chip_model(np.repeat(_gaussian_epsf(sigma[n])[None], 9, axis=0), lib, 1, 1)
                  for n in t}
        spec = TargetSpec(name="synth", ra=CRVAL[0], dec=CRVAL[1], instrument="wfc3_ir", filter_name="F160W",
                          final_scale=SCALE, final_pixfrac=1.0)
        cx, cy = 600, 400
        radec = tuple(float(v) for v in WCS(_wcs_header()).pixel_to_world_values(cx, cy))
        mosaic, records, kwargs, _offset = stdpsf.drizzle_library_psf(
            paths, spec, instruments.get("wfc3_ir"), _wcs_header(), lambda name, ext: models[name], radec,
            tmp_path / "work", drizzle_fn=_identity_drizzle,
            ivm_sky=_sky_record({(n, 1): v for n, v in sky.items()})["sky"]["chips"])
        kernel = stdpsf._cut(mosaic, cx, cy, (41, 41))

        r = np.arange(41) - 20
        yy, xx = np.meshgrid(r, r, indexing="ij")
        w = {n: t[n] ** 2 / (sky[n] + READ_NOISE ** 2) for n in t}
        expected = sum(w[n] * np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma[n] ** 2)) / (2 * np.pi * sigma[n] ** 2)
                       for n in t) / sum(w.values())
        expected /= expected.sum()
        assert np.abs(kernel - expected).max() < 1e-4 * expected.max()
        assert kwargs["skysub"] is False
        injected = {rec["file"]: rec["injected"] for rec in records}
        assert injected["b_flt.fits"] == pytest.approx(10 * injected["a_flt.fits"])
        assert {rec["file"]: rec["mdrizsky"] for rec in records} == header_sky
        assert {rec["file"]: rec["ivm_sky"] for rec in records} == sky
        # ERR is kept: the ERR weight type would match the science weights too.
        from astropy.io import fits
        assert (fits.getdata(tmp_path / "work" / "frames" / "a_flt.fits", ("ERR", 1)) == 7.0).all()

    def test_ivm_sky_is_the_recorded_sky_not_the_header(self, tmp_path):
        """PyAutoReduce#129: each copy gets its chip's recorded science IVM sky; header MDRIZSKY is ignored."""
        from astropy.io import fits

        paths = [_write_exposure(tmp_path / f"{n}_flt.fits", mdrizsky=v, rootname=n)
                 for n, v in (("a", 0.0946), ("b", None))]
        record = _sky_record({("a_flt.fits", 1): 0.5447, ("b_flt.fits", 1): 0.4501})
        skies = stdpsf._set_ivm_sky(paths, stdpsf.ivm_sky_chips(record))
        assert skies == {("a_flt.fits", 1): 0.5447, ("b_flt.fits", 1): 0.4501}
        assert [fits.getheader(p, ("SCI", 1))["MDRIZSKY"] for p in paths] == [0.5447, 0.4501]

    def test_ivm_sky_missing_for_a_chip_is_an_error(self, tmp_path):
        paths = [_write_exposure(tmp_path / f"{n}_flt.fits", mdrizsky=0.3, rootname=n) for n in "ab"]
        record = _sky_record({("a_flt.fits", 1): 0.5})
        with pytest.raises(stdpsf.MissingIVMSkyError, match=r"b_flt.fits\[SCI,1\]"):
            stdpsf._set_ivm_sky(paths, stdpsf.ivm_sky_chips(record))

    @pytest.mark.parametrize("record", [None, {}, {"sky": {"skymethod_used": "globalmin+match"}},
                                        {"sky": {"chips": []}}])
    def test_ivm_sky_record_missing_is_an_error(self, record):
        with pytest.raises(stdpsf.MissingIVMSkyError, match="drizzle.sky.chips"):
            stdpsf.ivm_sky_chips(record)

    def test_build_without_a_sky_record_stops_before_drizzling(self, ir_setup):
        spec, exposure, tmp_path = ir_setup
        calls = []
        with pytest.raises(stdpsf.MissingIVMSkyError):
            stdpsf.build_stdpsf([exposure], spec, instruments.get("wfc3_ir"), _wcs_header(), tmp_path / "work",
                                cache_root=tmp_path / "cache", drizzle_record={"drizzle_kwargs": {}},
                                drizzle_fn=lambda *a, **k: calls.append(1))
        assert calls == []

    def test_missing_flat_is_an_error(self, ir_setup):
        """PyAutoReduce#132: the library PSF is not weighted with a flat of 1."""
        import logging

        from autoreduce.drizzle.sky_check import MissingFlatFieldError

        spec, exposure, tmp_path = ir_setup

        def drizzle(input, output, **kwargs):
            logging.getLogger("drizzlepac.imageObject").warning(
                "Cannot find flat field file 'cache/x_pfl.fits'")
            _identity_drizzle(input, output, **kwargs)

        with pytest.raises(MissingFlatFieldError, match="cache/x_pfl.fits"):
            stdpsf.build_stdpsf(
                [exposure], spec, instruments.get("wfc3_ir"), _wcs_header(), tmp_path / "work",
                cache_root=tmp_path / "cache", drizzle_record=_zero_sky([exposure]), drizzle_fn=drizzle)

    def test_relative_work_dir(self, ir_setup, monkeypatch):
        """Finding 6: a relative work_dir still finds its copies after the chdir into the drizzle dir."""
        spec, exposure, tmp_path = ir_setup
        monkeypatch.chdir(tmp_path)
        seen = []

        def drizzle(input, output, **kwargs):
            seen.extend(input)
            _identity_drizzle(input, output, **kwargs)

        psf, *_ = stdpsf.build_stdpsf(
            [exposure.relative_to(tmp_path)], spec, instruments.get("wfc3_ir"), _wcs_header(),
            "output/synth/work/stdpsf", cache_root=tmp_path / "cache", drizzle_record=_zero_sky([exposure]),
            drizzle_fn=drizzle)
        assert psf.sum() == pytest.approx(1.0)
        assert all(Path(p).is_absolute() and Path(p).exists() for p in seen)

    @pytest.mark.parametrize("change", ["rotated", "crval", "scale"])
    def test_full_transform_mismatch_is_an_error(self, change):
        """Finding 4: same shape, CRVAL and CRPIX is not enough; rtol is never implicit."""
        sci = _wcs_header()
        other = _wcs_header()
        if change == "rotated":
            c, s = np.cos(np.radians(20)), np.sin(np.radians(20))
            other["CD1_1"], other["CD1_2"] = -SCALE / 3600 * c, SCALE / 3600 * s
            other["CD2_1"], other["CD2_2"] = SCALE / 3600 * s, SCALE / 3600 * c
        elif change == "crval":
            other["CRVAL1"] = CRVAL[0] + 1.0e-3  # inside np.allclose's default rtol at RA 150
        else:
            other["CD1_1"], other["CD2_2"] = -1.001 * SCALE / 3600, 1.001 * SCALE / 3600
        with pytest.raises(RuntimeError, match="different output grid"):
            stdpsf._check_same_grid(other, sci, CRVAL)
        assert stdpsf._check_same_grid(_wcs_header(), sci, CRVAL) < 1e-6

    def test_grid_mismatch_is_an_error(self, ir_setup):
        spec, exposure, tmp_path = ir_setup
        other = _wcs_header()
        other["CRPIX1"] = 500.0
        with pytest.raises(RuntimeError, match="different output grid"):
            stdpsf.build_stdpsf([exposure], spec, instruments.get("wfc3_ir"), other, tmp_path / "work",
                                cache_root=tmp_path / "cache", drizzle_record=_zero_sky([exposure]),
                                drizzle_fn=_identity_drizzle)


class TestFocusBlend:
    N_LEVELS = 13

    def _library(self):
        sigmas = 0.8 + 0.06 * np.arange(self.N_LEVELS)
        data = np.stack([np.repeat(_gaussian_epsf(s)[None], 9, axis=0) for s in sigmas])
        return {"data": data, "xgrid": np.array([0, 507, 1014]), "ygrid": np.array([0, 507, 1014]),
                "nx_grid": 3, "ny_grid": 3, "n_focus": self.N_LEVELS}

    def test_recovers_the_injected_level(self):
        lib = self._library()
        level_models = {i: {1: stdpsf.chip_model(lib["data"][i], lib, 1, 1)} for i in range(self.N_LEVELS)}
        truth = stdpsf.chip_model(stdpsf.blend_cube(lib, 5, 6, 0.4), lib, 1, 1)
        rng = np.random.default_rng(3)
        stamps, h = [], stdpsf.FOCUS_STAMP_HALF
        for _ in range(8):
            x, y = rng.uniform(100, 900, 2)
            cx, cy = int(round(x)), int(round(y))
            yy, xx = np.mgrid[cy - h: cy + h + 1, cx - h: cx + h + 1].astype(float)
            model = 3.0e4 * truth.evaluate(xx, yy, 1.0, x, y) + 20.0
            err = np.sqrt(model + 25.0)
            sci = model + err * rng.standard_normal(model.shape)
            stamps.append({"ext": 1, "x": x, "y": y, "cx": cx, "cy": cy, "half": h, "sci": sci, "err": err,
                           "good": np.ones_like(sci, dtype=bool)})
        r = stdpsf.fit_focus(stamps, lambda i: level_models[i], self.N_LEVELS)
        assert r["fitted"] and r["n_stars"] == 8
        assert r["focus_level"] == pytest.approx(5.4, abs=0.15)

    def test_no_stars_is_not_fitted(self):
        assert stdpsf.fit_focus([], lambda i: {}, self.N_LEVELS) == {"n_stars": 0, "fitted": False}

    def test_blend_from_level(self):
        assert stdpsf.blend_from_level(5.4, 13) == {"a": 5, "b": 6, "w": 0.4}
        assert stdpsf.blend_from_level(12.0, 13) == {"a": 12, "b": 12, "w": 0.0}

    def test_two_chip_split_follows_photutils(self):
        """SCI,1 is the lower half of a two-chip grid; SCI,2 the upper, y - 2048."""
        data = np.stack([_gaussian_epsf(1.0 + 0.1 * i) for i in range(8)])
        lib = {"data": data, "xgrid": np.array([0, 4095]), "ygrid": np.array([0, 2047, 2048, 4095])}
        lower = stdpsf.chip_model(data, lib, 1, 2)
        upper = stdpsf.chip_model(data, lib, 2, 2)
        assert np.allclose(lower.grid_xypos[:, 1], [0, 0, 2047, 2047])
        assert np.allclose(upper.grid_xypos[:, 1], [0, 0, 2047, 2047])
        assert np.allclose(lower.data[0], data[0]) and np.allclose(upper.data[0], data[4])


class TestLibraryFiles:
    def test_names_and_urls(self):
        assert stdpsf.library_file_name("wfc3_ir", "f160w", "STDPSF") == "STDPSF_WFC3IR_F160W.fits"
        name = stdpsf.library_file_name("acs_wfc", "F814W", "STDPBF", stdpsf.epoch_for("acs_wfc", 54042.1))
        assert name == "STDPBF_ACSWFC_F814W_SM3.fits"
        assert stdpsf.epoch_for("acs_wfc", 56000.0) == "SM4"
        assert stdpsf.library_url(name) == (
            "https://www.stsci.edu/~jayander/HST1PASS/LIB/PSFs/STDPBFs/ACSWFC/STDPBF_ACSWFC_F814W_SM3.fits")

    def test_offline_missing_library_is_a_clear_error(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AUTOREDUCE_OFFLINE", "1")
        with pytest.raises(stdpsf.StdpsfLibraryError) as err:
            stdpsf.obtain_library_file("STDPSF_WFC3IR_F160W.fits", tmp_path / "lib")
        msg = str(err.value)
        assert "STDPSF_WFC3IR_F160W.fits" in msg and "AUTOREDUCE_OFFLINE" in msg
        assert stdpsf.ENV_DIR in msg and "https://www.stsci.edu/" in msg

    def test_failed_download_is_a_clear_error(self, tmp_path, monkeypatch):
        monkeypatch.delenv("AUTOREDUCE_OFFLINE", raising=False)

        def broken(url, dest):
            raise OSError("no network")

        with pytest.raises(stdpsf.StdpsfLibraryError, match="download .* failed"):
            stdpsf.obtain_library_file("STDPSF_WFC3IR_F160W.fits", tmp_path / "lib", broken)

    @staticmethod
    def _valid_bytes(tmp_path):
        source = _write_ir_library(tmp_path / "genuine")
        return source.read_bytes()

    def test_download_once_records_the_checksum(self, tmp_path, monkeypatch):
        monkeypatch.delenv("AUTOREDUCE_OFFLINE", raising=False)
        payload = self._valid_bytes(tmp_path)
        calls = []

        def fake(url, dest):
            calls.append(url)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(payload)

        path, rec = stdpsf.obtain_library_file("STDPSF_WFC3IR_F160W.fits", tmp_path / "lib", fake)
        assert rec["source"] == calls[0] and len(calls) == 1
        assert rec["sha256"] == stdpsf.sha256(path)
        _path, rec2 = stdpsf.obtain_library_file("STDPSF_WFC3IR_F160W.fits", tmp_path / "lib", fake)
        assert len(calls) == 1 and rec2["source"] == "local" and rec2["sha256"] == rec["sha256"]
        # A valid library file that is not the one downloaded: an error, never ignored.
        from astropy.io import fits

        with fits.open(path, mode="update", ignore_missing_end=True) as hdul:
            hdul[0].data[0, 50, 50] *= 1.5
        with pytest.raises(stdpsf.StdpsfLibraryError, match="checksum"):
            stdpsf.obtain_library_file("STDPSF_WFC3IR_F160W.fits", tmp_path / "lib", fake)
        assert not list((tmp_path / "lib").glob("*.part"))

    def test_error_page_is_never_published(self, tmp_path, monkeypatch):
        """Finding 7: an HTTP-success error page is not cached, checksummed or accepted later."""
        monkeypatch.delenv("AUTOREDUCE_OFFLINE", raising=False)

        def error_page(url, dest):
            dest.write_bytes(b"<html>503 Service Unavailable</html>")

        with pytest.raises(stdpsf.StdpsfLibraryError, match="not a readable FITS"):
            stdpsf.obtain_library_file("STDPSF_WFC3IR_F160W.fits", tmp_path / "lib", error_page)
        lib = tmp_path / "lib"
        assert not (lib / "STDPSF_WFC3IR_F160W.fits").exists()
        assert "STDPSF_WFC3IR_F160W.fits" not in stdpsf._read_manifest(lib)
        assert not list(lib.glob("*.part"))

    def test_wrong_kind_is_not_published(self, tmp_path, monkeypatch):
        """A genuine fixed-focus file served under a focus-diverse name is refused."""
        monkeypatch.delenv("AUTOREDUCE_OFFLINE", raising=False)
        payload = self._valid_bytes(tmp_path)
        with pytest.raises(stdpsf.StdpsfLibraryError, match="not a valid STDPBF"):
            stdpsf.obtain_library_file("STDPBF_ACSWFC_F814W_SM4.fits", tmp_path / "lib",
                                       lambda url, dest: dest.write_bytes(payload))

    def test_invalid_cached_file_is_replaced(self, tmp_path, monkeypatch):
        """A corrupt file cached (with its checksum) by an older version is moved aside and fetched again."""
        monkeypatch.delenv("AUTOREDUCE_OFFLINE", raising=False)
        lib = tmp_path / "lib"
        lib.mkdir()
        (lib / "STDPSF_WFC3IR_F160W.fits").write_bytes(b"truncated")
        stdpsf._write_manifest(lib, {"STDPSF_WFC3IR_F160W.fits": {"sha256": stdpsf.sha256(
            lib / "STDPSF_WFC3IR_F160W.fits")}})
        payload = self._valid_bytes(tmp_path)
        path, rec = stdpsf.obtain_library_file("STDPSF_WFC3IR_F160W.fits", lib,
                                               lambda url, dest: dest.write_bytes(payload))
        assert path.read_bytes() == payload and rec["source"].startswith("https://")
        assert (lib / "STDPSF_WFC3IR_F160W.fits.invalid").read_bytes() == b"truncated"
        assert stdpsf._read_manifest(lib)["STDPSF_WFC3IR_F160W.fits"]["sha256"] == rec["sha256"]

    def test_invalid_cached_file_offline_is_a_clear_error(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AUTOREDUCE_OFFLINE", "1")
        lib = tmp_path / "lib"
        lib.mkdir()
        (lib / "STDPSF_WFC3IR_F160W.fits").write_bytes(b"truncated")
        with pytest.raises(stdpsf.StdpsfLibraryError, match="not a valid library file"):
            stdpsf.obtain_library_file("STDPSF_WFC3IR_F160W.fits", lib)

    def test_manifest_keeps_a_concurrent_entry(self, tmp_path, monkeypatch):
        """Another process records its file while this one downloads: both entries survive."""
        monkeypatch.delenv("AUTOREDUCE_OFFLINE", raising=False)
        payload = self._valid_bytes(tmp_path)
        lib = tmp_path / "lib"

        def fake(url, dest):
            stdpsf._write_manifest(lib, {"STDPBF_ACSWFC_F814W_SM4.fits": {"sha256": "ab" * 32}})
            dest.write_bytes(payload)

        stdpsf.obtain_library_file("STDPSF_WFC3IR_F160W.fits", lib, fake)
        assert set(stdpsf._read_manifest(lib)) == {"STDPBF_ACSWFC_F814W_SM4.fits", "STDPSF_WFC3IR_F160W.fits"}

    def test_truncated_download_against_content_length(self, tmp_path, monkeypatch):
        import io
        import urllib.request

        class Response(io.BytesIO):
            headers = {"Content-Length": "1000"}

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=None: Response(b"x" * 10))
        with pytest.raises(OSError, match="truncated"):
            _REAL_DOWNLOAD("https://example.invalid/f.fits", tmp_path / "f.part")

    def test_env_directory_wins(self, tmp_path, monkeypatch):
        monkeypatch.setenv(stdpsf.ENV_DIR, str(tmp_path / "mine"))
        assert stdpsf.library_dir(tmp_path / "cache") == tmp_path / "mine"
        monkeypatch.delenv(stdpsf.ENV_DIR)
        assert stdpsf.library_dir(tmp_path / "cache") == tmp_path / "cache" / stdpsf.DEFAULT_SUBDIR

    def test_subarray_is_refused(self, tmp_path):
        from astropy.io import fits

        path = _write_exposure(tmp_path / "x_flt.fits")
        with fits.open(path, mode="update") as hdul:
            hdul["SCI", 1].header["LTV1"] = -100.0
        with pytest.raises(stdpsf.StdpsfLibraryError, match="full-frame"):
            stdpsf.check_full_frame([path], 1)


class TestAcsEpochs:
    """Finding 5 (#121): one servicing epoch per reduction, from every exposure's own EXPSTART."""

    @staticmethod
    def _exposures(tmp_path, expstarts):
        from astropy.io import fits

        paths = []
        for i, mjd in enumerate(expstarts):
            path = _write_exposure(tmp_path / f"j{i:02d}_flc.fits", rootname=f"j{i:02d}")
            with fits.open(path, mode="update") as hdul:
                if mjd is None:
                    del hdul[0].header["EXPSTART"]
                else:
                    hdul[0].header["EXPSTART"] = mjd
            paths.append(path)
        return paths

    def test_per_exposure_epochs(self, tmp_path):
        paths = self._exposures(tmp_path, [54000.0, 54100.0])
        assert stdpsf.check_single_epoch("acs_wfc", paths) == (
            "SM3", {"j00_flc.fits": "SM3", "j01_flc.fits": "SM3"})
        # The single-epoch detectors need no date at all.
        (tmp_path / "ir").mkdir()
        assert stdpsf.check_single_epoch("wfc3_ir", self._exposures(tmp_path / "ir", [None])) == (None, None)

    def test_mixed_epochs_refused_before_any_download(self, tmp_path, monkeypatch):
        monkeypatch.delenv("AUTOREDUCE_OFFLINE", raising=False)
        monkeypatch.delenv(stdpsf.ENV_DIR, raising=False)
        paths = self._exposures(tmp_path, [54000.0, 56000.0, 56100.0])
        calls = []

        def downloader(url, dest, timeout=120.0):
            calls.append(url)

        def drizzle(*a, **k):
            calls.append("drizzle")

        spec = TargetSpec(name="x", ra=CRVAL[0], dec=CRVAL[1], instrument="acs_wfc", filter_name="F814W")
        with pytest.raises(stdpsf.StdpsfLibraryError) as err:
            stdpsf.build_stdpsf(paths, spec, instruments.get("acs_wfc"), _wcs_header(), tmp_path / "work",
                                cache_root=tmp_path / "cache", downloader=downloader, drizzle_fn=drizzle)
        msg = str(err.value)
        assert "SM3: j00_flc.fits" in msg and "SM4: j01_flc.fits, j02_flc.fits" in msg
        assert "split the reduction by epoch" in msg.lower() and 'psf_backend="epsf"' in msg
        assert calls == []
        assert not (tmp_path / "cache").exists()

    def test_missing_expstart_refused(self, tmp_path):
        paths = self._exposures(tmp_path, [56000.0, None])
        with pytest.raises(stdpsf.StdpsfLibraryError, match="EXPSTART.*j01_flc.fits"):
            stdpsf.check_single_epoch("acs_wfc", paths)

    def test_pipeline_refuses_before_the_science_drizzle(self, tmp_path, monkeypatch):
        from autoreduce import pipeline

        paths = self._exposures(tmp_path, [54000.0, 56000.0])

        def acquire(ctx):
            ctx.exposures = paths

        def combine(ctx):
            raise AssertionError("the science drizzle ran on a mixed-epoch stack")

        monkeypatch.setattr(pipeline, "_acquire", acquire)
        monkeypatch.setattr(pipeline, "_align", lambda ctx: None)
        monkeypatch.setattr(pipeline, "_combine", combine)
        spec = TargetSpec(name="x", ra=CRVAL[0], dec=CRVAL[1], instrument="acs_wfc", filter_name="F814W")
        with pytest.raises(stdpsf.StdpsfLibraryError, match="both servicing epochs"):
            pipeline.reduce_target(spec, cache_root=tmp_path / "c", output_root=tmp_path / "o")
        # Route A takes the same stack (its own stars, no library grid).
        monkeypatch.setattr(pipeline, "_combine", lambda ctx: (_ for _ in ()).throw(RuntimeError("combined")))
        epsf_spec = TargetSpec(name="x", ra=CRVAL[0], dec=CRVAL[1], instrument="acs_wfc",
                               filter_name="F814W", psf_backend="epsf")
        with pytest.raises(RuntimeError, match="combined"):
            pipeline.reduce_target(epsf_spec, cache_root=tmp_path / "c", output_root=tmp_path / "o")


class TestWiring:
    def test_psf_backend_values(self):
        TargetSpec(name="x", ra=1.0, dec=1.0, psf_backend="stdpsf")
        with pytest.raises(ValueError, match="psf_backend"):
            TargetSpec(name="x", ra=1.0, dec=1.0, psf_backend="tinytim")

    @pytest.mark.parametrize("instrument, expected", [
        ("acs_wfc", "stdpsf"), ("wfc3_ir", "stdpsf"), ("wfc3_uvis", "stdpsf"),
        ("nircam_sw", "epsf"), ("nircam_lw", "epsf"), ("nirc2_narrow", "epsf"), ("nirc2_wide", "epsf"),
    ])
    def test_default_is_per_instrument(self, instrument, expected):
        spec = TargetSpec(name="x", ra=1.0, dec=1.0, instrument=instrument)
        assert spec.psf_backend is None
        resolved, source = spec.resolve_psf_backend(instruments.get(instrument))
        assert (resolved.psf_backend, source) == (expected, "adapter")

    def test_explicit_choice_is_kept(self):
        spec = TargetSpec(name="x", ra=1.0, dec=1.0, instrument="acs_wfc", psf_backend="epsf")
        resolved, source = spec.resolve_psf_backend(instruments.get("acs_wfc"))
        assert (resolved.psf_backend, source) == ("epsf", "user")

    def test_report_treats_the_default_per_instrument(self):
        from autoreduce.report.text import settings_rows

        def diffs(value, source, instrument="acs_wfc"):
            record = {"instrument": instrument, "target": {"instrument": instrument, "psf_backend": value}}
            if source != "absent":
                record["psf_backend_source"] = source
            return [r[0] for r in settings_rows(record)[0]]

        assert "psf_backend" not in diffs("stdpsf", "adapter")
        assert "psf_backend" in diffs("epsf", "user")  # route A on HST is now a choice
        assert "psf_backend" not in diffs("epsf", "adapter", instrument="nircam_sw")
        # A record from before the per-instrument default: "epsf" was the default then.
        assert "psf_backend" not in diffs("epsf", "absent")
        assert "psf_backend" in diffs("stdpsf", "absent")

    def test_no_library_instrument_stops_before_download(self, tmp_path):
        from autoreduce.pipeline import reduce_target
        from autoreduce.psf.fallback import ModelPSFUnavailableError

        spec = TargetSpec(name="x", ra=1.0, dec=1.0, instrument="nircam_sw", filter_name="F200W",
                          psf_backend="stdpsf")
        with pytest.raises(ModelPSFUnavailableError, match="hard stop"):
            reduce_target(spec, cache_root=tmp_path / "c", output_root=tmp_path / "o")
        assert not (tmp_path / "o").exists()

    def test_report_lists_the_library_and_focus(self):
        from autoreduce.report.text import _psf_section

        psf = {"method": "stdpsf", "psf_pixel": [10, 12],
               "library": {"file": "STDPBF_ACSWFC_F814W_SM3.fits", "sha256": "ab" * 32, "source": "local"},
               "focus": {"n_build_stars": 7},
               "focus_per_exposure": {"j9op14ohq_flc.fits": {"focus_level": 5.4, "n_stars": 6,
                                                             "blend": {"a": 5, "b": 6, "w": 0.4}}}}
        text = "\n".join(_psf_section({"psf": psf}))
        assert "STDPBF_ACSWFC_F814W_SM3.fits" in text and "j9op14ohq_flc.fits" in text and "5.4" in text


class TestRelativePaths:
    """Finding 6: the science and star-pass drizzles run inside their scratch dir with absolute inputs."""

    @pytest.mark.parametrize("star_pass", [False, True])
    def test_combine_passes_absolute_inputs(self, tmp_path, monkeypatch, star_pass):
        from astropy.io import fits

        # combine() imports AstroDrizzle at call time; CI does not install drizzlepac.
        astrodrizzle = pytest.importorskip("drizzlepac.astrodrizzle")

        from autoreduce.drizzle import combine

        exposure = _write_exposure(tmp_path / "ia1l00aaq_flt.fits")
        monkeypatch.chdir(tmp_path)
        seen = []

        def fake(input, output, **kwargs):
            seen.extend(input)
            for suffix in ("_drz_sci.fits", "_drz_wht.fits"):
                fits.PrimaryHDU(np.ones((20, 20), np.float32)).writeto(f"{output}{suffix}")

        monkeypatch.setattr(astrodrizzle, "AstroDrizzle", fake)
        spec = TargetSpec(name="synth", ra=CRVAL[0], dec=CRVAL[1], instrument="wfc3_ir", filter_name="F160W")
        adapter = instruments.get("wfc3_ir")
        run = combine.combine_star_pass if star_pass else combine.combine
        out = run([Path("ia1l00aaq_flt.fits")], spec, adapter, Path("output/work"))
        if not star_pass:
            assert out[2]["weight_type"] == "IVM"  # finding 17: recorded by the backend
        assert len(seen) == 1 and Path(seen[0]).is_absolute() and Path(seen[0]).samefile(exposure)


class TestAcsFocusPath:
    """
    Findings 2 and 19 through the real ACS focus path of ``build_stdpsf``: a
    synthetic two-chip ACS exposure, a 13-level STDPBF grid and build-half
    stars, one of them with a saturated (DQ 256) core whose value sits inside
    the focus peak window.
    """

    N_LEVELS = 13
    CHIP = (200, 200)

    def _library(self, directory):
        from astropy.io import fits

        sigmas = 0.8 + 0.06 * np.arange(self.N_LEVELS)
        cube = np.stack([np.repeat(_gaussian_epsf(s)[None], 8, axis=0) for s in sigmas]).astype(np.float32)
        directory.mkdir(parents=True, exist_ok=True)
        header = _library_header(nx=2, ny=4, xs=(1, 200), ys=(1, 200, 2049, 2248))
        fits.PrimaryHDU(cube, header=header).writeto(directory / "STDPBF_ACSWFC_F814W_SM4.fits")
        return sigmas

    def _chip_header(self, crval2):
        from astropy.io import fits

        h = fits.Header()
        h["CTYPE1"], h["CTYPE2"] = "RA---TAN", "DEC--TAN"
        h["CRPIX1"], h["CRPIX2"] = 100.0, 100.0
        h["CRVAL1"], h["CRVAL2"] = CRVAL[0], crval2
        h["CD1_1"], h["CD1_2"], h["CD2_1"], h["CD2_2"] = -0.05 / 3600, 0.0, 0.0, 0.05 / 3600
        h["BUNIT"] = "ELECTRONS"
        return h

    def _exposure(self, path, stars, sigma, saturated, rootname="jabc01xyq"):
        from astropy.io import fits

        primary = fits.PrimaryHDU()
        primary.header["ROOTNAME"] = rootname
        primary.header["EXPSTART"] = 56000.0
        primary.header["EXPTIME"] = 500.0
        r = np.arange(self.CHIP[0])
        yy, xx = np.meshgrid(r, r, indexing="ij")
        sci = np.full(self.CHIP, 20.0)
        dq = np.zeros(self.CHIP, np.int16)
        for i, (x, y) in enumerate(stars):
            sci += 2.0e5 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2)) / (2 * np.pi * sigma ** 2)
            if i == saturated:
                cx, cy = int(round(x)), int(round(y))
                sci[cy, cx] = 45000.0  # a clipped, saturated core: finite and below the 60000 e cut
                dq[cy, cx] = 256
        hdus = [primary]
        for ext, crval2, data in ((1, CRVAL[1], sci), (2, CRVAL[1] + 1.0, np.full(self.CHIP, 20.0))):
            hdus += [fits.ImageHDU(data.astype(np.float32), header=self._chip_header(crval2), name="SCI", ver=ext),
                     fits.ImageHDU(np.sqrt(data + 25.0).astype(np.float32), name="ERR", ver=ext),
                     fits.ImageHDU(dq if ext == 1 else np.zeros(self.CHIP, np.int16), name="DQ", ver=ext)]
        fits.HDUList(hdus).writeto(path)
        return path

    STARS = [(40.3, 50.6), (100.2, 140.4), (160.7, 60.2)]  # x-sorted: ranks 0, 2 build; 1 held out

    def _setup(self, tmp_path, monkeypatch, rootnames=("jabc01xyq",)):
        from astropy.wcs import WCS

        monkeypatch.setenv("AUTOREDUCE_OFFLINE", "1")
        monkeypatch.delenv(stdpsf.ENV_DIR, raising=False)
        sigmas = self._library(tmp_path / "cache" / stdpsf.DEFAULT_SUBDIR)
        exposures = [self._exposure(tmp_path / f"{r}_flc.fits", self.STARS, sigmas[6], saturated=2, rootname=r)
                     for r in rootnames]
        header = self._chip_header(CRVAL[1])
        header["NAXIS"], header["NAXIS1"], header["NAXIS2"] = 2, self.CHIP[1], self.CHIP[0]
        ra, dec = (float(v) for v in WCS(header).pixel_to_world_values(100.0, 80.0))
        spec = TargetSpec(name="synth", ra=ra, dec=dec, instrument="acs_wfc", filter_name="F814W",
                          final_scale=0.05, final_pixfrac=1.0, psf_shape=(11, 11), psf_full_shape=(21, 21))
        table = {"xcentroid": np.array([s[0] for s in self.STARS]),
                 "ycentroid": np.array([s[1] for s in self.STARS])}
        return exposures, spec, header, table

    def _build(self, tmp_path, exposures, spec, header, table):
        return stdpsf.build_stdpsf(
            exposures, spec, instruments.get("acs_wfc"), header, tmp_path / "work",
            cache_root=tmp_path / "cache", stars=table, star_header=header,
            drizzle_record={"drizzle_kwargs": {"final_bits": 336}, **_zero_sky(exposures, n_chips=2)},
            drizzle_fn=_identity_drizzle)

    def test_saturated_core_is_not_a_focus_star(self, tmp_path, monkeypatch):
        from astropy.wcs import WCS

        (exposure,), spec, header, table = self._setup(tmp_path, monkeypatch)
        stars = self.STARS
        _psf, _full, record, _native = self._build(tmp_path, [exposure], spec, header, table)

        focus = record["focus"]
        assert focus["n_build_stars"] == 2
        # Finding 5 (#121): the epoch is decided and recorded per exposure.
        assert record["library"]["epoch"] == "SM4"
        assert record["epoch_per_exposure"] == {"jabc01xyq_flc.fits": "SM4"}
        policy = focus["dq_policy"]
        assert policy["science_final_bits"] == 336 and not policy["star_fit_ok_bits"] & 256
        assert focus["ok_bits"] == policy["star_fit_ok_bits"]
        per = record["focus_per_exposure"]["jabc01xyq_flc.fits"]
        assert per["n_stars"] == 1  # the saturated build star is refused
        assert per["focus_level"] == pytest.approx(6.0, abs=0.3)
        # Finding 19: fixed-level and fitted-focus degrees of freedom are distinct.
        assert per["dof_fitted_focus"] == per["dof_fixed_level"] - 1
        # The science bits would have taken the saturated core.
        assert len(stdpsf.exposure_star_stamps(exposure, np.array(
            WCS(header).pixel_to_world_values([stars[2][0]], [stars[2][1]])).T, 336)) == 1

    def test_median_fallback_records_the_quantised_focus(self, tmp_path, monkeypatch):
        """Finding 19: an exposure without stars records the focus its kernel was built from."""
        exposures, spec, header, table = self._setup(tmp_path, monkeypatch, ("jabc01aaq", "jabc01bbq", "jabc01ccq"))
        results = iter([
            {"n_stars": 2, "fitted": True, "blend": {"a": 5, "b": 5, "w": 0.0}, "focus_level": 5.0},
            {"n_stars": 2, "fitted": True, "blend": {"a": 5, "b": 6, "w": 0.05}, "focus_level": 5.05},
            {"n_stars": 0, "fitted": False},
        ])
        monkeypatch.setattr(stdpsf, "fit_focus", lambda *a, **k: next(results))
        _psf, _full, record, _native = self._build(tmp_path, exposures, spec, header, table)
        per = record["focus_per_exposure"]["jabc01ccq_flc.fits"]
        assert per["median_fitted_focus"] == pytest.approx(5.025)
        b = per["blend"]
        assert per["focus_level"] == pytest.approx(b["a"] + b["w"] * (b["b"] - b["a"]))
        assert per["focus_level"] in (pytest.approx(5.0), pytest.approx(5.05))
