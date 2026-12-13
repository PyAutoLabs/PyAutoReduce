"""
The pipeline's ``validate`` stage: run the star tests
(:mod:`autoreduce.validation.star_tests`) on a finished reduction and build
``reduction.json``'s ``validation`` block (PyAutoReduce#108).

Which PSF each test uses:

* **drizzle side** — the shipped mosaic kernel (``psf_full``) of whichever
  route the reduction ran (route A ePSF, STARRED, frames-combined), spline
  shifted to each star (:func:`star_tests.kernel_psf`): exactly the kernel a
  lens fit would use.
* **exposure side** — each exposure chip's own tier-1 ePSF model
  (:func:`autoreduce.psf.frame_epsf.frame_epsf_model`), evaluated at the
  star's sub-pixel position; built only for chips that hold a test star.
  Exposure-side tests run only for HST and JWST, whose calibrated
  exposures carry SCI/ERR/DQ; otherwise the skip reason is recorded.
* **exposure side is opt-in** (``TargetSpec.validate_exposures``, default
  False): the per-chip frame ePSF builds dominate the cost (~90-130 s for 8
  ACS chips against ~10-20 s for everything mosaic-side). With it off, the
  held-out test, the drizzle side of the aliasing test and the drizzled
  pixels per FWHM still run; the exposure entries record
  ``skipped: "validate_exposures=False"``.
* **exposure side, library route** — with ``psf_backend="stdpsf"`` the
  exposures are scored against the STScI library PSF that route evaluated on
  each chip (focus-fitted on ACS), not a frame ePSF; ``native_psf.route``
  says which.
* **held-out** — route A (``psf_backend="epsf"`` on the mosaic) is rebuilt
  from half the stars and scored on the other half. The library route
  (``"stdpsf"``) only uses the build half (the ACS focus fit), so its shipped
  kernel is scored on the held-out half as it is. Other routes are scored
  with the shipped kernel and the record says the stars were not held out.

Stars: route A's star list (Gaia DR3 identity or the anchored locus, #97),
from the PSF stage, or selected here the same way when the PSF route
selected none.

**Known weakness (2026-12-13 control, PyAutoReduce#108):** the frame ePSF
route is currently weak — about 105% core RMS / peak on WFC3/IR exposures,
and a 6-8% fractional residual on ACS against 1.1-1.8% for the STScI
focus-matched library PSF (broad kernels; heavy DQ patching of star cores
is the likely cause). Exposure-side numbers today therefore mostly measure
that route, not the data. Tracked in data-reduction phase 6.

Headline and historical numbers (PyAutoReduce#113): ``aliasing.summary``
carries ``common`` (the headline: stars fitted on both sides, each star's
exposures aggregated first) and ``pooled`` (each side's own rows, as the
science projects reported); ``native_vs_drizzled.summary`` carries
``ratio_matched`` (the headline: one angular aperture on both grids,
normalised by pixel area) and ``ratio_t7_equal_scale`` (the projects' fixed
7 x 7 stamp ratio, only when the output and native scales agree, else None
with ``ratio_t7_equal_scale_reason``). Each summary names its ``headline``.

Stamps (data, model, residual per star per image, float32) go to
``<output>/validation/star_stamps.npz`` for the phase-5 report; keys are
``<test>/<kind>/<star>[/<image>]/<data|model|resid>``.
"""

import time
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from . import star_tests as st

STAMPS_FILE = "validation/star_stamps.npz"
# Noise-map values at/above this are masked-by-noise pixels (noise.rms).
_MASKED_NOISE = 1.0e6


def mosaic_image(sci, noise, header) -> st.Image:
    """The drizzled mosaic as a star-test image: variance = noise map squared."""
    from astropy.wcs import WCS

    noise = np.asarray(noise, dtype=float)
    bad = ~np.isfinite(sci) | ~np.isfinite(noise) | ~(noise > 0) | (noise >= _MASKED_NOISE)
    return st.Image(name="drizzle", sci=np.asarray(sci, dtype=float), var=noise ** 2, bad=bad,
                    wcs=WCS(header), header=header)


def exposure_ok_bits(adapter, drizzle_record: Optional[Dict], n_exposures: int) -> int:
    """
    DQ bits the science drizzle treats as good: its ``final_bits``. Star fits
    use :func:`star_fit_dq_policy`, which removes saturation from these.
    """
    if getattr(adapter, "observatory", None) == "jwst":
        return 0xFFFFFFFF ^ 1  # only DO_NOT_USE is bad, as the frame ePSF treats JWST DQ
    kwargs = (drizzle_record or {}).get("drizzle_kwargs") or {}
    if kwargs.get("final_bits") is not None:
        return int(kwargs["final_bits"])
    bits = adapter.dq_bits_for(max(n_exposures, 1)) if hasattr(adapter, "dq_bits_for") else None
    return int(bits[1]) if bits else 0


# DQ bits a star fit never trusts on HST exposures, whatever the science
# drizzle's final_bits accept (PyAutoReduce#111, Astra finding 11): 1 lost
# data / Reed-Solomon error, 2 fill, 4 bad detector pixel, 256 full-well
# saturation, 2048 A-to-D saturation (ACS/UVIS; WFC3/IR: signal in the zero
# read). Multi-exposure ACS final_bits (336) accept 256 because the drizzle
# fills from overlapping exposures; a star core cannot be fitted on them.
STAR_FIT_BAD_BITS_HST = 1 | 2 | 4 | 256 | 2048
# JWST: DO_NOT_USE.
STAR_FIT_BAD_BITS_JWST = 1


def star_fit_dq_policy(adapter, drizzle_record: Optional[Dict], n_exposures: int) -> Dict:
    """
    The DQ policy of the exposure-side star fits: the science drizzle's good
    bits (:func:`exposure_ok_bits`) minus the bits a star core can never be
    fitted on (saturation and other unusable flags, plus the adapter's own
    ``saturation_dq_bits``). Recorded in the validation block.
    """
    science = exposure_ok_bits(adapter, drizzle_record, n_exposures)
    observatory = getattr(adapter, "observatory", None)
    always_bad = int(getattr(adapter, "saturation_dq_bits", 0) or 0)
    if observatory == "hst":
        always_bad |= STAR_FIT_BAD_BITS_HST
    elif observatory == "jwst":
        always_bad |= STAR_FIT_BAD_BITS_JWST
    return {
        "ok_bits": int(science & ~always_bad),
        "science_final_bits": int(science),
        "always_bad_bits": int(always_bad),
        "rule": "star fits: science drizzle good bits minus saturation and unusable-core bits",
    }


def frame_models(exposures: Sequence, radec: np.ndarray, spec, adapter):
    """
    ``{image name: PSF callable}`` of per-chip tier-1 ePSF models, built only
    for chips that hold at least one test star, and the per-chip record.
    """
    import warnings

    from astropy.io import fits
    from astropy.wcs import WCS, FITSFixedWarning

    from ..package.frames import unique_exposure_identities
    from ..psf import frame_epsf as frame_epsf_mod

    exposures = list(exposures)
    # The same identity as frame packaging and iter_exposure_images: JWST
    # exposures in one visit share their first filename token, so keying on it
    # would let one chip's model replace another's. Duplicates raise.
    roots = unique_exposure_identities(exposures)
    psfs, record, models = {}, [], {}
    for path, root in zip(exposures, roots):
        with fits.open(path) as hdul, warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            for hdu in [h for h in hdul if h.name == "SCI"]:
                extver = int(hdu.ver)
                ny, nx = hdu.data.shape
                xy = np.asarray(WCS(hdu.header, fobj=hdul).all_world2pix(radec, 0))
                on = np.isfinite(xy).all(axis=1) & (xy[:, 0] >= 10) & (xy[:, 0] < nx - 10) \
                    & (xy[:, 1] >= 10) & (xy[:, 1] < ny - 10)
                name = f"{root}_{extver}"
                if not on.any():
                    continue
                model, diag = frame_epsf_mod.frame_epsf_model(hdul, extver, spec, adapter)
                record.append({"image": name, "n_test_stars_on_chip": int(on.sum()), **diag})
                if model is not None:
                    psfs[name] = st.model_psf(model)
                    models[name] = model
    return psfs, record, models


def native_pixels_per_fwhm(models: Dict, native_scale: float, source: str = "frame_epsf") -> Dict:
    """
    Pixels per FWHM of native PSF models (one per exposure chip): each model
    evaluated centred on a 25 x 25 native-pixel grid, the median over chips.
    """
    yy, xx = np.mgrid[0:25, 0:25].astype(float)
    per = {}
    for name, model in models.items():
        img = np.asarray(model.evaluate(xx, yy, 1.0, 12.0, 12.0), dtype=float)
        per[name] = st.pixels_per_fwhm(img, native_scale, native_scale)["pixels_per_fwhm"]
    vals = [v for v in per.values() if np.isfinite(v)]
    return {
        "pixels_per_fwhm": float(np.median(vals)) if vals else None,
        "per_image": per,
        "source": source,
        "native_pixel_scale": float(native_scale),
        "method": "elliptical Moffat geometric-mean FWHM of the native PSF, median over images",
    }


def run_star_tests(
    *,
    sci,
    header,
    noise,
    psf_full,
    stars,
    star_image,
    exposures: Sequence,
    spec,
    adapter,
    out_dir: Path,
    drizzle_record: Optional[Dict] = None,
    star_selection: Optional[Dict] = None,
    validate_exposures: bool = False,
    native_psf: Optional[Dict] = None,
) -> Dict:
    """
    Run the star tests and return the ``validation`` block (stamps written to
    disk). Mosaic-side tests always; exposure-side tests (frame ePSF builds,
    exposure aliasing fits, native-vs-drizzled) only with ``validate_exposures``.
    ``native_psf`` (``{"models": {chip name: model}, "fwhm_models": ...}``) is
    a PSF route's own native PSF per chip (``psf_backend="stdpsf"``); when given,
    the exposure side scores against it and no frame ePSF is built.
    """
    from astropy.wcs import WCS

    t0 = time.time()
    block: Dict = {"stamps_file": None, "timing_s": {}}
    block["pixels_per_fwhm"] = {
        "drizzled_kernel": st.pixels_per_fwhm(psf_full, spec.final_scale, adapter.native_scale),
        "native": {"skipped": "validate_exposures=False: no native PSF built in this run"
                   if not validate_exposures else "no native PSF available"},
    }
    mosaic = mosaic_image(sci, noise, header)
    drizzled = st.kernel_psf(psf_full)

    if stars is None or len(stars) == 0:
        reason = "no route-A star list (no stars selected)"
        block.update(stars_used=[], heldout_chi2={"skipped": reason}, aliasing={"skipped": reason},
                     native_vs_drizzled={"skipped": reason})
        return block
    xy = np.column_stack([np.asarray(stars["xcentroid"], float), np.asarray(stars["ycentroid"], float)])
    radec = np.asarray(WCS(header).pixel_to_world_values(xy[:, 0], xy[:, 1]), dtype=float).T
    ids = [f"s{i:03d}" for i in range(len(xy))]
    block["stars_used"] = [{"star": sid, "x": float(x), "y": float(y), "ra": float(r), "dec": float(d)}
                           for sid, (x, y), (r, d) in zip(ids, xy, radec)]
    block["star_reference"] = (star_selection or {}).get("reference")
    results = []

    # (b) held-out chi-squared
    t = time.time()
    backend = getattr(spec, "psf_backend", None) or getattr(adapter, "default_psf_backend", "epsf")
    route_a = (backend == "epsf" and not getattr(spec, "psf_from_frames", False)
               and getattr(adapter, "observatory", None) != "keck")
    library_route = backend == "stdpsf" and not getattr(spec, "psf_from_frames", False)
    try:
        if route_a:
            from ..psf import epsf as epsf_mod

            def build(idx):
                _p, full, _d = epsf_mod.build_epsf(star_image, stars[np.asarray(idx)], spec.psf_shape,
                                                   spec.psf_full_shape)
                return st.kernel_psf(full)
        else:
            def build(idx):
                return drizzled
        res = st.heldout_chi2(mosaic, xy, build, star_ids=ids)
        res["summary"]["held_out"] = bool(route_a or library_route)
        res["summary"]["psf"] = (
            "route A ePSF rebuilt from the build half" if route_a else
            "the shipped STScI library kernel (only the build half fitted the focus: stars held out)"
            if library_route else
            "the shipped kernel (this route is not rebuilt per half: stars not held out)")
        results.append(res)
        block["heldout_chi2"] = st.strip_stamps(res)
    except Exception as err:  # noqa: BLE001 - one test failing must not lose the others
        block["heldout_chi2"] = {"skipped": f"{type(err).__name__}: {err}"}
    block["timing_s"]["heldout_chi2"] = round(time.time() - t, 2)

    # Exposure side availability
    exp_reason = None
    if not validate_exposures:
        exp_reason = "validate_exposures=False"
    elif getattr(adapter, "observatory", None) not in ("hst", "jwst"):
        exp_reason = ("exposure-level star tests need calibrated exposures with SCI/ERR/DQ "
                      f"(HST, JWST); observatory {getattr(adapter, 'observatory', None)!r}")
    elif not exposures:
        exp_reason = "no calibrated exposures available"
    native, frame_record = None, []
    native_route = "frame ePSF model per chip (tier 1, oversampled)"
    if native_psf is not None:
        native_route = "STScI library PSF per chip at the target (psf_backend='stdpsf', the route's own native PSF)"
    if exp_reason is None and native_psf is not None:
        models = dict(native_psf.get("models") or {})
        if models:
            native = st.per_image_psf({name: st.model_psf(m) for name, m in models.items()})
            frame_record = [{"image": name} for name in sorted(models)]
            block["pixels_per_fwhm"]["native"] = native_pixels_per_fwhm(
                native_psf.get("fwhm_models") or models, adapter.native_scale, source="stdpsf")
        else:
            exp_reason = "the library PSF route returned no per-chip model"
    elif exp_reason is None:
        t = time.time()
        try:
            psfs, frame_record, models = frame_models(exposures, radec, spec, adapter)
            if psfs:
                native = st.per_image_psf(psfs)
                block["pixels_per_fwhm"]["native"] = native_pixels_per_fwhm(models, adapter.native_scale)
            else:
                exp_reason = "no exposure chip yielded a tier-1 frame ePSF (too few stars per chip)"
        except Exception as err:  # noqa: BLE001
            exp_reason = f"frame ePSF build failed: {type(err).__name__}: {err}"
        block["timing_s"]["frame_epsf"] = round(time.time() - t, 2)
    block["native_psf"] = {"route": native_route,
                           "frames": frame_record, **({"skipped": exp_reason} if exp_reason else {})}
    if exp_reason and "skipped" in block["pixels_per_fwhm"]["native"]:
        block["pixels_per_fwhm"]["native"] = {"skipped": exp_reason}
    dq_policy = star_fit_dq_policy(adapter, drizzle_record, len(exposures or ()))
    block["star_fit_dq"] = dq_policy
    ok_bits = dq_policy["ok_bits"]

    def images():
        return st.iter_exposure_images(exposures, ok_bits=ok_bits)

    # (a) aliasing
    t = time.time()
    try:
        res = st.aliasing_test(images() if native is not None else None, mosaic, radec, native, drizzled,
                               native_scale=adapter.native_scale, mosaic_scale=spec.final_scale,
                               star_ids=ids)
        if exp_reason:
            res["summary"]["pooled"]["exposures"] = {"skipped": exp_reason}
            res["summary"]["common"] = {"skipped": exp_reason}
        res["summary"]["variance"] = "exposures: ERR**2; drizzle: noise map**2"
        res["summary"]["exposure_ok_bits"] = ok_bits
        results.append(res)
        block["aliasing"] = st.strip_stamps(res)
    except Exception as err:  # noqa: BLE001
        block["aliasing"] = {"skipped": f"{type(err).__name__}: {err}"}
    block["timing_s"]["aliasing"] = round(time.time() - t, 2)

    # (c) native vs drizzled
    t = time.time()
    if native is None:
        block["native_vs_drizzled"] = {"skipped": exp_reason}
    else:
        try:
            res = st.native_vs_drizzled_ratio(images(), mosaic, radec, native, drizzled, star_ids=ids,
                                              native_scale=adapter.native_scale, mosaic_scale=spec.final_scale)
            res["summary"]["psf"] = (
                "native: the STScI library PSF per chip; drizzled: the same library PSF drizzled at the "
                "target (the shipped kernel)" if native_psf is not None else
                "native: frame ePSF per chip; drizzled: the shipped mosaic kernel "
                "(T7 drizzled the same PSF at each star; this compares routes)")
            results.append(res)
            block["native_vs_drizzled"] = st.strip_stamps(res)
        except Exception as err:  # noqa: BLE001
            block["native_vs_drizzled"] = {"skipped": f"{type(err).__name__}: {err}"}
    block["timing_s"]["native_vs_drizzled"] = round(time.time() - t, 2)

    if results:
        path = Path(out_dir) / STAMPS_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        block["n_stamps"] = st.save_stamps(path, *results)
        block["stamps_file"] = STAMPS_FILE
    block["timing_s"]["total"] = round(time.time() - t0, 2)
    return block
