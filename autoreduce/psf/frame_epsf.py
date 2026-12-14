"""
Per-frame native-pixel ePSFs for the frame-products mode (issue #21).

The frames the mode packages are undrizzled — their PSF lives in native,
geometrically distorted chip pixels, so the mosaic's drizzled ePSF is the
wrong kernel for fitting them. Tier 1 builds an ePSF from the frame's own
full chip. DQ-flagged pixels (~3% of a real ACS chip: hot/warm/dead pixels
plus driz_cr cosmic rays) are patched with a local median **in the
estimator's working image only** — the shipped data products are never
touched. Rejection-on-contact is not an option at that flag density (no
stamp window is clean), and the patch also erases flagged cosmic rays from
the candidate pool in multi-exposure visits (single-exposure visits carry
no CR flags; the sharpness/roundness cuts are then the only CR screen —
both cases recorded as `cr_screen` in the diagnostics).

Insufficient stars is a *recorded outcome, not a hard stop* — a deliberate
deviation from the mosaic path's tier-2 escalation: one ~500 s exposure
legitimately may lack the minimum usable stars, and the frame's data
products remain useful without a PSF. The manifest and a loud runtime
notice say so; the TinyTim / model-PSF tier is the roadmap upgrade.
"""

from typing import Dict, Optional, Tuple

import numpy as np

from ..instruments import InstrumentAdapter
from ..target import TargetSpec
from . import epsf as epsf_mod
from . import stars as stars_mod


def _native_peak_max(bunit: str, exptime: float, adapter, selection):
    """The saturation cap in the frame's own units, or None.

    A star saturates when its rate fills the well within the exposure; the
    frame is a single exposure, so the cap is the fractional full well in
    ELECTRONS, or that divided by EXPTIME for e-/s frames (WFC3/IR). For
    surface-brightness frames (JWST MJy/sr) a full-well cut is meaningless
    and saturated cores arrive blanked from level 2 — ``None`` disables the
    cut, exactly as the mosaic path does.
    """
    cap = selection.saturation_fraction * adapter.saturation_dn
    unit = bunit.strip().upper()
    if unit in ("ELECTRONS", "ELECTRON"):
        return cap
    if unit in ("ELECTRONS/S", "ELECTRON/S", "ELECTRONS/SEC"):
        if not np.isfinite(exptime) or exptime <= 0.0:
            raise ValueError(
                f"cannot form an e-/s saturation cap without a positive "
                f"EXPTIME: {exptime}"
            )
        return cap / exptime
    if unit == "MJY/SR":
        return None
    raise ValueError(
        f"unrecognised frame BUNIT {bunit!r} — expected ELECTRONS[/S] (HST) "
        "or MJy/sr (JWST) calibrated products"
    )


def _select_frame_stars(work, dq, hdr, primary, adapter, selection, target_xy):
    """
    ``find_stars`` on one native frame with the saturation policy of route A
    (PyAutoReduce#97 phase 4a, #111 Astra finding 4).

    Up-the-ramp detectors (WFC3/IR, NIRCam) fit the rate from unsaturated
    reads, so the full-well / EXPTIME cut would reject usable bright stars
    (91 e-/s on a 599 s F160W exposure). For them the rate cut is dropped and
    a candidate is rejected when this frame's own DQ carries
    ``adapter.saturation_dq_bits`` within 1.5 pixels of its centroid. Other
    detectors keep the full-well cut. Returns ``(found, saturation record)``.
    """
    from . import star_identity

    if getattr(adapter, "up_the_ramp", False):
        bits = int(getattr(adapter, "saturation_dq_bits", 0))
        found = stars_mod.find_stars(work, selection, target_xy=target_xy, peak_max=None)
        record = {"method": "frame_dq" if bits else "none", "peak_max": None, "dq_bits": bits,
                  "rate_cut_dropped": "up-the-ramp detector: the rate is fit from unsaturated reads"}
        if found is not None and bits:
            flagged = star_identity.saturated_at_pixels(
                dq, found["xcentroid"], found["ycentroid"], bits
            )
            record["n_removed_by_saturation_cut"] = int(flagged.sum())
            found = found[~flagged]
        return found, record
    from ..package.frames import _exposure_time

    peak_max = _native_peak_max(
        str(hdr.get("BUNIT", "")), _exposure_time(primary), adapter, selection
    )
    found = stars_mod.find_stars(work, selection, target_xy=target_xy, peak_max=peak_max)
    return found, {"method": "rate_cut" if peak_max is not None else "none", "peak_max": peak_max}


def _prepare_frame(
    hdul, extver: int, spec: TargetSpec, adapter: InstrumentAdapter, sky=None
):
    """Shared native-frame preprocessing for the per-frame PSF back-ends.

    Returns ``(work, err, found, n_patched)`` — the sky-subtracted, DQ-patched
    working image, the matched per-pixel ERR array (``None`` if the frame has
    none), the ``find_stars`` candidate table, and the patched-pixel count.
    Both the photutils (:func:`build_frame_epsf`) and STARRED
    (:func:`starred_epsf.build_starred_frame_epsf`) frame builders share this so
    the star selection is identical across back-ends.

    Sky-subtracted working image with bad pixels local-median patched —
    estimator input only (see module docstring); the patch is smooth, so a
    patched hot pixel or cosmic ray cannot pass the star sharpness cuts. "Bad"
    follows the per-observatory DQ policy: HST bits all mark suspect data; JWST
    informational bits (JUMP_DET etc.) ride good pixels — patching those would
    smooth large fractions of a NIRCam chip, so only DO_NOT_USE is patched.

    The sky subtracted is the frame products' (:func:`frames.frame_sky`): on
    HST measured on the full chip, since ``MDRIZSKY`` is not the sky; on JWST
    skymatch's ``BKGLEVEL``. ``sky`` passes in a level already measured for
    this chip (the frame-products caller), so it is measured once.
    """
    from astropy.wcs import WCS

    sci_hdu = hdul["SCI", extver]
    dq = hdul["DQ", extver].data
    hdr = sci_hdu.header
    primary = hdul[0].header

    # The target's position, through the full distortion model the cutout
    # uses: the sky's exclusion disc and the star selection's exclusion.
    wcs_full = WCS(hdr, fobj=hdul, naxis=2)
    x, y = wcs_full.world_to_pixel_values(spec.ra, spec.dec)
    if sky is None:
        from ..package.frames import frame_sky

        sky = frame_sky(hdul, extver, adapter, (float(x), float(y)))["level"]
    work = sci_hdu.data.astype(float) - sky
    if adapter.observatory == "jwst":
        bad = (dq & 1) != 0
    else:
        bad = dq != 0
    n_patched = int(bad.sum())
    if n_patched:
        from scipy.ndimage import median_filter

        work = np.where(bad, median_filter(work, size=5), work)

    # Per-pixel noise for noise-weighted back-ends (STARRED weights each star by
    # its noise). Both HST _flc/_flt and JWST _cal frames carry an ERR extension.
    try:
        err = np.asarray(hdul["ERR", extver].data, dtype=float)
    except KeyError:
        err = None

    # Exclude stars near the target itself, exactly as the mosaic path does.
    selection = stars_mod.StarSelection()
    found, saturation = _select_frame_stars(
        work, dq, hdr, primary, adapter, selection, (float(x), float(y))
    )
    if found is not None:
        found.meta["saturation"] = saturation
    return (
        work,
        err,
        found,
        n_patched,
        primary,
        (float(x), float(y)),
        sci_hdu.data.shape,
    )


def build_frame_epsf(
    hdul,
    extver: int,
    spec: TargetSpec,
    adapter: InstrumentAdapter,
    sky: Optional[float] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict]:
    """
    Tier-1 ePSF from one calibrated frame's full chip.

    Returns ``(psf, psf_full, diagnostics)``; ``(None, None, diagnostics)``
    when fewer than the minimum usable stars survive — the caller records
    the outcome and ships the frame without PSF products. ``sky``: the
    chip's sky if already measured (see :func:`_prepare_frame`).
    """
    work, _err, found, n_patched, primary, target_xy, det_shape = _prepare_frame(
        hdul, extver, spec, adapter, sky=sky
    )

    cr_screen = "DQ-patched" if n_patched else "shape-cuts-only"
    try:
        psf, psf_full, diag = epsf_mod.build_epsf(
            work, found, spec.psf_shape, spec.psf_full_shape
        )
    except epsf_mod.InsufficientStarsError as err:
        tier1 = {
            "reason": str(err),
            "n_candidates": 0 if found is None else int(len(found)),
            "n_patched_pixels": n_patched,
            "cr_screen": cr_screen,
        }
        if adapter.observatory == "jwst":
            # Tier 2b (issue #29): STPSF model at the frame's detector
            # position — keeps every JWST frame modelable. A missing stpsf
            # install is a recorded outcome; any other failure is a real
            # bug and stays loud.
            from . import stpsf_model

            try:
                psf, psf_full, diag2b = stpsf_model.model_frame_psf(
                    primary,
                    target_xy,
                    spec,
                    adapter,
                    det_shape=det_shape,
                )
            except ImportError as ierr:
                return (
                    None,
                    None,
                    {"method": "none", "tier2b": f"unavailable: {ierr}", **tier1},
                )
            return (
                psf,
                psf_full,
                {
                    **diag2b,
                    "tier1_reason": tier1["reason"],
                    "n_candidates": tier1["n_candidates"],
                    "n_patched_pixels": tier1["n_patched_pixels"],
                    "cr_screen": tier1["cr_screen"],
                },
            )
        return None, None, {"method": "none", **tier1}
    diag = {
        "method": "epsf-frame-tier1",
        **{k: v for k, v in diag.items() if k != "method"},
        "n_patched_pixels": n_patched,
        "cr_screen": cr_screen,
    }
    return psf, psf_full, diag


def frame_epsf_model(hdul, extver: int, spec: TargetSpec, adapter: InstrumentAdapter):
    """
    The oversampled tier-1 ePSF model of one frame chip, for evaluation at a
    star's sub-pixel position (the star tests, PyAutoReduce#108).

    Same preprocessing and star selection as :func:`build_frame_epsf`.
    Returns ``(model, diagnostics)``; ``(None, diagnostics)`` when too few
    stars survive (no tier-2 substitute: a model PSF is not this route).
    """
    work, _err, found, n_patched, _primary, _xy, _shape = _prepare_frame(
        hdul, extver, spec, adapter
    )
    try:
        _psf, _psf_full, diag, model = epsf_mod.build_epsf(
            work, found, spec.psf_shape, spec.psf_full_shape, return_model=True
        )
    except epsf_mod.InsufficientStarsError as err:
        return None, {
            "method": "none",
            "reason": str(err),
            "n_candidates": 0 if found is None else int(len(found)),
            "n_patched_pixels": n_patched,
        }
    return model, {
        "method": "epsf-frame-tier1",
        "n_stars_used": diag.get("n_stars_used"),
        "fwhm_pix": diag.get("fwhm_pix"),
        "n_patched_pixels": n_patched,
        "saturation": found.meta.get("saturation"),
    }
