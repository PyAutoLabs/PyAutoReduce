"""
Per-exposure frame products (roadmap "Per-exposure frame products") — the
opt-in packaging mode that ships every calibrated ``_flc``/``_flt`` chip as a
modeling-ready native-pixel product set alongside the drizzled mosaic:

    frames/manifest.json
    frames/<rootname>_chip<EXTVER>/{data.fits, noise_map.fits,
                                    dq.fits, cr_mask.fits}

A packaging mode, not a new pipeline: it consumes the exposures the standard
stages already prepared (CTE-corrected units from MAST, driz_cr CR flags in
DQ, tweakreg-refined WCS in the headers) and never touches the mosaic path.

Per-frame noise is the calacs/calwf3-propagated ERR extension — native-pixel
Poisson + read noise, no correlated-noise factor (nothing has been
resampled). Bad pixels (any DQ bit the adapter does not list as harmless on a
frame, the deepCR cosmic-ray mask, off-chip or
non-finite coverage) use the mosaic's masked-by-noise convention, so each
frame's ``data.fits`` + ``noise_map.fits`` load directly as an imaging
dataset and drop out of any chi^2. The raw ``dq.fits`` and ``cr_mask.fits``
keep the full bit information for consumers wanting a different policy.

Sky: HST frames subtract the sky measured on each full chip
(:func:`autoreduce.sky.exposure.hst_chip_sky`), not the chip's ``MDRIZSKY``.
The files' ``MDRIZSKY`` is what MAST's pipeline wrote, and for WFC3/IR it
used ``skymethod="match"``, which records only the offsets between exposures
(0.00-0.10 e-/s on slacs1430+4105 F160W against a blank sky of 0.44-0.54
e-/s); the library's own drizzle does not rewrite it (details in
:mod:`autoreduce.sky.exposure`). The manifest keeps it as ``mdrizsky``
beside the measured sky. JWST frames subtract image3
skymatch's ``BKGLEVEL``.

The cutout header carries the frame's SIP WCS (``relax=True``); the NPOL /
D2IM lookup-table distortion is not FITS-serializable (~0.1 px), so the
manifest also records ``target_pixel`` — the target projected through the
full distortion model — as the exact per-frame registration anchor, and
``registration.jacobian_arcsec_per_px``, the linear pixel-to-sky map at that
point (:func:`local_jacobian`). The linear map is for modelling near the
target: its measured error is recorded beside it, because distortion makes it
wrong by 0.2-0.5 px at the corners of a default HST cutout (PyAutoReduce#134).

Exposure pixels are not square, so each entry also carries the (y, x) pixel
scales and the angle between the pixel axes, both from that linear map
(:func:`pixel_geometry`). The manifest's single ``native_scale`` is nominal.
"""

import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..instruments import InstrumentAdapter
from ..noise import rms as rms_mod
from ..target import TargetSpec
from . import cosmic_rays as cr_mod

# 7: Keck frames record target_pixel as [x, y] like the others; up to 6 they
# recorded [y, x]. A cr_method="deepcr" reduction records driz_cr_run false; up
# to 6 it recorded true, although no stack rejection ran.
MANIFEST_VERSION = 7

# The Jacobian's error is recorded within this radius of the target (the usual
# size of a lens-modelling mask) and at the cutout corners.
JACOBIAN_ERROR_RADIUS_ARCSEC = 3.5


PRODUCT_SUFFIXES = ("_cal", "_crf", "_flc", "_flt")


def exposure_identity(path, primary=None) -> str:
    """
    The exposure (+ detector) identity of one calibrated file, lower case.

    HST primaries carry ROOTNAME; JWST files don't — their stem minus the
    product suffix (``jw..._nrcb1``) is the exposure+detector identity. The
    naive ``split('_')[0]`` collides across a JWST visit (every exposure and
    detector shares the ``jw<program><obs><visit>`` prefix). Shared by frame
    packaging and the star tests (PyAutoReduce#111, Astra finding 1) so both
    name an exposure the same way.
    """
    stem = Path(str(path)).stem
    for suffix in PRODUCT_SUFFIXES:
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    root = str((primary or {}).get("ROOTNAME", "") or "").strip().lower()
    return root or stem.lower()


def unique_exposure_identities(paths, primaries=None) -> List[str]:
    """
    :func:`exposure_identity` of every path, raising ``ValueError`` on a
    repeat: two files with one identity are the same exposure ingested twice
    (or a naming collision), and keying products by identity would silently
    let one overwrite the other.
    """
    seen: Dict[str, str] = {}
    out = []
    for i, path in enumerate(paths):
        primary = primaries[i] if primaries is not None else _primary_header(path)
        ident = exposure_identity(path, primary)
        if ident in seen:
            raise ValueError(
                f"duplicate exposure identity {ident!r}: {seen[ident]} and "
                f"{Path(str(path)).name} would share one key"
            )
        seen[ident] = Path(str(path)).name
        out.append(ident)
    return out


def _primary_header(path):
    from astropy.io import fits

    return fits.getheader(path, 0)


class _ChipSkip(Exception):
    """A chip that cannot ship a cutout (no overlap with the target region)."""


def frame_cutout_shape(
    cutout_shape: Tuple[int, int], final_scale: float, native_scale: float
) -> Tuple[int, int]:
    """
    Native-pixel cutout shape covering the mosaic cutout's sky footprint.

    Derived from the existing dials (no new user-facing shape): the mosaic
    cutout spans ``cutout_shape * final_scale`` arcsec, so the frame cutout
    spans the same sky at ``native_scale``, odd-forced so the target has a
    centre pixel like every other product.
    """
    if final_scale <= 0.0 or native_scale <= 0.0:
        raise ValueError(
            f"scales must be positive: final {final_scale}, native {native_scale}"
        )

    def _one(n: int) -> int:
        m = int(np.ceil(n * final_scale / native_scale))
        return m if m % 2 == 1 else m + 1

    return (_one(cutout_shape[0]), _one(cutout_shape[1]))


def _units_to_cps(bunit: str, exptime: float) -> Tuple[float, str, str]:
    """(factor, provenance note, output BUNIT) for the frame's SCI/ERR.

    HST frames are taken to e-/s so all frames + mosaic share the cps flux
    scale; JWST frames stay in their native surface-brightness units
    (defaults-first — MJy/sr is what calwebb delivers and what the mosaic
    keeps).
    """
    unit = bunit.strip().upper()
    if unit in ("ELECTRONS/S", "ELECTRON/S", "ELECTRONS/SEC"):
        return 1.0, "none (already e-/s)", "ELECTRONS/S"
    if unit in ("ELECTRONS", "ELECTRON"):
        if not np.isfinite(exptime) or exptime <= 0.0:
            raise ValueError(
                f"cannot convert ELECTRONS to e-/s without a positive EXPTIME: "
                f"{exptime}"
            )
        return 1.0 / exptime, "SCI,ERR / EXPTIME", "ELECTRONS/S"
    if unit == "MJY/SR":
        return 1.0, "none (native MJy/sr)", "MJy/sr"
    raise ValueError(
        f"unrecognised frame BUNIT {bunit!r} — expected ELECTRONS[/S] (HST) "
        "or MJy/sr (JWST) calibrated products"
    )


def _exposure_time(primary) -> float:
    """Exposure time across observatories: HST EXPTIME, JWST XPOSURE/EFFEXPTM."""
    for key in ("EXPTIME", "XPOSURE", "EFFEXPTM"):
        if key in primary:
            return float(primary[key])
    return 0.0


def _sky_level(primary, hdr) -> Tuple[float, Optional[str]]:
    """(sky level, keyword) — the JWST image3 skymatch ``BKGLEVEL``.

    JWST only: skymatch records the matched sky rather than subtracting it
    from the ``_cal`` frames; absence means sky matching did not run (a
    legitimate configuration), recorded as 0.0 with no keyword. HST frames
    measure their sky (:func:`frame_sky`): ``MDRIZSKY`` is not the sky.
    """
    for source in (hdr, primary):
        if "BKGLEVEL" in source:
            return float(source["BKGLEVEL"]), "BKGLEVEL"
    return 0.0, None


def frame_sky(hdul, extver: int, adapter: InstrumentAdapter, target_xy) -> Dict:
    """
    The sky to subtract from one calibrated chip, with its record.

    HST: measured on the full chip (:func:`autoreduce.sky.exposure.hst_chip_sky`),
    in the chip's own data units, with the chip's ``MDRIZSKY`` kept beside it
    as ``mdrizsky``. JWST: image3 skymatch's ``BKGLEVEL`` (:func:`_sky_level`).
    Returns ``{"level", "keyword", "method", ...}``; ``level`` is what is
    subtracted.
    """
    if adapter.observatory == "jwst":
        level, keyword = _sky_level(hdul[0].header, hdul["SCI", extver].header)
        return {
            "level": level,
            "keyword": keyword,
            "method": "skymatch BKGLEVEL" if keyword else "none (no BKGLEVEL)",
        }
    from ..sky.exposure import hst_chip_sky

    record = hst_chip_sky(hdul, extver, target_xy, adapter.native_scale)
    record["keyword"] = None
    return record


def _tangent_offsets(ra, dec, ra0: float, dec0: float) -> np.ndarray:
    """(east, north) arcsec of sky positions on the tangent plane at (ra0, dec0), shape (2, n)."""
    ra, dec, ra0, dec0 = (np.radians(v) for v in (ra, dec, ra0, dec0))
    cos_c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    east = np.cos(dec) * np.sin(ra - ra0) / cos_c
    north = (
        np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)
    ) / cos_c
    return np.degrees(np.stack([east, north])) * 3600.0


def local_jacobian(
    wcs,
    x: float,
    y: float,
    shape: Tuple[int, int],
    radius_arcsec: float = JACOBIAN_ERROR_RADIUS_ARCSEC,
) -> Tuple[np.ndarray, Dict]:
    """
    The linear pixel-to-sky map of ``wcs`` at 0-based pixel ``(x, y)``, and
    how far it is from the full WCS around that point.

    Returns ``(jacobian, error)``. ``jacobian`` is
    ``[[east/dx, east/dy], [north/dx, north/dy]]`` in arcsec per native pixel
    (the mosaic CD-matrix convention, docs/design/fits_contract.md), from
    central differences over one pixel. ``error`` holds the largest
    difference, in native pixels, between the linear map and ``wcs``: on a
    disc of ``radius_arcsec`` and at the corners of a ``shape`` cutout
    centred on the point.
    """
    ra0, dec0 = (float(v) for v in wcs.pixel_to_world_values(x, y))

    def sky(dx, dy):
        ra, dec = wcs.pixel_to_world_values(x + np.asarray(dx), y + np.asarray(dy))
        return _tangent_offsets(ra, dec, ra0, dec0)

    s = sky([0.5, -0.5, 0.0, 0.0], [0.0, 0.0, 0.5, -0.5])
    jacobian = np.stack([s[:, 0] - s[:, 1], s[:, 2] - s[:, 3]], axis=1)
    inverse = np.linalg.inv(jacobian)

    def max_error_px(pix):
        return float(np.hypot(*(inverse @ sky(*pix) - pix)).max())

    angle = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    ring = np.stack([np.cos(angle), np.sin(angle)])
    disc = inverse @ np.hstack([f * radius_arcsec * ring for f in (0.25, 0.5, 0.75, 1.0)])
    hy, hx = (shape[0] - 1) / 2.0, (shape[1] - 1) / 2.0
    corners = np.array([[-hx, hx, -hx, hx], [-hy, -hy, hy, hy]])
    return jacobian, {
        "radius_arcsec": float(radius_arcsec),
        "within_radius": max_error_px(disc),
        "cutout_corner": max_error_px(corners),
    }


def pixel_geometry(jacobian) -> Dict:
    """
    The shape of one pixel on the sky, from ``[[east/dx, east/dy], [north/dx,
    north/dy]]`` in arcsec per pixel (:func:`local_jacobian`).

    ``pixel_scales_arcsec`` is the length of a one-pixel step along y and
    along x, in that (y, x) order. ``pixel_axes_angle_deg`` is the angle on
    the sky between the two steps: 90 for a rectangular pixel. Away from 90
    the pixel is skewed, which no pair of scales can describe.
    """
    x_step, y_step = np.asarray(jacobian, dtype=float).T
    scale_x, scale_y = float(np.hypot(*x_step)), float(np.hypot(*y_step))
    cosine = np.clip(x_step @ y_step / (scale_x * scale_y), -1.0, 1.0)
    return {
        "pixel_scales_arcsec": [scale_y, scale_x],
        "pixel_axes_angle_deg": float(np.degrees(np.arccos(cosine))),
    }


def relative_roll_deg(jacobian, reference) -> Optional[float]:
    """
    Roll of one frame relative to another from their Jacobians: the change in
    the position angle (east of north) of the pixel axes, in degrees, as the
    rotation closest to ``jacobian @ inv(reference)``. None when one frame is
    mirrored with respect to the other, so no rotation relates them.
    """
    m = np.asarray(jacobian, dtype=float) @ np.linalg.inv(np.asarray(reference, dtype=float))
    if np.linalg.det(m) <= 0.0:
        return None
    return float(np.degrees(np.arctan2(m[0, 1] - m[1, 0], m[0, 0] + m[1, 1])))


def _sip_only_header(hdr):
    """
    Copy of a SCI header with the lookup-table distortion keywords removed.

    HST calibrated headers carry CPDIS/DP (NPOL) and D2IM lookup-table
    distortion that only resolves against the open HDUList; astropy's WCS
    raises if they are parsed without it. The frame cutout ships the SIP
    part only, so strip the lookup keywords rather than carrying dead
    references to extensions the cutout file does not have.
    """
    out = hdr.copy()
    for card in list(out.cards):
        if str(card.keyword).startswith(("CPDIS", "CPERR", "DP1", "DP2", "D2IM")):
            out.remove(card.keyword, ignore_missing=True, remove_all=True)
    return out


def _write_product(data: np.ndarray, header, out_path: Path, dtype) -> None:
    from astropy.io import fits

    fits.PrimaryHDU(data.astype(dtype), header=header).writeto(out_path, overwrite=True)


def _package_one_chip(
    hdul,
    extver: int,
    spec: TargetSpec,
    adapter: InstrumentAdapter,
    shape: Tuple[int, int],
    chip_dir: Path,
    cr_masker,
    library_model=None,
) -> Dict:
    """One SCI chip -> data/noise/dq/cr_mask FITS + its manifest entry."""
    from astropy.nddata import Cutout2D
    from astropy.nddata.utils import NoOverlapError
    from astropy.wcs import WCS

    primary = hdul[0].header
    sci_hdu = hdul["SCI", extver]
    err = hdul["ERR", extver].data
    dq = hdul["DQ", extver].data
    hdr = sci_hdu.header

    # Project the target through the full distortion model (SIP + NPOL/D2IM
    # lookup tables — resolvable only with the open HDUList, exactly as the
    # footprint filter does); this is the registration anchor.
    wcs_full = WCS(hdr, fobj=hdul, naxis=2)
    x, y = wcs_full.world_to_pixel_values(spec.ra, spec.dec)
    if not (np.isfinite(x) and np.isfinite(y)):
        raise _ChipSkip("target does not project onto the chip")

    # The written header uses the SIP-only WCS (FITS-serializable); the
    # lookup-table residual (~0.1 px) is recorded in the manifest note.
    # The NPOL/D2IM keywords must be stripped first: astropy raises on a
    # CPDIS/D2IM header parsed without the open HDUList (fobj).
    wcs_sip = WCS(_sip_only_header(hdr), naxis=2)
    try:
        cut = Cutout2D(
            sci_hdu.data.astype(float),
            position=(float(x), float(y)),
            size=shape,
            wcs=wcs_sip,
            mode="partial",
            fill_value=np.nan,
        )
    except NoOverlapError:
        raise _ChipSkip("no overlap with the target cutout region")
    cut_slices = cut.slices_original
    err_cut = np.full(shape, np.nan)
    dq_cut = np.zeros(shape, dtype=np.int32)
    err_cut[cut.slices_cutout] = err[cut_slices].astype(float)
    dq_cut[cut.slices_cutout] = dq[cut_slices].astype(np.int32)
    sci_cut_native = cut.data
    offchip = ~np.isfinite(sci_cut_native)

    # deepCR sees the frame as trained on: native units, sky pedestal in.
    cr_mask = cr_masker(sci_cut_native)

    # The calibrated frames keep their sky; subtract it so frames share the
    # mosaic's zero level. HST: measured on the full chip (MDRIZSKY is not
    # the sky, see the module docstring); JWST: image3 skymatch BKGLEVEL.
    sky_record = frame_sky(hdul, extver, adapter, (float(x), float(y)))
    sky = sky_record["level"]
    exptime = _exposure_time(primary)
    factor, conversion, out_bunit = _units_to_cps(str(hdr.get("BUNIT", "")), exptime)
    sci_cps = (sci_cut_native - sky) * factor
    err_cps = err_cut * factor

    # DQ policy diverges by observatory: HST DQ bits mark suspect data (any
    # nonzero -> masked), except the bits an adapter lists as harmless on a
    # frame (WFC3/IR: IR blobs and hot pixels, as its drizzle keeps). JWST ramps *remove* cosmic rays during slope
    # fitting, so informational bits (JUMP_DET etc.) ride good pixels — only
    # DO_NOT_USE (bit 0, also set by image3's outlier_detection in _crf
    # products) means bad.
    if adapter.observatory == "jwst":
        dq_bad = (dq_cut & 1) != 0
    else:
        dq_bad = (dq_cut & ~int(getattr(adapter, "frame_ok_dq_bits", 0))) != 0
    bad = (
        dq_bad
        | cr_mask
        | offchip
        | ~np.isfinite(err_cps)
        | (err_cps <= 0.0)
        | ~np.isfinite(sci_cps)
    )
    data_out = np.where(bad, 0.0, sci_cps)
    noise_out = np.where(bad, rms_mod.MASKED_NOISE_VALUE, err_cps)

    out_header = cut.wcs.to_header(relax=True)
    for key in ("INSTRUME", "TELESCOP", "EXPTIME", "EXPSTART", "ROOTNAME"):
        if key in primary:
            out_header[key] = primary[key]
    if "CCDCHIP" in hdr:
        out_header["CCDCHIP"] = hdr["CCDCHIP"]
    data_header = out_header.copy()
    data_header["BUNIT"] = out_bunit

    chip_dir.mkdir(parents=True)
    _write_product(data_out, data_header, chip_dir / "data.fits", np.float32)
    _write_product(noise_out, data_header, chip_dir / "noise_map.fits", np.float32)
    _write_product(dq_cut, out_header, chip_dir / "dq.fits", np.int32)
    _write_product(cr_mask, out_header, chip_dir / "cr_mask.fits", np.uint8)

    target_cut_x, target_cut_y = cut.to_cutout_position((float(x), float(y)))
    jacobian, jacobian_error = local_jacobian(wcs_full, float(x), float(y), shape)
    return {
        "chip": int(extver),
        "ccdchip": int(hdr["CCDCHIP"]) if "CCDCHIP" in hdr else None,
        "dir": chip_dir.name,
        "exptime": exptime,
        "expstart": float(primary["EXPSTART"]) if "EXPSTART" in primary else None,
        "filter": spec.filter_name,
        "unit_conversion": conversion,
        "data_units": out_bunit,
        # sky_subtracted is in the frame's native units, before the e-/s
        # conversion (ELECTRONS for ACS/UVIS, e-/s for WFC3/IR).
        "sky_subtracted": sky,
        "sky_keyword": sky_record["keyword"],
        "sky_method": sky_record["method"],
        **(
            {}
            if adapter.observatory == "jwst"
            else {
                "sky_measured": sky_record["level"],
                "sky_scatter": sky_record["scatter"],
                "n_sky_pixels": sky_record["n_pixels"],
                "sky_exclude_radius_arcsec": sky_record["exclude_radius_arcsec"],
                # MDRIZSKY as the file holds it, written by MAST's pipeline
                # drizzle (WFC3/IR: skymethod "match", so only the offset
                # from the faintest exposure). Kept for comparison; never
                # subtracted.
                "mdrizsky": sky_record["mdrizsky"],
            }
        ),
        "target_pixel": [float(target_cut_x), float(target_cut_y)],
        **pixel_geometry(jacobian),
        "n_masked_pixels": int(bad.sum()),
        "n_cr_pixels": int(cr_mask.sum()),
        "offchip_fraction": float(offchip.mean()),
        # The astrometric solution behind this frame's WCS. The RMS/NMATCHES
        # keywords state the *group's absolute* alignment to the external
        # catalog; the frame-to-frame relative residual modeling consumes is
        # measured separately (see _relative_registration).
        "registration": {
            "wcsname": str(hdr.get("WCSNAME", "unknown")),
            "wcstype": str(hdr.get("WCSTYPE", "unknown")),
            "rms_ra_mas": float(hdr["RMS_RA"]) if "RMS_RA" in hdr else None,
            "rms_dec_mas": float(hdr["RMS_DEC"]) if "RMS_DEC" in hdr else None,
            "nmatches": int(hdr["NMATCHES"]) if "NMATCHES" in hdr else None,
            # The linear pixel-to-sky map at target_pixel, full distortion
            # model; roll_deg is added once the reference frame is known.
            "jacobian_arcsec_per_px": jacobian.tolist(),
            "jacobian_error_px": jacobian_error,
        },
        "psf": _frame_psf(
            hdul, extver, spec, adapter, chip_dir, sky, library_model, (float(x), float(y))
        ),
    }


def _frame_psf(
    hdul, extver, spec, adapter, chip_dir: Path, sky=None, library_model=None, xy=None
) -> Dict:
    """Native PSF for one chip; writes psf files when viable.

    ``library_model`` is the STScI library PSF of this exposure chip, as the
    mosaic's ``psf_backend="stdpsf"`` route fitted it (the HST default). It is
    evaluated at the target's detector position ``xy`` and also written at 4x
    sampling, ``psf_oversampled.fits`` (PyAutoReduce#138).

    Without one, the back-end follows ``spec.psf_backend``: "starred" (Tier-1b
    super-sampled ePSF from the same frame stars; optional GPL/JAX extra),
    otherwise photutils Tier-1. Both share the frame preprocessing and return
    ``None`` when the frame is too star-poor for a PSF.
    """
    oversampled = None
    if library_model is not None:
        from ..psf import stdpsf as stdpsf_mod
        from ..psf.epsf import fit_moffat_fwhm

        psf, psf_full, oversampled = stdpsf_mod.frame_kernels(
            library_model, xy[0], xy[1], spec.psf_shape, spec.psf_full_shape
        )
        diag = {
            "method": "stdpsf-frame",
            "source": "the STScI library PSF of reduction.json[\"psf\"], at the target on this chip",
            "detector_xy": [float(xy[0]), float(xy[1])],
            "target_radec": [float(spec.ra), float(spec.dec)],
            "oversampling": stdpsf_mod.OVERSAMPLING,
            "oversampled_file": "psf_oversampled.fits",
            "pixel_response_included": True,
            **fit_moffat_fwhm(psf),
        }
    elif spec.psf_backend == "starred":
        from ..psf import starred_epsf as starred_mod

        psf, psf_full, diag = starred_mod.build_starred_frame_epsf(
            hdul, extver, spec, adapter, sky=sky
        )
    else:
        from ..psf import frame_epsf as frame_epsf_mod

        psf, psf_full, diag = frame_epsf_mod.build_frame_epsf(
            hdul, extver, spec, adapter, sky=sky
        )
    if psf is not None:
        # Plain kernels, mirroring the mosaic PSF products (no WCS — the
        # kernel is defined on the frame's native pixel grid).
        from astropy.io import fits

        fits.PrimaryHDU(psf.astype(np.float32)).writeto(
            chip_dir / "psf.fits", overwrite=True
        )
        fits.PrimaryHDU(psf_full.astype(np.float32)).writeto(
            chip_dir / "psf_full.fits", overwrite=True
        )
        if oversampled is not None:
            header = fits.Header()
            header["OVERSAMP"] = (diag["oversampling"], "samples per native pixel")
            header["PIXRESP"] = (True, "native pixel response included (effective PSF)")
            fits.PrimaryHDU(oversampled.astype(np.float32), header=header).writeto(
                chip_dir / "psf_oversampled.fits", overwrite=True
            )
    return diag


def _relative_registration(entries: List[Dict], exposures, adapter) -> None:
    """
    Measure every frame's registration residual against the reference frame
    and record it in each entry's ``registration`` block.

    The residual is what a multi-frame modeler actually needs to know: how far
    apart two exposures' WCS solutions put the same sky. It comes from the
    compact sources the two whole exposures share, matched through the full
    distortion model (:mod:`autoreduce.align.source_match`), and is expressed
    in the reference frame's native pixels. With too few common sources it is
    None and flagged unreliable: unmeasured, not zero. The header
    RMS_RA/RMS_DEC record the group's absolute catalog alignment instead,
    which is not the modeling-relevant quantity (issue #19).

    It was measured before by phase correlation of the target cutouts. That
    locks onto structure fixed to the detector (bad pixels, flat-field
    residuals) and then returns the dither, 3-8 px, with a highly significant
    peak (PyAutoReduce#136).
    """
    from ..align import source_match
    from ..validation.star_validation import star_fit_dq_policy

    # The reference is the best-covered frame.
    ref_entry = min(entries, key=lambda e: e["n_masked_pixels"])
    ref_reg = ref_entry["registration"]
    sources = {}
    if len({e["source_file"] for e in entries}) > 1:
        ok_bits = star_fit_dq_policy(adapter, None, len(exposures))["ok_bits"]
        sigma = source_match.centroid_sigma_px(adapter)
        wanted = {e["source_file"] for e in entries}
        sources = {
            Path(p).name: source_match.exposure_sources(p, ok_bits, sigma)
            for p in exposures
            if Path(p).name in wanted
        }
    to_px = np.linalg.inv(np.asarray(ref_reg["jacobian_arcsec_per_px"], dtype=float))

    for entry in entries:
        reg = entry["registration"]
        reg["roll_deg"] = relative_roll_deg(
            reg["jacobian_arcsec_per_px"], ref_reg["jacobian_arcsec_per_px"]
        )
        if entry["source_file"] == ref_entry["source_file"]:
            # The reference, or another chip of the same exposure: one WCS.
            reg.update(
                reference=None if entry is ref_entry else ref_entry["dir"],
                residual_dy_px=0.0,
                residual_dx_px=0.0,
                residual_error_px=None,
                n_registration_sources=None,
                residual_reliable=False,
            )
            continue
        match = source_match.match_offset(
            sources[ref_entry["source_file"]],
            sources[entry["source_file"]],
            adapter.native_scale,
        )
        reg["reference"] = ref_entry["dir"]
        reg["residual_reliable"] = match is not None
        if match is None:
            reg.update(
                residual_dy_px=None,
                residual_dx_px=None,
                residual_error_px=None,
                n_registration_sources=None,
            )
            continue
        dx, dy = to_px @ [match["east_arcsec"], match["north_arcsec"]]
        reg.update(
            residual_dy_px=float(dy),
            residual_dx_px=float(dx),
            residual_error_px=float(
                np.hypot(match["east_err_arcsec"], match["north_err_arcsec"])
                / adapter.native_scale
            ),
            n_registration_sources=match["n_sources"],
        )
    # The reference exposure is as good as the measurements against it.
    measured = any(e["registration"]["residual_reliable"] for e in entries)
    for entry in entries:
        if entry["source_file"] == ref_entry["source_file"]:
            entry["registration"]["residual_reliable"] = measured


def package_frame_products(
    exposures: List[Path],
    spec: TargetSpec,
    adapter: InstrumentAdapter,
    out_dir: Path,
    driz_cr_run: bool,
    source_note: Optional[str] = None,
    library_models: Optional[Dict] = None,
) -> Dict:
    """
    Write ``out_dir/frames/`` for every (exposure, SCI chip) covering the
    target; returns the ``reduction.json`` provenance fragment.

    ``driz_cr_run`` states whether stack-based rejection flagged the frames
    (HST driz_cr into the _flc DQ; JWST image3 outlier_detection into the
    _crf DQ). ``source_note`` describes the input family for the manifest.
    ``library_models`` (``{"<rootname>_<extver>": model}``) are the library PSF
    route's per-chip models; with them each frame's PSF is the library's.
    """
    spec = spec.resolve_final_scale(adapter)[0]  # None -> adapter's scale
    from astropy.io import fits

    frames_dir = Path(out_dir) / "frames"
    # Idempotent re-runs: a rerun with a different exposure set must not
    # leave orphan frame directories behind (the keck stale-candidate rule).
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)

    shape = frame_cutout_shape(
        spec.cutout_shape, spec.final_scale, adapter.native_scale
    )
    cr_method = cr_mod.cr_method_record(adapter.key)
    if cr_method["method"] == "deepCR":
        cr_masker = cr_mod.masker_for(adapter.key)
    else:
        # IR: cosmic rays already flagged in DQ by ramp fitting.
        def cr_masker(sci):
            return np.zeros(sci.shape, dtype=bool)

    entries, skipped = [], []
    seen_rootnames: Dict[str, str] = {}
    for path in exposures:
        with fits.open(path) as hdul:
            primary = hdul[0].header
            rootname = exposure_identity(path, primary)
            # One file per exposure is an identity assumption, not a hope:
            # a repeated ROOTNAME means the same exposure was ingested twice
            # (e.g. a direct FLC plus its renamed HAP copy) — the mosaic
            # would be drizzling it twice too. Fail loudly at the source.
            if rootname in seen_rootnames:
                raise ValueError(
                    f"duplicate ROOTNAME {rootname!r}: {seen_rootnames[rootname]} "
                    f"and {Path(path).name} are the same exposure ingested "
                    "twice — fix the acquire exposure list"
                )
            seen_rootnames[rootname] = Path(path).name
            extvers = [
                int(hdu.header.get("EXTVER", 1)) for hdu in hdul if hdu.name == "SCI"
            ]
            for extver in extvers:
                chip_dir = frames_dir / f"{rootname}_chip{extver}"
                try:
                    entry = _package_one_chip(
                        hdul, extver, spec, adapter, shape, chip_dir, cr_masker,
                        library_model=(library_models or {}).get(f"{rootname}_{extver}"),
                    )
                except _ChipSkip as skip:
                    skipped.append(
                        {"rootname": rootname, "chip": extver, "reason": str(skip)}
                    )
                    continue
                entries.append(
                    {"rootname": rootname, "source_file": Path(path).name, **entry}
                )

    if not entries:
        # The acquire footprint filter guarantees every exposure covers the
        # target, so writing zero chips means a geometry bug — fail loudly.
        raise ValueError(
            f"frame_products wrote no chips from {len(exposures)} exposures "
            f"covering {spec.name} — footprint/cutout geometry bug"
        )

    _relative_registration(entries, exposures, adapter)
    reliable = [
        float(
            np.hypot(
                e["registration"]["residual_dy_px"],
                e["registration"]["residual_dx_px"],
            )
        )
        for e in entries
        # A measurement needs a pair of exposures: the reference's own zero is
        # not one.
        if e["registration"]["n_registration_sources"] is not None
    ]
    # None when no pair of exposures shares enough sources: an honest
    # "unmeasured", never an artifact presented as a shift.
    max_residual = max(reliable) if reliable else None

    units = {e["data_units"] for e in entries}
    if len(units) != 1:
        raise ValueError(
            f"heterogeneous frame units {sorted(units)} for {spec.name} — "
            "mixed calibration families in one exposure list"
        )
    data_units = units.pop()

    if adapter.observatory == "jwst":
        dq_semantics = {
            "policy": (
                "DO_NOT_USE bit, off-chip or non-finite pixel -> "
                "masked-by-noise (noise=MASKED_NOISE_VALUE, data=0); "
                "dq.fits keeps all bits"
            ),
            "masked_noise_value": rms_mod.MASKED_NOISE_VALUE,
            "1": (
                "DO_NOT_USE — calwebb's bad-pixel verdict; image3 "
                "outlier_detection also sets it in _crf products"
            ),
            "4": (
                "JUMP_DET — informational: the cosmic ray was removed "
                "during ramp fitting, the pixel is good data"
            ),
            "reference": "jwst.datamodels dqflags table",
            **(
                {}
                if driz_cr_run
                else {
                    "driz_cr_note": (
                        "single-exposure reduction: no image3 stack "
                        "rejection; ramp-level jump detection is the only "
                        "cosmic-ray rejection"
                    )
                }
            ),
        }
    else:
        ok_bits = int(getattr(adapter, "frame_ok_dq_bits", 0))
        # cr_method="deepcr" writes its masks into driz_cr's DQ bit before the
        # drizzle, for more than one exposure only (drizzle/combine.py).
        deepcr_in_dq = spec.cr_method == "deepcr" and len(exposures) > 1
        cr_bit_meaning = "AstroDrizzle driz_cr cosmic ray"
        cr_note = (
            "no stack rejection ran: DQ carries no driz_cr "
            "cosmic-ray flags; the per-frame CR mask is the only "
            "cosmic-ray rejection"
        )
        if deepcr_in_dq:
            cr_bit_meaning = (
                "deepCR per-frame cosmic ray, written into AstroDrizzle's "
                "driz_cr bit"
            )
            cr_note = (
                "no stack rejection ran (cr_method='deepcr'): the cosmic-ray "
                "flags in DQ bit 4096 are per-frame deepCR masks, not driz_cr"
            )
        dq_semantics = {
            "ok_bits": ok_bits,
            "policy": (
                "any nonzero DQ bit"
                + (f" outside {ok_bits}" if ok_bits else "")
                + ", deepCR CR pixel, off-chip or non-finite "
                "pixel -> masked-by-noise (noise=MASKED_NOISE_VALUE, data=0); "
                "dq.fits/cr_mask.fits keep the raw bits"
            ),
            "masked_noise_value": rms_mod.MASKED_NOISE_VALUE,
            "4096": cr_bit_meaning,
            "reference": "instrument DQ flag table (ACS/WFC3 handbooks)",
            **({} if driz_cr_run else {"driz_cr_note": cr_note}),
        }

    manifest = {
        "version": MANIFEST_VERSION,
        "target": {"name": spec.name, "ra": spec.ra, "dec": spec.dec},
        "data_units": data_units,
        "source": source_note or "as-delivered calibrated exposures",
        "frame_cutout_shape": list(shape),
        "native_scale": adapter.native_scale,
        "native_scale_note": (
            "nominal scale of the instrument, not for loading a dataset: "
            "exposure pixels are not square. Use each frame's "
            "pixel_scales_arcsec"
        ),
        "pixel_scales_note": (
            "pixel_scales_arcsec is each frame's [y, x] pixel scale at "
            "target_pixel, the column lengths of "
            "registration.jacobian_arcsec_per_px. pixel_axes_angle_deg is "
            "the angle on the sky between the pixel axes. Away from 90 "
            "degrees the pixels are skewed (about 85 for ACS/WFC, 86 for "
            "WFC3/UVIS), which two scales cannot describe: positions then "
            "need the full Jacobian"
        ),
        "driz_cr_run": bool(driz_cr_run),
        "cr_method": cr_method,
        "dq_semantics": dq_semantics,
        "wcs": (
            "SIP WCS in each data.fits header; NPOL/D2IM lookup distortion is "
            "not FITS-serializable (~0.1 px residual); target_pixel is "
            "computed through the full distortion model"
        ),
        "registration_note": (
            "per-frame registration block: wcsname/wcstype/rms/nmatches state "
            "the group's ABSOLUTE catalog alignment; residual_dy_px/"
            "residual_dx_px are the measured frame-to-frame RELATIVE "
            "registration errors in the reference frame's native pixels, "
            "from the compact sources the two exposures share "
            "(n_registration_sources of them; residual_error_px is the "
            "standard error) — the quantity multi-frame modeling consumes. "
            "null means unmeasured (too few common sources), not zero. "
            "Treating shifts as known-perfect is safe when these residuals "
            "are far below the modeling scale; otherwise free per-frame "
            "(dy, dx) with priors "
            "of this width"
        ),
        "jacobian_note": (
            "registration.jacobian_arcsec_per_px is [[east/dx, east/dy], "
            "[north/dx, north/dy]] at target_pixel, through the full "
            "distortion model, in the FITS row order of data.fits. It is a "
            "linear map: jacobian_error_px is its largest error in native "
            "pixels within radius_arcsec of the target and at the cutout "
            "corners. roll_deg is the frame's roll relative to the reference "
            "frame (position angle, east of north); null if the two are "
            "mirrored"
        ),
        "max_registration_residual_px": max_residual,
        "frames": entries,
        "skipped_chips": skipped,
    }
    with open(frames_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    # Deliberately loud for now (user request, issue #19): the registration
    # story is easy to forget and the header RMS keywords invite misreading.
    if max_residual is None:
        headline = (
            "no pair of exposures shares enough compact sources — relative "
            "registration UNMEASURED, per-frame flags in the manifest"
        )
    else:
        headline = f"max relative residual {max_residual:.3f} native px"
    print(
        f"[frames] inter-exposure registration ({spec.name}): {headline} "
        f"across {len(entries)} chips. "
        "Measurement floor is ~0.1-0.3 px where CR-masked pixels bite the "
        "source — sub-0.1 px values are consistent with zero. NOTE: the "
        "header RMS_RA/RMS_DEC keywords state the group's ABSOLUTE catalog "
        "alignment (slacs0008: GSC-2.4.2, ~44 mas), NOT this relative "
        "number — the relative registration is measured, and lives in "
        "frames/manifest.json 'registration' per frame. Default stance: "
        "shifts are known; free per-frame (dy, dx) with priors of the "
        "recorded width for precision work."
    )

    without_psf = [e["dir"] for e in entries if e["psf"]["method"] == "none"]
    if without_psf:
        # Loud by design: a frame without a PSF is not modelable until the
        # tier-2 model PSF exists (issue #21) — say so at reduction time.
        print(
            f"[frames] per-frame ePSF NOT viable for {len(without_psf)}/"
            f"{len(entries)} chips ({', '.join(without_psf)}) — too few "
            "usable stars on the frame; these frames ship without psf.fits "
            "and are not modelable until the tier-2 model PSF lands. "
            "Reasons per frame: frames/manifest.json 'psf'."
        )

    return {
        "n_exposures": len(exposures),
        "n_chips_written": len(entries),
        "n_chips_skipped": len(skipped),
        "n_frames_with_psf": len(entries) - len(without_psf),
        "driz_cr_run": bool(driz_cr_run),
        "cr_method": cr_method,
        "data_units": data_units,
        "max_registration_residual_px": max_residual,
        "manifest": "frames/manifest.json",
    }
