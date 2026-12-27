"""
Exposure combination via AstroDrizzle (design doc stage 3).

Defaults-first: the adapter supplies the STScI-recommended keywords; the
lensing deviations (final scale, orientation, units, weight type) and the
user-facing ``pixfrac``/``kernel`` dials come from the `TargetSpec`. The
single-exposure branch (SLACS-V caveat) drizzles the lone frame without
CR rejection — cosmic rays are flagged from the DQ array downstream instead
of median-combining, and the provenance records the branch taken.
"""

import glob
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from ..instruments import InstrumentAdapter
from ..target import TargetSpec

# AstroDrizzle's cosmic-ray DQ bit. The cr_method="deepcr" route writes its
# per-frame masks into this same bit, so every downstream consumer of CR
# flags (final drizzle bit masking, frame products) reads one convention.
CR_DQ_BIT = 4096


def drizzle_kwargs_for(spec: TargetSpec, adapter: InstrumentAdapter, n_exposures: int) -> Dict:
    """Assemble the AstroDrizzle keyword set; pure function, unit-testable."""
    if n_exposures < 1:
        raise ValueError("need at least one exposure")
    multi = n_exposures > 1
    kwargs = dict(adapter.default_drizzle_kwargs)
    kwargs.update(
        preserve=False,
        build=False,
        clean=True,
        # reduce_target resolves the scale up front; the fallback keeps this
        # pure function right when it is handed an unresolved spec.
        final_scale=spec.resolve_final_scale(adapter)[0].final_scale,
        final_pixfrac=spec.final_pixfrac,
        final_kernel=spec.final_kernel,
        # CR rejection needs >= 2 exposures; the single-exposure branch
        # (SLACS-V caveat) skips median/blot/driz_cr.
        driz_cr=multi,
        median=multi,
        blot=multi,
    )
    if spec.final_ra is not None:
        # Needs grid_size_kwargs as well, which reads the exposures.
        kwargs.update(final_ra=spec.final_ra, final_dec=spec.final_dec)
    # Which DQ bits count as good (issue #65). Precedence: TargetSpec
    # override > adapter's MDRIZTAB-derived table > emit nothing (the
    # non-AstroDrizzle backends, which have no such keyword). The keys are
    # deliberately absent rather than 0 when unset — 0 is drizzlepac's own
    # "no bit is good" default and was the bug.
    bits = adapter.dq_bits_for(n_exposures)
    if bits is not None:
        kwargs.update(driz_sep_bits=bits[0], final_bits=bits[1])
    if spec.driz_sep_bits is not None:
        kwargs["driz_sep_bits"] = spec.driz_sep_bits
    if spec.final_bits is not None:
        kwargs["final_bits"] = spec.final_bits
    cr_method = spec.resolve_cr_method(adapter)[0].cr_method
    if multi and cr_method == "deepcr":
        # Per-frame route (issue #61): CR masks are already in the DQ arrays
        # (apply_per_frame_cr_masks), so the stack rejection is off and the
        # combine is a plain weighted mean. resetbits=0 is load-bearing —
        # AstroDrizzle's default resetbits (4096) clears exactly the DQ bit
        # the masks were written into, silently producing an unmasked mosaic.
        kwargs.update(driz_cr=False, median=False, blot=False, resetbits=0)
    elif multi and cr_method == "none":
        # No stack rejection (PyAutoReduce#137). The default resetbits (4096)
        # stays on purpose: it clears CR flags an earlier drizzle left in DQ.
        kwargs.update(driz_cr=False, median=False, blot=False)
    return kwargs


def grid_size_kwargs(kwargs: Dict, exposures: List[Path]) -> Dict:
    """
    ``final_outnx`` / ``final_outny`` for a grid centred on ``final_ra`` /
    ``final_dec``; empty when ``kwargs`` holds no centre.

    On their own, AstroDrizzle's ``final_ra`` / ``final_dec`` only move the
    reference value of the default grid. The position then sits a pixel or
    so from the grid's centre, at any pixel phase, and the grid slides off the
    exposures by the size of the move. With a size given, the reference pixel is the
    centre. An odd size makes that the middle of a pixel, and this one reaches
    the furthest exposure edge in each axis, so no exposure is cut.
    """
    if "final_ra" not in kwargs:
        return {}
    import warnings

    from astropy.io import fits
    from astropy.wcs import WCS, FITSFixedWarning

    ra, dec = kwargs["final_ra"], kwargs["final_dec"]
    scale_deg = kwargs["final_scale"] / 3600.0
    grid = WCS(naxis=2)
    grid.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    grid.wcs.crval = [ra, dec]
    grid.wcs.crpix = [1.0, 1.0]
    grid.wcs.cdelt = [-scale_deg, scale_deg]

    offsets = []  # (x, y) output pixels from the centre to each chip's edges
    for path in exposures:
        with fits.open(path) as hdul, warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            for hdu in hdul:
                if hdu.name != "SCI":
                    continue
                ny, nx = hdu.shape
                # Points along each edge, not the corners alone: distortion
                # bows the edges outwards.
                xs, ys = np.linspace(-0.5, nx - 0.5, 17), np.linspace(-0.5, ny - 0.5, 17)
                edges = np.concatenate(
                    [[(x, y) for x in xs for y in (ys[0], ys[-1])],
                     [(x, y) for y in ys for x in (xs[0], xs[-1])]]
                )
                sky = WCS(hdu.header, fobj=hdul, naxis=2).all_pix2world(edges, 0)
                offsets.append(grid.wcs_world2pix(sky, 0))
    offsets = np.concatenate(offsets)
    low, high = offsets.min(axis=0), offsets.max(axis=0)
    if not ((low < 0.0) & (high > 0.0)).all():
        raise ValueError(
            f"final_ra={ra}, final_dec={dec} is outside the area the exposures cover"
        )
    half = np.ceil(np.maximum(-low, high)).astype(int) + 1
    return {"final_outnx": int(2 * half[0] + 1), "final_outny": int(2 * half[1] + 1)}


def grid_centre_record(kwargs: Dict, header) -> Dict:
    """
    Where the drizzled mosaic holds ``final_ra`` / ``final_dec``, measured
    through its own WCS: the grid's (y, x) shape and the position's (y, x)
    offset from the grid's centre in output pixels.
    """
    from astropy.wcs import WCS

    ny, nx = int(header["NAXIS2"]), int(header["NAXIS1"])
    x, y = WCS(header).celestial.world_to_pixel_values(
        kwargs["final_ra"], kwargs["final_dec"]
    )
    return {
        "ra": kwargs["final_ra"],
        "dec": kwargs["final_dec"],
        "grid_shape": [ny, nx],
        "offset_from_centre_px_yx": [
            float(y) - (ny - 1) / 2.0,
            float(x) - (nx - 1) / 2.0,
        ],
    }


def dq_bits_provenance(
    spec: TargetSpec, adapter: InstrumentAdapter, n_exposures: int
) -> Dict:
    """
    Where each bits value came from, so a dataset stays re-derivable after
    the adapter tables or the user's spec change (issue #65). Pure function.
    """
    table = adapter.dq_bits_for(n_exposures)
    record = {"n_exposures": n_exposures}
    for i, name in enumerate(("driz_sep_bits", "final_bits")):
        override = getattr(spec, name)
        if override is not None:
            record[name] = override
            record[f"{name}_source"] = "target_spec"
        elif table is not None:
            record[name] = table[i]
            record[f"{name}_source"] = "adapter_mdriztab"
        else:
            record[name] = None
            record[f"{name}_source"] = "unset"
    if adapter.dq_bits_rows is not None:
        applicable = [r for r in adapter.dq_bits_rows if r[0] <= n_exposures]
        record["adapter_row_min_exposures"] = applicable[-1][0]
    return record


def star_pass_kwargs_for(
    spec: TargetSpec, adapter: InstrumentAdapter, n_exposures: int
) -> Dict:
    """
    Keyword set for the dedicated PSF-star drizzle pass
    (``psf_star_pass="no_cr"``, issue #62): the science kwargs with every
    stack CR-rejection step off and previously written CR DQ flags treated
    as good (``final_bits`` gains the CR bit). ``resetbits=0`` so the
    science pass's DQ flags survive in the input exposures — frame products
    and re-runs still see them. Pure function, unit-testable.
    """
    kwargs = drizzle_kwargs_for(spec, adapter, n_exposures)
    kwargs.update(
        driz_cr=False,
        median=False,
        blot=False,
        resetbits=0,
        final_bits=int(kwargs.get("final_bits", 0)) | CR_DQ_BIT,
    )
    return kwargs


def dq_with_cr_flags(dq: np.ndarray, cr_mask: np.ndarray, cr_bit: int = CR_DQ_BIT) -> np.ndarray:
    """
    One chip's DQ array with the CR bit rewritten from ``cr_mask``: the bit
    is cleared everywhere first (so re-runs are idempotent, mirroring
    AstroDrizzle's own resetbits behaviour) then set where the mask flags a
    cosmic ray. Pure function; preserves the DQ dtype.
    """
    dq = np.asarray(dq)
    cr_mask = np.asarray(cr_mask, dtype=bool)
    if dq.shape != cr_mask.shape:
        raise ValueError(f"DQ/mask shape mismatch: {dq.shape} vs {cr_mask.shape}")
    cleared = (dq & ~cr_bit).astype(dq.dtype)
    return np.where(cr_mask, cleared | cr_bit, cleared).astype(dq.dtype)


def apply_per_frame_cr_masks(exposures: List[Path], adapter: InstrumentAdapter) -> Dict:
    """
    The ``cr_method="deepcr"`` masking step (issue #61): per-frame deepCR
    cosmic-ray masks written into each exposure's DQ arrays as the
    AstroDrizzle CR bit, replacing driz_cr's blotted-median stack rejection
    (which reads systematically low on steep gradients and flags genuine
    core flux). Mutates the exposures' DQ in place — exactly as driz_cr
    itself does — idempotently (the CR bit is cleared before rewriting).
    Returns the provenance fragment.
    """
    from astropy.io import fits

    from ..package import cosmic_rays as cr_mod

    masker = cr_mod.masker_for(adapter.key)
    n_cr_pixels = {}
    for path in exposures:
        with fits.open(path, mode="update") as hdul:
            total = 0
            for hdu in hdul:
                if hdu.name != "SCI":
                    continue
                mask = masker(hdu.data)
                dq_hdu = hdul["DQ", hdu.ver]
                dq_hdu.data = dq_with_cr_flags(dq_hdu.data, mask)
                total += int(mask.sum())
            n_cr_pixels[Path(path).name] = total
    return {
        **cr_mod.cr_method_record(adapter.key),
        "cr_bit": CR_DQ_BIT,
        "n_cr_pixels": n_cr_pixels,
    }


def combine(
    exposures: List[Path],
    spec: TargetSpec,
    adapter: InstrumentAdapter,
    output_dir: Path,
) -> Tuple[Path, Path, Dict]:
    """
    Combine exposures via the adapter's backend; return
    (sci_path, wht_path, provenance_fragment).

    Requires the CRDS environment configured (acquire.crds) beforehand.
    """
    if adapter.combine_backend == "jwst_image3":
        from . import jwst_combine

        return jwst_combine.combine(exposures, spec, adapter, output_dir)
    if adapter.combine_backend == "nirc2_native":
        from . import nirc2_combine

        return nirc2_combine.combine(exposures, spec, adapter, output_dir)
    if adapter.combine_backend != "astrodrizzle":
        raise ValueError(
            f"unknown combine backend {adapter.combine_backend!r} "
            f"for instrument {adapter.key}"
        )

    from astropy.io import fits

    # Imported here, not in the shared run: without drizzlepac this must stop
    # before the per-frame masks below are written into the exposures.
    from drizzlepac import astrodrizzle

    from ._common import _run_astrodrizzle, combine_provenance
    from . import sky_check

    output_name = f"{spec.name}_{spec.filter_name}".lower()
    per_frame_cr = None
    if len(exposures) > 1 and spec.cr_method == "deepcr":
        per_frame_cr = apply_per_frame_cr_masks(exposures, adapter)
    kwargs = drizzle_kwargs_for(spec, adapter, len(exposures))
    kwargs.update(grid_size_kwargs(kwargs, exposures))
    with sky_check.capture_ivm_sky() as ivm_sky:
        output_dir, log_lines = _run_astrodrizzle(
            exposures, output_name, output_dir, kwargs, astrodrizzle.AstroDrizzle
        )
    # No silent globalmin when matching was asked for (PyAutoReduce#127).
    sky_record = sky_check.check_sky_method(
        kwargs, log_lines, sky_check.skypac_polygon_api_present()
    )
    # The sky in the science IVM per chip; the library PSF reuses it (#129).
    sky_record.update(
        sky_check.chip_sky_record(ivm_sky, sky_check.header_sky(exposures))
    )
    output_root = str(output_dir / output_name)

    def _one(suffix: str) -> Path:
        hits = sorted(glob.glob(f"{output_root}*{suffix}"))
        if len(hits) != 1:
            raise FileNotFoundError(
                f"expected exactly one {suffix} for {output_root}, got {hits}"
            )
        return Path(hits[0])

    sci = _one("_sci.fits")
    wht = _one("_wht.fits")

    tail = {
        "cr_method": spec.resolve_cr_method(adapter)[0].cr_method,
        "dq_bits": dq_bits_provenance(spec, adapter, len(exposures)),
        "sky": sky_record,
    }
    if per_frame_cr is not None:
        tail["per_frame_cr"] = per_frame_cr
    if "final_ra" in kwargs:
        tail["grid_centre"] = grid_centre_record(kwargs, fits.getheader(sci))
    provenance = combine_provenance(
        spec,
        adapter,
        exposures,
        fits.getdata(wht),
        kwargs_key="drizzle_kwargs",
        kwargs={k: kwargs[k] for k in sorted(kwargs)},
        tail=tail,
        # drizzlepac's own default when final_wht_type is not given is EXP.
        weight_type=str(kwargs.get("final_wht_type") or "EXP").upper(),
    )
    return sci, wht, provenance


def combine_star_pass(
    exposures: List[Path],
    spec: TargetSpec,
    adapter: InstrumentAdapter,
    output_dir: Path,
) -> Tuple[Path, Dict]:
    """
    Drizzle the dedicated CR-flag-ignoring PSF-star mosaic
    (``psf_star_pass="no_cr"``, issue #62) onto the same grid/geometry as
    the science combine; returns (sci_path, kwargs). AstroDrizzle backend
    only — the caller gates on ``adapter.combine_backend``.
    """
    if adapter.combine_backend != "astrodrizzle":
        raise ValueError(
            "combine_star_pass supports the astrodrizzle backend only "
            f"(instrument {adapter.key!r})"
        )

    from ._common import _run_astrodrizzle
    from . import sky_check

    output_name = f"{spec.name}_{spec.filter_name}_starpass".lower()
    kwargs = star_pass_kwargs_for(spec, adapter, len(exposures))
    kwargs.update(grid_size_kwargs(kwargs, exposures))
    output_dir, log_lines = _run_astrodrizzle(
        exposures, output_name, output_dir, kwargs
    )
    sky_check.check_sky_method(
        kwargs, log_lines, sky_check.skypac_polygon_api_present()
    )
    hits = sorted(glob.glob(f"{output_dir / output_name}*_sci.fits"))
    if len(hits) != 1:
        raise FileNotFoundError(
            f"expected exactly one star-pass _sci.fits for "
            f"{output_dir / output_name}, got {hits}"
        )
    return Path(hits[0]), kwargs
