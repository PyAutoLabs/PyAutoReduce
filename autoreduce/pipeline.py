"""
The stage orchestrator: TargetSpec in, modeling-ready dataset out.

    acquire -> align -> drizzle -> noise -> psf -> validate -> package -> report

Each stage contributes to the provenance record; `reduction.json` is written
alongside the data products, then `reduction.png` and `reduction.md` are made
from it (autoreduce/report/). The drizzle intermediates in `work/` are deleted
after a successful reduction unless `TargetSpec.keep_work` is set. Heavy dependencies (astroquery, drizzlepac,
photutils) are imported inside stages so the package imports without them.
"""

import dataclasses
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from . import instruments
from .acquire import cache as cache_mod
from .acquire import crds as crds_mod
from .acquire import footprint as footprint_mod
from .acquire import mast as mast_mod
from .acquire import quality as quality_mod
from .align import diagnostics as align_mod
from .drizzle import combine as combine_mod
from .drizzle.diagnostics import (
    check_local_weight_deficit,
    check_weight_uniformity,
    detector_column_angles,
)
from .instruments import InstrumentAdapter
from .noise import rms as rms_mod
from .package import cosmic_rays as cr_mod
from .package import cutout as cutout_mod
from .package import frame_facts as frame_facts_mod
from .package import frames as frames_mod
from .package import provenance as provenance_mod
from .psf import epsf as epsf_mod
from .psf import star_identity as star_identity_mod
from .psf import stars as stars_mod
from .target import TargetSpec

# Instruments whose `local_weight_deficit` also tests lines at each input
# frame's detector-column angle. ACS/WFC is where the stripe class was
# measured and the limit calibrated (PyAutoReduce#91); other instruments keep
# the row/column test until they are calibrated too.
_DETECTOR_ANGLE_INSTRUMENTS = ("acs_wfc",)

# weight.fits: what the drizzle weight named by WHTTYPE is.
_WEIGHT_TYPE_COMMENTS = {
    "IVM": "combine weight: inverse variance",
    "INV_BKG_VAR": "combine weight: inverse background variance",
}


@dataclass
class _StageContext:
    """Everything the stages share; `record` is the growing provenance."""

    spec: TargetSpec
    adapter: InstrumentAdapter
    cache: cache_mod.ExposureCache
    out_dir: Path
    work_dir: Path
    record: Dict = field(default_factory=dict)
    exposures: List[Path] = field(default_factory=list)
    # Ground-based extras (KOA path): calibration/PSF-star frame paths and
    # the prepared PSF-star products the psf stage consumes.
    ground: Dict = field(default_factory=dict)
    # Route A's star list and the image it was selected on (the PSF stage
    # sets them; the validate stage's star tests reuse them).
    psf_stars: object = None
    psf_star_image: object = None
    psf_star_selection: Dict = field(default_factory=dict)
    # The native per-exposure PSF of a model route (psf_backend="stdpsf"):
    # {"models": {chip name: model}, ...}; the exposure-side star tests score
    # against it instead of building frame ePSFs.
    native_psf: Optional[Dict] = None

    def __post_init__(self):
        # Every stage reads a concrete output scale; reduce_target has
        # usually resolved it already (idempotent), this covers direct use.
        if self.adapter.domain == "imaging":
            self.spec, scale_source = self.spec.resolve_final_scale(self.adapter)
            # Record where the scale came from on every route. reduce_target
            # passes the source it resolved on the original spec (by now the
            # spec is concrete and would read "user"), so keep that one.
            if self.record.get("final_scale_source") is None:
                self.record["final_scale_source"] = scale_source
            self.spec = self.spec.resolve_psf_backend(self.adapter)[0]
            self.spec = self.spec.resolve_cr_method(self.adapter)[0]


def _acquire_koa(ctx: _StageContext) -> None:
    """
    KOA acquisition (keck_ao.md stage 1): raw science frames, the night's
    calibrations, PSF-star frames, and the epoch-matched distortion solution.
    No footprint filter — NIRC2 observations are pointed and raw-header WCS
    is approximate; the frame set is pinned by ids/program instead.
    """
    from .acquire import koa as koa_mod

    spec, adapter, cache = ctx.spec, ctx.adapter, ctx.cache
    target_dir = cache.target_dir(spec.name)
    downloaded = []

    # Each component self-heals independently: a run interrupted after the
    # science download resumes by fetching only what is missing.
    exposures = cache.exposures_for(spec.name)
    if not exposures:
        science_table = koa_mod.query_science_frames(
            spec.ra,
            spec.dec,
            adapter,
            spec.filter_name,
            ctx.work_dir,
            proposal_ids=spec.proposal_ids,
            koa_ids=spec.koa_science_ids,
        )
        exposures = koa_mod.download_frames(science_table, target_dir, "science")
        cache.record_download(
            spec.name, [str(p) for p in exposures], source="koa"
        )
        downloaded.append("science")
    facts = koa_mod.frame_facts_from_headers(exposures)

    cal_paths = sorted((target_dir / "cals").rglob("*.fits*"))
    if not cal_paths:
        calib_table = koa_mod.query_night_calibrations(
            dates=sorted({f["date_obs"] for f in facts}),
            setups=sorted({(f["itime"], f["coadds"]) for f in facts}),
            adapter=adapter,
            filter_name=spec.filter_name,
            work_dir=ctx.work_dir,
        )
        cal_paths = koa_mod.download_frames(calib_table, target_dir, "cals")
        downloaded.append("cals")

    # The cached psf/ directory is consulted only when the *current* spec
    # names PSF-star frames — a spec that dropped its ids must not inherit
    # another run's stars (provenance would no longer match the products).
    psf_paths = []
    if spec.koa_psf_star_ids:
        psf_paths = sorted((target_dir / "psf").rglob("*.fits*"))
        if not psf_paths:
            star_table = koa_mod.query_science_frames(
                spec.ra,
                spec.dec,
                adapter,
                spec.filter_name,
                ctx.work_dir,
                koa_ids=spec.koa_psf_star_ids,
            )
            psf_paths = koa_mod.download_frames(star_table, target_dir, "psf")
            downloaded.append("psf")

    # Pointing coherence (the KOA analogue of the MAST footprint filter):
    # header pointings must cluster — an unpinned cone query can pull in
    # frames pointed at a nearby star or neighbouring target (the SHARP
    # PSF-star pointings sit only ~20" from the lens).
    _assert_pointing_coherence(exposures, spec)

    star_facts = (
        koa_mod.frame_facts_from_headers(psf_paths) if psf_paths else []
    )
    all_mjds = [f["mjd"] for f in facts] + [f["mjd"] for f in star_facts]
    epochs = {
        koa_mod.distortion_solution_for_mjd(m) for m in all_mjds
    }
    if len(epochs) != 1:
        raise ValueError(
            f"frame set spans the 2015-04-13 distortion-epoch boundary "
            f"({sorted(epochs)}); reduce each epoch as its own target spec"
        )
    distortion_prov = koa_mod.sync_distortion_solution(
        cache.references_dir, adapter, mjd=facts[0]["mjd"]
    )
    # Local absolute paths are working state (the prepared-frame headers
    # need them), never provenance — reduction.json must stay host-portable.
    ctx.ground["distortion"] = distortion_prov
    portable_prov = {
        k: v for k, v in distortion_prov.items() if k != "distortion_paths"
    }
    ctx.exposures = [f["path"] for f in facts]
    ctx.ground["cal_paths"] = cal_paths
    ctx.ground["psf_raw_paths"] = psf_paths
    ctx.record["acquire"] = {
        "n_exposures": len(ctx.exposures),
        "exposures": [Path(p).name for p in ctx.exposures],
        "n_calibration_frames": len(cal_paths),
        "n_psf_star_frames": len(psf_paths),
        "downloaded": downloaded,
        **portable_prov,
    }


def _assert_pointing_coherence(
    exposures, spec: TargetSpec, max_scatter_arcsec: float = 10.0
) -> None:
    """
    All science frames must point at the same field: loud on outliers from
    the median pointing beyond the dither budget (`max_scatter_arcsec` plus
    the cutout extent). Raw-header pointing is arcsecond-grade, which is
    exactly good enough to catch a different-pointing contaminant.
    """
    from astropy.io import fits

    ras, decs, names = [], [], []
    for path in exposures:
        header = fits.getheader(path)
        ras.append(float(header["RA"]))
        decs.append(float(header["DEC"]))
        names.append(Path(path).name)
    ra0, dec0 = np.median(ras), np.median(decs)
    cos_dec = np.cos(np.radians(dec0))
    sep = 3600.0 * np.hypot(
        (np.asarray(ras) - ra0) * cos_dec, np.asarray(decs) - dec0
    )
    budget = max_scatter_arcsec + 0.5 * max(spec.cutout_shape) * spec.final_scale
    outliers = [n for n, s in zip(names, sep) if s > budget]
    if outliers:
        raise ValueError(
            f"{len(outliers)} science frame(s) point > {budget:.0f}\" from "
            f"the median pointing ({outliers[:5]}...) — a cone query likely "
            f"caught a different pointing (PSF star / neighbour); pin the "
            f"frame set with koa_science_ids"
        )


def _acquire(ctx: _StageContext) -> None:
    """Download (or reuse) exposures, sync references, footprint-filter."""
    if ctx.adapter.archive == "koa":
        _acquire_koa(ctx)
        return
    spec, adapter, cache = ctx.spec, ctx.adapter, ctx.cache
    crds_mod.configure_environment(cache.references_dir, adapter)
    exposures = cache.exposures_for(spec.name)
    downloaded = False
    if not exposures:
        observations = mast_mod.query_exposures(
            spec.ra,
            spec.dec,
            adapter,
            spec.filter_name,
            proposal_ids=spec.proposal_ids,
        )
        exposures = mast_mod.download_exposures(
            observations, adapter, cache.target_dir(spec.name)
        )
        cache.record_download(
            spec.name, [str(p) for p in exposures], source="mast"
        )
        downloaded = True
    refs_synced = False
    if crds_mod.should_sync(
        adapter.observatory,
        spec.sync_references,
        crds_mod.references_present(cache.references_dir, adapter),
    ):
        crds_mod.sync_best_references(exposures)
        refs_synced = True
    # Usability screen: MAST serves failed exposures (EXPFLAG "EXCESSIVE
    # DOWNTIME", EXPTIME 0) alongside the good ones — no science content,
    # never combined or packaged. Runs on cached lists too.
    exposures, unusable = quality_mod.filter_usable_exposures(exposures)
    # Detector-footprint filter: only exposures covering the target enter
    # combination — survey visits span many detectors that never touch it,
    # and combining them wastes memory (image3 OOM) and time.
    cutout_extent = 0.5 * max(spec.cutout_shape) * spec.final_scale
    exposures, skipped = footprint_mod.filter_to_target(
        exposures, spec.ra, spec.dec, margin_arcsec=cutout_extent + 15.0
    )
    ctx.exposures = exposures
    ctx.record["acquire"] = {
        "n_exposures": len(exposures),
        "exposures": [Path(p).name for p in exposures],
        "n_skipped_off_target": len(skipped),
        "n_skipped_unusable": len(unusable),
        "unusable_exposures": [Path(p).name for p in unusable],
        "downloaded": downloaded,
        "references_synced": refs_synced,
    }


def _inject(ctx: _StageContext) -> None:
    """
    Opt-in synthetic-source injection (docs/design/simulate.md): runs
    after _ground_prepare so the keck path injects into its *prepared*
    frames; a no-op stage for HST/JWST, whose calibrated exposures are
    unchanged by it. Everything downstream sees work-dir frame copies
    carrying the injected source; the exposure cache is never mutated.
    """
    if not ctx.spec.inject_image:
        return
    if ctx.adapter.observatory == "keck":
        from .drizzle.nirc2_combine import load_distortion
        from .inject import keck as inject_keck_mod

        from astropy.io import fits

        header = fits.getheader(ctx.exposures[0])
        distortion = load_distortion(
            Path(header["DISTX"]), Path(header["DISTY"]),
            fits.getdata(ctx.exposures[0]).shape,
        )
        injected, fragment = inject_keck_mod.inject_into_prepared(
            ctx.exposures, ctx.spec, ctx.adapter, ctx.work_dir, distortion
        )
    else:
        from .inject import imaging as inject_mod

        injected, fragment = inject_mod.inject_into_exposures(
            ctx.exposures, ctx.spec, ctx.adapter, ctx.work_dir
        )
    ctx.exposures = injected
    ctx.record["inject"] = fragment


def _check_library_psf_epoch(ctx: _StageContext) -> None:
    """
    The library-PSF route's ACS epoch check (PyAutoReduce#121, finding 5):
    every exposure needs EXPSTART and the stack must lie in one servicing
    epoch. Headers only, so it runs before the science drizzle and before any
    library file is fetched rather than at the PSF stage.
    """
    spec = ctx.spec
    if spec.psf_backend != "stdpsf" or spec.psf_from_frames:
        return
    from .psf import stdpsf as stdpsf_mod

    stdpsf_mod.check_single_epoch(ctx.adapter.key, ctx.exposures)


def _align(ctx: _StageContext) -> None:
    if ctx.adapter.observatory == "keck":
        # Raw NIRC2 header WCS is approximate; relative registration is
        # phase cross-correlation inside the nirc2_native combine.
        ctx.record["align"] = {
            "wcs_solutions": "raw NIRC2 headers (approximate)",
            "method": "phase cross-correlation at combine",
        }
        return
    record = {
        "wcs_solutions": align_mod.wcs_solution_names(ctx.exposures),
        "tweakreg_run": False,  # a-priori WCS accepted by default (stage 2)
    }
    if ctx.adapter.combine_backend == "astrodrizzle":
        # Refinement above alignment_tolerance_pix, on work-dir copies (#137).
        from .validation.star_validation import star_fit_dq_policy

        ctx.exposures, refinement = align_mod.refine(
            ctx.exposures,
            ctx.adapter,
            star_fit_dq_policy(ctx.adapter, None, len(ctx.exposures))["ok_bits"],
            ctx.spec.alignment_tolerance_pix,
            Path(ctx.work_dir) / "aligned",
        )
        record.update(refinement)
    ctx.record["align"] = record


def _prepare_keck_frames(
    ctx: _StageContext, raw_paths, calib, sky_window: int, tag: str,
    sky_group_gap_s: float = 3600.0,
):
    """
    Calibrate + sky-subtract one raw frame set; write prepared FITS.

    The sky is estimated within temporally contiguous groups only
    (``sky_group_gap_s`` splits nights and interleaved PSF-star visits) —
    window adjacency across a gap would borrow sky from a different
    night/visit, which the K'-band variability timescale forbids.
    """
    from astropy.io import fits

    from .acquire import koa as koa_mod
    from .calibrate import calibrate_frame
    from .sky import group_by_time_gaps, running_sky_subtract

    detector = ctx.adapter.ground_detector()
    facts = koa_mod.frame_facts_from_headers(raw_paths)
    frames = [
        calibrate_frame(
            fits.getdata(f["path"]).astype(float),
            calib,
            detector.gain_e_per_dn,
            f["coadds"],
        )
        for f in facts
    ]
    subtracted = [None] * len(frames)
    sky_levels = [None] * len(frames)
    group_recipes = []
    groups = group_by_time_gaps([f["mjd"] for f in facts], gap_s=sky_group_gap_s)
    for group in groups:
        group_sub, group_prov = running_sky_subtract(
            [frames[j] for j in group],
            window=min(sky_window, max(1, len(group) - 1)),
        )
        for j, sub, level in zip(
            group, group_sub, group_prov["sky_levels_e"]
        ):
            subtracted[j] = sub
            sky_levels[j] = level
        group_recipes.append(
            {"n_frames": len(group), "recipe": group_prov["recipe"]}
        )
    sky_prov = {
        "recipe": "per-contiguous-group scaled running sky "
        f"(gap > {sky_group_gap_s:.0f}s starts a new group)",
        "groups": group_recipes,
        "window": int(sky_window),
        "sky_levels_e": sky_levels,
    }

    prepared_dir = ctx.work_dir / f"prepared_{tag}"
    prepared_dir.mkdir(parents=True, exist_ok=True)
    distortion = ctx.ground["distortion"]
    prepared_paths, mjds = [], []
    for fact, frame, sky_level in zip(
        facts, subtracted, sky_prov["sky_levels_e"]
    ):
        header = fits.Header()
        header["ITIME"] = fact["itime"]
        header["COADDS"] = fact["coadds"]
        header["MJD-OBS"] = fact["mjd"]
        header["SAMPMODE"] = fact["sampmode"]
        header["MULTISAM"] = fact["multisam"]
        header["SKYLEV"] = sky_level
        header["DISTX"] = distortion["distortion_paths"][0]
        header["DISTY"] = distortion["distortion_paths"][1]
        header["BUNIT"] = "ELECTRONS"
        # Rotator state for the mosaic's sky position angle (nirc2_combine);
        # written only when the raw header had it.
        for key, fact_key in (
            ("ROTPOSN", "rotposn"), ("INSTANGL", "instangl"), ("ROTMODE", "rotmode")
        ):
            if fact.get(fact_key) is not None:
                header[key] = fact[fact_key]
        out_path = prepared_dir / f"{fact['path'].stem}_prep.fits"
        fits.PrimaryHDU(frame.astype(np.float32), header=header).writeto(
            out_path, overwrite=True
        )
        prepared_paths.append(out_path)
        mjds.append(fact["mjd"])
    return prepared_paths, mjds, sky_prov


def _ground_prepare(ctx: _StageContext) -> None:
    """The ground-based pre-combine stages (keck_ao.md stages 2-3)."""
    if ctx.adapter.observatory != "keck":
        return
    from .acquire import koa as koa_mod
    from .calibrate import build_calibrations, load_calibration_sets

    facts = koa_mod.frame_facts_from_headers(ctx.exposures)
    setups = {(f["itime"], f["coadds"]) for f in facts}
    if len(setups) != 1:
        raise ValueError(
            f"science frames span {len(setups)} ITIME/COADDS setups "
            f"({sorted(setups)}); reduce one setup per target spec"
        )
    itime, coadds = setups.pop()
    darks, flat_on, flat_off = load_calibration_sets(
        ctx.ground["cal_paths"], science_itime=itime, science_coadds=coadds
    )
    calib = build_calibrations(darks, flat_on, flat_off)
    ctx.record["calibrate"] = {
        "gain_e_per_dn": ctx.adapter.ground_detector().gain_e_per_dn,
        **calib.provenance,
    }

    prepared, _, sky_prov = _prepare_keck_frames(
        ctx, ctx.exposures, calib, ctx.spec.sky_window, tag="science"
    )
    ctx.exposures = prepared
    ctx.record["sky"] = sky_prov

    if ctx.ground.get("psf_raw_paths"):
        import dataclasses

        # PSF-star visits use their own (shorter) ITIME; the science-matched
        # master dark does not apply — the running sky carries their dark.
        # Visits minutes apart are distinct AO/sky epochs: the tighter gap
        # matches nirc2_star.EPOCH_GAP_S so sky groups align with PSF epochs.
        from .psf.nirc2_star import EPOCH_GAP_S

        star_calib = dataclasses.replace(calib, master_dark=None)
        star_prepared, star_mjds, star_sky_prov = _prepare_keck_frames(
            ctx,
            ctx.ground["psf_raw_paths"],
            star_calib,
            ctx.spec.sky_window,
            tag="psfstar",
            sky_group_gap_s=EPOCH_GAP_S,
        )
        ctx.ground["psf_prepared"] = star_prepared
        ctx.ground["psf_mjds"] = star_mjds
        ctx.record["sky"]["psf_star_sky"] = star_sky_prov


def _combine(ctx: _StageContext):
    """Run the backend combine; load the mosaic; return (sci, header, wht, exptime)."""
    from astropy.io import fits

    sci_path, wht_path, drizzle_prov = combine_mod.combine(
        ctx.exposures, ctx.spec, ctx.adapter, ctx.work_dir
    )
    ctx.record["drizzle"] = drizzle_prov

    with fits.open(sci_path) as hdul:
        sci = hdul[0].data.astype(float)
        header = hdul[0].header.copy()
    wht = fits.getdata(wht_path)
    exptime = header.get("EXPTIME", header.get("TEXPTIME"))
    # Only the HST noise construction divides by exposure time; the JWST path
    # reads propagated ERR and needs no exptime — record it if present, but
    # never hard-fail a reduction that doesn't use it.
    if ctx.adapter.combine_backend != "jwst_image3" and (
        exptime is None or exptime <= 0
    ):
        raise ValueError(f"mosaic header carries no positive EXPTIME: {exptime}")
    return sci, header, wht, float(exptime) if exptime else 0.0


def _noise(ctx: _StageContext, sci, wht, exptime: float, header=None) -> np.ndarray:
    drizzle_prov = ctx.record["drizzle"]
    if ctx.adapter.combine_backend == "jwst_image3":
        from astropy.io import fits

        err = fits.getdata(drizzle_prov["err_path"]).astype(float)
        noise, consistency = rms_mod.noise_map_from_error(
            err,
            sci,
            correlated_noise_factor=drizzle_prov["correlated_noise_factor"],
        )
        ctx.record["noise"] = {
            "recipe": "R * ERR (propagated by calwebb_image3 resample)",
            "correlated_noise_factor": drizzle_prov["correlated_noise_factor"],
            "exptime": float(exptime),
            **consistency,
        }
    elif ctx.adapter.combine_backend == "astrodrizzle":
        noise = _noise_astrodrizzle(ctx, sci, wht, exptime, header)
    else:
        noise = rms_mod.noise_map_from(
            sci,
            wht,
            exptime=float(exptime),
            correlated_noise_factor=drizzle_prov["correlated_noise_factor"],
        )
        ctx.record["noise"] = {
            "recipe": "R * sqrt(max(sci,0)/exptime + 1/wht)",
            "correlated_noise_factor": drizzle_prov["correlated_noise_factor"],
            "exptime": float(exptime),
            "empirical_background_rms": rms_mod.empirical_background_rms(
                sci[np.isfinite(noise)]
            ),
        }
    return noise


_NOISE_RECIPES = {
    "empirical": (
        "sqrt(k^2/wht + max(sci-sky,0)/exptime), k and sky measured on blank sky"
    ),
    "ivm": "sqrt(1/wht + max(sci-sky,0)/exptime), sky measured on blank sky",
    "ivm_times_r": "R * sqrt(max(sci,0)/exptime + 1/wht)",
}


def _noise_astrodrizzle(ctx: _StageContext, sci, wht, exptime: float, header):
    """
    HST noise map under `TargetSpec.noise_calibration` (rms.py docstring).
    The blank-sky measurement runs in every mode so the record always
    carries it; only "empirical" uses k, and only "empirical" fails when the
    field has too little clean sky. "empirical" and "ivm" subtract the
    blank-sky sky level from the source Poisson term (0 when the "ivm"
    measurement failed); "ivm_times_r" keeps the legacy recipe.
    """
    from astropy.wcs import WCS

    spec = ctx.spec
    mode = spec.noise_calibration
    casertano = ctx.record["drizzle"]["correlated_noise_factor"]

    if header is None:
        raise ValueError("the HST noise stage needs the mosaic header (target WCS)")
    target_xy = WCS(header).world_to_pixel_values(spec.ra, spec.dec)
    try:
        blank_sky = rms_mod.measure_background_scale(
            sci, wht, (float(target_xy[0]), float(target_xy[1])), spec.final_scale
        )
    except rms_mod.InsufficientBlankSkyError as exc:
        if mode == "empirical":
            raise
        blank_sky = {"measurement_failed": str(exc)}

    if mode == "empirical":
        k, r_applied = blank_sky["background_scale"], 1.0
    elif mode == "ivm":
        k, r_applied = 1.0, 1.0
    else:
        k, r_applied = 1.0, casertano
    sky = 0.0 if mode == "ivm_times_r" else float(blank_sky.get("sky_level", 0.0))

    noise = rms_mod.noise_map_from(
        sci,
        wht,
        exptime=float(exptime),
        correlated_noise_factor=r_applied,
        background_scale=k,
        sky_level=sky,
    )
    ctx.record["noise"] = {
        "recipe": _NOISE_RECIPES[mode],
        "mode": mode,
        "background_scale": k,
        "correlated_noise_factor": r_applied,
        "source_sky_level": sky,
        "casertano_r_reference": casertano,
        "exptime": float(exptime),
        "empirical_background_rms": rms_mod.empirical_background_rms(
            sci[np.isfinite(noise)]
        ),
        "blank_sky": blank_sky,
    }
    return noise


def _star_pass_image(ctx: _StageContext, sci, header):
    """
    The mosaic that PSF star finding + stamp extraction run on (issue #62),
    decoupled from the shipped science mosaic: driz_cr's blotted-median
    rejection reads systematically low on star cores, holing PSF stars
    before DAOStarFinder sees them. Returns (image, header, provenance) —
    provenance always records which pass fed the stars, so the coupling
    cannot silently regress.

    ``psf_star_pass="auto"`` (default) never adds a drizzle: it uses the
    science mosaic, which is already the least-CR-rejected pass at zero
    cost when no stack rejection ran (single-exposure branch, per-frame
    cr_method, non-astrodrizzle backends) — and otherwise is simply the
    only pass available without doubling combine time. The explicit
    ``"no_cr"`` opt-in buys the dedicated CR-flag-ignoring pass with a
    second full AstroDrizzle run.
    """
    spec, adapter = ctx.spec, ctx.adapter
    single = bool(ctx.record["drizzle"].get("single_exposure_branch"))
    if spec.psf_star_pass == "no_cr" and not single:
        from astropy.io import fits

        sci_path, kwargs = combine_mod.combine_star_pass(
            ctx.exposures, spec, adapter, ctx.work_dir
        )
        with fits.open(sci_path) as hdul:
            star_sci = hdul[0].data.astype(float)
            star_header = hdul[0].header.copy()
        return star_sci, star_header, {
            "star_source_pass": "no_cr_drizzle",
            "star_pass_kwargs": {k: kwargs[k] for k in sorted(kwargs)},
        }
    if single:
        reason = "single-exposure branch: no CR rejection ran"
    elif getattr(adapter, "combine_backend", None) != "astrodrizzle":
        reason = (
            f"combine backend {adapter.combine_backend!r}: the dedicated "
            "star pass applies to the astrodrizzle path only"
        )
    elif spec.cr_method not in (None, "driz_cr"):
        reason = f"cr_method={spec.cr_method!r}: no stack rejection"
    elif spec.psf_star_pass == "science":
        reason = "psf_star_pass='science': pinned to the shipped mosaic"
    else:
        reason = (
            "psf_star_pass='auto': no cheaper less-CR-rejected pass exists; "
            "opt into 'no_cr' for a dedicated star drizzle"
        )
    return sci, header, {"star_source_pass": "science", "star_source_reason": reason}


def _select_psf_stars(ctx: _StageContext, star_sci, star_header):
    """Route A's star list on the star-pass mosaic: ``(stars, star_selection record)``."""
    from astropy.io import fits
    from astropy.wcs import WCS

    spec, adapter = ctx.spec, ctx.adapter
    target_xy = WCS(star_header).world_to_pixel_values(spec.ra, spec.dec)
    selection = stars_mod.StarSelection()
    max_single_exptime = adapter.max_single_exposure_seconds(
        [fits.getheader(p) for p in ctx.exposures]
    )
    peak_max = (
        selection.saturation_fraction * adapter.saturation_dn / max_single_exptime
        if max_single_exptime
        else None
    )
    # Star identity (PyAutoReduce#97, #108): Gaia DR3 cached next to the
    # dataset, else a stellar locus anchored on the adapter's expected PSF
    # FWHM; up-the-ramp detectors judge saturation from the exposures' DQ.
    stars, star_selection = star_identity_mod.select_stars(
        star_sci,
        WCS(star_header),
        selection,
        target_xy=(float(target_xy[0]), float(target_xy[1])),
        adapter=adapter,
        pixel_scale=spec.final_scale,
        peak_max=peak_max,
        min_stars=epsf_mod.MIN_STARS,
        exposures=ctx.exposures,
        cache_dir=_star_identity_cache_dir(ctx),
        epoch=star_identity_mod.epoch_from_header(star_header),
    )
    return stars, star_selection


def _validate(ctx: _StageContext, sci, header, noise, psf_full) -> None:
    """
    The star tests (PyAutoReduce#108): ``reduction.json["validation"]``.
    Never fails the reduction — an error is recorded in the block instead.
    """
    import time
    import traceback

    if not ctx.spec.validate_stars:
        ctx.record["validation"] = {"skipped": "validate_stars=False"}
        return
    t0 = time.time()
    try:
        from .validation import star_validation

        stars, star_image, selection = ctx.psf_stars, ctx.psf_star_image, ctx.psf_star_selection
        if stars is None and ctx.adapter.observatory != "keck":
            # The PSF route selected no stars (frames-combined): select them
            # the route-A way for the tests.
            star_image, star_header, _ = _star_pass_image(ctx, sci, header)
            stars, selection = _select_psf_stars(ctx, star_image, star_header)
        ctx.record["validation"] = star_validation.run_star_tests(
            sci=sci,
            header=header,
            noise=noise,
            psf_full=psf_full,
            stars=stars,
            star_image=star_image if star_image is not None else sci,
            exposures=list(ctx.exposures or ()),
            spec=ctx.spec,
            adapter=ctx.adapter,
            out_dir=ctx.out_dir,
            drizzle_record=ctx.record.get("drizzle"),
            star_selection=selection,
            validate_exposures=ctx.spec.validate_exposures,
            native_psf=ctx.native_psf,
        )
    except Exception as err:  # noqa: BLE001 - validation never fails the reduction
        ctx.record["validation"] = {
            "error": f"{type(err).__name__}: {err}",
            "traceback": traceback.format_exc(limit=5),
            "timing_s": {"total": round(time.time() - t0, 2)},
        }


def _psf(ctx: _StageContext, sci, header, noise=None):
    from astropy.io import fits

    spec, adapter = ctx.spec, ctx.adapter
    if adapter.observatory == "keck":
        # Any keck re-run clears candidates from previous runs first — a run
        # with fewer surviving epochs (or a tier-B fallback) must not leave
        # stale kernels behind for candidate-globbing consumers.
        for stale in ctx.out_dir.glob("psf_candidate_*.fits"):
            stale.unlink()
    if adapter.observatory == "keck" and ctx.ground.get("psf_prepared"):
        # Tier A (keck_ao.md stage 6): PSF-star epochs reduced
        # pipeline-identically; every epoch ships as a candidate.
        from .psf import nirc2_star

        psf, psf_full, candidates, diag = nirc2_star.build_candidates(
            ctx.ground["psf_prepared"],
            ctx.ground["psf_mjds"],
            spec,
            adapter,
            ctx.work_dir,
        )
        for i, candidate in enumerate(candidates):
            fits.PrimaryHDU(candidate.astype(np.float32)).writeto(
                ctx.out_dir / f"psf_candidate_{i}.fits", overwrite=True
            )
        ctx.record["psf"] = diag
        return psf, psf_full
    if spec.psf_from_frames:
        # The alternative mosaic PSF: combine the per-frame tier-1 ePSFs
        # through each frame's drizzle geometry instead of measuring stars
        # on the resampled mosaic (issue #21).
        from .psf import frame_combine as frame_combine_mod

        psf, psf_full, diag = frame_combine_mod.combined_mosaic_psf(
            ctx.exposures, spec, adapter, header
        )
        ctx.record["psf"] = diag
        return psf, psf_full
    star_sci, star_header, star_pass_prov = _star_pass_image(ctx, sci, header)
    stars, star_selection = _select_psf_stars(ctx, star_sci, star_header)
    ctx.psf_stars, ctx.psf_star_image, ctx.psf_star_selection = stars, star_sci, star_selection
    if spec.psf_backend == "stdpsf":
        # Tier 2 (PyAutoReduce#117): the STScI library PSF, drizzled through
        # the science exposures and keywords. Stars only fit the ACS focus
        # (build half); a star-poor field is exactly where this route is used,
        # so the star guard does not stop it.
        from .psf import fallback as fallback_mod

        psf, psf_full, psf_diag, native = fallback_mod.model_psf(
            ctx.exposures,
            spec,
            adapter,
            header,
            ctx.work_dir / "stdpsf",
            cache_root=getattr(ctx.cache, "root", None),
            stars=stars,
            star_header=star_header,
            # The focus fit applies the star-fit DQ policy to these (finding 2).
            drizzle_record=ctx.record.get("drizzle"),
        )
        ctx.native_psf = native
        ctx.record["psf"] = {**star_pass_prov, **psf_diag, "star_selection": star_selection}
        return psf, psf_full
    if star_selection.get("guard") == "refused":
        raise epsf_mod.InsufficientStarsError(
            f"{star_selection.get('n_selected', 0)} stars on the stellar locus "
            f"anchored at {star_selection.get('expected_fwhm_arcsec')}\" FWHM "
            f"(+{int(100 * star_identity_mod.LOCUS_TOLERANCE)}%) plus Gaia stars "
            f"(< {epsf_mod.MIN_STARS}); star identity: {star_selection.get('reason')}. "
            "The field's own locus is not substituted (PyAutoReduce#97): tier 1 "
            "ePSF is not viable, select tier 2 (model PSF) explicitly"
        )
    if spec.psf_backend == "starred":
        # Tier-1b: STARRED super-sampled ePSF from the same field stars
        # (hst_acs_pipeline.md Stage 5 Tier 1b, #35). Optional GPL/JAX extra;
        # raises loudly if unavailable — never silently falls back to Tier 1.
        from .psf import starred_epsf as starred_mod

        if noise is None:
            raise ValueError(
                "psf_backend='starred' needs the noise map (STARRED weights "
                "stars by per-pixel noise); pipeline did not pass it"
            )
        # Stamps come from the star pass; the science-pass noise map is a
        # faithful weight there (same exposures/geometry — the passes differ
        # only in which pixels CR rejection removed).
        psf, psf_full, psf_diag = starred_mod.build_starred_epsf(
            star_sci, noise, stars, spec.psf_shape, spec.psf_full_shape
        )
    else:
        psf, psf_full, psf_diag = epsf_mod.build_epsf(
            star_sci, stars, spec.psf_shape, spec.psf_full_shape
        )
    if adapter.observatory == "keck":
        # Tier B: in-field ePSF. Usable, but an AO PSF from field stars at a
        # different anisoplanatic angle is still provisional by contract.
        psf_diag = {"psf_provisional": True, **psf_diag}
    ctx.record["psf"] = {**star_pass_prov, **psf_diag, "star_selection": star_selection}
    return psf, psf_full


def _star_identity_cache_dir(ctx: _StageContext):
    """
    Where the Gaia query is cached: next to the dataset's exposures in the
    exposure cache, so reruns and offline nodes that share the cache reuse it.
    Falls back to the run's work directory when no cache is attached.
    """
    cache = getattr(ctx, "cache", None)
    if cache is not None and hasattr(cache, "target_dir"):
        try:
            return cache.target_dir(ctx.spec.name)
        except Exception:  # noqa: BLE001 - a cache layout problem is not fatal here
            pass
    return ctx.work_dir


def _centre(ctx: _StageContext, sci, header) -> None:
    """
    Measure how far the lens light is from the cutout's centre
    (PyAutoReduce#139): ``reduction.json["centring"]``. With
    ``recentre="light"`` and a trusted measurement, ``ctx.spec`` moves to the
    measured centre, so every later product (cutouts, PSF, frames) is made
    there; the position asked for stays in ``record["target"]``.
    Without ``recentre`` this only reports, and an error is recorded.
    """
    from .package import centring as centring_mod

    spec = ctx.spec
    if not frame_facts_mod.rotator_label_ok(
        ctx.adapter.combine_backend, ctx.record.get("drizzle")
    ):
        # A placeholder orientation: there is no RA / Dec to report (#123).
        ctx.record["centring"] = {"trusted": False, "reason": "the mosaic has no sky orientation"}
        return
    try:
        rec = centring_mod.measure_light_centre(sci, header, spec.ra, spec.dec, spec.final_scale)
        if spec.recentre == "light" and rec["trusted"]:
            ctx.spec = dataclasses.replace(spec, ra=rec["light_radec"][0], dec=rec["light_radec"][1])
        if rec["trusted"]:
            rec.update(centring_mod.offset_from_cutout_centre(
                sci, header, rec["light_radec"], ctx.spec.ra, ctx.spec.dec,
                spec.cutout_shape, spec.final_scale))
    except Exception as err:  # noqa: BLE001 - a report never fails the reduction
        if spec.recentre:
            raise
        rec = {"trusted": False, "reason": f"{type(err).__name__}: {err}"}
    if rec.get("offset_arcsec", 0.0) > rec.get("warn_above_arcsec", np.inf):
        warnings.warn(
            f"{spec.name}: the lens light is {rec['offset_arcsec']:.2f} arcsec from the "
            "centre of the cutout; recentre='light' makes the products on the light"
        )
    rec.update(
        recentre=spec.recentre,
        recentred=ctx.spec is not spec,
        product_radec=[float(ctx.spec.ra), float(ctx.spec.dec)],
        note="product_radec is the position of the cutouts, the PSF and the frame products",
    )
    ctx.record["centring"] = rec


def _package(ctx: _StageContext, sci, header, wht, noise, psf, psf_full) -> None:
    from astropy.io import fits

    spec, out_dir = ctx.spec, ctx.out_dir
    data_cut, data_header, center_xy = cutout_mod.make_cutout(
        sci, header, spec.ra, spec.dec, spec.cutout_shape
    )
    noise_cut, noise_header, _ = cutout_mod.make_cutout(
        noise, header, spec.ra, spec.dec, spec.cutout_shape
    )
    # Isolated dead/rejected pixels are masked-by-noise (recorded); the loud
    # failure remains for excessive masking or bad pixels near the lens.
    data_cut, noise_cut, mask_diag = rms_mod.mask_isolated_bad_pixels(
        data_cut,
        noise_cut,
        center_xy=center_xy,
        pixel_scale=spec.final_scale,
        region_name=f"{spec.name} cutout",
    )
    rms_mod.assert_finite_within(noise_cut, f"{spec.name} cutout")
    # A rotator-label backend (NIRC2) whose combine could not derive the sky
    # PA delivers no celestial WCS, so no loader can trust a placeholder
    # orientation (PyAutoReduce#123; the reason is in sky_frame).
    strip_wcs = not frame_facts_mod.rotator_label_ok(
        ctx.adapter.combine_backend, ctx.record.get("drizzle")
    )
    if strip_wcs:
        data_header = frame_facts_mod.strip_celestial_wcs(data_header)
        noise_header = frame_facts_mod.strip_celestial_wcs(noise_header)
    cutout_mod.write_fits(data_cut, data_header, out_dir / "data.fits")
    cutout_mod.write_fits(noise_cut, noise_header, out_dir / "noise_map.fits")
    ctx.record["bad_pixel_policy"] = mask_diag

    # The mosaic-wide WHT uniformity mixes coverage tiers across the full
    # union footprint; the science verdict belongs to the cutout region.
    wht_cut, wht_cut_header, _ = cutout_mod.make_cutout(
        wht, header, spec.ra, spec.dec, spec.cutout_shape
    )
    ctx.record["drizzle"]["weight_uniformity_cutout"] = check_weight_uniformity(
        wht_cut
    )
    # weight.fits: the drizzle weight (coverage) map on the data.fits grid
    # and WCS, so coverage stays inspectable after work/ is deleted.
    weight_header = wht_cut_header.copy()
    if strip_wcs:
        weight_header = frame_facts_mod.strip_celestial_wcs(weight_header)
    # The weight is not in the data's units (inverse variance for IVM).
    weight_header.remove("BUNIT", ignore_missing=True)
    # The backend's recorded weight type (finding 17); records from before it
    # existed fall back to the AstroDrizzle keyword.
    drizzle_rec = ctx.record["drizzle"]
    weight_type = drizzle_rec.get("weight_type") or (drizzle_rec.get("drizzle_kwargs") or {}).get(
        "final_wht_type") or "unknown"
    # astropy truncates a comment that overruns the 80-character card, so each
    # one describes the recorded type only.
    weight_header["WHTTYPE"] = (
        str(weight_type),
        _WEIGHT_TYPE_COMMENTS.get(str(weight_type), "combine weight type"),
    )
    cutout_mod.write_fits(wht_cut, weight_header, out_dir / "weight.fits")
    # ...and the cutout-wide statistic still averages the lens away: a stripe
    # of reduced-but-finite coverage through the deflector core moves neither
    # it nor the bad-pixel policy above (issue #65 leg 2). Recorded, not
    # raised. On a north-up grid a detector column runs at the frame's roll
    # angle, not along an image axis, so the lines are also tested at each
    # input frame's detector-column angle (PyAutoReduce#91).
    # The diagnostic records and never raises, so a frame WCS that cannot be
    # read falls back to rows and columns and says so, rather than abort
    # packaging.
    line_angles, angle_error = [], None
    if ctx.adapter.key in _DETECTOR_ANGLE_INSTRUMENTS:
        try:
            line_angles = detector_column_angles(ctx.exposures, wht_cut_header)
        except Exception as exc:  # noqa: BLE001 - recorded, never raised
            angle_error = f"{type(exc).__name__}: {exc}"
    deficit = check_local_weight_deficit(
        wht_cut,
        center_xy=center_xy,
        pixel_scale=spec.final_scale,
        line_angles_deg=line_angles,
    )
    if angle_error is not None:
        deficit["detector_angle_error"] = angle_error
    ctx.record["drizzle"]["local_weight_deficit"] = deficit

    psf_header = cutout_mod.psf_header(
        header, spec.final_scale, (ctx.record.get("psf") or {}).get("method")
    )
    fits.PrimaryHDU(psf.astype(np.float32), header=psf_header).writeto(
        out_dir / "psf.fits", overwrite=True
    )
    fits.PrimaryHDU(psf_full.astype(np.float32), header=psf_header).writeto(
        out_dir / "psf_full.fits", overwrite=True
    )
    products = ["data.fits", "noise_map.fits", "weight.fits", "psf.fits", "psf_full.fits"]
    # Tier-A keck reductions also ship the PSF-star epoch candidates.
    products += sorted(p.name for p in out_dir.glob("psf_candidate_*.fits"))
    ctx.record["package"] = {
        "products": products,
        "cutout_shape": list(spec.cutout_shape),
        "pixel_scale": spec.final_scale,
        # Backend-agnostic: both backends stamp BUNIT on the mosaic header.
        "data_units": str(header.get("BUNIT", "unknown")),
    }
    # The frame facts of the written products (docs/design/fits_contract.md),
    # read back from the headers just written; additive, recorded not raised.
    ctx.record["sky_frame"] = frame_facts_mod.mosaic_frame_record(
        data_header,
        noise_header,
        combine_backend=ctx.adapter.combine_backend,
        units=str(header.get("BUNIT", "unknown")),
        weight_header=weight_header,
        combine_provenance=ctx.record.get("drizzle"),
    )


def _retire_stale_frames(ctx: _StageContext) -> None:
    """
    A run without frame products into a folder that holds an earlier run's
    ``frames/`` (PyAutoReduce#119, finding 11): those frames are not
    products of this reduction, so ``frames/`` is moved aside to
    ``frames.stale-<UTC time>/`` (archived, never deleted) and the record
    says where. The report then sees no frames, as the record declares.
    """
    import time

    frames_dir = Path(ctx.out_dir) / "frames"
    if not frames_dir.is_dir():
        return
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    target = frames_dir.with_name(f"frames.stale-{stamp}")
    n = 1
    while target.exists():
        target = frames_dir.with_name(f"frames.stale-{stamp}-{n}")
        n += 1
    frames_dir.rename(target)
    ctx.record.setdefault("package", {})["stale_frames_moved_to"] = target.name


def _package_frames(ctx: _StageContext) -> None:
    """
    Opt-in per-exposure frame products (roadmap "Per-exposure frame
    products") — a packaging mode over the already-calibrated exposures.
    Runs after _package (driz_cr DQ flags and any tweakreg WCS refinement
    exist by then) and before eviction can delete the cached frames.
    """
    if not ctx.spec.frame_products:
        _retire_stale_frames(ctx)
        return
    if ctx.adapter.observatory == "keck":
        # The ground path packages the pipeline's own prepared frames
        # (ctx.exposures after _ground_prepare) — offset-based registration,
        # constructed noise, frame-vs-stack outlier masks, native tier-A
        # PSF-star stamps (issue #33).
        from .package import keck_frames as keck_frames_mod

        fragment = keck_frames_mod.package_keck_frame_products(
            ctx.exposures,
            ctx.spec,
            ctx.adapter,
            ctx.out_dir,
            drizzle_prov=ctx.record["drizzle"],
            psf_star_frames=ctx.ground.get("psf_prepared") or [],
            psf_star_mjds=ctx.ground.get("psf_mjds") or [],
            psf_record=ctx.record.get("psf") or {},
        )
        ctx.record["frames"] = fragment
        ctx.record["package"]["products"].append("frames/manifest.json")
        return
    exposures = ctx.exposures
    multi = not ctx.record["drizzle"]["single_exposure_branch"]
    # Only "driz_cr" rejects against the stack (drizzle_kwargs_for).
    driz_cr_run = multi and ctx.spec.cr_method == "driz_cr"
    if ctx.adapter.observatory == "jwst":
        # The _crf products are the JWST analogue of driz_cr-flagged _flc
        # files: image3's outlier flags (DO_NOT_USE) and tweakreg-updated
        # WCS live there, not in the on-disk _cal inputs.
        crf_paths = ctx.record["drizzle"].get("crf_paths") or []
        if crf_paths:
            exposures = [Path(p) for p in crf_paths]
            source_note = "image3 _crf products (outlier-flagged, tweakreg WCS)"
        else:
            driz_cr_run = False
            source_note = (
                "_cal products — no _crf captured, stack outlier flags and "
                "tweakreg WCS updates absent"
            )
    elif driz_cr_run:
        source_note = "driz_cr-flagged _flc/_flt exposures (flags in place)"
    elif multi and ctx.spec.cr_method == "deepcr":
        source_note = (
            "_flc/_flt exposures with per-frame deepCR cosmic-ray flags in DQ "
            "(no stack rejection ran)"
        )
    else:
        source_note = "_flc/_flt exposures (no stack rejection ran, so no driz_cr flags)"
    fragment = frames_mod.package_frame_products(
        exposures,
        ctx.spec,
        ctx.adapter,
        ctx.out_dir,
        driz_cr_run=driz_cr_run,
        source_note=source_note,
        library_models=(ctx.native_psf or {}).get("models"),
    )
    ctx.record["frames"] = fragment
    ctx.record["package"]["products"].append("frames/manifest.json")


def _record_exposure_state(ctx: _StageContext, header) -> None:
    """
    Per-exposure facts and the calibration state, read from the combined
    exposures' own headers (PyAutoReduce#93).

    Runs straight after the science drizzle, when the CRDS sync has already
    written the context and reference assignments, so the headers hold what
    the shipped mosaic used, and before the PSF stage, whose optional no-CR
    star pass drizzles the same inputs again. Each HST chip's sky is
    measured on the chip and recorded beside its MDRIZSKY keyword, which by
    then holds the sky the science drizzle subtracted (see
    `provenance.exposure_facts`).
    `acquire.exposures` keeps its list of file names.
    """
    ctx.record["acquire"]["exposure_facts"] = provenance_mod.exposure_facts(
        ctx.exposures, ctx.spec, ctx.adapter
    )
    # The chips' sky footprints, for the report's footprint panel (recorded,
    # never raised: a footprint is a picture, not a product).
    try:
        ctx.record["acquire"]["exposure_footprints"] = provenance_mod.exposure_footprints(
            ctx.exposures
        )
    except Exception as exc:  # noqa: BLE001
        ctx.record["acquire"]["exposure_footprints_error"] = f"{type(exc).__name__}: {exc}"
    ctx.record["calibration"] = provenance_mod.calibration_state(
        ctx.exposures,
        mosaic_header=header,
        references_synced=ctx.record["acquire"].get("references_synced"),
    )


def _report(ctx: _StageContext) -> None:
    """
    Write reduction.png and reduction.md (and the frames/ pair) from the
    reduction.json just written. A failure is recorded in reduction.json
    under ``report`` and never fails the reduction.
    """
    import time
    import traceback

    from .report import report as report_fn

    t0 = time.time()
    try:
        written = report_fn(ctx.out_dir)
        ctx.record["report"] = {
            "files": sorted(Path(p).relative_to(ctx.out_dir).as_posix() for p in written.values()),
            "seconds": round(time.time() - t0, 2),
        }
    except Exception as err:  # noqa: BLE001 - the report never fails the reduction
        ctx.record["report"] = {
            "error": f"{type(err).__name__}: {err}",
            "traceback": traceback.format_exc(limit=8),
        }


def _clean_work(ctx: _StageContext) -> None:
    """Delete ``work/`` after a successful reduction unless ``keep_work``."""
    import shutil

    if ctx.spec.keep_work:
        return
    work = Path(ctx.work_dir)
    # Only the run's own work/ inside the dataset folder, never anything else.
    if work.is_dir() and work.parent == Path(ctx.out_dir) and work.name == "work":
        shutil.rmtree(work, ignore_errors=True)


def _evict(cache: cache_mod.ExposureCache, name: str, evict_when_done: bool) -> None:
    cache.mark_completed(name)
    if evict_when_done:
        cache.evict(name)
    cache.enforce_cap()


def reduce_target(
    spec: TargetSpec,
    cache_root: Path,
    output_root: Path,
    size_cap_bytes: Optional[int] = None,
    evict_when_done: bool = False,
) -> Dict:
    """Run the full pipeline for one target; returns the provenance record."""
    adapter = instruments.get(spec.instrument)
    final_scale_source = psf_backend_source = cr_method_source = None
    if adapter.domain == "imaging":
        # One concrete output scale for every stage: an unset final_scale
        # takes the adapter's recommendation, and reduction.json says which.
        spec, final_scale_source = spec.resolve_final_scale(adapter)
        # Likewise the mosaic PSF route: unset takes the instrument's default
        # (the STScI library PSF on HST, route A elsewhere).
        spec, psf_backend_source = spec.resolve_psf_backend(adapter)
        # And the cosmic-ray route: no stack rejection on WFC3/IR.
        spec, cr_method_source = spec.resolve_cr_method(adapter)
    observatory = getattr(adapter, "observatory", None)
    # Fail before any download — unsupported combinations are loud design
    # boundaries, not silently-skipped options.
    if spec.frame_products and observatory not in ("hst", "jwst", "keck"):
        raise ValueError(
            "frame_products supports HST, JWST and Keck only "
            f"(instrument {spec.instrument!r})"
        )
    if spec.recentre and observatory not in ("hst", "jwst"):
        raise ValueError(
            f"recentre supports HST and JWST only (instrument {spec.instrument!r})"
        )
    if spec.psf_from_frames and observatory not in ("hst", "jwst"):
        # The AO path's mosaic PSF is the tier-A epoch design
        # (keck_ao.md); combining native star stamps into a drizzled
        # kernel is not that design.
        raise ValueError(
            "psf_from_frames supports HST and JWST only "
            f"(instrument {spec.instrument!r})"
        )
    backend = getattr(adapter, "combine_backend", None)
    if spec.cr_method not in (None, "driz_cr") and backend != "astrodrizzle":
        raise ValueError(
            f"cr_method={spec.cr_method!r} supports the HST astrodrizzle "
            f"path only (instrument {spec.instrument!r})"
        )
    if spec.final_ra is not None and backend != "astrodrizzle":
        raise ValueError(
            "final_ra / final_dec support the HST astrodrizzle path only "
            f"(instrument {spec.instrument!r})"
        )
    if spec.cr_method == "none" and not getattr(adapter, "up_the_ramp", False):
        raise ValueError(
            "cr_method='none' needs a detector whose calibration rejects cosmic "
            f"rays up the ramp (WFC3/IR), not {spec.instrument!r}: nothing else "
            "would remove them"
        )
    if spec.cr_method == "deepcr" and spec.instrument not in cr_mod.DEEPCR_MODELS:
        raise ValueError(
            f"cr_method='deepcr' needs a registered deepCR model; none for "
            f"{spec.instrument!r} (known: {sorted(cr_mod.DEEPCR_MODELS)}; "
            "wfc3_ir cosmic rays are already per-frame flagged by calwf3 "
            "ramp fitting)"
        )
    if spec.psf_backend == "stdpsf" and not spec.psf_from_frames:
        from .psf import stdpsf as stdpsf_mod

        if adapter.key not in stdpsf_mod.SUPPORTED_INSTRUMENTS:
            from .psf.fallback import ModelPSFUnavailableError

            raise ModelPSFUnavailableError(
                f"psf_backend='stdpsf' needs an STScI library PSF; there is none for "
                f"instrument {spec.instrument!r} (supported: "
                f"{', '.join(stdpsf_mod.SUPPORTED_INSTRUMENTS)}); this is a hard stop"
            )
    if spec.psf_star_pass == "no_cr" and (
        backend != "astrodrizzle" or spec.psf_from_frames
    ):
        raise ValueError(
            "psf_star_pass='no_cr' builds a second AstroDrizzle pass for "
            "mosaic star finding — HST astrodrizzle path without "
            f"psf_from_frames only (instrument {spec.instrument!r}, "
            f"psf_from_frames={spec.psf_from_frames})"
        )
    if spec.inject_image and adapter.domain != "visibility" and (
        observatory, getattr(adapter, "combine_backend", None)
    ) not in (
        ("hst", "astrodrizzle"),
        ("jwst", "jwst_image3"),
        ("keck", "nirc2_native"),
    ):
        # Phases 1-3 of docs/design/simulate.md: imaging injection on the
        # three built paths, or the simobserve acquire-alternative on the
        # visibility branch. Survey cutouts are context, never injected.
        raise ValueError(
            "inject_image supports the HST astrodrizzle, JWST jwst_image3 "
            f"and Keck nirc2_native imaging paths, or visibility-domain "
            f"simulation via simobserve (instrument {spec.instrument!r}; "
            "docs/design/simulate.md)"
        )
    cache = cache_mod.ExposureCache(Path(cache_root), size_cap_bytes=size_cap_bytes)
    out_dir = Path(output_root) / spec.name
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "work"
    work_dir.mkdir(exist_ok=True)

    if adapter.domain == "cutout":
        # The survey-cutout branch (docs/design/surveys.md): fetch +
        # package colour context from pre-reduced coadd services. No
        # cache lifecycle — cutouts are small and fetched per run.
        from .surveys import pipeline as survey_pipeline

        record = survey_pipeline.reduce_survey_target(spec, adapter, out_dir)
        provenance_mod.write_reduction_json(out_dir, record)
        return record

    if adapter.domain == "visibility":
        # The visibility branch (docs/design/alma.md): its own stages, the
        # shared cache/provenance machinery, the same eviction contract.
        from .visibilities import pipeline as visibility_pipeline

        record = visibility_pipeline.reduce_visibility_target(
            spec, adapter, cache, out_dir, work_dir
        )
        # The cache lifecycle applies only when acquisition went through the
        # cache — a local alma_ms_dir reduction never creates a manifest
        # entry, and mark_completed on a missing entry is (rightly) loud.
        if record["acquire"]["source"] == "alma-archive":
            _evict(cache, spec.name, evict_when_done)
        return record

    ctx = _StageContext(
        spec=spec,
        adapter=adapter,
        cache=cache,
        out_dir=out_dir,
        work_dir=work_dir,
        record={
            "target": spec.as_dict(),
            "instrument": adapter.key,
            "final_scale_source": final_scale_source,
            "psf_backend_source": psf_backend_source,
            "cr_method_source": cr_method_source,
        },
    )

    _acquire(ctx)
    _align(ctx)
    _ground_prepare(ctx)
    _inject(ctx)
    _check_library_psf_epoch(ctx)
    sci, header, wht, exptime = _combine(ctx)
    if ctx.adapter.archive != "koa":
        _record_exposure_state(ctx, header)
    _centre(ctx, sci, header)
    noise = _noise(ctx, sci, wht, exptime, header)
    psf, psf_full = _psf(ctx, sci, header, noise)
    _validate(ctx, sci, header, noise, psf_full)
    _package(ctx, sci, header, wht, noise, psf, psf_full)
    _package_frames(ctx)
    provenance_mod.write_reduction_json(out_dir, ctx.record)
    # The human pair is made from the record just written; its outcome is
    # then added to the record itself.
    _report(ctx)
    provenance_mod.write_reduction_json(out_dir, ctx.record)
    _clean_work(ctx)
    _evict(ctx.cache, ctx.spec.name, evict_when_done)

    return ctx.record
