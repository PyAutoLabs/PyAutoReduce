"""
Target specification — the declarative input of a reduction.

A reduction is a pure function of a `TargetSpec` plus the archive (design doc
stage 0): re-running the pipeline on the same spec reproduces the dataset,
modulo upstream reference-file updates, which `reduction.json` records.
"""

from dataclasses import dataclass, field, asdict, replace
from pathlib import Path
from typing import Optional, Tuple

import yaml


@dataclass(frozen=True)
class TargetSpec:
    """Everything the pipeline needs to know about one target."""

    name: str
    ra: float  # degrees
    dec: float  # degrees
    instrument: str = "acs_wfc"
    filter_name: str = "F814W"

    # Restrict acquisition to these proposal IDs (None = all direct
    # calibration-level-2 observations at the coordinates).
    proposal_ids: Optional[Tuple[str, ...]] = None

    # CRDS reference files are revised on their own schedule, independent of
    # the exposure cache, so bestrefs re-syncs on every HST run by default.
    # False = explicit offline opt-out for a previously-synced cache
    # (reproducing a past run without network).
    sync_references: bool = True

    cutout_shape: Tuple[int, int] = (281, 281)

    # The lens-light centre is always measured and its offset from the cutout's
    # centre recorded (reduction.json["centring"], PyAutoReduce#139). None: the
    # products stay on ra / dec as given. "light": they are made at the measured
    # centre instead, when that measurement can be trusted (HST and JWST). The
    # mosaic is not drizzled again, so the cut is on whole pixels and up to
    # half a pixel per axis remains.
    recentre: Optional[str] = None

    # Drizzle dials (design doc stage 3). pixfrac and kernel are deliberately
    # user-facing: published practice spans no-drizzle -> 0.6 -> 1.0, so the
    # choice is configuration, never a buried default. final_scale
    # (arcsec / pix) None = the instrument adapter's
    # `recommended_final_scale` (0.05 ACS/WFC, 0.0396 WFC3/UVIS, 0.065
    # WFC3/IR, 0.03 / 0.06 NIRCam SW / LW, 0.010 / 0.040 NIRC2 narrow /
    # wide), resolved once at the start of `reduce_target`; reduction.json
    # records the resolved value and whether it came from the adapter or
    # the user. cutout_shape and the empirical-noise block sizes are in
    # output pixels, so their angular size follows this scale.
    final_scale: Optional[float] = None
    final_pixfrac: float = 0.8
    final_kernel: str = "square"
    # Sky position (degrees) put on the centre pixel of the drizzled grid, e.g.
    # the lens light (HST AstroDrizzle path; set both or neither). None: the
    # grid's position follows the exposures' footprint, as AstroDrizzle's own
    # default does. data.fits is still cut around ra / dec.
    final_ra: Optional[float] = None
    final_dec: Optional[float] = None

    # Noise-map calibration, HST AstroDrizzle path (design doc stage 4,
    # autoreduce/noise/rms.py). "empirical" scales the weight-map term
    # 1/sqrt(W) by k measured on the mosaic's blank sky (the 5 x 5 block-sum
    # noise); it raises if the field has too little clean sky. "ivm" ships
    # 1/sqrt(W) unscaled (k = 1). "ivm_times_r" is the pre-2026-12 recipe,
    # R x sqrt(sci/t + 1/W), about 23% high on real ACS mosaics; kept so
    # existing datasets stay re-derivable. JWST and Keck ignore this dial.
    noise_calibration: str = "empirical"

    # DQ bits AstroDrizzle treats as GOOD (issue #65). None = use the
    # adapter's exposure-count-keyed table, which mirrors STScI's MDRIZTAB
    # reference files; an explicit value overrides it at every N. Set both
    # deliberately: `driz_sep_bits` governs the separate drizzle that builds
    # the CR-rejection median (inert on the single-exposure branch), while
    # `final_bits` governs the shipped mosaic. Leaving them None is the
    # normal case — the dial exists because the *previous* behaviour was an
    # unintended inheritance of drizzlepac's package default `final_bits=0`,
    # which treats no bit as good and rejects every flagged pixel, including
    # the hot/warm/blob pixels calacs/calwf3 have already corrected.
    final_bits: Optional[int] = None
    driz_sep_bits: Optional[int] = None

    # Cosmic-ray rejection route for multi-exposure AstroDrizzle combines
    # (issue #61). "driz_cr" (STScI default): blotted-median reference +
    # driz_cr — on steep gradients (galaxy cores, stars) the sub-pixel-
    # dithered median reads systematically low, so genuine core flux can be
    # flagged as CR. "deepcr": per-frame deepCR masks written into each
    # exposure's DQ arrays (the AstroDrizzle CR bit, 4096), then a plain
    # weighted-mean drizzle with median/blot/driz_cr off and resetbits=0
    # (the default resetbits, 4096, would clear exactly the bit the masks
    # were written into). #61's reporter used LACosmic; the pipeline's
    # established per-frame CR machinery is deepCR (package/cosmic_rays.py),
    # reused here instead of adding a dependency. Default deliberately
    # unchanged pending SLACS validation (see hst_acs_pipeline.md stage 3).
    # "none" (WFC3/IR only): no stack rejection; calwf3 has already rejected
    # cosmic rays up the ramp, and driz_cr clips the undersampled cores of
    # bright stars (PyAutoReduce#137, docs/design/wfc3.md).
    # None (default) takes the instrument's `default_cr_method`: "none" on
    # WFC3/IR (ruled 2026-12-16), "driz_cr" elsewhere. Resolved once in
    # `reduce_target`; reduction.json records the value and its source.
    cr_method: Optional[str] = None

    # PSF products (design doc stage 5).
    psf_shape: Tuple[int, int] = (21, 21)
    psf_full_shape: Tuple[int, int] = (61, 61)

    # Opt-in per-exposure frame products (roadmap "Per-exposure frame
    # products"): additionally package every calibrated _flc/_flt chip as a
    # modeling-ready native-pixel product set under <out>/frames/. HST-only;
    # off by default — deepCR per-frame cosmic-ray masking is slow.
    frame_products: bool = False

    # Build the mosaic psf.fits from the per-frame tier-1 ePSFs (drop-
    # convolved, resampled through each frame's geometry, exptime-weighted)
    # instead of estimating on the drizzled mosaic. HST-only; independent of
    # frame_products (the frame ePSFs are built either way).
    psf_from_frames: bool = False

    # PSF back-end for the mosaic path: "stdpsf" (the STScI HST1PASS library
    # PSF evaluated per exposure — ACS focus fitted on the build-half stars —
    # and drizzled with the science keywords; HST only, autoreduce/psf/stdpsf.py,
    # PyAutoReduce#117), "epsf" (route A: photutils ePSF from the mosaic's own
    # stars) or "starred" (Tier-1b super-sampled ePSF from the same field
    # stars; requires the optional `pyautoreduce[starred]` extra — GPL/JAX,
    # isolated). None (default) takes the instrument's `default_psf_backend`:
    # "stdpsf" on HST (ACS/WFC, WFC3/IR, WFC3/UVIS; ruled 2026-12-13,
    # docs/maturity/psf_default_hst.md), "epsf" elsewhere; reduction.json
    # records the resolved value and `psf_backend_source`. Ignored when
    # psf_from_frames or the Keck tier-A path own the PSF stage.
    psf_backend: Optional[str] = None

    # Which drizzle pass feeds mosaic PSF star finding + stamp extraction
    # (issue #62): driz_cr's core rejection can hole PSF-star cores before
    # DAOStarFinder sees them, so the star pass is decoupled from the
    # shipped science mosaic. "auto" (default): the least-CR-rejected pass
    # that costs no extra drizzle — today that is always the science mosaic
    # (recorded with the reason); "science": pin star finding to the shipped
    # mosaic; "no_cr": build a dedicated CR-flag-ignoring drizzle for the
    # stars — an explicit opt-in, because it is a second full AstroDrizzle
    # pass (HST astrodrizzle path only). Provenance records which pass fed
    # the stars either way.
    psf_star_pass: str = "auto"

    # Star tests after the PSF stage (PyAutoReduce#108, bar 1): pixels per
    # PSF FWHM, held-out-star chi-squared, the exposure-against-drizzle
    # aliasing test and the native/drizzled residual ratio, written to
    # reduction.json["validation"] with stamps under <output>/validation/.
    # On by default; a failure is recorded and never fails the reduction.
    # False skips them (the skip is recorded).
    validate_stars: bool = True
    # The exposure side of the star tests (per-chip frame ePSF builds, the
    # exposure aliasing fits, native-vs-drizzled ratio): opt-in, because the
    # frame ePSF builds cost ~90-130 s for 8 ACS chips. Off, those entries
    # record skipped "validate_exposures=False"; the mosaic-side tests run.
    validate_exposures: bool = False

    # The drizzle intermediates (full mosaic, weight map, masks, logs) are
    # written to <output>/work/ and deleted once the reduction succeeds.
    # True keeps them; reduction.md then lists what is there.
    keep_work: bool = False

    # Alignment (HST): when an exposure's WCS sits further than this from the
    # exposures' mean (native pixels, measured from the compact sources they
    # share), each WCS is shifted by its measured offset before the drizzle.
    alignment_tolerance_pix: float = 0.1

    # Synthetic-source injection (docs/design/simulate.md, phase 1 —
    # HST astrodrizzle path only). Path to a plain FITS image whose pixel
    # values are e-/s per input pixel; None = no injection.
    inject_image: Optional[str] = None
    # arcsec/pix of the input image; required with inject_image.
    inject_pixel_scale: Optional[float] = None
    # (ra, dec) degrees the input image is centred on; None = the target.
    inject_position: Optional[Tuple[float, float]] = None
    # PSF FITS (native scale, odd shape) convolved with the rendered input
    # on every frame; None = each frame's tier-1 ePSF (loud when the star
    # field cannot support one).
    inject_psf: Optional[str] = None
    # Seed for the injected source's per-frame Poisson realisations.
    inject_seed: int = 0

    # Visibility-domain (ALMA) additions — ignored by imaging instruments,
    # required by the visibility branch (docs/design/alma.md). The imaging
    # dials above (cutout, drizzle, psf shapes) are ignored in return.
    # Execution-block uids pinning the measurement sets, e.g.
    # ("A002_Xb9b1b9_X3046",).
    alma_uids: Optional[Tuple[str, ...]] = None
    # The science field name inside the MS, e.g. "G09v1.40".
    alma_field: Optional[str] = None
    # Spectral windows to extract, e.g. ("1", "2") — line-bearing spws are
    # simply left out for continuum work.
    alma_spws: Optional[Tuple[str, ...]] = None
    # Channel-averaging width; 0 = collapse each spw fully (the continuum
    # default).
    alma_width: int = 0
    # Directory of calibrated per-uid MS (uid___<uid>.ms.split.cal) from an
    # ARC delivery / scriptForPI restore; None = acquire from the archive.
    alma_ms_dir: Optional[str] = None
    # ALMA project code for archive acquisition, e.g. "2016.1.00282.S".
    alma_project_code: Optional[str] = None

    # Survey-cutout additions (docs/design/surveys.md) — ignored by the
    # imaging and visibility branches. Bands to fetch; None = the
    # adapter's defaults.
    survey_bands: Optional[Tuple[str, ...]] = None

    # simobserve acquire-alternative (docs/design/simulate.md phase 3) —
    # active when inject_image is set on a visibility-domain instrument.
    # Array configuration file name (casatools data repo).
    alma_sim_antennalist: str = "alma.cycle8.3.cfg"
    alma_sim_totaltime_s: float = 1800.0
    alma_sim_integration_s: float = 10.0
    alma_sim_freq_ghz: float = 230.0
    # Precipitable water vapour for tsys-atm thermal noise; 0 = noiseless.
    alma_sim_pwv_mm: float = 0.5

    # Ground-based (KOA) additions — ignored by space-based instruments.
    # Explicit KOA identifiers pin the science frame set exactly (the raw
    # archive has no association tables); None = query by coords + program.
    koa_science_ids: Optional[Tuple[str, ...]] = None
    # PSF-star frames from the same program/night, reduced pipeline-identically
    # into candidate PSF products (tier A; docs/design/keck_ao.md stage 6).
    koa_psf_star_ids: Optional[Tuple[str, ...]] = None
    # Running-sky window: number of temporally adjacent frames the per-frame
    # sky is medianed over (K'-band sky varies on minutes timescales).
    sky_window: int = 9

    def __post_init__(self):
        if not -360.0 <= self.ra <= 360.0:
            raise ValueError(f"ra out of range: {self.ra}")
        if not -90.0 <= self.dec <= 90.0:
            raise ValueError(f"dec out of range: {self.dec}")
        if self.final_scale is not None and not self.final_scale > 0.0:
            raise ValueError(
                "final_scale must be a positive arcsec/pix or None "
                f"(None = the instrument's recommended scale): {self.final_scale}"
            )
        if not 0.0 < self.final_pixfrac <= 1.0:
            raise ValueError(f"final_pixfrac must be in (0, 1]: {self.final_pixfrac}")
        if (self.final_ra is None) != (self.final_dec is None):
            raise ValueError(
                "final_ra and final_dec must be set together: "
                f"final_ra={self.final_ra}, final_dec={self.final_dec}"
            )
        if self.final_ra is not None and not -360.0 <= self.final_ra <= 360.0:
            raise ValueError(f"final_ra out of range: {self.final_ra}")
        if self.final_dec is not None and not -90.0 <= self.final_dec <= 90.0:
            raise ValueError(f"final_dec out of range: {self.final_dec}")
        for bits_name in ("final_bits", "driz_sep_bits"):
            bits = getattr(self, bits_name)
            if bits is not None and (not isinstance(bits, int) or bits < 0):
                raise ValueError(
                    f"{bits_name} must be a non-negative int bitmask or None "
                    f"(None = the adapter's MDRIZTAB-derived default): {bits!r}"
                )
        if self.noise_calibration not in ("empirical", "ivm", "ivm_times_r"):
            raise ValueError(
                "noise_calibration must be 'empirical', 'ivm' or 'ivm_times_r': "
                f"{self.noise_calibration!r}"
            )
        if self.cr_method not in (None, "driz_cr", "deepcr", "none"):
            raise ValueError(
                f"cr_method must be None, 'driz_cr', 'deepcr' or 'none': {self.cr_method!r}"
            )
        if self.recentre not in (None, "light"):
            raise ValueError(f"recentre must be None or 'light': {self.recentre!r}")
        if self.psf_backend not in (None, "epsf", "starred", "stdpsf"):
            raise ValueError(
                "psf_backend must be None, 'epsf', 'starred' or 'stdpsf': "
                f"{self.psf_backend!r}"
            )
        if self.psf_star_pass not in ("auto", "science", "no_cr"):
            raise ValueError(
                "psf_star_pass must be 'auto', 'science' or 'no_cr': "
                f"{self.psf_star_pass!r}"
            )
        if self.alma_width < 0:
            raise ValueError(
                f"alma_width must be >= 0 (0 = collapse the spw): {self.alma_width}"
            )
        for shape_name in ("cutout_shape", "psf_shape", "psf_full_shape"):
            shape = getattr(self, shape_name)
            if len(shape) != 2 or any(s < 1 for s in shape):
                raise ValueError(f"{shape_name} must be two positive ints: {shape}")
        for shape_name in ("psf_shape", "psf_full_shape"):
            shape = getattr(self, shape_name)
            if any(s % 2 == 0 for s in shape):
                raise ValueError(
                    f"{shape_name} must be odd so the PSF has a centre pixel: {shape}"
                )
        for name in (
            "alma_sim_totaltime_s", "alma_sim_integration_s", "alma_sim_freq_ghz"
        ):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive: {getattr(self, name)}")
        if self.alma_sim_pwv_mm < 0.0:
            raise ValueError(f"alma_sim_pwv_mm must be >= 0: {self.alma_sim_pwv_mm}")
        if self.inject_image is not None:
            if self.inject_pixel_scale is None or self.inject_pixel_scale <= 0.0:
                raise ValueError(
                    "inject_image requires a positive inject_pixel_scale "
                    f"(arcsec/pix of the input image): {self.inject_pixel_scale}"
                )
            if self.inject_position is not None and len(self.inject_position) != 2:
                raise ValueError(
                    f"inject_position must be (ra, dec) degrees: {self.inject_position}"
                )
        elif any(
            getattr(self, k) is not None
            for k in ("inject_pixel_scale", "inject_position", "inject_psf")
        ):
            raise ValueError(
                "inject_pixel_scale/inject_position/inject_psf are set but "
                "inject_image is None — injection dials require an input image"
            )

    @classmethod
    def from_yaml(cls, path) -> "TargetSpec":
        with open(path) as f:
            raw = yaml.safe_load(f)
        for key in ("cutout_shape", "psf_shape", "psf_full_shape"):
            if key in raw:
                raw[key] = tuple(raw[key])
        if raw.get("inject_position") is not None:
            raw["inject_position"] = tuple(float(v) for v in raw["inject_position"])
        for key in (
            "proposal_ids",
            "koa_science_ids",
            "koa_psf_star_ids",
            "alma_uids",
            "alma_spws",
            "survey_bands",
        ):
            if raw.get(key) is not None:
                raw[key] = tuple(str(p) for p in raw[key])
        return cls(**raw)

    def resolve_final_scale(self, adapter) -> Tuple["TargetSpec", str]:
        """
        This spec with `final_scale` made concrete, and where it came from.

        Returns ``(spec, "user")`` unchanged when the scale was set
        explicitly, else a copy carrying ``adapter.recommended_final_scale``
        and ``"adapter"``.
        """
        if self.final_scale is not None:
            return self, "user"
        return replace(self, final_scale=adapter.recommended_final_scale), "adapter"

    def resolve_psf_backend(self, adapter) -> Tuple["TargetSpec", str]:
        """
        This spec with `psf_backend` made concrete, and where it came from:
        ``(spec, "user")`` when set explicitly, else a copy carrying
        ``adapter.default_psf_backend`` and ``"adapter"``.
        """
        if self.psf_backend is not None:
            return self, "user"
        return replace(self, psf_backend=getattr(adapter, "default_psf_backend", "epsf")), "adapter"

    def resolve_cr_method(self, adapter) -> Tuple["TargetSpec", str]:
        """
        This spec with `cr_method` made concrete, and where it came from:
        ``(spec, "user")`` when set explicitly, else a copy carrying
        ``adapter.default_cr_method`` and ``"adapter"``.
        """
        if self.cr_method is not None:
            return self, "user"
        return replace(self, cr_method=getattr(adapter, "default_cr_method", "driz_cr")), "adapter"

    def as_dict(self) -> dict:
        return asdict(self)
