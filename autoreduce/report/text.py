"""
``reduction.md``: the stage-by-stage report of one reduced dataset, built
from its ``reduction.json``.

Plain Python and the standard library only (no matplotlib), so the text
can always be written even where plotting fails. Every reader of the
record is defensive: a block that is missing, from an older reduction or
from another instrument family says so in words, never raises.
"""

import dataclasses
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Instrument registry key -> maturity-record instrument (autoreduce/maturity.yaml).
MATURITY_INSTRUMENT = {
    "acs_wfc": "hst_acs",
    "wfc3_ir": "hst_wfc3_ir",
    "wfc3_uvis": "hst_wfc3_uvis",
    "nircam_sw": "jwst_nircam",
    "nircam_lw": "jwst_nircam",
    "nirc2_narrow": "keck_nirc2",
    "nirc2_wide": "keck_nirc2",
    "alma": "alma",
    "legacy_surveys": "surveys",
    "sdss": "surveys",
    "panstarrs": "surveys",
}

INSTRUMENT_LABEL = {
    "acs_wfc": "HST ACS/WFC",
    "wfc3_ir": "HST WFC3/IR",
    "wfc3_uvis": "HST WFC3/UVIS",
    "nircam_sw": "JWST NIRCam (short wave)",
    "nircam_lw": "JWST NIRCam (long wave)",
    "nirc2_narrow": "Keck NIRC2 (narrow camera)",
    "nirc2_wide": "Keck NIRC2 (wide camera)",
}

# TargetSpec fields that only matter for another instrument family; the
# full settings table hides them unless they differ from the default.
_OTHER_FAMILY_PREFIXES = ("alma_", "koa_", "survey_")
_OTHER_FAMILY_FIELDS = ("sky_window",)
# What was reduced, not how: shown in the title lines, not as settings.
_IDENTITY_FIELDS = ("name", "ra", "dec", "instrument", "filter_name", "proposal_ids")

# What each setting does, in a few plain words (the settings tables).
SETTING_NOTES = {
    "final_scale": "output pixel size (arcsec)",
    "final_ra": "RA (deg) at the centre of the drizzled grid; None: set by the exposures",
    "final_dec": "Dec (deg) at the centre of the drizzled grid; None: set by the exposures",
    "recentre": "None: products on RA / Dec as given; light: on the measured lens light",
    "final_pixfrac": "drop size as a fraction of the input pixel",
    "final_kernel": "shape of each drizzled drop",
    "noise_calibration": "how the noise map is calibrated",
    "final_bits": "DQ flags treated as good in the final drizzle",
    "driz_sep_bits": "DQ flags treated as good in the cosmic-ray pass",
    "cr_method": "cosmic-ray rejection",
    "cutout_shape": "size of data.fits in output pixels",
    "psf_shape": "size of psf.fits",
    "psf_full_shape": "size of psf_full.fits",
    "frame_products": "also package each exposure chip",
    "psf_from_frames": "build the PSF from per-exposure PSFs",
    "psf_backend": "PSF method on the mosaic",
    "psf_star_pass": "which drizzle the PSF stars come from",
    "validate_stars": "run the star tests",
    "validate_exposures": "also test the PSF on single exposures",
    "sync_references": "refresh calibration reference files",
    "keep_work": "keep the work/ folder after the reduction",
    "proposal_ids": "HST/JWST programmes used",
    "alignment_tolerance_pix": "alignment residual that triggers refinement",
    "inject_image": "synthetic source injected",
}


def _fmt(value, digits: int = 3) -> str:
    """A short human string for a record value."""
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if value != value:  # NaN
            return "n/a"
        if value == 0:
            return "0"
        if abs(value) >= 1e4 or abs(value) < 1e-3:
            return f"{value:.{digits}g}"
        return f"{value:.{digits}g}" if abs(value) < 1 else f"{value:.{max(digits, 4)}g}"
    if isinstance(value, (list, tuple)):
        if len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
            return f"{_fmt(value[0])} x {_fmt(value[1])}"
        return ", ".join(_fmt(v) for v in value) if value else "none"
    return str(value)


def _pct(value) -> str:
    return "n/a" if value is None else f"{100.0 * float(value):.1f}%"


def _table(header: Sequence[str], rows: Sequence[Sequence]) -> List[str]:
    if not rows:
        return []
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        lines.append("| " + " | ".join(str(c).replace("|", "/") for c in row) + " |")
    return lines


def _norm(value):
    """Lists and tuples compare equal (JSON turns tuples into lists)."""
    if isinstance(value, (list, tuple)):
        return [_norm(v) for v in value]
    return value


def spec_defaults() -> Dict:
    """TargetSpec's default for every field that has one."""
    from ..target import TargetSpec

    out = {}
    for f in dataclasses.fields(TargetSpec):
        if f.default is not dataclasses.MISSING:
            out[f.name] = f.default
        elif f.default_factory is not dataclasses.MISSING:  # pragma: no cover
            out[f.name] = f.default_factory()
    return out


def _adapter(instrument: Optional[str]):
    if not instrument:
        return None
    try:
        from .. import instruments

        return instruments.get(instrument)
    except Exception:  # noqa: BLE001 - an unknown instrument only loses context
        return None


def settings_rows(record: Dict) -> Tuple[List[Tuple], List[Tuple]]:
    """
    ``(differences, all)``: rows ``(setting, value, default, note)`` of the
    target settings. ``final_scale`` defaults to the instrument's
    recommended scale. Settings of other instrument families are left out
    of ``all`` unless they were changed.
    """
    target = record.get("target") or {}
    defaults = spec_defaults()
    adapter = _adapter(record.get("instrument") or target.get("instrument"))
    differences, rows = [], []
    for name, default in defaults.items():
        if name not in target or name in _IDENTITY_FIELDS:
            continue
        value = target[name]
        shown_default = default
        if name == "final_scale":
            recommended = getattr(adapter, "recommended_final_scale", None)
            source = record.get("final_scale_source")
            shown_default = recommended
            if source == "adapter" or (source is None and recommended is not None
                                       and value is not None
                                       and abs(float(value) - float(recommended)) < 1e-9):
                is_default = True
            else:
                is_default = value is None
        elif name == "psf_backend":
            # Per-instrument default (PyAutoReduce#117): "stdpsf" on HST. A
            # record without psf_backend_source predates it, when "epsf" was
            # every instrument's default.
            source = record.get("psf_backend_source")
            if "psf_backend_source" in record:
                shown_default = getattr(adapter, "default_psf_backend", "epsf")
                is_default = source == "adapter" or value is None
            else:
                shown_default = "epsf"
                is_default = value in (None, "epsf")
        elif name == "cr_method":
            # Per-instrument default since 2026-12-16; a record without
            # cr_method_source predates it, when "driz_cr" was the default.
            shown_default = "driz_cr"
            is_default = value in (None, "driz_cr")
            if "cr_method_source" in record:
                shown_default = getattr(adapter, "default_cr_method", "driz_cr")
                is_default = record["cr_method_source"] == "adapter" or value is None
        else:
            is_default = _norm(value) == _norm(default)
        # A sky position needs its decimals.
        digits = 9 if name in ("final_ra", "final_dec") else 3
        row = (name, _fmt(value, digits), _fmt(shown_default), SETTING_NOTES.get(name, ""))
        other_family = name.startswith(_OTHER_FAMILY_PREFIXES) or name in _OTHER_FAMILY_FIELDS
        if not is_default:
            differences.append(row)
        if is_default and other_family:
            continue
        rows.append(row)
    return differences, rows


def missing_settings(record: Dict) -> List[str]:
    """Imaging settings TargetSpec has today that an older record does not hold."""
    target = record.get("target") or {}
    if not target:
        return []
    return [n for n in spec_defaults() if n not in target and n not in _IDENTITY_FIELDS
            and not n.startswith(_OTHER_FAMILY_PREFIXES) and n not in _OTHER_FAMILY_FIELDS]


# ---------------------------------------------------------------------------
# Warnings


def collect_warnings(record: Dict) -> List[str]:
    """Every check the record holds that did not pass, in plain words."""
    out: List[str] = []
    drizzle = record.get("drizzle") or {}
    for key, where in (("weight_uniformity", "whole mosaic"), ("weight_uniformity_cutout", "cutout")):
        block = drizzle.get(key) or {}
        if block and block.get("acceptable") is False:
            out.append(
                f"Weight map uneven over the {where}: rms/median {_fmt(block.get('wht_rms_over_median'))} "
                f"(limit {_fmt(block.get('limit'))})."
            )
    deficit = drizzle.get("local_weight_deficit") or {}
    if deficit and deficit.get("acceptable") is False:
        out.append(
            f"Low-coverage stripe near the lens: weakest line at {_fmt(deficit.get('min_line_ratio'))} "
            f"of the median weight (limit {_fmt(deficit.get('limit'))})."
        )
    if deficit.get("detector_angle_error"):
        out.append(f"Detector-column stripe test fell back to rows and columns: {deficit['detector_angle_error']}.")
    centring = record.get("centring") or {}
    if centring.get("offset_arcsec", 0.0) > centring.get("warn_above_arcsec", float("inf")):
        out.append(
            f"The lens light is {centring['offset_arcsec']:.2f} arcsec from the centre of the cutout "
            "(`recentre=\"light\"` makes the products on the light)."
        )
    elif centring.get("recentre") and not centring.get("trusted"):
        out.append(f"The cutout was not recentred on the lens light: {centring.get('reason')}.")
    acquire = record.get("acquire") or {}
    if acquire.get("n_skipped_unusable"):
        out.append(
            f"{acquire['n_skipped_unusable']} exposure(s) were unusable and left out: "
            f"{_fmt(acquire.get('unusable_exposures'))}."
        )
    if acquire.get("references_synced") is False and (record.get("target") or {}).get("sync_references", True):
        out.append("Calibration reference files were not refreshed in this run.")
    bad = record.get("bad_pixel_policy") or {}
    if bad.get("n_masked_pixels"):
        out.append(f"{bad['n_masked_pixels']} isolated bad pixel(s) masked in the cutout (noise set very high).")
    noise = record.get("noise") or {}
    if (noise.get("blank_sky") or {}).get("measurement_failed"):
        out.append(f"Blank-sky noise measurement failed: {noise['blank_sky']['measurement_failed']}.")
    psf = record.get("psf") or {}
    if psf.get("psf_provisional"):
        out.append("The PSF is provisional (built from field stars on an AO image).")
    selection = psf.get("star_selection") or {}
    if selection.get("guard") in ("broad_recorded", "refused"):
        out.append(f"PSF star selection guard: {selection.get('guard')} ({selection.get('reason')}).")
    validation = record.get("validation") or {}
    if validation.get("error"):
        out.append(f"The star tests failed to run: {validation['error']}.")
    frame = record.get("sky_frame") or {}
    if frame and frame.get("conforms") is False:
        out.append("The sky frame does not follow the FITS contract (see Frame facts).")
    if frame.get("caveat"):
        out.append(f"Frame caveat: {frame['caveat']}.")
    software = record.get("software") or {}
    if software.get("autoreduce_git_dirty"):
        out.append("PyAutoReduce had uncommitted changes when this ran, so the commit alone does not pin the code.")
    report = record.get("report") or {}
    if report.get("error"):
        out.append(f"An earlier report attempt failed: {report['error']}.")
    frames = record.get("frames") or {}
    if frames.get("max_registration_residual_px") is None and frames.get("n_chips_written"):
        out.append("Frame-to-frame registration was not measured (too few compact sources common to two exposures).")
    if frames.get("n_chips_written") and frames.get("n_frames_with_psf", frames["n_chips_written"]) < frames["n_chips_written"]:
        out.append(
            f"Only {frames.get('n_frames_with_psf')} of {frames['n_chips_written']} frames have their own PSF."
        )
    return out


# ---------------------------------------------------------------------------
# Star-test headline numbers (shared with the sheet)


def heldout_label(summary: Dict) -> str:
    """
    How to name the chi-squared test's stars, from its record: held out only
    when ``held_out`` says the scored stars did not shape the PSF.
    """
    held = summary.get("held_out")
    if held is True:
        return "Held-out stars"
    if held is False:
        return "In-sample stars (the PSF was built from them)"
    return "Test stars (held-out status not recorded)"


def _is_chi2_headline(label: str) -> bool:
    return "reduced chi-squared (bright half" in label


def star_headline(validation: Optional[Dict]) -> Dict:
    """
    The phase-4 headline numbers, each with a label, from the validation
    block: held-out chi-squared (bright half), aliasing core residual
    (``common`` when the exposure side ran, else the drizzle side alone),
    the matched-aperture native/drizzled ratio and pixels per FWHM.
    ``recorded`` is False for a reduction made before the star tests.
    """
    v = validation or {}
    out: Dict = {"recorded": bool(v) and "skipped" not in v and "error" not in v, "items": []}
    if not v:
        out["why"] = "not recorded: this dataset was reduced before the star tests existed"
        return out
    if "skipped" in v:
        out["why"] = f"skipped ({v['skipped']})"
        return out
    if "error" in v:
        out["why"] = f"failed to run ({v['error']})"
        return out
    items = out["items"]
    held = v.get("heldout_chi2") or {}
    summ = held.get("summary") or {}
    if summ:
        bright = (summ.get("chi2_nu_bright_half") or {}).get("median")
        allc = (summ.get("chi2_nu") or {}).get("median")
        # The label follows the record (PyAutoReduce#119, finding 9): only a
        # route whose PSF never saw the scored stars calls them held out.
        prefix = heldout_label(summ)
        items.append((f"{prefix}, reduced chi-squared (bright half, median)", _fmt(bright)))
        items.append((f"{prefix}, reduced chi-squared (all scored, median)", _fmt(allc)))
        items.append((f"{prefix}: scored", f"{summ.get('n_scored')} of {summ.get('n_heldout')}"))
        if summ.get("psf"):
            items.append((f"{prefix}: PSF fitted", str(summ["psf"])))
        if summ.get("core_resid_flux_frac") is not None:
            items.append(("Core residual / star flux (median, r <= 2 px)", _pct(summ.get("core_resid_flux_frac"))))
    elif "skipped" in held:
        items.append(("Held-out stars", f"skipped: {held['skipped']}"))
    alias_block = v.get("aliasing") or {}
    alias = alias_block.get("summary") or {}
    common = alias.get("common") or {}
    if alias_block.get("skipped"):
        items.append(("Aliasing test", f"skipped: {alias_block['skipped']}"))
    elif common and "skipped" not in common:
        items.append(("Core RMS / peak, exposures (common stars, headline)",
                      _pct((common.get("exposures") or {}).get("core_rms_frac"))))
        items.append(("Core RMS / peak, drizzle (common stars, headline)",
                      _pct((common.get("drizzle") or {}).get("core_rms_frac"))))
        items.append(("Drizzle / exposure core RMS ratio (common stars)",
                      _fmt(common.get("core_rms_ratio_drizzle_over_exposures"))))
    else:
        drz = (alias.get("pooled") or {}).get("drizzle") or {}
        if drz.get("core_rms_frac") is not None:
            items.append(("Core RMS / peak on the drizzle (drizzle side only)", _pct(drz.get("core_rms_frac"))))
            items.append(("Stars fitted on the drizzle", _fmt(drz.get("n_stars"))))
        if common.get("skipped"):
            items.append(("Aliasing test, exposure side", f"skipped: {common['skipped']}"))
    ratio_block = v.get("native_vs_drizzled") or {}
    ratio = ratio_block.get("summary") or {}
    if ratio.get("ratio_matched") is not None:
        items.append(("Drizzled / native residual, matched aperture (headline)", _fmt(ratio.get("ratio_matched"))))
    elif ratio_block.get("skipped"):
        items.append(("Drizzled / native residual test", f"skipped: {ratio_block['skipped']}"))
    elif ratio.get("ratio_matched_skipped"):
        items.append(("Drizzled / native residual, matched aperture", f"skipped: {ratio['ratio_matched_skipped']}"))
    ppf = (v.get("pixels_per_fwhm") or {})
    drz_ppf = (ppf.get("drizzled_kernel") or {}).get("pixels_per_fwhm")
    if drz_ppf is not None:
        items.append(("PSF FWHM in native pixels (drizzled kernel)", _fmt(drz_ppf)))
    nat_ppf = (ppf.get("native") or {}).get("pixels_per_fwhm")
    if nat_ppf is not None:
        items.append(("PSF FWHM in native pixels (single exposures)", _fmt(nat_ppf)))
    return out


# ---------------------------------------------------------------------------
# Sections


def _maturity_section(record: Dict, product: str = "mosaic") -> List[str]:
    """The record row for this instrument and filter; ``product`` is ``mosaic`` or ``exposures``."""
    target = record.get("target") or {}
    instrument = record.get("instrument") or target.get("instrument")
    m_inst = MATURITY_INSTRUMENT.get(instrument or "")
    filt = target.get("filter_name")
    lines = ["## How far this kind of reduction is proven", ""]
    if m_inst is None:
        lines += [f"No maturity row covers the instrument `{instrument}`.", ""]
        return lines
    try:
        from ..maturity import maturity as _maturity

        rows = _maturity(instrument=m_inst, product=product)
    except Exception as err:  # noqa: BLE001
        return lines + [f"The maturity record could not be read ({type(err).__name__}: {err}).", ""]
    match = [r for r in rows if r.filter == filt] or [r for r in rows if r.filter == "any"]
    if not match:
        lines += [
            f"No row: the maturity record has no entry for {m_inst} {filt} {product}, "
            "so nothing about this reduction has been checked on stars or in lensing.",
            "",
        ]
        return lines
    row = match[0]
    lines += [
        f"Maturity record row **{row.instrument} / {row.filter} / {row.product}** "
        "(`autoreduce/maturity.yaml`; \"proposed\" means a human has not ruled it yet):",
        "",
        f"- **Stars** (residuals on stars are good): {row.bar1_stars.label}. {row.bar1_stars.note}",
        f"- **Lensing** (used in PyAutoLens and passes lensing checks): {row.bar2_lensing.label}. "
        f"{row.bar2_lensing.note}",
        "",
    ]
    return lines


def _glance(record: Dict, differences: List[Tuple], warnings: List[str], headline: Dict) -> List[str]:
    target = record.get("target") or {}
    acquire = record.get("acquire") or {}
    drizzle = record.get("drizzle") or {}
    kw = drizzle.get("drizzle_kwargs") or {}
    noise = record.get("noise") or {}
    psf = record.get("psf") or {}
    rows = []
    n_exp = acquire.get("n_exposures")
    total = sum((f.get("exptime") or 0) for f in acquire.get("exposure_facts") or []) or None
    rows.append(("Exposures", f"{n_exp} ({_fmt(acquire.get('exposures'))})"
                 + (f", {total:.0f} s in total" if total else "")))
    if kw:
        rows.append(("Drizzle", f"scale {_fmt(kw.get('final_scale'))}\", pixfrac {_fmt(kw.get('final_pixfrac'))}, "
                     f"kernel {kw.get('final_kernel')}"))
    elif target:
        rows.append(("Drizzle", f"scale {_fmt(target.get('final_scale'))}\", pixfrac "
                     f"{_fmt(target.get('final_pixfrac'))}, kernel {target.get('final_kernel')}"))
    if noise:
        rows.append(("Noise calibration", noise_summary(noise)))
    if psf:
        rows.append(("PSF route", psf_summary(psf)))
    if headline.get("items"):
        picked = [it for it in headline["items"]
                  if _is_chi2_headline(it[0]) or it[0].startswith((
                      "Core RMS / peak, drizzle", "Core RMS / peak on the drizzle", "Drizzled / native"))]
        rows.append(("PSF on stars", "; ".join(f"{k}: {v}" for k, v in (picked or headline["items"][:2]))))
    else:
        rows.append(("PSF on stars", f"star tests {headline.get('why', 'not recorded')}"))
    rows.append(("Settings changed from default",
                 ", ".join(f"{name} = {value}" for name, value, _d, _n in differences) or "none"))
    rows.append(("Warnings", f"{len(warnings)} (listed below)" if warnings else "none"))
    return ["## At a glance", ""] + _table(("", ""), rows) + [""]


def noise_summary(noise: Dict) -> str:
    mode = noise.get("mode")
    k = noise.get("background_scale")
    if mode == "empirical":
        return f"empirical: weight-map noise scaled by k = {_fmt(k)}, measured on blank sky"
    if mode == "ivm":
        return "ivm: weight-map noise unscaled (k = 1)"
    if mode == "ivm_times_r":
        return f"ivm_times_r (legacy): R x weight-map noise, R = {_fmt(noise.get('casertano_r_reference'))}"
    recipe = noise.get("recipe", "")
    if recipe.startswith("R *") and "ERR" not in recipe:
        return (f"legacy recipe {recipe} with R = {_fmt(noise.get('correlated_noise_factor'))} "
                "(made before the noise_calibration setting existed)")
    return recipe or "not recorded"


def psf_summary(psf: Dict) -> str:
    method = psf.get("method", "not recorded")
    parts = [str(method)]
    if psf.get("n_stars_used") is not None:
        parts.append(f"{psf['n_stars_used']} stars")
    sel = psf.get("star_selection") or {}
    if sel.get("reference"):
        parts.append(f"star identity: {sel['reference']}")
    return ", ".join(parts)


def _acquire_section(record: Dict) -> List[str]:
    a = record.get("acquire") or {}
    lines = ["### Acquire: which exposures", ""]
    if not a:
        return lines + ["Not recorded.", ""]
    target = record.get("target") or {}
    where = "downloaded from the archive" if a.get("downloaded") else "reused from the local cache"
    lines.append(
        f"{a.get('n_exposures')} exposure(s) were combined, {where}"
        + (f", from programme(s) {_fmt(target.get('proposal_ids'))}" if target.get("proposal_ids") else "")
        + ". Exposures that did not cover the target or had no usable data were dropped "
        f"({_fmt(a.get('n_skipped_off_target', 0))} off target, {_fmt(a.get('n_skipped_unusable', 0))} unusable)."
    )
    lines.append("")
    facts = a.get("exposure_facts") or []
    if facts:
        rows = []
        for f in facts:
            rows.append((f.get("file"), _fmt(f.get("exptime")), f"{f.get('date_obs')} {f.get('time_obs') or ''}".strip(),
                         f"{_fmt(f.get('postarg1'))}, {_fmt(f.get('postarg2'))}", _fmt(f.get("orientat")),
                         f.get("wcsname")))
        lines += _table(("file", "exptime (s)", "date", "dither offset (arcsec)", "roll (deg)", "WCS"), rows)
        sky_rows = [
            (f.get("file"), _fmt(c.get("extver")), _fmt(c.get("sky_measured")), _fmt(c.get("sky_scatter")),
             _fmt(c.get("n_sky_pixels")), _fmt(c.get("mdrizsky")), _fmt(c.get("bunit")))
            for f in facts for c in (f.get("chips") or [])
            if "sky_measured" in c or "sky_error" in c
        ]
        if sky_rows:
            lines.append("")
            lines.append(
                "Sky per chip, in the chip's own units. The measured sky is a sigma-clipped median of the "
                "chip's good pixels with sources and the target's surroundings masked; the per-exposure "
                "frame products subtract it. MDRIZSKY is the keyword in the file after the science "
                "drizzle: the sky that drizzle subtracted (the global minimum plus the exposure's match "
                "offset)."
            )
            lines.append("")
            lines += _table(("file", "chip", "measured sky", "clipped scatter", "sky pixels", "MDRIZSKY",
                             "units"), sky_rows)
            errors = [f"{f.get('file')} chip {c.get('extver')}: {c['sky_error']}"
                      for f in facts for c in (f.get("chips") or []) if c.get("sky_error")]
            if errors:
                lines.append("Sky not measured: " + "; ".join(errors) + ".")
    else:
        lines.append("Files: " + _fmt(a.get("exposures")) + ". (Per-exposure times and dithers were not "
                     "recorded by this older reduction.)")
    lines.append("")
    calib = record.get("calibration") or {}
    if calib:
        lines.append(f"Calibration: CRDS context {_fmt(calib.get('crds_context'))}, references refreshed: "
                     f"{_fmt(calib.get('references_synced'))}, PHOTFLAM {_fmt(calib.get('photflam'))}.")
        lines.append("")
    return lines


def _align_section(record: Dict) -> List[str]:
    a = record.get("align") or {}
    lines = ["### Align", ""]
    if not a:
        return lines + ["Not recorded.", ""]
    sols = a.get("wcs_solutions")
    if isinstance(sols, dict):
        names = sorted(set(sols.values()))
        if a.get("refined"):
            before, after = a.get("a_priori") or {}, a.get("after") or {}
            lines.append(f"The archive's astrometric solutions ({', '.join(names)}) put the exposures up to "
                         f"{_fmt(before.get('max_offset_px'))} native pixels from their mean, so each was shifted by "
                         f"its measured offset; {_fmt(after.get('max_offset_px'))} remains.")
        else:
            lines.append(f"The archive's astrometric solution was used as delivered ({', '.join(names)}).")
            if a.get("decision"):
                lines.append(f"Alignment check: {a['decision']}.")
    else:
        lines.append(f"WCS: {sols}; method: {a.get('method', 'n/a')}.")
    return lines + [""]


def _centring_section(record: Dict) -> List[str]:
    c = record.get("centring")
    if not c:
        return []
    lines = ["### Centring", ""]
    if not c.get("trusted"):
        lines.append(f"The centre of the lens light could not be measured: {c.get('reason')}. "
                     "The products are at the position given.")
        return lines + [""]
    ra, dec = c["light_radec"]
    lines.append(f"The lens light is centred at RA {ra:.6f}, Dec {dec:.6f}, "
                 f"{c['light_to_target_arcsec']:.3f} arcsec from the position given.")
    where = "on that centre" if c.get("recentred") else "on the position given"
    lines.append(f"The products were made {where}; the light is {c['offset_arcsec']:.3f} arcsec "
                 "from the centre of the cutout.")
    return lines + [""]


def _drizzle_section(record: Dict) -> List[str]:
    d = record.get("drizzle") or {}
    lines = ["### Drizzle", ""]
    if not d:
        return lines + ["Not recorded.", ""]
    kw = d.get("drizzle_kwargs") or {}
    if kw:
        lines.append(
            f"AstroDrizzle combined the exposures onto a north-up grid of {_fmt(kw.get('final_scale'))}\" pixels, "
            f"pixfrac {_fmt(kw.get('final_pixfrac'))}, kernel {kw.get('final_kernel')}, weights {kw.get('final_wht_type')}, "
            f"sky {kw.get('skymethod')}. Cosmic rays: {d.get('cr_method', 'driz_cr')}"
            f"{' (single exposure: no stack rejection)' if d.get('single_exposure_branch') else ''}."
        )
        centre = d.get("grid_centre")
        if centre:
            lines.append(f"The grid is centred on RA {centre['ra']:.7f}, Dec {centre['dec']:.7f} (`final_ra`, `final_dec`).")
    elif d.get("recipe") or d.get("backend"):
        lines.append(f"Combine: {d.get('recipe') or d.get('backend')}.")
    dq = d.get("dq_bits") or {}
    if dq:
        lines.append(f"Good DQ bits: final {dq.get('final_bits')} ({dq.get('final_bits_source')}), "
                     f"cosmic-ray pass {dq.get('driz_sep_bits')} ({dq.get('driz_sep_bits_source')}).")
    if d.get("correlated_noise_factor") is not None:
        lines.append(f"Correlated-noise factor R for these settings: {_fmt(d.get('correlated_noise_factor'))}.")
    lines.append("")
    rows = []
    for key, label in (("weight_uniformity", "weight evenness, whole mosaic (rms/median)"),
                       ("weight_uniformity_cutout", "weight evenness, cutout (rms/median)")):
        b = d.get(key) or {}
        if b:
            rows.append((label, _fmt(b.get("wht_rms_over_median")), f"< {_fmt(b.get('limit'))}",
                         "pass" if b.get("acceptable") else "FAIL"))
    lwd = d.get("local_weight_deficit") or {}
    if lwd:
        rows.append((f"weakest coverage line within {_fmt(lwd.get('radius_arcsec'))}\" of the lens (/ median)",
                     _fmt(lwd.get("min_line_ratio")), f"> {_fmt(lwd.get('limit'))}",
                     "pass" if lwd.get("acceptable") else "FAIL"))
    lines += _table(("check", "value", "limit", "result"), rows)
    return lines + [""]


def _noise_section(record: Dict) -> List[str]:
    n = record.get("noise") or {}
    lines = ["### Noise map", ""]
    if not n:
        return lines + ["Not recorded.", ""]
    lines.append(noise_summary(n) + ".")
    lines.append(f"Recipe: `{n.get('recipe')}`.")
    bs = n.get("blank_sky") or {}
    mode = n.get("mode")
    if bs and "measurement_failed" not in bs:
        lines.append("")
        blocks = (f"{bs.get('n_blocks')} blank-sky blocks ({bs.get('sum_size_pix')} x {bs.get('sum_size_pix')} "
                  f"pixel sums, more than {_fmt(bs.get('exclude_radius_arcsec'))}\" from the lens)")
        if mode == "empirical":
            # The only recipe that applies the blank-sky (correlation) calibration.
            lines.append(
                f"k comes from {blocks}. Drizzled pixels are correlated, so single pixels scatter less than "
                "the noise map says; the map is right for sums of pixels, which is what a model fit sees."
            )
        else:
            lines.append(
                f"The noise map applies k = {_fmt(n.get('background_scale'))}. The blank-sky measurement on "
                f"{blocks} is a diagnostic only: this recipe does not apply it."
            )
        # The applied factor (finding 10) and the measurement, never one shown as the other.
        rows = [("k applied to the noise map", _fmt(n.get("background_scale"))),
                ("k measured on blank sky" + ("" if mode == "empirical" else " (diagnostic, not applied)"),
                 _fmt(bs.get("background_scale"))),
                ("sky level subtracted from the source term", _fmt(n.get("source_sky_level"))),
                ("single-pixel std on blank sky", _fmt(bs.get("pixel_std"))),
                ("median 1/sqrt(weight)", _fmt(bs.get("median_inv_sqrt_weight"))),
                ("neighbour correlation x / y", f"{_fmt(bs.get('adjacent_corr_x'))} / {_fmt(bs.get('adjacent_corr_y'))}"),
                ("Casertano R for reference", _fmt(n.get("casertano_r_reference")))]
        lines.append("")
        lines += _table(("measurement", "value"), rows)
    elif n.get("empirical_background_rms") is not None:
        lines.append(f"Measured background rms: {_fmt(n.get('empirical_background_rms'))}.")
    return lines + [""]


def _psf_section(record: Dict) -> List[str]:
    p = record.get("psf") or {}
    lines = ["### PSF", ""]
    if not p:
        return lines + ["Not recorded.", ""]
    lines.append(f"Route: **{psf_summary(p)}**.")
    bits = []
    if p.get("fwhm_pix") is not None:
        bits.append(f"FWHM {_fmt(p.get('fwhm_pix'))} pixels on the PSF grid")
    if p.get("oversampling"):
        bits.append(f"oversampling {p.get('oversampling')}")
    if p.get("star_source_pass"):
        bits.append(f"stars found on the {p.get('star_source_pass')} drizzle ({p.get('star_source_reason', '')})")
    if bits:
        lines.append("; ".join(bits) + ".")
    if p.get("method") == "stdpsf":
        lines += [""] + _stdpsf_lines(p)
    sel = p.get("star_selection") or {}
    if sel:
        lines.append("")
        lines.append(f"Star selection: {sel.get('reason')}. Reference {sel.get('reference')}, "
                     f"{_fmt(sel.get('n_selected'))} stars kept from {_fmt(sel.get('n_candidates'))} candidates "
                     f"({_fmt(sel.get('n_gaia_selected'))} confirmed by Gaia), "
                     f"{_fmt(sel.get('n_removed_by_saturation_cut'))} removed as saturated "
                     f"(method {(sel.get('saturation') or {}).get('method')}).")
    elif p.get("method", "").startswith("epsf"):
        lines.append("")
        lines.append("The star selection was not recorded by this older reduction.")
    return lines + [""]


def _stdpsf_lines(p: Dict) -> List[str]:
    """The library PSF route (``psf_backend="stdpsf"``): which file, and the focus per exposure."""
    lib = p.get("library") or {}
    out = [f"STScI library PSF `{lib.get('file')}` (sha256 {str(lib.get('sha256'))[:12]}..., "
           f"from {lib.get('source')}), drizzled at mosaic pixel {_fmt(p.get('psf_pixel'))} with the "
           "science keywords, cosmic-ray steps off."]
    fixed = p.get("library_fixed_focus") or {}
    focus = p.get("focus") or {}
    if fixed:
        out.append(f"Focus: {focus.get('route')} (`{fixed.get('file')}`).")
    per = p.get("focus_per_exposure") or {}
    if per:
        out.append(f"Focus fitted per exposure on {_fmt(focus.get('n_build_stars'))} build-half stars "
                   "(the held-out half is not used):")
        out.append("")
        rows = []
        for name in sorted(per):
            r = per[name]
            b = r.get("blend") or {}
            rows.append((name, _fmt(r.get("focus_level")), f"{b.get('a')}/{b.get('b')} w={b.get('w')}",
                         _fmt(r.get("n_stars")), r.get("assigned", "fitted")))
        out += _table(("exposure", "focus level", "blend", "stars", "how"), rows)
    return out


def _validation_prose(v: Dict) -> str:
    """What each test fits, from the record (finding 9): never claims more than it measured."""
    summ = (v.get("heldout_chi2") or {}).get("summary") or {}
    parts = ["Each test fits a PSF to real stars in the image and looks at what is left over; "
             "a reduced chi-squared near 1 means the residual is at the noise level."]
    psf = summ.get("psf")
    if summ:
        held = summ.get("held_out")
        if held is True and psf and "rebuilt" in str(psf):
            parts.append(f"The chi-squared test fits {psf} and scores the other half: it tests how this route "
                         "builds a PSF, not the delivered kernel itself (built from all the stars).")
        elif held is True:
            parts.append(f"The chi-squared test fits {psf or 'the delivered kernel'} to stars that did not shape it.")
        elif held is False:
            parts.append(f"The chi-squared test fits {psf or 'the delivered kernel'} to stars it was built from: "
                         "an in-sample score, not a held-out one.")
        else:
            parts.append("The record does not say whether the chi-squared stars were held out.")
    parts.append("The aliasing and native-ratio tests fit the delivered kernel. "
                 "The picture is in `reduction.png` (star stamps: data, model, residual).")
    return " ".join(parts)


def _validation_section(record: Dict, headline: Dict) -> List[str]:
    v = record.get("validation")
    lines = ["### Star tests: how good the PSF is on stars", ""]
    if not headline.get("recorded"):
        why = headline.get("why", "not recorded")
        lines.append(f"The star tests were {why}.")
        if not v:
            lines.append("To get them, reduce the dataset again with the current PyAutoReduce "
                         "(`validate_stars=True` is the default); `autoreduce.report(path)` then shows them.")
        return lines + [""]
    lines.append(_validation_prose(v))
    lines.append("")
    lines += _table(("number", "value"), headline["items"])
    if v.get("star_reference"):
        lines += ["", f"Stars come from the PSF stage's selection ({v.get('star_reference')}); "
                  f"{len(v.get('stars_used') or [])} stars in total."]
    native = v.get("native_psf") or {}
    if native.get("skipped"):
        lines += ["", f"Single-exposure tests skipped: {native['skipped']} "
                  "(set `validate_exposures=True` to run them)."]
    if v.get("stamps_file"):
        lines += ["", f"Star stamps: `{v['stamps_file']}`."]
    return lines + [""]


def _package_section(record: Dict) -> List[str]:
    p = record.get("package") or {}
    lines = ["### Package", ""]
    if not p:
        return lines + ["Not recorded.", ""]
    lines.append(f"Files written: {_fmt(p.get('products'))}. Cutout {_fmt(p.get('cutout_shape'))} pixels at "
                 f"{_fmt(p.get('pixel_scale'))}\" per pixel, data units {p.get('data_units')}.")
    bad = record.get("bad_pixel_policy") or {}
    if bad:
        lines.append(f"Isolated bad pixels masked (noise set very high): {_fmt(bad.get('n_masked_pixels', 0))}.")
    if p.get("stale_frames_moved_to"):
        lines.append(f"An earlier run's `frames/` was moved to `{p['stale_frames_moved_to']}/`: those frames are "
                     "not products of this reduction.")
    return lines + [""]


def _frames_section(record: Dict) -> List[str]:
    f = record.get("frames")
    lines = ["### Frames (single-exposure products)", ""]
    if not f:
        lines.append("Not made (`frame_products=False`, the default).")
        return lines + [""]
    lines.append(
        f"{_fmt(f.get('n_chips_written'))} exposure chips packaged in `frames/` "
        f"({_fmt(f.get('n_chips_skipped', 0))} skipped), {_fmt(f.get('n_frames_with_psf'))} with their own PSF. "
        f"Largest frame-to-frame registration residual: {_fmt(f.get('max_registration_residual_px'))} native pixels. "
        "See `frames/reduction.md` and `frames/reduction.png`."
    )
    return lines + [""]


def _frame_facts_section(record: Dict) -> List[str]:
    s = record.get("sky_frame")
    lines = ["## Frame facts", ""]
    if not s:
        lines.append("Not recorded (this reduction predates the frame facts). "
                     "The data are drizzled north-up; check the header WCS of `data.fits`.")
        return lines + [""]
    rows = [("orientation", s.get("orientation")),
            ("+y axis position angle (deg)", _fmt(s.get("y_axis_pa_deg"))),
            ("pixel scale x, y (arcsec)", _fmt(s.get("pixel_scale_arcsec"))),
            ("projection", _fmt(s.get("ctype"))),
            ("data and noise headers agree", _fmt(s.get("hdus_agree"))),
            ("pixels follow the WCS", _fmt(s.get("pixels_follow_wcs"))),
            ("follows the FITS contract", _fmt(s.get("conforms"))),
            ("units", s.get("units"))]
    if "wcs_from_rotator" in s:
        rows.append(("WCS built from the rotator angle", _fmt(s.get("wcs_from_rotator"))))
        rows.append(("sky PA source", s.get("pa_source") or s.get("no_wcs_reason") or "-"))
    lines += _table(("fact", "value"), rows)
    kp = s.get("kernel_products") or {}
    if kp:
        lines += ["", f"PSF files ({_fmt(kp.get('products'))}): {kp.get('frame')}."]
    if s.get("caveat"):
        lines += ["", f"Caveat: {s['caveat']}."]
    return lines + [""]


def _work_section(record: Dict, folder: Path) -> List[str]:
    target = record.get("target") or {}
    keep = bool(target.get("keep_work", False))
    work = Path(folder) / "work"
    lines = ["## Working files", ""]
    if "keep_work" in target and not keep:
        lines.append("`work/` (the intermediate drizzle files) is deleted once the reduction finishes. "
                     "Set `keep_work=True` to keep it.")
    elif work.is_dir():
        files = sorted(p for p in work.rglob("*") if p.is_file())
        size = sum(p.stat().st_size for p in files)
        why = "kept (`keep_work=True`)" if keep else "present"
        lines.append(f"`work/` is {why}: {len(files)} file(s), {size / 1e6:.1f} MB. These are the intermediate "
                     "drizzle products (full mosaic, weight map, per-exposure masks and logs). The dataset does "
                     "not need them.")
        shown = files[:40]
        lines.append("")
        lines += [f"- `{p.relative_to(work)}` ({p.stat().st_size / 1e6:.1f} MB)" for p in shown]
        if len(files) > len(shown):
            lines.append(f"- ... and {len(files) - len(shown)} more")
    elif keep:
        lines.append("`keep_work=True` was set, but `work/` is no longer here.")
    else:
        lines.append("No `work/` folder here.")
    return lines + [""]


def _software_section(record: Dict) -> List[str]:
    s = record.get("software") or {}
    lines = ["## Software", ""]
    if not s:
        return lines + ["Not recorded.", ""]
    commit = s.get("autoreduce_git_commit")
    if commit:
        lines.append(f"PyAutoReduce commit `{commit}`" + (" (with uncommitted changes)" if s.get("autoreduce_git_dirty") else "") + ".")
    else:
        lines.append("PyAutoReduce commit: not recorded" + (" (installed package)" if "autoreduce_git_commit" in s else
                                                             " (older reduction)") + ".")
    rows = [(k, v) for k, v in s.items() if k not in ("autoreduce_git_commit", "autoreduce_git_dirty")]
    lines.append("")
    lines += _table(("package", "version"), rows)
    return lines + [""]


def build_markdown(record: Dict, folder: Path) -> str:
    """The whole ``reduction.md`` text for one dataset folder."""
    target = record.get("target") or {}
    name = target.get("name") or Path(folder).name
    instrument = record.get("instrument") or target.get("instrument")
    differences, all_rows = settings_rows(record)
    warnings = collect_warnings(record)
    headline = star_headline(record.get("validation"))
    label = INSTRUMENT_LABEL.get(instrument, instrument)
    lines = [
        f"# How {name} was reduced",
        "",
        f"{label} {target.get('filter_name', '')}, reduced by PyAutoReduce on {record.get('written_at', 'an unrecorded date')}. "
        "This file and `reduction.png` are made from `reduction.json`, the full machine record. "
        "Regenerate both with `autoreduce.report(path)`.",
        "",
        f"Target: RA {_fmt(target.get('ra'), 9)}, Dec {_fmt(target.get('dec'), 9)} (degrees)"
        + (f"; programme(s) {_fmt(target.get('proposal_ids'))}" if target.get("proposal_ids") else "") + ".",
        "",
    ]
    lines += _maturity_section(record)
    lines += _glance(record, differences, warnings, headline)
    lines += ["## Settings that differ from the defaults", ""]
    if differences:
        lines += _table(("setting", "value", "default", "what it does"), differences)
    else:
        lines.append("None: every recorded setting is the default.")
    unrecorded = missing_settings(record)
    if unrecorded:
        lines += ["", "This record is older than these settings, so it does not hold them (the stage "
                  "sections below say what was actually done): " + ", ".join(f"`{n}`" for n in unrecorded) + "."]
    lines += [""]
    lines += ["## Warnings", ""]
    lines += [f"- {w}" for w in warnings] if warnings else ["None: every recorded check passed."]
    lines += ["", "## What each stage did", ""]
    lines += _acquire_section(record)
    lines += _align_section(record)
    lines += _drizzle_section(record)
    lines += _centring_section(record)
    lines += _noise_section(record)
    lines += _psf_section(record)
    lines += _validation_section(record, headline)
    lines += _package_section(record)
    lines += _frames_section(record)
    lines += _frame_facts_section(record)
    lines += ["## All settings", ""]
    lines += _table(("setting", "value", "default", "what it does"), all_rows)
    lines += [""]
    lines += _work_section(record, folder)
    lines += _software_section(record)
    extra = sorted(k for k in record if k not in _KNOWN_BLOCKS)
    if extra:
        lines += ["## Other recorded blocks", "",
                  "`reduction.json` also holds: " + ", ".join(f"`{k}`" for k in extra) + ".", ""]
    return "\n".join(lines).rstrip() + "\n"


_KNOWN_BLOCKS = {
    "written_at", "software", "target", "instrument", "final_scale_source", "psf_backend_source", "cr_method_source", "acquire", "align", "drizzle", "centring",
    "noise", "psf", "validation", "bad_pixel_policy", "package", "sky_frame", "frames", "calibration", "report",
}


def build_unrecorded_markdown(folder: Path) -> str:
    """
    ``reduction.md`` for a folder with no ``reduction.json``: an assembled
    dataset (data from one reduction, PSF from another). Lists the side
    files that say where each part came from.
    """
    folder = Path(folder)
    lines = [
        f"# {folder.name}: no reduction record",
        "",
        "This folder has no `reduction.json`, so it was not made by one PyAutoReduce call. "
        "It was probably assembled by hand from several reductions. The picture in `reduction.png` "
        "shows the files as they are; nothing below is checked.",
        "",
        "## Where the parts came from",
        "",
    ]
    found = False
    for path in sorted(folder.glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(data, dict):
            continue
        pointers = [(k, v) for k, v in data.items() if isinstance(v, str) and len(v) < 200]
        if not pointers:
            continue
        found = True
        lines.append(f"`{path.name}`:")
        lines.append("")
        lines += [f"- {k}: `{v}`" for k, v in pointers]
        lines.append("")
    if not found:
        lines += ["No side file says where the data came from.", ""]
    else:
        lines += ["Run `autoreduce.report` on each source folder named above to see how that part was made.", ""]
    lines += [
        "## How to get a full record",
        "",
        "Reduce the dataset in one `autoreduce.reduce_target` call with the settings you want; "
        "the result carries `reduction.json`, `reduction.md` and `reduction.png`.",
        "",
    ]
    return "\n".join(lines)


def build_frames_markdown(record: Dict, manifest: Dict) -> str:
    """``frames/reduction.md``: the single-exposure products in one table."""
    target = record.get("target") or manifest.get("target") or {}
    name = target.get("name", "")
    lines = [
        f"# Single-exposure products of {name}",
        "",
        f"Each exposure chip is packaged on its own native pixels ({_fmt(manifest.get('native_scale'))}\" per pixel), "
        "with no drizzling. The drizzled mosaic and its report are one folder up (`../reduction.md`). "
        "The full machine record is `manifest.json`.",
        "",
        f"- **Source**: {manifest.get('source')}",
        f"- **Units**: {manifest.get('data_units')}",
        f"- **Cosmic rays**: {_fmt(manifest.get('cr_method'))}; stack rejection ran: {_fmt(manifest.get('driz_cr_run'))}",
        f"- **Bad pixels**: {(manifest.get('dq_semantics') or {}).get('policy', 'not recorded')}",
        f"- **Largest frame-to-frame registration residual**: {_fmt(manifest.get('max_registration_residual_px'))} "
        "native pixels (from matched compact sources; see `residual_error_px` for each frame's error)",
        "",
    ]
    if record:
        lines += _maturity_section(record, product="exposures")
    lines += ["## Frames", ""]
    rows = []
    for e in manifest.get("frames") or []:
        reg = e.get("registration") or {}
        psf = e.get("psf") or {}
        resid = None
        if reg.get("residual_dx_px") is not None and reg.get("residual_dy_px") is not None:
            resid = (float(reg["residual_dx_px"]) ** 2 + float(reg["residual_dy_px"]) ** 2) ** 0.5
        rows.append((e.get("dir"), e.get("source_file"), _fmt(e.get("exptime")),
                     _fmt(resid), _fmt(reg.get("residual_reliable")), psf.get("method"),
                     _fmt(psf.get("n_stars_used"))))
    lines += _table(("folder", "exposure", "exptime (s)", "registration residual (px)", "residual reliable",
                     "PSF", "PSF stars"), rows)
    skipped = manifest.get("skipped_chips") or []
    if skipped:
        lines += ["", "## Chips not packaged", ""]
        lines += [f"- {s.get('rootname')} chip {s.get('chip')}: {s.get('reason')}" for s in skipped]
    lines += ["", "## Registration", "", str(manifest.get("registration_note", "")), ""]
    return "\n".join(lines)
