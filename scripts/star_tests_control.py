"""
Control for the star tests (PyAutoReduce#108, phase 4b): run
``autoreduce.validation.star_tests`` on the science projects' cached data and
reproduce their numbers, then measure the library's own PSF routes.

F160W (``Science/development/reduce_hst_f160w``, ``star_aliasing_test.py``):
  three SLACS fields x four drizzles (0.065" pf0.8, 0.08" pf0.8, 0.10" pf1.0,
  0.13" pf1.0). The project's STScI STDPSF (WFC3/IR F160W) is evaluated
  through the project's own ``stdpsf_drizzled.py`` helper, imported by path
  here only (never by the library). Exposures: STDPSF at each star's
  detector position; drizzle: the STDPSF drizzled at the lens ("lens") and at
  each star ("at_star", position fixed), both read from the project's cached
  products. Stars: the project's list (``stars_<lens>.json``), summarised for
  the 4 point sources and all 9.
  Library routes: frame ePSF on the exposures; route A ePSF (4a star list)
  on each drizzle.

F814W (``Science/complete/reduce_hst_f814w``, T6 and T7):
  T7: focus-matched STDPBF per exposure (native) against the same PSFs
  drizzled at each star (the project's cached ``pbf_t7`` mosaic); T6: the
  focus-matched STDPBF lens kernel on held-out half-B stars (bright half).
  Each with the project's star list (recovered exactly through the old
  selection code path) and with 4a's list. Library routes: the pipeline's
  own validate stage (frame ePSF native, route A kernel, route A rebuilt per
  half) on 4a's list, timed.

**Needs data that is not public:** the two science projects (their cached
exposures and drizzles, STScI PSF products, result tables and helper
scripts ``stdpsf_drizzled.py`` / ``stdpbf_focus.py``). Point the script at
them with ``--f160w-project`` / ``--f814w-project`` or the environment
variables ``AUTOREDUCE_F160W_PROJECT`` / ``AUTOREDUCE_F814W_PROJECT``. The
helpers locate their own cache (exposures, drizzles) from their settings.

Reads only; writes to --out:
    python scripts/star_tests_control.py --out <dir> --f160w-project <dir> --f814w-project <dir>
        [--part f160w f814w] [--lenses ...]

Outputs: control.json (all rows and summaries), control.md (tables).

Two kinds of number (PyAutoReduce#113): the **pooled / T7** numbers, which
reproduce the projects (aliasing medians pooled over each side's own rows;
T7's fixed 7 x 7 stamp ratio), and the **common / matched** numbers, the
library's headline (aliasing on the stars fitted on both sides, each star's
exposures aggregated first; the native/drizzled ratio over one angular
aperture, normalised by pixel area).
"""

import argparse
import dataclasses
import glob
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np

warnings.filterwarnings("ignore")

import os

# Set from --f160w-project / --f814w-project (or the environment) in main().
F160W = None
F814W = None
PROJECT_ENV = {"f160w": "AUTOREDUCE_F160W_PROJECT", "f814w": "AUTOREDUCE_F814W_PROJECT"}
LENSES = ["slacs0946+1006", "slacs1430+4105", "slacs0252+0039"]
VARIANTS = {"default": (0.065, 0.8), "scale080": (0.08, 0.8), "scale100pf1": (0.10, 1.0),
            "scale130pf1": (0.13, 1.0)}
IR_NATIVE = 0.1283
IR_OK_BITS = 512 | 16
POINT_SOURCES = {"0252_04", "0946_06", "1430_03", "1430_04"}
F814W_GOOD_BITS = 336
T7_PEAK_RANGE = (1500.0, 60000.0)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Cache:
    """Gaia cache next to the control outputs (one directory per band and lens)."""

    def __init__(self, root):
        self.root = Path(root)

    def target_dir(self, name):
        d = self.root / name
        d.mkdir(parents=True, exist_ok=True)
        return d


def spec_from_record(red, **override):
    from autoreduce.target import TargetSpec

    names = {f.name for f in dataclasses.fields(TargetSpec)}
    kw = {k: v for k, v in red["target"].items() if k in names}
    for k in ("cutout_shape", "psf_shape", "psf_full_shape", "proposal_ids"):
        if isinstance(kw.get(k), list):
            kw[k] = tuple(kw[k])
    kw.update(override)
    return TargetSpec(**kw)


def select_4a(spec, sci, header, exposures, cache_root, work):
    """4a's star list on a mosaic, through the pipeline's own selection."""
    from autoreduce import instruments
    from autoreduce import pipeline as pl

    ctx = pl._StageContext(spec=spec, adapter=instruments.get(spec.instrument),
                           cache=_Cache(cache_root), out_dir=work, work_dir=work)
    ctx.exposures = list(exposures)
    return pl._select_psf_stars(ctx, sci, header)


def pooled(rows, keys=("core_rms_frac", "peak_resid_frac", "chi2_nu", "core_chi2_per_pixel")):
    out = {"n_rows": len(rows), "n_stars": len({(r["lens"], r["star"]) for r in rows})}
    for k in keys:
        v = [r[k] for r in rows if r.get(k) is not None and np.isfinite(r[k])]
        out[k] = float(np.median(v)) if v else None
    return out


# ---------------------------------------------------------------------------
# F160W


def f160w(args, out):
    from astropy.io import fits
    from astropy.wcs import WCS

    from autoreduce import instruments
    from autoreduce.psf import epsf as epsf_mod
    from autoreduce.validation import star_tests as st
    from autoreduce.validation import star_validation as sv

    sd = load_module("sd_f160w", F160W / "scripts/stdpsf_drizzled.py")
    models, _ = sd.chip_models(sd.LIBRARIES["IR"])
    stdpsf = st.model_psf(models[1])
    tables = F160W / "results/tables/aliasing"
    scratch = sd.SCRATCH
    adapter = instruments.get("wfc3_ir")
    rows, notes, library, pix = [], {}, {}, {}
    for lens in args.lenses:
        stars = json.loads((tables / f"stars_{lens}.json").read_text())
        ids = [s["id"] for s in stars]
        radec = np.array([[s["ra"], s["dec"]] for s in stars])
        flts = sorted(glob.glob(str(scratch / "cache" / lens / "mastDownload/HST/*/*_flt.fits")))
        for variant, (scale, _pf) in VARIANTS.items():
            t0 = time.time()
            mos_path = sd.SCRATCH / "work" / variant / lens / "work" / f"{lens}_f160w_drz_sci.fits"
            if not mos_path.exists():
                notes[f"{lens}/{variant}"] = "no mosaic"
                continue
            sci = fits.getdata(mos_path).astype(float)
            wht = fits.getdata(str(mos_path).replace("_sci.fits", "_wht.fits")).astype(float)
            header = fits.getheader(mos_path)
            var0 = np.where(wht > 0, 1.0 / np.where(wht > 0, wht, 1), np.inf)
            mosaic = st.Image(name="drizzle", sci=sci, var=var0, bad=~(wht > 0) | ~np.isfinite(sci),
                              wcs=WCS(header), header=header)
            texp = 4 * 599.0
            var_model = lambda m, scale=scale: np.clip(m, 0, None) / texp * (scale / IR_NATIVE) ** 2  # noqa: E731
            lens_k = fits.getdata(F160W / "dataset/reduced" / f"psf_stdpsf_{variant}" / lens / "psf_full.fits")
            pix[f"{lens}/{variant}/stdpsf_lens"] = st.pixels_per_fwhm(lens_k, scale, IR_NATIVE)
            half = int(np.ceil(st.ALIASING_HALF_NATIVE * IR_NATIVE / scale - 1e-9))

            def run(drizzled, tag, free=True, native=stdpsf, exposures=flts):
                res = st.aliasing_test(st.iter_exposure_images(exposures, ok_bits=IR_OK_BITS) if native else None,
                                       mosaic, radec, native, drizzled, native_scale=IR_NATIVE,
                                       mosaic_scale=scale, star_ids=ids, mosaic_var_model=var_model,
                                       drizzled_free_shift=free)
                for r in res["rows"]:
                    rows.append({"lens": lens, "variant": variant, "psf": tag, **r})
                return res

            run(st.kernel_psf(lens_k), "stdpsf_lens")
            star_mos = sorted(glob.glob(str(scratch / "work" / f"psf_stdpsf_{variant}" / lens / "stars/work/*_sci.fits")))
            if star_mos:
                run(st.psf_mosaic_psf(np.nan_to_num(fits.getdata(star_mos[0]).astype(float)), local_half=half),
                    "stdpsf_at_star", free=False)
            # Library route A on this drizzle, 4a's star list (the exposure side
            # stays the STDPSF so only the drizzle kernel changes).
            red = json.loads((scratch / "work" / variant / lens / "reduction.json").read_text())
            spec = spec_from_record(red)
            key = f"{lens}/{variant}"
            try:
                stars4a, sel = select_4a(spec, sci, header, flts, out / "gaia" / "ir", out / "work" / "ir")
                library[key] = {"star_reference": sel.get("reference"), "n_selected": sel.get("n_selected"),
                                "reason": sel.get("reason")}
                _p, routea, diag = epsf_mod.build_epsf(sci, stars4a, spec.psf_shape, spec.psf_full_shape)
                library[key]["routeA_fwhm_pix"] = diag.get("fwhm_pix")
                pix[f"{key}/routeA"] = st.pixels_per_fwhm(routea, scale, IR_NATIVE)
                run(st.kernel_psf(routea), "library_routeA")
            except Exception as err:  # noqa: BLE001
                library.setdefault(key, {})["routeA_error"] = f"{type(err).__name__}: {err}"
            if variant == "default":
                # Library native route: frame ePSF per exposure (exposure side only).
                try:
                    psfs, frec, _models = sv.frame_models(flts, radec, spec, adapter)
                    library[key]["frame_epsf"] = frec
                    if psfs:
                        run(st.kernel_psf(lens_k), "library_frame_epsf_native", native=st.per_image_psf(psfs))
                except Exception as err:  # noqa: BLE001
                    library[key]["frame_epsf_error"] = f"{type(err).__name__}: {err}"
            log("f160w", lens, variant, f"{time.time() - t0:.1f}s")
    # Pool as the project did: rows of stars with median exposure S/N > 100.
    summary, common = {}, {}
    for subset, keep in (("point_sources", lambda r: r["star"] in POINT_SOURCES), ("all", lambda r: True)):
        for psf in sorted({r["psf"] for r in rows}):
            for variant in VARIANTS:
                for kind in ("exposure", "drizzle"):
                    sel = [r for r in rows if r["psf"] == psf and r["variant"] == variant and r["kind"] == kind
                           and r.get("snr_exp") is not None and r["snr_exp"] > 100 and keep(r)]
                    if sel and not (kind == "exposure" and variant != "default"):
                        summary[f"{subset}/{psf}/{variant if kind == 'drizzle' else 'exposures'}"] = pooled(sel)
                # Library headline: the same rows, stars on both sides only,
                # each star's exposures (this run's) aggregated first.
                sel = [r for r in rows if r["psf"] == psf and r["variant"] == variant
                       and r.get("snr_exp") is not None and r["snr_exp"] > 100 and keep(r)]
                if any(r["kind"] == "drizzle" for r in sel) and any(r["kind"] == "exposure" for r in sel):
                    common[f"{subset}/{psf}/{variant}"] = st.aliasing_common_summary(
                        sel, key=lambda r: (r["lens"], r["star"]))
    return {"rows": rows, "summary": summary, "common": common, "library": library, "notes": notes,
            "pixels_per_fwhm": pix}


# ---------------------------------------------------------------------------
# F814W


def f814w(args, out):
    from astropy.io import fits
    from astropy.wcs import WCS

    from autoreduce import instruments
    from autoreduce import pipeline as P
    from autoreduce.psf import epsf as epsf_mod
    from autoreduce.validation import star_tests as st
    from autoreduce.validation import star_validation as sv

    sys.path.insert(0, str(F814W / "scripts"))
    import stdpbf_focus as PB  # noqa: E402
    import stdpsf_drizzled as SD  # noqa: E402

    tables = F814W / "results/tables/psf_routes"
    adapter = instruments.get("acs_wfc")
    result = {}
    for lens in args.lenses:
        t0 = time.time()
        sci_path, header = SD.science_mosaic(lens)
        sci = fits.getdata(sci_path).astype(float)
        wht = fits.getdata(str(sci_path).replace("_sci.fits", "_wht.fits")).astype(float)
        red = json.loads((SD.SCRATCH / "work" / SD.SCIENCE_VARIANT / lens / "reduction.json").read_text())
        spec = spec_from_record(red)
        ctx = SimpleNamespace(spec=spec, record={"drizzle": red["drizzle"]})
        noise = P._noise_astrodrizzle(ctx, sci, wht, float(header.get("EXPTIME")), header)
        mosaic = sv.mosaic_image(sci, noise, header)
        wcs = WCS(header)
        flcs = sorted(glob.glob(str(SD.CACHE / lens / "mastDownload/HST/*/*_flc.fits")))
        focus = json.loads((F814W / "dataset/reduced/psf_stdpbf" / lens / "focus.json").read_text())["per_exposure"]
        per_exp = {}
        for flc in flcs:
            name = Path(flc).name
            b = focus[name]["blend"]
            m = PB.blend_models(b["a"], b["b"], b["w"])
            root = name.split("_")[0]
            for ext in (1, 2):
                per_exp[f"{root}_{ext}"] = st.model_psf(m[ext])
        native = st.per_image_psf(per_exp)
        t7_mos = sorted(glob.glob(str(SD.SCRATCH / "work/psf_stdpsf" / lens / "pbf_t7/work/*_sci.fits")))
        pbf_t7 = st.psf_mosaic_psf(np.nan_to_num(fits.getdata(t7_mos[0]).astype(float)), local_half=12)
        pbf_lens = fits.getdata(F814W / "dataset/reduced/psf_stdpbf" / lens / "psf_full.fits").astype(float)
        images = lambda: st.iter_exposure_images(flcs, ok_bits=F814W_GOOD_BITS)  # noqa: E731
        lr = {"pixels_per_fwhm_stdpbf_lens": st.pixels_per_fwhm(pbf_lens, 0.05, 0.05)}

        # Project star list (old selection code path; matches T6's held-out stars exactly).
        radec_old, _a, b_old = PB.select_stars(lens)
        xy_old = np.array(wcs.world_to_pixel_values(radec_old[:, 0], radec_old[:, 1])).T
        t7_ids = [r["star"] for r in json.loads((tables / f"t7_{lens}.json").read_text())]
        scales = dict(native_scale=adapter.native_scale, mosaic_scale=spec.final_scale)
        res = st.native_vs_drizzled_ratio(images(), mosaic, radec_old, native, pbf_t7,
                                          peak_range=T7_PEAK_RANGE, star_ids=[str(i) for i in range(len(radec_old))],
                                          **scales)
        lr["t7_project_list"] = res["summary"]
        lr["t7_project_list_ids_match"] = sorted(int(r["star"]) for r in res["rows"] if "ratio" in r) == sorted(t7_ids)
        lr["t7_rows"] = res["rows"]
        # T6's own scored held-out stars (exact; on 1430 today's find_stars
        # returns 2 more stars than the project's run, shifting the split).
        t6 = json.loads((tables / f"{lens}.json").read_text())
        xy_b = np.array([[r["x"], r["y"]] for r in t6["stars_B"]])
        res = st.heldout_chi2(mosaic, xy_b, lambda idx: st.kernel_psf(pbf_lens),
                              split=(np.array([], int), np.arange(len(xy_b))))
        lr["t6_project_list"] = res["summary"]
        proj = np.array([r["stdpbf_lens"]["chi2_red"] for r in t6["stars_B"]])
        mine = np.array([r["chi2_nu"] for r in res["rows"]])
        if len(mine) == len(proj):
            lr["t6_per_star_median_rel_diff"] = float(np.median(mine / proj - 1))
        split = (np.array([], int), np.asarray(b_old))
        res = st.heldout_chi2(mosaic, xy_old, lambda idx: st.kernel_psf(pbf_lens), split=split)
        lr["t6_project_reselected"] = res["summary"]
        log("f814w", lens, "project list done", f"{time.time() - t0:.1f}s")

        # 4a's star list.
        stars4a, sel = select_4a(spec, sci, header, flcs, out / "gaia" / "acs", out / "work" / "acs")
        xy4 = np.column_stack([np.asarray(stars4a["xcentroid"], float), np.asarray(stars4a["ycentroid"], float)])
        radec4 = np.array(wcs.pixel_to_world_values(xy4[:, 0], xy4[:, 1])).T
        lr["star_selection_4a"] = {k: sel.get(k) for k in ("reference", "reason", "n_gaia", "n_selected",
                                                           "n_gaia_selected", "n_candidates")}
        res = st.heldout_chi2(mosaic, xy4, lambda idx: st.kernel_psf(pbf_lens))
        lr["t6_4a_list"] = res["summary"]
        # T7 with 4a's list: only stars the project's pbf_t7 drizzle covers.
        covered = [i for i in range(len(xy4))
                   if np.hypot(*(xy_old[t7_ids] - xy4[i]).T).min() < 1.0] if t7_ids else []
        res = st.native_vs_drizzled_ratio(images(), mosaic, radec4[covered], native, pbf_t7,
                                          peak_range=T7_PEAK_RANGE, **scales)
        lr["t7_4a_list"] = {**res["summary"], "n_4a_stars": len(xy4), "n_covered_by_project_psf_mosaic": len(covered)}
        log("f814w", lens, "4a list done", f"{time.time() - t0:.1f}s")

        # Library routes: the pipeline's validate stage itself (route A kernel
        # from 4a's stars; frame ePSF natives; route A rebuilt per half).
        t1 = time.time()
        _p, routea, _d = epsf_mod.build_epsf(sci, stars4a, spec.psf_shape, spec.psf_full_shape)
        t_build = time.time() - t1
        block = sv.run_star_tests(sci=sci, header=header, noise=noise, psf_full=routea, stars=stars4a,
                                  star_image=sci, exposures=flcs, spec=spec, adapter=adapter,
                                  out_dir=out / "validation" / lens,
                                  drizzle_record=red["drizzle"], star_selection=sel,
                                  validate_exposures=True)
        lr["library_validate_block"] = {k: (v if k != "aliasing" else {"summary": v.get("summary")})
                                        for k, v in block.items()
                                        if k not in ("stars_used",)}
        lr["library_validate_block"]["heldout_chi2"] = {"summary": block.get("heldout_chi2", {}).get("summary"),
                                                        **({"skipped": block["heldout_chi2"]["skipped"]}
                                                           if "skipped" in block.get("heldout_chi2", {}) else {})}
        lr["library_validate_block"]["native_vs_drizzled"] = {
            "summary": block.get("native_vs_drizzled", {}).get("summary"),
            **({"skipped": block["native_vs_drizzled"]["skipped"]}
               if "skipped" in block.get("native_vs_drizzled", {}) else {})}
        lr["routeA_build_s"] = round(t_build, 1)
        log("f814w", lens, "library validate", block.get("timing_s"))
        result[lens] = lr
    return result


# ---------------------------------------------------------------------------
# Report


def _f(v, pct=False, nd=2):
    if v is None:
        return "-"
    return f"{100 * v:.{nd}f}%" if pct else f"{v:.{nd}f}"


def report(res):
    lines = ["# Star tests control (PyAutoReduce#108, wave 4b)", ""]
    if "f160w" in res:
        s = res["f160w"]["summary"]
        lines += ["## F160W aliasing (core RMS / peak, medians over rows with exposure S/N > 100)", ""]
        proj = {"exposures": 0.0082, "default": (0.0398, 0.0414), "scale080": (0.0365, 0.0381),
                "scale100pf1": (0.0355, 0.0400), "scale130pf1": (0.0370, 0.0500)}
        lines += ["| image | project (lens / at_star) | library code, STDPSF lens | library code, STDPSF at_star | "
                  "library route A kernel | n stars |", "|---|---|---|---|---|---|"]
        e = s.get("point_sources/stdpsf_lens/exposures", {})
        lines.append(f"| exposures (STDPSF) | {_f(proj['exposures'], True)} | {_f(e.get('core_rms_frac'), True)} | | | "
                     f"{e.get('n_stars', '-')} |")
        fe = s.get("point_sources/library_frame_epsf_native/exposures", {})
        if fe:
            lines.append(f"| exposures (library frame ePSF) | | | | {_f(fe.get('core_rms_frac'), True)} | {fe.get('n_stars')} |")
        for v in VARIANTS:
            a = s.get(f"point_sources/stdpsf_lens/{v}", {})
            b = s.get(f"point_sources/stdpsf_at_star/{v}", {})
            c = s.get(f"point_sources/library_routeA/{v}", {})
            p = proj[v]
            lines.append(f"| {v} {VARIANTS[v][0]}\" | {_f(p[0], True)} / {_f(p[1], True)} | "
                         f"{_f(a.get('core_rms_frac'), True)} | {_f(b.get('core_rms_frac'), True)} | "
                         f"{_f(c.get('core_rms_frac'), True)} ({c.get('n_stars', '-')}) | {a.get('n_stars', '-')} |")
        cm = res["f160w"].get("common", {})
        lines += ["", "Library headline, common stars (stars fitted on both sides, each star's exposures "
                  "aggregated first; core RMS / peak, exposures / drizzle / drizzle-over-exposures, n common):", "",
                  "| drizzle | point sources, STDPSF lens | point sources, STDPSF at_star | all 9, STDPSF lens |",
                  "|---|---|---|---|"]

        def _c(c):
            if not c:
                return "-"
            return (f"{_f(c['exposures']['core_rms_frac'], True)} / {_f(c['drizzle']['core_rms_frac'], True)} / "
                    f"{_f(c['core_rms_ratio_drizzle_over_exposures'])} ({c['n_common']})")

        for v in VARIANTS:
            lines.append(f"| {v} {VARIANTS[v][0]}\" | {_c(cm.get(f'point_sources/stdpsf_lens/{v}'))} | "
                         f"{_c(cm.get(f'point_sources/stdpsf_at_star/{v}'))} | {_c(cm.get(f'all/stdpsf_lens/{v}'))} |")
        lines += ["", "All 9 project stars (project star_summary.csv: exposures 1.82%, drizzles 7.2-10.9%):", "",
                  "| image | library code, STDPSF lens | chi2_nu (fit region) | core chi2 / pixel |",
                  "|---|---|---|---|"]
        for k in ["all/stdpsf_lens/exposures"] + [f"all/stdpsf_lens/{v}" for v in VARIANTS]:
            a = s.get(k, {})
            lines.append(f"| {k.split('/')[-1]} | {_f(a.get('core_rms_frac'), True)} | {_f(a.get('chi2_nu'), nd=1)} "
                         f"| {_f(a.get('core_chi2_per_pixel'), nd=1)} |")
        lines += ["", "Library route-A star selection on each drizzle:", "",
                  "| lens/variant | reference | n selected | route A |", "|---|---|---|---|"]
        for k, v in res["f160w"]["library"].items():
            lines.append(f"| {k} | {v.get('star_reference')} | {v.get('n_selected')} | "
                         f"{v.get('routeA_error', 'built')} |")
        lines.append("")
    if "f814w" in res:
        lines += ["## F814W", "",
                  "| lens | T7 ratio project | T7 lib code, project list | T7 lib code, 4a list (n) | "
                  "T7 library routes (n) | T6 chi2 bright half project | T6 lib code, project list | "
                  "T6 lib code, 4a list | T6 library route A held out |",
                  "|---|---|---|---|---|---|---|---|---|"]
        p7 = {"slacs0946+1006": 0.677, "slacs1430+4105": 0.640, "slacs0252+0039": 0.670}
        p6 = {"slacs0946+1006": 5.02, "slacs1430+4105": 13.61, "slacs0252+0039": 8.12}
        for lens, r in res["f814w"].items():
            lib = r["library_validate_block"]
            nv = (lib.get("native_vs_drizzled") or {}).get("summary") or {}
            ho = (lib.get("heldout_chi2") or {}).get("summary") or {}
            lines.append(
                f"| {lens} | {p7[lens]:.3f} | {_f(r['t7_project_list']['median_ratio_drizzled_over_native'], nd=3)} "
                f"({r['t7_project_list']['n_stars']}) | "
                f"{_f(r['t7_4a_list']['median_ratio_drizzled_over_native'], nd=3)} ({r['t7_4a_list']['n_stars']}) | "
                f"{_f(nv.get('median_ratio_drizzled_over_native'), nd=3)} ({nv.get('n_stars', '-')}) | "
                f"{p6[lens]:.2f} | {_f(r['t6_project_list']['chi2_nu_bright_half']['median'])} "
                f"({_f(r.get('t6_per_star_median_rel_diff'), True, 1)} per star) | "
                f"{_f(r['t6_4a_list']['chi2_nu_bright_half']['median'])} | "
                f"{_f((ho.get('chi2_nu_bright_half') or {}).get('median'))} |")
        lines += ["", "Library headline: matched-aperture ratio (one angular aperture on both grids, pixel-area "
                  "normalised; n) and the T7 equal-scale label; library validate aliasing on common stars "
                  "(drizzle / exposure core RMS, n common) against pooled:", "",
                  "| lens | matched, project list, same PSF | T7 equal-scale label, project list | "
                  "matched, 4a list | matched, library routes | library aliasing common (n) | "
                  "library aliasing pooled |", "|---|---|---|---|---|---|---|"]
        for lens, r in res["f814w"].items():
            lib = r["library_validate_block"]
            nv = (lib.get("native_vs_drizzled") or {}).get("summary") or {}
            al = (lib.get("aliasing") or {}).get("summary") or {}
            com, poo = al.get("common") or {}, al.get("pooled") or {}
            t7 = r["t7_project_list"]
            lines.append(
                f"| {lens} | {_f(t7.get('ratio_matched'), nd=3)} ({t7.get('n_stars_matched', '-')}) | "
                f"{_f(t7.get('ratio_t7_equal_scale'), nd=3)} | "
                f"{_f(r['t7_4a_list'].get('ratio_matched'), nd=3)} ({r['t7_4a_list'].get('n_stars_matched', '-')}) | "
                f"{_f(nv.get('ratio_matched'), nd=3)} ({nv.get('n_stars_matched', '-')}) | "
                f"{_f(com.get('core_rms_ratio_drizzle_over_exposures'))} ({com.get('n_common', com.get('skipped', '-'))}) | "
                f"{_f(poo.get('core_rms_ratio_drizzle_over_exposures'))} |")
        lines += ["", "Library validate stage timing (s) per lens:", ""]
        for lens, r in res["f814w"].items():
            lines.append(f"- {lens}: {r['library_validate_block'].get('timing_s')}; route A build "
                         f"{r['routeA_build_s']} s; 4a selection {r['star_selection_4a']}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--part", nargs="+", default=["f160w", "f814w"])
    ap.add_argument("--lenses", nargs="+", default=LENSES)
    ap.add_argument("--f160w-project", type=Path, default=None,
                    help=f"F160W science project root (else ${PROJECT_ENV['f160w']})")
    ap.add_argument("--f814w-project", type=Path, default=None,
                    help=f"F814W science project root (else ${PROJECT_ENV['f814w']})")
    args = ap.parse_args()
    global F160W, F814W
    for part in args.part:
        given = getattr(args, f"{part}_project") or os.environ.get(PROJECT_ENV[part])
        if not given:
            ap.error(f"--part {part} needs the {part.upper()} science project: pass "
                     f"--{part}-project <dir> or set ${PROJECT_ENV[part]} (the data is not public)")
        root = Path(given).expanduser()
        if not (root / "scripts").is_dir():
            ap.error(f"{root} does not look like the {part.upper()} project (no scripts/ directory)")
        if part == "f160w":
            F160W = root
        else:
            F814W = root
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "control.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    if "f160w" in args.part:
        res["f160w"] = f160w(args, args.out)
        path.write_text(json.dumps(res, indent=1, default=str))
    if "f814w" in args.part:
        res["f814w"] = f814w(args, args.out)
        path.write_text(json.dumps(res, indent=1, default=str))
    (args.out / "control.md").write_text(report(res))
    print(report(res))


if __name__ == "__main__":
    main()
