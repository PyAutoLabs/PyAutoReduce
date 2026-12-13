# HST mosaic PSF default: the STScI library PSF

- **Decision:** `psf_backend="stdpsf"` is the default mosaic PSF for HST: ACS/WFC, WFC3/IR and WFC3/UVIS.
  Route A (`psf_backend="epsf"`, the ePSF built from the field's own stars) stays available as an explicit choice.
  JWST and Keck keep their defaults.
- **Date:** 2026-12-13
- **Ruled by:** Jammy2211 (human), on the data-reduction phase 6a witness
- **Issue:** [PyAutoReduce#117](https://github.com/PyAutoLabs/PyAutoReduce/issues/117)

This is a decision about a default setting, not a maturity row. It sets no bar verdicts; those stay in
`autoreduce/maturity.yaml` and the row pages next to this one.

## What the default does

`TargetSpec.psf_backend` is `None` unless set. A reduction resolves it from the instrument's `default_psf_backend`
and records the result in `reduction.json`: `target.psf_backend` holds the route, and `psf_backend_source` says
`"adapter"` (the default) or `"user"` (set on the spec). The route itself is in `autoreduce/psf/stdpsf.py`:

- it evaluates the STScI HST1PASS library PSF at the target on every chip of every exposure;
- on ACS/WFC it uses the focus-diverse STDPBF and fits the focus per exposure on the build half of the stars;
- it draws the PSF into blank copies of the exposures and drizzles them with the science run's keywords;
- it cuts the PSF centred on the mosaic pixel nearest the target.

The library file is downloaded once from STScI into `<cache>/stdpsf_lib`, or read from `AUTOREDUCE_STDPSF_DIR`.
With `AUTOREDUCE_OFFLINE=1` and no copy the reduction stops and says how to get the file, or to choose
`psf_backend="epsf"`.

## Evidence

The phase 6a witness ran each lens through `reduce_target` on the reduce_hst_f160w and reduce_hst_f814w project
data (three SLACS lenses, 0946+1006, 1430+4105, 0252+0039), at the project dials, with `validate_exposures=True`.
Each lens ran with the library PSF (6a) and with route A.

**F160W (WFC3/IR).** The 6a kernel is the project's `stdpsf_drizzled.py` kernel, identical to float32 precision
(largest difference 4e-8 of the peak; same pixel, same centroid offset). The project's numbers therefore carry
over unchanged: exposure core RMS 0.82% and drizzled FWHM 0.175-0.184".

| lens | drizzled FWHM, 6a / route A / project | exposure core RMS, 6a (stars) |
|---|---|---|
| 0946+1006 | 0.175" / 0.191" / 0.175" | 6.4% (1 star) |
| 1430+4105 | 0.177" / 0.200" / 0.177" | 0.84% (4) |
| 0252+0039 | 0.184" / 0.203" / 0.184" | 0.78% (2) |

Route A could not run the held-out test on 1430 and 0252. The split gave build halves of 9 (of 17 selected
stars, 1430) and 8 (of 16, 0252), and on both only 7 build stars survived the ePSF cutout and quality cuts, fewer
than the 8 the ePSF needs.

**F814W (ACS/WFC, focus fitted per exposure).** Reduced chi-squared, median over the bright half of the held-out
stars:

| lens | T6's held-out stars on the project mosaic: 6a / project STDPBF | pipeline run: 6a / route A |
|---|---|---|
| 0946+1006 | 5.22 / 5.05 | 1.40 / 2.62 |
| 1430+4105 | 14.01 / 14.07 | 5.50 / 8.90 |
| 0252+0039 | 7.97 / 8.14 | 2.65 / 4.47 |

The project published 5.02 / 13.61 / 8.12. The phase-4 control reproduced those as 5.05 / 14.07 / 8.14 and showed
that the remaining offset comes from the noise map. 6a is 3% worse on 0946, where it fitted the focus on different
stars, and better on the other two. On the exposures the library PSF leaves 0.6-1.2% core RMS; route A's frame ePSF
leaves 25-40%.

Full tables: `Science/scratch/data_reduction_p6a_witness/p6a_witness.md` (with `witness.json`).

## Caveats

- **Gaia was unavailable** (HTTP 503) during the witness, so both routes used the anchored-locus star list rather
  than Gaia stars. The focus fit and the held-out scores depend on that list.
- **WFC3/UVIS is the default by ruling, not by evidence.** No UVIS data were in the witness.
- **The real download was not exercised end to end.** The witness read the project's copies of the library files.
  The STScI URLs were checked to resolve, and the download path is unit-tested with a fake downloader.

## Follow-up

Rerun the witness with Gaia available and on a WFC3/UVIS target, including one reduction that downloads the library
file from STScI, and record the result here.
