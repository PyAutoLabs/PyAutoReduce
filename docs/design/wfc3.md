# WFC3 (UVIS + IR) — per-stage deltas vs the ACS/WFC design

Phase 2. `hst_acs_pipeline.md` remains the stage-by-stage spec; this page
records only what WFC3 changes. Everything below lives in the two adapters
(`instruments/wfc3_uvis.py`, `instruments/wfc3_ir.py`) — no stage module
mentions a detector.

## WFC3/UVIS — the ACS-like path

| Stage | Delta vs ACS |
|-------|--------------|
| acquire | `_flc` (CTE-corrected) as ACS; references key **`iref`**, CRDS subpath `references/hst/wfc3` |
| align / drizzle / noise / psf / package | unchanged — same recipes, same dials |
| scale | native **0.0396″/pix**; adapter recommends output at native scale |
| saturation | ~63 ke- full well (star selection peak cut) |

**Validation anchor:** the published [Bayer et al.
(arXiv:1803.05952)](https://arxiv.org/abs/1803.05952) F390W reduction of
SDSS J0252+0039 — output 0.0396″/pix, **pixfrac 1.0**, noise recipe
σ = √(N/W + σ²_sky) with σ_sky ≈ 0.002 e-/s. Our integration script
(`scripts/reduce_j0252_wfc3.py --channel uvis`) reduces the same data with those dials and
checks: output units e-/s, empirical σ_sky in that regime, noise-map
consistency, WHT uniformity. (Note their correlated-noise treatment is
blank-sky *realizations*, not the scalar R — with pixfrac 1.0 at native
scale, R = 1.5; comparisons account for whether R is applied.)

## WFC3/IR — the genuinely different path

| Stage | Delta vs ACS |
|-------|--------------|
| acquire | **`_flt`** — no CTE correction exists for the IR channel; `iref` references |
| drizzle | up-the-ramp fitting in `calwf3` already rejects most CRs per read; `driz_cr` still runs on multi-exposure stacks for the residue (defaults-first) — documented, revisit if IR integrations show over-flagging |
| scale | native **0.128″/pix** under-samples the PSF; adapter recommends **0.065″/pix** for dithered data (half-native, in the 0.06–0.08 deep-field range). The dial stays user-facing; the fine-grid Casertano branch (s < p) then applies, so R is materially larger — reported per run as always |
| units | `_flt` IR data are already e-/s (count rates); `final_units='cps'` unchanged |
| saturation | ~78 ke- effective full well |
| psf | same tiers; STScI focus-diverse ePSF grids exist for IR when tier 2 lands |

### Alignment and cosmic rays on F160W (PyAutoReduce#137)

Two things blur a drizzled F160W star that are not the resampling itself.

- **Alignment.** The archive's WCS solutions leave these exposures 0.12 to
  0.19 native px from their mean, so the alignment trigger fires. The check is
  independent of the shifts: star positions fitted with the STScI library PSF
  scatter between exposures by 0.120 px before and 0.020 px after (26 stars).
- **Stack rejection.** `driz_cr` clips the undersampled cores of bright stars.
  `cr_method="none"` (WFC3/IR only, and its default since 2026-12-16)
  switches it off and relies on calwf3's up-the-ramp rejection.

Core residual of drizzled point sources against the library PSF, the same
stars before and after (three SLACS fields, median):

| Grid | Archive WCS, `driz_cr` | Refined, `cr_method="none"` | Stars improved |
|---|---|---|---|
| 0.065", pixfrac 0.8 | 4.6% of peak | 3.6% | 15 of 15 |
| 0.13", pixfrac 1.0 | 3.6% | 2.3% | 15 of 16 |

On the exposures themselves it is about 0.8%, so the rest is the resampling.

Switching the rejection off has a cost: one to three small artefacts per 18"
cutout that `driz_cr` would have removed (8 to 16 sigma, 5.6" or more from the
lens on these fields). `driz_cr` in turn clipped a quarter of the peak of a
bright star 8" from slacs1430+4105. Neither touches the lens cores here.
`cr_method="driz_cr"` brings the stack rejection back.

### Exposure-level product on F160W (PyAutoReduce#138)

`frame_products=True` writes each exposure as a fitting-ready cutout: data in
e-/s with its measured sky removed, the ERR noise map, the DQ mask, the library
PSF at native and 4x sampling, and the frame's Jacobian and roll. DQ bits 512
(IR blobs) and 16 (hot pixels) do not mask a pixel, as in the drizzle.

It reproduces the exposure set of the `reduce_hst_f160w` project on all 12
SLACS exposures: data to 4e-6 e-/s after the sky difference (the library's sky
is 0.4 to 1.3% lower), the noise exactly, the 4x PSF to 3e-5 of its peak.

Scored on the exposures with the library PSF at each star, 18 stars in the
three fields (peak S/N above 100) have a median core residual of 0.73% of peak;
14 are at 1.22% or below. The two worst are at 3.5% (slacs0252+0039) and 4.6%
(slacs0946+1006, a G = 18.9 star whose central pixel reads low; cause not
known). A source counts as a star when it is compact in F814W or, without a
usable F814W image, when Gaia sees it move. The numbers come from
`autoreduce_workspace/scripts/hst_wfc3_ir/exposure_stars.py`. The PSF shipped
with the frame is the one at the lens, not at the stars; on ten of them it gives
1.3%.

## DQ bits — the blob bit, and why the IR table has three rows (issue #65)

Until this landed, no bits keyword was emitted anywhere in the pipeline, so
every reduction inherited drizzlepac's package default `final_bits = "0"`
(`drizzlepac/pars/astrodrizzle.cfg:101`) — **no** DQ bit treated as good, and
every flagged pixel rejected. That is far more aggressive than STScI's own
practice, and on the IR channel it has a specific, structural consequence.

**Blobs (DQ 512).** IR-channel blobs are detector-fixed features — shadows
cast by particulate contamination on the channel-select mechanism mirror —
which `calwf3` *flags* but does not remove. They are fixed in detector
coordinates, so a dither pattern of a few pixels moves them barely at all: the
same detector pixels are flagged in every exposure of the visit. Reject them
and the mosaic gets a structured **zero-coverage hole** rather than the
speckle that a large dither would produce. An HST program 14653 dataset
(F160W, 5 exposures, 2–6 px dithers) failed packaging on exactly this — a
single 123-px hole at r = 5.3″, DQ 512 at the same detector pixels in all
five exposures — while a trusted external reduction of the same data has
none.
STScI's own MDRIZTAB passes the blob bit, so under standard practice that hole
could not have occurred.

The adapter now carries STScI's rows, read from the shipped reference file:

| Reference file | `numimages` | `driz_sep_bits` | `final_bits` |
|---|---|---|---|
| `wfc3/3562021pi_mdz.fits` | 1 | 65535 | 65535 |
| " | 2 | 65535 | **528** |
| " | ≥4 | 528 | 528 |

`528 = 512 + 16` — blob plus hot. Two things about this table are load-bearing:

- **The two columns differ at N = 2–3.** The separate (median-building)
  drizzle still keeps every bit while the final drizzle is already at 528, so
  the adapter stores rows of `(min_exposures, driz_sep_bits, final_bits)`
  rather than one bits value per exposure count. UVIS and ACS/WFC keep the two
  columns equal at every N, but the IR channel does not, and a single-value
  design would silently misreport one of them.
- **Single-exposure data uses 65535 — every bit good.** With one exposure
  there is nothing to fill a masked pixel with, so the standard recipe keeps
  flagged pixels rather than punching holes. Any fix here has to be N-aware; a
  flat constant would be wrong in both directions.

Rows follow MDRIZTAB's own semantics: the applicable row is the last one whose
`numimages` does not exceed the actual exposure count.

**Not `mdriztab=True`.** Enabling MDRIZTAB wholesale would import the entire
parameter set — `final_scale`, `final_pixfrac`, `final_kernel`, `final_rot` —
and silently revert the deliberate, justified lensing deviations in
`hst_acs_pipeline.md` stage 3 (0.05″/pix, pixfrac 0.8, north-up). The bits
columns are mirrored onto the adapters instead, and our explicit kwargs stand.

## Coverage audit vs `ajshajib/hst-lens` (the checklist, not the architecture)

Their three notebooks (Download / IR / UVIS) cover: archive download,
per-channel calibrated products, AstroDrizzle combination, and cutouts. Ours
adds what they lack: instrument adapters (theirs is notebook-per-channel),
provenance (`reduction.json`), an explicit noise-map recipe with correlated-
noise handling, tiered PSF construction with diagnostics, cache/eviction, and
loud-failure contracts. Nothing in their steps is absent from our stage graph.

## Integration finding — IR pixfrac/coverage (2026-07-08, not reproduced)

> **Does not reproduce (2026-12-17).** On main at 3494ade the same target,
> J0252+0039 F160W at 0.065″/pix with pixfrac 0.8, has **0** zero-weight pixels
> in the cutout. That holds for 215 and 281 pixel cutouts, with `driz_cr` on
> or off, and (215 pixels) with `final_bits=0`. The weight map's RMS over its
> median is 0.12–0.14, inside the 0.2 limit. The cause of the July result was
> not found. This dataset therefore no longer supports the rule of thumb below
> that few-dither IR data need pixfrac 1.0. Check the zero-weight count and the
> WHT-uniformity diagnostic of each run instead. The original text is kept as
> the record.

Reducing the J0252+0039 F160W snapshot (program 11202) at the recommended
0.065″/pix with the phase-1 default pixfrac 0.8 left **230 zero-weight
speckle pixels inside the cutout** — the few-dither + fine-grid (s ≈ 0.51 <
p) regime — and the finite-noise packaging guard refused to ship the dataset,
exactly as designed. pixfrac 1.0 closes coverage at the cost of a larger
correlated-noise factor (reported per run, as always). Rule of thumb recorded
here: **on the IR channel, few-dither data at sub-native output scales needs
pixfrac → 1.0 (or a coarser scale dial)**; the WHT-uniformity diagnostic and
the finite-noise guard enforce the trade-off loudly rather than letting a
holey dataset through.

## Open items

- IR integration target: discovered via MAST at run time; if no suitable
  IR lens dataset is reachable, the leg parks as a batched question.
- Tier-2 PSF for IR (focus-diverse ePSF grids) — with the roadmap's tier-2
  work, not phase 2.
