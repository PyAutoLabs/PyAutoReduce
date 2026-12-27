# HST/ACS reduction pipeline — design

Phase-1 design for reducing HST ACS/WFC imaging of strong lenses into
modeling-ready datasets. The governing principle, applied at every stage:
**run the instrument's default pipeline; deviate only where a lensing
calculation requires it, and document every deviation here.**

The quality bar is the SLACS reduction ([Bolton et al. 2008, SLACS
V](https://arxiv.org/abs/0805.1931)): ACS/WFC F814W exposures drizzled to a
0.05″/pix mosaic — the reductions behind the existing modeling datasets
(e.g. the 54-lens subhalo-scan sample). The weak-lensing-grade reference for
ACS reduction craft is the COSMOS pipeline ([Koekemoer et al.
2007](https://arxiv.org/abs/astro-ph/0703095)).

## Output contract

Per target, the pipeline emits the `al.Imaging.from_fits` product set:

| File | Shape (default) | Content |
|------|-----------------|---------|
| `data.fits` | 281×281 (≈14″ at 0.05″/pix) | drizzled science cutout, WCS intact |
| `noise_map.fits` | matches `data.fits` | per-pixel RMS (background + Poisson), background term calibrated to the measured blank-sky noise at the drizzle-correlation scale (stage 4) |
| `psf.fits` | 21×21, odd | compact PSF kernel for convolution |
| `psf_full.fits` | 61×61, odd | extended PSF (wings) for point-source work |
| `reduction.json` | — | provenance: program/visit/exposure IDs, filter, zero-point, exposure time, pixel scale, drizzle parameters, PSF method + diagnostics, software versions |

The existing SLACS modeling cutouts have **stripped FITS headers** — no WCS,
units or exposure metadata survive. `reduction.json` + intact cutout headers
restore that provenance permanently.

## Stage 0 — target specification

A reduction is declared, not scripted: a small per-target YAML (or a table row
for samples) giving target name, RA/Dec, instrument/filter, proposal ID(s) if
known, cutout size, and any per-target overrides. The pipeline is a pure
function of this spec plus the archive — re-running it reproduces the dataset
bit-for-bit (modulo upstream calibration reference-file updates, which
`reduction.json` records).

## Stage 1 — acquire (astroquery.mast)

**Default behaviour.** Query MAST by coordinates (`astroquery.mast.Observations`),
filter to the requested instrument/filter, and download the calibrated,
CTE-corrected exposures (`_flc.fits`) plus association tables (`_asn.fits`).
No re-calibration with `calacs` — MAST's on-the-fly reprocessing keeps
exposures current with the best reference files.

**Disk-space strategy** (a first-class requirement, not an optimization):

- **Per-target transient cache.** SLACS-like targets are single pointings —
  ~4 exposures ≈ 0.7 GB, needed only while the target reduces. The cache
  directory has a configurable size cap; exposures are evicted
  (oldest-completed-target first) once their products are written. A manifest
  (`cache_manifest.json`) records what was downloaded from where, so eviction
  never loses reproducibility — a re-run re-fetches deterministically.
- **Survey-mosaic targets.** For lenses inside large programs (COSMOS etc.),
  don't download tiles: use the MAST **HAPCut** cutout service
  (`astroquery.mast.Hapcut`) to fetch spatial cutouts of Hubble Advanced
  Products directly. This path skips stages 2–3 (the HAP mosaic is already
  drizzled) and enters at stage 4 with the HAP weight maps — a documented
  trade-off, since HAP drizzle parameters are not ours.
- Whole-sample runs stream: acquire → reduce → package → evict, one target at
  a time, so peak disk usage is one target's exposures regardless of sample
  size.
- **Reference files are acquisition too** (spike finding): AstroDrizzle's IVM
  weighting resolves ACS calibration files through ``jref$``, so the acquire
  stage syncs CRDS best references for the exposures
  (``crds.bestrefs --sync-references=1 --update-bestrefs``) into the cache and
  exports ``CRDS_PATH``/``jref``. The sync runs on every run — CRDS revises
  reference files independently of the exposure cache, so a cached rerun
  re-syncs too (cheap when nothing is stale; #63). ``sync_references=False``
  is the explicit offline opt-out, valid only over a previously-synced cache.
  Reference files are shared across targets and are the one cache component
  *not* evicted per target.

**Query hygiene** (spike finding): a plain coordinate query also matches HAP
skycell products, whose member lists re-reference the same exposures many
times over (31 products deduping to 7 files for slacs0008-0004) and pull in
neighbouring-pointing exposures. The acquire stage filters to direct
calibration-level-2 observations and groups by proposal/visit before
downloading; HAP products are used only on the explicit HAPCut path.
Keeping the direct family over the HAP visit-level `_flc` copies of the same
exposures is measured, not assumed: the direct WCS registers a visit's
exposures to < 0.1 px where the HAP single-visit WCS is off by up to 0.3 px
(parity appendix, 2026-12-06).

## Stage 2 — align

**Default behaviour.** Trust the a-priori WCS solutions MAST now attaches to
exposures (aligned to Gaia where possible). Within a single visit, relative
alignment is normally already adequate for drizzling.

**Deviation trigger, not default.** The pipeline measures how far each
exposure's WCS sits from the exposures' mean, from the compact sources they
share (`align/source_match.py`), and records it under `align` in
`reduction.json`. Within `TargetSpec.alignment_tolerance_pix` (0.1 native px)
the exposures are used as delivered. Above it, each WCS is shifted by its
measured offset, on copies in the work directory; the cache is not changed
(`align/diagnostics.py`, PyAutoReduce#137). The correction is a shift only:
TweakReg is not used, because a WFC3/IR field offers too few sources (28 to 64
per pair on the SLACS fields) to constrain more. If any exposure cannot be
measured, none is shifted. The three SLACS F814W visits sit 0.03 to 0.07 px
from their means and are not refined; the F160W visits sit 0.12 to 0.19 px
from theirs and are. Absolute
astrometry only needs to be good enough for the WCS in the cutout header —
lens modeling works in relative arcseconds.

## Stage 3 — drizzle (drizzlepac.AstroDrizzle)

**Default behaviour.** AstroDrizzle with the STScI-recommended flow: sky
matching (`skymethod='globalmin+match'`), cosmic-ray rejection (`driz_cr`,
median-combine baseline), final drizzle of all exposures onto one grid.
If the match step fails, drizzlepac quietly falls back to `globalmin`. The
drizzle stage checks the log for that and stops with `SkyMatchFallbackError`
(`autoreduce/drizzle/sky_check.py`, PyAutoReduce#127). It records the method
actually used under `drizzle.sky` in `reduction.json`.
drizzlepac also replaces a flat field it cannot open with a constant 1, which
would leave the flat out of the weight and noise maps. Every AstroDrizzle run
checks for that too and stops with `MissingFlatFieldError` (PyAutoReduce#132).

**Lensing deviations (each justified):**

| Parameter | Value | Why we deviate |
|-----------|-------|----------------|
| `final_scale` | 0.05″/pix (ACS/WFC; unset = the instrument adapter's `recommended_final_scale`, recorded in `reduction.json` as `final_scale_source`) | SLACS convention; matches every existing modeling dataset and the source-plane resolution regime lens models are calibrated in |
| `final_rot` | 0 (north-up) | uniform orientation across samples simplifies masks, position angles, and cross-dataset comparison |
| `final_wht_type` | `IVM` | inverse-variance weights are what stage 4's noise map needs |
| `final_pixfrac` | **user-facing dial**, default 0.8 | the literature genuinely disagrees — SLACS V used no drizzle at all (bilinear rectification, see below), SLACS IX MultiDrizzled with an unstated pixfrac, Bayer et al. used pixfrac 1.0, SLACS's WFPC2 additions 0.6 — so pixfrac (with `final_kernel`) is first-class configuration, not a buried default. Smaller pixfrac *reduces* correlated noise (R at s=1: 1.50 @ p=1.0, 1.364 @ p=0.8, 1.25 @ p=0.6) at the cost of coverage uniformity; the pipeline reports the STScI weight-uniformity diagnostic (WHT RMS/median over the cutout, ≲0.2 required; spike measured 0.066 at p=0.8 for 7 exposures) and the resulting R with every reduction, so the choice is auditable per dataset |
| `final_kernel` | user-facing with `final_pixfrac`, default `square` | SLACS IX used `gaussian`; parity study decides whether matching it matters for the noise/PSF products |
| `final_ra`, `final_dec` | unset (**user-facing**, both or neither) | puts a chosen sky position, e.g. the lens light, on the centre pixel of the drizzled grid. The pipeline then also sets `final_outnx` / `final_outny`: an odd size that still holds every exposure. AstroDrizzle's two keywords alone leave the position a pixel or so off the centre and slide the grid off the exposures. The mosaic grows with the position's distance from the middle of the exposures. `reduction.json` records the centre, and the offset measured through the output WCS, as `drizzle.grid_centre`. The gain is small: on slacs1430 it moved the central chi-squared from 1.54 to 1.33 and no mass parameter. `data.fits` is still cut around `ra` / `dec` |
| `final_units` | `cps` (e-/s) | counts/s + `EXPTIME` in provenance keeps the Poisson term computable while matching how the existing datasets are modeled — confirmed against SLACS parity |

Undrizzled artifacts (`_single_sci`, masks) stay in the transient cache; only
the mosaic + weight map proceed.

**DQ bits — which flagged pixels count as good (issue #65).** Not a deviation:
this is the pipeline *returning* to STScI practice. No bits keyword was
emitted anywhere until this landed, so every reduction inherited drizzlepac's
package default `final_bits = "0"` (`drizzlepac/pars/astrodrizzle.cfg:101`),
which treats **no** DQ bit as good and rejects every flagged pixel — including
the hot, warm and saturated pixels that `calacs`/`calwf3` have already
corrected. The adapters now mirror STScI's MDRIZTAB reference files, keyed on
exposure count:

| Detector | Reference file | `numimages` | `driz_sep_bits` | `final_bits` |
|---|---|---|---|---|
| ACS/WFC | `acs/37g1550cj_mdz.fits` | 1 | 65535 | 65535 |
| ACS/WFC | " | ≥2 | 336 | **336** |
| WFC3/UVIS | `wfc3/2ck18260i_mdz.fits` | 1 | 65535 | 65535 |
| WFC3/UVIS | " | ≥2 | 336 | **336** |

`336 = 16 + 64 + 256` — hot, warm, saturated. `TargetSpec.final_bits` /
`driz_sep_bits` override the table at every N; both the value and its source
(`adapter_mdriztab` / `target_spec` / `unset`) are recorded in
`reduction.json`, so existing datasets stay re-derivable as the tables move.

*Why it matters for lensing.* Rejecting hot (16) and warm (64) pixels on top
of the genuine bad columns (4, 128) removes pixels that are partly
**column-organised** on an aged ACS CCD — trap columns and CTE trails — so the
IVM weight along those columns is *reduced* rather than zeroed. Noise then
rises by `sqrt(N/(N-1))` per lost exposure: ×1.41 at N=2, ×1.22 at N=3, ×1.15
at N=4, ×1.08 at N=7. Few-exposure targets stripe visibly and many-exposure
ones do not, which is exactly the pattern reported on the F814W SLACS-gold
noise maps (2026-08-04) and absent from the legacy SLACS reductions. The
single-exposure row is an independent part of that story: SLACS SNAP data is
the N=1 regime, where the standard recipe keeps every flagged pixel.

**Not `mdriztab=True`.** MDRIZTAB carries the whole parameter set —
`final_scale`, `final_pixfrac`, `final_kernel`, `final_rot` — so enabling it
would silently revert the deviations in the table above. Only the bits columns
are mirrored; our explicit kwargs stand.

**Control test — run 2026-12-03 (PyAutoReduce#91).** slacs0946+1006 was
re-drizzled at bits 336, at bits 0 and with `cr_method="deepcr"`. Measured
on the weight cutout rotated so detector columns run horizontally (line
medians over the central 160 px, not the banded science-region lines the
diagnostic below uses), the worst line reads 0.807, 0.801 and 0.803, on the
same lines each time: **the stripes do not move with `final_bits`**. On the
cached FLC j9op14ohq chip 2, DQ bit 128 (bad column) flags 19 columns over
more than half their length, while bits 16, 64 and 256 (the 336 set) flag no
full column. A depth of about 0.8 matches one exposure of four losing a
column, smoothed by pixfrac 0.8. By the rule this paragraph set, the cause is
elsewhere than the bits default: the genuine bad columns, at four
exposures. Bits 336 itself changed 4% of pixels by more than 10% in weight,
scattered rather than striped. Whether that keeps 336 or reverts to 0 is
open on #91; the measurement is in the reduce_hst_f814w project
(`results/tables/t3_bits.json`, `t3_stripes.json`).

**Cosmic-ray rejection — `TargetSpec.cr_method` (issue #61).** The default
on the CCDs stays the STScI flow above (WFC3/IR uses none, see `wfc3.md`): `driz_cr` against the blotted-median stack. On
steep gradients (deflector cores, PSF stars) that median reference reads
systematically low — sub-pixel dither shifts smear the peak — so driz_cr can
flag genuine core flux as cosmic rays; #61 measured ~37% deflector-core flux
loss on SLACS ACS/WFC F814W at the pipeline thresholds, worse with looser
ones. `cr_method="deepcr"` is the documented per-frame alternative: deepCR
masks — the per-frame CR machinery frame products already use; #61's reporter
used L.A.Cosmic (van Dokkum 2001, per-frame Laplacian), and deepCR is the
same no-median-reference class without adding a dependency — are written into
each exposure's DQ as the AstroDrizzle CR bit (4096), followed by a plain
weighted-mean drizzle (`median=blot=driz_cr=False`) with **`resetbits=0`**.
That last keyword is load-bearing: AstroDrizzle's default `resetbits=4096`
clears exactly the DQ bit the masks were written into, silently producing an
unmasked mosaic that can score flawlessly against itself (#61's trap, pinned
by unit test). **The default flip is deliberately human-gated on SLACS
validation** with two comparison arms: the per-frame route vs a *tuned*
driz_cr (raising `driz_cr_scale`/`driz_cr_snr` per STScI guidance — published
reprocessing used 1.5/1.2 against the pipeline default 1.2/0.7). Until that
lands, `driz_cr` remains the default and the dial is opt-in.

**The SLACS-V caveat (literature finding):** [Bolton et al.
2008](https://arxiv.org/abs/0805.1931) did **not** drizzle the F814W snapshot
data — "the 'drizzle' re-sampling algorithm … is not well suited to
single-exposure Snapshot data". Their ACSPROC recipe rectifies frames onto the
0.05″ grid by **bilinear interpolation**, masks cosmic rays with **L.A.
Cosmic** (van Dokkum 2001), stacks dithered sets with a further CR-rejection
step, and rectifies a **Tiny Tim** PSF with identical sampling (a clean
precedent for our drizzled-PSF invariant). Consequences: (1) the
single-exposure path needs a non-drizzle branch (rectify + L.A. Cosmic, or
single-image drizzle with `driz_cr` off — decide in phase 1); (2) legacy
parity interpretation depends on which recipe produced a given legacy dataset
(multi-exposure targets like slacs0008-0004 are SLACS-IX-style MultiDrizzle;
true one-exposure snapshots are ACSPROC bilinear, where the noise correlation
structure differs from any drizzle R).

**Open question for the parity study:** whether the existing SLACS
`data.fits` are in e-/s or e-; the study measures this from the data/noise
relation rather than assuming.

## Stage 4 — noise map

The single most lensing-specific stage. Drizzle does not emit an RMS map;
the strong-lensing literature does ([Bayer et al.,
arXiv:1803.05952](https://arxiv.org/abs/1803.05952), §3.1, on exactly this
SLACS-style data):

```
sigma_i = sqrt( N_i / W_i + sigma_sky^2 )        # per pixel i
```

- **Background term** `sigma_sky = 1/sqrt(W_i)` from the IVM weight map —
  read noise, dark current and sky in one term, per STScI weight-map
  semantics.
- **Poisson term** `N_i / W_i` with `N_i` the source photo-electrons in pixel
  i (counts/s × effective exposure time from the weight/exposure maps).
  Negative-fluctuation pixels floor the Poisson term at zero rather than
  producing NaNs — and the pipeline **crashes loudly** on NaN/zero weights
  inside the cutout rather than silently patching them.
- **Correlated noise: calibrated, not assumed** (`TargetSpec.noise_calibration`,
  2026-12). Drizzling correlates neighbouring pixels, so the per-pixel scatter
  understates the noise a lens-model chi^2 sees. The level that matters is the
  uncorrelated-equivalent noise at the drizzle-correlation scale, measured
  directly as `sigma_5`: the standard deviation of 5 x 5 block sums / 5 on
  blank sky. The default (`"empirical"`) ships

  ```
  sigma_i = sqrt( k^2 / W_i + max(N_i - S, 0) / t_exp )
  ```

  with `k` = `sigma_5` / RMS of `1/sqrt(W)`, pooled over blank-sky blocks of
  the full mosaic (sources masked, a 6″ circle on the target excluded,
  near-uniform full-depth weight only; `measure_background_scale` in
  `autoreduce/noise/rms.py`). `k` scales the background term only. `S` is the
  residual sky pedestal AstroDrizzle's `globalmin+match` leaves, the median of
  the same blank-sky pixels: sky photons are not source photons, and their
  noise is already in `1/W`. Without `S` the blank-sky map sat 1.0 to 3.1%
  above the background term on the three SLACS mosaics; with it, 0.5 to 0.7%
  (`"ivm"` subtracts `S` too; `reduction.json` records it as
  `noise.source_sky_level`; the data are not changed). Fewer than
  200 clean 20 x 20 px blocks raises; `"ivm"` (k = 1) is the explicit opt-out.
  `"ivm_times_r"` is the pre-2026-12 recipe, `R x sqrt(N/t + 1/W)` with R the
  Casertano et al. (2000) factor, kept so existing datasets stay
  re-derivable. **On real ACS/WFC F814W mosaics the R x IVM maps were about
  23% high**: `1/sqrt(W)` already sits 1.21 to 1.27 x the pixel RMS, so R
  double counts most of the correlation (parity appendix, 2026-12-03).
  `reduction.json` `noise` records the mode, `k`, the blank-sky statistics,
  the Casertano R as a reference and an autocorrelation cross-check.

**Validation.** The shipped map's blank-sky level must equal `sigma_5` (the
calibration does this by construction; the project check re-measures it);
noise power at 10 and 20 px is recorded, not calibrated to; the data/noise
relation in bright unsaturated pixels must show the Poisson slope.

## Stage 5 — PSF

Tiered strategy, informed by weak-lensing and AGN/quasar practice. The
non-negotiable invariant, whatever the tier: **the delivered PSF is the
drizzled PSF** — same kernel, pixfrac, scale and orientation as the science
mosaic. Never pair a native-frame PSF with a drizzled image.

- **Tier 1 — empirical ePSF from field stars** (`psf_backend="epsf"`, route A;
  the default before 2026-12-13, now an explicit choice on HST, where the
  Tier 2 library PSF below is the default): Anderson & King-style effective-PSF
  construction via `photutils.EPSFBuilder` on star cutouts from the final
  mosaic. Star selection: unsaturated, uncrowded, DQ-clean point sources;
  the count and fit residuals go into `reduction.json`.
- **Tier 1b — super-sampled ePSF via STARRED** (optional, higher-fidelity
  alternative to Tier 1 for demanding quasar/AGN or weak-lensing-grade work):
  [STARRED](https://arxiv.org/abs/2402.08725) (Michalewicz, Millon et al.,
  COSMOGRAIL) reconstructs the PSF from the **same field stars Tier 1 selects**,
  as an analytic Moffat core plus a starlet-ℓ1-regularized super-sampled
  residual grid (Nyquist-sampled). It is standalone and science-target-agnostic
  — stars in, PSF out — so it is a *reduction-stage* back-end, not a target
  reconstruction. Two constraints keep it optional and isolated: STARRED is
  **GPL-3.0-or-later** (PyAuto\* are permissive), so it ships only as the
  optional extra `pyautoreduce[starred]`, imported lazily; and it depends on
  JAX, so it runs in `prototypes/`/integration only (unit tests stay
  numpy/astropy). The open technical problem is drizzle-consistency: STARRED's
  super-sampled PSF must be brought onto the mosaic grid (rebin, or the
  `psf/frame_combine.py` drop-convolve + WCS-Jacobian route) to honour the
  drizzled-PSF invariant. (PyAutoReduce#35; drizzle-consistency settled by the
  #35 ground-truth test — route-a rebin + centroid-preserving delivery.)
  **Validated on real stars** (#37, `scripts/reduce_omegacen_wfc3.py`): on an
  Omega Cen WFC3/UVIS F606W field, STARRED's ePSF concentration (0.54) matches
  the empirical star-stack (0.58) far better than the photutils Tier-1 ePSF
  (0.39, under-concentrated and neighbour-contaminated in the crowded field),
  and it is robust where photutils' extended-kernel build fails.
  **Regime of applicability** (#39, JWST M92 NIRCam, `scripts/reduce_m92_jwst.py`):
  STARRED is a *conditional* upgrade, not universal. It wins on well-sampled data
  (WFC3/UVIS F606W; JWST LW F277W, where it matches the empirical PSF while the
  photutils build collapses on few blended stars) and is the more robust
  estimator across crowding. But on **undersampled NIRCam SW** (F150W at
  0.03"/pix, PSF ~1.7 px) it **broadens** — excess starlet-channel wings,
  under-concentrated — and the photutils ePSF wins there (consistent with the
  #35 adversarial undersampling result). Prefer STARRED for well-sampled and
  crowded/few-star fields; keep photutils (or Tier 2) for undersampled SW.
- **Star-pass decoupling — `TargetSpec.psf_star_pass` (issue #62):** Tier-1/1b
  star finding *and* stamp extraction draw from the least-CR-rejected drizzle
  pass, decoupled from the shipped science mosaic: driz_cr's blotted-median
  rejection holes star cores before DAOStarFinder sees them (#62 measured
  344→599 usable stars, +74%, rebuilding from a no-CR pass, rescuing 4
  lens/filter pairs from the model-PSF fallback). `"auto"` (default) never
  adds a drizzle — the science mosaic is used and the choice + reason
  recorded (it is genuinely the least-rejected pass on the single-exposure
  branch and the per-frame `cr_method="deepcr"` route); `"no_cr"` is the
  explicit opt-in that drizzles a second, CR-flag-ignoring star pass
  (`final_bits | 4096`; `resetbits=0` so the science pass's DQ flags survive
  for frame products) onto the same grid — same kernel/pixfrac/scale/rot, so
  the drizzled-PSF invariant holds; `"science"` pins star finding to the
  shipped mosaic. The `reduction.json` `psf` block records
  `star_source_pass` in every case, so the coupling cannot silently regress.
- **Tier 2 — TinyTim + focus model** (fallback; SLACS elliptical snapshot
  fields are typically star-poor): model PSFs raytraced per exposure with
  TinyTim, focus ("breathing") estimated by matching whatever stars exist,
  per the COSMOS weak-lensing method ([Rhodes et al.
  2007](https://arxiv.org/abs/astro-ph/0702140) — focus recoverable to
  <1 μm rms from few stars). Per-exposure model PSFs are then **drizzled
  through the same AstroDrizzle footprint** as the science frames, which
  handles the drizzled-PSF invariant exactly. TinyTim's maintenance status is
  a risk; STScI's newer focus-diverse ePSF libraries for ACS are evaluated in
  the spike as a possible replacement.
  **Shipped instead of TinyTim (PyAutoReduce#117):** `psf_backend="stdpsf"`
  (`autoreduce/psf/stdpsf.py`) evaluates the STScI HST1PASS library PSF
  (STDPSF; ACS/WFC the focus-diverse STDPBF, focus fitted per exposure on the
  build half of the route-A stars) at the target on every chip, renders it
  into blank exposure copies and drizzles them with the science keywords
  (CR steps off), pixel-centred at the target. Library files are cached once
  (`AUTOREDUCE_STDPSF_DIR` or `<cache>/stdpsf_lib`); offline without a copy is
  a hard stop. **It is the HST default mosaic PSF** (ruled 2026-12-13,
  `docs/maturity/psf_default_hst.md`): `TargetSpec.psf_backend=None` resolves
  to the adapter's `default_psf_backend` ("stdpsf" for ACS/WFC, WFC3/IR,
  WFC3/UVIS; "epsf" elsewhere), recorded as `psf_backend_source`. Tier 1
  (`"epsf"`) is an explicit choice on HST.
- **Not a reduction tier — target-based PSF reconstruction (modelling-stage).**
  Reconstructing the PSF from the *science point sources themselves* — the
  lensed quasar/AGN images, e.g. [PSFr](https://github.com/sibirrer/psfr)
  (Birrer's iterative reconstruction) or STARRED's two-channel deconvolution of
  the target — is deliberately **out of reduction scope**: it entangles the PSF
  with the lensed arc/host and belongs to the modelling stage (consistent with
  `keck_ao.md` Tier C). PyAutoReduce ships the inputs (point-source cutouts + a
  drizzle-consistent PSF) and stops. Note the earlier design here mislabelled
  STARRED as this "point source constrains the PSF" tier; STARRED's
  *PSF-reconstruction* mode in fact uses **field stars** and is Tier 1b above —
  the two STARRED modes fall on opposite sides of this reduction/modelling
  boundary.

- **Alternative construction — `TargetSpec.psf_from_frames` (issue #21):**
  the delivered mosaic-grid PSF built by *combining the per-frame tier-1
  ePSFs* instead of measuring stars on the resampled mosaic: each frame's
  native ePSF is convolved with the drizzle drop (`final_pixfrac` box, exact
  fractional-width Fourier convolution), resampled onto the mosaic grid via
  the local frame→mosaic WCS Jacobian at the target position, and
  exposure-time-weighted averaged (`psf/frame_combine.py`). Honours the
  drizzled-PSF invariant by construction — it is the drizzle geometry
  applied to the PSF — while sidestepping mosaic resampling artifacts and
  star scarcity (every frame's full star field contributes). Approximation
  recorded in diagnostics: local-affine geometry + drop convolution;
  sub-pixel output-sampling phases not modelled. Loud when no frame yields
  a tier-1 ePSF — never silently falls back to the mosaic-star ePSF.

Products: `psf.fits` 21×21 for fit convolution; `psf_full.fits` 61×61
capturing wings (diffraction spikes matter for quasar work later). Both odd,
centered, unit-normalized; construction method + diagnostics recorded.

## Stage 6 — package

Cut out `data.fits` and `noise_map.fits` around the target (default 281×281;
configurable), centred on the RA / Dec given (see "Centring" below),
**preserving the cutout WCS and units in the headers** —
deviation from the legacy datasets' stripped headers, deliberately. Write the
PSFs and `reduction.json`. Optionally emit the auxiliary modeling-prep files
(`info.json` skeleton) but leave scientific annotations (positions, extra
galaxies) to the modeling workflow — reduction ends at the dataset.

**Coverage guards, and the gap between them (issue #65 leg 2).** Two guards
run over the packaged cutout, and until leg 2 both answered only the
*total*-loss question:

- `noise.rms.mask_isolated_bad_pixels` masks isolated dead/rejected pixels and
  fails loudly on structured clusters, on more than 0.5% of the cutout, or on
  any bad pixel within `protect_radius_arcsec` (1.5″) of the target — but it
  tests `~isfinite(noise) | noise <= 0`, so a pixel whose coverage is merely
  *reduced* is never even a candidate.
- `drizzle.diagnostics.weight_uniformity` is a global RMS/median over the
  cutout against a 0.2 limit; the slacs0008 spike measured 0.066, and a
  handful of degraded columns cannot shift it.

Between them sits the ACS/WFC stripe class: finite, positive, but materially
reduced IVM weight along a line through the deflector core. It passes both —
including the 1.5″ protection whose whole purpose is to guarantee the lens
itself is clean. `drizzle.diagnostics.check_local_weight_deficit` closes that
gap: inside the same 1.5″ radius it reports the science-region median weight
and the worst line median, each as a fraction of the cutout median, and
records them in `reduction.json` beside `weight_uniformity_cutout`. Lines run
along image rows, image columns and, for ACS/WFC, every input frame's
detector-column angle on the cutout grid (`detector_column_angles`, from the
frame and cutout WCSs). The angle matters: on the north-up (`final_rot=0`)
grid a detector column runs at the frame's roll, and a row/column median
averages a stripe through the lens away. slacs1430+4105 read 0.99 on rows and
columns and 0.79 at its 40.6° detector angle (#91). The angle of the worst
line is recorded with the verdict (`min_line_angle_deg`).

The limit (0.9) is **calibrated on three SLACS lenses, and the verdict is
recorded, never raised**. Losing one exposure of N leaves weight (N-1)/N, so
0.9 detects a single lost exposure for any N ≤ 9, the regime where the
`sqrt(N/(N-1))` noise inflation is visible. On the default F814W reductions
(four exposures, pixfrac 0.8) the worst detector-angle line reads 0.79 for
slacs1430+4105 and 0.78 for slacs0946+1006 (stripes through the lens) and 1.00
for slacs0252+0039 (stripe outside the 1.5″ region). The limit sits well clear
of both groups. Three lenses calibrate a threshold, not a guard that refuses
data, so it stays a record.

## Validation — SLACS parity study

End-to-end on 2–3 SLACS lenses (e.g. `slacs0008-0004` plus one well-behaved
and one awkward system):

1. Reduce from MAST with this pipeline.
2. Compare against `/mnt/c/Users/Jammy/Workspace/Science/dataset/slacs/<lens>/`:
   data ratio map (photometric parity + units answer), noise ratio map
   (weight semantics + correlated-noise answer), PSF FWHM/ellipticity
   comparison.
3. Bar 2 ("works in PyAutoLens"), measured downstream: fit both
   reductions with the standard PyAutoLens SLaM-style model; the inferred lens parameters (Einstein
   radius, slope proxies) must agree within statistical errors —
   *the reduction is correct when the science is invariant under it.*
   PyAutoReduce never imports PyAutoLens (PyAutoReduce#102), so this fit
   runs outside the library: the parity script is
   `scripts/imaging/data_preparation/reduce_parity/slacs1430_parity_fit.py`
   in autolens_workspace_test. Steps 1-2 stay in this library.
4. Discrepancies are documented in this file's parity appendix (to be added),
   never silently absorbed.

## Parity appendix — spike results (slacs0008-0004, 2026-07-08)

> **Superseded as the acceptance baseline** by "Parity appendix — re-baseline on
> deduplicated inputs (2026-12-06)" below: every row here was measured on
> mosaics that drizzled each exposure twice. Kept as the record of what was
> concluded at the time.

First end-to-end run (`prototypes/slacs_f814w_spike.py`): 7 FLC exposures
(program 10886, EXPTIME 3132s total) → CRDS sync → AstroDrizzle (0.05″/pix,
north-up, IVM, pixfrac 0.8, square kernel, cps) → noise map → 281×281 cutout,
compared against the legacy modeling dataset:

| Quantity | Result | Reading |
|----------|--------|---------|
| registration | integer offset (0, 2) px | legacy cutout centre differs by 0.1″; integer roll only — sub-pixel registration needed for tighter photometry |
| data ratio (bright px, n=1223) | median **0.934** | **units confirmed e-/s** (a legacy-in-electrons mismatch would read ~3132); ~7% global flux deficit to chase (exposure-set and sky-subtraction differences are the suspects — the spike stacked neighbouring-pointing exposures the legacy reduction almost certainly excluded) |
| noise ratio (R *not* applied) | median **0.678** [0.597, 0.714] | our uncorrected noise is ~32% below legacy |
| noise ratio × R (R = 1.364) | **0.924** ≈ data ratio | **legacy noise maps are consistent with the correlated-noise correction being applied** — after applying R, data and noise carry the same ~7% global scale offset, i.e. the noise *recipe* matches |

Conclusions adopted into the design: `final_units='cps'` stands. (The
reading that "legacy applies R, so stage 4 should" is withdrawn: see the
2026-12-03 section below.) The production
pipeline (proposal-filtered exposures, sub-pixel registration) lands at data
ratio 0.941 / noise ratio 0.925 — the ~6% global flux scale vs the legacy
dataset is **accepted as a documented difference** (decision 2026-07-08):
the legacy reduction's exact provenance (kernel, photometric era,
FLT-vs-FLC calibration) is unrecoverable, both ratios carry the same scale so
the *relative* products are self-consistent, and lens-model inferences are
scale-invariant in the relevant regime. A PyAutoMind research prompt tracks
chasing it (gaussian-kernel re-drizzle + calibration-era check) if it ever
matters.
Also confirmed: tier-1 ePSF is plausible for this field (236 point-like
>10σ detections mosaic-wide, pre-selection), and CRDS reference-file sync +
HAP-skycell query filtering belong to the acquire stage (see above).

**Addendum 2026-07-09 (post HAP-dedupe + usability screen)** — the numbers
above were measured on mosaics that drizzled every exposure **twice** (the
HAP visit-level duplicate-ingestion bug found by the frame-products
validation; a failed 0-second exposure was also being ingested). Doubled IVM
weights suppress the computed noise by √2, which propagates through every
noise row above. Re-measured on the corrected 3-exposure mosaic:
data ratio **0.959** (the flux deficit shrinks to ~4%), noise ratio
**1.309** (previous 0.925 × √2). That legacy noise sits close to our
uncorrected IVM noise is confirmed below; the reading drawn from it here
("our R x IVM maps are chi²-faithful, ~30% above legacy by design") is
withdrawn: both it and the spike's "legacy applies R" compared map to map
and never measured the noise itself on blank sky.

## Parity appendix — noise level measured on real mosaics (2026-12-03)

Science project `reduce_hst_f814w` (Session 1, PyAutoReduce 442813e):
slacs0946+1006, slacs1430+4105, slacs0252+0039, program 10886, four ~525 s
FLC exposures each (ACS-WFC-DITHER-BOX), pixfrac 0.8, 0.05″, R = 1.364.
Blank sky of the full mosaic in 20 x 20 px blocks (sources masked, > 6″ from
the lens, uniform weight; about 20,000 blocks per lens). `sigma_n` = std of
n x n block sums / n.

| Ratio to blank-sky pixel RMS | 0946 | 1430 | 0252 |
|---|---|---|---|
| `1/sqrt(W)` | 1.24 | 1.21 | 1.27 |
| `sigma_5` | 1.39 | 1.39 | 1.37 |
| `sigma_10` | 1.46 | 1.47 | 1.45 |
| `sigma_20` (40 px blocks) | 1.55 | 1.60 | 1.56 |
| shipped R x IVM map | 1.72 | 1.72 | 1.74 |
| legacy map / legacy pixel RMS | 1.45 | 1.44 | 1.49 |

Reading:

- R describes the drizzle correlation: `sigma_5` / RMS = 1.37 to 1.39 against
  R = 1.364.
- `1/sqrt(W)` is not the pixel scatter (1.21 to 1.27 x it), so R x IVM double
  counts most of the correlation: **the shipped maps were about 23% above
  `sigma_5`**, and every chi² from them about 1.5 x too small. Plain IVM is
  about 11% below `sigma_5`.
- The rise past 5 px (1.45 at 10 px, 1.55 to 1.60 at 20 px) is background
  structure (faint sources, sky, flat-field residuals), which a per-pixel noise
  map should not absorb. It is recorded in `reduction.json`, not calibrated to.
- Legacy noise / R-free IVM noise in a registered 0.5″ to 3″ annulus = 1.03
  to 1.05 (sky-subtracted data agree to 0.993 to 1.004). The calibrated
  (`"empirical"`) maps sit a few per cent above legacy.

Decision (James, 2026-12-03): calibrate the weight-map noise to the measured
`sigma_5` and record the scale (stage 4, `noise_calibration="empirical"`).
Validation on the three lenses with the shipped estimator:

| | 0946 | 1430 | 0252 |
|---|---|---|---|
| k | 1.134 | 1.167 | 1.099 |
| clean 20 x 20 blocks | 28354 | 27609 | 29382 |
| background term `k/sqrt(W)` / `sigma_5` | 0.990 | 0.990 | 0.990 |
| full map / `sigma_5` | 1.003 | 1.021 | 1.000 |
| `"ivm_times_r"` map / `sigma_5` | 1.23 | 1.23 | 1.27 |
| calibrated / legacy noise, 0.5″ to 3″ annulus | 1.053 | 1.036 | 1.024 |
| autocorrelation R, 5 x 5 triangle weights / (`sigma_5` / std) | 1.002 | 1.003 | 1.004 |
| autocorrelation R, flat sum within 3 px / (`sigma_5` / RMS) | 1.074 | 1.071 | 1.071 |

The full map sits up to 2% above `sigma_5` on blank sky because the mosaics keep a residual
sky pedestal (blank-sky median 0.002 to 0.009 e-/s) that the source Poisson term counts as
source flux; that is a sky-subtraction question, not a calibration one. The flat-sum
autocorrelation reads 7% high because it weights the low plateau at 2 to 4 px (background
structure, rho about 0.01 per lag) fully; the like-for-like triangle-weighted sum agrees with
`sigma_5`. `"ivm_times_r"` reproduces the pre-2026-12 noise maps bit for bit, and `data.fits` is
identical across the three modes.

Not covered: the JWST path (`noise_map_from_error` still applies R x ERR;
the same question applies, nothing measured), Keck, WFC3 (shares the
AstroDrizzle path and so the empirical default; not yet measured on real
WFC3 data), single-exposure datasets, multi-visit stacks.

## Parity appendix — re-baseline on deduplicated inputs (2026-12-06)

The acceptance-era numbers above (spike, issue #2 production run, 2026-07-09
addendum) were measured on slacs0008-0004 mosaics that drizzled each exposure
twice. This section replaces them as the acceptance baseline. Source: the
`reduce_hst_f814w` science project (Session 1, 2026-12-03, PyAutoReduce
442813e and the `"empirical"` noise mode of 52fe0f6). Each of the three lenses
was reduced from MAST on the deduplicated acquire stage: 4 unique direct-family
FLC exposures each, no `hst_*` HAP copies in `acquire.exposures`, nothing
dropped by the usability screen. The legacy comparison (T4) registers the
legacy cutout to the new frame (rot90, sub-pixel shift, central 101 x 101
correlation >= 0.9995) before taking ratios.

**Re-baselined parity table** (new / legacy):

| | 0946 | 1430 | 0252 | duplicated-input baseline (0008) |
|---|---|---|---|---|
| exposures (unique) | 4 | 4 | 4 | 3, each drizzled twice |
| data, bright px median, 0.5″ to 3″, sky-subtracted | 1.000 | 1.001 | 1.001 | 0.941 duplicated; 0.959 on the 07-09 deduplicated re-run (no sky subtraction) |
| data, r < 3″ aperture, sky-subtracted | 1.002 | 1.002 | 1.004 | |
| data, r < 3″ aperture, no sky subtraction | 1.036 | 1.039 | 1.025 | |
| data, r < 0.5″ aperture, no sky subtraction | 1.002 | 1.005 | 1.004 | |
| noise, `"ivm_times_r"` (R = 1.364) | 1.325 | 1.329 | 1.305 | 0.925 (0.925 x √2 = 1.309 on the 07-09 re-run) |
| noise, R-free IVM | 0.971 | 0.974 | 0.957 | 0.678 (spike, duplicated) |
| noise, `"empirical"` (shipped default) | 1.053 | 1.036 | 1.024 | |
| data (new - legacy) / legacy noise, std in the 0.5″ to 3″ annulus | 0.48 | 0.48 | 0.48 | |

Noise rows are medians over the 0.5″ to 3″ annulus. Reading:

- **Photometry closes on these three lenses.** Once each image's own sky is
  subtracted, the data agree to within 0.4% in the tabulated apertures (the
  r < 0.25″ core of 0946 differs by 0.7%). The slacs0008 deficit does not
  reproduce here, but it is not explained either: duplication changes the
  weights, not the e-/s flux, and the 07-09 deduplicated slacs0008 re-run still
  read 0.959. slacs0008 was not re-reduced for this section. The no-sky-subtraction aperture
  excess (2.5% to 3.9% at 3″, under 0.5% in the core) is the additive sky
  pedestal the new mosaics keep (+0.004 to +0.017 e-/s against legacy +0.002
  to +0.008). That is a sky-subtraction difference, not a flux scale.
- **The 2026-07-08 "documented ~6% global flux scale" no longer describes the
  pipeline**: on the three re-baselined lenses there is no scale difference.
  The residual slacs0008 deficit (4% after dedupe) stays an open, per-target
  question; re-reduce slacs0008 on `main` if it ever matters.
- `(new - legacy) / sigma_legacy` scatters at 0.48 sigma in the annulus
  (consistent with two reductions of the same photons that differ by
  resampling and CR rejection, not by independent noise).

**Legacy-noise stance (settled).** The legacy SLACS noise maps are R-free.
They sit at 1.03 to 1.05 x our uncorrected IVM noise (0.96 to 0.97 the other
way round), not at R x IVM. The spike-era reading ("legacy applies R") came
from √2-suppressed maps and is withdrawn. The 2026-07-09 follow-up reading
("our R x IVM maps are chi²-faithful, about 30% above legacy by design") is
also withdrawn: the 2026-12-03 blank-sky measurement shows R x IVM double
counts the drizzle correlation and sits about 23% above `sigma_5`.

- **Accepted product:** `noise_calibration="empirical"` (decision 2026-12-03),
  which measures `sigma_5` on blank sky and lands 2% to 5% above legacy. It is
  not 30% above legacy, so lens-model error bars from new reductions are
  close to (slightly wider than) legacy fits, not 30% narrower.
- **R-free compatibility mode:** already exposed as `noise_calibration="ivm"`
  (k = 1), which reproduces legacy-level noise within 3% to 5%. No new mode is
  needed. `"ivm_times_r"` stays only so pre-2026-12 datasets remain
  re-derivable.
- **Not settled here (by design):** whether the science changes. That is the
  RAL wave 1 comparison in `reduce_hst_f814w` (`@empirical`, `@ivm_r`,
  `@legacy_reseed` on these three lenses, submitted 2026-12-04). Its verdict
  goes in this appendix when it lands.

**Datasets needing regeneration.** Inventory of every `reduction.json` on the
laptop (`Science/`, `Code/PyAutoLabs/{reduce,scratch}`, task worktrees) on
2026-12-06, plus the issue history for products that no longer exist:

| Product | Written | Inputs | Noise | Action |
|---|---|---|---|---|
| slacs0008-0004 spike and issue #2 production mosaics | 2026-07-08 | 3 exposures, each drizzled twice (plus a failed 0 s exposure in the spike) | R x IVM on √2-low weights | none on disk, none used for modelling; re-reduce on `main` if slacs0008 is needed |
| slacs1430+4105, issue #17 | 2026-07-09 | 4 exposures, HAP family kept by a manual dedupe | R x IVM | none on disk; its model-parity leg (checkpointed fits, never finished, checkpoints gone) is superseded by RAL wave 1, which fits 1430 on the current reduction |
| J0252+0039 F390W WFC3/UVIS, issue #4 | 2026-07-08 | pre-fix acquire | R x IVM | regenerated 2026-12-04 (`autoreduce_workspace/output/j0252+0039_f390w`: 8 unique direct exposures, `"empirical"`) |
| `Science/dataset/PJ011646/{PJ011646_stdpsf_baseline, PJ011646_starred}` (WFC3/IR F160W) | 2026-07-13, 2026-07-14 | 5 unique direct FLT exposures (post-fix, no duplicates) | R x IVM with **R = 2.39** | **regenerate with `"empirical"`**: the stdpsf baseline is the modelling input of `complete/PJ011646_final`, whose noise is likely well above the measured level (WFC3/IR k not yet measured); its posteriors and subhalo evidences should be re-checked on a regenerated map before reuse |
| `reduce_hst_f814w` `default`, `deepcr`, `bits0`, `noise_ivm_r` variants | 2026-12-03 | 4 unique direct exposures | R x IVM | keep: deliberate controls in the validation project (`@ivm_r` is a wave 1 arm) |
| `reduce_hst_f814w` `noise_empirical`, `noise_ivm` variants | 2026-12-03 | 4 unique direct exposures | `"empirical"`, `"ivm"` | current |

Exposure caches: the two live caches (`scratch/reduce_hst_f814w/cache`,
`autoreduce_workspace/cache`) hold direct-family files only; neither
`cache_manifest.json` lists an `hst_*` product. The July cache under
`PyAutoReduce/scripts/` no longer exists, so no cached target still carries
duplicates.

**Direct vs HAP exposure family (settled: keep direct).** The acquire stage
keeps the direct calibration family (`<ipppssoot>_flc.fits`) and drops the HAP
visit-level copies (`hst_<prop>_<visit>_..._flc.fits`), as PR #18 chose. The
slacs1430 bug prompt proposed the opposite. Measured with
`prototypes/hap_vs_direct_wcs.py` on the 12 exposures of the three lenses (HAP
copies downloaded 2026-12-06). The script centroids on the direct-family
pixels only, so the two families differ in the comparison only through their
WCS. Compact sources (23 to 44 per lens, > 30 sigma, target
chip) were detected on the first exposure, carried through each family's WCS
into the other three and re-centroided there. The offsets below are the
largest per-exposure median (measured - predicted), in native 0.05″ px; the
error is the standard error of the median:

| | 0946 | 1430 | 0252 |
|---|---|---|---|
| direct WCS | `FIT_REL_GSC242` (RMS 41 / 40 mas, 22 matches) | `FIT_REL_GAIAeDR3` (7 / 6 mas, 12) | `FIT_REL_GSC242` (40 / 36 mas, 28) |
| HAP WCS | `FIT_SVM_GSC242` (39 / 41 mas, 22) | `FIT_SVM_GAIAeDR3` (3 / 3 mas, 6) | `FIT_SVM_GSC242` (33 / 36 mas, 25) |
| absolute offset HAP vs direct at the target | 4.5 to 5.6 mas | 7 to 13 mas | 6 to 16 mas |
| relative spread of (HAP - direct) across the visit | 0.04 px | 0.14 px | 0.26 px |
| source registration, direct WCS, worst exposure | 0.08 ± 0.10 px | 0.09 ± 0.03 px | 0.08 ± 0.05 px |
| source registration, HAP WCS, worst exposure | 0.12 ± 0.15 px | 0.21 ± 0.03 px | 0.31 ± 0.05 px |

Reading: the two families agree on absolute astrometry to about 15 mas. That
is irrelevant to lens modelling, which works in relative arcseconds. They do
not agree on relative alignment within a visit, and there the direct family
is the better one. Its WCS registers the exposures to within the 0.1 px
`alignment_tolerance_pix` on all three lenses. The HAP single-visit-mosaic
WCS misplaces one or more exposures by 0.2 to 0.3 px on 1430 and 0252 (5 to
10 sigma). Drizzling the HAP family would therefore need TweakReg on lenses
where the direct family needs none. On 0946 the two cannot be told apart.
The HAP solutions do carry smaller catalogue RMS on 1430 (Gaia eDR3, 6
matches), which would matter only for absolute registration against another
facility. Even then, the cutout header's WCS can be tied to Gaia without
drizzling the HAP copies. Caveat: the direct headers were read from the
`reduce_hst_f814w` cache after AstroDrizzle had run on it. The active
`WCSNAME` is MAST's solution, `align.tweakreg_run` is false, and AstroDrizzle
does not rewrite the WCS by default, so this is MAST's direct-family WCS.

## Per-exposure frame products (opt-in packaging mode)

`TargetSpec.frame_products: bool = False` — when on, the pipeline additionally
packages every calibrated `_flc`/`_flt` SCI chip as a modeling-ready
native-pixel product set, for fitting N undrizzled exposures simultaneously
instead of one mosaic (roadmap "Per-exposure frame products"). A packaging
mode over `autoreduce/package/frames.py`, run between the package stage and
the provenance write (after driz_cr DQ flags and any TweakReg WCS refinement
exist, before eviction can delete the cached frames); the mosaic path is
untouched when the flag is off. HST and JWST are supported (the JWST
branch — `_crf` inputs, native MJy/sr, DO_NOT_USE-only masking, manifest
schema v2 — is specified in `jwst.md` §"Per-exposure frame products —
feasibility"); the flag on any other instrument fails fast.

Layout (uniform `_chip<EXTVER>`; the physical `CCDCHIP` is in the manifest):

```
output_root/<name>/frames/
  manifest.json
  <rootname>_chip1/{data.fits, noise_map.fits, dq.fits, cr_mask.fits}
  <rootname>_chip2/{...}
```

Design decisions:

- **Cutout geometry** — the native-pixel shape is derived from the existing
  dials (`cutout_shape * final_scale / native_scale`, odd-forced): same sky
  footprint as the mosaic cutout, no new user dial. Chip coverage is
  re-tested per chip (the acquire footprint filter is per-exposure; ACS
  chip 2 frequently misses the target and is skipped, recorded).
- **Units** — SCI/ERR are converted to e-/s (`ELECTRONS / EXPTIME`; WFC3/IR
  is already e-/s) so every frame and the mosaic share the cps flux scale.
  Each SCI chip's `MDRIZSKY` is subtracted first: `globalmin+match` sky is
  only *virtually* subtracted during drizzle, so the frames would otherwise
  carry the sky pedestal the mosaic lacks.
- **Noise** — the calacs/calwf3-propagated ERR extension (native-pixel
  Poisson + read noise), unit-converted with SCI. No correlated-noise `R`:
  nothing has been resampled.
- **Cosmic rays (deepCR — documented deviation from STScI defaults)** —
  `driz_cr` rejects CRs against a median stack, so its DQ flags exist only
  when several exposures overlap; per-frame modeling needs a mask for every
  frame on its own, single-exposure visits included. deepCR (Zhang & Bloom
  2020) detects CRs on individual exposures; ACS/WFC uses the published
  `ACS-WFC` model and WFC3/UVIS the `WFC3-UVIS` label-free retrain (Chen et
  al. 2024), both shipped in deepCR >= 0.3 (the manifest records the exact
  model + threshold, so datasets remain re-maskable). WFC3/IR skips deepCR
  — calwf3 up-the-ramp fitting already flags IR CRs in DQ.
  Mask-only by contract: deepCR inpainting is never used — bad pixels are
  masked, never fabricated. Optional dependency: `pyautoreduce[frames]`.
- **Masking policy** — any nonzero DQ bit, deepCR CR pixel, off-chip or
  non-finite/non-positive-ERR pixel is masked-by-noise
  (`noise = MASKED_NOISE_VALUE`, `data = 0`), so each frame's
  `data.fits` + `noise_map.fits` load directly as an imaging dataset and
  masked pixels drop out of any chi^2. The mosaic's isolated-bad-pixel
  policy deliberately does **not** apply — its structured-defect rejection
  would refuse exactly the CR trails this mode exists to capture. Raw
  `dq.fits` (int32) and `cr_mask.fits` (uint8) keep the full bit
  information for consumers wanting a different policy.
- **WCS / registration** — each cutout header carries the frame's SIP WCS
  (`to_header(relax=True)`); the NPOL/D2IM lookup-table distortion is not
  FITS-serializable (~0.1 px residual), so the manifest records
  `target_pixel` — the target projected through the *full* distortion model
  — as the exact per-frame registration anchor. Frame-to-frame mapping is
  `WCS_j^-1 ∘ WCS_i`; no bespoke transform format.
- **Registration accuracy (issue #19)** — every frame's manifest entry
  carries a `registration` block: the astrometric solution behind its WCS
  (`wcsname`/`wcstype` + `RMS_RA`/`RMS_DEC`/`NMATCHES`, which state the
  group's *absolute* catalog alignment — for slacs0008, `FIT_REL_GSC242` at
  ~44 mas), and the *measured relative* residual against the reference frame.
  Since PyAutoReduce#136 it comes from the compact sources the two whole
  exposures share, matched through the full distortion model
  (`align/source_match.py`). On three SLACS lenses each, F814W exposures agree
  to 0.11 native px or better and F160W to 0.29, with errors of about 0.03.
  The earlier method, phase correlation of the target cutouts, locked onto
  structure fixed to the detector and could return the dither (up to 8 px,
  flagged reliable). **Modeling stance:** the shifts ship as *information, not
  policy* — the default is treating them as known (residuals sit below the
  scales standard modeling constrains); precision applications free
  per-frame `(dy, dx)` nuisance parameters with Gaussian priors of the
  recorded residual width, which also absorbs the SIP-serialization term.
  `max_registration_residual_px` in `reduction.json` gives the at-a-glance
  verdict per dataset.
- **Caveats recorded in the manifest** — single-exposure reductions carry no
  driz_cr flags (`driz_cr_run: false` + note: the deepCR mask is then the
  only CR rejection). A `cr_method="deepcr"` reduction also records
  `driz_cr_run: false`, and its note says that DQ bit 4096 holds the per-frame
  deepCR masks (manifests before `MANIFEST_VERSION` 7 record `true` there).
  Re-runs clear `frames/` first so a smaller exposure
  set leaves no orphan chip directories.

- **Per-frame PSF, library route (PyAutoReduce#138)** — with
  `psf_backend="stdpsf"` (the HST default; not with `psf_from_frames=True`)
  each chip's PSF is the STScI library
  model at the target, the one the mosaic PSF was drizzled from (the fitted
  focus on ACS), plus a 4x-oversampled copy. See `fits_contract.md`, "Frame
  products". It replaces the native ePSF below for that route, which left core
  residuals of about 105% of peak on F160W stars and 6-8% on F814W, against
  0.8% and 1-2% for the library.
- **Per-frame PSF (tier 1: native ePSF; issue #21)** — with any other
  `psf_backend`, each chip dir ships
  `psf.fits` / `psf_full.fits` built from the frame's own full chip on
  native (undrizzled, distorted) pixels: DQ-flagged pixels are NaN-screened
  (detection masks them; stamp extraction rejects windows they touch — in
  multi-exposure visits the driz_cr flags kill cosmic rays masquerading as
  stars; single-exposure visits have only the shape cuts, recorded as
  `cr_screen` in the manifest), the target-exclusion cut uses the
  full-distortion projection, and the saturation cap is formed in the
  frame's native units. **Insufficient stars is a recorded outcome, not a
  hard stop** — a deliberate deviation from the mosaic path's tier-2
  escalation: a single ~500 s frame legitimately may lack the minimum
  usable stars, and its data products remain useful; the manifest `psf`
  block and a loud runtime notice say the frame is not modelable until the
  tier-2 model PSF (TinyTim / focus-diverse grid) lands — that tier stays
  on the roadmap.

## Centring (PyAutoReduce#139)

The cutout is cut on the RA / Dec given, and modelling assumes the lens is at
(0, 0). After the combine, `package/centring.py` measures where the lens light
is: the peak of the lightly smoothed mosaic within 0.5", refined by a windowed
flux-weighted centroid, at two smoothing scales. `reduction.json["centring"]`
records the measured position, its distance from the position given and from the
cutout's centre, and a warning is raised above 0.1" or one output pixel,
whichever is larger.

`TargetSpec(recentre="light")` (HST and JWST) makes every later product, the
cutouts, the PSF and the frame products, at the measured centre. It refuses,
and says why, when the measurement cannot be trusted: the brightest light is at
the edge of the search radius, the two scales disagree, nothing stands above
the noise, or pixels are missing. It cannot tell a lens from an arc that
outshines it within 0.5": both scales then agree on the arc. Look at the cutout
before using it on a faint lens. `centring.product_radec` is the position the
products were made at; `target` keeps the one asked for.

The mosaic is not drizzled again, so the cut is on whole pixels and up to half
a pixel per axis remains. On slacs1430+4105 F160W the catalogue cutout is 0.20"
off and the recentred one 0.03", half a pixel. `centring.offset_px_yx` records what remains.

## Non-goals (phase 1)

WFC3, other filters, JWST, and Euclid (owned by
`euclid_strong_lens_modeling_pipeline`) — see `roadmap.md`. No GUI, no
database; per-target YAML + filesystem outputs only. (Per-exposure
`_flt`/`_flc` products, a phase-1 non-goal, shipped later as the opt-in
packaging mode above.)
