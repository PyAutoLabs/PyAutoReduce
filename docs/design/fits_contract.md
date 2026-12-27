# FITS output contract

What every FITS file PyAutoReduce writes promises about its sky frame, so a
consumer never has to guess. Phase 1b of the `data-reduction` epic (rule R8,
PyAutoReduce#103). It is the producer side of the `north-up-imaging-staged`
epic (PyAutoMind `complete/2026/12/north-up-imaging-staged.md`, PyAutoArray#737).
PyAutoArray's north-up load, `orientation="wcs"`, reads these products. It is
the default `.fits` load since 2026.12.14.1 (PyAutoArray#745), so
`aa.Imaging.from_fits` loads them north-up without being asked.

Enforced by `test_autoreduce/test_fits_contract.py` (pure astropy, no PyAuto*
import, rule R2). The facts are recorded per dataset in `reduction.json` under
`sky_frame` (`autoreduce/package/frame_facts.py`). The workspace guide
`autoreduce_workspace/scripts/guides/fits_contract.py` loads a real reduction
with `aa.Imaging.from_fits(..., orientation="wcs")`, passing the default
explicitly so it also runs with the `fits: default_orientation: native` config
option.

## Mosaic products

`data.fits`, `noise_map.fits` and `weight.fits` of every imaging reduction:

- **North up, east left.** RA decreases along the columns (+x is west) and Dec
  increases up the rows on disk (row 0 is the south edge). The celestial matrix
  `[[east/dx, east/dy], [north/dx, north/dy]]` has CD1_1 < 0, CD2_2 > 0 and
  no rotation: each off-diagonal term is below 1e-6 of the diagonal term in its
  row or column, the same tolerance as PyAutoArray's
  `orientation.WCS_ROTATION_TOLERANCE`. Real AstroDrizzle output carries
  off-diagonal round-off of about 1e-22 degrees, far inside it.
- **Full WCS.** `CTYPE1 = 'RA---TAN'`, `CTYPE2 = 'DEC--TAN'`, `CRVAL`, `CRPIX`
  and the matrix. The package stage writes `Cutout2D.wcs.to_header()`, so the
  matrix appears as `PCi_j` with `CDELTi` (CDELT = 1, PC in degrees), not as
  `CDi_j` cards. The two forms describe the same matrix and astropy and
  PyAutoArray read both. "CD1_1 < 0" in this document means the (1,1) element of
  that matrix, in whichever form it is written.
- **Identical across the HDUs of one dataset.** `data.fits`,
  `noise_map.fits` and `weight.fits` are cut from one mosaic grid with one call
  each to `make_cutout`, so their `CTYPE`, `CRVAL`, `CRPIX`, matrix and
  `RADESYS` are equal, exactly. PyAutoArray's `check_companion_registered` relies on that.
- **Units and pixel scale recorded.** `BUNIT` on both (ELECTRONS/S for HST and
  Keck, MJy/sr for JWST); the pixel scale is the matrix, and
  `reduction.json` records it in arcsec per pixel.
- **Weight map (`weight.fits`, PyAutoReduce#115).** The combine's weight
  (coverage) map cut on the same grid: the weight image each combine backend
  returns (for AstroDrizzle, the IVM weight). It is a diagnostic of how many exposures, and how much
  exposure time, landed on each pixel; the noise map already folds it in, so a
  model fit never needs it. `WHTTYPE` names the weight type, from the
  `drizzle.weight_type` every combine backend records (`IVM` for HST
  AstroDrizzle and JWST resample, `INV_BKG_VAR`, the per-frame inverse
  background variance, for Keck NIRC2), and there is no
  `BUNIT` (the weight is not in the data's units). `reduction.json` lists it in
  `package.products` and `sky_frame.wcs_products`, and `sky_frame.hdus_agree`
  checks its WCS against `data.fits`. Shipped since 2026-12; earlier datasets do
  not have it.
- **Target near the centre.** The target RA/Dec lies in the central pixel of an
  odd-shaped cutout (`Cutout2D` around `TargetSpec.ra/dec`).

The **PSF products** (`psf.fits`, `psf_full.fits`, and Keck's
`psf_candidate_*.fits`) are kernels, not sky images. They carry no WCS. Their
rows and columns run the same way as `data.fits`, because they are built from
stars on the same mosaic grid. `psf.fits` and `psf_full.fits` carry `PIXSCALE`
and the instrument and filter cards. Inside `Imaging.from_fits`, a companion
with no WCS follows the data's resolved row order, which is right for these. A
standalone load of a kernel (no WCS, no `PYROWS` card) is refused by the
default load; load it with `orientation="native"`, which keeps the rows as
they are on disk.

### What each adapter writes

| Adapter | Combine backend | Mosaic WCS | Conforms |
|---|---|---|---|
| `acs_wfc`, `wfc3_uvis`, `wfc3_ir` | AstroDrizzle | `final_rot=0` (passing it switches on `final_wcs`): a north-up, east-left TAN grid at `final_scale`. Checked on the cached `j0252+0039_f390w` (WFC3/UVIS) reduction: PC1_1 = -1.1e-5, PC2_2 = +1.1e-5, off-diagonals 3e-22 and 6e-22 | yes |
| `nircam_sw`, `nircam_lw` | calwebb_image3 | `resample` with `rotation=0.0`: north-up TAN; the i2d SCI header is copied onto the sci/wht/err files | yes |
| `nirc2_narrow` | nirc2_native | A TAN header at CRVAL = target, CRPIX = grid centre, over pixels left in the detector orientation. The CD matrix is rotated by the sky PA from the rotator keywords, so the label matches the pixels. With no derivable PA the delivered products carry no celestial WCS | **no**, see below |
| `nirc2_wide` | nirc2_native | refuses to combine (no distortion solution) | n/a |
| `legacy_surveys` | service cutout | the Legacy Surveys `fits-cutout` WCS passed through: CD cards, north-up, east-left (checked 2026-12-12) | yes, in practice |
| `panstarrs` | service cutout | the PS1 skycell WCS passed through: positive `CDELTi` with old-style `PC001001 = -1`, north-up at the projection-cell reference pixel (checked 2026-12-12) | yes, in practice |
| `sdss` | service frame cut | the SDSS frame's scan-aligned WCS passed through by `Cutout2D` | **no**, see below |
| `alma` | visibilities | `(N, 2)` uv tables, no sky image | n/a |

### Known deviations (not changed in this phase)

1. **Keck/NIRC2 mosaics are not north-up.** `drizzle/nirc2_combine.py` leaves
   the pixels in the detector orientation: the rotator angle is not applied
   to the pixels. Since PyAutoReduce#123 the WCS label is honest about this.
   Its CD matrix is `s * [[-cos PA, sin PA], [sin PA, cos PA]]`, where PA is
   the sky position angle of the detector +y axis, east of north:
   `PA = ROTPOSN - INSTANGL - offset`. The narrow-camera offset is 0.252 deg
   before 2015-04-13 (Yelda et al. 2010), 0.262 deg after it (Service et al.
   2016), and 0.380 deg from 2019 on, which adds the further 0.118 deg of
   arXiv:2512.05191. When that turn began is not known, so `pa_source` calls
   data from 2015-04-13 to the end of 2018 uncertain. Eight cluster frames from
   2005, 2019 and 2021, solved against Gaia DR3, agree to 0.1 deg
   (PyAutoReduce#145; before it the offset was added, not subtracted). CRVAL = target is still put at the grid centre by
   assumption rather than by locating the target (`keck_ao.md`, open items).

   Real NIRC2 products always carry a small rotation (at least the camera
   offset), so the default `orientation="wcs"` load refuses them as rotated.
   Load them with an explicit `orientation="native"`. If any frame lacks ROTPOSN or
   INSTANGL, records a ROTMODE other than position angle, or the frames' PAs
   differ by more than 0.01 deg, the delivered `data.fits`, `noise_map.fits`
   and `weight.fits` carry no celestial WCS at all, so the default load refuses
   them too. `reduction.json` `sky_frame` records `wcs_from_rotator`, the PA and its
   source (`pa_source`), or the reason there is no WCS (`no_wcs_reason`), and a
   caveat. `pixels_follow_wcs` is true when the label came from the rotator;
   `conforms` stays false unless the label is genuinely north-up. The real fix
   is to resample north-up using the rotator angle, which changes output
   pixels. The conformance test
   keeps both NIRC2 known-answer cases `xfail(strict=True)`: the rotated case
   is not north-up, and the unrotated case fails on the CRVAL assumption.
2. **SDSS survey cutouts are not north-up.** The fetcher cuts the SDSS frame
   and keeps its scan-aligned, rotated WCS. The default `orientation="wcs"`
   load correctly refuses it. Survey cutouts are colour context, not modelling
   inputs (`surveys.md`). Making them conform would mean reprojecting, which is
   out of scope here. The test marks it `xfail(strict=True)`. `reduction.json`
   records each band's frame under `sky_frame.bands`.

## The `PYROWS` card: never written

PyAutoReduce **never** writes `PYROWS`. Decided 2026-12-12 with the phase 1b
plan.

`PYROWS = 'NATIVE'` is PyAutoArray's record of its own writers
(`autonerves.fitsable.stamp_native_rows`). It means "row 0 is the +y edge,
already in memory order", and PyAutoArray's `orientation` module then loads the
file unflipped and *refuses* `orientation="north_up"` or `"wcs"` on it, because
flipping it would mirror it. A PyAutoReduce product is a standard FITS image:
row 0 is the south edge and the WCS decides. Stamping `PYROWS` on it would be
false and would block the very import the products are written for. The card
records what happened inside PyAutoArray and never decides orientation on its
own (review finding 2 of the north-up epic), so an external producer has no use
for it. A file that PyAutoArray re-saves after a north-up load gets the card
from PyAutoArray, which is correct.

The conformance test asserts the card is absent from every product, and
`reduction.json` records `pyrows_written: false`.

## Frame products (`frame_products=True`)

Per-exposure products (`frames/`) stay in the **detector frame**: rotated,
possibly flipped, with non-square pixels (WFC3/IR is 0.1357" x 0.1214"). The
default north-up load refuses them by design, and they are not made to
conform. Load one with an explicit `orientation="native"`. They
declare their frame in two places, and in no third convention:

1. **The header WCS** of each frame cutout: the frame's own SIP WCS
   (`package/frames.py`; the NPOL/D2IM lookup tables, about 0.1 px, are not
   FITS-serialisable and are dropped).
2. **The frames manifest** (`frames/manifest.json`): `target_pixel`, the target
   projected through the full distortion model, plus, from `MANIFEST_VERSION` 3
   (PyAutoReduce#134), `registration.jacobian_arcsec_per_px` (the 2x2 Jacobian
   of sky tangent offsets east and north with respect to native pixel offsets,
   at `target_pixel`) and `registration.roll_deg` (the change in position
   angle, east of north, relative to the reference entry). Keck NIRC2 frames
   record both as null, because their header WCS is not trusted.

**The order of `target_pixel`** is `[x, y]`, column then row, counted from 0 in
the frame's `data.fits` as FITS stores it: the order `astropy.wcs` uses. The
pixel is `data[y, x]`. This holds for every instrument from `MANIFEST_VERSION`
7. Keck NIRC2 manifests of version 6 and earlier hold `[y, x]`, so swap the two
numbers when reading one; HST and JWST manifests have always held `[x, y]`.

The Jacobian is a linear map, so it is for modelling near the target, not
across the whole cutout. `registration.jacobian_error_px` gives its largest
error in native pixels, within 3.5" of the target and at the cutout corners.
On three SLACS lenses each (PyAutoReduce#134):

| Frames | Within 3.5" | At the cutout corners |
|---|---|---|
| WFC3/IR F160W (9.2" half-width) | 0.02 px | 0.22 px |
| ACS F814W (7.0" half-width) | 0.08 px | 0.51 px |

A model that needs the whole cutout uses the header WCS or the calibrated
exposure, not the Jacobian.

**Pixel scales.** Exposure pixels are not square, and on some instruments they
are skewed too. From `MANIFEST_VERSION` 6 each entry carries
`pixel_scales_arcsec`, the `[y, x]` scales at `target_pixel`, and
`pixel_axes_angle_deg`, the angle on the sky between the pixel axes. Both come
from the Jacobian, and both are null for Keck. The manifest's single
`native_scale` is the instrument's nominal value and is not for loading a
dataset.

Two scales describe a rectangular pixel, not a skewed one. The table gives the
largest position error within 2.5" of the target, after the best rotation
(measured 2026-12-17):

| Pixels | y by x scale | Angle | One scale (`native_scale`) | A scale per axis |
|---|---|---|---|---|
| WFC3/IR, 12 exposures | 0.1214-0.1219" by 0.1357-0.1359" | 89.7° | 0.141-0.144" | 0.006-0.007" |
| ACS/WFC, 12 exposures | 0.0486-0.0488" by 0.0493-0.0494" | 84.9-85.1° | 0.165-0.176" | 0.115-0.119" |
| WFC3/UVIS, 2 exposures | 0.0394" by 0.0396" | 86.1° | 0.096" | 0.090" |
| NIRCam short wavelength, 8 detectors | 0.0308-0.0315" by 0.0307-0.0313" | 89.8-90.2° | 0.010-0.038" | 0.001-0.005" |
| NIRCam long wavelength, 2 detectors | 0.0631-0.0632" by 0.0628-0.0629" | 89.9-90.1° | 0.007-0.009" | 0.002" |
| NIRC2 narrow, 2 epochs | 0.0100" by 0.0100" | 89.9° | 0.011-0.016" | 0.003" |

So a scale per axis is enough for WFC3/IR and NIRCam, while ACS/WFC and
WFC3/UVIS need the full Jacobian. The ACS and WFC3/IR rows are the SLACS
exposures at the lens. WFC3/UVIS is J0252+0039 F390W from its header WCS,
without the lookup tables. The NIRCam rows are detector centres from the STScI
aperture file (SIAF PRDOPSSOC-M-026), and the NIRC2 row is the detector centre
from the Yelda et al. 2010 and Service et al. 2016 distortion tables; neither
was checked on a real exposure.

The Jacobian's convention matches the mosaic matrix above
(`[[east/dx, east/dy], [north/dx, north/dy]]`), in arcsec instead of degrees, so
one consumer convention covers both. The consumer of frame products is
`aa.DatasetModel` (joint-inversion phase 1b), not the north-up import: a frame
product is never loaded with `orientation="wcs"`, which would refuse it anyway.

Frame products ship **no weight map**. A single calibrated exposure is not
resampled, so there is no drizzle weight: each pixel is either good or masked.
Its `noise_map.fits` (the calibrated ERR array, masked pixels set very high)
and the raw `dq.fits` / `cr_mask.fits` already carry the per-pixel weight
information.

Keck frame products (`package/keck_frames.py`) currently write no header WCS
at all. Their registration is offset-based, in the manifest.

**The frame PSF** (PyAutoReduce#138). With the STScI library PSF route
(`psf_backend="stdpsf"`, the HST default), each frame's `psf.fits` and
`psf_full.fits` are the library model at the target's detector position, at
native sampling. `psf_oversampled.fits` is the same model with 4 samples per
native pixel (`OVERSAMP`), its centre sample on a pixel centre, rows in the
frame's own order. These are effective PSFs: the native pixel response is
already in them (`PIXRESP`). A model that convolves at 4x and then bins to
native pixels applies the pixel twice unless it first removes it.

## Recognising legacy frames

Datasets made before PyAutoReduce are not in this frame. The F160W
science project measured two cases:

- **Legacy SLACS** (F814W and the like): `rot90(north_up, 3)`, plus a roll of
  1 to 3 pixels. For the pixel coordinates (y, x) of the same source,
  with (y', x') measured on the legacy file loaded with `orientation="native"`:
  a north-up file also loaded `native` has (y, x) = (x', -y'), and one loaded by
  default (`orientation="wcs"`) has (y, x) = (-x', -y'), because that load flips
  the rows. Rotating the legacy array first avoids choosing between the two. The legacy files have stripped headers, so nothing in the file
  says so. Recognise them by cross-correlating against a PyAutoReduce reduction
  of the same target at the four 90-degree rotations, allowing a small roll.
- **Legacy F160W**: a free-angle affine, theta = 306.77 degrees, flipped. It is
  not a multiple of 90 degrees, so score the orientation on residuals and scan
  the angle freely.

Expect rotated shears and subhalo positions between a legacy fit and a fit to a
PyAutoReduce product. The north-up epic's phase 4 dataset audit lists the
shipped real datasets to check one by one, among them slacs1430 and
cosmos_web_ring. The workspace guide shows the recognition step.

## Changing this contract

A change to the frame of any product changes how PyAutoArray reads it. Update
this document, the conformance test, and the "Linked epics" entry in
PyAutoMind `complete/2026/12/north-up-imaging-staged.md` together.
