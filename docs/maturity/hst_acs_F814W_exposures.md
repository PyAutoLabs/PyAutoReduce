# hst_acs F814W exposures

- **Row:** hst_acs / F814W / exposures
- **Bar 1 (stars):** in research
- **Bar 2 (lensing):** unresearched
- **Date:** 2026-12-17 (stars), 2026-12-13 (lensing)
- **Ruled by:** Jammy2211 (human), in the data-reduction phase 7 and phase 2 sessions

Bar 1 verdict: in_research

Bar 2 verdict: unresearched

## Evidence

The test fits stars with the STScI library PSF, on the individual exposures and on the default mosaic. It ran on
PyAutoReduce `main` (ddb8102) with the default settings.

- **Stars:** 18 stars (peak S/N above 100 on one exposure, three SLACS fields: 0252+0039, 0946+1006, 1430+4105) have a
  median core residual of 0.83% of the peak on the exposures and 2.68% on the mosaic. All 18 are fitted better on the
  exposures; the worst is 1.7%. A fourth field, 0008-0004, agrees on 8 stars: 0.66% and 2.73%.
- **Why the mosaic is worse:** its PSF is made at the lens. With the PSF drizzled at each star instead, the same mosaic
  pixels give 0.96%.
- **Lensing:** nobody has modeled a lens on F814W exposures.

Links:

- Script: [`scripts/hst_acs/start_here.py`](https://github.com/PyAutoLabs/autoreduce_workspace/blob/main/scripts/hst_acs/start_here.py),
  with the star table in `dataset/hst_acs/f814w_stars/`
- Pull request: [autoreduce_workspace#32](https://github.com/PyAutoLabs/autoreduce_workspace/pull/32)

## What would move it

- **Bar 1:** more fields, an independent review, and the misfit of stars in 1430 explained.
- **Bar 2:** a lens model on the exposures. ACS pixels are skewed on the sky, so PyAutoLens first needs to place them
  with each exposure's full Jacobian instead of two pixel scales.
