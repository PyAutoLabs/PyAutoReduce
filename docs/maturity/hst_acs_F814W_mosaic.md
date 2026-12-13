# hst_acs F814W mosaic

- **Row:** hst_acs / F814W / mosaic
- **Bar 1 (stars):** in research
- **Bar 2 (lensing):** in research
- **Date:** 2026-12-13
- **Ruled by:** Jammy2211 (human), in the data-reduction phase 2 session

Bar 1 verdict: in_research

Bar 2 verdict: in_research

## Evidence

The reduce_hst_f814w science project is testing PyAutoReduce on three SLACS lenses (0946, 1430, 0252), from
pixels to subhalo detection.

- **Stars:** the library has no route yet that fits stars with the STScI library PSF, and the central misfit in
  1430 is still open.
- **Lensing:** the 0946 subhalo is recovered on the default reduction with empirical noise. The default PSF and
  the excess in the lens cores are still open.

Links:

- Cortex ledger: [reduce_hst_f814w](https://github.com/PyAutoLabs/PyAutoCortex/blob/main/projects/reduce_hst_f814w.md)
- Ruling: [PyAutoReduce#106](https://github.com/PyAutoLabs/PyAutoReduce/issues/106)

## What would move it

- **Bar 1:** star tests run with library code (phase 4) that leave small core residuals.
- **Bar 2:** a downstream lensing script that reproduces the result from PyAutoReduce `main` (phase 7).
