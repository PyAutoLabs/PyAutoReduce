# hst_wfc3_ir F160W mosaic

- **Row:** hst_wfc3_ir / F160W / mosaic
- **Bar 1 (stars):** failed
- **Bar 2 (lensing):** failed
- **Date:** 2026-12-13
- **Ruled by:** Jammy2211 (human), in the data-reduction phase 2 session

Bar 1 verdict: failed

Bar 2 verdict: failed

## Evidence

The reduce_hst_f160w science project found drizzled F160W images are not publication quality. The cause is the
drizzle, not a wrong PSF (its `results_summary.md` has the details).

- **Stars:** core residuals of 3.6-5.0% of the peak on every drizzle from 0.065" to 0.13", against 0.8% on the
  raw exposures. Fixing registration and cosmic-ray clipping only brings drizzled stars to 1.6%.
  With the same two fixes in the library (PyAutoReduce#137) they are at 2.3% (0.13") and 3.6% (0.065"), and the
  failed verdict was kept on 2026-12-16.
- **Lensing:** every drizzle leaves a pixel-scale checkerboard in the 1430 lens core (0.65-1.4% of peak,
  2.9-5.1 sigma).

Links:

- Cortex ledger: [reduce_hst_f160w](https://github.com/PyAutoLabs/PyAutoCortex/blob/main/projects/reduce_hst_f160w.md)
- Further evidence: [PyAutoReduce#97 comment](https://github.com/PyAutoLabs/PyAutoReduce/issues/97#issuecomment-7527414879) (the detailed numbers)
- Ruling: [PyAutoReduce#106](https://github.com/PyAutoLabs/PyAutoReduce/issues/106)

## What would move it

A failed verdict stands unless a new drizzle approach changes the numbers above. Then:

- **Bar 1:** library star tests (phase 4) with core residuals matching the exposures.
- **Bar 2:** a downstream lensing script on PyAutoReduce `main` with no core checkerboard (phase 7).
