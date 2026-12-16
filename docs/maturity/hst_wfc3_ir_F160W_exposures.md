# hst_wfc3_ir F160W exposures

- **Row:** hst_wfc3_ir / F160W / exposures
- **Bar 1 (stars):** in research
- **Bar 2 (lensing):** in research
- **Date:** 2026-12-16 (stars), 2026-12-13 (lensing)
- **Ruled by:** Jammy2211 (human), in the data-reduction phase 6 and phase 2 sessions

Bar 1 verdict: in_research

Bar 2 verdict: in_research

On 2026-12-16 the star numbers below were accepted as good enough for bar 1. The status stays "in research" until
a workspace script reproduces them from PyAutoReduce `main`, which a pass requires (see the README).

## Evidence

The reduce_hst_f160w science project fitted the four individual exposures instead of a drizzled mosaic (its
`results_summary.md` has the details).

- **Stars:** on the exposures the library route fits ten confirmed point sources (peak S/N above 100, three SLACS
  fields) with a median core residual of 0.82% of the peak. Eight are at 1.22% or below. The other two are at 3.5%
  (0252) and 4.6% (0946, a G = 18.9 star whose central pixel reads low, cause not known). The project's own scripts
  gave 0.8%. Method: [wfc3.md](../design/wfc3.md). Earlier per-field numbers: [psf_default_hst.md](psf_default_hst.md).
- **Lensing:** fitting the four exposures removes the drizzle checkerboard once the exposure offsets are fitted
  with the lens centre fixed (1430 cores 0.6-1.2% of peak, 1.7-3.0 sigma). This also used project scripts.

Links:

- Cortex ledger: [reduce_hst_f160w](https://github.com/PyAutoLabs/PyAutoCortex/blob/main/projects/reduce_hst_f160w.md)
- Further evidence: [PyAutoReduce#97 comment](https://github.com/PyAutoLabs/PyAutoReduce/issues/97#issuecomment-7527414879) (the detailed numbers)
- Ruling: [PyAutoReduce#106](https://github.com/PyAutoLabs/PyAutoReduce/issues/106)

## What would move it

- **Bar 1:** a workspace script that reproduces the star numbers from PyAutoReduce `main`.
- **Bar 2:** a downstream lensing script on the exposures from PyAutoReduce `main` (phase 7).
