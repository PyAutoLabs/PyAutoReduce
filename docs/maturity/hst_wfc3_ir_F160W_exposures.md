# hst_wfc3_ir F160W exposures

- **Row:** hst_wfc3_ir / F160W / exposures
- **Bar 1 (stars):** in research
- **Bar 2 (lensing):** in research
- **Date:** 2026-12-13
- **Ruled by:** Jammy2211 (human), in the data-reduction phase 2 session

Bar 1 verdict: in_research

Bar 2 verdict: in_research

## Evidence

The reduce_hst_f160w science project fitted the four individual exposures instead of a drizzled mosaic (its
`results_summary.md` has the details).

- **Stars:** the STScI library PSF fits stars on the raw exposures to 0.8% of the peak with the project's own
  scripts. The library's default route now gives the same on 1430 and 0252 (0.84% and 0.78%; 6.4% on 0946 from
  one star, [psf_default_hst.md](psf_default_hst.md)), but not yet from a workspace script.
- **Lensing:** fitting the four exposures removes the drizzle checkerboard once the exposure offsets are fitted
  with the lens centre fixed (1430 cores 0.6-1.2% of peak, 1.7-3.0 sigma). This also used project scripts.

Links:

- Cortex ledger: [reduce_hst_f160w](https://github.com/PyAutoLabs/PyAutoCortex/blob/main/projects/reduce_hst_f160w.md)
- Further evidence: [PyAutoReduce#97 comment](https://github.com/PyAutoLabs/PyAutoReduce/issues/97#issuecomment-7527414879) (the detailed numbers)
- Ruling: [PyAutoReduce#106](https://github.com/PyAutoLabs/PyAutoReduce/issues/106)

## What would move it

- **Bar 1:** the same star test run with library code (phase 4).
- **Bar 2:** a downstream lensing script on the exposures from PyAutoReduce `main` (phase 7).
