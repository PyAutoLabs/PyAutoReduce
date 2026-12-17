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

- **Stars:** the STScI library PSF (`psf_backend="stdpsf"`) is now the HST default and beats route A on the
  held-out stars of all three lenses ([psf_default_hst.md](psf_default_hst.md)). The central misfit in 1430 is
  still open.
- **Lensing:** the 0946 subhalo is recovered on the default reduction of the time, with empirical noise, from
  before the library PSF became the default: Δlog Z 84.3 with the legacy PSF, and 81.1 with the project's own
  focus-matched STScI library PSF, which is made in much the same way as today's default. 1430 and 0252 are null
  with both. With the legacy PSF, Einstein radii are within 0.7% of fits to the legacy data on all three lenses; on
  0252 the library PSF moves the mass slope by about 2 sigma (2.03 to 1.81). With the PSF that PyAutoReduce itself
  makes there is one simple fit (isothermal mass, Gaussian source), of 1430: Einstein radius 1.464 (1.460 to 1.470,
  3 sigma), against 1.465 from the pipeline. A full pipeline run with that PSF, and the excess in the lens cores, are
  still open.

Links:

- Cortex ledger: [reduce_hst_f814w](https://github.com/PyAutoLabs/PyAutoCortex/blob/main/projects/reduce_hst_f814w.md)
- Ruling: [PyAutoReduce#106](https://github.com/PyAutoLabs/PyAutoReduce/issues/106)

## What would move it

- **Bar 1:** star tests run with library code (phase 4) that leave small core residuals.
- **Bar 2:** a downstream lensing script that reproduces the result from PyAutoReduce `main` (phase 7).
