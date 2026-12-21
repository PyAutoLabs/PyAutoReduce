# PyAutoReduce: Telescope Data for Galaxy and Lens Modeling

**PyAutoReduce** turns archival telescope observations into modelling-ready FITS datasets: the data, a noise map and a point spread function. Define your target and reduction settings, and it writes the files your analysis reads. **PyAutoLens** and **PyAutoGalaxy** load these datasets directly, and any code that reads FITS can use them too.

## Getting Started

PyAutoReduce is not on PyPI yet, so install it from GitHub. The core package is:

```bash
pip install "pyautoreduce @ git+https://github.com/PyAutoLabs/PyAutoReduce"
```

Don't run `pip install autoreduce`: that is a different project with the same import name.

For Hubble imaging reductions, install the HST tools:

```bash
pip install "pyautoreduce[hst] @ git+https://github.com/PyAutoLabs/PyAutoReduce"
```

- **[Start with an example](https://github.com/PyAutoLabs/autoreduce_workspace/blob/main/scripts/hst_acs/start_here.py)** — follow an HST imaging reduction from archival exposures to a dataset ready for modeling.
- **[Find your instrument](https://github.com/PyAutoLabs/autoreduce_workspace/blob/main/scripts/start_here.py)** — see which example to open for HST, JWST, Keck or ALMA, and how far each reduction has been proven.
- **[Understand the settings](https://github.com/PyAutoLabs/autoreduce_workspace/blob/main/scripts/guides/target_spec.py)** — learn how to describe your target and configure a reduction.

Each instrument needs its own reduction software. Running the examples also requires network access and space for downloaded exposures; you can read them without running them.

## What You Get

For imaging reductions, the main outputs are:

| File | What it contains |
|---|---|
| `data.fits` | The reduced science image |
| `noise_map.fits` | An estimate of the uncertainty in each pixel |
| `psf.fits` / `psf_full.fits` | Point spread functions describing the image’s blurring |
| `reduction.json` | Processing settings, diagnostics and provenance |

The [output guide](https://github.com/PyAutoLabs/autoreduce_workspace/blob/main/scripts/guides/output_contract.py) explains these files and the different outputs for individual exposures and interferometer data.

PyAutoReduce runs independently of PyAutoLens and PyAutoGalaxy; its outputs are prepared for use with those libraries.

## Explore Further

- **[Noise maps](https://github.com/PyAutoLabs/autoreduce_workspace/blob/main/scripts/guides/noise_maps.py)** — understand how reduction affects your uncertainty estimates.
- **[Reduction design](https://github.com/PyAutoLabs/PyAutoReduce/tree/main/docs/design)** — explore the methods and choices behind each instrument’s processing.

## Community and Contributing

Ask questions, suggest improvements and share your work in [PyAutoLabs Discussions](https://github.com/orgs/PyAutoLabs/discussions), or chat with us on [Slack](https://join.slack.com/t/pyautolens/shared_invite/zt-2cufp4eyf-fXfgMxRGuvg~bMrI3uOAxg).

## License

See the [license](https://github.com/PyAutoLabs/PyAutoReduce/blob/main/LICENSE).

<!-- Preserve this deliberately chosen song footer during README rewrites. -->
<sub><i><a href="https://fredagainagain.bandcamp.com/track/lydia-please-make-it-better">please make it better</a></i></sub>
