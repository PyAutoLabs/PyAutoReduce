"""
The per-dataset human record (PyAutoReduce#115): ``reduction.png`` and
``reduction.md`` written from ``reduction.json`` by ``autoreduce.report``
and by the pipeline's package stage. Synthetic, fast, no network.
"""

import json
import subprocess
import sys

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

import autoreduce
from autoreduce.report import text as text_mod
from autoreduce.target import TargetSpec

RA, DEC = 150.0, 2.0
SHAPE = (61, 61)
SCALE = 0.05

MD_HEADINGS = (
    "## How far this kind of reduction is proven",
    "## At a glance",
    "## Settings that differ from the defaults",
    "## Warnings",
    "## What each stage did",
    "### Acquire: which exposures",
    "### Align",
    "### Drizzle",
    "### Noise map",
    "### PSF",
    "### Star tests: how good the PSF is on stars",
    "### Package",
    "### Frames (single-exposure products)",
    "## Frame facts",
    "## All settings",
    "## Working files",
    "## Software",
)


def _header():
    w = WCS(naxis=2)
    w.wcs.crpix = [(SHAPE[1] + 1) / 2, (SHAPE[0] + 1) / 2]
    w.wcs.crval = [RA, DEC]
    w.wcs.cdelt = [-SCALE / 3600, SCALE / 3600]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    h = w.to_header()
    h["BUNIT"] = "ELECTRONS/S"
    return h


def _gauss(shape, sigma, amp=1.0):
    yy, xx = np.indices(shape)
    cy, cx = (shape[0] - 1) / 2, (shape[1] - 1) / 2
    return amp * np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / sigma ** 2)


def _record(validation=True, **target):
    spec = TargetSpec(name="lens", ra=RA, dec=DEC, final_scale=SCALE, cutout_shape=SHAPE, **target)
    rec = {
        "written_at": "2026-12-13T00:00:00Z",
        "software": {"python": "3.13", "autoreduce": "dev", "autoreduce_git_commit": "abc123",
                     "autoreduce_git_dirty": False},
        "target": json.loads(json.dumps(spec.as_dict())),
        "instrument": "acs_wfc",
        "final_scale_source": "user",
        "acquire": {
            "n_exposures": 2, "exposures": ["a_flc.fits", "b_flc.fits"], "n_skipped_off_target": 0,
            "n_skipped_unusable": 0, "unusable_exposures": [], "downloaded": False, "references_synced": True,
            "exposure_facts": [
                {"file": "a_flc.fits", "exptime": 500.0, "date_obs": "2010-01-01", "postarg1": 0.0,
                 "postarg2": 0.0, "orientat": 10.0, "wcsname": "FIT"},
                {"file": "b_flc.fits", "exptime": 500.0, "date_obs": "2010-01-01", "postarg1": 0.2,
                 "postarg2": 0.1, "orientat": 10.0, "wcsname": "FIT"},
            ],
            "exposure_footprints": [
                {"file": f, "extver": 1,
                 "corners_radec": [[RA - 0.02, DEC - 0.02], [RA + 0.02, DEC - 0.02],
                                   [RA + 0.02, DEC + 0.02], [RA - 0.02, DEC + 0.02]]}
                for f in ("a_flc.fits", "b_flc.fits")
            ],
        },
        "align": {"wcs_solutions": {"a_flc.fits": "FIT", "b_flc.fits": "FIT"}, "tweakreg_run": False},
        "drizzle": {
            "drizzle_kwargs": {"final_scale": SCALE, "final_pixfrac": 0.8, "final_kernel": "square",
                               "final_wht_type": "IVM", "skymethod": "globalmin+match"},
            "single_exposure_branch": False, "cr_method": "driz_cr", "correlated_noise_factor": 1.36,
            "weight_uniformity_cutout": {"wht_rms_over_median": 0.3, "limit": 0.2, "acceptable": False},
        },
        "noise": {"recipe": "sqrt(k^2/wht + ...)", "mode": "empirical", "background_scale": 1.07,
                  "blank_sky": {"background_scale": 1.07, "n_blocks": 100, "sum_size_pix": 5}},
        "psf": {"method": "epsf-tier1", "n_stars_used": 40, "fwhm_pix": 2.0,
                "star_selection": {"reference": "gaia", "reason": "40 usable Gaia DR3 stars (>= 8)",
                                   "n_selected": 40}},
        "package": {"products": ["data.fits", "noise_map.fits", "psf.fits", "psf_full.fits"],
                    "cutout_shape": list(SHAPE), "pixel_scale": SCALE, "data_units": "ELECTRONS/S"},
        "sky_frame": {"orientation": "north_up", "conforms": True, "hdus_agree": True,
                      "pixels_follow_wcs": True, "y_axis_pa_deg": 0.0},
    }
    if validation:
        rec["validation"] = {
            "stamps_file": "validation/star_stamps.npz",
            "heldout_chi2": {
                "rows": [{"star": "s000", "peak_data": 5.0}, {"star": "s001", "peak_data": 9.0}],
                "summary": {"n_heldout": 2, "n_scored": 2, "held_out": True,
                            "chi2_nu": {"median": 1.4}, "chi2_nu_bright_half": {"median": 1.8},
                            "core_resid_flux_frac": 0.01, "psf": "route A ePSF rebuilt from the build half"},
            },
            "aliasing": {"summary": {"headline": "common", "common": {"skipped": "validate_exposures=False"},
                                     "pooled": {"drizzle": {"core_rms_frac": 0.04, "n_stars": 2}}}},
            "native_vs_drizzled": {"skipped": "validate_exposures=False"},
            "native_psf": {"skipped": "validate_exposures=False"},
            "pixels_per_fwhm": {"drizzled_kernel": {"pixels_per_fwhm": 1.8}},
        }
    return rec


def _dataset(folder, record=None, stamps=True, fits_files=("data", "noise_map", "psf", "psf_full")):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    h = _header()
    if "data" in fits_files:
        fits.PrimaryHDU(_gauss(SHAPE, 4.0, 2.0) + rng.normal(0, 0.01, SHAPE), header=h).writeto(folder / "data.fits")
    if "noise_map" in fits_files:
        fits.PrimaryHDU(np.full(SHAPE, 0.01), header=h).writeto(folder / "noise_map.fits")
    if "psf" in fits_files:
        fits.PrimaryHDU(_gauss((21, 21), 1.5)).writeto(folder / "psf.fits")
    if "psf_full" in fits_files:
        fits.PrimaryHDU(_gauss((61, 61), 1.5)).writeto(folder / "psf_full.fits")
    if record is not None:
        (folder / "reduction.json").write_text(json.dumps(record))
        if stamps and record.get("validation"):
            (folder / "validation").mkdir(exist_ok=True)
            star = _gauss((21, 21), 1.5, 5.0)
            arrays = {}
            for sid in ("s000", "s001"):
                arrays[f"heldout/{sid}/data"] = star + rng.normal(0, 0.05, star.shape)
                arrays[f"heldout/{sid}/model"] = star
                arrays[f"heldout/{sid}/resid"] = arrays[f"heldout/{sid}/data"] - star
            np.savez_compressed(folder / "validation" / "star_stamps.npz", **arrays)
    return folder


def _is_png(path):
    return path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


class TestReport:
    def test_pair_written_with_sections(self, tmp_path):
        folder = _dataset(tmp_path / "lens", _record(final_pixfrac=0.6))
        written = autoreduce.report(folder)
        assert set(written) == {"png", "md"}
        assert _is_png(folder / "reduction.png")
        md = (folder / "reduction.md").read_text()
        positions = [md.index(h) for h in MD_HEADINGS]
        assert positions == sorted(positions)
        # Maturity first, then the stages.
        assert md.index("hst_acs / F814W / mosaic") < md.index("## What each stage did")
        # The non-default dial is listed against its default; the identity is not a "setting".
        diff = md.split("## Settings that differ from the defaults")[1].split("## Warnings")[0]
        assert "| final_pixfrac | 0.6 | 0.8 |" in diff
        assert "instrument" not in diff
        assert "k = 1.07" in md
        assert "Weight map uneven over the cutout" in md
        assert "Held-out stars, reduced chi-squared (bright half, median) | 1.8" in md
        assert "Core RMS / peak on the drizzle (drizzle side only) | 4.0%" in md
        assert "`abc123`" in md

    def test_pre_phase4_record_degrades(self, tmp_path):
        folder = _dataset(tmp_path / "old", _record(validation=False))
        autoreduce.report(folder)
        md = (folder / "reduction.md").read_text()
        assert "reduced before the star tests existed" in md
        assert "reduce the dataset again" in md
        assert _is_png(folder / "reduction.png")

    def test_older_record_names_unrecorded_settings(self, tmp_path):
        rec = _record(validation=False)
        del rec["target"]["noise_calibration"]
        folder = _dataset(tmp_path / "older", rec)
        autoreduce.report(folder, png=False)
        assert "does not hold them" in (folder / "reduction.md").read_text()
        assert "`noise_calibration`" in (folder / "reduction.md").read_text()

    def test_missing_fits_give_empty_panels(self, tmp_path):
        folder = _dataset(tmp_path / "bare", _record(), stamps=False, fits_files=())
        written = autoreduce.report(folder)
        assert _is_png(folder / "reduction.png")
        assert "md" in written

    def test_missing_fits_panel_is_labelled(self, tmp_path, monkeypatch):
        from autoreduce.report import sheet as sheet_mod

        messages = []
        original = sheet_mod.empty_panel

        def spy(ax, title, message):
            messages.append((title, message))
            original(ax, title, message)

        monkeypatch.setattr(sheet_mod, "empty_panel", spy)
        folder = _dataset(tmp_path / "nofits", _record(), stamps=False, fits_files=("psf",))
        autoreduce.report(folder, md=False)
        titles = dict(messages)
        assert titles["data"] == "data.fits missing"
        assert titles["noise map"] == "noise_map.fits missing"
        assert titles["PSF (log)"] == "psf_full.fits missing"
        assert "star_stamps.npz missing" in titles["stars: data, model, residual"]

    def test_folder_without_record(self, tmp_path):
        folder = _dataset(tmp_path / "assembled")
        (folder / "provenance.json").write_text(json.dumps({"psf_from": "reduced/psf_variant/lens"}))
        autoreduce.report(folder)
        md = (folder / "reduction.md").read_text()
        assert "no reduction record" in md
        assert "reduced/psf_variant/lens" in md
        assert _is_png(folder / "reduction.png")

    def test_frames_pair(self, tmp_path):
        folder = _dataset(tmp_path / "lens", _record(frame_products=True))
        rec = json.loads((folder / "reduction.json").read_text())
        rec["frames"] = {"n_chips_written": 1, "n_frames_with_psf": 1, "manifest": "frames/manifest.json",
                         "max_registration_residual_px": 0.05}
        (folder / "reduction.json").write_text(json.dumps(rec))
        chip = folder / "frames" / "a_chip1"
        chip.mkdir(parents=True)
        fits.PrimaryHDU(_gauss((41, 41), 3.0)).writeto(chip / "data.fits")
        fits.PrimaryHDU(_gauss((41, 41), 1.2)).writeto(chip / "psf_full.fits")
        manifest = {"target": {"name": "lens"}, "native_scale": 0.05, "data_units": "ELECTRONS/S",
                    "frames": [{"dir": "a_chip1", "source_file": "a_flc.fits", "exptime": 500.0,
                                "registration": {"residual_dx_px": 0.0, "residual_dy_px": 0.0,
                                                 "residual_reliable": True},
                                "psf": {"method": "epsf-tier1", "n_stars_used": 12}}]}
        (folder / "frames" / "manifest.json").write_text(json.dumps(manifest))
        written = autoreduce.report(folder)
        assert set(written) == {"png", "md", "frames_png", "frames_md"}
        assert _is_png(folder / "frames" / "reduction.png")
        fmd = (folder / "frames" / "reduction.md").read_text()
        assert "a_chip1" in fmd and "epsf-tier1" in fmd
        assert "frames/reduction.md" in (folder / "reduction.md").read_text()

    @pytest.mark.parametrize("instrument, filter_name", [("wfc3_ir", "F160W"), ("acs_wfc", "F814W")])
    def test_each_report_shows_the_row_of_its_own_product(self, instrument, filter_name):
        record = {"instrument": instrument, "target": {"name": "lens", "filter_name": filter_name}}
        frames = text_mod.build_frames_markdown(record, {})
        mosaic = "\n".join(text_mod._maturity_section(record))
        for text, product, other in ((frames, "exposures", "mosaic"), (mosaic, "mosaic", "exposures")):
            (row,) = autoreduce.maturity(instrument=text_mod.MATURITY_INSTRUMENT[instrument],
                                         filter=filter_name, product=product)
            assert f"/ {filter_name} / {product}**" in text and f"/ {filter_name} / {other}**" not in text
            assert row.bar1_stars.label in text and row.bar1_stars.note in text

    def test_frames_without_a_record_claim_no_maturity(self):
        assert "How far this kind" not in text_mod.build_frames_markdown({}, {"target": {"name": "lens"}})

    def test_kept_work_is_listed(self, tmp_path):
        folder = _dataset(tmp_path / "lens", _record(keep_work=True))
        (folder / "work").mkdir()
        (folder / "work" / "lens_drc_wht.fits").write_bytes(b"x" * 10)
        autoreduce.report(folder, png=False)
        md = (folder / "reduction.md").read_text()
        assert "`work/` is kept" in md and "lens_drc_wht.fits" in md

    def test_star_headline_labels(self):
        assert text_mod.star_headline(None)["recorded"] is False
        assert "skipped" in text_mod.star_headline({"skipped": "validate_stars=False"})["why"]
        assert "failed" in text_mod.star_headline({"error": "boom"})["why"]


class TestPipeline:
    def _run(self, monkeypatch, tmp_path, report_fn=None, **spec_kwargs):
        from autoreduce import pipeline as pipeline_mod

        def fake_combine(ctx):
            ctx.work_dir.joinpath("lens_drc_sci.fits").write_bytes(b"intermediate")
            ctx.record["drizzle"] = {"single_exposure_branch": False}
            return np.ones(SHAPE), _header(), np.ones(SHAPE), 100.0

        for stage in ("_acquire", "_align", "_ground_prepare", "_inject", "_record_exposure_state",
                      "_validate"):
            monkeypatch.setattr(pipeline_mod, stage, lambda *a, **k: None)
        monkeypatch.setattr(pipeline_mod, "_combine", fake_combine)
        monkeypatch.setattr(pipeline_mod, "_noise", lambda ctx, *a: np.full(SHAPE, 0.01))
        monkeypatch.setattr(pipeline_mod, "_psf", lambda ctx, *a: (_gauss((21, 21), 1.5), _gauss((61, 61), 1.5)))

        def fake_package(ctx, sci, header, wht, noise, psf, psf_full):
            fits.PrimaryHDU(sci, header=header).writeto(ctx.out_dir / "data.fits", overwrite=True)
            fits.PrimaryHDU(noise, header=header).writeto(ctx.out_dir / "noise_map.fits", overwrite=True)
            fits.PrimaryHDU(wht, header=header).writeto(ctx.out_dir / "weight.fits", overwrite=True)
            ctx.record["package"] = {"products": ["data.fits", "weight.fits"], "pixel_scale": SCALE}

        monkeypatch.setattr(pipeline_mod, "_package", fake_package)
        monkeypatch.setattr(pipeline_mod, "_evict", lambda *a, **k: None)
        if report_fn is not None:
            # sys.modules: the ``autoreduce.report`` attribute is the function.
            monkeypatch.setattr(sys.modules["autoreduce.report"], "report", report_fn)
        spec = TargetSpec(name="lens", ra=RA, dec=DEC, final_scale=SCALE, **spec_kwargs)
        record = pipeline_mod.reduce_target(spec, cache_root=tmp_path / "cache", output_root=tmp_path / "out")
        return tmp_path / "out" / "lens", record

    def test_pair_written_and_work_removed(self, monkeypatch, tmp_path):
        out, record = self._run(monkeypatch, tmp_path)
        assert (out / "reduction.png").exists() and (out / "reduction.md").exists()
        assert not (out / "work").exists()
        saved = json.loads((out / "reduction.json").read_text())
        assert saved["report"]["files"] == ["reduction.md", "reduction.png"]
        assert "is deleted once the reduction finishes" in (out / "reduction.md").read_text()
        # The HST default PSF route is resolved and its source recorded (#117).
        assert saved["target"]["psf_backend"] == "stdpsf" and saved["psf_backend_source"] == "adapter"

    def test_regenerated_report_reads_weight_fits(self, monkeypatch, tmp_path):
        from autoreduce.report import sheet as sheet_mod

        out, _ = self._run(monkeypatch, tmp_path)
        assert not (out / "work").exists()
        titles = []
        original = sheet_mod.empty_panel
        monkeypatch.setattr(sheet_mod, "empty_panel",
                            lambda ax, title, message: (titles.append(title), original(ax, title, message)))
        autoreduce.report(out)
        assert "weight / coverage" not in titles

    def test_keep_work(self, monkeypatch, tmp_path):
        out, _ = self._run(monkeypatch, tmp_path, keep_work=True)
        assert (out / "work" / "lens_drc_sci.fits").exists()
        assert "lens_drc_sci.fits" in (out / "reduction.md").read_text()

    def test_report_failure_recorded_not_raised(self, monkeypatch, tmp_path):
        def boom(*a, **k):
            raise RuntimeError("sheet exploded")

        out, record = self._run(monkeypatch, tmp_path, report_fn=boom)
        saved = json.loads((out / "reduction.json").read_text())
        assert saved["report"]["error"] == "RuntimeError: sheet exploded"
        assert "traceback" in saved["report"]
        assert (out / "data.fits").exists()


def test_import_does_not_load_matplotlib():
    code = "import sys, autoreduce; assert callable(autoreduce.report); print('matplotlib' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_exposure_footprints(tmp_path):
    from autoreduce.package.provenance import exposure_footprints

    h = _header()
    hdul = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.zeros(SHAPE), header=h, name="SCI", ver=1)])
    hdul.writeto(tmp_path / "x_flc.fits")
    fps = exposure_footprints([tmp_path / "x_flc.fits"])
    assert fps[0]["file"] == "x_flc.fits" and fps[0]["extver"] == 1
    assert len(fps[0]["corners_radec"]) == 4


def test_package_writes_weight_fits_on_the_data_grid(tmp_path):
    from autoreduce import instruments
    from autoreduce import pipeline as pipeline_mod

    big = (101, 101)
    w = WCS(naxis=2)
    w.wcs.crpix = [(big[1] + 1) / 2, (big[0] + 1) / 2]
    w.wcs.crval = [RA, DEC]
    w.wcs.cdelt = [-0.065 / 3600, 0.065 / 3600]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    header = w.to_header()
    header["BUNIT"] = "ELECTRONS/S"
    rng = np.random.default_rng(2)
    sci = rng.normal(0, 0.01, big)
    wht = 1000.0 + rng.normal(0, 10, big)
    noise = np.full(big, 0.01)
    spec = TargetSpec(name="lens", ra=RA, dec=DEC, instrument="wfc3_ir", filter_name="F160W",
                      final_scale=0.065, cutout_shape=SHAPE)
    out = tmp_path / "lens"
    out.mkdir()
    ctx = pipeline_mod._StageContext(spec=spec, adapter=instruments.get("wfc3_ir"), cache=None,
                                     out_dir=out, work_dir=out / "work")
    ctx.record["drizzle"] = {"drizzle_kwargs": {"final_wht_type": "IVM"}}
    pipeline_mod._package(ctx, sci, header, wht, noise, _gauss((21, 21), 1.5), _gauss((61, 61), 1.5))
    data_h = fits.getheader(out / "data.fits")
    weight, weight_h = fits.getdata(out / "weight.fits", header=True)
    assert weight.shape == fits.getdata(out / "data.fits").shape == SHAPE
    for key in ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "PC1_1", "PC2_2", "CDELT1", "CDELT2"):
        if key in data_h:
            assert weight_h[key] == data_h[key], key
    assert "BUNIT" not in weight_h and weight_h["WHTTYPE"] == "IVM"
    assert "weight.fits" in ctx.record["package"]["products"]
    assert ctx.record["sky_frame"]["wcs_products"] == ["data.fits", "noise_map.fits", "weight.fits"]
    assert ctx.record["sky_frame"]["hdus_agree"] is True
    assert np.allclose(weight, 1000.0, rtol=0.1)


@pytest.mark.parametrize("drizzle, expected, comment", [
    # JWST: no drizzle_kwargs
    ({"weight_type": "IVM", "resample_kwargs": {"pixel_scale": 0.03}}, "IVM",
     "combine weight: inverse variance"),
    # Keck NIRC2
    ({"weight_type": "INV_BKG_VAR", "nirc2_kwargs": {"kernel": "square"}}, "INV_BKG_VAR",
     "combine weight: inverse background variance"),
    # a record from before weight_type
    ({"drizzle_kwargs": {"final_wht_type": "IVM"}}, "IVM", "combine weight: inverse variance"),
    ({"weight_type": "EXP"}, "EXP", "combine weight type"),
])
def test_weight_fits_names_every_backends_weight_type(tmp_path, drizzle, expected, comment):
    """Finding 17: WHTTYPE comes from the backend-independent drizzle.weight_type,
    and its comment reaches the file whole (a FITS card is 80 characters)."""
    from autoreduce import instruments
    from autoreduce import pipeline as pipeline_mod

    big = (101, 101)
    rng = np.random.default_rng(2)
    w = WCS(naxis=2)
    w.wcs.crpix = [51.0, 51.0]
    w.wcs.crval = [RA, DEC]
    w.wcs.cdelt = [-0.065 / 3600, 0.065 / 3600]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    header = w.to_header()
    header["BUNIT"] = "ELECTRONS/S"
    sci = rng.normal(0, 1, big)
    spec = TargetSpec(name="lens", ra=RA, dec=DEC, instrument="wfc3_ir", filter_name="F160W",
                      final_scale=0.065, cutout_shape=SHAPE)
    out = tmp_path / "lens"
    out.mkdir()
    ctx = pipeline_mod._StageContext(spec=spec, adapter=instruments.get("wfc3_ir"), cache=None,
                                     out_dir=out, work_dir=out / "work")
    ctx.record["drizzle"] = dict(drizzle)
    pipeline_mod._package(ctx, sci, header, np.full(big, 1000.0), np.full(big, 0.01),
                          _gauss((21, 21), 1.5), _gauss((61, 61), 1.5))
    weight_h = fits.getheader(out / "weight.fits")
    assert weight_h["WHTTYPE"] == expected
    assert weight_h.comments["WHTTYPE"] == comment


def test_combine_provenance_records_the_weight_type():
    from autoreduce import instruments
    from autoreduce.drizzle._common import combine_provenance

    spec = TargetSpec(name="x", ra=RA, dec=DEC, instrument="wfc3_ir")
    args = (spec, instruments.get("wfc3_ir"), [], np.ones((5, 5)), "k", {})
    assert combine_provenance(*args, weight_type="IVM")["weight_type"] == "IVM"
    assert combine_provenance(*args)["weight_type"] == "unknown"


def test_snr_norm_keeps_sky_and_bright_structure():
    from autoreduce.report.sheet import snr_display, snr_norm

    snr = np.concatenate([np.random.default_rng(3).normal(0, 1, 10000), np.linspace(10, 400, 200)])
    norm, ticks = snr_norm(snr)
    # From 0 (negatives shown as 0) to the 99.5th percentile; no negative ticks.
    assert norm.vmin == 0.0
    assert norm.vmax == pytest.approx(np.percentile(snr_display(snr), 99.5))
    assert ticks[:4] == [0, 3, 5, 10] and min(ticks) == 0
    shown = snr_display(np.array([-5.0, -0.1, 0.0, 2.0, np.nan]))
    assert np.array_equal(shown[:4], [0.0, 0.0, 0.0, 2.0]) and np.isnan(shown[4])
    # Sky noise (S/N ~ 1) and the arc (S/N ~ 20 against 100) map to distinct colours.
    assert abs(norm(1.0) - norm(0.0)) > 0.02 and abs(norm(20.0) - norm(100.0)) > 0.05

def _footprint_axes(record, data_header=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from autoreduce.report.sheet import _footprints

    fig, ax = plt.subplots()
    _footprints(ax, record, data_header)
    fig.canvas.draw()
    return fig, ax


def test_footprints_put_east_to_the_left():
    """Finding 8: a chip east of the target (larger RA) is drawn left of it."""
    import matplotlib.pyplot as plt

    rec = _record()
    rec["acquire"]["exposure_footprints"] = [
        {"file": "east_flc.fits", "extver": 1,
         "corners_radec": [[RA + 0.01, DEC - 0.005], [RA + 0.02, DEC - 0.005],
                           [RA + 0.02, DEC + 0.005], [RA + 0.01, DEC + 0.005]]}]
    fig, ax = _footprint_axes(rec)
    chip = ax.patches[0].get_path().vertices
    chip_display_x = ax.transData.transform(chip)[:, 0].mean()
    target_display_x = ax.transData.transform([[0.0, 0.0]])[0, 0]
    assert chip_display_x < target_display_x
    plt.close(fig)


def test_footprints_wrap_safe_and_rectangular_cutout():
    import matplotlib.pyplot as plt

    from autoreduce.report.sheet import tangent_offsets_arcmin

    east, north = tangent_offsets_arcmin([359.99, 0.01], [0.0, 0.0], 0.0, 0.0)
    assert np.allclose(east, [-0.6, 0.6], atol=1e-6) and np.allclose(north, 0.0, atol=1e-9)

    rec = _record()
    rec["target"]["ra"], rec["target"]["dec"] = 0.001, DEC
    rec["acquire"]["exposure_footprints"] = [
        {"file": "a_flc.fits", "extver": 1,
         "corners_radec": [[359.99, DEC - 0.01], [0.01, DEC - 0.01], [0.01, DEC + 0.01], [359.99, DEC + 0.01]]}]
    w = WCS(naxis=2)
    w.wcs.crpix = [141.0, 76.0]
    w.wcs.crval = [0.001, DEC]
    w.wcs.cdelt = [-SCALE / 3600, SCALE / 3600]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    h = w.to_header()
    h["NAXIS"], h["NAXIS1"], h["NAXIS2"] = 2, 281, 151
    fig, ax = _footprint_axes(rec, h)
    chip = ax.patches[0].get_path().vertices
    assert np.ptp(chip[:, 0]) < 1.5  # arcmin: 0.02 deg wide, not a full revolution
    (box,) = [line for line in ax.lines if line.get_label() == "data.fits cutout"]
    bx, by = box.get_data()
    assert np.ptp(bx) == pytest.approx(281 * SCALE / 60, rel=1e-3)
    assert np.ptp(by) == pytest.approx(151 * SCALE / 60, rel=1e-3)
    plt.close(fig)


def test_in_sample_scores_are_not_called_held_out():
    """Finding 9: the chi-squared labels follow the record's held_out; skip reasons survive."""
    rec = _record()
    summ = rec["validation"]["heldout_chi2"]["summary"]
    summ.update(held_out=False, psf="the shipped kernel (this route is not rebuilt per half: stars not held out)")
    rec["validation"]["aliasing"] = {"skipped": "no exposure chip yielded a tier-1 frame ePSF"}
    rec["validation"]["native_vs_drizzled"] = {"skipped": "validate_exposures=False"}
    headline = text_mod.star_headline(rec["validation"])
    labels = [k for k, _v in headline["items"]]
    assert not any(k.startswith("Held-out") for k in labels)
    assert any(k.startswith("In-sample stars") and "bright half" in k for k in labels)
    values = dict(headline["items"])
    assert values["Aliasing test"] == "skipped: no exposure chip yielded a tier-1 frame ePSF"
    assert values["Drizzled / native residual test"] == "skipped: validate_exposures=False"
    md = text_mod.build_markdown(rec, __import__("pathlib").Path("."))
    glance = md.split("## At a glance")[1].split("##")[0]
    assert "In-sample stars" in glance and "Held-out" not in glance
    assert "in-sample score, not a held-out one" in md
    assert "Each test fits the shipped PSF" not in md


def test_route_a_rebuilt_kernel_is_distinguished_from_the_delivered_one():
    rec = _record()  # held_out=True, psf = "route A ePSF rebuilt from the build half"
    md = text_mod.build_markdown(rec, __import__("pathlib").Path("."))
    assert "Held-out stars, reduced chi-squared (bright half, median)" in md
    assert "not the delivered kernel itself" in md
    assert "Held-out stars: PSF fitted | route A ePSF rebuilt from the build half" in md


@pytest.mark.parametrize("mode, applied", [("ivm", 1.0), ("ivm_times_r", 1.0), ("empirical", 1.35)])
def test_noise_section_shows_the_applied_k(mode, applied):
    """Finding 10: the applied k and the blank-sky measurement are separate rows."""
    rec = _record()
    rec["noise"] = {"recipe": "r", "mode": mode, "background_scale": applied, "casertano_r_reference": 1.36,
                    "blank_sky": {"background_scale": 1.35, "n_blocks": 100, "sum_size_pix": 5}}
    text = "\n".join(text_mod._noise_section(rec))
    assert f"| k applied to the noise map | {text_mod._fmt(applied)} |" in text
    assert "k measured on blank sky" in text and "1.35" in text
    if mode == "empirical":
        assert "k comes from 100 blank-sky blocks" in text and "sums of pixels" in text
    else:
        assert "k comes from" not in text and "sums of pixels" not in text
        assert "diagnostic" in text


def test_stale_frames_are_not_reported_against_a_new_record(tmp_path):
    """Finding 11: a record without frames gets no frames report, and old generated frame reports go."""
    folder = _dataset(tmp_path / "lens", _record())
    (folder / "frames").mkdir()
    (folder / "frames" / "manifest.json").write_text(json.dumps({"frames": [{"dir": "old_chip1"}]}))
    (folder / "frames" / "reduction.md").write_text("previous run's frames report")
    (folder / "frames" / "reduction.png").write_bytes(b"old")
    written = autoreduce.report(folder)
    assert set(written) == {"png", "md"}
    assert not (folder / "frames" / "reduction.md").exists()
    assert not (folder / "frames" / "reduction.png").exists()
    assert (folder / "frames" / "manifest.json").exists()  # products are not the report's to delete


def test_failed_sheet_leaves_no_stale_png(tmp_path, monkeypatch):
    """Finding 11: a plotting failure never leaves the previous run's PNG beside the new Markdown."""
    from autoreduce.report import sheet as sheet_mod

    folder = _dataset(tmp_path / "lens", _record())
    (folder / "reduction.png").write_bytes(b"previous run")

    def broken(*a, **k):
        raise RuntimeError("plot failed")

    monkeypatch.setattr(sheet_mod, "build_sheet", broken)
    with pytest.raises(RuntimeError, match="plot failed"):
        autoreduce.report(folder)
    assert (folder / "reduction.md").exists()
    assert not (folder / "reduction.png").exists()
    assert not list(folder.glob(".reduction.partial*"))


def test_rerun_without_frames_archives_the_old_frames(tmp_path):
    """Finding 11: the pipeline moves an earlier run's frames/ aside (never deletes it) and records where."""
    from autoreduce import instruments
    from autoreduce import pipeline as pipeline_mod

    out = tmp_path / "lens"
    (out / "frames" / "old_chip1").mkdir(parents=True)
    (out / "frames" / "manifest.json").write_text("{}")
    spec = TargetSpec(name="lens", ra=RA, dec=DEC, instrument="wfc3_ir", filter_name="F160W", frame_products=False)
    ctx = pipeline_mod._StageContext(spec=spec, adapter=instruments.get("wfc3_ir"), cache=None,
                                     out_dir=out, work_dir=out / "work")
    ctx.record["package"] = {"products": []}
    pipeline_mod._package_frames(ctx)
    assert not (out / "frames").exists()
    moved = out / ctx.record["package"]["stale_frames_moved_to"]
    assert moved.name.startswith("frames.stale-") and (moved / "manifest.json").exists()
    assert "frames" not in ctx.record
    text = "\n".join(text_mod._package_section({"package": ctx.record["package"]}))
    assert moved.name in text and "not products of this reduction" in text


def test_acquire_section_shows_measured_sky_beside_mdrizsky():
    """PyAutoReduce#125: each chip's measured sky is reported beside the
    file's MDRIZSKY, labelled as the sky the drizzle subtracted."""
    rec = _record()
    facts = rec["acquire"]["exposure_facts"]
    facts[0]["chips"] = [{"extver": 1, "mdrizsky": 0.0956, "sky_measured": 0.5382, "sky_scatter": 0.0394,
                          "n_sky_pixels": 761233, "sky_method": "m", "bunit": "ELECTRONS/S"}]
    facts[1]["chips"] = [{"extver": 1, "mdrizsky": 0.0, "bunit": "ELECTRONS/S",
                          "sky_error": "InsufficientSkyPixelsError: too few"}]
    text = "\n".join(text_mod._acquire_section(rec))
    assert "| a_flc.fits | 1 | 0.538 | 0.0394 | 761233 | 0.0956 | ELECTRONS/S |" in text
    assert "the sky that drizzle subtracted" in text
    assert "Sky not measured: b_flc.fits chip 1: InsufficientSkyPixelsError: too few." in text


def test_acquire_section_without_sky_records_has_no_sky_table():
    text = "\n".join(text_mod._acquire_section(_record()))
    assert "measured sky" not in text
