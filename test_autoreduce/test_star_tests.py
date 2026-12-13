"""
Star tests (PyAutoReduce#108): synthetic fields with known answers.

Stars are pixel-integrated circular Gaussians (exact at any sub-pixel
position). Exposures are dithered native frames; the mosaic is an exact
square-kernel drizzle (pixfrac 1, axis-aligned, separable overlap weights)
onto a finer grid, so undersampling and the drizzle's resampling are real.
No network, no photutils, no heavy stack.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import erf

from autoreduce.validation import star_tests as st

NATIVE_DEG = 0.1 / 3600.0  # 0.1" native pixels
CRVAL = (150.0, 2.0)


# ---------------------------------------------------------------------------
# Synthetic field helpers


def _pix_integral(c, centre, sigma):
    a = (c - 0.5 - centre) / (np.sqrt(2) * sigma)
    b = (c + 0.5 - centre) / (np.sqrt(2) * sigma)
    return 0.5 * (erf(b) - erf(a))


def gaussian_image(shape, x0, y0, sigma, flux=1.0):
    """Pixel-integrated Gaussian, pixel centres at integers."""
    ys, xs = np.arange(shape[0]), np.arange(shape[1])
    return flux * np.outer(_pix_integral(ys, y0, sigma), _pix_integral(xs, x0, sigma))


class GaussModel:
    """A photutils-style model: evaluate(x, y, flux, x_0, y_0)."""

    def __init__(self, sigma):
        self.sigma = sigma

    def evaluate(self, x, y, flux, x_0, y_0):
        return flux * _pix_integral(x, x_0, self.sigma) * _pix_integral(y, y_0, self.sigma)


def _wcs(crpix, cdelt):
    from astropy.wcs import WCS

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = list(CRVAL)
    w.wcs.crpix = [crpix[0] + 1, crpix[1] + 1]
    w.wcs.cdelt = [-cdelt, cdelt]
    return w


def _overlap(n_out, scale, n_in, offset):
    """W[j, i]: length of input pixel i (native u = i + offset +- 0.5) inside output pixel j (u = j s +- s/2)."""
    j = np.arange(n_out)[:, None]
    i = np.arange(n_in)[None, :]
    lo = np.maximum((j - 0.5) * scale, i + offset - 0.5)
    hi = np.minimum((j + 0.5) * scale, i + offset + 0.5)
    return np.clip(hi - lo, 0, None)


U0 = 32.0  # tangent point in native-frame units


def make_field(sigma, star_uv, flux=2e4, sky_sigma=1.0, n_nat=64, scale=0.5, seed=1,
               offsets=((0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5))):
    """Dithered exposures + exact drizzle. Star positions ``star_uv`` in native-frame units."""
    rng = np.random.default_rng(seed)
    exposures, num, den, vnum = [], 0.0, 0.0, 0.0
    n_out = int(round(n_nat / scale))
    for k, (ox, oy) in enumerate(offsets):
        img = np.zeros((n_nat, n_nat))
        for (u, v) in star_uv:
            img += gaussian_image(img.shape, u - ox, v - oy, sigma, flux)
        var = sky_sigma ** 2 + np.clip(img, 0, None) / 50.0  # gain-like Poisson term
        noisy = img + rng.normal(size=img.shape) * np.sqrt(var)
        wcs = _wcs((U0 - ox, U0 - oy), NATIVE_DEG)
        exposures.append(st.Image(name=f"exp{k}_1", sci=noisy, var=var, bad=np.zeros(img.shape, bool),
                                  wcs=wcs))
        wy, wx = _overlap(n_out, scale, n_nat, oy), _overlap(n_out, scale, n_nat, ox)
        num = num + wy @ noisy @ wx.T
        vnum = vnum + wy ** 2 @ var @ (wx ** 2).T
        den = den + wy @ np.ones_like(noisy) @ wx.T
    with np.errstate(invalid="ignore", divide="ignore"):
        sci = num / den
        mvar = vnum / den ** 2
    # Mosaic values are per native-pixel area: scale flux density to output pixels.
    sci, mvar = sci * scale ** 2, mvar * scale ** 4
    mos_wcs = _wcs((U0 / scale, U0 / scale), NATIVE_DEG * scale)
    mosaic = st.Image(name="drizzle", sci=sci, var=mvar, bad=~np.isfinite(sci) | ~(den > 0), wcs=mos_wcs)
    return exposures, mosaic, offsets


def drizzled_kernel(sigma, offsets, scale=0.5, n_nat=64, half=12):
    """The PSF drizzled exactly like the stars, at an output pixel centre (the 'lens' kernel)."""
    n_out = int(round(n_nat / scale))
    jc = n_out // 2
    u = jc * scale
    num, den = 0.0, 0.0
    for (ox, oy) in offsets:
        img = gaussian_image((n_nat, n_nat), u - ox, u - oy, sigma)
        wy, wx = _overlap(n_out, scale, n_nat, oy), _overlap(n_out, scale, n_nat, ox)
        num = num + wy @ img @ wx.T
        den = den + wy @ np.ones_like(img) @ wx.T
    k = (num / den)[jc - half: jc + half + 1, jc - half: jc + half + 1]
    return k / k.sum()


def radec_of(star_uv):
    w = _wcs((U0, U0), NATIVE_DEG)
    return np.asarray(w.all_pix2world(np.asarray(star_uv, float), 0))


STARS = [(12.3, 14.7), (40.6, 12.2), (20.15, 45.4), (47.8, 41.9), (31.45, 26.05), (14.9, 30.35)]


# ---------------------------------------------------------------------------
# fit_star


@pytest.mark.parametrize("shift", [(0.0, 0.0), (0.3, -0.2), (-0.45, 0.41)])
def test_fit_star_recovers_known_subpixel_shift_and_flux(shift):
    sigma, half = 1.0, 10
    x0, y0 = half + shift[0], half + shift[1]
    data = gaussian_image((21, 21), x0, y0, sigma, flux=1000.0) + 3.0
    model = GaussModel(sigma)
    stamp = SimpleNamespace(grid=np.meshgrid(np.arange(21.0), np.arange(21.0)))

    def render(dx, dy):
        xx, yy = stamp.grid
        return model.evaluate(xx, yy, 1.0, half + dx, half + dy)

    fit = st.fit_star(data, np.ones_like(data), render, centre=(half, half), r_fit=8)
    assert fit["dx"] == pytest.approx(shift[0], abs=1e-4)
    assert fit["dy"] == pytest.approx(shift[1], abs=1e-4)
    assert fit["flux"] == pytest.approx(1000.0, rel=1e-4)
    assert fit["bkg"] == pytest.approx(3.0, abs=1e-3)
    assert fit["core_rms_frac"] < 1e-5


def test_fit_star_core_rms_of_a_known_residual():
    """A known core defect reads back as its RMS fraction of the peak."""
    sigma, half = 1.5, 10
    data = gaussian_image((21, 21), half, half, sigma, flux=1000.0)
    defect = np.zeros_like(data)
    defect[half, half] = 0.05 * data.max()
    xx, yy = np.meshgrid(np.arange(21.0), np.arange(21.0))
    fit = st.fit_star(data + defect, np.ones_like(data),
                      lambda dx, dy: GaussModel(sigma).evaluate(xx, yy, 1.0, half, half),
                      centre=(half, half), r_fit=8, free_shift=False, background=False)
    n_core = int((np.hypot(xx - half, yy - half) <= 2).sum())
    # The flux absorbs a little of the defect; the residual stays ~ defect / sqrt(n_core).
    assert fit["core_rms_frac"] == pytest.approx(0.05 / np.sqrt(n_core), rel=0.25)


def test_fit_star_reduced_chi2_is_over_the_fit_region():
    """#111 Astra finding 12: dof = fit-region pixels - parameters; the core
    statistic is per pixel and labelled as such."""
    sigma, half = 1.0, 10
    rng = np.random.default_rng(4)
    shape = (2 * half + 1,) * 2
    truth = gaussian_image(shape, half + 0.2, half - 0.1, sigma, 5e3) + 3.0
    var = np.full(shape, 4.0) + truth / 10.0
    data = truth + rng.normal(size=shape) * np.sqrt(var)

    def render(dx, dy):
        return gaussian_image(shape, half + dx, half + dy, sigma)

    fit = st.fit_star(data, var, render, centre=(half, half), r_fit=st.R_FIT_NATIVE,
                      r_chi2=2 * st.R_CORE_NATIVE)
    used = fit["used"]
    chi = (fit["resid"] ** 2 / var)
    assert fit["chi2_nu"] == pytest.approx(chi[used].sum() / (used.sum() - 4))
    yy, xx = np.indices(shape)
    core = used & (np.hypot(xx - half, yy - half) <= 2 * st.R_CORE_NATIVE)
    assert fit["core_chi2_per_pixel"] == pytest.approx(chi[core].mean())
    assert "core_chi2_per_pixel" not in st.fit_star(data, var, render, centre=(half, half))


def test_fit_star_rejects_holed_core():
    data = gaussian_image((21, 21), 10, 10, 1.0, 1000.0)
    bad = np.zeros(data.shape, bool)
    bad[10, 11] = True
    xx, yy = np.meshgrid(np.arange(21.0), np.arange(21.0))
    assert st.fit_star(data, np.ones_like(data), lambda dx, dy: GaussModel(1.0).evaluate(xx, yy, 1, 10 + dx, 10 + dy),
                       centre=(10, 10), bad=bad, r_fit=8) is None


def test_kernel_psf_places_kernel_at_subpixel_position():
    sigma = 2.0
    k = gaussian_image((41, 41), 20, 20, sigma)
    psf = st.kernel_psf(k)
    img = st.Image(name="m", sci=np.zeros((50, 50)), var=np.ones((50, 50)), bad=np.zeros((50, 50), bool))
    stamp = img.stamp(25.3, 24.6, 8)
    out = psf(stamp, 25.3, 24.6, 0.1, -0.2)
    truth = gaussian_image((17, 17), 25.4 - stamp.ix + 8, 24.4 - stamp.iy + 8, sigma)
    assert np.abs(out - truth).max() < 2e-3 * truth.max()


# ---------------------------------------------------------------------------
# pixels per FWHM


def test_pixels_per_fwhm_in_native_pixels():
    # Gaussian sigma 1.1 kernel px at 0.05"/px; native 0.1": FWHM ~ 2.59 kernel px = 1.30 native px.
    k = gaussian_image((31, 31), 15, 15, 1.1)
    out = st.pixels_per_fwhm(k, pixel_scale=0.05, native_scale=0.1)
    expected = 2.3548 * np.sqrt(1.1 ** 2 + 1 / 12) * 0.05 / 0.1
    assert out["pixels_per_fwhm"] == pytest.approx(expected, rel=0.08)
    assert out["native_pixel_scale"] == 0.1


# ---------------------------------------------------------------------------
# (a) aliasing


# Irregular sub-pixel dithers drizzled at the native scale with pixfrac 1 (the
# F160W 0.13" pf1.0 variant): every output pixel has the same overlap pattern,
# so the drizzle is shift-invariant and only sampling can make it alias.
IRREGULAR = ((0.0, 0.0), (0.13, 0.41), (0.62, 0.08), (0.37, 0.71))


def _aliasing(sigma, seed=3):
    exposures, mosaic, offsets = make_field(sigma, STARS, seed=seed, scale=1.0, offsets=IRREGULAR)
    kernel = drizzled_kernel(sigma, offsets, scale=1.0)
    return st.aliasing_test(exposures, mosaic, radec_of(STARS), st.model_psf(GaussModel(sigma)),
                            st.kernel_psf(kernel), native_scale=0.1, mosaic_scale=0.1,
                            exposure_margin=2)


def test_aliasing_undersampled_drizzle_core_worse_than_exposures():
    sigma = 1.3 / 2.3548  # 1.3 native pixels per FWHM, like WFC3/IR F160W
    res = _aliasing(sigma)
    assert res["summary"]["headline"] == "common"
    for s in (res["summary"]["common"], res["summary"]["pooled"]):
        assert s["exposures"]["n_stars"] == len(STARS)
        assert s["drizzle"]["n_stars"] == len(STARS)
        assert s["drizzle"]["core_rms_frac"] > 3 * s["exposures"]["core_rms_frac"]
        assert s["drizzle"]["core_rms_frac"] > 0.01
        assert s["exposures"]["chi2_nu"] < 2.0
        assert s["exposures"]["core_chi2_per_pixel"] is not None
    assert res["summary"]["common"]["n_common"] == len(STARS)


def test_aliasing_well_sampled_drizzle_is_clean():
    sigma = 3.0 / 2.3548  # 3 native pixels per FWHM
    res = _aliasing(sigma)
    for s in (res["summary"]["common"], res["summary"]["pooled"]):
        assert s["drizzle"]["core_rms_frac"] < 1.5 * s["exposures"]["core_rms_frac"]
        assert s["drizzle"]["core_rms_frac"] < 0.005


def test_aliasing_without_exposures_records_skip():
    sigma = 2.0
    _exp, mosaic, offsets = make_field(sigma, STARS)
    res = st.aliasing_test(None, mosaic, radec_of(STARS), None, st.kernel_psf(drizzled_kernel(sigma, offsets)),
                           native_scale=0.1, mosaic_scale=0.05)
    assert res["summary"]["pooled"]["exposures"] == {"skipped": "no calibrated exposures"}
    assert res["summary"]["common"] == {"skipped": "no calibrated exposures"}
    assert res["summary"]["pooled"]["drizzle"]["n_stars"] == len(STARS)
    assert any(k.startswith("aliasing/drizzle/") for k in res["stamps"])


def test_aliasing_common_stars_show_no_spurious_improvement():
    """
    Astra finding 6 (PyAutoReduce#113): a badly fitted star (a close
    companion the PSF cannot model) with four exposure fits and a masked
    drizzle core, plus a clean star fitted on both. Pooled, the drizzle side
    holds only the clean star and the exposure side is half bad rows: a
    spurious improvement. On the common star the two sides agree.
    """
    sigma = 3.0 / 2.3548  # well sampled: the drizzle itself adds no error
    stars = [(20.0, 20.0), (44.0, 44.0)]
    exposures, mosaic, offsets = make_field(sigma, stars, seed=4, scale=1.0, offsets=IRREGULAR)
    companion = [(20.0 + 1.5, 20.0 + 0.5)]
    for (ox, oy), im in zip(offsets, exposures):
        for (u, v) in companion:
            im.sci += gaussian_image(im.sci.shape, u - ox, v - oy, sigma, 0.6 * 2e4)
    (bx, by), = mosaic.world_to_pixel(*radec_of(stars[:1]).T)
    mosaic.bad[int(round(by)) - 1: int(round(by)) + 2, int(round(bx)) - 1: int(round(bx)) + 2] = True
    res = st.aliasing_test(exposures, mosaic, radec_of(stars), st.model_psf(GaussModel(sigma)),
                           st.kernel_psf(drizzled_kernel(sigma, offsets, scale=1.0)), native_scale=0.1,
                           mosaic_scale=0.1, star_ids=["bad", "clean"], exposure_margin=2)
    exp_stars = {r["star"] for r in res["rows"] if r["kind"] == "exposure"}
    drz_stars = {r["star"] for r in res["rows"] if r["kind"] == "drizzle"}
    assert exp_stars == {"bad", "clean"} and drz_stars == {"clean"}
    pooled, common = res["summary"]["pooled"], res["summary"]["common"]
    assert pooled["exposures"]["n_rows"] == 8 and pooled["drizzle"]["n_stars"] == 1
    assert common["n_common"] == 1 and common["n_exposure_only"] == 1
    assert common["exposures"]["n_rows"] == 4
    clean = [r["core_rms_frac"] for r in res["rows"] if r["kind"] == "exposure" and r["star"] == "clean"]
    assert common["exposures"]["core_rms_frac"] == pytest.approx(np.median(clean))
    # Common: the drizzle only averages the noise of four exposures (about 1/2).
    ratio = common["core_rms_ratio_drizzle_over_exposures"]
    assert 0.3 < ratio < 1.0
    # Pooled: the bad star's exposure rows make the drizzle look far better.
    assert pooled["core_rms_ratio_drizzle_over_exposures"] < 0.2 * ratio
    assert common["median_per_star_core_rms_ratio"] == pytest.approx(
        common["core_rms_ratio_drizzle_over_exposures"])


def test_aliasing_common_aggregates_each_star_before_the_median():
    """A star with many exposures counts once on the common exposure side."""
    rows = ([{"star": "a", "kind": "exposure", "core_rms_frac": 0.01}] * 5
            + [{"star": "b", "kind": "exposure", "core_rms_frac": 0.05}]
            + [{"star": "c", "kind": "exposure", "core_rms_frac": 0.09}]
            + [{"star": s, "kind": "drizzle", "core_rms_frac": 0.03} for s in ("a", "b", "c", "d")])
    common = st.aliasing_common_summary(rows)
    pooled = st.aliasing_pooled_summary(rows)
    assert common["exposures"]["core_rms_frac"] == pytest.approx(0.05)
    assert pooled["exposures"]["core_rms_frac"] == pytest.approx(0.01)
    assert common["n_common"] == 3 and common["n_drizzle_only"] == 1
    assert pooled["drizzle"]["n_stars"] == 4


# ---------------------------------------------------------------------------
# (b) held-out chi-squared


def _star_field(sigma, n=24, seed=5, size=220, flux_range=(3e3, 3e4)):
    rng = np.random.default_rng(seed)
    xy, img = [], np.zeros((size, size))
    while len(xy) < n:
        p = rng.uniform(15, size - 15, 2)
        if all(np.hypot(*(p - q)) > 20 for q in xy):
            xy.append(p)
    for (x, y) in xy:
        img += gaussian_image(img.shape, x, y, sigma, rng.uniform(*flux_range))
    var = 4.0 + img / 10.0
    sci = img + rng.normal(size=img.shape) * np.sqrt(var)
    return st.Image(name="drizzle", sci=sci, var=var, bad=np.zeros(img.shape, bool)), np.asarray(xy)


def test_heldout_chi2_true_psf_near_one_wrong_psf_above():
    sigma = 1.8
    mosaic, xy = _star_field(sigma)
    true_k = gaussian_image((41, 41), 20, 20, sigma)
    wrong_k = gaussian_image((41, 41), 20, 20, 1.25 * sigma)
    seen = []

    def build_true(idx):
        seen.append(set(idx.tolist()))
        return st.kernel_psf(true_k)

    good = st.heldout_chi2(mosaic, xy, build_true)
    bad = st.heldout_chi2(mosaic, xy, lambda idx: st.kernel_psf(wrong_k))
    assert good["summary"]["n_scored"] == len(xy) // 2
    assert good["summary"]["chi2_nu"]["median"] == pytest.approx(1.0, abs=0.2)
    assert bad["summary"]["chi2_nu"]["median"] > 2.0
    assert bad["summary"]["chi2_nu_bright_half"]["median"] > good["summary"]["chi2_nu_bright_half"]["median"]
    # The build half never contains a held-out star.
    idx_a, idx_b = st.heldout_split(xy[:, 0])
    assert seen[0] == set(idx_a.tolist()) and not seen[0] & set(idx_b.tolist())


def test_heldout_split_alternates_in_x():
    a, b = st.heldout_split([5.0, 1.0, 3.0, 2.0, 4.0])
    assert a.tolist() == [1, 2, 0] and b.tolist() == [3, 4]


# ---------------------------------------------------------------------------
# (c) native vs drizzled


def test_native_vs_drizzled_ratio_true_psf_below_one_wrong_drizzled_psf_above():
    # Well-sampled field on the shift-invariant native-scale drizzle: the true
    # PSF leaves only noise, which the drizzle averages down (ratio < 1); a
    # drizzled kernel 20% too broad leaves model error (ratio >> 1).
    sigma = 1.6
    exposures, mosaic, offsets = make_field(sigma, STARS, flux=5e4, scale=1.0, offsets=IRREGULAR)
    radec = radec_of(STARS)
    native = st.model_psf(GaussModel(sigma))
    good = st.native_vs_drizzled_ratio(exposures, mosaic, radec, native,
                                       st.kernel_psf(drizzled_kernel(sigma, offsets, scale=1.0)))
    wrong = st.native_vs_drizzled_ratio(exposures, mosaic, radec, native,
                                        st.kernel_psf(drizzled_kernel(1.2 * sigma, offsets, scale=1.0)))
    assert good["summary"]["n_stars"] == len(STARS)
    assert good["summary"]["median_ratio_drizzled_over_native"] < 1.0
    assert wrong["summary"]["median_ratio_drizzled_over_native"] > 1.0
    assert all(r["n_exposures"] == 4 for r in good["rows"])


def _same_residual_on_two_grids(sigma=1.2, amp=0.02, flux=1e4):
    """
    One exposure (0.1" pixels) and a "drizzle" at half the scale (0.05") of
    the same sky: pixel-integrated Gaussian stars plus one residual field,
    nonzero only in each star's central 3 x 3 native pixels and split
    equally over the 2 x 2 output pixels of each native pixel. Noise-free.
    No real change between the grids (PyAutoReduce#113, Astra finding 5).
    """
    n = 64
    stars = [(20.0, 20.0), (44.0, 20.0), (20.0, 44.0), (44.0, 44.0)]
    pattern = amp * flux * np.array([[0.25, -0.5, 0.25], [-0.5, 1.0, -0.5], [0.25, -0.5, 0.25]])
    nat = np.zeros((n, n))
    resid = np.zeros((n, n))
    fine = np.zeros((2 * n, 2 * n))
    for (u, v) in stars:
        nat += gaussian_image(nat.shape, u, v, sigma, flux)
        # Native pixel i covers fine pixels 2i, 2i + 1: native u -> fine 2u + 0.5.
        fine += gaussian_image(fine.shape, 2 * u + 0.5, 2 * v + 0.5, 2 * sigma, flux)
        iu, iv = int(u), int(v)
        resid[iv - 1: iv + 2, iu - 1: iu + 2] += pattern
    nat += resid
    fine += np.kron(resid, np.ones((2, 2))) / 4.0
    exp = st.Image(name="exp0_1", sci=nat, var=np.full(nat.shape, 1e-2), bad=np.zeros(nat.shape, bool),
                   wcs=_wcs((U0, U0), NATIVE_DEG))
    mos = st.Image(name="drizzle", sci=fine, var=np.full(fine.shape, 1e-2 / 16),
                   bad=np.zeros(fine.shape, bool), wcs=_wcs((2 * U0 + 0.5, 2 * U0 + 0.5), NATIVE_DEG / 2))
    return [exp], mos, radec_of(stars), sigma


def test_native_vs_drizzled_matched_aperture_is_scale_invariant():
    """Half the native scale, same residual on the sky: matched ~1, the old T7 ~0.5."""
    exposures, mosaic, radec, sigma = _same_residual_on_two_grids()
    res = st.native_vs_drizzled_ratio(exposures, mosaic, radec, st.model_psf(GaussModel(sigma)),
                                      st.model_psf(GaussModel(2 * sigma)), native_scale=0.1,
                                      mosaic_scale=0.05)
    s = res["summary"]
    assert s["headline"] == "ratio_matched"
    assert s["n_stars_matched"] == 4 and s["n_stars"] == 4
    assert s["ratio_matched"] == pytest.approx(1.0, abs=0.05)
    assert s["median_ratio_drizzled_over_native"] == pytest.approx(0.5, abs=0.05)
    assert s["aperture_arcsec"] == pytest.approx(0.3)
    assert s["aperture_pix"] == pytest.approx({"native": 3.0, "drizzle": 6.0})
    # Unequal scales: the T7 number is not interpreted.
    assert s["ratio_t7_equal_scale"] is None and "differs from the native" in s["ratio_t7_equal_scale_reason"]
    for r in res["rows"]:
        assert {"ratio", "ratio_matched", "R_native_matched", "R_drizzled_matched"} <= set(r)
    # Scales default to the images' WCS.
    auto = st.native_vs_drizzled_ratio(exposures, mosaic, radec, st.model_psf(GaussModel(sigma)),
                                       st.model_psf(GaussModel(2 * sigma)))
    assert auto["summary"]["pixel_scale"] == pytest.approx({"native": 0.1, "drizzle": 0.05})
    assert auto["summary"]["ratio_matched"] == pytest.approx(s["ratio_matched"])


def test_native_vs_drizzled_equal_scale_reports_t7():
    sigma = 1.6
    exposures, mosaic, offsets = make_field(sigma, STARS, flux=5e4, scale=1.0, offsets=IRREGULAR)
    res = st.native_vs_drizzled_ratio(exposures, mosaic, radec_of(STARS), st.model_psf(GaussModel(sigma)),
                                      st.kernel_psf(drizzled_kernel(sigma, offsets, scale=1.0)),
                                      native_scale=0.1, mosaic_scale=0.1)
    s = res["summary"]
    assert s["ratio_t7_equal_scale"] == s["median_ratio_drizzled_over_native"]
    assert s["ratio_t7_equal_scale_reason"] is None
    # Equal scales and the default aperture (the 7 x 7 stamp's inscribed circle):
    # matched and T7 measure nearly the same thing.
    assert s["ratio_matched"] == pytest.approx(s["ratio_t7_equal_scale"], rel=0.25)


def test_save_stamps_roundtrip(tmp_path):
    sigma = 2.0
    _exp, mosaic, offsets = make_field(sigma, STARS)
    res = st.aliasing_test(None, mosaic, radec_of(STARS), None, st.kernel_psf(drizzled_kernel(sigma, offsets)),
                           native_scale=0.1, mosaic_scale=0.05)
    n = st.save_stamps(tmp_path / "s.npz", res)
    z = np.load(tmp_path / "s.npz")
    assert n == len(STARS) and len(z.files) == 3 * n
    assert "stamps" not in st.strip_stamps(res)


# ---------------------------------------------------------------------------
# Pipeline stage


def _ctx(tmp_path, **spec_kw):
    from autoreduce import instruments
    from autoreduce import pipeline as pl
    from autoreduce.target import TargetSpec

    spec = TargetSpec(name="synthetic", ra=CRVAL[0], dec=CRVAL[1], final_scale=0.05, **spec_kw)
    ctx = pl._StageContext(spec=spec, adapter=instruments.get("acs_wfc"), cache=None,
                           out_dir=tmp_path, work_dir=tmp_path)
    ctx.record["drizzle"] = {"drizzle_kwargs": {"final_bits": 336}}
    return pl, ctx


def test_validate_stage_writes_block(tmp_path, monkeypatch):
    from astropy.table import Table

    from autoreduce.validation import star_validation

    pl, ctx = _ctx(tmp_path, psf_from_frames=True)  # shipped kernel scores held-out (no photutils rebuild)
    sigma = 2.0
    mosaic, xy = _star_field(sigma)
    header = _wcs((110, 110), NATIVE_DEG / 2).to_header()
    ctx.psf_stars = Table({"xcentroid": xy[:, 0], "ycentroid": xy[:, 1]})
    ctx.psf_star_image = mosaic.sci
    ctx.psf_star_selection = {"reference": "gaia"}
    kernel = gaussian_image((61, 61), 30, 30, sigma)
    kernel /= kernel.sum()
    pl._validate(ctx, mosaic.sci, header, np.sqrt(mosaic.var), kernel)
    block = ctx.record["validation"]
    assert set(block) >= {"pixels_per_fwhm", "heldout_chi2", "aliasing", "native_vs_drizzled", "stars_used"}
    assert len(block["stars_used"]) == len(xy)
    assert block["star_reference"] == "gaia"
    assert block["heldout_chi2"]["summary"]["held_out"] is False
    assert block["heldout_chi2"]["summary"]["chi2_nu"]["median"] == pytest.approx(1.0, abs=0.25)
    # Default: mosaic side only; the exposure side is opt-in.
    assert ctx.spec.validate_exposures is False
    skip = {"skipped": "validate_exposures=False"}
    assert block["aliasing"]["summary"]["pooled"]["exposures"] == skip
    assert block["aliasing"]["summary"]["common"] == skip
    assert block["aliasing"]["summary"]["pooled"]["drizzle"]["n_stars"] > 0
    assert block["native_vs_drizzled"] == skip
    assert block["pixels_per_fwhm"]["native"] == skip
    drz = block["pixels_per_fwhm"]["drizzled_kernel"]
    assert drz["pixels_per_fwhm"] == pytest.approx(2.3548 * np.sqrt(sigma ** 2 + 1 / 12) * 0.05 / 0.05, rel=0.1)
    assert "frame_epsf" not in block["timing_s"]
    # Star fits never inherit final_bits' acceptance of saturation (#111, finding 11).
    assert block["star_fit_dq"]["science_final_bits"] == 336
    assert block["star_fit_dq"]["ok_bits"] == 16 | 64
    assert block["aliasing"]["summary"]["exposure_ok_bits"] == 16 | 64
    assert (tmp_path / star_validation.STAMPS_FILE).exists()
    assert block["stamps_file"] == star_validation.STAMPS_FILE
    import json

    json.dumps(block)  # reduction.json-serialisable


def test_validate_stage_records_failure_and_never_raises(tmp_path, monkeypatch):
    from autoreduce.validation import star_validation

    pl, ctx = _ctx(tmp_path)
    ctx.psf_stars = []

    def boom(**kw):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(star_validation, "run_star_tests", boom)
    pl._validate(ctx, np.zeros((10, 10)), None, np.ones((10, 10)), np.ones((5, 5)))
    assert ctx.record["validation"]["error"] == "RuntimeError: synthetic failure"
    assert "traceback" in ctx.record["validation"]


def test_validate_stage_off_switch(tmp_path):
    pl, ctx = _ctx(tmp_path, validate_stars=False)
    pl._validate(ctx, None, None, None, None)
    assert ctx.record["validation"] == {"skipped": "validate_stars=False"}


def test_validate_stage_exposure_side_opt_in_without_exposures(tmp_path):
    from astropy.table import Table

    pl, ctx = _ctx(tmp_path, psf_from_frames=True, validate_exposures=True)
    mosaic, xy = _star_field(2.0)
    ctx.psf_stars = Table({"xcentroid": xy[:, 0], "ycentroid": xy[:, 1]})
    ctx.psf_star_image = mosaic.sci
    kernel = gaussian_image((61, 61), 30, 30, 2.0)
    pl._validate(ctx, mosaic.sci, _wcs((110, 110), NATIVE_DEG / 2).to_header(), np.sqrt(mosaic.var), kernel)
    block = ctx.record["validation"]
    reason = {"skipped": "no calibrated exposures available"}
    assert block["aliasing"]["summary"]["pooled"]["exposures"] == reason
    assert block["aliasing"]["summary"]["common"] == reason
    assert block["native_vs_drizzled"] == reason
    assert block["pixels_per_fwhm"]["native"] == reason


def test_native_pixels_per_fwhm_from_models():
    from autoreduce.validation import star_validation

    sigma = 1.3 / 2.3548
    out = star_validation.native_pixels_per_fwhm({"a_1": GaussModel(sigma), "b_1": GaussModel(sigma)}, 0.13)
    assert out["source"] == "frame_epsf"
    assert set(out["per_image"]) == {"a_1", "b_1"}
    # Pixel-integrated: the native FWHM includes the pixel response.
    assert out["pixels_per_fwhm"] == pytest.approx(2.3548 * np.sqrt(sigma ** 2 + 1 / 12), rel=0.12)


# ---------------------------------------------------------------------------
# Exposure identity (PyAutoReduce#111, Astra finding 1)


def _write_exposure(path, image, sigma=None, rootname=None, dq=None):
    from astropy.io import fits

    primary = fits.PrimaryHDU()
    if sigma is not None:
        primary.header["TESTSIG"] = sigma
    if rootname is not None:
        primary.header["ROOTNAME"] = rootname
    hdr = image.wcs.to_header()
    hdus = [primary,
            fits.ImageHDU(image.sci.astype(np.float32), header=hdr, name="SCI", ver=1),
            fits.ImageHDU(np.sqrt(image.var).astype(np.float32), header=hdr, name="ERR", ver=1),
            fits.ImageHDU(np.zeros(image.sci.shape, np.int16) if dq is None else dq.astype(np.int16),
                          header=hdr, name="DQ", ver=1)]
    fits.HDUList(hdus).writeto(path)
    return path


JWST_NAMES = ("jw01234001001_01101_00001_nrcb1_cal.fits", "jw01234001001_01101_00002_nrcb1_cal.fits")


def test_exposure_identity_jwst_stems_and_hst_rootname():
    from autoreduce.package.frames import exposure_identity

    assert exposure_identity(JWST_NAMES[0], {}) == "jw01234001001_01101_00001_nrcb1"
    assert exposure_identity(JWST_NAMES[1], {}) != exposure_identity(JWST_NAMES[0], {})
    assert exposure_identity("/x/jabc01abq_flc.fits", {"ROOTNAME": "JABC01ABQ "}) == "jabc01abq"
    assert exposure_identity("/x/jabc01abq_flc.fits", {}) == "jabc01abq"


def test_jwst_exposures_in_one_visit_keep_distinct_psfs_and_stamps(tmp_path, monkeypatch):
    """
    Two NIRCam exposures of one visit (no ROOTNAME, same ``jw..`` prefix),
    each with its own PSF: both get their own key, each is fitted with its own
    model, and both exposures' stamps survive. Before #111 both were keyed
    ``jw01234001001_1``: one model scored both and the stamps overwrote.
    """
    from autoreduce.psf import frame_epsf
    from autoreduce.validation import star_validation

    sigmas = (0.8, 1.6)
    paths = []
    for name, sigma, off in zip(JWST_NAMES, sigmas, ((0.0, 0.0), (0.5, 0.5))):
        (exp,), mosaic, _ = make_field(sigma, STARS, offsets=(off,), seed=11)
        paths.append(_write_exposure(tmp_path / name, exp, sigma=sigma))

    def fake_model(hdul, extver, spec, adapter):
        return GaussModel(hdul[0].header["TESTSIG"]), {"method": "test"}

    monkeypatch.setattr(frame_epsf, "frame_epsf_model", fake_model)
    radec = radec_of(STARS)
    psfs, record, models = star_validation.frame_models(paths, radec, None, None)
    keys = {"jw01234001001_01101_00001_nrcb1_1", "jw01234001001_01101_00002_nrcb1_1"}
    assert set(psfs) == keys and len(record) == 2
    assert {k: m.sigma for k, m in models.items()} == dict(zip(sorted(keys), sigmas))

    images = list(st.iter_exposure_images(paths))
    assert {im.name for im in images} == keys
    res = st.aliasing_test(images, mosaic, radec, st.per_image_psf(psfs),
                           st.kernel_psf(gaussian_image((25, 25), 12, 12, 1.0)),
                           native_scale=0.1, mosaic_scale=0.05, exposure_margin=2)
    exp_rows = [r for r in res["rows"] if r["kind"] == "exposure"]
    assert {r["image"] for r in exp_rows} == keys
    # Each exposure fitted with its own PSF: a swapped model would leave
    # chi2_nu >> 1 on one of them.
    assert max(r["chi2_nu"] for r in exp_rows) < 3.0
    for key in keys:
        assert sum(k.startswith("aliasing/exposure/") and k.endswith("/" + key) for k in res["stamps"]) == len(STARS)


def test_duplicate_exposure_identity_is_rejected(tmp_path):
    from autoreduce.validation import star_validation

    (exp,), _m, _ = make_field(1.0, STARS, offsets=((0.0, 0.0),))
    a = _write_exposure(tmp_path / "a_flc.fits", exp, rootname="jabc01abq")
    b = _write_exposure(tmp_path / "b_flc.fits", exp, rootname="JABC01ABQ")
    with pytest.raises(ValueError, match="duplicate exposure identity"):
        list(st.iter_exposure_images([a, b]))
    with pytest.raises(ValueError, match="duplicate exposure identity"):
        star_validation.frame_models([a, b], radec_of(STARS), None, None)


# ---------------------------------------------------------------------------
# Star-fitting DQ policy (PyAutoReduce#111, Astra finding 11)


@pytest.mark.parametrize("key, record, n, accepted", [
    ("acs_wfc", {"drizzle_kwargs": {"final_bits": 336}}, 4, 16 | 64),
    ("acs_wfc", None, 1, 65535 & ~(1 | 2 | 4 | 256 | 2048)),
    ("wfc3_ir", {"drizzle_kwargs": {"final_bits": 65535}}, 2, 65535 & ~(1 | 2 | 4 | 256 | 2048)),
])
def test_star_fit_dq_policy_always_excludes_saturation(key, record, n, accepted):
    from autoreduce import instruments
    from autoreduce.validation import star_validation

    adapter = instruments.get(key)
    science = star_validation.exposure_ok_bits(adapter, record, n)
    assert science & 256  # the science drizzle accepts saturated pixels here
    policy = star_validation.star_fit_dq_policy(adapter, record, n)
    assert policy["science_final_bits"] == science
    assert policy["ok_bits"] & 256 == 0
    assert policy["ok_bits"] == accepted


def test_star_fit_dq_policy_jwst_excludes_do_not_use_and_saturated():
    from autoreduce import instruments
    from autoreduce.validation import star_validation

    policy = star_validation.star_fit_dq_policy(instruments.get("nircam_sw"), None, 2)
    assert policy["ok_bits"] & 1 == 0 and policy["ok_bits"] & 2 == 0
    assert policy["ok_bits"] & 4  # JUMP_DET still rides a good pixel


def test_saturated_core_pixel_is_masked_in_star_fits(tmp_path):
    """A DQ-256 star core is masked on the exposure even though final_bits 336 accept 256."""
    from autoreduce import instruments
    from autoreduce.validation import star_validation

    sigma = 1.2
    (exp,), mosaic, offsets = make_field(sigma, STARS, offsets=((0.0, 0.0),))
    xy = exp.world_to_pixel(*radec_of(STARS).T)
    dq = np.zeros(exp.sci.shape, int)
    x0, y0 = int(round(xy[0, 0])), int(round(xy[0, 1]))
    dq[y0, x0] = 256
    path = _write_exposure(tmp_path / "jabc01abq_flc.fits", exp, rootname="jabc01abq", dq=dq)
    policy = star_validation.star_fit_dq_policy(instruments.get("acs_wfc"),
                                                {"drizzle_kwargs": {"final_bits": 336}}, 4)
    (image,) = st.iter_exposure_images([path], ok_bits=policy["ok_bits"])
    assert image.bad[y0, x0]
    model = st.model_psf(GaussModel(sigma))
    res = st.native_vs_drizzled_ratio([image], mosaic, radec_of(STARS), model,
                                      st.kernel_psf(drizzled_kernel(sigma, offsets)),
                                      star_ids=[f"s{i}" for i in range(len(STARS))])
    exp_keys = {k.split("/")[2] for k in res["stamps"] if k.startswith("ratio/exposure/")}
    assert "s0" not in exp_keys and len(exp_keys) == len(STARS) - 1


# ---------------------------------------------------------------------------
# RA wrap (PyAutoReduce#111, Astra finding 13)


def test_mean_sky_position_across_the_ra_wrap():
    m = st.mean_sky_position([(359.99999, 10.0), (0.00001, 10.0)], (0.0, 10.0))
    assert min(m[0], 360.0 - m[0]) < 1e-9 and m[1] == pytest.approx(10.0, abs=1e-9)
    m = st.mean_sky_position([(359.99999, -30.0), (0.00003, -30.00002)], (359.99999, -30.0))
    assert m[0] == pytest.approx(0.00001, abs=1e-9) and m[1] == pytest.approx(-30.00001, abs=1e-9)
    # Away from the wrap: the plain mean, to tangent-plane precision.
    m = st.mean_sky_position([(150.0, 2.0), (150.0002, 2.0001)], (150.0, 2.0))
    assert m == pytest.approx([150.0001, 2.00005], abs=1e-9)


def test_aliasing_keeps_a_star_at_ra_zero(monkeypatch):
    """A star on RA 0 whose exposure fits straddle the wrap keeps its drizzle stamp."""
    import sys

    monkeypatch.setattr(sys.modules[__name__], "CRVAL", (0.0, 2.0))
    sigma = 2.0
    stars = [(32.0, 32.0), (12.3, 14.7), (47.8, 41.9)]
    exposures, mosaic, offsets = make_field(sigma, stars, seed=2)
    radec = radec_of(stars)
    res = st.aliasing_test(exposures, mosaic, radec, st.model_psf(GaussModel(sigma)),
                           st.kernel_psf(drizzled_kernel(sigma, offsets)), native_scale=0.1,
                           mosaic_scale=0.05, star_ids=["s0", "s1", "s2"], exposure_margin=2)
    fitted_ra = []
    for im in exposures:
        for r in res["rows"]:
            if r["kind"] == "exposure" and r["star"] == "s0" and r["image"] == im.name:
                fitted_ra.append(im.pixel_to_world(r["x"] + r["dx"], r["y"] + r["dy"])[0][0])
    assert min(fitted_ra) < 1.0 and max(fitted_ra) > 359.0  # the fits straddle RA 0
    drz = {r["star"] for r in res["rows"] if r["kind"] == "drizzle"}
    assert drz == {"s0", "s1", "s2"}


def test_matched_aperture_refuses_underdetermined_fits():
    """
    Finding 14: an aperture of 0.75 output pixels (0.15" at 0.20"/px) holds
    one pixel; a four-parameter fit there is refused with a reason, never
    aggregated into ratio_matched.
    """
    exposures, mosaic, radec, sigma = _same_residual_on_two_grids()
    res = st.native_vs_drizzled_ratio(exposures, mosaic, radec, st.model_psf(GaussModel(sigma)),
                                      st.model_psf(GaussModel(2 * sigma)), native_scale=0.1,
                                      mosaic_scale=0.05, aperture_arcsec=0.0375)
    s = res["summary"]
    assert s["n_stars_matched"] == 0 and s["ratio_matched"] is None
    assert "too few for a flux, x, y, sky fit" in s["ratio_matched_skipped"]
    assert all("ratio_matched" not in r for r in res["rows"])
    from autoreduce.report.text import star_headline

    items = dict(star_headline({"native_vs_drizzled": {"summary": s}})["items"])
    assert items["Drizzled / native residual, matched aperture"].startswith("skipped: native:")


def test_matched_fit_rejects_a_failed_optimisation(monkeypatch):
    exposures, mosaic, radec, sigma = _same_residual_on_two_grids()
    real = st.fit_star

    def not_converged(*a, **k):
        out = real(*a, **k)
        if out is not None:
            out["converged"] = False
        return out

    monkeypatch.setattr(st, "fit_star", not_converged)
    res = st.native_vs_drizzled_ratio(exposures, mosaic, radec, st.model_psf(GaussModel(sigma)),
                                      st.model_psf(GaussModel(2 * sigma)), native_scale=0.1, mosaic_scale=0.05)
    assert res["summary"]["n_stars_matched"] == 0
    assert "did not converge" in res["summary"]["ratio_matched_skipped"]
