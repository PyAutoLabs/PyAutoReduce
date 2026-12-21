"""
Star tests: bar 1 of the data-reduction maturity record (PyAutoReduce#108).

Field stars are point sources, so a PSF route is judged by how well it fits
them. Three tests, promoted from the science projects that first ran them
(``Science/development/reduce_hst_f160w/scripts/star_aliasing_test.py`` and
``Science/complete/reduce_hst_f814w/scripts/t6_psf_routes.py``,
``t7_native_vs_drizzled.py``) and made instrument-general:

* :func:`aliasing_test` — fit isolated stars on each calibrated exposure
  (native pixels) and on the drizzled mosaic; core residual as a fraction of
  the fitted peak and reduced chi-squared on each. Drizzle residuals well
  above the exposure residuals, with the same PSF, mean the drizzle (not the
  PSF) is limiting: an undersampled PSF resampled from a few dithers.
* :func:`heldout_chi2` — build the PSF on half of the stars and score the
  other half (a fair test of any star-built route).
* :func:`native_vs_drizzled_ratio` — the same stars, the same PSF, fitted on
  each exposure and on the drizzle; median ratio of the fractional model
  residuals over one matched angular aperture, normalised by pixel area
  (the headline; the historical fixed-stamp T7 ratio is reported only when
  the output and native scales agree). Below 1: combining exposures removes
  per-exposure error and adds none; above 1: the combination adds PSF error.

plus :func:`pixels_per_fwhm`, the sampling fact that predicts which data
drizzle cleanly (native pixels per FWHM: ACS F814W about 1.5, WFC3/IR F160W
about 1.1).

**The PSF is an input.** Every test takes PSF callables with one signature,

    psf(stamp, x, y, dx, dy) -> unit-flux image on ``stamp``'s pixel grid

for a point source at pixel ``(x + dx, y + dy)`` of the stamp's parent image
(0-based, pixel centres at integers). :func:`kernel_psf` (one kernel, cubic
spline shifted to the star's sub-pixel position), :func:`psf_mosaic_psf` (a
PSF drizzled at each star's own position), :func:`model_psf` (an oversampled
photutils-style model evaluated at the star's position) and
:func:`per_image_psf` (a different PSF per exposure) build them, so library
routes and a caller-supplied external PSF (for example the STScI library
PSFs) run through identical fitting code.

**Known weakness of a library route (2026-12-13 control):** the frame
ePSF route is currently weak — about 105% core RMS / peak on WFC3/IR
exposures and a 6-8% fractional residual on ACS, against 1.1-1.8% for the
STScI focus-matched library PSF — so exposure-side numbers built on it
mostly measure that route. Tracked in data-reduction phase 6.

Only numpy, scipy and astropy are used here (rule R2: no modelling-stack
imports). Pipeline orchestration lives in :mod:`.star_validation`.
"""

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

# Radii in native detector pixels, as both projects used them (the
# F160W aliasing test copied them from Euclid VIS psf_star_test.py so the
# numbers compare): fit region, core and peak-residual radius.
R_FIT_NATIVE = 8.0
R_CORE_NATIVE = 2.0
R_PEAK_NATIVE = 3.0
# Aliasing stamp half-size in native pixels (21 x 21 on the exposures).
ALIASING_HALF_NATIVE = 10
# Stars count in the aliasing summary when their median exposure peak S/N
# exceeds this (the F160W project cut).
MIN_PEAK_SNR = 100.0
# Fewest usable pixels a fit accepts.
MIN_FIT_PIXELS = 30

PSF = Callable[["Stamp", float, float, float, float], np.ndarray]


# ---------------------------------------------------------------------------
# Images and stamps


@dataclass
class Image:
    """
    One image the stars are fitted on: a calibrated exposure chip or the
    drizzled mosaic.

    ``var`` is the per-pixel variance in ``sci`` units squared; ``bad`` marks
    pixels the fit must ignore. ``wcs`` is an astropy WCS that carries the
    image's full distortion (for exposures, build it with ``fobj=hdul``).
    """

    name: str
    sci: np.ndarray
    var: np.ndarray
    bad: np.ndarray
    wcs: object = None
    extver: int = 1
    header: object = None
    pixel_scale: Optional[float] = None

    def world_to_pixel(self, ra, dec) -> np.ndarray:
        """(N, 2) 0-based pixel positions, full distortion included."""
        radec = np.column_stack([np.atleast_1d(ra), np.atleast_1d(dec)]).astype(float)
        return np.asarray(self.wcs.all_world2pix(radec, 0), dtype=float)

    def pixel_to_world(self, x, y) -> np.ndarray:
        xy = np.column_stack([np.atleast_1d(x), np.atleast_1d(y)]).astype(float)
        return np.asarray(self.wcs.all_pix2world(xy, 0), dtype=float)

    def stamp(self, x: float, y: float, half: int, margin: int = 0) -> Optional["Stamp"]:
        """The ``(2 half + 1)``-square stamp on the pixel nearest ``(x, y)``, or None off the image."""
        if not (np.isfinite(x) and np.isfinite(y)):
            return None
        ix, iy = int(round(float(x))), int(round(float(y)))
        ny, nx = self.sci.shape
        if iy - half < margin or ix - half < margin or iy + half > ny - 1 - margin or ix + half > nx - 1 - margin:
            return None
        sl = np.s_[iy - half: iy + half + 1, ix - half: ix + half + 1]
        data = np.asarray(self.sci[sl], dtype=float)
        var = np.asarray(self.var[sl], dtype=float)
        bad = np.asarray(self.bad[sl], dtype=bool) | ~np.isfinite(data) | ~np.isfinite(var) | ~(var > 0)
        return Stamp(image=self.name, extver=self.extver, x=float(x), y=float(y), ix=ix, iy=iy,
                     half=half, data=data, var=var, bad=bad, header=self.header)


@dataclass
class Stamp:
    """One star's cutout: ``data``, ``var`` and ``bad`` on the image pixels ``(iy +- half, ix +- half)``."""

    image: str
    extver: int
    x: float
    y: float
    ix: int
    iy: int
    half: int
    data: np.ndarray
    var: np.ndarray
    bad: np.ndarray
    header: object = None

    @property
    def grid(self) -> Tuple[np.ndarray, np.ndarray]:
        """(xx, yy) parent-image pixel coordinates of every stamp pixel."""
        yy, xx = np.mgrid[self.iy - self.half: self.iy + self.half + 1,
                          self.ix - self.half: self.ix + self.half + 1]
        return xx.astype(float), yy.astype(float)

    @property
    def centre(self) -> Tuple[float, float]:
        """The predicted star position in stamp pixel coordinates (x, y)."""
        return self.x - self.ix + self.half, self.y - self.iy + self.half


def iter_exposure_images(paths: Iterable, ok_bits: int = 0, sci_ext: str = "SCI") -> Iterator[Image]:
    """
    Every SCI chip of every calibrated exposure, one at a time (a full ACS
    chip is ~140 MB as float64, so they are never all held at once).

    ``var = ERR**2``; ``bad`` = DQ bits outside ``ok_bits`` set, or non-finite
    data, or ERR <= 0. Exposures without ERR/DQ extensions are skipped. Chips
    are named ``<exposure identity>_<EXTVER>``
    (:func:`autoreduce.package.frames.exposure_identity`); two files with one
    identity raise ``ValueError``.
    """
    from astropy.io import fits
    from astropy.wcs import WCS, FITSFixedWarning
    import warnings

    from ..package.frames import unique_exposure_identities

    paths = list(paths)
    # One identity per exposure (ROOTNAME, or the JWST stem minus the product
    # suffix); a repeat raises rather than letting two exposures share stamps.
    roots = unique_exposure_identities(paths)
    for path, root in zip(paths, roots):
        with fits.open(path) as hdul, warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            extvers = [int(h.ver) for h in hdul if h.name == sci_ext]
            for extver in extvers:
                try:
                    err = np.asarray(hdul["ERR", extver].data, dtype=float)
                    dq = np.asarray(hdul["DQ", extver].data).astype(np.int64)
                except KeyError:
                    continue
                sci = np.asarray(hdul[sci_ext, extver].data, dtype=float)
                hdr = hdul[sci_ext, extver].header
                bad = ((dq & ~np.int64(ok_bits)) != 0) | ~np.isfinite(sci) | ~(err > 0)
                yield Image(name=f"{root}_{extver}", sci=sci, var=err ** 2, bad=bad,
                            wcs=WCS(hdr, fobj=hdul), extver=extver, header=hdr)


# ---------------------------------------------------------------------------
# PSF inputs


def _crop_centre(a: np.ndarray, half: int) -> np.ndarray:
    """Centre ``(2 half + 1)`` square of ``a``, zero-padded when ``a`` is smaller."""
    n = 2 * half + 1
    out = np.zeros((n, n))
    cy, cx = a.shape[0] // 2, a.shape[1] // 2
    y0, x0 = cy - half, cx - half
    ys, xs = max(y0, 0), max(x0, 0)
    ye, xe = min(y0 + n, a.shape[0]), min(x0 + n, a.shape[1])
    out[ys - y0: ye - y0, xs - x0: xe - x0] = a[ys:ye, xs:xe]
    return out


def kernel_psf(kernel: np.ndarray) -> PSF:
    """
    One kernel for every star (the mosaic PSF a lens fit uses): the kernel,
    unit-sum over its full extent, cubic-spline shifted so its centre pixel
    lands at the star's position, cropped to the stamp.

    Matches the project fits: T6 shifts the 61 x 61 kernel then crops the
    stamp; the F160W test crops to the stamp then shifts. Here the kernel is
    first cropped to the stamp plus a 4-pixel margin, shifted, then cropped,
    which agrees with both to spline-edge precision. ``flux`` is therefore the
    total flux of the full kernel, as in T6/T7.
    """
    k = np.asarray(kernel, dtype=float)
    k = k / k.sum()
    pad = 4

    def psf(stamp: "Stamp", x: float, y: float, dx: float, dy: float) -> np.ndarray:
        from scipy import ndimage

        work = _crop_centre(k, stamp.half + pad)
        shifted = ndimage.shift(work, (y + dy - stamp.iy, x + dx - stamp.ix), order=3, mode="constant")
        return _crop_centre(shifted, stamp.half)

    return psf


def psf_mosaic_psf(psf_mosaic: np.ndarray, local_half: int = 12) -> PSF:
    """
    A PSF drizzled at every star's own position (the project route: unit
    point sources rendered on zeroed exposure copies, drizzled with the
    science dials). The ``(2 local_half + 1)`` cut at the star's nearest pixel
    is normalised to unit sum and shifted by the fitted ``(dx, dy)`` only —
    it already carries the star's sub-pixel phase. As T7's ``drizzled_fit``.
    """
    mos = np.nan_to_num(np.asarray(psf_mosaic, dtype=float))

    def psf(stamp: "Stamp", x: float, y: float, dx: float, dy: float) -> np.ndarray:
        from scipy import ndimage

        c = mos[stamp.iy - local_half: stamp.iy + local_half + 1,
                stamp.ix - local_half: stamp.ix + local_half + 1]
        if c.shape != (2 * local_half + 1,) * 2 or not c.sum() > 0:
            return np.full((2 * stamp.half + 1,) * 2, np.nan)
        c = c / c.sum()
        if dx == 0.0 and dy == 0.0:
            return _crop_centre(c, stamp.half)
        return _crop_centre(ndimage.shift(c, (dy, dx), order=3, mode="constant"), stamp.half)

    return psf


def model_psf(model) -> PSF:
    """
    An oversampled PSF model evaluated at the star's position: anything with
    ``evaluate(x, y, flux, x_0, y_0)`` (photutils ``ImagePSF``/``EPSFModel``
    from an ePSF build, ``GriddedPSFModel`` from an STScI STDPSF/STDPBF
    library). This keeps the sub-pixel phase exact on undersampled data,
    where spline-shifting a native-sampled kernel would itself alias.
    """

    def psf(stamp: "Stamp", x: float, y: float, dx: float, dy: float) -> np.ndarray:
        xx, yy = stamp.grid
        return np.asarray(model.evaluate(xx, yy, 1.0, x + dx, y + dy), dtype=float)

    return psf


def per_image_psf(psfs: Dict[str, PSF], default: Optional[PSF] = None) -> PSF:
    """Dispatch on ``stamp.image`` (an exposure chip name): a different PSF per exposure."""

    def psf(stamp: "Stamp", x: float, y: float, dx: float, dy: float) -> np.ndarray:
        fn = psfs.get(stamp.image, default)
        if fn is None:
            return np.full((2 * stamp.half + 1,) * 2, np.nan)
        return fn(stamp, x, y, dx, dy)

    psf.images = sorted(psfs)  # type: ignore[attr-defined]
    return psf


# ---------------------------------------------------------------------------
# The fit


def fit_star(
    data: np.ndarray,
    var: np.ndarray,
    render: Callable[[float, float], np.ndarray],
    *,
    centre: Tuple[float, float],
    bad: Optional[np.ndarray] = None,
    r_fit: Optional[float] = None,
    r_core: float = R_CORE_NATIVE,
    r_peak: Optional[float] = None,
    r_chi2: Optional[float] = None,
    background: bool = True,
    free_shift: bool = True,
    shift_bound: Optional[float] = None,
    var_model: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    min_pixels: int = MIN_FIT_PIXELS,
    require_core: bool = True,
) -> Optional[Dict]:
    """
    Least-squares fit of ``flux * render(dx, dy) + bkg`` to one star stamp.

    ``render(dx, dy)`` is the unit-flux PSF on the stamp grid for the star
    shifted by ``(dx, dy)`` pixels from its predicted position ``centre``
    (stamp x, y). Free parameters: flux, the sub-pixel shift (unless
    ``free_shift=False``) and a constant local background (unless
    ``background=False``). Residuals are weighted by ``1 / sqrt(var + var_model(model))``;
    ``var_model`` adds the star's own Poisson noise where ``var`` lacks it
    (a drizzle weight map is sky-only).

    Pixels used: not ``bad``, finite, ``var > 0`` and, when ``r_fit`` is given,
    within ``r_fit`` of ``centre``. Returns None when fewer than
    ``min_pixels`` remain or (``require_core``) any pixel within ``r_core`` is
    bad: a holed core cannot be judged.

    Returned metrics (one definition, every test):

    * ``peak`` — fitted model maximum above the background.
    * ``core_rms_frac`` — RMS of ``data - model`` over used pixels within
      ``r_core`` of ``centre``, divided by ``peak`` (the F160W/Euclid
      "core residual as % of peak").
    * ``peak_resid_frac`` — max ``|data - model|`` within ``r_peak`` / ``peak``.
    * ``chi2_nu`` — reduced chi-squared over the fit region: chi-squared
      over every used pixel divided by (that count - number of free
      parameters). The parameters are fitted on all used pixels, so that is
      where they consume degrees of freedom (PyAutoReduce#111, Astra
      finding 12).
    * ``core_chi2_per_pixel`` (only when ``r_chi2`` is given) — chi-squared
      over used pixels within ``r_chi2`` divided by their count: a core
      statistic, not a reduced chi-squared (no degrees of freedom are
      charged to the core).
    * ``resid_frac`` — ``sqrt(sum (data - model)**2) / flux`` over all used
      pixels (T7's R); ``noise_frac`` — ``sqrt(sum var) / flux`` (T7's N).
    * ``peak_snr`` — ``peak / sqrt(variance)`` at the model maximum.

    Arrays ``data``, ``model``, ``resid`` and ``used`` are returned too.
    """
    from scipy import optimize

    data = np.asarray(data, dtype=float)
    var = np.asarray(var, dtype=float)
    ny, nx = data.shape
    yy, xx = np.mgrid[:ny, :nx]
    rr = np.hypot(xx - centre[0], yy - centre[1])
    bad = np.zeros(data.shape, bool) if bad is None else np.asarray(bad, bool)
    bad = bad | ~np.isfinite(data) | ~np.isfinite(var) | ~(var > 0)
    use = ~bad
    if r_fit is not None:
        use &= rr <= r_fit
    if use.sum() < min_pixels:
        return None
    if require_core and (bad & (rr <= r_core)).any():
        return None
    a0 = float(np.clip(data[use & (rr <= 3 * r_core)].sum(), 1e-9, None))
    sky_scale = float(np.sqrt(np.median(var[use])))

    def unpack(t):
        flux = t[0]
        dx, dy = (t[1], t[2]) if free_shift else (0.0, 0.0)
        bkg = t[-1] if background else 0.0
        return flux, dx, dy, bkg

    def model(t):
        flux, dx, dy, bkg = unpack(t)
        return flux * render(dx, dy) + bkg

    def total_var(m):
        return var + (var_model(m) if var_model is not None else 0.0)

    def resid(t):
        m = model(t)
        r = ((data - m) / np.sqrt(total_var(m)))[use]
        return np.where(np.isfinite(r), r, 1e6)

    t0, scale, lo, hi = [a0], [a0], [-np.inf], [np.inf]
    if shift_bound is not None:
        lo[0] = 0.0
    if free_shift:
        b = np.inf if shift_bound is None else float(shift_bound)
        t0 += [0.0, 0.0]
        scale += [0.2, 0.2]
        lo += [-b, -b]
        hi += [b, b]
    if background:
        t0.append(0.0)
        scale.append(sky_scale)
        lo.append(-np.inf)
        hi.append(np.inf)
    t0 = np.clip(t0, np.asarray(lo) + 1e-12, np.asarray(hi) - 1e-12)
    sol = optimize.least_squares(resid, t0, x_scale=scale, bounds=(lo, hi))
    flux, dx, dy, bkg = unpack(sol.x)
    m = model(sol.x)
    if not np.all(np.isfinite(m)):
        return None
    peak = float(m.max() - bkg)
    r = data - m
    v = total_var(m)
    core = use & (rr <= r_core)
    peak_region = use & (rr <= (r_peak if r_peak is not None else r_core))
    chi = (r[use] ** 2) / v[use]
    n_par = len(sol.x)
    flux_div = flux if flux != 0 else np.nan
    extra = {}
    if r_chi2 is not None:
        core_chi = use & (rr <= r_chi2)
        extra["core_chi2_per_pixel"] = (float(((r[core_chi] ** 2) / v[core_chi]).mean())
                                        if core_chi.any() else float("nan"))
    return {
        "flux": float(flux),
        "dx": float(dx),
        "dy": float(dy),
        "bkg": float(bkg),
        "peak": peak,
        "core_rms_frac": float(np.sqrt((r[core] ** 2).mean()) / peak) if core.any() and peak > 0 else float("nan"),
        "peak_resid_frac": float(np.abs(r[peak_region]).max() / peak) if peak_region.any() and peak > 0 else float("nan"),
        "chi2_nu": float(chi.sum() / max(chi.size - n_par, 1)),
        **extra,
        "resid_frac": float(np.sqrt((r[use] ** 2).sum()) / flux_div),
        "noise_frac": float(np.sqrt(var[use].sum()) / flux_div),
        "peak_snr": float(peak / np.sqrt(v.flat[int(np.argmax(m))])),
        "n_pixels": int(use.sum()),
        "n_params": int(n_par),
        "converged": bool(sol.success),
        "data": data,
        "model": m,
        "resid": r,
        "used": use,
    }


_ARRAY_KEYS = ("data", "model", "resid", "used")


def _scalars(fit: Dict) -> Dict:
    return {k: v for k, v in fit.items() if k not in _ARRAY_KEYS}


def _arrays(fit: Dict) -> Dict[str, np.ndarray]:
    return {k: fit[k] for k in ("data", "model", "resid")}


def _median(values) -> Optional[float]:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    return float(np.median(v)) if v.size else None


def _pct(values) -> Dict:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if not v.size:
        return {"median": None, "p16": None, "p84": None, "n": 0}
    return {"median": float(np.median(v)), "p16": float(np.percentile(v, 16)),
            "p84": float(np.percentile(v, 84)), "n": int(v.size)}


def _star_ids(n: int, ids: Optional[Sequence[str]]) -> List[str]:
    return list(ids) if ids is not None else [f"star_{i:03d}" for i in range(n)]


# ---------------------------------------------------------------------------
# Pixels per FWHM


def pixels_per_fwhm(psf: np.ndarray, pixel_scale: float, native_scale: Optional[float] = None) -> Dict:
    """
    The PSF FWHM in native detector pixels: the sampling fact that predicts
    whether a drizzle can be clean. The pipeline measures about 1.5 for ACS
    F814W and 1.1 for WFC3/IR F160W. Earlier measurements read higher (F814W
    1.65, Euclid VIS 1.55, F160W 1.31), and the rule that no output scale
    removes the checkerboard below ~1.5 was set with those, so treat it as a
    rough guide.

    ``psf`` is a kernel sampled at ``pixel_scale`` arcsec/pixel (the mosaic
    kernel, or a native kernel with ``pixel_scale = native_scale``).

    The two differ: drizzling broadens the PSF (the drop size and output
    grid convolve it), more so at coarser output scales and larger pixfrac.
    The earlier 1.31 (F160W) and 1.65 (F814W) are native values; measured
    on the drizzled kernels the same data gave 1.36-1.72 (F160W, 0.065"-0.13")
    and 1.80 (F814W, 0.05"). The pipeline records both, labelled
    (``validation.pixels_per_fwhm.drizzled_kernel`` / ``.native``). The FWHM
    is the elliptical-Moffat geometric-mean FWHM (the ePSF build diagnostic);
    the second-moment FWHM is recorded alongside.
    """
    from ..psf.epsf import fit_moffat_fwhm
    from ..psf.moments import moment_fwhm

    k = np.asarray(psf, dtype=float)
    moffat = fit_moffat_fwhm(k)
    fwhm_pix = float(moffat["fwhm_pix"])
    native = float(native_scale) if native_scale else float(pixel_scale)
    fwhm_arcsec = fwhm_pix * float(pixel_scale)
    return {
        "pixels_per_fwhm": fwhm_arcsec / native,
        "fwhm_arcsec": fwhm_arcsec,
        "fwhm_pix_kernel": fwhm_pix,
        "kernel_pixel_scale": float(pixel_scale),
        "native_pixel_scale": native,
        "moment_fwhm_arcsec": float(moment_fwhm(k)) * float(pixel_scale),
        "ellipticity": moffat.get("ellipticity"),
        "method": "elliptical Moffat geometric-mean FWHM of the kernel, in native pixels",
    }


# ---------------------------------------------------------------------------
# (a) Aliasing: exposures against the drizzle


def _fit_on_image(image: Image, xy: np.ndarray, psf: PSF, half: int, margin: int, ids, fit_kwargs,
                  row_extra=None) -> List[Tuple[Dict, Dict]]:
    out = []
    for sid, (x, y) in zip(ids, xy):
        st = image.stamp(x, y, half, margin=margin)
        if st is None:
            continue
        render = lambda dx, dy, st=st, x=x, y=y: psf(st, x, y, dx, dy)  # noqa: E731
        probe = render(0.0, 0.0)
        if not np.all(np.isfinite(probe)) or not probe.sum() > 0:
            continue
        fit = fit_star(st.data, st.var, render, centre=st.centre, bad=st.bad, **fit_kwargs)
        if fit is None:
            continue
        sx, sy = x + fit["dx"], y + fit["dy"]
        row = {"star": sid, "image": image.name, "x": float(x), "y": float(y),
               "phase_x": float(sx - np.floor(sx + 0.5)), "phase_y": float(sy - np.floor(sy + 0.5)),
               **(row_extra or {}), **_scalars(fit)}
        out.append((row, fit))
    return out


def mean_sky_position(radec, centre) -> np.ndarray:
    """
    Mean of sky positions ``radec`` ((N, 2) degrees), taken in the gnomonic
    tangent plane about ``centre`` (ra, dec) and projected back
    (PyAutoReduce#111, Astra finding 13): a plain RA mean of 359.99999 and
    0.00001 is 180. Returns ``[ra, dec]`` with RA in [0, 360).
    """
    p = np.radians(np.atleast_2d(np.asarray(radec, dtype=float)))
    a0, d0 = np.radians(np.asarray(centre, dtype=float))
    ra, dec = p[:, 0], p[:, 1]
    cosc = np.sin(d0) * np.sin(dec) + np.cos(d0) * np.cos(dec) * np.cos(ra - a0)
    xi = np.cos(dec) * np.sin(ra - a0) / cosc
    eta = (np.cos(d0) * np.sin(dec) - np.sin(d0) * np.cos(dec) * np.cos(ra - a0)) / cosc
    x, y = xi.mean(), eta.mean()
    rho = np.hypot(x, y)
    c = np.arctan(rho)
    if rho == 0:
        return np.degrees([a0 % (2 * np.pi), d0])
    dec_m = np.arcsin(np.cos(c) * np.sin(d0) + y * np.sin(c) * np.cos(d0) / rho)
    ra_m = a0 + np.arctan2(x * np.sin(c), rho * np.cos(d0) * np.cos(c) - y * np.sin(d0) * np.sin(c))
    return np.array([np.degrees(ra_m) % 360.0, np.degrees(dec_m)])


ALIASING_METRICS = ("core_rms_frac", "peak_resid_frac", "chi2_nu", "core_chi2_per_pixel")


def _metric_medians(rows) -> Dict:
    rows = list(rows)
    return {k: _median(r.get(k) for r in rows) for k in ALIASING_METRICS}


def _ratio(num, den) -> Optional[float]:
    return num / den if num is not None and den else None


def aliasing_pooled_summary(rows: Sequence[Dict], key: Callable[[Dict], object] = lambda r: r["star"]) -> Dict:
    """
    The historical aliasing summary (kept for project reproduction): each
    side's medians over its own rows, exposure rows one per star per
    exposure, whatever stars the other side kept. ``core_rms_ratio`` =
    drizzle / exposure median core RMS. ``key`` identifies a star.
    """
    out = {}
    for kind, name in (("exposure", "exposures"), ("drizzle", "drizzle")):
        sel = [r for r in rows if r["kind"] == kind]
        out[name] = {"n_rows": len(sel), "n_stars": len({key(r) for r in sel}), **_metric_medians(sel)}
    out["core_rms_ratio_drizzle_over_exposures"] = _ratio(out["drizzle"]["core_rms_frac"],
                                                          out["exposures"]["core_rms_frac"])
    return out


def aliasing_common_summary(rows: Sequence[Dict], key: Callable[[Dict], object] = lambda r: r["star"]) -> Dict:
    """
    The headline aliasing summary (PyAutoReduce#113, Astra finding 6): only
    stars fitted on both the exposures and the drizzle, each star's exposure
    rows first reduced to their median, then medians over those stars on
    each side, so both sides describe the same stars with equal weight.
    ``core_rms_ratio`` = drizzle / exposure median core RMS; also the median
    of the per-star ratios. ``key`` identifies a star.
    """
    exp: Dict[object, List[Dict]] = {}
    drz: Dict[object, Dict] = {}
    for r in rows:
        if r["kind"] == "exposure":
            exp.setdefault(key(r), []).append(r)
        elif r["kind"] == "drizzle":
            drz[key(r)] = r
    common = [k for k in exp if k in drz]
    per_star_exp = [_metric_medians(exp[k]) for k in common]
    per_star_drz = [drz[k] for k in common]
    e, d = _metric_medians(per_star_exp), _metric_medians(per_star_drz)
    return {
        "n_common": len(common),
        "n_exposure_only": len([k for k in exp if k not in drz]),
        "n_drizzle_only": len([k for k in drz if k not in exp]),
        "exposures": {"n_stars": len(common), "n_rows": sum(len(exp[k]) for k in common), **e},
        "drizzle": {"n_stars": len(common), **d},
        "core_rms_ratio_drizzle_over_exposures": _ratio(d["core_rms_frac"], e["core_rms_frac"]),
        "median_per_star_core_rms_ratio": _median(
            _ratio(dr.get("core_rms_frac"), ex["core_rms_frac"]) for ex, dr in zip(per_star_exp, per_star_drz)),
        "aggregation": "stars on both sides; per-star median over exposures, then median over stars",
    }


def aliasing_test(
    exposures: Optional[Iterable[Image]],
    mosaic: Image,
    stars_radec: np.ndarray,
    native_psf: Optional[PSF],
    drizzled_psf: PSF,
    *,
    native_scale: float,
    mosaic_scale: float,
    star_ids: Optional[Sequence[str]] = None,
    mosaic_var_model: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    min_snr: float = MIN_PEAK_SNR,
    refine_positions: bool = True,
    drizzled_free_shift: bool = True,
    exposure_margin: int = 5,
) -> Dict:
    """
    Star aliasing test (F160W project ``star_aliasing_test.py``; handoff F5).

    1. **Exposures** (skipped when ``exposures`` or ``native_psf`` is None):
       each star is cut 21 x 21 on every exposure chip where it lands at
       least ``exposure_margin`` pixels from the edge, and fitted with
       ``native_psf`` at its exact detector position: flux, (dx, dy) and
       background free, ``r_fit = 8``, ``r_core = 2``, ``r_peak = 3`` native
       pixels, variance = ERR**2. ``chi2_nu`` is the reduced chi-squared over
       the ``r_fit`` region; the project's core statistic (chi-squared within
       ``2 r_core``) is kept as ``core_chi2_per_pixel``, per pixel.
    2. **Drizzle**: each star at its mean fitted sky position from step 1
       (``refine_positions``; else the input position), stamp half-size
       ``ceil(10 native px)`` in mosaic pixels, the same radii converted to
       mosaic pixels, fitted with ``drizzled_psf``; variance = the mosaic
       variance plus ``mosaic_var_model(model)`` when given (the project used
       ``1/wht`` plus the star's Poisson term). ``drizzled_free_shift=False``
       fixes the position (the project's ``at_star`` PSF drizzled at the star).
    3. Summary over stars whose median exposure ``peak_snr`` exceeds
       ``min_snr`` (the drizzle ``peak_snr`` when there are no exposure
       fits), medians of ``core_rms_frac``, ``peak_resid_frac``, ``chi2_nu``
       and ``core_chi2_per_pixel`` on each side, and ``core_rms_ratio`` =
       drizzle / exposure core RMS, two ways:

       * ``common`` (the headline, PyAutoReduce#113, Astra finding 6): only
         stars fitted on both sides, each star's exposures reduced to their
         median first (:func:`aliasing_common_summary`);
       * ``pooled`` (historical, for project reproduction): each side's
         medians over its own rows, one exposure row per star per exposure
         (:func:`aliasing_pooled_summary`). A star whose drizzle fit failed
         still counts on the exposure side, and stars with more exposures
         weigh more, so the two sides can describe different stars.

    Returns ``{"rows": [...], "summary": {...}, "stamps": {key: {data, model, resid}}}``.
    """
    radec = np.atleast_2d(np.asarray(stars_radec, dtype=float))
    ids = _star_ids(len(radec), star_ids)
    rows: List[Dict] = []
    stamps: Dict[str, Dict] = {}
    exp_kw = dict(r_fit=R_FIT_NATIVE, r_core=R_CORE_NATIVE, r_peak=R_PEAK_NATIVE,
                  r_chi2=2 * R_CORE_NATIVE)
    fitted_radec: Dict[str, List] = {sid: [] for sid in ids}
    snr: Dict[str, List[float]] = {sid: [] for sid in ids}
    exposure_skip = None
    n_exposures = 0
    if exposures is None or native_psf is None:
        exposure_skip = "no calibrated exposures" if exposures is None else "no native PSF"
    else:
        for image in exposures:
            n_exposures += 1
            xy = image.world_to_pixel(radec[:, 0], radec[:, 1])
            for row, fit in _fit_on_image(image, xy, native_psf, ALIASING_HALF_NATIVE, exposure_margin,
                                          ids, exp_kw, {"kind": "exposure", "scale": native_scale}):
                rows.append(row)
                stamps[f"aliasing/exposure/{row['star']}/{image.name}"] = _arrays(fit)
                ra, dec = image.pixel_to_world(row["x"] + row["dx"], row["y"] + row["dy"])[0]
                fitted_radec[row["star"]].append((ra, dec))
                snr[row["star"]].append(row["peak_snr"])
        if not rows:
            exposure_skip = f"no star could be fitted on the {n_exposures} exposure chips"

    # Drizzle positions: the mean fitted sky position on the exposures,
    # averaged in the tangent plane about the input position (RA-wrap safe).
    pos = radec.copy()
    if refine_positions:
        for i, sid in enumerate(ids):
            if fitted_radec[sid]:
                pos[i] = mean_sky_position(fitted_radec[sid], radec[i])
    ratio = native_scale / mosaic_scale
    half = int(np.ceil(ALIASING_HALF_NATIVE * ratio - 1e-9))
    drz_kw = dict(r_fit=R_FIT_NATIVE * ratio, r_core=R_CORE_NATIVE * ratio, r_peak=R_PEAK_NATIVE * ratio,
                  r_chi2=2 * R_CORE_NATIVE * ratio, var_model=mosaic_var_model,
                  free_shift=drizzled_free_shift)
    xy = mosaic.world_to_pixel(pos[:, 0], pos[:, 1])
    drz_ids = ids
    if exposure_skip is None:
        # As the project: only stars measured on the exposures go on to the drizzle.
        keep = [i for i, sid in enumerate(ids) if fitted_radec[sid]]
        xy, drz_ids = xy[keep], [ids[i] for i in keep]
    for row, fit in _fit_on_image(mosaic, xy, drizzled_psf, half, 0, drz_ids, drz_kw,
                                  {"kind": "drizzle", "scale": mosaic_scale}):
        rows.append(row)
        stamps[f"aliasing/drizzle/{row['star']}"] = _arrays(fit)

    star_snr = {sid: _median(v) for sid, v in snr.items() if v}
    if not star_snr:
        star_snr = {r["star"]: r["peak_snr"] for r in rows if r["kind"] == "drizzle"}
    bright = {sid for sid, s in star_snr.items() if s is not None and s > min_snr}
    for r in rows:
        r["snr_exp"] = star_snr.get(r["star"])
        r["bright"] = r["star"] in bright

    bright_rows = [r for r in rows if r["bright"]]
    pooled = aliasing_pooled_summary(bright_rows)
    if exposure_skip is not None:
        pooled["exposures"] = {"skipped": exposure_skip}
        pooled["core_rms_ratio_drizzle_over_exposures"] = None
        common = {"skipped": exposure_skip}
    else:
        common = aliasing_common_summary(bright_rows)
    summary = {
        "headline": "common",
        "common": common,
        "pooled": pooled,
        "min_peak_snr": min_snr,
        "n_exposure_chips": n_exposures,
        "radii_native_pix": {"fit": R_FIT_NATIVE, "core": R_CORE_NATIVE, "peak": R_PEAK_NATIVE,
                             "core_chi2": 2 * R_CORE_NATIVE},
        "chi2_nu": "reduced chi-squared over the fit region (r <= fit radius; dof = pixels - parameters)",
    }
    return {"rows": rows, "summary": summary, "stamps": stamps}


# ---------------------------------------------------------------------------
# (b) Held-out stars


def heldout_split(x: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Stars sorted by x and split alternately: (build half A, held-out half B) indices."""
    order = np.argsort(np.asarray(x, dtype=float), kind="stable")
    return order[0::2], order[1::2]


def heldout_chi2(
    mosaic: Image,
    stars_xy: np.ndarray,
    build_psf: Callable[[np.ndarray], PSF],
    *,
    half: int = 10,
    shift_bound: float = 1.5,
    star_ids: Optional[Sequence[str]] = None,
    split: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Dict:
    """
    Held-out-star chi-squared for any PSF route (F814W project T6).

    Stars are sorted by x and split alternately (:func:`heldout_split`);
    ``build_psf(indices_A)`` builds the PSF from half A only and returns a PSF
    callable; every half-B star is fitted on a ``(2 half + 1)`` mosaic stamp
    (21 x 21) at its nearest pixel: flux >= 0, shift within
    ``+-shift_bound`` pixels, constant sky, all stamp pixels, weights
    ``1 / var`` from the mosaic noise map. A stamp with any non-finite or
    non-positive-variance pixel is skipped. ``chi2_nu`` = chi-squared / (pixels - 4).

    A route that does not depend on the stars (a library PSF) simply ignores
    the indices; its half-B score is then a plain star test on those stars.

    Summary: median, 16th and 84th percentiles of ``chi2_nu`` over half B,
    and the median over its bright half (stamp peak >= the half-B median),
    which is T6's headline number: the faint half is noise-limited for every
    PSF. Also the median core residual (signed, r <= 2 px about the fitted
    centre, / flux).
    """
    xy = np.atleast_2d(np.asarray(stars_xy, dtype=float))
    ids = _star_ids(len(xy), star_ids)
    idx_a, idx_b = split if split is not None else heldout_split(xy[:, 0])
    psf = build_psf(np.asarray(idx_a))
    rows, stamps = [], {}
    for i in idx_b:
        x, y = xy[i]
        st = mosaic.stamp(x, y, half)
        if st is None or st.bad.any():
            continue
        render = lambda dx, dy, st=st, x=x, y=y: psf(st, x, y, dx, dy)  # noqa: E731
        fit = fit_star(st.data, st.var, render, centre=st.centre, bad=st.bad, r_fit=None,
                       shift_bound=shift_bound, min_pixels=10, require_core=False)
        if fit is None:
            continue
        yy, xx = np.indices(st.data.shape)
        cx, cy = st.centre
        core = np.hypot(xx - cx - fit["dx"], yy - cy - fit["dy"]) <= 2
        rows.append({"star": ids[i], "x": float(x), "y": float(y), "peak_data": float(st.data.max()),
                     "core_resid_flux_frac": float(fit["resid"][core].sum() / fit["flux"]) if fit["flux"] else None,
                     **_scalars(fit)})
        stamps[f"heldout/{ids[i]}"] = _arrays(fit)
    peak_med = _median(r["peak_data"] for r in rows)
    bright = [r for r in rows if peak_med is not None and r["peak_data"] >= peak_med]
    summary = {
        "n_stars": int(len(xy)),
        "n_build": int(len(idx_a)),
        "n_heldout": int(len(idx_b)),
        "n_scored": len(rows),
        "chi2_nu": _pct(r["chi2_nu"] for r in rows),
        "chi2_nu_bright_half": _pct(r["chi2_nu"] for r in bright),
        "core_resid_flux_frac": _median(r["core_resid_flux_frac"] for r in rows),
        "split": "sorted by x, alternate: even ranks build, odd ranks held out",
    }
    return {"rows": rows, "summary": summary, "stamps": stamps}


# ---------------------------------------------------------------------------
# (c) Native against drizzled


# Equal-scale tolerance of the historical T7 ratio: output and native pixel
# scales within this relative difference count as equal (ACS 0.05" on a
# ~0.0497" distorted native grid; WFC3/IR 0.13" on 0.128").
T7_EQUAL_SCALE_RTOL = 0.02
# Default matched aperture radius, in native pixels (T7's 7 x 7 stamp half-size).
MATCHED_APERTURE_NATIVE = 3.0
# Fraction of the aperture's pixels a native matched fit needs good.
MATCHED_MIN_GOOD_FRAC = 0.8
# Fewest good pixels a matched-aperture fit (flux, x, y, sky) accepts on any
# grid, whatever fraction of the aperture is good: a 3 x 3 patch, so at
# least 5 residual degrees of freedom (PyAutoReduce#119, finding 14).
MATCHED_MIN_PIXELS = 9
MATCHED_N_PARAMS = 4


def image_pixel_scale(image: Image) -> Optional[float]:
    """
    ``image.pixel_scale`` when set, else the geometric-mean pixel scale of its
    WCS at the reference pixel (arcsec / pixel), else None.
    """
    if image.pixel_scale:
        return float(image.pixel_scale)
    if image.wcs is None:
        return None
    from astropy.wcs.utils import proj_plane_pixel_scales

    try:
        s = np.asarray(proj_plane_pixel_scales(image.wcs.celestial), dtype=float) * 3600.0
    except Exception:  # noqa: BLE001 - a WCS without a celestial part
        return None
    return float(np.sqrt(abs(s[0] * s[1]))) if np.all(np.isfinite(s)) and np.all(s > 0) else None


def _aperture(stamp: "Stamp", radius_pix: float) -> np.ndarray:
    """Pixels whose centres lie within ``radius_pix`` of the stamp's predicted star position."""
    yy, xx = np.indices(stamp.data.shape)
    cx, cy = stamp.centre
    return np.hypot(xx - cx, yy - cy) <= radius_pix


def _matched_fracs(fit: Dict, scale: float, ref_scale: float) -> Tuple[float, float]:
    """
    Pixel-area-normalised residual and noise fractions over a fit's used pixels:
    ``sqrt(sum resid**2 * A_ref / A_pix) / flux`` and the same with ``var``.
    """
    area = (ref_scale / scale) ** 2
    flux = fit["flux"] if fit["flux"] != 0 else np.nan
    used = fit["used"]
    var = fit["_var"]
    return (float(np.sqrt((fit["resid"][used] ** 2).sum() * area) / flux),
            float(np.sqrt(var[used].sum() * area) / flux))


def native_vs_drizzled_ratio(
    exposures: Iterable[Image],
    mosaic: Image,
    stars_radec: np.ndarray,
    native_psf: PSF,
    drizzled_psf: PSF,
    *,
    half: int = 3,
    shift_bound: float = 1.0,
    peak_range: Optional[Tuple[float, float]] = None,
    min_good: int = 40,
    model_dominated_factor: float = 2.0,
    star_ids: Optional[Sequence[str]] = None,
    native_scale: Optional[float] = None,
    mosaic_scale: Optional[float] = None,
    aperture_arcsec: Optional[float] = None,
    equal_scale_rtol: float = T7_EQUAL_SCALE_RTOL,
) -> Dict:
    """
    Native against drizzled residual ratio (F814W project T7), with the
    matched-aperture headline (PyAutoReduce#113, Astra finding 5).

    The same stars and the same PSF, fitted (a) on every exposure chip and
    (b) on the drizzled mosaic, with flux >= 0, shift within ``+-shift_bound``
    and constant sky free. Two measurements per star:

    **Matched aperture (the headline, ``ratio_matched``).** Each grid is fitted
    over the pixels whose centres lie within one angular aperture of the
    star's predicted position: radius ``aperture_arcsec`` (default 3 native
    pixels, T7's stamp half-size, in arcsec), i.e. ``aperture_arcsec /
    scale`` pixels on each grid, with the shift bound converted to the same
    angle. Pixels are counted whole (centre inside the circle; no fractional
    pixel weights), so the two apertures agree in area to within a fraction
    of a native pixel. The residual fraction is normalised by pixel area::

        R_matched = sqrt(sum resid**2 * A_native / A_pix) / flux

    which is the integral of the squared residual surface brightness over the
    aperture, made dimensionless; it does not depend on the image units (per
    pixel or per area) and equals T7's R on the native grid. A residual field
    that is the same on the sky gives ``ratio_matched`` = 1 at any output
    scale, so below 1 means the combination really removed error.

    **Historical T7 (``ratio_t7_equal_scale``).** ``(2 half + 1)`` (7 x 7)
    stamps on both grids and ``R = sqrt(sum resid**2) / flux``: native stamps
    need the 3 x 3 core all good, at least ``min_good`` good pixels, the stamp
    2 pixels inside the chip and (``peak_range``) a peak inside the
    unsaturated, well-exposed range in exposure units; drizzled stamps need
    every pixel finite with positive variance. Fixed pixel stamps cover a
    smaller patch of sky on a finer grid and the Euclidean norm falls with
    pixel area (half the native scale alone halves R), so the number is only
    reported when the output and native scales agree within
    ``equal_scale_rtol``; otherwise it is None with the reason. The raw
    medians stay under their historical keys for project reproduction.

    Native R and N are averaged over the exposures a star passes in (the
    native T7 selection applies to both measurements). Per star ``ratio =
    R_drizzled / R_native``; summary medians, also over the model-dominated
    stars (``R_native > model_dominated_factor * N_native``).

    ``native_scale`` / ``mosaic_scale`` (arcsec / pixel) default to each
    image's :func:`image_pixel_scale`.
    """
    radec = np.atleast_2d(np.asarray(stars_radec, dtype=float))
    ids = _star_ids(len(radec), star_ids)
    native: Dict[str, List[Dict]] = {}
    stamps: Dict[str, Dict] = {}
    kw = dict(r_fit=None, shift_bound=shift_bound, min_pixels=min_good, require_core=False)
    nat_scales: List[float] = []
    matched_skips: Dict[str, Dict[str, int]] = {"native": {}, "drizzle": {}}
    ref_scale = native_scale
    for image in exposures:
        scale_i = native_scale if native_scale else image_pixel_scale(image)
        if scale_i:
            nat_scales.append(scale_i)
        if ref_scale is None:
            ref_scale = scale_i
        ap_arcsec = aperture_arcsec if aperture_arcsec else (MATCHED_APERTURE_NATIVE * ref_scale
                                                             if ref_scale else None)
        xy = image.world_to_pixel(radec[:, 0], radec[:, 1])
        for sid, (x, y) in zip(ids, xy):
            st = image.stamp(x, y, half, margin=2)
            if st is None:
                continue
            good = ~st.bad
            if not good[half - 1: half + 2, half - 1: half + 2].all() or good.sum() < min_good:
                continue
            if peak_range is not None and not (peak_range[0] < st.data.max() < peak_range[1]):
                continue
            render = lambda dx, dy, st=st, x=x, y=y: native_psf(st, x, y, dx, dy)  # noqa: E731
            if not np.all(np.isfinite(render(0.0, 0.0))):
                continue
            fit = fit_star(st.data, st.var, render, centre=st.centre, bad=st.bad, **kw)
            if fit is None:
                continue
            entry = {"image": image.name, **_scalars(fit), "R_matched": None, "N_matched": None}
            stamps[f"ratio/exposure/{sid}/{image.name}"] = _arrays(fit)
            if scale_i and ap_arcsec:
                mfit, why = _matched_fit(image, x, y, native_psf, ap_arcsec / scale_i, shift_bound,
                                         min_good_frac=MATCHED_MIN_GOOD_FRAC, margin=2)
                if why:
                    matched_skips["native"][why] = matched_skips["native"].get(why, 0) + 1
                if mfit is not None:
                    entry["R_matched"], entry["N_matched"] = _matched_fracs(mfit, scale_i, ref_scale)
                    stamps[f"ratio_matched/exposure/{sid}/{image.name}"] = _arrays(mfit)
            native.setdefault(sid, []).append(entry)

    mos_scale = mosaic_scale if mosaic_scale else image_pixel_scale(mosaic)
    nat_scale = ref_scale if ref_scale else (float(np.median(nat_scales)) if nat_scales else None)
    ap_arcsec = aperture_arcsec if aperture_arcsec else (MATCHED_APERTURE_NATIVE * nat_scale
                                                         if nat_scale else None)
    rows = []
    keep = [i for i, sid in enumerate(ids) if sid in native]
    xy = mosaic.world_to_pixel(radec[keep, 0], radec[keep, 1]) if keep else np.zeros((0, 2))
    for i, (x, y) in zip(keep, xy):
        sid = ids[i]
        nat = native[sid]
        row = {"star": sid, "n_exposures": len(nat)}
        st = mosaic.stamp(x, y, half)
        fit = None
        if st is not None and not st.bad.any():
            render = lambda dx, dy, st=st, x=x, y=y: drizzled_psf(st, x, y, dx, dy)  # noqa: E731
            if np.all(np.isfinite(render(0.0, 0.0))):
                fit = fit_star(st.data, st.var, render, centre=st.centre, bad=st.bad, r_fit=None,
                               shift_bound=shift_bound, min_pixels=1, require_core=False)
        if fit is not None:
            stamps[f"ratio/drizzle/{sid}"] = _arrays(fit)
            r_nat = float(np.mean([n["resid_frac"] for n in nat]))
            row.update({"R_native": r_nat, "N_native": float(np.mean([n["noise_frac"] for n in nat])),
                        "R_drizzled": fit["resid_frac"], "N_drizzled": fit["noise_frac"],
                        "chi2_native": float(np.mean([n["chi2_nu"] for n in nat])),
                        "chi2_drizzled": fit["chi2_nu"],
                        "ratio": fit["resid_frac"] / r_nat if r_nat > 0 else None})
        nat_m = [n for n in nat if n["R_matched"] is not None]
        mfit = None
        if nat_m and mos_scale and ap_arcsec and nat_scale:
            mfit, why = _matched_fit(mosaic, x, y, drizzled_psf, ap_arcsec / mos_scale,
                                     shift_bound * nat_scale / mos_scale, min_good_frac=1.0, margin=0)
            if why:
                matched_skips["drizzle"][why] = matched_skips["drizzle"].get(why, 0) + 1
        if mfit is not None:
            stamps[f"ratio_matched/drizzle/{sid}"] = _arrays(mfit)
            rm_nat = float(np.mean([n["R_matched"] for n in nat_m]))
            rm_drz, nm_drz = _matched_fracs(mfit, mos_scale, nat_scale)
            row.update({"n_exposures_matched": len(nat_m), "R_native_matched": rm_nat,
                        "N_native_matched": float(np.mean([n["N_matched"] for n in nat_m])),
                        "R_drizzled_matched": rm_drz, "N_drizzled_matched": nm_drz,
                        "ratio_matched": rm_drz / rm_nat if rm_nat > 0 else None})
        if fit is not None or mfit is not None:
            rows.append(row)

    t7 = [r for r in rows if "R_drizzled" in r]
    md = [r for r in t7 if r["R_native"] > model_dominated_factor * r["N_native"]]
    mt = [r for r in rows if "R_drizzled_matched" in r]
    md_m = [r for r in mt if r["R_native_matched"] > model_dominated_factor * r["N_native_matched"]]
    t7_ratio = _median(r["ratio"] for r in t7)
    if not (nat_scale and mos_scale):
        equal, reason = False, "pixel scales unknown: the T7 ratio cannot be interpreted"
    else:
        equal = abs(mos_scale / nat_scale - 1.0) <= equal_scale_rtol
        reason = None if equal else (
            f"output scale {mos_scale:.4g}\" differs from the native {nat_scale:.4g}\": fixed pixel stamps "
            "cover different sky and R falls with pixel area, so the T7 ratio is not interpreted")
    summary = {
        "headline": "ratio_matched",
        "ratio_matched": _median(r.get("ratio_matched") for r in mt),
        "ratio_matched_model_dominated": _median(r.get("ratio_matched") for r in md_m),
        "n_stars_matched": len(mt),
        "matched_skip_reasons": {k: v for k, v in matched_skips.items() if v},
        **({"ratio_matched_skipped": _top_reason(matched_skips)} if not mt else {}),
        "n_model_dominated_matched": len(md_m),
        "median_R_native_matched": _median(r["R_native_matched"] for r in mt),
        "median_R_drizzled_matched": _median(r["R_drizzled_matched"] for r in mt),
        "aperture_arcsec": ap_arcsec,
        "aperture_pix": {"native": ap_arcsec / nat_scale if ap_arcsec and nat_scale else None,
                         "drizzle": ap_arcsec / mos_scale if ap_arcsec and mos_scale else None},
        "pixel_scale": {"native": nat_scale, "drizzle": mos_scale},
        "matched_metric": ("R = sqrt(sum resid^2 * A_native / A_pix) / flux over pixels whose centres lie "
                           "within the aperture; whole pixels, no fractional weights"),
        "ratio_t7_equal_scale": t7_ratio if equal else None,
        "ratio_t7_equal_scale_reason": reason,
        # Historical T7 (fixed pixel stamps), kept for project reproduction.
        "n_stars": len(t7),
        "n_model_dominated": len(md),
        "median_ratio_drizzled_over_native": t7_ratio,
        "median_ratio_model_dominated": _median(r["ratio"] for r in md),
        "median_R_native": _median(r["R_native"] for r in t7),
        "median_N_native": _median(r["N_native"] for r in t7),
        "median_R_drizzled": _median(r["R_drizzled"] for r in t7),
        "median_N_drizzled": _median(r["N_drizzled"] for r in t7),
        "median_chi2_native": _median(r["chi2_native"] for r in t7),
        "median_chi2_drizzled": _median(r["chi2_drizzled"] for r in t7),
        "stamp": f"{2 * half + 1} x {2 * half + 1}",
    }
    return {"rows": rows, "summary": summary, "stamps": stamps}


def _top_reason(skips: Dict[str, Dict[str, int]]) -> str:
    """The most frequent matched-fit skip reason, with its grid, or a generic one."""
    best = max(((n, f"{grid}: {why}") for grid, d in skips.items() for why, n in d.items()), default=None)
    return best[1] if best else "no star passed the native selection"


def _matched_fit(image: Image, x: float, y: float, psf: PSF, radius_pix: float, shift_bound: float,
                 *, min_good_frac: float, margin: int) -> Tuple[Optional[Dict], Optional[str]]:
    """
    Fit one star over a circular aperture of ``radius_pix`` about its
    predicted position (the matched-aperture measurement): ``(fit, None)``,
    or ``(None, reason)``. Needs at least ``min_good_frac`` of the aperture's
    pixels good (1.0: all of them) and, independently of that fraction, at
    least ``MATCHED_MIN_PIXELS`` good pixels (so positive residual degrees
    of freedom for the four parameters); an optimisation that did not
    converge is rejected (finding 14).
    """
    st = image.stamp(x, y, int(np.ceil(radius_pix - 1e-9)), margin=margin)
    if st is None:
        return None, "stamp off the image"
    ap = _aperture(st, radius_pix)
    n_ap = int(ap.sum())
    n_good = int((ap & ~st.bad).sum())
    if n_good < max(MATCHED_MIN_PIXELS, MATCHED_N_PARAMS + 1):
        return None, (f"{n_good} good pixels in the aperture (radius {radius_pix:.3g} px) < "
                      f"{MATCHED_MIN_PIXELS}: too few for a flux, x, y, sky fit")
    if n_good < int(np.ceil(min_good_frac * n_ap - 1e-9)):
        return None, f"{n_good} of {n_ap} aperture pixels good (< {min_good_frac:.0%})"
    render = lambda dx, dy, st=st: psf(st, x, y, dx, dy)  # noqa: E731
    if not np.all(np.isfinite(render(0.0, 0.0))):
        return None, "PSF not finite at the star"
    fit = fit_star(st.data, st.var, render, centre=st.centre, bad=st.bad, r_fit=radius_pix,
                   shift_bound=shift_bound, min_pixels=max(MATCHED_MIN_PIXELS, MATCHED_N_PARAMS + 1),
                   require_core=False)
    if fit is None:
        return None, "fit failed"
    if not fit.get("converged", True) or fit["n_pixels"] - fit.get("n_params", MATCHED_N_PARAMS) <= 0:
        return None, "the fit did not converge"
    fit["_var"] = st.var
    return fit, None


def strip_stamps(result: Dict) -> Dict:
    """A test result without its ``stamps`` arrays (what goes into ``reduction.json``)."""
    return {k: v for k, v in result.items() if k != "stamps"}


def save_stamps(path, *results: Dict) -> int:
    """
    Write every result's stamps to one compressed ``.npz``: key
    ``<test>/<kind>/<star>[/<image>]/<data|model|resid>``, float32. Returns
    the number of stamps written.
    """
    arrays = {}
    for res in results:
        for key, arr in (res or {}).get("stamps", {}).items():
            for name, a in arr.items():
                arrays[f"{key}/{name}"] = np.asarray(a, dtype=np.float32)
    np.savez_compressed(path, **arrays)
    return len(arrays) // 3
