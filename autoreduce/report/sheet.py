"""
``reduction.png``: one quality sheet per reduced dataset.

Imported only by :func:`autoreduce.report.report`, so ``import autoreduce``
never loads matplotlib. Uses the Agg backend through the object API
(``matplotlib.figure.Figure``), which never opens a window and never
touches pyplot's global state.

Every panel reads its own input; a missing or unreadable input gives a
labelled empty panel, never an exception. Which PSF route or fit made a
model is said in legends only, never in panel titles or annotations.
"""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from . import text as text_mod

# Noise-map values at/above this are masked-by-noise pixels (noise.rms).
_MASKED_NOISE = 1.0e6
_MAX_STARS = 6


def _figure(figsize):
    import matplotlib

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure

    return Figure(figsize=figsize, dpi=100)


def _read_fits(path: Path) -> Optional[np.ndarray]:
    try:
        from astropy.io import fits

        with fits.open(path) as hdul:
            hdu = next(h for h in hdul if h.data is not None)
            return np.asarray(hdu.data, dtype=float)
    except Exception:  # noqa: BLE001 - a missing file is an empty panel
        return None


def _read_header(path: Path):
    try:
        from astropy.io import fits

        return fits.getheader(path)
    except Exception:  # noqa: BLE001
        return None


def empty_panel(ax, title: str, message: str) -> None:
    """A labelled empty panel: the title, then why there is nothing to show."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=8, wrap=True,
            transform=ax.transAxes, color="0.35")


def _extent(shape, scale: Optional[float]):
    ny, nx = shape
    s = scale or 1.0
    return [-nx / 2 * s, nx / 2 * s, -ny / 2 * s, ny / 2 * s]


def _image(fig, ax, img, title, *, scale=None, cmap="gray", vmin=None, vmax=None, label="", norm=None,
           ticks=None):
    finite = img[np.isfinite(img)]
    if vmin is None and norm is None and finite.size:
        vmin, vmax = np.percentile(finite, [1.0, 99.7])
    if norm is None and vmin is not None and vmax is not None and not vmax > vmin:
        vmax = vmin + (abs(vmin) or 1.0)
    im = ax.imshow(img, origin="lower", cmap=cmap, vmin=vmin if norm is None else None,
                   vmax=vmax if norm is None else None, norm=norm, extent=_extent(img.shape, scale),
                   interpolation="nearest")
    ax.set_title(title, fontsize=10)
    if scale:
        ax.set_xlabel("arcsec", fontsize=8)
    ax.tick_params(labelsize=7)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    if ticks is not None:
        cb.set_ticks(ticks)
        cb.set_ticklabels([f"{t:g}" for t in ticks])
    cb.ax.tick_params(labelsize=7)
    if label:
        cb.set_label(label, fontsize=7)
    return im


def _asinh_norm(img):
    from matplotlib.colors import AsinhNorm

    finite = img[np.isfinite(img)]
    if not finite.size:
        return None
    lo, hi = np.percentile(finite, [1.0, 99.8])
    if not hi > lo:
        return None
    width = max(float(np.std(finite[(finite > lo) & (finite < np.percentile(finite, 60))])), 1e-12)
    return AsinhNorm(linear_width=3 * width, vmin=lo, vmax=hi if hi > lo else lo + 1)


# Signal-to-noise ticks offered on the colorbar (those inside the range are used).
_SNR_TICKS = (0, 3, 5, 10, 30, 100, 300, 1000, 3000, 10000)
# A sequential map: the panel runs from 0 up, never diverging about 0.
SNR_CMAP = "magma"


def snr_display(snr: np.ndarray) -> np.ndarray:
    """The signal-to-noise panel's image: negative values shown as 0 (NaN stays NaN)."""
    snr = np.asarray(snr, dtype=float)
    return np.where(np.isfinite(snr), np.clip(snr, 0.0, None), np.nan)


def snr_norm(snr: np.ndarray, linear_width: float = 3.0):
    """
    ``(norm, ticks)`` for the signal-to-noise panel: from 0 to the 99.5th
    percentile of the (negatives-clipped) S/N, with an asinh stretch linear
    within about 3 so sky noise stays visible and logarithmic beyond it so
    the arc and the lens core stay apart; colorbar ticks 0, 3, 5, 10, 30, ...
    """
    from matplotlib.colors import AsinhNorm

    shown = snr_display(snr)
    finite = shown[np.isfinite(shown)]
    top = float(np.percentile(finite, 99.5)) if finite.size else 10.0
    top = max(top, 2 * linear_width)
    ticks = [t for t in _SNR_TICKS if t <= top]
    return AsinhNorm(linear_width=linear_width, vmin=0.0, vmax=top), ticks


def _weight_cutout(folder: Path, data_header):
    """The drizzle weight map cut to ``data.fits``'s footprint, from ``work/``."""
    work = folder / "work"
    if data_header is None or not work.is_dir():
        return None
    candidates = sorted(work.glob("*_wht.fits")) or sorted(work.glob("*wht*.fits"))
    if not candidates:
        return None
    try:
        from astropy.io import fits
        from astropy.nddata import Cutout2D
        from astropy.wcs import WCS

        wcs = WCS(data_header)
        if not wcs.has_celestial:
            # A product shipped without a sky WCS (NIRC2 with no rotator
            # PA): there is no sky position to cut the work map at.
            return None
        ny, nx = int(data_header["NAXIS2"]), int(data_header["NAXIS1"])
        centre = wcs.pixel_to_world((nx - 1) / 2, (ny - 1) / 2)
        with fits.open(candidates[0]) as hdul:
            hdu = next(h for h in hdul if h.data is not None)
            cut = Cutout2D(np.asarray(hdu.data, dtype=float), centre, (ny, nx), wcs=WCS(hdu.header),
                           mode="partial", fill_value=np.nan)
        return cut.data
    except Exception:  # noqa: BLE001
        return None


def _sky_pixels(data, noise, exclude_radius_pix: float):
    """
    Pixels of blank sky: away from the lens, finite, not masked, and outside
    a dilated mask of everything detected above 2 sigma after a light
    smoothing.
    """
    from scipy import ndimage

    good = np.isfinite(data) & np.isfinite(noise) & (noise > 0) & (noise < _MASKED_NOISE)
    if good.sum() < 100:
        return None
    ny, nx = data.shape
    yy, xx = np.indices(data.shape)
    far = np.hypot(xx - (nx - 1) / 2, yy - (ny - 1) / 2) > exclude_radius_pix
    sky = np.median(data[good & far]) if (good & far).any() else np.median(data[good])
    smooth = ndimage.gaussian_filter(np.where(good, data - sky, 0.0), 1.5)
    noise_s = np.median(noise[good]) / 3.0  # 1.5-px Gaussian smoothing lowers white noise ~3x
    sources = ndimage.binary_dilation(smooth > 2.0 * noise_s, iterations=4)
    sel = good & far & ~sources
    if sel.sum() < 100:
        return None
    return sel


def _sky_histogram(ax, data, noise, record) -> None:
    title = "blank sky against the noise map"
    if data is None or noise is None or data.shape != noise.shape:
        empty_panel(ax, title, "data.fits or noise_map.fits missing")
        return
    scale = (record.get("package") or {}).get("pixel_scale") or (record.get("target") or {}).get("final_scale")
    exclude = 3.0 / scale if scale else min(data.shape) / 6
    sel = _sky_pixels(data, noise, exclude)
    if sel is None:
        empty_panel(ax, title, "too few blank-sky pixels in the cutout")
        return
    vals = data[sel]
    centre = np.median(vals)
    vals = vals - centre
    sigma_map = float(np.median(noise[sel]))
    mad = 1.4826 * float(np.median(np.abs(vals)))
    lim = 5 * sigma_map
    bins = np.linspace(-lim, lim, 61)
    ax.hist(vals, bins=bins, density=True, color="0.7", label=f"sky pixels ({vals.size})")
    x = np.linspace(-lim, lim, 400)
    for sig, style, label in ((sigma_map, "-", f"noise map, median sigma {sigma_map:.3g}"),
                              (mad, "--", f"measured pixel scatter {mad:.3g}")):
        ax.plot(x, np.exp(-0.5 * (x / sig) ** 2) / (sig * np.sqrt(2 * np.pi)), style, lw=1.3, label=label)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("pixel value minus sky", fontsize=8)
    ax.set_yticks([])
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.5, loc="upper right", frameon=False)


def tangent_offsets_arcmin(ra, dec, ra0: float, dec0: float):
    """
    Gnomonic (tangent-plane) offsets of ``(ra, dec)`` about ``(ra0, dec0)`` in
    arcmin: ``(east, north)``, east positive. RA differences enter through
    sine and cosine, so a field across RA 0/360 stays compact.
    """
    ra, dec = np.radians(np.asarray(ra, dtype=float)), np.radians(np.asarray(dec, dtype=float))
    a0, d0 = np.radians(float(ra0)), np.radians(float(dec0))
    dra = ra - a0
    cosc = np.sin(d0) * np.sin(dec) + np.cos(d0) * np.cos(dec) * np.cos(dra)
    east = np.cos(dec) * np.sin(dra) / cosc
    north = (np.cos(d0) * np.sin(dec) - np.sin(d0) * np.cos(dec) * np.cos(dra)) / cosc
    return np.degrees(east) * 60.0, np.degrees(north) * 60.0


def _cutout_outline(data_header, cut, scale, ra0, dec0):
    """
    The ``data.fits`` outline as tangent-plane offsets: its own WCS and shape
    when the header is there, else a ``cut`` (ny, nx) rectangle about the target.
    """
    if data_header is not None:
        try:
            import warnings

            from astropy.wcs import WCS, FITSFixedWarning

            ny, nx = int(data_header["NAXIS2"]), int(data_header["NAXIS1"])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FITSFixedWarning)
                w = WCS(data_header).celestial
            px = np.array([-0.5, nx - 0.5, nx - 0.5, -0.5, -0.5])
            py = np.array([-0.5, -0.5, ny - 0.5, ny - 0.5, -0.5])
            ra, dec = w.pixel_to_world_values(px, py)
            return tangent_offsets_arcmin(ra, dec, ra0, dec0)
        except Exception:  # noqa: BLE001 - fall back to the recorded shape
            pass
    if cut and scale:
        hy, hx = 0.5 * cut[0] * scale / 60.0, 0.5 * cut[1] * scale / 60.0
        return np.array([-hx, hx, hx, -hx, -hx]), np.array([-hy, -hy, hy, hy, -hy])
    return None


def _footprints(ax, record, data_header=None) -> None:
    """
    Exposure chip outlines about the target on the sky (PyAutoReduce#119,
    finding 8): tangent-plane offsets, east to the left (the axis is
    inverted once, on east-positive offsets), and the ``data.fits`` cutout
    drawn from its own WCS and shape.
    """
    title = "exposure footprints"
    acquire = record.get("acquire") or {}
    target = record.get("target") or {}
    fps = acquire.get("exposure_footprints") or []
    ra0, dec0 = target.get("ra"), target.get("dec")
    cut = (record.get("package") or {}).get("cutout_shape") or target.get("cutout_shape")
    scale = (record.get("package") or {}).get("pixel_scale") or target.get("final_scale")
    if fps and ra0 is not None and dec0 is not None:
        import matplotlib.colors as mcolors

        colours = list(mcolors.TABLEAU_COLORS.values())
        files = list(dict.fromkeys(f["file"] for f in fps))
        for fp in fps:
            corners = np.asarray(fp.get("corners_radec") or [], dtype=float)
            if corners.ndim != 2 or corners.shape[0] < 3:
                continue
            dx, dy = tangent_offsets_arcmin(corners[:, 0], corners[:, 1], ra0, dec0)
            c = colours[files.index(fp["file"]) % len(colours)]
            ax.fill(np.r_[dx, dx[0]], np.r_[dy, dy[0]], fill=False, edgecolor=c, lw=1.0)
        for i, f in enumerate(files):
            ax.plot([], [], color=colours[i % len(colours)], label=f)
        outline = _cutout_outline(data_header, cut, scale, ra0, dec0)
        if outline is not None:
            ax.plot(outline[0], outline[1], "k-", lw=1.2, label="data.fits cutout")
        ax.plot([0], [0], "k+", ms=8)
        ax.set_aspect("equal")
        ax.invert_xaxis()  # east (positive offsets) to the left
        ax.set_xlabel("<- east   offset (arcmin)", fontsize=8)
        ax.set_ylabel("north offset (arcmin)", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, loc="lower left", frameon=False)
        return
    facts = acquire.get("exposure_facts") or []
    offs = [(f.get("file"), f.get("postarg1"), f.get("postarg2")) for f in facts
            if f.get("postarg1") is not None and f.get("postarg2") is not None]
    if offs:
        for name, p1, p2 in offs:
            ax.plot([p1], [p2], "o", label=name)
        ax.set_title("exposure dither offsets", fontsize=10)
        ax.set_xlabel("POSTARG1 (arcsec)", fontsize=8)
        ax.set_ylabel("POSTARG2 (arcsec)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, frameon=False)
        ax.margins(0.3)
        return
    names = acquire.get("exposures")
    msg = "footprints not recorded"
    if names:
        msg += f"\n{len(names)} exposures:\n" + "\n".join(str(n) for n in names[:8])
    empty_panel(ax, title, msg)


def _panel(fig, spec, title: str, draw, pass_spec: bool = False) -> None:
    """
    Draw one panel; if drawing raises, remove whatever it added and show a
    labelled empty panel saying why. The sheet itself never fails on one
    bad input.
    """
    before = list(fig.axes)
    try:
        draw(spec if pass_spec else fig.add_subplot(spec))
    except Exception as err:  # noqa: BLE001 - one panel never fails the sheet
        for ax in [a for a in fig.axes if a not in before]:
            fig.delaxes(ax)
        empty_panel(fig.add_subplot(spec), title, f"could not draw this panel:\n{type(err).__name__}: {err}"[:200])


def _psf_panel(fig, ax, folder: Path, record, log: bool) -> None:
    if log:
        _psf_panels(fig, None, ax, folder, record)
    else:
        _psf_panels(fig, ax, None, folder, record)


def _psf_panels(fig, ax_lin, ax_log, folder: Path, record) -> None:
    psf = _read_fits(folder / "psf.fits")
    full = _read_fits(folder / "psf_full.fits")
    route = text_mod.psf_summary(record.get("psf") or {}) if record.get("psf") else None
    if ax_lin is None:
        pass
    elif psf is None:
        empty_panel(ax_lin, "PSF (linear)", "psf.fits missing")
    else:
        _image(fig, ax_lin, psf, "PSF (linear)", cmap="viridis", vmin=0, vmax=float(np.nanmax(psf)) or 1.0)
        if route:
            # The route is a legend entry on a drawn element (the half-maximum
            # contour), placed under the panel: no text on the image itself.
            peak = float(np.nanmax(psf))
            ext = _extent(psf.shape, None)
            ax_lin.contour(psf, levels=[0.5 * peak], colors="w", linewidths=0.8, origin="lower", extent=ext)
            from matplotlib.lines import Line2D

            ax_lin.legend(handles=[Line2D([], [], color="0.3", lw=0.8, label=f"half maximum: {route}")],
                          fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.04), frameon=False)
    if ax_log is None:
        return
    if full is None:
        empty_panel(ax_log, "PSF (log)", "psf_full.fits missing")
    else:
        from matplotlib.colors import LogNorm

        peak = float(np.nanmax(full)) if np.isfinite(full).any() else 0.0
        if peak <= 0:
            empty_panel(ax_log, "PSF (log)", "psf_full.fits has no positive pixels")
            return
        img = np.where(full > peak * 1e-5, full, peak * 1e-5) / peak
        _image(fig, ax_log, img, "PSF full (log, / peak)", cmap="magma", norm=LogNorm(vmin=1e-5, vmax=1.0))


def _choose_stars(validation: Dict, stamps) -> List[str]:
    """Up to three held-out stars, brightest first, that have stamps."""
    rows = ((validation.get("heldout_chi2") or {}).get("rows")) or []
    rows = sorted(rows, key=lambda r: -(r.get("peak_data") or 0))
    out = [r["star"] for r in rows if f"heldout/{r['star']}/data" in stamps]
    if not out:  # older layouts or no held-out rows: any drizzle stamp
        out = sorted({k.split("/")[2] for k in stamps if k.startswith("aliasing/drizzle/")})
        return [s for s in out][: _MAX_STARS]
    return out[:_MAX_STARS]


def _star_key(stamps, star: str) -> Optional[str]:
    for prefix in (f"heldout/{star}", f"aliasing/drizzle/{star}"):
        if f"{prefix}/data" in stamps:
            return prefix
    return None


def _stars(fig, spec_area, folder: Path, record) -> None:
    validation = record.get("validation") or {}
    headline = text_mod.star_headline(record.get("validation"))
    title = "stars: data, model, residual"
    stamps_rel = validation.get("stamps_file")
    stamps = None
    if stamps_rel:
        try:
            stamps = dict(np.load(folder / stamps_rel))
        except Exception:  # noqa: BLE001
            stamps = None
    stars = _choose_stars(validation, stamps) if stamps else []
    if not stars:
        ax = fig.add_subplot(spec_area)
        if not record:
            msg = "no reduction.json: no star tests recorded"
        elif not headline.get("recorded"):
            msg = f"star tests {headline.get('why')}"
        elif not stamps_rel:
            msg = "no star stamps were written"
        elif stamps is None:
            msg = f"{stamps_rel} missing"
        else:
            msg = "no star stamps to show"
        empty_panel(ax, title, msg)
        return
    sub = spec_area.subgridspec(3, max(len(stars), 3), wspace=0.05, hspace=0.08)
    # Which PSF made the model row: a legend under the stamps, never a title.
    held = (validation.get("heldout_chi2") or {}).get("summary") or {}
    route = text_mod.psf_summary(record.get("psf") or {}) if record.get("psf") else ""
    model_label = "model: " + "; ".join(p for p in (held.get("psf"), route) if p) if (held.get("psf") or route) else ""
    for j, star in enumerate(stars):
        key = _star_key(stamps, star)
        data, model, resid = (stamps[f"{key}/{k}"].astype(float) for k in ("data", "model", "resid"))
        peak = float(np.nanmax(data)) or 1.0
        lo = float(np.nanpercentile(data, 5))
        for i, (img, kw) in enumerate(((data, dict(cmap="gray", vmin=lo, vmax=peak)),
                                       (model, dict(cmap="gray", vmin=lo, vmax=peak)),
                                       (resid, dict(cmap="RdBu_r", vmin=-0.1 * peak, vmax=0.1 * peak)))):
            ax = fig.add_subplot(sub[i, j])
            ax.imshow(img, origin="lower", interpolation="nearest", **kw)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(star, fontsize=8)
            if j == 0:
                ax.set_ylabel(("data", "model", "residual\n(+-10% of peak)")[i], fontsize=8)
            if i == 2 and j == 0 and model_label:
                from matplotlib.patches import Patch

                ax.legend(handles=[Patch(facecolor="0.6", edgecolor="0.3", label=model_label)], fontsize=7,
                          loc="upper left", bbox_to_anchor=(0.0, -0.04), frameon=False)


def _numbers(ax, record) -> None:
    headline = text_mod.star_headline(record.get("validation"))
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("PSF on stars: numbers", fontsize=10)
    import textwrap

    if headline.get("items"):
        lines = []
        for k, v in headline["items"]:
            lines += textwrap.wrap(f"{k}:", 46) + textwrap.wrap(str(v), 46, initial_indent="    ",
                                                                subsequent_indent="    ")
    elif not record:
        lines = textwrap.wrap("No reduction.json in this folder, so no star tests are recorded.", 46)
    else:
        lines = textwrap.wrap(f"Star tests {headline.get('why', 'not recorded')}.", 46)
        if not record.get("validation"):
            lines += [""] + textwrap.wrap("Reduce again with the current PyAutoReduce to get them.", 46)
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=7.2, transform=ax.transAxes,
            family="monospace")



def build_sheet(folder: Path, record: Dict, out_path: Path, *, unrecorded: bool = False) -> Path:
    """Draw and save the mosaic sheet; returns ``out_path``."""
    folder = Path(folder)
    fig = _figure((17, 13))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.15], hspace=0.35, wspace=0.3, top=0.95)
    target = record.get("target") or {}
    name = target.get("name") or folder.name
    instrument = record.get("instrument") or target.get("instrument")
    label = text_mod.INSTRUMENT_LABEL.get(instrument, instrument or "")
    if unrecorded:
        header = f"{name}: no reduction.json in this folder (assembled dataset)"
    else:
        header = f"{name}   {label} {target.get('filter_name', '')}   reduced {record.get('written_at', '?')}"
    fig.suptitle(header, fontsize=13, y=0.985)

    data = _read_fits(folder / "data.fits")
    noise = _read_fits(folder / "noise_map.fits")
    data_header = _read_header(folder / "data.fits")
    scale = (record.get("package") or {}).get("pixel_scale") or target.get("final_scale")
    if scale is None and data_header is not None:
        try:
            from astropy.wcs import WCS
            from astropy.wcs.utils import proj_plane_pixel_scales

            scale = float(proj_plane_pixel_scales(WCS(data_header))[0] * 3600.0)
        except Exception:  # noqa: BLE001
            scale = None
    units = (record.get("package") or {}).get("data_units") or (
        str(data_header.get("BUNIT", "")) if data_header is not None else "")
    noise_show = None
    if noise is not None:
        noise_show = np.where(noise >= _MASKED_NOISE, np.nan, noise)

    def data_panel(ax):
        if data is None:
            return empty_panel(ax, "data", "data.fits missing")
        _image(fig, ax, data, "data", scale=scale, cmap="gray", norm=_asinh_norm(data), label=units)

    def noise_panel(ax):
        if noise_show is None:
            return empty_panel(ax, "noise map", "noise_map.fits missing")
        _image(fig, ax, noise_show, "noise map", scale=scale, cmap="viridis", label=units)

    def snr_panel(ax):
        if data is None or noise_show is None or data.shape != noise_show.shape:
            return empty_panel(ax, "signal-to-noise", "needs data.fits and noise_map.fits")
        snr = data / noise_show
        norm, ticks = snr_norm(snr)
        _image(fig, ax, snr_display(snr), "signal-to-noise", scale=scale, cmap=SNR_CMAP, norm=norm,
               label="data / noise (below 0 shown as 0)", ticks=ticks)

    def weight_panel(ax):
        wht = _read_fits(folder / "weight.fits")
        if wht is None:
            wht = _weight_cutout(folder, data_header)
        if wht is None:
            why = "no weight.fits (reduced before it was shipped)\nand no drizzle weight map in work/"
            return empty_panel(ax, "weight / coverage", why)
        wht = np.asarray(wht, dtype=float)
        med = np.nanmedian(wht[wht > 0]) if (wht > 0).any() else 1.0
        _image(fig, ax, wht / med, "weight / coverage", scale=scale, cmap="cividis", vmin=0, vmax=1.5,
               label="weight / median")

    _panel(fig, gs[0, 0], "data", data_panel)
    _panel(fig, gs[0, 1], "noise map", noise_panel)
    _panel(fig, gs[0, 2], "signal-to-noise", snr_panel)
    _panel(fig, gs[0, 3], "weight / coverage", weight_panel)
    _panel(fig, gs[1, 0], "exposure footprints", lambda ax: _footprints(ax, record, data_header))
    _panel(fig, gs[1, 1], "PSF (linear)", lambda ax: _psf_panel(fig, ax, folder, record, log=False))
    _panel(fig, gs[1, 2], "PSF (log)", lambda ax: _psf_panel(fig, ax, folder, record, log=True))
    _panel(fig, gs[1, 3], "blank sky against the noise map", lambda ax: _sky_histogram(ax, data, noise, record))
    _panel(fig, gs[2, 0:3], "stars: data, model, residual", lambda spec: _stars(fig, spec, folder, record),
           pass_spec=True)
    _panel(fig, gs[2, 3], "PSF on stars: numbers", lambda ax: _numbers(ax, record))

    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    return Path(out_path)


def build_frames_sheet(frames_dir: Path, manifest: Dict, out_path: Path, max_frames: int = 12) -> Path:
    """``frames/reduction.png``: each chip's data and, where it has one, its PSF."""
    frames_dir = Path(frames_dir)
    entries = (manifest.get("frames") or [])[:max_frames]
    n = max(len(entries), 1)
    ncol = min(n, 6)
    nrow = int(np.ceil(n / ncol))
    fig = _figure((2.8 * ncol, 5.4 * nrow))
    gs = fig.add_gridspec(2 * nrow, ncol, hspace=0.35, wspace=0.25)
    name = (manifest.get("target") or {}).get("name", "")
    fig.suptitle(f"{name}: single-exposure products ({len(manifest.get('frames') or [])} chips)", fontsize=12)
    if not entries:
        empty_panel(fig.add_subplot(gs[:, :]), "frames", "no frames in manifest.json")
    for i, entry in enumerate(entries):
        r, c = divmod(i, ncol)
        d = frames_dir / entry.get("dir", "")
        data = _read_fits(d / "data.fits")
        ax = fig.add_subplot(gs[2 * r, c])
        title = entry.get("dir", "?")
        if data is None:
            empty_panel(ax, title, "data.fits missing")
        else:
            _image(fig, ax, data, title, cmap="gray", norm=_asinh_norm(data))
        ax = fig.add_subplot(gs[2 * r + 1, c])
        psf = _read_fits(d / "psf_full.fits")
        if psf is None or not np.isfinite(psf).any() or np.nanmax(psf) <= 0:
            reason = (entry.get("psf") or {}).get("reason") or (entry.get("psf") or {}).get("method", "none")
            empty_panel(ax, "PSF", f"no PSF for this frame\n({reason})")
        else:
            from matplotlib.colors import LogNorm

            peak = float(np.nanmax(psf))
            img = np.where(psf > peak * 1e-4, psf, peak * 1e-4) / peak
            _image(fig, ax, img, "PSF (log, / peak)", cmap="magma", norm=LogNorm(vmin=1e-4, vmax=1))
            method = (entry.get("psf") or {}).get("method")
            if method:
                ax.plot([], [], " ", label=str(method))
                ax.legend(fontsize=6, loc="upper left", frameon=False, labelcolor="w", handlelength=0)
    fig.savefig(out_path, dpi=90, bbox_inches="tight")
    return Path(out_path)
