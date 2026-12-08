"""
Packaging: WCS-correct cutouts (design doc stage 6).

Deviation from the legacy datasets, deliberately: cutout headers keep the
WCS, units and exposure metadata the legacy stripped-header files lost.
"""

from pathlib import Path
from typing import Tuple

import numpy as np

# Header keys a cutout keeps from the mosaic. ACS names its filter wheels
# FILTER1/FILTER2 and has no FILTER, so all three are copied: a cutout of an
# ACS mosaic would otherwise carry no filter at all.
COPIED_KEYS = (
    "BUNIT",
    "EXPTIME",
    "TEXPTIME",
    "FILTER",
    "FILTER1",
    "FILTER2",
    "INSTRUME",
    "DETECTOR",
    "TELESCOP",
    "PHOTFLAM",
    "PHOTPLAM",
    "PHOTZPT",
    "PHOTMODE",
)

# The subset that identifies the instrument and bandpass, for products with
# no WCS of their own (the PSF).
_PSF_KEYS = ("FILTER", "FILTER1", "FILTER2", "INSTRUME", "DETECTOR", "TELESCOP")


def make_cutout(
    data: np.ndarray,
    header,
    ra: float,
    dec: float,
    shape: Tuple[int, int],
):
    """Cut `shape` around (ra, dec); returns (cut_data, out_header, center_xy)."""
    from astropy.coordinates import SkyCoord
    from astropy.nddata import Cutout2D
    from astropy.wcs import WCS

    coord = SkyCoord(ra, dec, unit="deg")
    cut = Cutout2D(data, coord, shape, wcs=WCS(header), mode="strict")

    out_header = cut.wcs.to_header()
    for key in COPIED_KEYS:
        if key in header:
            out_header[key] = header[key]
    center = cut.wcs.world_to_pixel_values(ra, dec)
    return cut.data, out_header, (float(center[0]), float(center[1]))


def psf_header(header, pixel_scale: float, method=None):
    """
    Header for psf.fits / psf_full.fits: the instrument and bandpass of the
    mosaic the PSF belongs to, its pixel scale and how it was made. The PSF
    is a kernel, not a sky image, so it carries no WCS.
    """
    from astropy.io import fits

    out = fits.Header()
    for key in _PSF_KEYS:
        if key in header:
            out[key] = header[key]
    out["PIXSCALE"] = (float(pixel_scale), "arcsec per pixel")
    if method is not None:
        out["PSFMETH"] = (str(method)[:68], "PSF construction method")
    return out


def write_fits(data: np.ndarray, header, out_path: Path) -> None:
    from astropy.io import fits

    fits.PrimaryHDU(data.astype(np.float32), header=header).writeto(
        out_path, overwrite=True
    )


def cutout_to_fits(
    data: np.ndarray,
    header,
    ra: float,
    dec: float,
    shape: Tuple[int, int],
    out_path: Path,
    extra_header: dict = None,
) -> np.ndarray:
    """Cut and write in one step (kept for callers with no post-processing)."""
    cut_data, out_header, _ = make_cutout(data, header, ra, dec, shape)
    if extra_header:
        for key, value in extra_header.items():
            out_header[key] = value
    write_fits(cut_data, out_header, out_path)
    return cut_data
