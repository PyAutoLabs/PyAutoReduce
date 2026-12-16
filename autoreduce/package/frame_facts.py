"""
Sky-frame facts of the packaged mosaic products (docs/design/fits_contract.md).

PyAutoReduce writes every mosaic product north-up, east-left, with a full
WCS: CD1_1 < 0, CD2_2 > 0, no rotation, identical across the HDUs of one
dataset. That is the frame the north-up imaging epic's
``orientation="wcs"`` import in PyAutoArray accepts. This module reads the
facts back from a written header, in pure astropy (rule R2: the library
imports no PyAuto* package), and records them in ``reduction.json`` under
the ``sky_frame`` key.

The exception is the NIRC2 native backend: its pixels keep the detector
orientation, so it writes an honest, rotated WCS built from the rotator
angle, or no celestial WCS at all when the angle cannot be derived
(``ROTATOR_LABEL_BACKENDS``; contract known deviation 1).

The matrix convention is the one PyAutoArray's
``orientation.celestial_matrix_from`` uses: ``[[east/dx, east/dy],
[north/dx, north/dy]]`` in degrees per pixel, at the reference pixel, with x
the FITS column axis and y the FITS row axis. For a TAN header at its
reference pixel that is the CD matrix (``CDi_j``, or ``PCi_j`` times
``CDELTi``), so the linear matrix is read directly.

PyAutoReduce never writes the ``PYROWS`` card: it is PyAutoArray's own record
that a file's rows are already in memory order, and a loader that sees it
refuses an orientation-resolving import. See the contract document.
"""

import math
from typing import Dict, Optional

import numpy as np

CONTRACT_DOC = "docs/design/fits_contract.md"
CONTRACT_VERSION = 1

# Relative tolerance on the off-axis term of a one-pixel step, the same value
# as PyAutoArray's ``orientation.WCS_ROTATION_TOLERANCE``: a header this
# module calls north-up is one ``orientation="wcs"`` accepts.
ROTATION_TOLERANCE = 1.0e-6

ORIENTATION_NORTH_UP = "north_up_east_left"
ORIENTATION_EAST_RIGHT = "east_right"
ORIENTATION_SOUTH_UP = "south_up"
ORIENTATION_ROTATED = "rotated"
ORIENTATION_NO_WCS = "no_wcs"

# The card PyAutoArray stamps on files it writes. Named here only so the
# conformance test can assert it is absent; PyAutoReduce never writes it.
PYROWS_KEY = "PYROWS"

# Combine backends whose output pixels are resampled onto the header's WCS
# grid (AstroDrizzle with final_rot=0, calwebb_image3 resample with
# rotation=0).
PIXELS_FOLLOW_WCS_BACKENDS = ("astrodrizzle", "jwst_image3")

# Backends whose pixels stay in the detector orientation and whose WCS label
# is built from the rotator angle (PyAutoReduce#123): the pixels follow the
# label only when the combine provenance says ``wcs_from_rotator``. Without
# it the delivered products carry no celestial WCS at all.
ROTATOR_LABEL_BACKENDS = ("nirc2_native",)

_ROTATOR_LABEL_CAVEAT = (
    "the pixels keep the detector orientation and the WCS is rotated to "
    "match, built from the header rotator keywords (PA source recorded; "
    "checked against Gaia to about 0.1 deg); CRVAL is placed at the grid centre by "
    "assumption, not by locating the target; the products are rotated, so "
    "load them with orientation='native' (fits_contract.md, known deviations)"
)

# Celestial WCS cards removed from a delivered product that must make no
# sky-orientation claim (header keyword prefixes and exact names).
_WCS_CARD_PREFIXES = (
    "CTYPE", "CRVAL", "CRPIX", "CDELT", "CUNIT", "CROTA", "CD1_", "CD2_",
    "PC1_", "PC2_", "PV1_", "PV2_",
)
_WCS_CARD_NAMES = (
    "WCSAXES", "RADESYS", "EQUINOX", "LONPOLE", "LATPOLE", "MJDREF",
    "DATEREF", "WCSNAME",
)


def strip_celestial_wcs(header):
    """A copy of ``header`` with every celestial WCS card removed."""
    out = header.copy()
    for key in list(out.keys()):
        if key in _WCS_CARD_NAMES or key.startswith(_WCS_CARD_PREFIXES):
            out.remove(key, ignore_missing=True, remove_all=True)
    return out


def rotator_label_ok(combine_backend: str, combine_provenance: Optional[Dict]) -> bool:
    """
    False only for a rotator-label backend whose combine could not build the
    label from the rotator angle: its delivered products then get no
    celestial WCS (``strip_celestial_wcs``).
    """
    if combine_backend not in ROTATOR_LABEL_BACKENDS:
        return True
    return bool((combine_provenance or {}).get("wcs_from_rotator"))


def celestial_matrix_from(header) -> Optional[np.ndarray]:
    """
    ``[[east/dx, east/dy], [north/dx, north/dy]]`` (degrees per pixel) of the
    header's celestial WCS, or None when it has no celestial WCS.
    """
    import warnings

    from astropy.wcs import WCS

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            wcs = WCS(header, naxis=2)
        except Exception:  # noqa: BLE001 - an unreadable WCS is "no WCS" here
            return None
    if not wcs.has_celestial:
        return None
    if (wcs.wcs.lng, wcs.wcs.lat) != (0, 1):
        return None
    return np.asarray(wcs.celestial.pixel_scale_matrix, dtype=float)


def orientation_from(matrix: Optional[np.ndarray]) -> str:
    """Name the frame a celestial matrix describes (see the module docstring)."""
    if matrix is None:
        return ORIENTATION_NO_WCS
    m = np.asarray(matrix, dtype=float)
    if (
        m[0, 0] == 0.0
        or m[1, 1] == 0.0
        or abs(m[1, 0]) > ROTATION_TOLERANCE * abs(m[0, 0])
        or abs(m[0, 1]) > ROTATION_TOLERANCE * abs(m[1, 1])
    ):
        return ORIENTATION_ROTATED
    if m[0, 0] > 0.0:
        return ORIENTATION_EAST_RIGHT
    if m[1, 1] < 0.0:
        return ORIENTATION_SOUTH_UP
    return ORIENTATION_NORTH_UP


def y_axis_angle_deg(matrix: np.ndarray) -> float:
    """
    Position angle of the image +y axis, degrees east of north, in [0, 360).
    0 for a north-up image.
    """
    m = np.asarray(matrix, dtype=float)
    return float(math.degrees(math.atan2(m[0, 1], m[1, 1])) % 360.0)


def wcs_signature(header) -> Optional[Dict]:
    """The parts of a header's celestial WCS two registered HDUs must share."""
    import warnings

    from astropy.wcs import WCS

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            wcs = WCS(header, naxis=2)
        except Exception:  # noqa: BLE001
            return None
    if not wcs.has_celestial:
        return None
    return {
        "ctype": [str(c) for c in wcs.wcs.ctype],
        "crval": [float(v) for v in wcs.wcs.crval],
        "crpix": [float(v) for v in wcs.wcs.crpix],
        "matrix": np.asarray(wcs.pixel_scale_matrix, dtype=float).tolist(),
        "radesys": str(wcs.wcs.radesys),
    }


def headers_agree(*headers) -> bool:
    """True when every header carries the same celestial WCS (exactly)."""
    signatures = [wcs_signature(h) for h in headers]
    if any(s is None for s in signatures):
        return False
    return all(s == signatures[0] for s in signatures[1:])


def frame_facts_from(header, units: Optional[str] = None) -> Dict:
    """
    The frame facts of one written mosaic header, JSON-safe: orientation,
    the celestial matrix, its signs, the +y position angle, the pixel scale
    (arcsec per pixel, x then y), the projection and the units.
    """
    matrix = celestial_matrix_from(header)
    orientation = orientation_from(matrix)
    facts = {
        "contract": CONTRACT_DOC,
        "contract_version": CONTRACT_VERSION,
        "orientation": orientation,
        "units": str(units if units is not None else header.get("BUNIT", "unknown")),
        "pyrows_written": PYROWS_KEY in header,
    }
    if matrix is None:
        facts.update(
            cd_matrix_deg=None,
            cd1_1_negative=None,
            cd2_2_positive=None,
            y_axis_pa_deg=None,
            pixel_scale_arcsec=None,
            ctype=None,
        )
        return facts
    facts.update(
        cd_matrix_deg=[[float(v) for v in row] for row in matrix],
        cd1_1_negative=bool(matrix[0, 0] < 0.0),
        cd2_2_positive=bool(matrix[1, 1] > 0.0),
        y_axis_pa_deg=y_axis_angle_deg(matrix),
        pixel_scale_arcsec=[
            float(np.hypot(matrix[0, 0], matrix[1, 0]) * 3600.0),
            float(np.hypot(matrix[0, 1], matrix[1, 1]) * 3600.0),
        ],
        ctype=[str(header.get("CTYPE1", "")), str(header.get("CTYPE2", ""))],
    )
    return facts


def mosaic_frame_record(
    data_header,
    noise_header,
    combine_backend: str,
    units: Optional[str] = None,
    weight_header=None,
    combine_provenance: Optional[Dict] = None,
) -> Dict:
    """
    The ``reduction.json`` ``sky_frame`` block for one packaged dataset:
    the facts of ``data.fits``, whether ``noise_map.fits`` carries the same
    WCS, whether the pixels follow that WCS, and the verdict. The PSF
    products are kernels on the mosaic's pixel grid and carry no WCS.
    ``combine_provenance`` (the record's ``drizzle`` block) says whether a
    rotator-label backend built its WCS from the rotator angle.
    """
    facts = frame_facts_from(data_header, units=units)
    others = [noise_header] + ([weight_header] if weight_header is not None else [])
    hdus_agree = headers_agree(data_header, *others)
    rotator_label = combine_backend in ROTATOR_LABEL_BACKENDS
    prov = combine_provenance or {}
    if rotator_label:
        pixels_follow_wcs = bool(prov.get("wcs_from_rotator")) and (
            facts["orientation"] != ORIENTATION_NO_WCS
        )
    else:
        pixels_follow_wcs = combine_backend in PIXELS_FOLLOW_WCS_BACKENDS
    record = {
        **facts,
        "wcs_products": ["data.fits", "noise_map.fits"]
        + (["weight.fits"] if weight_header is not None else []),
        "hdus_agree": bool(hdus_agree),
        "kernel_products": {
            "products": ["psf.fits", "psf_full.fits"],
            "frame": "mosaic pixel grid (rows and columns as data.fits); no WCS",
        },
        "combine_backend": combine_backend,
        "pixels_follow_wcs": bool(pixels_follow_wcs),
        "conforms": bool(
            facts["orientation"] == ORIENTATION_NORTH_UP
            and hdus_agree
            and pixels_follow_wcs
            and not facts["pyrows_written"]
        ),
    }
    if rotator_label:
        record["wcs_from_rotator"] = bool(prov.get("wcs_from_rotator"))
        record["sky_pa_deg"] = prov.get("sky_pa_deg")
        record["pa_source"] = prov.get("pa_source")
        if pixels_follow_wcs:
            record["caveat"] = _ROTATOR_LABEL_CAVEAT
        else:
            reason = prov.get("wcs_fallback_reason") or (
                "the combine did not record a rotator-built WCS label"
            )
            record["no_wcs_reason"] = reason
            record["caveat"] = (
                "no celestial WCS on the products: the sky position angle "
                f"could not be derived ({reason}); the pixels keep the "
                "detector orientation, so load them with "
                "orientation='native' (fits_contract.md, known deviations)"
            )
    elif not pixels_follow_wcs:
        record["caveat"] = (
            "the pixels do not follow the header WCS; do not load with "
            "orientation='wcs' (fits_contract.md, known deviations)"
        )
    return record
