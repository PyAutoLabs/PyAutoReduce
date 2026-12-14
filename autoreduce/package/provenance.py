"""
The provenance record (design doc stage 6): ``reduction.json`` restores
permanently what the legacy stripped-header datasets lost — where every
pixel came from and how it was made.
"""

import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence


_PACKAGES = (
    "autoreduce",
    "astropy",
    "numpy",
    "photutils",
    "drizzlepac",
    "astroquery",
    # CRDS assigns the reference files; its version is part of the
    # calibration state (see `calibration_state`).
    "crds",
    "matplotlib",
)


def _git_state(directory: Path) -> Dict[str, Optional[object]]:
    """
    The commit (and whether the tree is dirty) of the checkout holding
    `directory`. A development install reports ``9999.0.0.dev0`` as its
    version, so the commit is the only thing that pins the code. Both are
    None unless that checkout tracks this file: a wheel installed into a
    virtualenv inside some other git repository must not record that
    repository's commit.
    """
    try:
        tracked = subprocess.run(
            ["git", "ls-files", "--error-unmatch", Path(__file__).name],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if tracked.returncode != 0:
            return {"commit": None, "dirty": None}
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if commit.returncode != 0:
            return {"commit": None, "dirty": None}
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=10,
        )
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
        return {"commit": commit.stdout.strip(), "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def software_versions() -> Dict[str, object]:
    versions: Dict[str, object] = {"python": platform.python_version()}
    for package in _PACKAGES:
        try:
            versions[package] = __import__(package).__version__
        except Exception:
            versions[package] = "not-installed"
    git = _git_state(Path(__file__).resolve().parent)
    versions["autoreduce_git_commit"] = git["commit"]
    versions["autoreduce_git_dirty"] = git["dirty"]
    return versions


def _value(header, key: str):
    """A header value as a JSON-safe scalar; None when the key is absent."""
    if header is None or key not in header:
        return None
    value = header[key]
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return str(value)


def _sci_extensions(hdul) -> List:
    return [hdu for hdu in hdul if hdu.name == "SCI"]


def _chip_sky_fields(hdul, hdu, spec, adapter) -> Dict:
    """
    The measured sky of one HST chip for ``exposure_facts``
    (:func:`autoreduce.sky.exposure.hst_chip_sky`): level, clipped scatter,
    pixel count and method, in the chip's own units (``bunit``). Recorded,
    never raised: a chip whose sky cannot be measured keeps the reason in
    ``sky_error``.
    """
    from astropy.wcs import WCS

    from ..sky.exposure import hst_chip_sky

    out = {"bunit": _value(hdu.header, "BUNIT")}
    try:
        wcs = WCS(hdu.header, fobj=hdul, naxis=2)
        x, y = wcs.world_to_pixel_values(spec.ra, spec.dec)
        sky = hst_chip_sky(hdul, int(hdu.ver), (float(x), float(y)), adapter.native_scale)
    except Exception as exc:  # noqa: BLE001 - provenance records, never raises
        out["sky_error"] = f"{type(exc).__name__}: {exc}"
        return out
    out.update(
        sky_measured=sky["level"],
        sky_scatter=sky["scatter"],
        n_sky_pixels=sky["n_pixels"],
        sky_method=sky["method"],
    )
    return out


def exposure_facts(paths: Sequence[Path], spec=None, adapter=None) -> List[Dict]:
    """
    The facts each combined exposure contributes, read from its own headers.

    Exposure time, the commanded dither offset (POSTARG), roll (ORIENTAT)
    and the WCS solution the exposure was aligned with identify what was
    combined. Keys a header does not carry are recorded as None, never
    guessed.

    Sky, per chip: ``mdrizsky`` is the ``MDRIZSKY`` keyword as the file
    holds it. That is not the sky. MAST's pipeline wrote it, and for WFC3/IR
    its MDRIZTAB uses ``skymethod="match"``, which records only each
    exposure's offset from the faintest one (0.00-0.10 e-/s on slacs1430+4105
    F160W against a blank sky of 0.44-0.54 e-/s); the library's own drizzle
    does not rewrite the keyword in its inputs (see
    :mod:`autoreduce.sky.exposure`). Given ``spec`` and an HST ``adapter``,
    each chip also records the sky measured on it (``sky_measured``,
    ``sky_scatter``, ``n_sky_pixels``, ``sky_method``, units ``bunit``).
    """
    from astropy.io import fits

    measure = (
        spec is not None
        and adapter is not None
        and getattr(adapter, "observatory", None) == "hst"
    )
    facts = []
    for path in paths:
        with fits.open(path) as hdul:
            primary = hdul[0].header
            scis = _sci_extensions(hdul)
            first = scis[0].header if scis else None
            facts.append(
                {
                    "file": Path(path).name,
                    "rootname": _value(primary, "ROOTNAME"),
                    "asn_id": _value(primary, "ASN_ID"),
                    "exptime": _value(primary, "EXPTIME"),
                    "date_obs": _value(primary, "DATE-OBS"),
                    "time_obs": _value(primary, "TIME-OBS"),
                    "postarg1": _value(primary, "POSTARG1"),
                    "postarg2": _value(primary, "POSTARG2"),
                    "pattern": _value(primary, "PATTERN1"),
                    "pattern_step": _value(primary, "PATTSTEP"),
                    "orientat": _value(first, "ORIENTAT"),
                    "wcsname": _value(first, "WCSNAME"),
                    "chips": [
                        {
                            "extver": int(hdu.ver),
                            "ccdchip": _value(hdu.header, "CCDCHIP"),
                            "mdrizsky": _value(hdu.header, "MDRIZSKY"),
                            "photflam": _value(hdu.header, "PHOTFLAM"),
                            **(
                                _chip_sky_fields(hdul, hdu, spec, adapter)
                                if measure
                                else {}
                            ),
                        }
                        for hdu in scis
                    ],
                }
            )
    return facts


def exposure_footprints(paths: Sequence[Path]) -> List[Dict]:
    """
    The sky footprint of every SCI chip of every exposure: its four corner
    (RA, Dec) in degrees through the full distortion model. The report's
    footprint panel draws them, so ``reduction.json`` keeps it after the
    exposures are evicted. A chip whose WCS cannot be read is recorded with
    the error instead of corners.
    """
    import warnings

    from astropy.io import fits
    from astropy.wcs import WCS, FITSFixedWarning

    out = []
    for path in paths:
        with fits.open(path) as hdul, warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            for hdu in _sci_extensions(hdul):
                entry = {"file": Path(path).name, "extver": int(hdu.ver)}
                try:
                    corners = WCS(hdu.header, fobj=hdul).calc_footprint()
                    entry["corners_radec"] = [[float(ra), float(dec)] for ra, dec in corners]
                except Exception as exc:  # noqa: BLE001 - recorded, never raised
                    entry["error"] = f"{type(exc).__name__}: {exc}"
                out.append(entry)
    return out


# Primary-header keywords that end like reference files but are not CRDS
# assignments.
_NOT_REFERENCES = ("ASN_TAB",)

PHOTOMETRY_KEYS = ("PHOTFLAM", "PHOTPLAM", "PHOTZPT", "PHOTMODE")


def reference_files(primary_header) -> Dict[str, str]:
    """The reference-file keywords (``*FILE``/``*TAB``) of one exposure."""
    return {
        key: str(primary_header[key])
        for key in primary_header
        if key.endswith(("FILE", "TAB")) and key not in _NOT_REFERENCES
    }


def _one_or_all(values: List):
    """The single value when every exposure agrees, else the list."""
    distinct = list(dict.fromkeys(values))
    return distinct[0] if len(distinct) == 1 else distinct


def calibration_state(
    paths: Sequence[Path], mosaic_header=None, references_synced: bool = None
) -> Dict:
    """
    The calibration a dataset depends on, for a rerun to reproduce or diff.

    ``bestrefs`` are the reference files the headers point at after the CRDS
    sync, which the drizzle stage (IVM weights, distortion) uses. The FLC
    pixels themselves were calibrated by MAST's pipeline; PyAutoReduce does
    not re-run calacs.

    CRDS re-syncs on every reduction and may reassign reference files, so
    the context (CRDS_CTX), the CRDS version (CRDS_VER) and the files each
    exposure points at are recorded as the headers hold them after the
    sync. The photometric keywords come from the drizzled mosaic header,
    which the data's units relate to.
    """
    from astropy.io import fits

    contexts, versions, bestrefs = [], [], {}
    for path in paths:
        primary = fits.getheader(path, 0)
        contexts.append(_value(primary, "CRDS_CTX"))
        versions.append(_value(primary, "CRDS_VER"))
        bestrefs[Path(path).name] = reference_files(primary)
    state = {
        "crds_context": _one_or_all(contexts) if contexts else None,
        "crds_version": _one_or_all(versions) if versions else None,
        "references_synced": references_synced,
        "bestrefs": bestrefs,
    }
    for key in PHOTOMETRY_KEYS:
        state[key.lower()] = _value(mosaic_header, key)
    return state


def write_reduction_json(out_dir: Path, record: Dict) -> Path:
    """Write the accumulated per-stage provenance with a metadata envelope."""
    payload = {
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "software": software_versions(),
        **record,
    }
    path = Path(out_dir) / "reduction.json"
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path
