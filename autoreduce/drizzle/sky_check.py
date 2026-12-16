"""
Guard against AstroDrizzle's silent sky-matching fallback (PyAutoReduce#127).

When ``skymethod`` contains ``match``, drizzlepac runs stsci.skypac's
skymatch inside a bare ``except Exception``: if matching fails it logs
``Reverting sky computation ...`` and quietly subtracts one common sky
(``globalmin``, or ``localmin``) instead. The mosaic then keeps every
exposure's sky offset and nothing downstream notices. The known cause is
stsci.skypac <= 1.0.12 calling ``SphericalPolygon.iter_polygons_flat()``,
which spherical_geometry 1.4.0 removed; the ``hst`` extra pins
spherical_geometry below 1.4 for that reason.

`watch_drizzlepac_log` collects what drizzlepac logs during one run, from
Python logging and from the text the run appends to its ``runfile``;
`check_sky_method` turns that into the provenance record or raises
`SkyMatchFallbackError`.

`capture_ivm_sky` and `chip_sky_record` record, per input chip, the sky
drizzlepac put into the science run's IVM weight map (``drizzle.sky.chips``,
PyAutoReduce#129). The library-PSF drizzle
(:func:`autoreduce.psf.stdpsf.drizzle_library_psf`) reuses it so its weight
map equals the science one.

`check_flat_fields` reads the same log for drizzlepac's other silent
fallback: a flat field it cannot open becomes a constant 1 in the IVM weight
map, and so in the noise map (PyAutoReduce#132).
"""

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# The warning drizzlepac.sky logs when it abandons matching (drizzlepac 3.x).
SKY_FALLBACK_MARKER = "Reverting sky computation"

# The warning drizzlepac.imageObject.getflat logs before using a flat of 1 (3.x).
MISSING_FLAT_MARKER = "Cannot find flat field file"

# The SphericalPolygon method stsci.skypac's matcher calls (skymatch.py).
SKYPAC_POLYGON_METHOD = "iter_polygons_flat"

# AstroDrizzle's default ``runfile``; drizzlepac appends to it across runs.
DEFAULT_RUNFILE = "astrodrizzle.log"


class SkyMatchFallbackError(RuntimeError):
    """AstroDrizzle replaced the configured sky matching with a simpler method."""


class MissingFlatFieldError(RuntimeError):
    """AstroDrizzle could not open a flat field and used a constant 1 instead."""


class _ListHandler(logging.Handler):
    def __init__(self, lines: List[str]):
        super().__init__(level=logging.WARNING)
        self.lines = lines

    def emit(self, record):
        try:
            self.lines.append(record.getMessage())
        except Exception:  # never let log capture break a reduction
            pass


@contextmanager
def watch_drizzlepac_log(runfile: Path):
    """
    Collect drizzlepac's log text for the duration of one AstroDrizzle run.

    Yields a list that, after the block exits, holds the WARNING+ messages
    drizzlepac sent through Python logging plus the lines the run appended
    to ``runfile`` (only text written after entry, because drizzlepac
    appends to an existing runfile rather than replacing it).
    """
    lines: List[str] = []
    runfile = Path(runfile)
    start = runfile.stat().st_size if runfile.exists() else 0
    handler = _ListHandler(lines)
    logger = logging.getLogger("drizzlepac")
    logger.addHandler(handler)
    try:
        yield lines
    finally:
        logger.removeHandler(handler)
        if runfile.exists():
            with open(runfile, "r", errors="replace") as f:
                f.seek(start if runfile.stat().st_size >= start else 0)
                lines.extend(f.read().splitlines())


def sky_fallback_detected(lines: Iterable[str]) -> bool:
    """True if drizzlepac logged that it abandoned sky matching. Pure."""
    return any(SKY_FALLBACK_MARKER in line for line in lines)


def check_flat_fields(lines: Iterable[str]) -> None:
    """
    Raise `MissingFlatFieldError`, naming the files, if the log of one
    AstroDrizzle run shows a flat field it could not open. Pure.
    """
    missing = sorted(
        {
            line.split(MISSING_FLAT_MARKER, 1)[1].strip().strip("'")
            for line in lines
            if MISSING_FLAT_MARKER in line
        }
    )
    if missing:
        raise MissingFlatFieldError(
            f"AstroDrizzle could not open the flat field(s) {missing} and "
            f"silently used a constant 1 (log: '{MISSING_FLAT_MARKER}'). The "
            f"weight map, and the noise map built from it, would ignore the "
            f"flat. Check that the CRDS references are in the cache and that "
            f"jref/iref is an absolute path to them. See PyAutoReduce#132."
        )


def fallback_method(configured: str) -> str:
    """The method drizzlepac falls back to for a ``match`` skymethod. Pure."""
    return "globalmin" if "globalmin" in configured else "localmin"


def skypac_polygon_api_present() -> Optional[bool]:
    """
    Whether the installed spherical_geometry has the SphericalPolygon method
    stsci.skypac's matcher needs; None if spherical_geometry is absent.
    """
    try:
        from spherical_geometry.polygon import SphericalPolygon
    except ImportError:
        return None
    return hasattr(SphericalPolygon, SKYPAC_POLYGON_METHOD)


def check_sky_method(
    kwargs: Dict, lines: Iterable[str], api_present: Optional[bool] = None
) -> Dict:
    """
    The sky-subtraction provenance record for one AstroDrizzle run, raising
    `SkyMatchFallbackError` if a ``match`` skymethod was configured and the
    log shows drizzlepac fell back. ``api_present`` is the result of
    `skypac_polygon_api_present` (passed in so this stays pure); it only
    shapes the error message.
    """
    skysub = bool(kwargs.get("skysub", True))
    configured = kwargs.get("skymethod")
    fell_back = sky_fallback_detected(lines)
    record = {
        "skysub": skysub,
        "skymethod_configured": configured,
        "skymethod_used": configured if skysub else None,
        "sky_match_fallback": False,
    }
    if not (skysub and configured and "match" in configured):
        return record
    if fell_back:
        used = fallback_method(configured)
        if api_present is False:
            cause = (
                "the installed spherical_geometry has no "
                f"SphericalPolygon.{SKYPAC_POLYGON_METHOD}(), which "
                "stsci.skypac's matcher calls (spherical_geometry 1.4.0 "
                "removed it). Install the pin from PyAutoReduce's `hst` "
                "extra: pip install 'spherical_geometry>=1.3.5,<1.4'"
            )
        else:
            cause = (
                "drizzlepac swallowed the exception, so the cause is not "
                "known; run stsci.skypac's skymatch on the inputs directly "
                "to see it"
            )
        raise SkyMatchFallbackError(
            f"AstroDrizzle could not run skymethod={configured!r} and "
            f"silently reverted to {used!r} (log: '{SKY_FALLBACK_MARKER}'). "
            f"Each exposure's sky offset would stay in the mosaic. Likely "
            f"cause: {cause}. See PyAutoReduce#127."
        )
    return record


# Where a ``drizzle.sky.chips`` value came from.
CHIP_SKY_FROM_IVM = "drizzlepac buildIVMmask: the sky in the science IVM weight map"
CHIP_SKY_FROM_HEADER = "input SCI header MDRIZSKY after the science run (no IVM weight map was built)"


@contextmanager
def capture_ivm_sky():
    """
    Record the sky drizzlepac uses in each IVM weight map it builds in this
    process during the block.

    With ``final_wht_type="IVM"`` and no user IVM files, drizzlepac's
    ``imageObject.buildIVMmask`` (3.x) builds ``flat**2 / (dark + sky * flat
    + readnoise**2)`` with ``sky`` the chip's ``subtractedSky``. Yields a
    dict ``{(file name, extver): subtractedSky}`` filled as the weight maps
    are built; the method is restored on exit. The final drizzle runs in
    this process; a weight map built in a forked worker is not seen. If
    drizzlepac no longer has the method, nothing is captured (the caller
    falls back to the headers, said so in the record).
    """
    captured: Dict[Tuple[str, int], float] = {}
    try:
        from drizzlepac import imageObject as image_object
    except ImportError:
        yield captured
        return
    cls = image_object.baseImageObject
    original = getattr(cls, "buildIVMmask", None)
    if original is None:
        yield captured
        return

    def build_ivm_mask(self, chip, dqarr, scale):
        out = original(self, chip, dqarr, scale)
        try:
            sci_chip = self._image[self.scienceExt, chip]
            captured[(Path(self._filename).name, int(chip))] = float(sci_chip.subtractedSky)
        except Exception:  # never let the record break a reduction
            pass
        return out

    cls.buildIVMmask = build_ivm_mask
    try:
        yield captured
    finally:
        cls.buildIVMmask = original


def header_sky(exposures: Sequence) -> Dict[Tuple[str, int], Optional[float]]:
    """``{(file name, extver): MDRIZSKY}`` of each input's SCI headers (None if absent)."""
    from astropy.io import fits

    skies: Dict[Tuple[str, int], Optional[float]] = {}
    for path in exposures:
        with fits.open(path) as hdul:
            for h in hdul:
                if h.name == "SCI":
                    v = h.header.get("MDRIZSKY")
                    skies[(Path(path).name, int(h.ver))] = None if v is None else float(v)
    return skies


def chip_sky_record(
    captured: Dict[Tuple[str, int], float],
    header: Dict[Tuple[str, int], Optional[float]],
) -> Dict:
    """
    The ``drizzle.sky`` fields ``chips`` and ``chips_source``. Pure.

    ``chips`` lists ``{"file", "extver", "sky", "header_mdrizsky"}`` per
    input chip. ``sky`` is the value the science IVM used (``captured``);
    when no IVM weight map was built (another weight type, or a drizzlepac
    without ``buildIVMmask``) it is the chip's header MDRIZSKY after the run,
    which is what drizzlepac reads into ``subtractedSky`` (0 when absent).
    """
    keys = sorted(set(header) | set(captured))
    from_ivm = bool(captured)
    chips = []
    for name, ext in keys:
        h = header.get((name, ext))
        if from_ivm:
            if (name, ext) not in captured:
                continue  # a chip the final drizzle did not use
            sky = captured[(name, ext)]
        else:
            sky = 0.0 if h is None else h
        chips.append({"file": name, "extver": int(ext), "sky": float(sky), "header_mdrizsky": h})
    return {"chips": chips, "chips_source": CHIP_SKY_FROM_IVM if from_ivm else CHIP_SKY_FROM_HEADER}
