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
"""

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, List, Optional

# The warning drizzlepac.sky logs when it abandons matching (drizzlepac 3.x).
SKY_FALLBACK_MARKER = "Reverting sky computation"

# The SphericalPolygon method stsci.skypac's matcher calls (skymatch.py).
SKYPAC_POLYGON_METHOD = "iter_polygons_flat"

# AstroDrizzle's default ``runfile``; drizzlepac appends to it across runs.
DEFAULT_RUNFILE = "astrodrizzle.log"


class SkyMatchFallbackError(RuntimeError):
    """AstroDrizzle replaced the configured sky matching with a simpler method."""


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
