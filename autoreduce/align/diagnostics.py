"""
Alignment (design doc stage 2): trust the MAST a-priori WCS by default;
refinement is a *triggered* step, not a default one.

The trigger (PyAutoReduce#137) measures how far each exposure's WCS sits from
the exposures' mean, from the compact sources they share
(:mod:`autoreduce.align.source_match`). Within
``TargetSpec.alignment_tolerance_pix`` the a-priori solutions are good enough
to drizzle and the exposures are used as they are. Above it, each exposure's
WCS is shifted by its own measured offset, on copies in the work directory:
the exposure cache is never changed.

The fit is a shift only. A WFC3/IR field offers a few dozen sources, too few
to constrain a rotation or scale better than the archive's solution already
does. The shifts are taken about the mean, so the absolute frame stays where
the archive put it.
"""

import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from . import source_match

# An offset must also exceed this many standard errors to be worth removing.
MIN_SIGNIFICANCE = 3.0


def wcs_solution_names(exposures: List[Path]) -> Dict[str, str]:
    """Record which WCS solution each exposure carries (provenance)."""
    from astropy.io import fits

    names = {}
    for path in exposures:
        with fits.open(path) as hdul:
            header = hdul["SCI", 1].header
            names[Path(path).name] = header.get("WCSNAME", "unknown")
    return names


def measure_offsets(exposures: List[Path], adapter, ok_bits: int) -> Dict:
    """
    Every exposure's WCS offset from the exposures' mean, native pixels east
    and north. ``{"measured": False, "reason"}`` when it cannot be measured
    for all of them: shifting only some would misalign them with the rest.
    """
    names = [Path(p).name for p in exposures]
    if len(names) < 2:
        return {"measured": False, "reason": "one exposure: nothing to align with"}
    sigma = source_match.centroid_sigma_px(adapter)
    sources = [source_match.exposure_sources(p, ok_bits, sigma) for p in exposures]
    # Match against each exposure in turn until one reaches all the others.
    scale = adapter.native_scale
    best: Tuple[int, List] = (-1, [])
    for r in range(len(names)):
        matches = [
            None if k == r else source_match.match_offset(sources[r], sources[k], scale)
            for k in range(len(names))
        ]
        n = sum(m is not None for m in matches)
        if n > best[0]:
            best, reference = (n, matches), r
        if n == len(names) - 1:
            break
    n, matches = best
    if n < len(names) - 1:
        lost = [names[k] for k, m in enumerate(matches) if m is None and k != reference]
        return {
            "measured": False,
            "reason": f"too few compact sources shared with {names[reference]}: {', '.join(lost)}",
        }
    offsets = np.array(
        [[0.0, 0.0] if m is None else [m["east_arcsec"], m["north_arcsec"]] for m in matches]
    ) / scale
    offsets -= offsets.mean(axis=0)
    errors = [
        np.hypot(m["east_err_arcsec"], m["north_err_arcsec"]) / scale
        for m in matches if m is not None
    ]
    return {
        "measured": True,
        "method": "median offset of matched compact sources, about the exposures' mean",
        "reference": names[reference],
        "offsets_px": {k: [float(v) for v in o] for k, o in zip(names, offsets)},
        "n_sources": {
            k: None if m is None else m["n_sources"] for k, m in zip(names, matches)
        },
        "max_offset_px": float(np.hypot(*offsets.T).max()),
        "error_px": float(np.median(errors)),
    }


def shift_wcs(exposures: List[Path], offsets_px: Dict[str, List[float]], scale: float, out_dir: Path) -> List[Path]:
    """
    Copies of ``exposures`` in ``out_dir`` with each WCS moved by minus its
    offset (east, north; native pixels). Returns the copies' paths, in order.
    """
    from astropy.io import fits

    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    copies = []
    for path in exposures:
        path = Path(path)
        east, north = np.asarray(offsets_px[path.name], dtype=float) * scale  # arcsec
        copy = out_dir / path.name
        shutil.copy2(path, copy)
        with fits.open(copy, mode="update") as hdul:
            for hdu in hdul:
                if hdu.name not in ("SCI", "ERR", "DQ") or "CRVAL1" not in hdu.header:
                    continue
                h = hdu.header
                h["CRVAL1"] -= east / 3600.0 / np.cos(np.deg2rad(h["CRVAL2"]))
                h["CRVAL2"] -= north / 3600.0
                h["PRSHIFTE"] = (-east, "[arcsec] PyAutoReduce WCS shift, east")
                h["PRSHIFTN"] = (-north, "[arcsec] PyAutoReduce WCS shift, north")
        copies.append(copy)
    return copies


def refine(exposures: List[Path], adapter, ok_bits: int, tolerance_px: float, out_dir: Path) -> Tuple[List[Path], Dict]:
    """
    ``(exposures to reduce, align record)``: the same paths when the a-priori
    solutions agree within ``tolerance_px``, else corrected copies.
    """
    # Copies from an earlier run of this target must not outlive its decision.
    shutil.rmtree(out_dir, ignore_errors=True)
    record = {"tolerance_px": float(tolerance_px), "refined": False}
    before = measure_offsets(exposures, adapter, ok_bits)
    record["a_priori"] = before
    if not before["measured"]:
        record["decision"] = f"not refined: {before['reason']}"
        return list(exposures), record
    worst = before["max_offset_px"]
    if worst <= tolerance_px:
        record["decision"] = f"not refined: largest offset {worst:.3f} px is within tolerance"
        return list(exposures), record
    if worst < MIN_SIGNIFICANCE * before["error_px"]:
        record["decision"] = (
            f"not refined: largest offset {worst:.3f} px is under "
            f"{MIN_SIGNIFICANCE:g} standard errors"
        )
        return list(exposures), record
    copies = shift_wcs(exposures, before["offsets_px"], adapter.native_scale, out_dir)
    after = measure_offsets(copies, adapter, ok_bits)
    record.update(
        refined=True,
        method="shift-only WCS correction on working copies",
        decision=f"refined: largest offset {worst:.3f} px exceeds the tolerance",
        after=after,
    )
    return copies, record
