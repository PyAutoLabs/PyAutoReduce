"""
Shared combine-backend plumbing: the scratch-directory discipline, the guarded
AstroDrizzle run and the provenance fragment the backends emit identically.
"""

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from ..instruments import InstrumentAdapter
from ..noise.rms import casertano_r
from ..target import TargetSpec
from . import sky_check
from .diagnostics import check_weight_uniformity


@contextmanager
def chdir_scratch(output_dir: Path):
    """Resolve, create and chdir into a backend scratch dir; always restore."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(output_dir)
    try:
        yield output_dir
    finally:
        os.chdir(cwd)


def _run_astrodrizzle(
    inputs: Sequence,
    output_name: str,
    scratch_dir: Path,
    kwargs: Dict,
    drizzle_fn: Callable = None,
) -> Tuple[Path, List[str]]:
    """
    One AstroDrizzle run inside ``scratch_dir``, shared by the science, star-pass
    and library-PSF drizzles. Returns the resolved scratch directory and the log
    lines of this run; raises `sky_check.MissingFlatFieldError` if drizzlepac
    used a flat of 1. The sky-method check stays with the callers, because the
    library PSF drizzle has no sky step.

    Drizzlepac lowercases output filenames internally, which breaks absolute
    paths containing capitals on case-sensitive filesystems, so ``output_name``
    is a relative, already-lowercase root and the run is inside the scratch
    directory. This also keeps AstroDrizzle's cwd scratch files contained.

    ``drizzle_fn`` replaces ``astrodrizzle.AstroDrizzle``, which is imported
    only when it is needed.
    """
    if drizzle_fn is None:
        from drizzlepac import astrodrizzle

        drizzle_fn = astrodrizzle.AstroDrizzle
    # Absolute before the chdir: the run is inside the scratch dir (PyAutoReduce#119).
    inputs = [os.path.abspath(p) for p in inputs]
    with chdir_scratch(scratch_dir) as scratch_dir:
        runfile = scratch_dir / kwargs.get("runfile", sky_check.DEFAULT_RUNFILE)
        with sky_check.watch_drizzlepac_log(runfile) as log_lines:
            drizzle_fn(input=inputs, output=output_name, **kwargs)
    # No silent flat of 1 in the weight map (PyAutoReduce#132).
    sky_check.check_flat_fields(log_lines)
    return scratch_dir, log_lines


def combine_provenance(
    spec: TargetSpec,
    adapter: InstrumentAdapter,
    exposures: List[Path],
    wht: np.ndarray,
    kwargs_key: str,
    kwargs: Dict,
    head: Dict = None,
    tail: Dict = None,
    weight_type: str = None,
) -> Dict:
    """
    The provenance dict every combine backend records, assembled in the
    canonical key order (kept stable: the 2026-07 refactor was proven
    behaviour-preserving by byte-comparing reduction.json against a one-off
    local baseline; no committed test does this). `correlated_noise_factor`
    here is the Casertano R for the drizzle dials, recorded as a reference;
    whether the noise map applies it is `noise.correlated_noise_factor`
    (TargetSpec.noise_calibration). `head`/`tail` carry backend-specific
    extras. `weight_type` names the weight map every backend returns (HST
    AstroDrizzle `final_wht_type`, JWST resample `weight_type`, NIRC2 the
    per-frame inverse background variance); packaging writes it as
    `weight.fits` WHTTYPE (PyAutoReduce#119, finding 17).
    """
    spec = spec.resolve_final_scale(adapter)[0]  # None -> adapter's scale
    out = dict(head or {})
    out.update(
        {
            "n_exposures": len(exposures),
            "exposures": [Path(p).name for p in exposures],
            "single_exposure_branch": len(exposures) == 1,
            kwargs_key: kwargs,
            "correlated_noise_factor": casertano_r(
                spec.final_pixfrac, adapter.scale_ratio(spec.final_scale)
            ),
            "weight_uniformity": check_weight_uniformity(wht),
            "weight_type": weight_type if weight_type else "unknown",
        }
    )
    out.update(tail or {})
    return out
