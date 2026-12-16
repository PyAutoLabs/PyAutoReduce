"""
The STScI library PSF as a mosaic PSF route (``psf_backend="stdpsf"``,
PyAutoReduce#117, data-reduction phase 6a).

Jay Anderson's HST1PASS library holds empirical ePSF grids (STDPSF: a grid
of 4x-oversampled ePSFs over each detector, pixel response included) and,
for ACS/WFC and WFC3/UVIS, focus-diverse grids (STDPBF: the same grid at 13
focus levels). The route:

1. **Library file.** WFC3/IR and WFC3/UVIS: ``STDPSF_<DET>_<FILTER>.fits``.
   ACS/WFC: the focus-diverse ``STDPBF_ACSWFC_<FILTER>_<SM3|SM4>.fits`` (the
   epoch decided per exposure from its EXPSTART against Servicing Mission 4;
   every exposure must carry EXPSTART, and a stack spanning both epochs is
   refused before any download or drizzle, :func:`check_single_epoch`). Files
   are looked up in the library directory (``AUTOREDUCE_STDPSF_DIR``, else
   ``<cache root>/stdpsf_lib``) and downloaded once from the HST1PASS
   library when absent. ``AUTOREDUCE_OFFLINE=1``, or a failed download, with
   no local copy is a :class:`StdpsfLibraryError` naming the file and how to
   supply it. There is never a silent fall back to another PSF.
2. **Per exposure, per chip.** The grid is interpolated (bilinear in detector
   position, as photutils' ``GriddedPSFModel``) at the target's position on
   each chip of each exposure.
3. **ACS focus.** For each exposure the focus level is fitted on the
   *build half* of the route-A star list (:func:`autoreduce.validation.star_tests.heldout_split`),
   so the held-out half stays unseen by the PSF. Each star is fitted (flux,
   x, y, sky) on a 7 x 7 native stamp at every level; the chi-squared summed
   over the exposure's stars picks the best level, then a linear blend with
   each neighbouring level (weight in steps of 0.05, positions fixed) refines
   it. An exposure with no usable star takes the median fitted focus of the
   others; with no usable star on any exposure the fixed-focus STDPSF of the
   same epoch is used instead, and the record says so.
4. **Drizzle.** A point source of one common count rate is rendered at the
   mosaic pixel centre nearest the target on blank copies of the exposures
   (SCI = the point: rate x EXPTIME for electron-valued ACS/UVIS chips, the
   rate itself for e-/s WFC3/IR chips; ERR, the MDRIZSKY sky record and DQ
   kept, with the cosmic-ray bit cleared) and drizzled with the science run's
   own keywords (pixfrac, scale, kernel, rotation and grid) with the
   cosmic-ray steps and the sky step off
   (:func:`autoreduce.drizzle.combine.star_pass_kwargs_for`, ``skysub=False``),
   so every exposure enters with the weight it has in the science mosaic
   (see :func:`drizzle_library_psf`). The output grid must equal the science
   grid. Because the point sits on a
   pixel centre the cuts need no recentring: ``psf.fits`` and
   ``psf_full.fits`` are the centred cuts, each normalised to unit sum.

The per-chip evaluated library models are also returned, so the opt-in
exposure-side star tests score the exposures against the same library PSF.

Ported from the science projects' ``stdpsf_drizzled.py`` (F160W, F814W) and
``stdpbf_focus.py`` (F814W).
"""

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

LIBRARY_URL = "https://www.stsci.edu/~jayander/HST1PASS/LIB/PSFs"
ENV_DIR = "AUTOREDUCE_STDPSF_DIR"
DEFAULT_SUBDIR = "stdpsf_lib"
MANIFEST_NAME = "stdpsf_manifest.json"
OVERSAMPLING = 4
# Servicing Mission 4 (ACS repaired): exposures from 2009-05-24 on use the SM4 grids.
SM4_MJD = 54975.0
# Native pixels rendered either side of the point (the STDPSF stamps span +-12.5).
HALF_BOX = 15
# The ACS focus fit (stdpbf_focus.py): 7 x 7 stamps, star peak window in electrons.
FOCUS_STAMP_HALF = 3
FOCUS_PEAK_RANGE_E = (1500.0, 60000.0)
FOCUS_MIN_GOOD_PIXELS = 40
FOCUS_BLEND_STEP = 0.05
CR_BIT = 4096

# adapter key -> (library detector tag, number of chips, focus-diverse grid used)
DETECTORS = {
    "acs_wfc": ("ACSWFC", 2, True),
    "wfc3_uvis": ("WFC3UV", 2, False),
    "wfc3_ir": ("WFC3IR", 1, False),
}
SUPPORTED_INSTRUMENTS = tuple(DETECTORS)


class StdpsfLibraryError(RuntimeError):
    """The STScI library file cannot be found or fetched; never degraded silently."""


# ---------------------------------------------------------------------------
# Library files


def _offline() -> bool:
    return os.environ.get("AUTOREDUCE_OFFLINE", "").strip().lower() in ("1", "true", "yes")


def library_dir(cache_root=None) -> Path:
    """``AUTOREDUCE_STDPSF_DIR`` if set, else ``<cache_root>/stdpsf_lib``."""
    env = os.environ.get(ENV_DIR, "").strip()
    if env:
        return Path(env).expanduser()
    if cache_root is None:
        raise StdpsfLibraryError(
            f"no STScI library directory: set {ENV_DIR} or give the exposure cache root"
        )
    return Path(cache_root) / DEFAULT_SUBDIR


def epoch_for(adapter_key: str, mjd: Optional[float]) -> Optional[str]:
    """ACS/WFC grids come per epoch (SM3 before Servicing Mission 4, SM4 after)."""
    if adapter_key != "acs_wfc":
        return None
    if mjd is None:
        raise StdpsfLibraryError("ACS/WFC library PSF needs the exposures' EXPSTART to pick SM3 or SM4")
    return "SM4" if float(mjd) >= SM4_MJD else "SM3"


def library_file_name(adapter_key: str, filter_name: str, kind: str, epoch: Optional[str] = None) -> str:
    """``STDPSF_WFC3IR_F160W.fits``, ``STDPBF_ACSWFC_F814W_SM3.fits``, ..."""
    if adapter_key not in DETECTORS:
        raise StdpsfLibraryError(f"no STScI library PSF for instrument {adapter_key!r}")
    det = DETECTORS[adapter_key][0]
    name = f"{kind}_{det}_{filter_name.upper()}"
    if epoch:
        name += f"_{epoch}"
    return name + ".fits"


def library_url(file_name: str) -> str:
    kind, det = file_name.split("_")[:2]
    return f"{LIBRARY_URL}/{kind}s/{det}/{file_name}"


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read_manifest(directory: Path) -> Dict:
    path = directory / MANIFEST_NAME
    if path.exists():
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return {}
    return {}


def _write_manifest(directory: Path, manifest: Dict) -> None:
    """Atomic: a unique temporary file, then ``os.replace`` (call under the lock)."""
    import tempfile

    fd, tmp = tempfile.mkstemp(dir=directory, prefix=f".{MANIFEST_NAME}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(manifest, indent=2, sort_keys=True))
        os.replace(tmp, directory / MANIFEST_NAME)
    except OSError:
        Path(tmp).unlink(missing_ok=True)


class _DirectoryLock:
    """
    An exclusive lock on ``<directory>/.stdpsf.lock`` (``fcntl.flock``) so
    concurrent reductions sharing a library directory publish a file and
    update the manifest one at a time. A no-op where ``fcntl`` is absent or
    the lock file cannot be created (a read-only shared library directory).
    """

    def __init__(self, directory: Path):
        self.path = Path(directory) / ".stdpsf.lock"
        self.handle = None

    def __enter__(self):
        try:
            import fcntl
        except ImportError:  # pragma: no cover - not POSIX
            return self
        try:
            self.handle = open(self.path, "a")
        except OSError:
            return self
        fcntl.flock(self.handle, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        if self.handle is not None:
            import fcntl

            fcntl.flock(self.handle, fcntl.LOCK_UN)
            self.handle.close()
        return False


def _download(url: str, dest: Path, timeout: float = 120.0) -> None:
    """Fetch ``url`` into ``dest``; a body shorter than its Content-Length is an error."""
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=timeout) as response, open(dest, "wb") as out:
        shutil.copyfileobj(response, out)
        expected = response.headers.get("Content-Length")
    if expected is not None and dest.stat().st_size != int(expected):
        raise OSError(f"truncated download: {dest.stat().st_size} of {expected} bytes")


# Detector extent (pixels, x and y) of each library detector: the fiducial
# grid of a genuine file lies inside it.
_DETECTOR_EXTENT = {"WFC3IR": (1014, 1014), "WFC3UV": (4096, 4102), "ACSWFC": (4096, 4096)}


def validate_library_file(path, file_name: str) -> Dict:
    """
    Read ``path`` as the library file ``file_name`` and check it is one: a
    FITS STDPSF/STDPBF cube of the kind the name says (3-D fixed-focus,
    4-D focus-diverse), finite, with a grid that fits the named detector (and
    splits into two chips on two-chip detectors). Returns the library;
    :class:`StdpsfLibraryError` otherwise (finding 7: an HTTP error page or a
    truncated body is never published).
    """
    kind, det = file_name.split("_")[:2]
    try:
        library = read_library(path)
    except StdpsfLibraryError:
        raise
    except Exception as err:  # noqa: BLE001 - any unreadable file is invalid
        raise StdpsfLibraryError(f"{file_name}: not a readable FITS library file ({type(err).__name__}: {err})") from err
    data = library["data"]
    want_ndim = 4 if kind == "STDPBF" else 3
    problems = []
    if data.ndim != want_ndim:
        problems.append(f"{data.ndim}-D cube, a {kind} is {want_ndim}-D")
    elif kind == "STDPBF" and data.shape[0] < 2:
        problems.append(f"{data.shape[0]} focus level(s)")
    if data.shape[-1] != data.shape[-2] or data.shape[-1] < 5 * OVERSAMPLING:
        problems.append(f"stamp shape {data.shape[-2:]}")
    if not np.all(np.isfinite(data)):
        problems.append("non-finite values")
    extent = _DETECTOR_EXTENT.get(det)
    if extent is not None:
        if library["xgrid"].min() < -1 or library["xgrid"].max() > extent[0] + 1 or \
                library["ygrid"].min() < -1 or library["ygrid"].max() > extent[1] + 1:
            problems.append(f"grid outside the {det} detector")
    if det in ("ACSWFC", "WFC3UV") and library["ny_grid"] % 2:
        problems.append(f"{library['ny_grid']} grid rows cannot split into two chips")
    if problems:
        raise StdpsfLibraryError(f"{file_name}: not a valid {kind} {det} library file: {'; '.join(problems)}")
    return library


def obtain_library_file(file_name: str, directory: Path, downloader: Callable = None) -> Tuple[Path, Dict]:
    """
    The library file's local path and its record (file name, sha256, where it
    came from). Downloads it once into ``directory`` when absent, unless
    offline.

    The download goes to a unique temporary file, is validated
    (:func:`validate_library_file`) and only then published under its name
    (``os.replace``), with its checksum added to the manifest; both happen
    under a directory lock, the manifest reread under the lock and replaced
    atomically, so concurrent reductions never lose each other's entries
    (PyAutoReduce#119, finding 7). A cached file that is not a valid library
    file is moved aside to ``<name>.invalid`` and fetched again. A valid file
    whose checksum no longer matches the one recorded at download is an
    error (a replaced file), never ignored.
    """
    import uuid

    directory = Path(directory)
    path = directory / file_name
    url = library_url(file_name)
    how = (f"download {file_name} from {url} into {directory}, or point {ENV_DIR} at a "
           "directory that holds it, or choose psf_backend='epsf' (the PSF from the "
           "field's own stars) on the TargetSpec")
    source = "local"
    if not directory.exists() and not _offline():
        directory.mkdir(parents=True, exist_ok=True)
    with _DirectoryLock(directory):
        manifest = _read_manifest(directory)
        if path.exists():
            try:
                validate_library_file(path, file_name)
            except StdpsfLibraryError as err:
                quarantined = path.with_name(path.name + ".invalid")
                os.replace(path, quarantined)
                manifest.pop(file_name, None)
                _write_manifest(directory, manifest)
                if _offline():
                    raise StdpsfLibraryError(
                        f"the cached {path} is not a valid library file ({err}); it was moved to "
                        f"{quarantined.name}, and AUTOREDUCE_OFFLINE is set so it cannot be "
                        f"downloaded again: {how}"
                    ) from err
        if not path.exists():
            if _offline():
                raise StdpsfLibraryError(
                    f"STScI library PSF file {file_name} is not in {directory} and "
                    f"AUTOREDUCE_OFFLINE is set, so it cannot be downloaded: {how}"
                )
            tmp = directory / f".{file_name}.{uuid.uuid4().hex}.part"
            try:
                (downloader or _download)(url, tmp)
                validate_library_file(tmp, file_name)
                os.replace(tmp, path)
            except Exception as err:  # noqa: BLE001 - re-raised with the remedy
                raise StdpsfLibraryError(
                    f"STScI library PSF file {file_name} is not in {directory} and the "
                    f"download from {url} failed ({type(err).__name__}: {err}): {how}"
                ) from err
            finally:
                tmp.unlink(missing_ok=True)
            source = url
            digest = sha256(path)
            manifest = _read_manifest(directory)
            manifest[file_name] = {"url": url, "sha256": digest}
            _write_manifest(directory, manifest)
        else:
            digest = sha256(path)
            known = (manifest.get(file_name) or {}).get("sha256")
            if known and known != digest:
                raise StdpsfLibraryError(
                    f"{path} does not match the checksum recorded when it was downloaded "
                    f"({digest} != {known}); delete it to download it again, or: {how}"
                )
    return path, {"file": file_name, "sha256": digest, "directory": str(directory),
                  "source": source, "url": url}


# ---------------------------------------------------------------------------
# Grids


def read_library(path) -> Dict:
    """
    The library cube and its grid: ``data`` (n_psf, ny, nx) for an STDPSF or
    (n_focus, n_psf, ny, nx) for an STDPBF, and 0-based fiducial detector
    positions ``xgrid``, ``ygrid`` (the photutils STDPSF reader's convention).
    """
    import warnings

    from astropy.io import fits
    from astropy.io.fits.verify import VerifyWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VerifyWarning)
        with fits.open(path, ignore_missing_end=True) as hdul:
            header = hdul[0].header
            data = np.asarray(hdul[0].data, dtype=np.float64)
            try:
                nx_grid, ny_grid = int(header["NXPSFS"]), int(header["NYPSFS"])
                xgrid = [int(header[f"IPSFX{i:02d}"]) for i in range(1, nx_grid + 1)]
                ygrid = [int(header[f"JPSFY{i:02d}"]) for i in range(1, ny_grid + 1)]
            except KeyError as err:
                raise StdpsfLibraryError(f"{path} is not an STScI STDPSF/STDPBF file ({err})") from err
    n_psf = data.shape[-3]
    if n_psf != nx_grid * ny_grid:
        raise StdpsfLibraryError(f"{path}: {n_psf} PSFs for a {nx_grid} x {ny_grid} grid")
    return {"data": data, "xgrid": np.asarray(xgrid) - 1, "ygrid": np.asarray(ygrid) - 1,
            "nx_grid": nx_grid, "ny_grid": ny_grid, "n_focus": data.shape[0] if data.ndim == 4 else None}


def chip_model(cube: np.ndarray, library: Dict, extver: int, n_chips: int):
    """
    A photutils ``GriddedPSFModel`` for one chip from a (n_psf, ny, nx) cube,
    in that chip's own 0-based pixel coordinates. Two-chip detectors (ACS/WFC,
    WFC3/UVIS) follow the photutils split: SCI,1 is the lower half of the
    library grid, SCI,2 the upper half (y - 2048).
    """
    from astropy.nddata import NDData
    from photutils.psf import GriddedPSFModel

    xgrid, ygrid = library["xgrid"], library["ygrid"]
    data = np.asarray(cube, dtype=np.float64)
    if n_chips == 2:
        if extver not in (1, 2):
            raise ValueError(f"SCI extver must be 1 or 2 on a two-chip detector: {extver}")
        ygrid = ygrid.reshape(2, -1)[extver - 1] - (2048 if extver == 2 else 0)
        data = data.reshape((2, data.shape[0] // 2) + data.shape[1:])[extver - 1]
    xy = np.array([(x, y) for y in ygrid for x in xgrid], dtype=float)
    return GriddedPSFModel(NDData(data, meta={"grid_xypos": xy, "oversampling": OVERSAMPLING}))


def blend_cube(library: Dict, a: int, b: int, w: float) -> np.ndarray:
    """``(1 - w)`` x focus level ``a`` + ``w`` x level ``b`` of an STDPBF cube."""
    data = library["data"]
    if w == 0 or a == b:
        return data[a]
    if w == 1:
        return data[b]
    return (1.0 - w) * data[a] + w * data[b]


def render_point(model, shape: Tuple[int, int], x: float, y: float, half_box: int = HALF_BOX):
    """A unit-flux point at 0-based ``(x, y)`` on a blank ``shape`` image; (image, rendered sum)."""
    img = np.zeros(shape, dtype=np.float64)
    x0, y0 = int(round(x)), int(round(y))
    xs = np.arange(max(x0 - half_box, 0), min(x0 + half_box + 1, shape[1]))
    ys = np.arange(max(y0 - half_box, 0), min(y0 + half_box + 1, shape[0]))
    if xs.size == 0 or ys.size == 0:
        return img, 0.0
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    stamp = np.asarray(model.evaluate(xx.astype(float), yy.astype(float), 1.0, float(x), float(y)))
    img[np.ix_(ys, xs)] = stamp
    return img, float(stamp.sum())


# ---------------------------------------------------------------------------
# ACS focus fit


def exposure_star_stamps(path, radec: np.ndarray, ok_bits: int, half: int = FOCUS_STAMP_HALF,
                         peak_range=FOCUS_PEAK_RANGE_E) -> List[Dict]:
    """Usable native stamps of the given stars on every SCI chip of one exposure."""
    import warnings

    from astropy.io import fits
    from astropy.wcs import WCS, FITSFixedWarning

    out = []
    if len(radec) == 0:
        return out
    with fits.open(path) as hdul, warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        for hdu in [h for h in hdul if h.name == "SCI"]:
            ext = int(hdu.ver)
            sci = np.asarray(hdu.data, dtype=float)
            err = np.asarray(hdul["ERR", ext].data, dtype=float)
            dq = np.asarray(hdul["DQ", ext].data).astype(np.int64)
            w = WCS(hdu.header, fobj=hdul)
            for x, y in w.all_world2pix(np.asarray(radec, dtype=float), 0):
                if not (np.isfinite(x) and np.isfinite(y)):
                    continue
                cx, cy = int(round(x)), int(round(y))
                if not (half + 2 <= cx < sci.shape[1] - half - 2 and half + 2 <= cy < sci.shape[0] - half - 2):
                    continue
                sl = (slice(cy - half, cy + half + 1), slice(cx - half, cx + half + 1))
                good = ((dq[sl] & ~np.int64(ok_bits)) == 0) & (err[sl] > 0) & np.isfinite(sci[sl])
                core = good[half - 1: half + 2, half - 1: half + 2]
                peak = np.nanmax(sci[sl])
                if not core.all() or good.sum() < FOCUS_MIN_GOOD_PIXELS or not (peak_range[0] < peak < peak_range[1]):
                    continue
                out.append({"ext": ext, "x": float(x), "y": float(y), "cx": cx, "cy": cy, "half": half,
                            "sci": sci[sl].copy(), "err": err[sl].copy(), "good": good})
    return out


def _stamp_grid(s):
    h = s["half"]
    yy, xx = np.mgrid[s["cy"] - h: s["cy"] + h + 1, s["cx"] - h: s["cx"] + h + 1]
    return xx.astype(float), yy.astype(float)


def fit_stamp(model, s) -> Tuple[float, np.ndarray]:
    """Flux, x, y, sky least-squares fit of one stamp; (chi-squared, parameters)."""
    from scipy.optimize import least_squares

    xx, yy = _stamp_grid(s)
    g = s["good"]
    sigma = s["err"]

    def resid(p):
        flux, x0, y0, sky = p
        m = model.evaluate(xx, yy, flux, x0, y0) + sky
        return ((s["sci"] - m) / sigma)[g]

    p0 = [max(float(np.nansum(s["sci"])), 1.0), s["x"], s["y"], 0.0]
    r = least_squares(resid, p0, bounds=([0, s["x"] - 1, s["y"] - 1, -np.inf],
                                          [np.inf, s["x"] + 1, s["y"] + 1, np.inf]))
    return float((r.fun ** 2).sum()), r.x


def blend_chi2(img_a: np.ndarray, img_b: np.ndarray, w: float, s) -> float:
    """chi-squared of ``(1 - w) A + w B`` (unit-flux images, fixed position), flux and sky linear."""
    g = s["good"]
    m = ((1 - w) * img_a + w * img_b)[g]
    d = s["sci"][g]
    iv = 1.0 / s["err"][g] ** 2
    A = np.vstack([m, np.ones_like(m)]).T
    coef, *_ = np.linalg.lstsq(A * np.sqrt(iv)[:, None], d * np.sqrt(iv), rcond=None)
    return float((((d - A @ coef) ** 2) * iv).sum())


def fit_focus(stamps: Sequence[Dict], level_models: Callable[[int], Dict[int, object]], n_levels: int) -> Dict:
    """
    The focus of one exposure from its star stamps: chi-squared per level,
    then a linear blend of the best level with each neighbour (weight steps
    of 0.05, positions fixed at the best-level fit). ``level_models(i)``
    returns ``{extver: model}`` for focus level ``i``.
    """
    if not stamps:
        return {"n_stars": 0, "fitted": False}
    chi = np.zeros(n_levels)
    pos = {}
    for lvl in range(n_levels):
        models = level_models(lvl)
        for i, s in enumerate(stamps):
            c, p = fit_stamp(models[s["ext"]], s)
            chi[lvl] += c
            pos[(lvl, i)] = p
    best = int(np.argmin(chi))
    refine = [(float(chi[best]), best, best, 0.0)]
    for nb in (best - 1, best + 1):
        if not 0 <= nb < n_levels:
            continue
        ma, mb = level_models(best), level_models(nb)
        imgs = []
        for i, s in enumerate(stamps):
            _f, x0, y0, _sky = pos[(best, i)]
            xx, yy = _stamp_grid(s)
            imgs.append((np.asarray(ma[s["ext"]].evaluate(xx, yy, 1.0, x0, y0)),
                         np.asarray(mb[s["ext"]].evaluate(xx, yy, 1.0, x0, y0))))
        for w in np.arange(0.0, 1.0 + 1e-9, FOCUS_BLEND_STEP):
            refine.append((sum(blend_chi2(a, b, w, s) for (a, b), s in zip(imgs, stamps)), best, nb, float(w)))
    chi_ref, a, b, w = min(refine)
    if w == 0.0:
        b = a
    # Degrees of freedom: a fixed focus level fits flux, x, y and sky per star;
    # the optimised focus also chose one shared focus parameter from the same
    # stamps (PyAutoReduce#119, finding 19).
    dof_fixed = int(sum(int(s["good"].sum()) for s in stamps) - 4 * len(stamps))
    return {"n_stars": len(stamps), "fitted": True,
            "dof_fixed_level": dof_fixed, "dof_fitted_focus": dof_fixed - 1,
            "chi2_by_level": [float(c) for c in chi], "best_level": best,
            "blend": {"a": int(a), "b": int(b), "w": round(float(w), 4), "chi2": float(chi_ref)},
            "focus_level": float(a + w * (b - a))}


def blend_from_level(level: float, n_levels: int) -> Dict:
    """A (fractional) focus level as a blend of its two neighbouring levels."""
    level = float(np.clip(level, 0, n_levels - 1))
    a = int(np.floor(level))
    w = round(round((level - a) / FOCUS_BLEND_STEP) * FOCUS_BLEND_STEP, 4)
    b = min(a + 1, n_levels - 1) if w > 0 else a
    return {"a": a, "b": b, "w": float(w) if b != a else 0.0}


# ---------------------------------------------------------------------------
# The route


def exposure_epochs(adapter_key: str, paths) -> Optional[Dict[str, str]]:
    """
    The library epoch of each exposure (``{file name: "SM3" | "SM4"}``) for
    ACS/WFC, ``None`` for the single-epoch detectors. The epoch belongs to the
    observation, so it is read per exposure (PyAutoReduce#121, finding 5): an
    exposure without a usable EXPSTART is an error naming it, never left out.
    """
    if adapter_key != "acs_wfc":
        return None
    from astropy.io import fits

    epochs: Dict[str, str] = {}
    missing = []
    for p in paths:
        name = Path(p).name
        value = fits.getheader(p).get("EXPSTART")
        try:
            mjd = float(value)
        except (TypeError, ValueError):
            mjd = float("nan")
        if not np.isfinite(mjd):
            missing.append(name)
            continue
        epochs[name] = epoch_for(adapter_key, mjd)
    if missing:
        raise StdpsfLibraryError(
            f"ACS/WFC library PSF needs EXPSTART on every exposure to pick SM3 or SM4; "
            f"missing or unreadable on: {', '.join(missing)}"
        )
    return epochs


def check_single_epoch(adapter_key: str, paths) -> Tuple[Optional[str], Optional[Dict[str, str]]]:
    """
    ``(epoch, per-exposure epochs)``. A stack spanning both ACS servicing
    epochs is refused (one library grid cannot serve both detector eras; the
    mixed-epoch build is not implemented): the reduction must be split by
    epoch, or use ``psf_backend="epsf"``. Cheap (headers only), so the
    pipeline calls it before the science drizzle, and :func:`build_stdpsf`
    again before any library file is fetched.
    """
    epochs = exposure_epochs(adapter_key, paths)
    if epochs is None:
        return None, None
    by_epoch: Dict[str, list] = {}
    for name, epoch in epochs.items():
        by_epoch.setdefault(epoch, []).append(name)
    if len(by_epoch) > 1:
        listing = "; ".join(f"{e}: {', '.join(sorted(n))}" for e, n in sorted(by_epoch.items()))
        raise StdpsfLibraryError(
            f"the ACS/WFC exposures span both servicing epochs ({listing}); one library PSF "
            "grid cannot serve both. Split the reduction by epoch, or "
            'choose psf_backend="epsf"'
        )
    return (next(iter(by_epoch)) if by_epoch else None), epochs


def check_full_frame(exposures, n_chips: int) -> None:
    """
    The library grids are in full-frame detector pixels, with SCI,1 the lower
    chip of a two-chip detector. Subarray exposures (non-zero LTV offsets, or a
    single chip of a two-chip detector) are refused rather than mis-placed.
    """
    from astropy.io import fits

    for path in exposures:
        with fits.open(path) as hdul:
            scis = [h for h in hdul if h.name == "SCI"]
            for h in scis:
                ltv = (float(h.header.get("LTV1", 0.0) or 0.0), float(h.header.get("LTV2", 0.0) or 0.0))
                chip = h.header.get("CCDCHIP")
                expected_chip = {1: 2, 2: 1}.get(int(h.ver)) if n_chips == 2 else None
                if ltv != (0.0, 0.0) or len(scis) != n_chips or (
                        chip is not None and expected_chip is not None and int(chip) != expected_chip):
                    raise StdpsfLibraryError(
                        f"{Path(path).name}: subarray or unexpected chip layout (LTV {ltv}, "
                        f"{len(scis)} SCI extensions, SCI,{h.ver} CCDCHIP {chip}); the library PSF "
                        "route supports full-frame exposures only"
                    )


# The largest offset (output pixels) between where the science and the
# library-PSF mosaic WCS put the same sky position.
SAME_GRID_TOL_PX = 0.01


def _check_same_grid(psf_header, sci_header, radec=None, tol_px: float = SAME_GRID_TOL_PX) -> float:
    """
    The library-PSF mosaic must be on the science grid: the same shape, and
    the same celestial transform (CD/PC matrix, scale, axis direction,
    projection and reference point), checked by sending the science grid's
    centre, corners and the target through the science WCS to the sky and
    back through the PSF mosaic's WCS (PyAutoReduce#119, finding 4). Returns
    the largest offset in pixels; above ``tol_px`` is an error.
    """
    import warnings

    from astropy.wcs import WCS, FITSFixedWarning

    shape_psf = (int(psf_header["NAXIS2"]), int(psf_header["NAXIS1"]))
    shape_sci = (int(sci_header["NAXIS2"]), int(sci_header["NAXIS1"]))
    offset = np.inf
    if shape_psf == shape_sci:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            w_sci, w_psf = WCS(sci_header).celestial, WCS(psf_header).celestial
        ny, nx = shape_sci
        px = np.array([(nx - 1) / 2.0, 0.0, nx - 1.0, 0.0, nx - 1.0])
        py = np.array([(ny - 1) / 2.0, 0.0, 0.0, ny - 1.0, ny - 1.0])
        if radec is not None:
            tx, ty = (float(v) for v in w_sci.world_to_pixel_values(float(radec[0]), float(radec[1])))
            px, py = np.append(px, tx), np.append(py, ty)
        ra, dec = w_sci.pixel_to_world_values(px, py)
        qx, qy = w_psf.world_to_pixel_values(ra, dec)
        d = np.hypot(np.asarray(qx) - px, np.asarray(qy) - py)
        offset = float(np.max(d)) if np.all(np.isfinite(d)) else np.inf
    if not offset <= tol_px:
        raise RuntimeError(
            "the drizzled library PSF landed on a different output grid from the science "
            f"mosaic (shapes {shape_psf} vs {shape_sci}, largest offset {offset:.3g} px > {tol_px} px); "
            "its pixel positions would not match the data"
        )
    return offset


class MissingIVMSkyError(RuntimeError):
    """The science drizzle's per-chip IVM sky (``drizzle.sky.chips``) is not available."""


def ivm_sky_chips(drizzle_record: Optional[Dict]) -> List[Dict]:
    """
    The per-chip sky the science IVM used, ``drizzle_record["sky"]["chips"]``
    (written by :func:`autoreduce.drizzle.combine.combine`, PyAutoReduce#129).
    :class:`MissingIVMSkyError` if absent: the library PSF's weight map would
    otherwise be a guess.
    """
    chips = ((drizzle_record or {}).get("sky") or {}).get("chips")
    if not chips:
        raise MissingIVMSkyError(
            "the science drizzle record has no per-chip IVM sky (drizzle.sky.chips); the "
            "library-PSF drizzle cannot weight its exposures as the science mosaic does. "
            "Re-run the science combine with this PyAutoReduce version (PyAutoReduce#129)")
    return list(chips)


def _set_ivm_sky(copies, chips: Sequence[Dict]) -> Dict[Tuple[str, int], float]:
    """
    Write into each copy's SCI headers, as MDRIZSKY, the sky the science IVM
    used on that chip (``chips``: the ``drizzle.sky.chips`` record, see
    :func:`drizzle_library_psf`). The copies' own MDRIZSKY is ignored. A chip
    with no recorded sky is a :class:`MissingIVMSkyError`. Returns
    ``{(file, extver): sky}``.
    """
    from astropy.io import fits

    recorded = {(str(c["file"]), int(c["extver"])): float(c["sky"]) for c in chips}
    skies = {}
    for path in copies:
        with fits.open(path, mode="update") as hdul:
            for h in hdul:
                if h.name != "SCI":
                    continue
                key = (Path(path).name, int(h.ver))
                if key not in recorded:
                    raise MissingIVMSkyError(
                        f"{key[0]}[SCI,{key[1]}]: no science IVM sky recorded for this chip "
                        f"(drizzle.sky.chips has {sorted(recorded)}); the library PSF must be "
                        "drizzled from the science run's exposures")
                h.header["MDRIZSKY"] = (recorded[key], "science IVM sky (drizzle.sky.chips)")
                skies[key] = recorded[key]
    return skies


# The common count rate (e-/s) of the rendered point. Its value is irrelevant
# (the cut is renormalised); what matters is that every exposure sees the same
# rate, as a real star's is.
INJECT_RATE = 1.0e3


def _electron_valued(sci_header) -> bool:
    """ACS/WFC and WFC3/UVIS calibrated SCI arrays are electrons; WFC3/IR is e-/s."""
    return str(sci_header.get("BUNIT", "")).strip().upper() == "ELECTRONS"


def drizzle_library_psf(exposures, spec, adapter, sci_header, models_for: Callable, radec, work_dir,
                        drizzle_fn: Callable = None, ivm_sky: Optional[Sequence[Dict]] = None):
    """
    Render a point at ``radec`` on blank copies of ``exposures`` with
    ``models_for(file name, extver)`` and drizzle them with the science
    keywords, CR and sky steps off. ``ivm_sky`` is the science drizzle's
    per-chip IVM sky record (``drizzle.sky.chips``); without it this is a
    :class:`MissingIVMSkyError`. Returns ``(mosaic, frame records, kwargs,
    largest grid offset in pixels)``.

    **Exposure weighting (PyAutoReduce#119, second Astra review, finding 1).**
    The kernel must weight each exposure as the science mosaic does, or a
    short and a long exposure with different focus or sub-pixel phase blend
    in the wrong proportions (renormalising the cut cancels only a factor
    common to all exposures). Two things set an exposure's share of
    AstroDrizzle's ``final_units="cps"`` weighted mean:

    - *The value it contributes.* A real star has one count rate. AstroDrizzle
      divides electron-valued SCI (ACS, UVIS) by EXPTIME and takes e-/s SCI
      (IR) as it is, so the point is injected as ``INJECT_RATE x EXPTIME``
      electrons on ACS/UVIS chips and ``INJECT_RATE`` e-/s on IR chips.
    - *Its weight.* With ``final_wht_type="IVM"`` and no user IVM files,
      drizzlepac (``imageObject.buildIVMmask``, checked in 3.x) does **not**
      read the ERR array. It builds ``IVM = flat**2 / (dark + sky * flat +
      readnoise**2)`` from the flat-field reference file named in the header,
      the header dark current and read noise, and ``sky = subtractedSky``
      (the MDRIZSKY the sky step subtracted; times the exposure time for e-/s
      data); masks it with the DQ bits; and scales it by
      ``wt_scl = EXPTIME**2 / scale**4``.

      Which sky? Re-measured with sky matching working (PyAutoReduce#129,
      after #128; drizzlepac 3.11, probing ``buildIVMmask`` during the
      science ``combine``): the IVM uses each chip's own ``subtractedSky``,
      which after the sky step is that chip's final MDRIZSKY. With
      ``skymethod="globalmin+match"`` that is the global minimum *plus the
      exposure's match offset*, so it differs per exposure (slacs1430+4105
      F160W: 0.5447, 0.4629, 0.4609, 0.4501 e-/s; slacs0946+1006 F814W:
      86.41, 87.92, 97.78, 86.53 e-), not one global value. (The #119 probe
      saw the global minimum on every chip because matching had silently
      fallen back to ``globalmin``, #127.) The sky in an input's header is not
      a safe source: it is MAST's value until a sky step rewrites it (MAST's
      WFC3/IR ``match`` values are offsets only, 0 on one exposure), and
      depends on what last drizzled the file. So the science
      :func:`autoreduce.drizzle.combine.combine` records the sky each chip's
      IVM used (``drizzle.sky.chips``); here the sky step is off
      (``skysub=False``: a blank frame's sky step would measure ~0 and
      over-weight bright-sky exposures, and nothing is subtracted from the
      blank SCI), and each copy's MDRIZSKY is set to its chip's recorded
      value, which drizzlepac then reads as ``subtractedSky``. With that, the
      library-PSF drizzle's weight map equals the science weight map except
      at CR-masked pixels. The copies
      keep their other headers (flat, dark, read noise, EXPTIME) and ERR, so
      an ``ERR`` weight type would match too. The CR bit is cleared and
      treated as good (the star pass's rule).
    """
    import warnings

    from astropy.io import fits
    from astropy.wcs import WCS, FITSFixedWarning

    from ..drizzle import combine as combine_mod
    from ..drizzle import sky_check
    from ..drizzle._common import chdir_scratch

    # Absolute paths before chdir_scratch: AstroDrizzle runs inside the drizzle
    # directory, where a relative work_dir points somewhere else (finding 6).
    work_dir = Path(os.path.abspath(work_dir))
    frames_dir, drz_dir = work_dir / "frames", work_dir / "drizzle"
    for d in (frames_dir, drz_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    records, copies = [], []
    for src in exposures:
        dst = frames_dir / Path(src).name
        shutil.copy2(src, dst)
        with fits.open(dst, mode="update") as hdul, warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            exptime = hdul[0].header.get("EXPTIME")
            for hdu in [h for h in hdul if h.name == "SCI"]:
                ext = int(hdu.ver)
                w = WCS(hdu.header, fobj=hdul)
                x, y = (float(v) for v in w.all_world2pix(np.asarray([radec], dtype=float), 0)[0])
                img, total = render_point(models_for(dst.name, ext), hdu.data.shape, x, y)
                if _electron_valued(hdu.header):
                    if exptime is None or not float(exptime) > 0:
                        raise RuntimeError(
                            f"{dst.name}: electron-valued SCI without a positive EXPTIME; the "
                            "library PSF cannot be weighted like the science exposure")
                    inject = INJECT_RATE * float(exptime)
                else:
                    inject = INJECT_RATE
                hdu.data = (img * inject).astype(np.float32)
                dq = hdul["DQ", ext].data
                hdul["DQ", ext].data = (dq & ~np.int64(CR_BIT)).astype(dq.dtype)
                if total > 0:
                    sky = hdu.header.get("MDRIZSKY")
                    records.append({"file": dst.name, "extver": ext, "x": x, "y": y, "rendered_sum": total,
                                    "exptime": None if exptime is None else float(exptime),
                                    "injected": float(inject),
                                    "mdrizsky": None if sky is None else float(sky)})
        copies.append(dst)
    if not records:
        raise RuntimeError("the target falls on no exposure chip; no library PSF can be rendered")
    kwargs = combine_mod.star_pass_kwargs_for(spec, adapter, len(copies))
    # The IVM sky term is the sky the science IVM used; a blank frame's sky is
    # never re-measured (see the docstring).
    kwargs["skysub"] = False
    if not ivm_sky:
        raise MissingIVMSkyError(
            "no science IVM sky record (drizzle.sky.chips) was passed; the library PSF "
            "cannot be weighted like the science mosaic (PyAutoReduce#129)")
    used_sky = _set_ivm_sky(copies, ivm_sky)
    for rec in records:
        rec["ivm_sky"] = used_sky.get((rec["file"], rec["extver"]))
    output_name = f"{spec.name}_stdpsf".lower()
    if drizzle_fn is None:
        from drizzlepac import astrodrizzle

        drizzle_fn = astrodrizzle.AstroDrizzle
    with chdir_scratch(drz_dir) as d:
        runfile = d / kwargs.get("runfile", sky_check.DEFAULT_RUNFILE)
        with sky_check.watch_drizzlepac_log(runfile) as log_lines:
            drizzle_fn(input=[str(p) for p in copies], output=output_name, **kwargs)
        # The library PSF's weight map needs the flat too (PyAutoReduce#132).
        sky_check.check_flat_fields(log_lines)
        hits = sorted(Path(d).glob(f"{output_name}*_sci.fits"))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one drizzled library PSF mosaic, got {hits}")
    with fits.open(hits[0]) as hdul:
        mosaic = np.nan_to_num(np.asarray(hdul[0].data, dtype=float))
        psf_header = hdul[0].header.copy()
    grid_offset = _check_same_grid(psf_header, sci_header, radec)
    return mosaic, records, {k: kwargs[k] for k in sorted(kwargs)}, grid_offset


def _cut(mosaic: np.ndarray, cx: int, cy: int, shape: Tuple[int, int]) -> np.ndarray:
    hy, hx = shape[0] // 2, shape[1] // 2
    if cy - hy < 0 or cx - hx < 0 or cy + hy + 1 > mosaic.shape[0] or cx + hx + 1 > mosaic.shape[1]:
        raise RuntimeError(f"a {shape} PSF cut at mosaic pixel ({cx}, {cy}) runs off the mosaic")
    cut = mosaic[cy - hy: cy + hy + 1, cx - hx: cx + hx + 1].copy()
    total = cut.sum()
    if not total > 0:
        raise RuntimeError("the drizzled library PSF is empty at the target")
    return cut / total


class _AtPosition:
    """A gridded model evaluated about a fixed detector position (FWHM of the native PSF)."""

    def __init__(self, model, x: float, y: float):
        self.model, self.x, self.y = model, float(x), float(y)

    def evaluate(self, xx, yy, flux, x_0, y_0):
        ox, oy = self.x - x_0, self.y - y_0
        return self.model.evaluate(np.asarray(xx) + ox, np.asarray(yy) + oy, flux, self.x, self.y)


def build_stdpsf(
    exposures: Sequence,
    spec,
    adapter,
    header,
    work_dir,
    *,
    cache_root=None,
    stars=None,
    star_header=None,
    drizzle_record: Optional[Dict] = None,
    drizzle_fn: Callable = None,
    downloader: Callable = None,
):
    """
    The ``psf_backend="stdpsf"`` mosaic PSF. Returns
    ``(psf, psf_full, record, native)`` where ``native`` is
    ``{"models": {chip name: model at the target}, "fwhm_models": {...}}``
    for the exposure-side star tests.

    ``drizzle_record`` is the science combine's provenance (its
    ``drizzle_kwargs.final_bits``). The ACS focus fit reads star stamps with
    the star-fit DQ policy
    (:func:`autoreduce.validation.star_validation.star_fit_dq_policy`: the
    science good bits minus saturation and unusable-core bits), never the
    science drizzle's own bits, which accept saturated pixels (PyAutoReduce#119,
    finding 2). Both are recorded. Its ``sky.chips`` (the sky each chip's
    science IVM used) is required: the library-PSF drizzle weights the
    exposures with it (PyAutoReduce#129); without it this is a
    :class:`MissingIVMSkyError`.
    """
    from astropy.wcs import WCS

    from ..package.frames import unique_exposure_identities
    from ..validation.star_validation import star_fit_dq_policy
    from ..validation.star_tests import heldout_split
    from .epsf import fit_moffat_fwhm

    key = adapter.key
    if key not in DETECTORS:
        raise StdpsfLibraryError(f"no STScI library PSF for instrument {key!r}")
    det, n_chips, focus = DETECTORS[key]
    exposures = [Path(p) for p in exposures]
    epoch, epoch_per_exposure = check_single_epoch(key, exposures)
    check_full_frame(exposures, n_chips)
    directory = library_dir(cache_root)
    lib_kind = "STDPBF" if focus else "STDPSF"
    lib_path, lib_record = obtain_library_file(
        library_file_name(key, spec.filter_name, lib_kind, epoch), directory, downloader)
    library = read_library(lib_path)
    record: Dict = {"method": "stdpsf", "backend": "stdpsf", "library": {**lib_record, "kind": lib_kind,
                    "epoch": epoch, "grid": [library["nx_grid"], library["ny_grid"]],
                    "n_focus_levels": library["n_focus"], "oversampling": OVERSAMPLING}}
    if epoch_per_exposure is not None:
        record["epoch_per_exposure"] = epoch_per_exposure

    # Per-exposure library cube: a fixed grid, or the fitted focus blend.
    cube_for: Dict[str, np.ndarray] = {}
    per_exposure: Dict[str, Dict] = {}
    if focus:
        n_levels = library["n_focus"]
        level_cache: Dict[int, Dict[int, object]] = {}

        def level_models(i):
            if i not in level_cache:
                level_cache[i] = {e: chip_model(library["data"][i], library, e, n_chips) for e in range(1, n_chips + 1)}
            return level_cache[i]

        dq_policy = star_fit_dq_policy(adapter, drizzle_record, len(exposures))
        radec_build = np.zeros((0, 2))
        n_build = 0
        if stars is not None and len(stars) > 0:
            xs = np.asarray(stars["xcentroid"], dtype=float)
            ys = np.asarray(stars["ycentroid"], dtype=float)
            idx_a, _idx_b = heldout_split(xs)
            n_build = len(idx_a)
            wcs = WCS(star_header if star_header is not None else header)
            radec_build = np.asarray(wcs.pixel_to_world_values(xs[idx_a], ys[idx_a]), dtype=float).T
        for path in exposures:
            stamps = exposure_star_stamps(path, radec_build, dq_policy["ok_bits"])
            per_exposure[path.name] = fit_focus(stamps, level_models, n_levels)
        fitted = [r["focus_level"] for r in per_exposure.values() if r.get("fitted")]
        record["focus"] = {
            "stars": "the build half of the route-A star list (star_tests.heldout_split); the held-out half is not used",
            "n_build_stars": int(n_build), "ok_bits": int(dq_policy["ok_bits"]),
            "dq_policy": {"star_fit_ok_bits": int(dq_policy["ok_bits"]),
                          "science_final_bits": int(dq_policy["science_final_bits"]),
                          "always_bad_bits": int(dq_policy["always_bad_bits"]),
                          "rule": dq_policy["rule"]},
            "stamp": f"{2 * FOCUS_STAMP_HALF + 1} x {2 * FOCUS_STAMP_HALF + 1} native pixels",
            "peak_range_e": list(FOCUS_PEAK_RANGE_E),
        }
        if fitted:
            median_level = float(np.median(fitted))
            for name, r in per_exposure.items():
                if r.get("fitted"):
                    b = r["blend"]
                else:
                    # The kernel is built from the quantised blend, so the
                    # recorded focus is the blend's, the median kept beside it.
                    b = blend_from_level(median_level, n_levels)
                    r.update(assigned="median fitted focus of the other exposures", blend=b,
                             focus_level=float(b["a"] + b["w"] * (b["b"] - b["a"])),
                             median_fitted_focus=median_level)
                cube_for[name] = blend_cube(library, b["a"], b["b"], b["w"])
            record["focus"]["route"] = "fitted per exposure"
        else:
            # No usable star anywhere: the fixed-focus grid of the same epoch, said so.
            fixed_path, fixed_record = obtain_library_file(
                library_file_name(key, spec.filter_name, "STDPSF", epoch), directory, downloader)
            fixed = read_library(fixed_path)
            record["library_fixed_focus"] = {**fixed_record, "kind": "STDPSF", "epoch": epoch}
            record["focus"]["route"] = ("not fitted: no usable build-half star on any exposure; "
                                        "the fixed-focus STDPSF grid is used")
            for path in exposures:
                cube_for[path.name] = fixed["data"]
    else:
        for path in exposures:
            cube_for[path.name] = library["data"]

    model_cache: Dict[Tuple[str, int], object] = {}

    def models_for(name, ext):
        if (name, ext) not in model_cache:
            model_cache[(name, ext)] = chip_model(cube_for[name], library, ext, n_chips)
        return model_cache[(name, ext)]

    # The mosaic pixel centre nearest the target: no recentring afterwards.
    sci_wcs = WCS(header)
    px, py = (float(v) for v in sci_wcs.world_to_pixel_values(spec.ra, spec.dec))
    cx, cy = int(round(px)), int(round(py))
    ra_c, dec_c = (float(v) for v in sci_wcs.pixel_to_world_values(cx, cy))
    mosaic, frames, kwargs, grid_offset = drizzle_library_psf(
        exposures, spec, adapter, header, models_for, (ra_c, dec_c), Path(work_dir), drizzle_fn=drizzle_fn,
        ivm_sky=ivm_sky_chips(drizzle_record))
    psf = _cut(mosaic, cx, cy, spec.psf_shape)
    psf_full = _cut(mosaic, cx, cy, spec.psf_full_shape)
    yy, xx = np.indices(psf_full.shape)
    hy, hx = psf_full.shape[0] // 2, psf_full.shape[1] // 2

    for fr in frames:
        r = per_exposure.get(fr["file"])
        if r is not None:
            fr["focus"] = {k: r.get(k) for k in ("focus_level", "blend", "n_stars", "assigned", "median_fitted_focus")
                           if r.get(k) is not None}

    # Native models for every chip, keyed like the star tests' exposure images:
    # the grid interpolates to each star's own detector position. The native
    # FWHM is read at the target on the chips that hold it.
    roots = dict(zip([p.name for p in exposures], unique_exposure_identities(exposures)))
    native_models, fwhm_models = {}, {}
    for path in exposures:
        for ext in range(1, n_chips + 1):
            native_models[f"{roots[path.name]}_{ext}"] = models_for(path.name, ext)
    for fr in frames:
        name = f"{roots[fr['file']]}_{fr['extver']}"
        fwhm_models[name] = _AtPosition(native_models[name], fr["x"], fr["y"])

    pshape = tuple(int(s) for s in psf.shape)
    record.update({
        "psf_pixel": [cx, cy],
        "psf_radec": [ra_c, dec_c],
        "target_pixel_float": [px, py],
        "frames": frames,
        "focus_per_exposure": {n: {k: r.get(k) for k in ("focus_level", "blend", "n_stars", "dof_fixed_level",
                                                           "dof_fitted_focus", "best_level", "chi2_by_level",
                                                           "assigned", "median_fitted_focus") if r.get(k) is not None}
                               for n, r in per_exposure.items()},
        "drizzle_kwargs": kwargs,
        "dials": {"final_scale": kwargs.get("final_scale"), "final_pixfrac": kwargs.get("final_pixfrac"),
                  "final_kernel": kwargs.get("final_kernel"), "final_rot": kwargs.get("final_rot")},
        "same_grid_as_science": True,
        "grid_max_offset_px": grid_offset,
        "centroid_offset_px_yx": [float((psf_full * yy).sum() - hy), float((psf_full * xx).sum() - hx)],
        "frac_psf_in_full": float(_cut(mosaic, cx, cy, spec.psf_full_shape)[
            hy - pshape[0] // 2: hy + pshape[0] // 2 + 1, hx - pshape[1] // 2: hx + pshape[1] // 2 + 1].sum()),
        "note": "the STScI ePSF stamps span +-12.5 native pixels; the PSF has no wings beyond that",
        **fit_moffat_fwhm(psf),
    })
    if not focus:
        record.pop("focus_per_exposure")
    return psf, psf_full, record, {"models": native_models, "fwhm_models": fwhm_models}


# ---------------------------------------------------------------------------
# The native PSF of one exposure (frame products, PyAutoReduce#138)

# Native pixels either side of the centre in the oversampled kernel: the
# library stamps span +-12.5.
OVERSAMPLED_HALF_NATIVE = 12


def frame_kernels(model, x: float, y: float, psf_shape, psf_full_shape):
    """
    ``(psf, psf_full, oversampled)`` of one exposure chip from its library
    model at detector position ``(x, y)`` (0-based): the point sits on a pixel
    centre. The first two are sampled at native pixels; ``oversampled`` holds
    ``OVERSAMPLING`` samples per native pixel, its centre sample on the pixel
    centre, in the rows-upward order of the frame. All have odd sides and unit
    sum.

    The library models are effective PSFs: each sample is the light a whole
    native pixel centred there would collect. A model that convolves at the
    finer sampling and then bins to native pixels applies the pixel twice
    unless it first removes it from the oversampled kernel.
    """
    at = _AtPosition(model, x, y)

    def sample(offsets_y, offsets_x):
        yy, xx = np.meshgrid(offsets_y, offsets_x, indexing="ij")
        k = np.asarray(at.evaluate(xx, yy, 1.0, 0.0, 0.0), dtype=float)
        return k / k.sum()

    def native(shape):
        hy, hx = (int(s) // 2 for s in shape)
        return sample(np.arange(-hy, hy + 1.0), np.arange(-hx, hx + 1.0))

    half = OVERSAMPLED_HALF_NATIVE * OVERSAMPLING + 1
    fine = np.arange(-half, half + 1) / OVERSAMPLING
    return native(psf_shape), native(psf_full_shape), sample(fine, fine)
