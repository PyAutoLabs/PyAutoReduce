"""
The per-dataset human record (data-reduction phase 5, PyAutoReduce#115).

Every reduced dataset folder holds ``reduction.json`` (the machine record)
plus two files generated from it for people:

* ``reduction.png``: one quality sheet (data, noise map, signal-to-noise,
  weight, exposure footprints, PSF, star stamps with model and residual,
  blank sky against the noise map);
* ``reduction.md``: the maturity status of this instrument and filter,
  then what each stage did, each setting against its default, measured
  quality, warnings, frame facts and software versions.

Frame products get the same pair in ``frames/``. The package stage writes
them at the end of every reduction; :func:`report` regenerates them for a
dataset reduced earlier, without reducing again.

matplotlib is imported only inside :func:`report` (Agg backend), so
``import autoreduce`` stays light.
"""

import json
from pathlib import Path
from typing import Dict, Optional, Union

PNG_NAME = "reduction.png"
MD_NAME = "reduction.md"


def report(
    path: Union[str, Path],
    *,
    png: bool = True,
    md: bool = True,
    frames: bool = True,
) -> Dict[str, str]:
    """
    Write ``reduction.png`` and ``reduction.md`` into the dataset folder
    ``path`` from its ``reduction.json`` (and ``frames/reduction.png`` +
    ``frames/reduction.md`` when ``frames/manifest.json`` exists and the
    record declares frame products). Each file is replaced only once it is
    written in full; a stale earlier file is removed, never left beside new ones.

    A folder with no ``reduction.json`` (a dataset assembled by hand) still
    gets both files: the sheet shows its FITS files and the text says the
    record is missing and lists the side files naming the sources.

    Parameters
    ----------
    path
        The dataset folder (the one holding ``data.fits``).
    png, md
        Which of the two files to write.
    frames
        Also write the pair for the frame products, when present.

    Returns
    -------
    ``{"png": path, "md": path, "frames_png": path, "frames_md": path}``
    for the files written.
    """
    folder = Path(path)
    if not folder.is_dir():
        raise FileNotFoundError(f"not a dataset folder: {folder}")
    from . import text as text_mod

    record_path = folder / "reduction.json"
    record: Optional[Dict] = None
    if record_path.exists():
        record = json.loads(record_path.read_text())
    written: Dict[str, str] = {}

    if md:
        content = (text_mod.build_markdown(record, folder) if record is not None
                   else text_mod.build_unrecorded_markdown(folder))
        _publish_text(folder / MD_NAME, content)
        written["md"] = str(folder / MD_NAME)
    if png:
        from . import sheet as sheet_mod

        _publish(folder / PNG_NAME, lambda out: sheet_mod.build_sheet(folder, record or {}, out,
                                                                      unrecorded=record is None))
        written["png"] = str(folder / PNG_NAME)

    # Frames: only when the current record declares them (finding 11); a
    # folder without a record keeps showing whatever frames/ it holds.
    manifest_path = folder / "frames" / "manifest.json"
    declared = record is None or bool(record.get("frames"))
    if not declared:
        for name in (MD_NAME, PNG_NAME):  # generated earlier, for frames this record does not have
            (folder / "frames" / name).unlink(missing_ok=True)
    if frames and declared and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        frames_dir = manifest_path.parent
        if md:
            _publish_text(frames_dir / MD_NAME, text_mod.build_frames_markdown(record or {}, manifest))
            written["frames_md"] = str(frames_dir / MD_NAME)
        if png:
            from . import sheet as sheet_mod

            _publish(frames_dir / PNG_NAME,
                     lambda out: sheet_mod.build_frames_sheet(frames_dir, manifest, out))
            written["frames_png"] = str(frames_dir / PNG_NAME)
    return written


def _publish(path: Path, write) -> None:
    """
    Write a generated file through a temporary name and replace ``path`` only
    on success. The previous file is removed first, so a failure never leaves
    an earlier run's file beside this run's others (finding 11).
    """
    path = Path(path)
    tmp = path.with_name(f".{path.stem}.partial{path.suffix}")
    path.unlink(missing_ok=True)
    try:
        write(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _publish_text(path: Path, content: str) -> None:
    _publish(path, lambda out: Path(out).write_text(content, encoding="utf-8"))
