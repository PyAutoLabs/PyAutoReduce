"""
The PyAutoReduce maturity record: how far each reduction has been proven.

The record lives in ``autoreduce/maturity.yaml`` (package data). Each row is
keyed by instrument x filter x product and carries two bars:

- ``bar1_stars``: residuals on stars or other objects are good;
- ``bar2_lensing``: the product is used successfully in PyAutoLens and passes
  lensing metrics.

Rules (data-reduction epic, PyAutoReduce#102): the YAML is the one record and
every workspace status surface is generated from it (R3); verdicts are the
human's, recorded with evidence (R4); nothing is deleted (R7). See
``docs/maturity/README.md``.

Pure stdlib + PyYAML, so ``import autoreduce`` stays light.
"""

import datetime
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import List, Optional

import yaml

INSTRUMENTS = (
    "hst_acs",
    "hst_wfc3_ir",
    "hst_wfc3_uvis",
    "jwst_nircam",
    "keck_nirc2",
    "alma",
    "surveys",
)
PRODUCTS = ("mosaic", "exposures")
STATUSES = ("unresearched", "in_research", "passed", "failed")
BARS = ("bar1_stars", "bar2_lensing")
BAR_LABELS = {"bar1_stars": "Stars", "bar2_lensing": "Lensing"}
RECORD_PATH = "autoreduce/maturity.yaml"


@dataclass(frozen=True)
class Bar:
    status: str
    ruled: bool
    date: Optional[str]
    evidence: Optional[str]
    note: str

    @property
    def label(self) -> str:
        """Short human text for the status, e.g. ``failed (proposed)``."""
        text = self.status.replace("_", " ")
        if self.status != "unresearched" and not self.ruled:
            text += " (proposed)"
        return text


@dataclass(frozen=True)
class MaturityRow:
    instrument: str
    filter: str
    product: str
    bar1_stars: Bar
    bar2_lensing: Bar

    @property
    def key(self) -> tuple:
        return (self.instrument, self.filter, self.product)

    @property
    def unresearched(self) -> bool:
        return all(
            getattr(self, bar).status == "unresearched" for bar in BARS
        )

    @property
    def page_name(self) -> str:
        """Decision-page filename under ``docs/maturity/`` for this row."""
        return f"{self.instrument}_{self.filter}_{self.product}.md"


def _date_str(value) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, datetime.date):
        return value.isoformat()
    return str(value)


def load_record() -> dict:
    """Return the raw packaged record (the parsed ``maturity.yaml``)."""
    text = resources.files("autoreduce").joinpath("maturity.yaml").read_text(
        encoding="utf-8"
    )
    return yaml.safe_load(text)


def validate(data: dict) -> List[str]:
    """
    Return a list of schema errors in a parsed record (empty when valid).

    A bar's status must be known; ``passed`` requires ``ruled: true``; a ruled
    bar needs a date and evidence. ``failed`` may stand as a proposal. The
    decision-page rule is checked by ``missing_decision_pages``.
    """
    errors = []
    if not isinstance(data, dict):
        return ["record is not a mapping"]
    if data.get("schema_version") != 1:
        errors.append(f"schema_version must be 1, got {data.get('schema_version')!r}")
    rows = data.get("rows")
    if not isinstance(rows, list) or not rows:
        return errors + ["record has no rows"]

    seen = set()
    for i, row in enumerate(rows):
        where = f"row {i}"
        if not isinstance(row, dict):
            errors.append(f"{where}: not a mapping")
            continue
        instrument = row.get("instrument")
        filt = row.get("filter")
        product = row.get("product")
        where = f"row {i} ({instrument}, {filt}, {product})"
        if instrument not in INSTRUMENTS:
            errors.append(f"{where}: unknown instrument {instrument!r}")
        if not isinstance(filt, str) or not filt:
            errors.append(f"{where}: filter must be a filter name or 'any'")
        if product not in PRODUCTS:
            errors.append(f"{where}: product must be one of {PRODUCTS}")
        key = (instrument, filt, product)
        if key in seen:
            errors.append(f"{where}: duplicate row key")
        seen.add(key)

        for bar_name in BARS:
            bar = row.get(bar_name)
            if not isinstance(bar, dict):
                errors.append(f"{where}: missing {bar_name}")
                continue
            status = bar.get("status")
            ruled = bar.get("ruled")
            if status not in STATUSES:
                errors.append(f"{where} {bar_name}: unknown status {status!r}")
            if not isinstance(ruled, bool):
                errors.append(f"{where} {bar_name}: ruled must be true or false")
            if status == "passed" and ruled is not True:
                errors.append(f"{where} {bar_name}: passed requires ruled: true")
            if ruled is True and (not bar.get("date") or not bar.get("evidence")):
                errors.append(f"{where} {bar_name}: a ruled bar needs a date and evidence")
            date = bar.get("date")
            if date is not None:
                try:
                    datetime.date.fromisoformat(_date_str(date))
                except ValueError:
                    errors.append(f"{where} {bar_name}: date must be YYYY-MM-DD")
            if not isinstance(bar.get("note"), str):
                errors.append(f"{where} {bar_name}: note must be a line of text")
    return errors


def missing_decision_pages(rows: List[MaturityRow], docs_dir) -> List[str]:
    """
    Return the decision pages ``docs_dir`` lacks.

    A row needs a page once any of its bars is ruled with a status other than
    ``unresearched`` (a ruled unresearched bar has nothing to evidence).
    """
    docs_dir = Path(docs_dir)
    missing = []
    for row in rows:
        if any(
            getattr(row, bar).ruled and getattr(row, bar).status != "unresearched"
            for bar in BARS
        ):
            if not (docs_dir / row.page_name).is_file():
                missing.append(row.page_name)
    return missing


def _bar(raw: dict) -> Bar:
    return Bar(
        status=raw["status"],
        ruled=raw["ruled"],
        date=_date_str(raw.get("date")),
        evidence=raw.get("evidence"),
        note=raw.get("note", ""),
    )


def rows_from(data: dict) -> List[MaturityRow]:
    """Build ``MaturityRow`` objects from a parsed, valid record."""
    return [
        MaturityRow(
            instrument=row["instrument"],
            filter=row["filter"],
            product=row["product"],
            bar1_stars=_bar(row["bar1_stars"]),
            bar2_lensing=_bar(row["bar2_lensing"]),
        )
        for row in data["rows"]
    ]


def maturity(
    instrument: Optional[str] = None,
    filter: Optional[str] = None,
    product: Optional[str] = None,
) -> List[MaturityRow]:
    """
    Return the maturity rows, optionally filtered by instrument, filter and product.

    >>> import autoreduce
    >>> autoreduce.maturity(instrument="hst_wfc3_ir", product="mosaic")[0].bar1_stars.status
    'failed'
    """
    data = load_record()
    errors = validate(data)
    if errors:
        raise ValueError("invalid maturity record:\n" + "\n".join(errors))
    rows = rows_from(data)
    return [
        row
        for row in rows
        if (instrument is None or row.instrument == instrument)
        and (filter is None or row.filter == filter)
        and (product is None or row.product == product)
    ]


def _row_summary(row: MaturityRow) -> str:
    if row.unresearched:
        return "unresearched"
    return (
        f"stars {row.bar1_stars.label}, lensing {row.bar2_lensing.label}"
    )


def _row_name(row: MaturityRow) -> str:
    if row.filter == "any":
        return row.product
    return f"{row.filter} {row.product}"


def render_status_cell(rows: List[MaturityRow]) -> str:
    """Short status text for a table cell covering one instrument's rows."""
    if not rows or all(row.unresearched for row in rows):
        return "Unresearched"
    if len(rows) == 1:
        row = rows[0]
        return (
            f"Stars: {row.bar1_stars.label} · Lensing: {row.bar2_lensing.label}"
        )
    return "; ".join(f"{_row_name(row)}: {_row_summary(row)}" for row in rows)


def render_banner(instrument: str, rows: Optional[List[MaturityRow]] = None) -> str:
    """One-sentence maturity banner for an instrument folder README."""
    if rows is None:
        rows = maturity(instrument=instrument)
    else:
        rows = [row for row in rows if row.instrument == instrument]
    if not rows or all(row.unresearched for row in rows):
        return (
            "Maturity: not yet researched — the code and scripts run, but no "
            "reduction here has been checked on stars or in lensing "
            f"(see {RECORD_PATH})."
        )
    parts = "; ".join(f"{_row_name(row)} — {_row_summary(row)}" for row in rows)
    unruled = any(
        not getattr(row, bar).ruled and getattr(row, bar).status != "unresearched"
        for row in rows
        for bar in BARS
    )
    if unruled:
        parts += '; "proposed" means not yet ruled by a human'
    return f"Maturity: {parts} (see {RECORD_PATH})."
