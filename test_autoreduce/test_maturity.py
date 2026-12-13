"""The maturity record (autoreduce/maturity.yaml): schema, reader and decision pages."""

import copy
from pathlib import Path

import pytest

import autoreduce
from autoreduce.maturity import (
    INSTRUMENTS,
    load_record,
    missing_decision_pages,
    render_banner,
    render_status_cell,
    rows_from,
    validate,
)

DOCS_MATURITY = Path(__file__).resolve().parents[1] / "docs" / "maturity"


def _bar(status="unresearched", ruled=False, date=None, evidence=None):
    return {"status": status, "ruled": ruled, "date": date, "evidence": evidence, "note": "x"}


def _record(*rows):
    return {"schema_version": 1, "rows": list(rows)}


def _row(instrument="hst_acs", filt="F814W", product="mosaic", bar1=None, bar2=None):
    return {
        "instrument": instrument,
        "filter": filt,
        "product": product,
        "bar1_stars": bar1 or _bar(),
        "bar2_lensing": bar2 or _bar(),
    }


def test_shipped_record_validates():
    assert validate(load_record()) == []


def test_every_instrument_folder_has_a_row_and_no_euclid():
    instruments = {row.instrument for row in autoreduce.maturity()}
    assert instruments == set(INSTRUMENTS)
    assert not any("euclid" in row.instrument.lower() for row in autoreduce.maturity())


def test_shipped_ruled_bars_have_decision_pages():
    assert missing_decision_pages(autoreduce.maturity(), DOCS_MATURITY) == []


def test_reader_filters():
    assert {r.product for r in autoreduce.maturity(instrument="hst_acs")} == {"mosaic", "exposures"}
    rows = autoreduce.maturity(instrument="hst_wfc3_ir", filter="F160W", product="mosaic")
    assert len(rows) == 1
    assert rows[0].bar1_stars.status == "failed"
    assert rows[0].bar1_stars.ruled is True
    assert all(r.product == "exposures" for r in autoreduce.maturity(product="exposures"))
    assert autoreduce.maturity(instrument="no_such") == []


def test_dates_are_strings():
    row = autoreduce.maturity(instrument="hst_acs", product="mosaic")[0]
    assert row.bar1_stars.date == "2026-12-13"


@pytest.mark.parametrize(
    "record, fragment",
    [
        (_record(_row(bar1=_bar(status="done"))), "unknown status"),
        (_record(_row(), _row()), "duplicate row key"),
        (_record(_row(bar1=_bar(status="passed"))), "passed requires ruled"),
        (
            _record(_row(bar1=_bar(status="failed", ruled=True, date="2026-12-12"))),
            "needs a date and evidence",
        ),
        (_record(_row(instrument="euclid_vis")), "unknown instrument"),
        (_record(_row(product="cube")), "product must be"),
    ],
)
def test_bad_records_rejected(record, fragment):
    errors = validate(record)
    assert any(fragment in e for e in errors), errors


def test_proposed_failed_is_allowed():
    assert validate(_record(_row(bar1=_bar(status="failed", date="2026-12-12")))) == []


def test_ruled_researched_bar_requires_decision_page(tmp_path):
    for status in ("passed", "failed", "in_research"):
        ruled = _bar(status=status, ruled=True, date="2026-12-12", evidence="https://x")
        rows = rows_from(_record(_row(bar1=ruled)))
        assert missing_decision_pages(rows, tmp_path) == ["hst_acs_F814W_mosaic.md"]
    (tmp_path / "hst_acs_F814W_mosaic.md").write_text("# decision\n")
    assert missing_decision_pages(rows, tmp_path) == []


def test_ruled_unresearched_bar_needs_no_page(tmp_path):
    ruled = _bar(ruled=True, date="2026-12-12", evidence="https://x")
    rows = rows_from(_record(_row(bar1=ruled, bar2=ruled)))
    assert validate(_record(_row(bar1=ruled, bar2=ruled))) == []
    assert missing_decision_pages(rows, tmp_path) == []


def test_shipped_record_is_ruled():
    for row in autoreduce.maturity():
        for bar in (row.bar1_stars, row.bar2_lensing):
            assert bar.ruled and bar.date == "2026-12-13" and bar.evidence.startswith("https://")


def test_renderers():
    unresearched = render_banner("alma")
    assert unresearched.startswith("Maturity: not yet researched")
    assert unresearched.count(".") == 2  # one sentence ending "maturity.yaml)."
    assert render_status_cell(autoreduce.maturity(instrument="alma")) == "Unresearched"
    cell = render_status_cell(autoreduce.maturity(instrument="hst_wfc3_ir", product="mosaic"))
    assert cell == "Stars: failed · Lensing: failed"
    assert "proposed" not in render_banner("hst_acs")
    proposed = rows_from(_record(_row(bar1=_bar(status="failed", date="2026-12-12"))))
    banner = render_banner("hst_acs", proposed)
    assert "failed (proposed)" in banner and '"proposed" means' in banner


def test_validate_does_not_mutate():
    data = load_record()
    before = copy.deepcopy(data)
    validate(data)
    assert data == before
