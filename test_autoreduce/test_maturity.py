"""The maturity record (autoreduce/maturity.yaml): schema, reader and decision pages."""

import copy
from pathlib import Path

import pytest

import autoreduce
from autoreduce.maturity import (
    INSTRUMENTS,
    decision_page_errors,
    load_record,
    missing_decision_pages,
    render_banner,
    render_status_cell,
    rows_from,
    validate,
)

DOCS_MATURITY = Path(__file__).resolve().parents[1] / "docs" / "maturity"


REPRODUCTION = {
    "script": "scripts/hst_acs/mosaic.py",
    "pyautoreduce_revision": "08f8a59" + "0" * 33,
    "result": "https://x/result",
}


def _bar(status="unresearched", ruled=False, date=None, evidence=None, reproduction=None):
    bar = {"status": status, "ruled": ruled, "date": date, "evidence": evidence, "note": "x"}
    if reproduction is not None:
        bar["reproduction"] = reproduction
    return bar


def _passed(**reproduction):
    return _bar(status="passed", ruled=True, date="2026-12-12", evidence="https://x",
                reproduction={**REPRODUCTION, **reproduction} if reproduction is not None else None)


def _record(*rows):
    return {"schema_version": 2, "rows": list(rows)}


def _page(path, bar1, bar2, extra=""):
    path.write_text(f"# decision\n\nBar 1 verdict: {bar1}\n\nBar 2 verdict: {bar2}\n{extra}")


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
        ({"schema_version": 1, "rows": [_row()]}, "schema_version must be 2"),
        (_record(_row(bar1=_bar(status="passed", ruled=True, date="2026-12-12", evidence="https://x"))),
         "passed requires a reproduction block"),
        (_record(_row(bar1=_passed(script=""))), "reproduction.script must be a non-empty string"),
        (_record(_row(bar1=_passed(pyautoreduce_revision=None))),
         "reproduction.pyautoreduce_revision must be a non-empty string"),
        (_record(_row(bar1=_passed(result="  "))), "reproduction.result must be a non-empty string"),
        # Finding 13 (#121): format checks on the script path and the revision.
        (_record(_row(bar1=_passed(script="/home/x/scripts/hst_acs/mosaic.py"))), "not absolute"),
        (_record(_row(bar1=_passed(script="Science/complete/project/private_control.py"))),
         "starting 'scripts/'"),
        (_record(_row(bar1=_passed(script="scripts/../../project/control.py"))), "'..' component"),
        (_record(_row(bar1=_passed(script="scripts/hst_acs/mosaic.ipynb"))), "ending '.py'"),
        (_record(_row(bar1=_passed(script="scripts\\hst_acs\\mosaic.py"))), "forward slashes"),
        (_record(_row(bar1=_passed(pyautoreduce_revision="08f8a59"))), "40-character"),
        (_record(_row(bar1=_passed(pyautoreduce_revision="08F8A59" + "0" * 33))), "40-character"),
        (_record(_row(bar1=_passed(pyautoreduce_revision="experimental-branch-name-of-forty-chars!"))),
         "40-character"),
    ],
)
def test_bad_records_rejected(record, fragment):
    errors = validate(record)
    assert any(fragment in e for e in errors), errors


def test_passed_with_reproduction_validates():
    assert validate(_record(_row(bar1=_passed()))) == []
    row = rows_from(_record(_row(bar1=_passed())))[0]
    assert row.bar1_stars.reproduction == REPRODUCTION


def test_passed_without_reproduction_rejected():
    """Astra finding 9: the shipped F160W exposures row cannot be passed on its URL alone."""
    data = load_record()
    row = next(r for r in data["rows"]
               if (r["instrument"], r["filter"], r["product"]) == ("hst_wfc3_ir", "F160W", "exposures"))
    row["bar1_stars"]["status"] = "passed"
    row["bar1_stars"].pop("reproduction", None)
    errors = validate(data)
    assert any("passed requires a reproduction block" in e for e in errors), errors


def test_proposed_failed_is_allowed():
    assert validate(_record(_row(bar1=_bar(status="failed", date="2026-12-12")))) == []


def test_ruled_researched_bar_requires_decision_page(tmp_path):
    for status in ("passed", "failed", "in_research"):
        ruled = _bar(status=status, ruled=True, date="2026-12-12", evidence="https://x")
        rows = rows_from(_record(_row(bar1=ruled)))
        assert missing_decision_pages(rows, tmp_path) == ["hst_acs_F814W_mosaic.md"]
    _page(tmp_path / "hst_acs_F814W_mosaic.md", "in_research", "unresearched")
    assert missing_decision_pages(rows, tmp_path) == []


def test_decision_page_contradicting_the_record_is_flagged(tmp_path):
    ruled = _bar(status="in_research", ruled=True, date="2026-12-12", evidence="https://x")
    rows = rows_from(_record(_row(bar1=ruled)))
    page = tmp_path / "hst_acs_F814W_mosaic.md"
    _page(page, "passed", "unresearched")
    assert missing_decision_pages(rows, tmp_path) == ["hst_acs_F814W_mosaic.md"]
    (error,) = decision_page_errors(rows, tmp_path)
    assert "Bar 1 verdict: passed" in error and "bar1_stars in_research" in error
    # A page without the verdict lines, or stating one twice, is flagged too.
    page.write_text("# decision\n\n- **Bar 1 (stars):** in research\n")
    assert len(decision_page_errors(rows, tmp_path)) == 2
    _page(page, "in_research", "unresearched", extra="\nBar 1 verdict: in_research\n")
    assert any("found 2" in e for e in decision_page_errors(rows, tmp_path))
    _page(page, "in_research", "unresearched")
    assert decision_page_errors(rows, tmp_path) == []


def test_shipped_decision_pages_state_the_recorded_verdicts():
    assert decision_page_errors(autoreduce.maturity(), DOCS_MATURITY) == []


def test_ruled_unresearched_bar_needs_no_page(tmp_path):
    ruled = _bar(ruled=True, date="2026-12-12", evidence="https://x")
    rows = rows_from(_record(_row(bar1=ruled, bar2=ruled)))
    assert validate(_record(_row(bar1=ruled, bar2=ruled))) == []
    assert missing_decision_pages(rows, tmp_path) == []


def test_shipped_record_is_ruled():
    for row in autoreduce.maturity():
        for bar in (row.bar1_stars, row.bar2_lensing):
            assert bar.ruled and bar.date in ("2026-12-13", "2026-12-16", "2026-12-17") and bar.evidence.startswith("https://")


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
