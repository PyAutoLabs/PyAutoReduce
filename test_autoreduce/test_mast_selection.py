"""MAST selection hygiene (issue #87): footprint coverage and calibration intent.

Rows are trimmed copies of the live MAST rows for SDSS J0252+0039 WFC3/UVIS
F390W (2026-12-04). The direct association rows carry a single-chip
footprint that misses the target, which is what broke the 0.5 arcmin cone.
"""

from autoreduce.acquire.mast import (
    covers_target,
    footprint_contains,
    is_science_intent,
    parse_s_region,
    select_observations,
)

RA, DEC = 43.188375, 0.666222
RADIUS_DEG = 0.5 / 60.0

# One-chip footprint of ibzi01010 / ibzi02010: nearest edge 0.6-1' from target.
SINGLE_CHIP = (
    "POLYGON 43.1475533063553 0.6555586013714035 43.16407244753368 "
    "0.6977809513892083 43.18567712493783 0.6908587207854227 "
    "43.1691578201383 0.6486364439484833 43.1475533063553 0.6555586013714035"
)
# The chip the target falls on (first polygon of the HAP visit product).
TARGET_CHIP = (
    "POLYGON ICRS 43.16938819051684 0.6488025787079376 43.18609576772776 "
    "0.6908327931918273 43.20745905745922 0.6838221691864664 "
    "43.19069629278074 0.642045158212517 43.16938819051684 0.6488025787079376"
)


def _row(obs_id, proposal_id, s_ra, s_dec, s_region, intent="science"):
    return {
        "obs_id": obs_id,
        "proposal_id": proposal_id,
        "s_ra": s_ra,
        "s_dec": s_dec,
        "s_region": s_region,
        "intentType": intent,
    }


ROWS = [
    # Direct science rows: centre 0.18" from target, footprint misses it.
    _row("ibzi01010", "12898", 43.18841666667, 0.6661944444444, SINGLE_CHIP),
    _row("ibzi02010", "12898", 43.18841666667, 0.6661944444444, SINGLE_CHIP),
    # HAP visit product: covers target but is a renamed copy.
    _row("hst_12898_01_wfc3_uvis_f390w_ibzi01", "12898", 43.18841666667,
         0.6661944444444, TARGET_CHIP + " " + SINGLE_CHIP),
    # Calibration dark 40" away, same single-chip footprint.
    _row("ic7479010", "13076", 43.17828881077, 0.6706255053998, SINGLE_CHIP,
         intent="calibration"),
]


def test_parse_s_region_multi_polygon_and_frame_tokens():
    shapes = parse_s_region(TARGET_CHIP + " " + SINGLE_CHIP)
    assert [kind for kind, _ in shapes] == ["polygon", "polygon"]
    assert len(shapes[0][1]) == 5
    assert parse_s_region("CIRCLE ICRS 10.0 -5.0 0.1") == [
        ("circle", (10.0, -5.0, 0.1))
    ]
    assert parse_s_region(None) == []


def test_footprint_contains():
    assert footprint_contains(TARGET_CHIP, RA, DEC)
    assert not footprint_contains(SINGLE_CHIP, RA, DEC)
    assert footprint_contains(SINGLE_CHIP + " " + TARGET_CHIP, RA, DEC)
    assert footprint_contains("CIRCLE ICRS 43.19 0.67 0.01", RA, DEC)
    assert not footprint_contains("CIRCLE ICRS 43.30 0.67 0.01", RA, DEC)


def test_covers_target_by_centre_or_footprint():
    # Centre within radius, footprint misses: kept (the #87 case).
    assert covers_target(ROWS[0], RA, DEC, RADIUS_DEG)
    # Centre far, footprint contains target: kept (offset pointing).
    offset = _row("x", "1", 43.25, 0.70, TARGET_CHIP)
    assert covers_target(offset, RA, DEC, RADIUS_DEG)
    # Neither: dropped (neighbouring pointing).
    assert not covers_target(_row("y", "1", 43.15, 0.66, SINGLE_CHIP), RA, DEC,
                             RADIUS_DEG)


def test_is_science_intent():
    assert is_science_intent("science")
    assert is_science_intent(None)
    assert not is_science_intent("calibration")
    assert not is_science_intent(" Calibration ")


def test_select_observations_keeps_direct_science_rows_covering_target():
    selected = select_observations(ROWS, target=(RA, DEC, RADIUS_DEG))
    assert [r["obs_id"] for r in selected] == ["ibzi01010", "ibzi02010"]


def test_select_observations_proposal_filter_and_no_target():
    assert select_observations(ROWS, proposal_ids=["13076"]) == []
    # Without a target the coverage cut is off; hygiene still applies.
    assert [r["obs_id"] for r in select_observations(ROWS)] == [
        "ibzi01010",
        "ibzi02010",
    ]
