"""Is the cutout centred on the lens light? (PyAutoReduce#139)"""

from types import SimpleNamespace

import numpy as np
import pytest

from autoreduce import instruments, pipeline
from autoreduce.package import centring
from autoreduce.report import text
from autoreduce.target import TargetSpec

RA, DEC, SCALE = 217.5, 41.1, 0.065


def _mosaic(*sources, noise=0.01, n=241):
    """Gaussians ``(east", north", peak, sigma")`` about the target on a north-up mosaic."""
    from astropy.wcs import WCS

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval, w.wcs.crpix = [RA, DEC], [n // 2 + 1, n // 2 + 1]
    w.wcs.cdelt = [-SCALE / 3600, SCALE / 3600]
    yy, xx = np.mgrid[:n, :n] - n // 2
    sci = np.random.default_rng(1).normal(0.0, noise, (n, n))
    for e, nn, peak, sig in sources:
        sci += peak * np.exp(-0.5 * ((xx * SCALE + e) ** 2 + (yy * SCALE - nn) ** 2) / sig**2)
    return sci, w.to_header()


def _measure(*sources, **kw):
    return centring.measure_light_centre(*_mosaic(*sources, **kw), RA, DEC, SCALE)


def _run(*sources, recentre=None):
    sci, header = _mosaic(*sources)
    spec = TargetSpec(name="t", ra=RA, dec=DEC, instrument="wfc3_ir", final_scale=SCALE,
                      cutout_shape=(101, 101), recentre=recentre)
    ctx = SimpleNamespace(spec=spec, record={}, adapter=instruments.get("wfc3_ir"))
    pipeline._centre(ctx, sci, header)
    return ctx


def test_offset_is_measured_with_its_direction():
    rec = _measure((0.15, -0.12, 5.0, 0.2))
    assert rec["trusted"]
    ra, dec = rec["light_radec"]
    assert (ra - RA) * 3600 * np.cos(np.deg2rad(DEC)) == pytest.approx(0.15, abs=0.003)
    assert (dec - DEC) * 3600 == pytest.approx(-0.12, abs=0.003)
    assert rec["light_to_target_arcsec"] == pytest.approx(0.192, abs=0.003)


@pytest.mark.parametrize("sources, reason", [
    ([], "no significant light"),
    ([(0.8, 0.0, 5.0, 0.3)], "edge of the search radius"),
    # A companion as bright as the lens pulls the wide window away from the narrow one.
    ([(0.0, 0.0, 5.0, 0.08), (0.32, 0.0, 4.0, 0.12)], "between the two smoothing scales"),
])
def test_untrusted_measurements_say_why(sources, reason):
    rec = _measure(*sources)
    assert rec["trusted"] is False and reason in rec["reason"]


def test_missing_data_near_the_target():
    sci, header = _mosaic((0.0, 0.0, 5.0, 0.2))
    sci[121, 122] = np.nan
    rec = centring.measure_light_centre(sci, header, RA, DEC, SCALE)
    assert not rec["trusted"] and "without data" in rec["reason"]


def test_default_reports_and_warns_but_moves_nothing():
    with pytest.warns(UserWarning, match="from the centre of the cutout"):
        ctx = _run((0.2, 0.0, 5.0, 0.2))
    rec = ctx.record["centring"]
    assert (ctx.spec.ra, ctx.spec.dec) == (RA, DEC) and rec["recentred"] is False
    assert rec["offset_arcsec"] == pytest.approx(0.2, abs=0.005)
    assert any("from the centre of the cutout" in w for w in text.collect_warnings(ctx.record))


def test_small_offset_does_not_warn(recwarn):
    ctx = _run((0.06, 0.0, 5.0, 0.2))
    assert not [w for w in recwarn if "centre of the cutout" in str(w.message)]
    assert text.collect_warnings(ctx.record) == []


def test_recentre_moves_every_later_product():
    ctx = _run((0.2, 0.1, 5.0, 0.2), recentre="light")
    rec = ctx.record["centring"]
    assert [ctx.spec.ra, ctx.spec.dec] == rec["light_radec"] == rec["product_radec"]
    assert rec["target_radec"] == [RA, DEC] and rec["recentred"] is True
    # Whole-pixel cut: at most half a pixel per axis remains.
    assert max(abs(v) for v in rec["offset_px_yx"]) <= 0.5 + 1e-6
    assert "on that centre" in "\n".join(text._centring_section(ctx.record))


def test_recentre_refuses_an_untrusted_centre():
    ctx = _run((0.8, 0.0, 5.0, 0.3), recentre="light")
    assert (ctx.spec.ra, ctx.spec.dec) == (RA, DEC)
    assert ctx.record["centring"]["recentred"] is False
    assert any("not recentred" in w for w in text.collect_warnings(ctx.record))


def test_spec_values():
    with pytest.raises(ValueError, match="recentre"):
        TargetSpec(name="t", ra=RA, dec=DEC, recentre="peak")
