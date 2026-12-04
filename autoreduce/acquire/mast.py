"""
MAST acquisition (design doc stage 1).

Query hygiene (spike finding): plain coordinate queries also match HAP
products — skycells, whose member lists re-reference the same exposures many
times over and pull in neighbouring pointings, and visit-level associations,
whose calibrated products are renamed copies of the member exposures MAST
already serves directly (ingesting both drizzles every exposure twice; found
by the frame-products duplicate-ROOTNAME guard). We therefore keep only
*direct* calibration-level observations (numeric proposal IDs, obs_id not an
``hst_*`` HAP product) and optionally filter by proposal, then download the
adapter's calibrated exposure products.

Footprint hygiene (issue #87): MAST cone searches match on each
observation's footprint (``s_region``), and some direct association rows
carry a footprint covering only one detector chip — e.g. the WFC3/UVIS
F390W visits of SDSS J0252+0039 (program 12898), whose recorded polygon
lies 0.6-1 arcmin from the target even though the target is in the
exposure. A plain cone of the requested radius therefore returns only the
HAP rows, which the direct-only hygiene removes. We instead query a cone
padded by more than a detector size and keep a row when its centre lies
within the requested radius *or* its footprint contains the target, and we
drop calibration-intent rows (darks etc.), which a wider cone can pull in.
"""

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from ..instruments import InstrumentAdapter

#: Padding added to the MAST cone so observations whose recorded footprint
#: misses the target (single-chip ``s_region``) are still returned; the
#: post-filter in :func:`covers_target` restores the requested radius.
#: Larger than any HST detector half-diagonal.
FOOTPRINT_PAD_ARCMIN = 3.0


def _row_value(row, key, default=None):
    try:
        value = row[key]
    except (KeyError, ValueError):
        return default
    import numpy as np

    if np.ma.is_masked(value):
        return default
    return value


def parse_s_region(s_region) -> list:
    """Parse an STC-S ``s_region`` into shapes.

    Returns a list of ``("polygon", [(ra, dec), ...])`` and
    ``("circle", (ra, dec, radius))`` tuples, in degrees. Frame tokens
    (``ICRS``, ``J2000``...) are skipped; unknown shapes are ignored.
    """
    shapes = []
    kind, numbers = None, []

    def close():
        if kind == "polygon" and len(numbers) >= 6:
            pts = list(zip(numbers[0::2], numbers[1::2]))
            shapes.append(("polygon", pts))
        elif kind == "circle" and len(numbers) >= 3:
            shapes.append(("circle", tuple(numbers[:3])))

    if s_region is None:
        return shapes
    for token in str(s_region).split():
        upper = token.upper()
        if upper in ("POLYGON", "CIRCLE", "BOX", "POSITION", "UNION"):
            close()
            kind = upper.lower() if upper in ("POLYGON", "CIRCLE") else None
            numbers = []
            continue
        try:
            numbers.append(float(token))
        except ValueError:
            continue  # frame / flavour token
    close()
    return shapes


def _tangent_plane(ra, dec, ra0, dec0):
    """Gnomonic projection (degrees) of (ra, dec) about (ra0, dec0)."""
    import numpy as np

    ra, dec = np.radians(ra), np.radians(dec)
    ra0, dec0 = np.radians(ra0), np.radians(dec0)
    cos_c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    xi = np.cos(dec) * np.sin(ra - ra0) / cos_c
    eta = (
        np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)
    ) / cos_c
    return np.degrees(xi), np.degrees(eta)


def _angular_separation_deg(ra1, dec1, ra2, dec2) -> float:
    import numpy as np

    ra1, dec1, ra2, dec2 = map(np.radians, (ra1, dec1, ra2, dec2))
    hav = np.sin((dec2 - dec1) / 2) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin(
        (ra2 - ra1) / 2
    ) ** 2
    return float(np.degrees(2 * np.arcsin(np.sqrt(min(1.0, hav)))))


def footprint_contains(s_region, ra: float, dec: float) -> bool:
    """True if (ra, dec) lies inside any shape of the STC-S ``s_region``."""
    for kind, shape in parse_s_region(s_region):
        if kind == "circle":
            cra, cdec, r = shape
            if _angular_separation_deg(ra, dec, cra, cdec) <= r:
                return True
            continue
        xs, ys = _tangent_plane(
            [p[0] for p in shape], [p[1] for p in shape], ra, dec
        )
        # Ray cast from the origin (the target) along +xi.
        inside = False
        n = len(xs)
        for i in range(n):
            x1, y1, x2, y2 = xs[i], ys[i], xs[(i + 1) % n], ys[(i + 1) % n]
            if (y1 > 0) != (y2 > 0):
                x_cross = x1 + (0 - y1) * (x2 - x1) / (y2 - y1)
                if x_cross > 0:
                    inside = not inside
        if inside:
            return True
    return False


def covers_target(row, ra: float, dec: float, radius_deg: float) -> bool:
    """True if the row's centre is within ``radius_deg`` of the target or its
    footprint contains the target (footprints can cover one chip only)."""
    s_ra, s_dec = _row_value(row, "s_ra"), _row_value(row, "s_dec")
    if s_ra is not None and s_dec is not None:
        if _angular_separation_deg(ra, dec, float(s_ra), float(s_dec)) <= radius_deg:
            return True
    return footprint_contains(_row_value(row, "s_region"), ra, dec)


def is_science_intent(intent) -> bool:
    """False for calibration-intent rows (darks, flats...); True otherwise."""
    return str(intent or "").strip().lower() != "calibration"


def is_direct_product(filename: str) -> bool:
    """True for a direct calibrated product; False for renamed HAP copies.

    MAST attaches HAP visit-level copies (``hst_<proposal>_..._flc.fits``)
    to the *member exposure's own product list*, so filtering observations
    is not enough — the product table needs the same hygiene or every
    exposure downloads twice.
    """
    return not str(filename).startswith("hst_")


def is_direct_observation(obs_id: str, proposal_id: str) -> bool:
    """True for a direct program observation, False for HAP products."""
    # All HAP obs_ids are hst_* — skycells AND visit-level associations.
    # Visit-level HAP FLCs are renamed copies of the member exposures, so
    # keeping them alongside the direct rows ingests every exposure twice.
    if str(obs_id).startswith("hst_"):
        return False
    proposal = str(proposal_id).strip()
    return proposal.isdigit()


def select_observations(
    obs_table,
    proposal_ids: Optional[Sequence[str]] = None,
    target: Optional[Tuple[float, float, float]] = None,
):
    """Filter a MAST observation table to direct science observations.

    ``target`` is ``(ra, dec, radius_deg)``; when given, rows must cover the
    target (:func:`covers_target`).
    """
    keep = []
    for row in obs_table:
        if not is_direct_observation(row["obs_id"], row["proposal_id"]):
            continue
        if not is_science_intent(_row_value(row, "intentType")):
            continue
        if target is not None and not covers_target(row, *target):
            continue
        if proposal_ids is not None and str(row["proposal_id"]) not in set(
            str(p) for p in proposal_ids
        ):
            continue
        keep.append(row)
    return keep


def query_exposures(
    ra: float,
    dec: float,
    adapter: InstrumentAdapter,
    filter_name: str,
    radius: str = "0.5 arcmin",
    proposal_ids: Optional[Sequence[str]] = None,
):
    """Query MAST for direct observations of the target. Network."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.mast import Observations

    coord = SkyCoord(ra, dec, unit="deg")
    radius_deg = u.Quantity(radius).to_value(u.deg)
    search_radius = f"{radius_deg * 60.0 + FOOTPRINT_PAD_ARCMIN} arcmin"
    obs = Observations.query_criteria(
        coordinates=coord,
        radius=search_radius,
        obs_collection=adapter.mast_obs_collection,
        instrument_name=adapter.mast_instrument_name,
        filters=filter_name,
        dataproduct_type="image",
    )
    selected = select_observations(
        obs, proposal_ids=proposal_ids, target=(ra, dec, radius_deg)
    )
    if not selected:
        raise LookupError(
            f"no direct {adapter.mast_instrument_name} {filter_name} observations "
            f"at ({ra}, {dec}) within {radius}"
            + (f" for proposals {list(proposal_ids)}" if proposal_ids else "")
        )
    return selected


def download_exposures(
    observations,
    adapter: InstrumentAdapter,
    download_dir: Path,
) -> List[Path]:
    """Download the calibrated exposure products for the observations. Network."""
    from astropy.table import vstack
    from astroquery.mast import Observations

    products = vstack([Observations.get_product_list(row) for row in observations])
    calibrated = Observations.filter_products(
        products,
        productSubGroupDescription=[adapter.calibrated_suffix],
        mrp_only=False,
    )
    if len(calibrated) > 0:
        import numpy as np

        direct = np.array(
            [is_direct_product(fn) for fn in calibrated["productFilename"]]
        )
        calibrated = calibrated[direct]
    if len(calibrated) == 0:
        raise LookupError(
            f"observations carry no direct {adapter.calibrated_suffix} products"
        )
    Observations.download_products(calibrated, download_dir=str(download_dir))
    suffix = f"_{adapter.calibrated_suffix.lower()}.fits"
    # The glob applies the same hygiene: the download dir may still hold HAP
    # copies from acquisitions that predate the product filter.
    paths = sorted(
        p
        for p in set(Path(download_dir).rglob(f"*{suffix}"))
        if is_direct_product(p.name)
    )
    if not paths:
        raise FileNotFoundError(
            f"download reported success but no *{suffix} files under {download_dir}"
        )
    return list(paths)
