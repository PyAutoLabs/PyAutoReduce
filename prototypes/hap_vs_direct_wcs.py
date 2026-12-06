"""Compare the direct and HAP-visit WCS solutions of the same ACS/WFC exposures.

For each exposure of a target, open the direct calibration-family FLC
(``<ipppssoot>_flc.fits``) and its HAP visit-level copy
(``hst_<prop>_<visit>_acs_wfc_<filter>_<ipppssoo>_flc.fits``) and report:

- each family's active WCS solution name, RMS_RA / RMS_DEC (mas) and NMATCHES;
- the absolute offset between the two families at the target (arcsec): the
  sky position of the direct family's target pixel read through the HAP WCS;
- the relative offset: the target's pixel position in the HAP family minus
  the direct family, per exposure, and its spread across the visit's
  exposures (native px). A constant offset means both families carry the
  same relative alignment, which is all a drizzle and a lens model use.

It also centroids compact sources across the visit on the (identical) SCI
pixels and reports which family's WCS predicts their positions better
(``summary.star_registration``).

Usage (JSON on stdout; astropy warnings go to stderr):
    python prototypes/hap_vs_direct_wcs.py <target_ra> <target_dec> <direct_dir> <hap_dir> 2>/dev/null

The HAP copies come from MAST observation ``hst_<prop>_<visit>_acs_wfc_<filter>_<ipppss>``
(``astroquery.mast.Observations``, products named ``hst_*_flc.fits``). This is
a prototype: it prints the numbers in the design doc's parity appendix
(2026-12-06); it is not pipeline code.

Both directories are searched recursively. The full distortion model
(SIP + NPOL + D2IM) is used through ``astropy.wcs.WCS(header, fobj)``.
"""

import glob
import json
import os
import sys

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS


def chip_wcs(path, ra, dec):
    """Return (extver, wcs, header) of the chip holding (ra, dec)."""
    with fits.open(path) as hdul:
        for ext in hdul:
            if ext.name != "SCI":
                continue
            w = WCS(ext.header, hdul)
            x, y = w.all_world2pix([[ra, dec]], 0)[0]
            ny, nx = ext.data.shape
            if 0 <= x < nx and 0 <= y < ny:
                return ext.header["EXTVER"], w, dict(ext.header)
    raise RuntimeError(f"target not on any chip of {path}")


def solution(header):
    return {
        "wcsname": header.get("WCSNAME"),
        "rms_ra_mas": header.get("RMS_RA"),
        "rms_dec_mas": header.get("RMS_DEC"),
        "nmatches": header.get("NMATCHES"),
    }


def main(ra, dec, direct_dir, hap_dir):
    direct = {
        os.path.basename(p)[:8]: p
        for p in glob.glob(os.path.join(direct_dir, "**", "*_flc.fits"), recursive=True)
        if not os.path.basename(p).startswith("hst_")
    }
    hap = {
        os.path.basename(p).split("_")[-2][:8]: p
        for p in glob.glob(
            os.path.join(hap_dir, "**", "hst_*_flc.fits"), recursive=True
        )
    }
    rows = []
    for root in sorted(direct):
        if root not in hap:
            print(f"{root}: no HAP copy found")
            continue
        ext_d, w_d, h_d = chip_wcs(direct[root], ra, dec)
        ext_h, w_h, h_h = chip_wcs(hap[root], ra, dec)
        if ext_d != ext_h:
            raise RuntimeError(f"{root}: chip mismatch {ext_d} vs {ext_h}")
        pix_d = w_d.all_world2pix([[ra, dec]], 0)[0]
        pix_h = w_h.all_world2pix([[ra, dec]], 0)[0]
        sky_h = w_h.all_pix2world([pix_d], 0)[0]
        dra = (sky_h[0] - ra) * np.cos(np.radians(dec)) * 3600.0
        ddec = (sky_h[1] - dec) * 3600.0
        rows.append(
            {
                "exposure": root,
                "chip": int(ext_d),
                "direct": solution(h_d),
                "hap": solution(h_h),
                "abs_offset_arcsec": float(np.hypot(dra, ddec)),
                "abs_offset_dra_ddec_arcsec": [float(dra), float(ddec)],
                "pix_offset_hap_minus_direct_xy": [float(v) for v in (pix_h - pix_d)],
            }
        )
    off = np.array([r["pix_offset_hap_minus_direct_xy"] for r in rows])
    centred = off - off.mean(axis=0)
    summary = {
        "n_exposures": len(rows),
        "mean_pix_offset_xy": off.mean(axis=0).tolist(),
        "relative_spread_max_px": float(np.hypot(*centred.T).max()),
        "relative_spread_rms_px": float(np.sqrt((centred**2).sum(axis=1).mean())),
    }
    roots = [r["exposure"] for r in rows]
    summary["star_registration"] = star_registration(
        ra, dec, [direct[r] for r in roots], [hap[r] for r in roots], roots
    )
    print(json.dumps({"exposures": rows, "summary": summary}, indent=1))


def star_registration(ra, dec, direct_paths, hap_paths, roots, n_max=300):
    """Which family's WCS predicts compact-source positions across the visit better?

    Compact sources are detected on the reference exposure's target chip,
    carried to the sky through a family's WCS, projected into every other
    exposure through the same family's WCS, and re-centroided there on the
    same pixels (the SCI data are identical in both families; only the WCS
    differs). The median (measured - predicted) offset per exposure is that
    family's relative misregistration, in native pixels.
    """
    from photutils.centroids import centroid_2dg
    from photutils.detection import DAOStarFinder
    from astropy.stats import sigma_clipped_stats

    def load(path, extver):
        with fits.open(path) as hdul:
            sci = hdul["SCI", extver]
            return (
                sci.data.astype(float),
                hdul["DQ", extver].data,
                WCS(sci.header, hdul),
            )

    extver, _, _ = chip_wcs(direct_paths[0], ra, dec)
    ref, ref_dq, _ = load(direct_paths[0], extver)
    _, med, std = sigma_clipped_stats(ref, sigma=3.0)
    found = DAOStarFinder(fwhm=2.0, threshold=30 * std, peakmax=4.0e4)(
        np.where(ref_dq == 0, ref - med, 0.0)
    )
    if found is None or len(found) == 0:
        return {"n_sources_detected": 0, "chip": int(extver)}
    found.sort("flux", reverse=True)
    xy0 = np.array([found["xcentroid"], found["ycentroid"]]).T[:n_max]

    data = [load(p, extver)[:2] for p in direct_paths]
    result = {"n_sources_detected": int(len(found)), "chip": int(extver)}
    for family, paths in (("direct", direct_paths), ("hap", hap_paths)):
        wcss = [load(p, extver)[2] for p in paths]
        sky = wcss[0].all_pix2world(xy0, 0)
        per_exp = {}
        for j in range(1, len(paths)):
            pred = wcss[j].all_world2pix(sky, 0)
            img, dq = data[j]
            res = []
            for x, y in pred:
                ix, iy = int(round(x)), int(round(y))
                if not (4 <= ix < img.shape[1] - 4 and 4 <= iy < img.shape[0] - 4):
                    continue
                box = img[iy - 3 : iy + 4, ix - 3 : ix + 4]
                if np.any(dq[iy - 3 : iy + 4, ix - 3 : ix + 4] & ~(64 | 512 | 2048)):
                    continue
                try:
                    cx, cy = centroid_2dg(
                        box - np.median(img[iy - 8 : iy + 9, ix - 8 : ix + 9])
                    )
                except Exception:
                    continue
                if np.isfinite(cx) and np.isfinite(cy):
                    res.append((ix - 3 + cx - x, iy - 3 + cy - y))
            res = np.array(res)
            good = np.all(np.abs(res) < 1.0, axis=1)
            res = res[good]
            m = np.median(res, axis=0)
            err = 1.2533 * res.std(axis=0) / np.sqrt(len(res))
            per_exp[roots[j]] = {
                "n": int(len(res)),
                "median_offset_xy": [float(v) for v in m],
                "median_offset_err_xy": [float(v) for v in err],
                "abs_px": float(np.hypot(*m)),
            }
        result[family] = {
            "per_exposure_vs_" + roots[0]: per_exp,
            "max_abs_px": max(v["abs_px"] for v in per_exp.values()),
        }
    return result


if __name__ == "__main__":
    main(float(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4])
