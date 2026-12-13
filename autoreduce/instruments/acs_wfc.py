"""
ACS/WFC — adapter #1 (design doc phase 1).

Values follow the design doc's deviation table: CTE-corrected ``_flc``
exposures, cps output units, IVM weights, north-up final grid.
"""

from .adapter import InstrumentAdapter, register

ACS_WFC = register(
    InstrumentAdapter(
        key="acs_wfc",
        mast_instrument_name="ACS/WFC",
        native_scale=0.05,
        calibrated_suffix="FLC",
        reference_env_key="jref",
        crds_reference_subpath="references/hst/acs",
        supports_cte_correction=True,
        default_drizzle_kwargs={
            "skymethod": "globalmin+match",
            "final_wht_type": "IVM",
            "final_units": "cps",
            "final_rot": 0.0,
        },
        saturation_dn=80_000.0,
        # MDRIZTAB acs/37g1550cj_mdz.fits (issue #65). 336 = 16 + 64 + 256:
        # hot, warm and saturated pixels are treated as usable once several
        # exposures overlap, because the dark subtraction has already
        # corrected them; rejecting them instead removes pixels that are
        # partly column-organised on an aged CCD (trap columns, CTE trails),
        # reducing IVM weight along those columns and striping the noise map.
        dq_bits_rows=((1, 65535, 65535), (2, 336, 336)),
        # F814W core FWHM ~0.09-0.10" (ACS Instrument Handbook, PSF
        # chapter); drizzled to 0.05" route A measured 0.093" and 0.093" on
        # slacs0946 and slacs0252, 0.129" on the defocused slacs1430 field
        # (reduce_hst_f814w, 2026-12). 0.11" puts the 30% guard at 0.143".
        expected_psf_fwhm_arcsec=0.11,
    )
)
