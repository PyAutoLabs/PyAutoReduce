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
        # Approximate; not yet checked against the instrument handbook.
        # Measured: drizzled to 0.05", route A gives 0.093" on slacs0946 and
        # slacs0252 (reduce_hst_f814w, 2026-12). slacs1430's earlier 0.129" came
        # from a galaxy-contaminated star list (0.1015" after PyAutoReduce#108).
        # 0.11" puts the 30% guard at 0.143".
        expected_psf_fwhm_arcsec=0.11,
        # The STScI library PSF is the HST mosaic PSF default (PyAutoReduce#117).
        default_psf_backend="stdpsf",
    )
)
