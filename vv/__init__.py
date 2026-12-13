"""Verification & validation (V&V) of the m31_photometry pipeline.

Definitions follow Oberkampf & Roy (2010):
* verification asks whether the equations are solved correctly;
* validation asks whether they are the right equations for M31.

Scripts (run from the repo root; prerequisites: prepare_m31.py, fit_geometry.py):

    scripts/verify_math.py         V-01..V-30  building blocks: analytic identities and
                                               independent implementations (astropy, scipy)
    scripts/verify_estimators.py   V-21..V-28  estimators by manufactured solutions on the real
                                               WCS/masks/noise, coverage tests, negative controls
    scripts/validate_physics.py    L-01..L-16  S30 Pro results vs literature, HI kinematics,
                                               Gaia-calibrated photometry, noise and sky models
    scripts/validate_dss2.py       L-20        independent dataset (DSS2 blue plate)
    scripts/run_vv.py              all of the above -> outputs/vv/report.md + report.json
    tests/test_verify_math.py      pytest wrapper for verify_math

Modules:
    framework.py    Check/Registry, status rules, report writer
    references.py   citation registry (DOIs checked with Crossref, arXiv IDs with arxiv-lookup)
    synthetic.py    manufactured-solution images; CCM89 extinction; analytic correlated-noise factor
"""
