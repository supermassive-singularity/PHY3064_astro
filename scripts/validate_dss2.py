"""Validation with an independent dataset: the DSS2 blue (POSS-II J) plate.

A different telescope (Palomar Oschin Schmidt), detector (photographic
emulsion), epoch and band. The same pipeline is run on it:
``prepare_image(photographic=True)``, then ``fit_isophotes``. The outer-disc
PA and ellipticity are compared with the S30 Pro values.

Only isophote *shapes* are compared. Photographic density is a non-linear
(but monotonic) function of intensity. A monotonic mapping preserves the
contours, so ellipse geometry is valid, but scale lengths, surface
brightness and B/D are not. The saturated bulge plateau is masked.

    .venv/bin/python -I scripts/validate_dss2.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from m31_photometry import config  # noqa: E402
from vv.framework import INFO, PASS, WARN, Registry, write_report, z_score, z_status  # noqa: E402

L = "validation"
_CTX: dict = {}


def dss_prepared():
    from m31_photometry.prepare import PreparedImage, prepare_image

    out = config.OUTPUT_DIR / "M31_dss2b_G_prepared.fits"
    if out.exists():
        return PreparedImage.load(out)
    from astropy.io import fits
    d = fits.getdata(config.load_paths()["M31_dss2b"]["path"])
    # The saturated bulge plateau sits at about 27-30k density units; mask everything
    # above the 99.9th percentile (2.7e4).
    sat = float(np.nanpercentile(d, 99.9))
    p = prepare_image("M31_dss2b", photographic=True, saturation_level=sat)
    p.save(out)
    return PreparedImage.load(out)


def check(cid):
    def deco(fn):
        fn.check_id, fn.kind = cid, L
        return fn
    return deco


@check("L-20")
def l20_dss2_geometry(reg):
    from astropy.table import Table
    from m31_photometry.isophotes import fit_isophotes, summarise_isophotes

    s30 = json.loads((config.OUTPUT_DIR / "geometry_M31_1" / "summary.json").read_text())["isophotes"]
    p = dss_prepared()
    tdir = config.OUTPUT_DIR / "geometry_M31_dss2b"
    tdir.mkdir(parents=True, exist_ok=True)
    tab_path = tdir / "isophotes.ecsv"
    if tab_path.exists():
        t = Table.read(tab_path)
    else:
        t, _ = fit_isophotes(p, sma0_arcmin=40.0, pa0_sky=s30["pa_deg"], eps0=0.6)
        t.write(tab_path, overwrite=True)
    d = summarise_isophotes(t)
    (tdir / "summary.json").write_text(json.dumps({"isophotes": d, "prep_meta_astrometry": p.meta.get("astrometry")},
                                                   indent=2, default=str))
    zpa = z_score(d["pa_deg"], s30["pa_deg"], d["pa_scatter_deg"], s30["pa_scatter_deg"])
    zeps = z_score(d["eps"], s30["eps"], d["eps_scatter"], s30["eps_scatter"])
    refs = ["reid1991", "jedrzejewski1987"]
    reg.add("L-20a", L, "outer-disc PA (30-75'): DSS2 blue vs S30 Pro [deg]", z_status(zpa),
            value=round(d["pa_deg"], 2), expected=round(s30["pa_deg"], 2),
            tolerance={"z": round(zpa, 2), "n_dss_isophotes": d["n_isophotes"]}, refs=refs,
            notes="Independent telescope, emulsion, epoch and band. Isophote shapes are invariant under the "
                  "monotonic photographic response.")
    reg.add("L-20b", L, "outer-disc ellipticity (30-75'): DSS2 blue vs S30 Pro", z_status(zeps),
            value=round(d["eps"], 4), expected=round(s30["eps"], 4), tolerance={"z": round(zeps, 2)}, refs=refs)
    zb = z_score(d["eps"], 0.73, d["eps_scatter"])
    reg.add("L-20c", L, "outer-disc ellipticity, DSS2 blue vs Barmby et al. 3.6 um", z_status(zb),
            value=round(d["eps"], 4), expected=0.73, tolerance={"z": round(zb, 2)},
            refs=["barmby2006", "reid1991"],
            notes="Blue light is more affected by dust and young stars than 3.6 um, yet the outer-disc "
                  "shape should agree.")
    a = p.meta.get("astrometry", {})
    reg.add("L-20d", L, "DSS2 WCS vs Gaia DR3 (median offset, px)", PASS if a.get("median_dr_px", 9) <= 1.0 else WARN,
            value=a.get("median_dr_px"), expected="<= 1 px", refs=["vallenari2023"],
            notes="Checks that the DSS2 cutout's TAN WCS is good enough for a geometry comparison.")
    reg.add("L-20e", L, "not compared on DSS2: scale lengths, surface brightness, B/D", INFO,
            value="excluded by design", refs=["reid1991"],
            notes="Photographic density is not linear in intensity.")


CHECKS = [l20_dss2_geometry]


def build_registry(fast: bool = False, select=None) -> Registry:
    """Run all checks, or only those whose check_id is in ``select``."""
    reg = Registry("Validation II: independent dataset (DSS2 blue)")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fn in CHECKS:
            if select is not None and fn.check_id not in select:
                continue
            reg.run(fn)
    return reg


if __name__ == "__main__":
    r = build_registry()
    print(write_report([r], config.OUTPUT_DIR / "vv" / "validate_dss2"))
    sys.exit(1 if r.n_fail else 0)
