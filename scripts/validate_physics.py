"""Validation: are we solving the right equations for M31? (Oberkampf & Roy 2010)

The S30 Pro results (outputs/geometry_M31_1/) are compared with:
* published optical / near-IR photometry of M31 and HI kinematics,
* physical expectations (disc thickness, colour gradients, the Freeman law,
  the 10 kpc ring),
* the photometric calibration (Gaia DR3 XP synthetic photometry) and its
  assumptions (linearity, flat field, colour term),
* the noise model and the sky model against the real sky.

    .venv/bin/python -I scripts/validate_physics.py
"""

from __future__ import annotations

import copy
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from astropy.table import Table  # noqa: E402

from m31_photometry import config, sectors  # noqa: E402
from m31_photometry import photometry as ph  # noqa: E402
from m31_photometry.binning import BlockEvaluator, bin_prepared, galaxy_region  # noqa: E402
from m31_photometry.geometry import elliptical_radius, inclination_from_axis_ratio  # noqa: E402
from m31_photometry.models import bulge_disc, make_spec, total_fluxes  # noqa: E402
from vv.framework import FAIL, INFO, PASS, WARN, Registry, write_report, z_score, z_status  # noqa: E402

L = "validation"
K = config.KPC_PER_ARCMIN
SIG_DIST = 25.0 / 785.0  # fractional distance uncertainty (McConnachie et al. 2005)
_CTX: dict = {}


def ctx():
    if not _CTX:
        from m31_photometry.catalogs import get_star_catalog
        from m31_photometry.prepare import PreparedImage

        gdir = config.OUTPUT_DIR / "geometry_M31_1"
        p = PreparedImage.load(config.OUTPUT_DIR / "M31_1_G_prepared.fits")
        stem = config.load_paths()["M31_1"]["path"].stem
        _CTX.update(prep=p, stem=stem, gdir=gdir,
                    s=json.loads((gdir / "summary.json").read_text()),
                    iso=Table.read(gdir / "isophotes.ecsv"),
                    deep=get_star_catalog(p.wcs, p.data.shape, stem))
    return _CTX


def check(cid):
    def deco(fn):
        fn.check_id, fn.kind = cid, L
        return fn
    return deco


def estimates(s):
    """(label, value, error) per estimator for PA, q and h_kpc."""
    out = {"pa": [], "q": [], "h_kpc": []}
    iso = s["isophotes"]
    out["pa"].append(("isophotes", iso["pa_deg"], iso["pa_scatter_deg"]))
    out["q"].append(("isophotes", iso["q"], iso["eps_scatter"]))
    for lab, key in (("octant fwd-model", "sectors"), ("2D LSQ", "inversion_lsq"),
                     ("2D joint-sky", "inversion_joint")):
        if key not in s:
            continue
        prm, err = s[key]["params"], s[key]["errors"]
        out["pa"].append((lab, prm["pa"], err["pa"]))
        out["q"].append((lab, prm["q"], err["q"]))
        out["h_kpc"].append((lab, prm["h"] * K, err["h"] * K))
    mc = s["inversion_mcmc"]["params"]
    sym = lambda d: 0.5 * (d["plus"] + d["minus"])  # noqa: E731
    out["pa"].append(("2D emcee", mc["pa"]["median"], sym(mc["pa"])))
    out["q"].append(("2D emcee", mc["q"]["median"], sym(mc["q"])))
    out["h_kpc"].append(("2D emcee", mc["h"]["median"] * K, sym(mc["h"]) * K))
    return out


def spread(rows):
    return float(np.std([r[1] for r in rows], ddof=1)) if len(rows) > 1 else 0.0


# --------------------------------------------------------------------------- geometry
@check("L-01")
def l01_pa(reg):
    s = ctx()["s"]
    rows = estimates(s)["pa"]
    sys_ = spread(rows)
    lit, lit_sig = 36.5, 1.5  # 38 (optical: de Vaucouleurs 1958; WK87; Barmby 2006) and 35 (HI: Chemin 2009)
    for i, (lab, v, e) in enumerate(rows):
        z = z_score(v, lit, e, lit_sig, sys_)
        reg.add(f"L-01{'abcdefg'[i]}", L, f"disc PA, {lab} [deg]", z_status(z), value=v,
                expected=f"{lit} +/- {lit_sig}", tolerance={"z": round(z, 2), "sigma_sys": round(sys_, 2)},
                refs=["devaucouleurs1958", "walterbos1987", "barmby2006", "chemin2009"],
                notes="Literature range 35 deg (HI kinematics) to 38 deg (optical/IR isophotes), "
                      "taken as 36.5 +/- 1.5. sigma_sys is the spread between our estimators.")


@check("L-02")
def l02_eps(reg):
    iso = ctx()["s"]["isophotes"]
    z = z_score(iso["eps"], 0.73, iso["eps_scatter"])
    reg.add("L-02", L, "outer-disc isophote ellipticity vs Barmby et al. (IRAC 3.6 um, a > 0.88 deg)",
            z_status(z), value=iso["eps"], expected=0.73, tolerance={"z": round(z, 2)},
            refs=["barmby2006", "jedrzejewski1987"],
            notes="Same algorithm (Jedrzejewski ellipse fitting) in a nearly dust-free band. "
                  "sigma = scatter of our disc isophotes; Barmby quote no uncertainty.")


def chemin_rings():
    """Chemin et al. (2009) Table 5 (appendix): Radius ('), Radius (kpc), PA, ePA, PA adopted,
    i, ei, i adopted, v_rot, e_v_rot, Sigma_HI. The 'adopted' columns are used."""
    t = (ROOT / "docs/literature/0909.3846/0909.3846.md").read_text(errors="replace")
    rows = []
    for line in t.splitlines():
        parts = [x.strip().rstrip("\\").strip() for x in line.split("&")]
        if len(parts) >= 8:
            try:
                r_am, r_kpc = float(parts[0]), float(parts[1])
                pa_s, i_s = float(parts[4]), float(parts[7])
            except ValueError:
                continue
            if 0 < r_am < 200 and 0 < pa_s < 90 and 30 < i_s < 90:
                rows.append((r_am, r_kpc, pa_s, i_s))
    return np.array(rows)


@check("L-03")
def l03_inclination(reg):
    c = ctx()
    s = c["s"]
    rows = estimates(s)["q"]
    for i, (lab, q, e) in enumerate(rows):
        i_thin, i_thick = float(inclination_from_axis_ratio(q)), float(inclination_from_axis_ratio(q, 0.2))
        inside = i_thin - 1.0 <= 77.25 <= i_thick + 1.0
        reg.add(f"L-03{'abcdefg'[i]}", L, f"literature i = 77-77.5 deg within the thin -> q0 = 0.2 bracket ({lab})",
                PASS if inside else FAIL, value=[round(i_thin, 2), round(i_thick, 2)], expected=77.25,
                tolerance="bracket +/- 1 deg", refs=["hubble1926", "chemin2009", "tamm2012"])
    # implied intrinsic thickness q0 (Hubble 1926) for i = 77 deg vs SDSS spirals
    q_med = float(np.median([r[1] for r in rows]))
    cos2 = np.cos(np.deg2rad(77.0)) ** 2
    q0 = float(np.sqrt(max(q_med**2 - cos2, 0) / (1 - cos2)))
    z = z_score(q0, 0.21, 0.108)
    reg.add("L-03q0", L, "intrinsic thickness q0 implied by our q and i = 77 deg vs spiral population",
            z_status(z), value=round(q0, 3), expected="0.21 (dispersion 0.108)", tolerance={"z": round(z, 2)},
            refs=["rodriguez2013", "hubble1926"],
            notes=f"Median q of the estimators = {q_med:.3f}. Rodriguez & Padilla (2013): "
                  "<gamma> = 0.21 +/- 0.008, dispersion 0.108 for SDSS spirals.")


@check("L-04")
def l04_hi_rings(reg):
    """Photometric isophote geometry vs HI kinematic tilted rings, ring by ring."""
    t = ctx()["iso"]
    hi = chemin_rings()
    ok = (t["stop_code"] == 0) & (t["sma_arcmin"] >= max(25.0, hi[:, 0].min())) & \
         (t["sma_arcmin"] <= min(90.0, hi[:, 0].max()))
    a = np.asarray(t["sma_arcmin"][ok])
    pa_hi = np.interp(a, hi[:, 0], hi[:, 2])
    i_hi = np.interp(a, hi[:, 0], hi[:, 3])
    d_pa = np.asarray(t["pa_sky_deg"][ok]) - pa_hi
    d_thin = np.asarray(t["incl_thin_deg"][ok]) - i_hi
    d_thick = np.asarray(t["incl_q0_0.2_deg"][ok]) - i_hi
    for cid, lab, d in (("L-04a", "PA(isophote) - PA(HI)", d_pa),
                        ("L-04b", "i_thin(isophote) - i(HI)", d_thin),
                        ("L-04c", "i_q0=0.2(isophote) - i(HI)", d_thick)):
        med, sd = float(np.median(d)), float(np.std(d))
        z = abs(med) / sd if sd > 0 else np.inf
        reg.add(cid, L, f"{lab}, median over {len(a)} radii 25-90' [deg]", z_status(z),
                value=round(med, 2), expected=0.0, tolerance={"z": round(z, 2), "scatter": round(sd, 2)},
                refs=["chemin2009", "jedrzejewski1987"],
                notes="HI tilted-ring values (Chemin et al. 2009 Table 5, 'adopted' PA and i) interpolated to our "
                      "isophote semi-major axes. Kinematic inclinations do not depend on disc "
                      "thickness, so they test the thin- vs thick-disc conversion. sigma = scatter of "
                      "the differences (spiral arms and warp).")
    # outer warp trend: both tracers become more inclined outward
    sel = a >= 45
    if sel.sum() >= 4:
        s_opt = np.polyfit(a[sel], np.asarray(t["incl_thin_deg"][ok])[sel], 1)[0]
        s_hi = np.polyfit(a[sel], i_hi[sel], 1)[0]
        reg.add("L-04d", L, "outer trend di/da beyond 45' (optical vs HI) [deg/arcmin]",
                PASS if np.sign(s_opt) == np.sign(s_hi) else WARN,
                value=round(float(s_opt), 4), expected=f"same sign as HI ({s_hi:+.4f})",
                refs=["chemin2009"],
                notes="Between 45' and 90' the HI inclination (Table 5) declines slightly; Chemin et al.'s "
                      "'outer regions appear more inclined' refers to larger radii. The optical rise here "
                      "can come from the fading, rounder bulge, so the sign disagreement is a WARN, not a "
                      "failure of the geometry (L-04a-c compare the values directly).")


# --------------------------------------------------------------------------- structure
def channel_fit(ch: str):
    from fit_geometry import initial_guess

    c = ctx()
    p = c["prep"]
    q = copy.copy(p)
    q.data = p.channels[ch]
    ratio = p.meta["sky"]["per_channel"][ch]["rms"] / p.meta["noise"]["sky_rms_adu"]
    q.error = p.error * ratio
    bi = bin_prepared(q, 8)
    return sectors.fit_sector_model(bi, make_spec(initial_guess(bi)[0]), 8)


@check("L-05")
def l05_scale_length(reg):
    c = ctx()
    rows = estimates(c["s"])["h_kpc"]
    sys_ = spread(rows)
    lit, lit_sig = 6.2, 0.3  # V-band: 6.5 kpc (Kent, via Courteau 2011); R-band 5.9 kpc (WK88, via Barmby 2006)
    for i, (lab, v, e) in enumerate(rows):
        z = z_score(v, lit, e, lit_sig, sys_, SIG_DIST * v)
        reg.add(f"L-05{'abcdefg'[i]}", L, f"disc scale length (G ~ V), {lab} [kpc]", z_status(z), value=round(v, 3),
                expected=f"{lit} +/- {lit_sig}", tolerance={"z": round(z, 2)},
                refs=["courteau2011", "barmby2006", "mcconnachie2005"],
                notes="Expected between the R-band (5.9) and V-band (6.5) values. The distance uncertainty "
                      "(+/-25 kpc) is included.")
    fits = {ch: channel_fit(ch) for ch in ("B", "G", "R")}
    h = {ch: fits[ch]["params"]["h"] * K for ch in fits}
    he = {ch: fits[ch]["errors"]["h"] * K for ch in fits}
    _CTX["channel_fits"] = fits
    ordered = h["B"] > h["G"] > h["R"]
    reg.add("L-05col", L, "chromatic ordering of the disc scale length h_B > h_G > h_R (octant fits per channel)",
            PASS if ordered else FAIL, value={k: round(v, 3) for k, v in h.items()},
            expected="h_B > h_G > h_R", tolerance={k: round(v, 3) for k, v in he.items()},
            refs=["dejong1996", "macarthur2003"],
            notes="MacArthur et al. (2003): 'Disk scale lengths decrease at longer wavelengths'. "
                  "The cause is stellar population and dust gradients (de Jong 1996).")


@check("L-06")
def l06_bulge(reg):
    s = ctx()["s"]
    vals = {"octant": s["sectors"]["params"], "2D LSQ": s["inversion_lsq"]["params"]}
    re_k = {k: v["re"] * K for k, v in vals.items()}
    n = {k: v["n"] for k, v in vals.items()}
    lit_re = {"Courteau+11": (1.0, 0.2), "Barmby+06": (1.70, 0.07), "Seigar+08": (8.45 * K, 0.43 * K)}
    lit_n = {"Courteau+11": (2.2, 0.3), "Seigar+08": (1.71, 0.11), "Chemin+09": (1.1, 0.1)}
    for cid, name, ours, lit in (("L-06a", "bulge R_e [kpc]", re_k, lit_re), ("L-06b", "bulge Sersic n", n, lit_n)):
        lo = min(v - 2 * e for v, e in lit.values())
        hi = max(v + 2 * e for v, e in lit.values())
        inside = all(lo <= v <= hi for v in ours.values())
        zs = {f"{o} vs {l}": round(z_score(ov, lv, le), 1) for o, ov in ours.items() for l, (lv, le) in lit.items()}
        reg.add(cid, L, f"{name} within the published range (incl. 2 sigma)", PASS if inside else WARN,
                value={k: round(v, 3) for k, v in ours.items()}, expected=f"[{lo:.2f}, {hi:.2f}]",
                tolerance=zs, refs=["courteau2011", "barmby2006", "seigar2008", "chemin2009"],
                notes="Published bulge parameters disagree with each other by more than their quoted errors "
                      "(band, dust and decomposition method), so the test is against the range.")
    bd = {k: s[key]["derived"]["B/D"] for k, key in (("octant", "sectors"), ("2D LSQ", "inversion_lsq"))}
    lower = all(v < 0.43 for v in bd.values())
    reg.add("L-06c", L, "B/D in V lower than the near-IR values (0.43 Courteau; 0.78 Barmby)",
            PASS if lower else WARN, value={k: round(v, 3) for k, v in bd.items()}, expected="< 0.43",
            refs=["courteau2011", "barmby2006"],
            notes="The bulge is redder than the disc, so its share of the light is smaller in V than at 3.6 um.")


@check("L-07")
def l07_ring(reg):
    t = ctx()["iso"]
    ok = (t["stop_code"] == 0) & (t["sma_arcmin"] >= 20) & (t["sma_arcmin"] <= 85) & (t["intens"] > 0)
    a, I = np.asarray(t["sma_arcmin"][ok]), np.asarray(t["intens"][ok])
    coef = np.polyfit(a, np.log(I), 1)  # exponential disc baseline
    excess = I / np.exp(np.polyval(coef, a)) - 1.0
    win = (a >= 25) & (a <= 70)
    a_pk = float(a[win][np.argmax(excess[win])])
    r_pk = a_pk * K  # for a thin disc the semi-major axis is the deprojected radius
    z = z_score(r_pk, 10.0, 1.0, SIG_DIST * r_pk, 0.5 * np.median(np.diff(a)) * K)
    reg.add("L-07", L, "radius of the strongest excess over the exponential disc vs the '10 kpc ring' [kpc]",
            z_status(z), value=round(r_pk, 2), expected="10 +/- 1 (ring width)", tolerance={"z": round(z, 2)},
            refs=["habing1984", "gordon2006", "barmby2006", "mcconnachie2005"],
            notes=f"Peak excess {excess[win].max():+.2f} at a = {a_pk:.1f}'. This also checks the distance "
                  "scale (785 kpc) and that the isophote a equals the deprojected radius.")


@check("L-08")
def l08_near_side(reg):
    ns = ctx()["s"]["near_side"]
    reg.add("L-08", L, "near side from dust (darker and redder half)",
            PASS if ns["near_side_estimate"] == "NW" else FAIL,
            value={"darker": ns["darker_side"], "redder": ns.get("redder_side")}, expected="NW",
            refs=["chemin2009", "hubble1943"],
            notes="Chemin et al. (2009) describe the 'north-western front side'. Dust lanes are seen in "
                  "silhouette against the bulge on the near side (Hubble 1943). NW/SE 16th-percentile "
                  f"data/model: {ns['NW']['p16_data_over_model']:.3f}/{ns['SE']['p16_data_over_model']:.3f}.")


# --------------------------------------------------------------------------- photometry
def calibration():
    if "cal" not in _CTX:
        c = ctx()
        _CTX["cal"] = ph.calibrate(c["prep"], c["stem"], galaxy_region(c["prep"]), neighbours=c["deep"])
        _CTX["ext"] = ph.foreground_extinction()
    return _CTX["cal"], _CTX["ext"]


@check("L-09")
def l09_calibration(reg):
    cal, ext = calibration()
    t = cal["_table"]
    p = ctx()["prep"]
    ny, nx = p.data.shape
    for ch, band in (("G", "V"), ("B", "B")):
        cc = cal[ch]
        f = t[f"flux_{ch}_ap"] * t[f"apcorr_{ch}"]  # position-dependent (Stetson 1990)
        g = f > 0
        bv = np.asarray((t["B"] - t["V"])[g])
        res = np.asarray(t[band][g]) - (-2.5 * np.log10(np.asarray(f[g])) + cc["zp"] + cc["k"] * bv)
        clip = np.abs(res - np.median(res)) < 3 * np.std(res)
        res, bv = res[clip], bv[clip]
        mag = np.asarray(t[band][g])[clip]
        rr = np.hypot(np.asarray(t["x"][g])[clip] - nx / 2, np.asarray(t["y"][g])[clip] - ny / 2) / (ny / 2)

        def slope_sig(x, y, deg=1):
            A = np.vander(x, deg + 1)
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            s2 = np.sum((y - A @ coef) ** 2) / (len(y) - deg - 1)
            cov = np.linalg.inv(A.T @ A) * s2
            return coef[0], np.sqrt(cov[0, 0])

        c2, c2e = slope_sig(bv, res, 2)
        sm, sme = slope_sig(mag, res, 1)
        srad, srade = slope_sig(rr, res, 1)
        _CTX[f"radial_slope_{ch}"] = (float(srad), float(srade))
        # the same test with a single global aperture correction, for comparison
        fg = t[f"flux_{ch}_ap"] * cc["apcorr_global"]
        gg = np.asarray(fg > 0)
        resg = np.asarray(t[band])[gg] - (-2.5 * np.log10(np.asarray(fg)[gg]) + cc["zp"]
                                          + cc["k"] * np.asarray((t["B"] - t["V"]))[gg])
        rrg = np.hypot(np.asarray(t["x"])[gg] - nx / 2, np.asarray(t["y"])[gg] - ny / 2) / (ny / 2)
        clipg = np.abs(resg - np.median(resg)) < 3 * np.std(resg)
        sg, sge = slope_sig(rrg[clipg], resg[clipg], 1)
        _CTX[f"radial_slope_global_{ch}"] = (float(sg), float(sge))
        reg.add(f"L-09{ch}1", L, f"{band}: zero-point fit residual RMS vs Gaia XP synthetic-photometry floor",
                PASS if cc["rms"] < 0.15 else WARN, value=round(cc["rms"], 4),
                expected=f"> {0.015 if band == 'V' else 0.020} (reference floor), < 0.15",
                tolerance={"n_stars": cc["n_used"], "zp": round(cc["zp"], 4), "zp_err": round(cc["zp_err"], 4),
                           "k": round(cc["k"], 3)},
                refs=["montegriffo2023", "landolt1992", "photutils"],
                notes="Montegriffo et al. (2023): scatter <= 15 mmag (V), <= 20 mmag (B) for G < 16.5. Our "
                      "scatter is therefore dominated by the Seestar photometry, not the reference.")
        for sub, lab, v, e, ref in (("2", "quadratic colour term (is a linear k enough?)", c2, c2e, "landolt1992"),
                                    ("3", "residual vs magnitude (linearity / background bias)", sm, sme, "janesick2007"),
                                    ("4", "residual vs radius in the frame (position-dependent aperture correction)",
                                     srad, srade, "stetson1990")):
            z = abs(v) / e
            note = ("A significant trend would invalidate the assumption behind the zero point "
                    "(linear transformation, linear detector, uniform response).")
            if sub == "3":
                note += (" FIXED: before masking other sources in the background annulus the trend was "
                         "-0.0168 +/- 0.0040 (V, 4.2 sigma; FAIL in the full run at 3.0 sigma), and was suspected "
                         "to be detector non-linearity. Diagnosis: the trend is the same against Gaia G as "
                         "against XP synthetic V (the catalogues agree to +0.0006 mag/mag), so it is in our "
                         "photometry. It vanishes with no local background, is independent of annulus "
                         "size, and the annulus excess (~1.1 ADU/px beyond the 25 px isolation radius, "
                         "independent of star flux) came from unmasked neighbours. No evidence for "
                         "detector non-linearity remains.")
            if sub == "4":
                sg, sge = _CTX[f"radial_slope_global_{ch}"]
                am = cc["apcorr_map"]
                sf = ctx()["prep"].meta.get("star_flat", {})
                note += (f" Measured on the star-flat-corrected image (flat applied: {sf.get('applied')}, "
                         f"degree {sf.get('degree')}). Before any correction the slope was +0.0895 +/- 0.0259 "
                         "(z = 3.45, FAIL; first misreported as radial vignetting). Diagnosis: not aperture "
                         "corrections (the CV-selected growth-curve map is constant, degree "
                         f"{am.get('degree')}), not a magnitude trend, grey, and best described as a "
                         "vertical gradient (L-09f/L-09g/L-09n). In-sample by construction; the held-out "
                         "evidence is L-09f.")
            reg.add(f"L-09{ch}{sub}", L, f"{band}: {lab}", z_status(z), value=f"{v:+.4f} +/- {e:.4f}",
                    expected=0.0, tolerance={"z": round(z, 2)}, refs=[ref, "montegriffo2023"], notes=note)
    reg.add("L-09x", L, "Galactic foreground extinction toward M31 (SF11, off-galaxy ring)", INFO,
            value={"A_V": ext["A_V"], "A_B": ext["A_B"], "ring_scatter": ext.get("A_V_scatter")},
            expected="foreground only", refs=["schlafly2011", "schlegel1998"],
            notes=f"At the nucleus the map gives A_V = {ext.get('A_V_at_nucleus_incl_M31_dust')}, which "
                  "includes M31's own dust emission. That is why the foreground is taken from a ring at 2 deg.")


def b_channel_isophotes():
    """Forced photometry of the B channel on the G-band isophote ellipses (cached)."""
    if "iso_b" in _CTX:
        return _CTX["iso_b"]
    from photutils.isophote import Ellipse, EllipseGeometry

    c = ctx()
    p, t = c["prep"], c["iso"]
    img = np.ma.masked_array(p.channels["B"], mask=p.mask)
    x0, y0 = p.center_xy
    out = []
    for row in t:
        sma = float(row["sma_px"])
        if sma < 3:
            out.append(np.nan)
            continue
        g = EllipseGeometry(x0, y0, sma, float(row["eps"]), np.deg2rad(float(row["pa_pix_deg"])))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            iso = Ellipse(img, g).fit_isophote(sma, noniterate=True, sclip=3.0, n_clip=3)
        out.append(float(iso.intens))
    _CTX["iso_b"] = np.array(out)
    return _CTX["iso_b"]


def _star_flat_map(p):
    """F used in preparation (1 if none was applied)."""
    from m31_photometry import flatfield as ff

    info = p.meta.get("star_flat", {})
    if not info.get("applied"):
        return None, info
    return ff.flat_field(info, p.data.shape, p.center_xy, None if info.get("grey") else p.channel), info


@check("L-09f")
def l09f_star_flat(reg):
    """Held-out evidence that the star flat is needed, and that it is grey."""
    p = ctx()["prep"]
    _, info = _star_flat_map(p)
    if not info:
        reg.add("L-09f", L, "star flat: no record in prepared metadata", WARN, refs=["manfroid1996"])
        return
    rel, se = info["cv_joint_relative"], info["cv_joint_se"]
    deg = info.get("degree")
    gain = 1 - rel[str(deg)] if isinstance(next(iter(rel)), str) else 1 - rel[deg]
    se_d = se[str(deg)] if isinstance(next(iter(se)), str) else se[deg]
    z = gain / se_d if se_d > 0 else np.inf
    reg.add("L-09f", L, "star flat: held-out RMS improvement over no correction (cross-validation)",
            PASS if (deg and z > 3) else (INFO if not deg else WARN),
            value={"degree": deg, "relative held-out RMS": {k: round(v, 4) for k, v in rel.items()},
                   "improvement": round(float(gain), 4)},
            expected="improvement > 3 SE (else no correction is justified)",
            tolerance={"z": round(float(z), 1), "n_stars": info.get("n_stars")},
            refs=["manfroid1996", "regnault2009", "stone1974"],
            notes="Repeated 5-fold cross-validation of the Gaia-star residuals, jointly over V and B. "
                  "Degree 0 (no correction) was a candidate. The SE of repeated CV is optimistic "
                  "(folds overlap), so z is indicative.")
    cons = info.get("consistency", {})
    reg.add("L-09g", L, "star flat is grey: V and B coefficients agree (chi^2 test)",
            PASS if cons.get("p", 0) > 0.01 else WARN,
            value={"coeffs (c_v, c_u) mag": [round(c, 4) for c in info.get("coeffs", [])],
                   **{f"{ch}": [round(c, 4) for c in d["coeffs"]] for ch, d in info["per_channel"].items()}},
            expected="p > 0.01", tolerance=cons, refs=["manfroid1996", "cardelli1989"],
            notes="A grey (wavelength-independent) gradient fits a geometric or transparency cause. "
                  "Interstellar or colour effects would differ between B and V (CCM89). Terms are "
                  "(v, u) = (vertical, horizontal) in normalised frame coordinates.")


@check("L-09r")
def l09r_response_impact(reg):
    """Impact of the applied star flat on the geometry (undo it and refit)."""
    from fit_geometry import initial_guess

    c = ctx()
    p = c["prep"]
    F, info = _star_flat_map(p)
    if F is None:
        reg.add("L-09r", L, "impact of the star flat on the geometry", INFO, value="no star flat applied",
                refs=["manfroid1996"])
        return
    q = copy.copy(p)
    q.data = (p.data * F).astype(np.float32)  # undo the correction
    q.error = (p.error * F).astype(np.float32)
    bi = bin_prepared(q, 8)
    fit = sectors.fit_sector_model(bi, make_spec(initial_guess(bi)[0]), 8)
    base = c["s"]["sectors"]["params"]
    d = {"dPA": base["pa"] - fit["params"]["pa"], "dq": base["q"] - fit["params"]["q"],
         "dh_kpc": (base["h"] - fit["params"]["h"]) * K, "dRe_kpc": (base["re"] - fit["params"]["re"]) * K}
    est = estimates(c["s"])
    budget = {"dPA": spread(est["pa"]), "dq": spread(est["q"]), "dh_kpc": spread(est["h_kpc"]),
              "dRe_kpc": abs(c["s"]["sectors"]["params"]["re"] - c["s"]["inversion_lsq"]["params"]["re"]) * K}
    small = all(abs(d[k]) <= budget[k] for k in budget)
    reg.add("L-09r", L, "impact of the star flat on the octant-fit geometry (corrected - uncorrected)",
            PASS if small else WARN, value={k: round(v, 4) for k, v in d.items()},
            expected="|change| <= systematic budget (spread between estimators)", tolerance=budget,
            refs=["manfroid1996", "regnault2009"],
            notes=f"F range across the frame {info.get('F_range_frame')}, normalised to 1 at the nucleus. "
                  "PASS means the geometry conclusions do not depend on the flat; the flat matters "
                  "more for surface brightness and the NE/SW asymmetry.")


@check("L-09s")
def l09s_sky_flat(reg):
    """What the sky level and sky noise say about the large-scale response."""
    from astropy.stats import sigma_clipped_stats

    c = ctx()
    p = c["prep"]
    F, info = _star_flat_map(p)
    ny, nx = p.data.shape
    yy, xx = np.mgrid[:ny, :nx]
    rr = np.hypot(xx - nx / 2, yy - ny / 2) / (ny / 2)
    vv = np.abs(2 * yy / (ny - 1) - 1)
    raw = p.data * (F if F is not None else 1.0) + p.sky  # G before sky subtraction and star flat
    sky_px = ~p.mask & ~galaxy_region(p)
    ped = p.meta["noise"]["pedestal_adu"]
    lo, hi = sky_px & (vv < 0.4), sky_px & (vv > 0.8)
    s_lo, s_hi = float(np.median(raw[lo])), float(np.median(raw[hi]))
    d_sky = (s_hi - s_lo) / (s_lo - ped)
    dx = np.zeros_like(p.data)
    dx[:, 1:] = (raw[:, 1:] - raw[:, :-1]) / np.sqrt(2)
    n_lo = float(sigma_clipped_stats(dx[lo])[2])
    n_hi = float(sigma_clipped_stats(dx[hi])[2])
    star_ptp = float(info.get("F_range_frame", [1, 1])[1] - info.get("F_range_frame", [1, 1])[0]) if info else 0.0
    reg.add("L-09s", L, "sky level vs frame position (|v| < 0.4 vs |v| > 0.8): relative change", INFO,
            value=round(d_sky, 4), expected=f"a pure response error would give ~{star_ptp / 2:.3f}",
            refs=["janesick2007", "manfroid1996"],
            notes=f"Median raw sky {s_lo:.1f} -> {s_hi:.1f} ADU (pedestal {ped:.0f}). The sky level is flat, "
                  "but stacking software matches frame backgrounds additively, so a multiplicative "
                  "difference between sub-frames is invisible in the sky level and visible only in "
                  "sources. This test therefore cannot reject the star flat. (An earlier version "
                  "called it decisive; that was wrong; see L-09n.)")
    reg.add("L-09n", L, "sky noise vs frame position (|v| > 0.8 vs |v| < 0.4)", INFO,
            value={"noise_centre": round(n_lo, 2), "noise_top_bottom": round(n_hi, 2),
                   "ratio": round(n_hi / n_lo, 3)},
            refs=["janesick2007"],
            notes="Noise rises toward the top and bottom of the frame (not radially), while the level "
                  "stays flat. Those regions are built from fewer or different sub-frames "
                  "(Seestar framing mode T_FM_RO = 79 deg, alt-az field rotation), so sources there "
                  "can carry a different multiplicative scale. This motivates the star flat.")


def _a25(a, i_g, i_b, cal, p):
    good = (i_g > 0) & (i_b > 0)
    mu_v, mu_b, bv = ph.surface_brightness(i_g, i_b, cal, p.pixscale_arcsec)
    sel = good & (a >= 45) & np.isfinite(mu_b)
    coef = np.polyfit(a[sel], mu_b[sel], 1)
    a25 = (25.0 - coef[1]) / coef[0]
    i25 = np.exp(np.interp(a25, a[sel], np.log(i_b[sel]))) if a25 <= a[sel].max() else \
        i_b[sel][-1] * 10 ** (-0.4 * coef[0] * (a25 - a[sel][-1]))
    return float(a25), coef, float(i25), (mu_v, mu_b, bv)


@check("L-10")
def l10_d25(reg):
    c = ctx()
    cal, _ = calibration()
    t, p = c["iso"], c["prep"]
    conv = np.asarray(t["stop_code"]) <= 2
    a, i_g, i_b = isophote_intensities(joint=False)
    a25_sep, _, _, _ = _a25(a[conv], i_g[conv], i_b[conv], cal, p)
    a, i_g, i_b = isophote_intensities(joint=True)
    joint = joint_dsky() is not None
    a25, coef, i25, (mu_v, mu_b, bv) = _a25(a[conv], i_g[conv], i_b[conv], cal, p)
    _CTX["mu_profile"] = (a[conv], mu_v, mu_b, bv)
    # sky systematic: the CV residual sky RMS (G, blank-sky), scaled to B, at mu_B = 25
    sky_cv = p.meta["sky"]["degree_selection"]["cv_rms_by_degree"][str(p.meta["sky"]["degree_selection"]["chosen_degree"])]
    ratio_b = p.meta["sky"]["per_channel"]["B"]["rms"] / p.meta["noise"]["sky_rms_adu"]
    dmu = 1.0857 * sky_cv * ratio_b / i25
    sig_a = float(np.hypot(dmu, cal["B"]["zp_err"]) / coef[0])
    z = z_score(a25, config.M31.major_arcmin / 2, sig_a)
    reg.add("L-10", L, "semi-major axis of the mu_B = 25 mag/arcsec^2 isophote vs RC3 D25/2 [arcmin]"
            + (" (joint sky)" if joint else ""),
            z_status(z), value=round(a25, 1), expected=config.M31.major_arcmin / 2,
            tolerance={"sigma_a": round(sig_a, 1), "z": round(z, 2)},
            refs=["rc3", "chemin2009", "montegriffo2023", "peng2002"],
            notes=f"mu_B(a) fitted linearly over a >= 45' (slope {coef[0]:.4f} mag/arcmin) and extrapolated "
                  "where needed. Isophote intensities are re-referenced to the joint galaxy + sky fit (mean "
                  "of old-minus-joint sky along each ellipse). "
                  f"With the separately fitted sky: {a25_sep:.1f}'. sigma combines the blank-sky "
                  f"cross-validation residual ({sky_cv:.2f} ADU in G, x{ratio_b:.2f} in B) at mu_B = 25 and "
                  "the zero-point error. Chemin et al. (Table 1) quote R25 = 95.3'.")


def _joint_sky_map(fit: dict, shape) -> np.ndarray:
    ny, nx = shape
    gy, gx = np.mgrid[:ny, :nx]
    u, v = 2 * gx / (nx - 1) - 1, 2 * gy / (ny - 1) - 1
    out = np.zeros(shape, np.float32)
    for (i, j), c in zip(fit["sky_terms"], fit["sky_coeffs"]):
        out += np.float32(c) * (u**i * v**j).astype(np.float32)
    return out


def _ellipse_mean(img, x0, y0, sma, eps, pa_deg, n=360):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    th = np.deg2rad(pa_deg)
    b = sma * (1 - eps)
    x = x0 + sma * np.cos(t) * np.cos(th) - b * np.sin(t) * np.sin(th)
    y = y0 + sma * np.cos(t) * np.sin(th) + b * np.sin(t) * np.cos(th)
    ny, nx = img.shape
    ok = (x >= 0) & (x < nx - 1) & (y >= 0) & (y < ny - 1)
    return float(np.mean(img[y[ok].astype(int), x[ok].astype(int)])) if ok.any() else 0.0


def joint_dsky():
    """{ch: old separate sky - joint sky} on the full grid, or None without a joint fit (cached)."""
    if "dsky" not in _CTX:
        from m31_photometry import inversion

        c = ctx()
        p, s = c["prep"], c["s"]
        if "inversion_joint" not in s:
            _CTX["dsky"] = None
        else:
            _CTX["dsky"] = {ch: (inversion.raw_channel(p, ch) - p.channels[ch]) - _joint_sky_map(j, p.data.shape)
                            for ch, j in (("G", s["inversion_joint"]), ("B", s["inversion_joint_B"]))}
    return _CTX["dsky"]


def isophote_intensities(joint: bool = True):
    """(a_arcmin, I_G, I_B) on the G isophotes. With joint=True each intensity is
    re-referenced to the joint galaxy + sky fit by adding the mean of (old sky - joint
    sky) along the isophote ellipse."""
    c = ctx()
    p, t = c["prep"], c["iso"]
    a = np.asarray(t["sma_arcmin"])
    i_g, i_b = np.asarray(t["intens"], float), np.asarray(b_channel_isophotes(), float)
    d = joint_dsky() if joint else None
    if d is not None:
        x0, y0 = p.center_xy
        geo = list(zip(np.asarray(t["sma_px"]), np.asarray(t["eps"]), np.asarray(t["pa_pix_deg"])))
        i_g = i_g + np.array([_ellipse_mean(d["G"], x0, y0, sm, e, ang) for sm, e, ang in geo])
        i_b = i_b + np.array([_ellipse_mean(d["B"], x0, y0, sm, e, ang) for sm, e, ang in geo])
    return a, i_g, i_b


def _totals(prm_g, prm_b, iso_g, iso_b, cal, p, dsky=None):
    """(B_T, V_T, B-V) from model totals and from the isophote curve of growth plus
    an analytic exponential tail. dsky = {ch: old_sky - new_sky} re-references isophote intensities."""
    pix_am2 = (p.pixscale_arcsec / 60.0) ** 2
    flux = {"G": sum(total_fluxes(prm_g)) / pix_am2, "B": sum(total_fluxes(prm_b)) / pix_am2}
    v_mod, bv_mod = ph.colour_and_mags(flux["G"], flux["B"], cal)
    t = ctx()["iso"]
    a_px, eps, pa = np.asarray(t["sma_px"]), np.asarray(t["eps"]), np.asarray(t["pa_pix_deg"])
    area = np.pi * a_px**2 * (1 - eps)
    x0, y0 = p.center_xy
    tot = {}
    for ch, I, prm in (("G", np.array(iso_g, float), prm_g), ("B", np.array(iso_b, float), prm_b)):
        if dsky is not None:
            I = I + np.array([_ellipse_mean(dsky[ch], x0, y0, a, e, ang) for a, e, ang in zip(a_px, eps, pa)])
        ok = np.isfinite(I)
        ann = np.diff(np.concatenate([[0.0], area[ok]]))
        inner = float(np.sum(ann * I[ok]))
        a_last = a_px[ok][-1] * p.pixscale_arcsec / 60.0
        h = prm["h"]
        tail = 2 * np.pi * prm["q"] * h**2 * 10 ** prm["log_i0"] * (1 + a_last / h) * np.exp(-a_last / h)
        tot[ch] = inner + tail / pix_am2
    v_cog, bv_cog = ph.colour_and_mags(tot["G"], tot["B"], cal)
    return {"B_model": float(v_mod + bv_mod), "B_cog": float(v_cog + bv_cog), "V_model": float(v_mod),
            "V_cog": float(v_cog), "BV_model": float(bv_mod), "BV_cog": float(bv_cog)}


@check("L-11")
def l11_total_mag(reg):
    from m31_photometry import inversion

    c = ctx()
    cal, _ = calibration()
    p, s = c["prep"], c["s"]
    iso_g, iso_b = np.asarray(c["iso"]["intens"]), b_channel_isophotes()
    # reference: separate sky (fitted outside 1.2 R25 and subtracted before the galaxy fit)
    fits = _CTX.get("channel_fits") or {ch: channel_fit(ch) for ch in ("B", "G")}
    sep = _totals(fits["G"]["params"], fits["B"]["params"], iso_g, iso_b, cal, p)
    if "inversion_joint" not in s:
        reg.add("L-11a", L, "total B magnitude: joint-sky fit missing from summary", WARN, refs=["rc3"])
        return
    jg, jb = s["inversion_joint"], s["inversion_joint_B"]
    jt = _totals(jg["params"], jb["params"], iso_g, iso_b, cal, p, joint_dsky())
    b_mean = 0.5 * (jt["B_model"] + jt["B_cog"])
    sig = float(np.hypot(0.5 * abs(jt["B_model"] - jt["B_cog"]), cal["B"]["zp_err"]))
    z = z_score(b_mean, 4.38, sig)
    reg.add("L-11a", L, "total apparent B magnitude, joint galaxy + sky fit (model and curve of growth) vs RC3",
            z_status(z), value={"model": round(jt["B_model"], 3), "curve_of_growth": round(jt["B_cog"], 3)},
            expected=4.38, tolerance={"sigma": round(sig, 3), "z": round(z, 2)},
            refs=["chemin2009", "rc3", "peng2002", "golub1973"],
            notes="B_T = 4.38 from Chemin et al. (2009) Table 1 (from RC3); not extinction corrected. The sky "
                  "polynomial (degree chosen by blank-sky cross-validation, not by this comparison) is fitted "
                  "together with the galaxy; the isophote curve of growth is re-referenced to that sky. "
                  "FIXED: with the sky fitted separately outside 1.2 R25 the values were "
                  f"model {sep['B_model']:.3f} / CoG {sep['B_cog']:.3f} (WARN, z = 2.95). V-32 shows that the "
                  "separate sky absorbs ~5% of the galaxy light and the joint fit recovers it without bias.")
    reg.add("L-11b", L, "total V and (B-V), joint fit (no verified literature value downloaded)", INFO,
            value={"V_T_model": round(jt["V_model"], 3), "V_T_cog": round(jt["V_cog"], 3),
                   "(B-V)_model": round(jt["BV_model"], 3), "(B-V)_cog": round(jt["BV_cog"], 3)},
            refs=["montegriffo2023"])
    _CTX["totals"] = {"separate": sep, "joint": jt}


def _mu0_face_on(prm_g, prm_b, err_b_logi0, cal, ext, p):
    i0 = {"G": 10 ** prm_g["log_i0"], "B": 10 ** prm_b["log_i0"]}
    mu_v, mu_b, bv = ph.surface_brightness(i0["G"], i0["B"], cal, p.pixscale_arcsec)
    q = prm_g["q"]
    fo = float(mu_b - 2.5 * np.log10(q) - ext["A_B"])  # transparent disc (C = 1), Freeman's convention
    opaque = float(mu_b - ext["A_B"])  # C = 0: no inclination correction
    sig = float(np.hypot(cal["B"]["zp_err"], err_b_logi0 * 2.5))
    return fo, opaque, float(mu_b), float(bv), q, sig


@check("L-12")
def l12_freeman(reg):
    cal, ext = calibration()
    c = ctx()
    p, s = c["prep"], c["s"]
    fits = _CTX.get("channel_fits") or {ch: channel_fit(ch) for ch in ("B", "G")}
    sep = _mu0_face_on(fits["G"]["params"], fits["B"]["params"], fits["B"]["errors"]["log_i0"], cal, ext, p)
    if "inversion_joint" in s:
        jg, jb = s["inversion_joint"], s["inversion_joint_B"]
        fo, opaque, mu_b, bv, q, sig = _mu0_face_on(jg["params"], jb["params"], jb["errors"]["log_i0"], cal, ext, p)
        src = "joint galaxy + sky fit (G for q, B for I_0)"
    else:
        fo, opaque, mu_b, bv, q, sig = sep
        src = "octant fits per channel (separate sky)"
    z = z_score(fo, 21.65, 0.30, sig)
    in_bracket = opaque - 2 * 0.30 <= 21.65 <= fo + 2 * 0.30
    reg.add("L-12", L, "face-on disc central surface brightness mu_0,B (extinction + inclination corrected)",
            PASS if z <= 2 else WARN, value={"C=1 (transparent)": round(fo, 2), "C=0 (opaque)": round(opaque, 2)},
            expected="21.65 +/- 0.30 (Freeman 1970)", tolerance={"z (C=1)": round(z, 2),
                                                                  "Freeman within C bracket": bool(in_bracket)},
            refs=["freeman1970", "schlafly2011", "seigar2008", "peng2002"],
            notes=f"Plausibility test, capped at WARN: the Freeman law describes a population "
                  f"(dispersion 0.3 mag), not a prediction for one galaxy. Disc parameters from the {src}: "
                  f"observed mu_0,B = {mu_b:.2f}, (B-V)_0 = {bv:.2f}, q = {q:.3f}. With the separately "
                  f"fitted sky: C=1 {sep[0]:.2f}, C=0 {sep[1]:.2f}. The inclination correction -2.5 C log q "
                  "(Seigar et al. 2008 form) runs from C = 1 (transparent) to C = 0 (opaque). M31's dusty "
                  "disc lies between, and the Freeman value falls inside that bracket.")


# --------------------------------------------------------------------------- noise, sky, WCS
@check("L-13")
def l13_noise(reg):
    from scipy.stats import anderson

    p = ctx()["prep"]
    bi = bin_prepared(p, 8)
    xi, eta = bi.xi, bi.eta
    r = elliptical_radius(xi, eta, config.M31.pa_deg, config.M31.axis_ratio) / (config.M31.major_arcmin / 2)
    sky = bi.good & np.isfinite(bi.data) & (r > 1.2)
    pulls = bi.data[sky] / bi.error[sky]
    chi2 = float(np.mean(pulls**2))
    reg.add("L-13a", L, "real sky blocks: chi2_red of (data / ERR x correlation factor)",
            PASS if abs(chi2 - 1) < 0.1 else (WARN if abs(chi2 - 1) < 0.25 else FAIL),
            value=round(chi2, 3), expected=1.0, tolerance="|chi2 - 1| < 0.1",
            refs=["janesick2007", "hogg2010"],
            notes=f"{sky.sum()} blocks outside 1.2 R25. Excess over 1 measures real sky structure not in "
                  "the noise model (sky residual, faint unmasked sources).")
    rng = np.random.default_rng(13)
    sub = rng.choice(pulls, size=min(2000, pulls.size), replace=False)
    ad = anderson(sub)
    crit5 = float(ad.critical_values[list(ad.significance_level).index(5.0)])
    reg.add("L-13b", L, "Anderson-Darling normality of sky-block pulls (2000 random blocks)",
            PASS if ad.statistic < crit5 else WARN, value=round(float(ad.statistic), 3),
            expected=f"< {crit5:.3f} (5% critical value)", refs=["anderson1954"],
            notes="A rejection means non-Gaussian tails, e.g. faint stars below the mask threshold. "
                  "Fits use a soft-L1 loss to stay robust to these.")


@check("L-14")
def l14_sky_contamination(reg):
    c = ctx()
    p, s = c["prep"], c["s"]
    bi = bin_prepared(p, 8)
    prm = dict(s["inversion_lsq"]["params"])
    prm["sky"] = 0.0
    m = BlockEvaluator(bi)(bulge_disc, prm)
    r = elliptical_radius(bi.xi, bi.eta, config.M31.pa_deg, config.M31.axis_ratio) / (config.M31.major_arcmin / 2)
    sky = bi.good & (r > 1.2)
    med = float(np.median(m[sky]))
    cv = p.meta["sky"]["degree_selection"]["cv_rms_by_degree"][str(p.meta["sky"]["degree_selection"]["chosen_degree"])]
    frac = float(m[sky].sum() / m[bi.good].sum())
    reg.add("L-14", L, "fitted galaxy light inside the sky-fit region vs the sky-model residual [ADU/px]",
            PASS if med < 0.5 * cv else WARN, value=round(med, 3), expected=f"< 0.5 x {cv:.2f} (CV sky RMS)",
            tolerance={"flux_fraction_in_sky_region": round(frac, 4)}, refs=["courteau2011", "akhlaghi2015"],
            notes="If the disc model predicts more light in the sky region than the sky model can "
                  "resolve, the polynomial sky would absorb disc light and bias h low (Akhlaghi & "
                  "Ichikawa 2015). M31's stellar halo (Courteau et al. 2011) is fainter still.")


@check("L-14b")
def l14b_absorbed(reg):
    """How much galaxy light the separately fitted sky absorbs (joint - separate)."""
    if "totals" not in _CTX:
        l11_total_mag(Registry("tmp"))
    t = _CTX["totals"]
    d = {k: round(t["separate"][k] - t["joint"][k], 3) for k in ("B_model", "B_cog", "V_model", "V_cog")}
    reg.add("L-14b", L, "magnitude difference separate-sky minus joint-sky totals (light absorbed by the sky)",
            INFO, value=d, refs=["courteau2011", "akhlaghi2015", "peng2002"],
            notes="A positive value means the separate sky made the galaxy fainter. L-14 tests only light "
                  "inside the sky region; most of the absorbed light comes from the sky polynomial being "
                  "extrapolated under the galaxy.")


@check("L-15")
def l15_wcs(reg):
    a = ctx()["prep"].meta["astrometry"]
    reg.add("L-15", L, "WCS vs Gaia DR3 positions: median offset [px]",
            PASS if a["median_dr_px"] <= 0.5 else FAIL, value=round(a["median_dr_px"], 3), expected="<= 0.5",
            tolerance={"p90": round(a["p90_dr_px"], 3), "n": a["n"]}, refs=["vallenari2023", "shupe2005"])


@check("L-16")
def l16_isophote_stability(reg):
    """Does the isophote solution depend on where the iterative fit starts?"""
    from m31_photometry.isophotes import fit_isophotes, summarise_isophotes

    c = ctx()
    base = c["s"]["isophotes"]
    res = []
    for dpa, eps0 in ((-5.0, 0.5), (5.0, 0.5), (0.0, 0.3)):
        t, _ = fit_isophotes(c["prep"], pa0_sky=c["s"]["moments"]["pa_deg"] + dpa, eps0=eps0)
        sm = summarise_isophotes(t)
        res.append((dpa, eps0, sm["pa_deg"], sm["eps"]))
    pas = np.array([r[2] for r in res] + [base["pa_deg"]])
    epss = np.array([r[3] for r in res] + [base["eps"]])
    ok = np.ptp(pas) <= base["pa_scatter_deg"] and np.ptp(epss) <= base["eps_scatter"]
    reg.add("L-16", L, "isophote disc PA/eps for 4 different starting geometries (range)",
            PASS if ok else WARN, value={"PA_range": round(float(np.ptp(pas)), 2),
                                         "eps_range": round(float(np.ptp(epss)), 4)},
            expected=f"<= isophote scatter (PA {base['pa_scatter_deg']:.2f}, eps {base['eps_scatter']:.3f})",
            refs=["jedrzejewski1987", "barmby2006"],
            notes="Starts: moments PA -5, +5 (eps0 0.5), and eps0 0.3. The iterative ellipse fit on "
                  "a real disc with spiral arms is path dependent. If the spread is below the radial "
                  "scatter, the summary is not limited by the start. Results: "
                  + "; ".join(f"dPA0={r[0]:+.0f},eps0={r[1]}: PA {r[2]:.2f}, eps {r[3]:.3f}" for r in res))


CHECKS = [l01_pa, l02_eps, l03_inclination, l04_hi_rings, l05_scale_length, l06_bulge, l07_ring,
          l08_near_side, l09_calibration, l09f_star_flat, l09s_sky_flat, l09r_response_impact, l10_d25, l11_total_mag, l12_freeman, l13_noise,
          l14_sky_contamination, l14b_absorbed, l15_wcs, l16_isophote_stability]


def build_registry(fast: bool = False, select=None) -> Registry:
    """Run all checks, or only those whose check_id is in ``select``."""
    reg = Registry("Validation I: S30 Pro results vs literature and physical reality")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fn in CHECKS:
            if select is not None and fn.check_id not in select:
                continue
            reg.run(fn)
    return reg


if __name__ == "__main__":
    r = build_registry()
    print(write_report([r], config.OUTPUT_DIR / "vv" / "validate_physics"))
    sys.exit(1 if r.n_fail else 0)
