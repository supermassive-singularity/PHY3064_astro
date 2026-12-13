"""Verification, part 2: the estimators, by the method of manufactured solutions.

The truth is a bulge + disc with the parameters of the real 2D fit,
rendered on the real S30 Pro WCS and masks, with noise drawn from the real
error map and correlated like the real data. Each estimator must recover the
truth to within its reported uncertainty (Roache 2002; Oberkampf & Roy
2010, ch. 6). Negative controls check that the checks can fail.

    .venv/bin/python -I scripts/verify_estimators.py [--fast]
"""

from __future__ import annotations

import argparse
import os
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from m31_photometry import config, inversion, sectors  # noqa: E402
from m31_photometry.binning import bin_prepared  # noqa: E402
from m31_photometry.isophotes import fit_isophotes, summarise_isophotes  # noqa: E402
from m31_photometry.models import make_spec  # noqa: E402
from vv.framework import FAIL, INFO, PASS, WARN, Registry, write_report  # noqa: E402
from vv.synthetic import corr_sigma_for_factor, manufacture  # noqa: E402

V = "verification"
_CTX: dict = {}
MMS_REFS = ["roache2002", "oberkampf2010"]
GEOM = ("pa", "q", "h", "pa_b", "q_b", "re", "n", "log_i0", "log_ie")


def ctx():
    if not _CTX:
        from m31_photometry.prepare import PreparedImage
        p = PreparedImage.load(config.OUTPUT_DIR / "M31_1_G_prepared.fits")
        s = json.loads((config.OUTPUT_DIR / "geometry_M31_1" / "summary.json").read_text())
        truth = dict(s["inversion_lsq"]["params"])
        truth["sky"] = 0.0
        _CTX.update(prep=p, truth=truth, cf=s["block_correlation_factor"],
                    corr_sigma=corr_sigma_for_factor(s["block_correlation_factor"], 8))
    return _CTX


def check(cid):
    def deco(fn):
        fn.check_id, fn.kind = cid, V
        return fn
    return deco


def _init_guess(bi):
    from fit_geometry import initial_guess  # the production starting point

    return initial_guess(bi)[0]


def _pulls(fit: dict, err: dict, truth: dict, keys=GEOM):
    return {k: (fit[k] - truth[k]) / err[k] for k in keys if k in err and err[k] > 0}


# --------------------------------------------------------------------------- isophotes
@check("V-21")
def v21_isophotes(reg, fast=False):
    c = ctx()
    disc = {k: c["truth"][k] for k in ("pa", "q", "h", "log_i0")} | {"sky": 0.0}
    q_true, pa_true = disc["q"], disc["pa"]
    for label, noise in (("noiseless", False), ("noisy", True)):
        if fast and noise:
            continue
        syn, _ = manufacture(c["prep"], disc, noise=noise, seed=21, corr_sigma_px=c["corr_sigma"])
        tab, _ = fit_isophotes(syn, maxsma_arcmin=80.0, pa0_sky=pa_true + 10.0, eps0=0.4)
        s = summarise_isophotes(tab)
        tol_eps, tol_pa = (0.005, 0.3) if not noise else (0.015, 1.0)
        ok = abs(s["eps"] - (1 - q_true)) <= tol_eps and abs(s["pa_deg"] - pa_true) <= tol_pa
        reg.add(f"V-21{'a' if not noise else 'b'}", V,
                f"isophotes on a pure exponential disc ({label}): disc eps, PA",
                PASS if ok else FAIL, value=[s["eps"], s["pa_deg"]], expected=[1 - q_true, pa_true],
                tolerance={"eps": tol_eps, "pa_deg": tol_pa},
                refs=["jedrzejewski1987", "photutils"] + MMS_REFS,
                notes=f"{s['n_isophotes']} disc isophotes (30-75'); start offset +10 deg in PA "
                      f"and eps 0.4 (start used: {tab.meta.get('start_used')}). A thin exponential "
                      "disc has exactly elliptical isophotes with eps = 1 - q. Noisy-case bias in "
                      f"eps: {s['eps'] - (1 - q_true):+.4f}. FIXED after the first full run: photutils "
                      "returned no isophotes when the first one failed, so fit_isophotes now retries "
                      "from alternative starts.")
        if not noise:
            # negative control: a sign error in the angle conversion must be caught
            from m31_photometry.geometry import pixel_angle_to_sky_pa
            sel = (tab["sma_arcmin"] >= 30) & (tab["sma_arcmin"] <= 75)
            x0, y0 = syn.center_xy
            wrong = np.median(pixel_angle_to_sky_pa(syn.wcs, x0, y0, -np.asarray(tab["pa_pix_deg"][sel])))
            caught = abs(((wrong - pa_true + 90) % 180) - 90) > tol_pa
            reg.add("NC-21", V, "negative control: sign-flipped pixel->sky angle is detected by V-21",
                    PASS if caught else FAIL, value=float(wrong), expected=f"!= {pa_true:.2f} +/- {tol_pa}",
                    refs=MMS_REFS)


# --------------------------------------------------------------------------- sector + 2D
def _synthetic_binned(seed, noise=True, b=8):
    c = ctx()
    syn, _ = manufacture(c["prep"], c["truth"], noise=noise, seed=seed, corr_sigma_px=c["corr_sigma"])
    return syn, bin_prepared(syn, b)


@check("V-22")
def v22_sectors(reg, fast=False):
    c = ctx()
    _, bi = _synthetic_binned(22)
    fit = sectors.fit_sector_model(bi, make_spec(_init_guess(bi)), 8)
    pulls = _pulls(fit["params"], fit["errors"], c["truth"])
    worst = max(pulls, key=lambda k: abs(pulls[k]))
    reg.add("V-22", V, "octant forward fit on manufactured bulge+disc: max |pull|",
            PASS if abs(pulls[worst]) <= 3 else FAIL, value={k: round(v, 2) for k, v in pulls.items()},
            expected="all |pull| <= 3", refs=["peng2002", "erwin2015"] + MMS_REFS,
            notes=f"Worst: {worst}. Errors are bin-scatter based, which includes model variation "
                  "across a wedge, so they are conservative. Fit: "
                  + ", ".join(f"{k}={fit['params'][k]:.4g}" for k in ("pa", "q", "h", "re", "n")))


@check("V-23")
def v23_lsq_coverage(reg, fast=False):
    c = ctx()
    fwhm = None  # truth is rendered unconvolved, so the fit must not convolve either
    n_real = 8 if fast else 30
    rows = []
    for i in range(n_real):
        _, bi = _synthetic_binned(1000 + i)
        r = inversion.fit_least_squares(inversion.Problem(bi, make_spec(_init_guess(bi)), fwhm))
        rows.append((_pulls(r["params"], r["errors"], c["truth"]), r["chi2_red"]))
        if i == 0:
            first = r
    keys = list(rows[0][0])
    P = np.array([[row[0][k] for k in keys] for row in rows])
    frac1 = np.mean(np.abs(P) < 1, axis=0)
    mean_pull = P.mean(axis=0)
    chi2 = np.array([row[1] for row in rows])
    p0 = rows[0][0]
    reg.add("V-23a", V, "2D least squares on manufactured image: |pull| per parameter (realisation 0)",
            PASS if max(abs(v) for v in p0.values()) <= 3 else FAIL,
            value={k: round(v, 2) for k, v in p0.items()}, expected="all |pull| <= 3",
            refs=["peng2002", "erwin2015"] + MMS_REFS,
            notes="Fit: " + ", ".join(f"{k}={first['params'][k]:.5g}" for k in ("pa", "q", "h", "re", "n")))
    # Coverage is tested for 9 parameters at once, so the per-parameter band is
    # Bonferroni-corrected to a 5% family-wise error rate (z = 2.77 for 9 tests).
    # The first full run used an uncorrected 2-sigma band, under which a method with
    # correct errors still fails about 35% of the time (1 - 0.954^9). It failed on
    # log_ie (0.50 vs 0.51) while every mean pull was consistent with zero.
    from scipy.stats import norm
    zb = float(norm.isf(0.05 / (2 * len(keys))))
    sd = np.sqrt(0.683 * 0.317 / n_real)
    lo, hi = 0.683 - zb * sd, 0.683 + zb * sd
    ok = np.all((frac1 >= lo) & (frac1 <= hi))
    reg.add("V-23b", V, f"coverage over {n_real} noise realisations: fraction |pull| < 1 per parameter",
            PASS if ok else FAIL, value=dict(zip(keys, np.round(frac1, 2))),
            expected=f"0.683 in [{lo:.2f}, {hi:.2f}] (binomial, Bonferroni 5% family-wise, z={zb:.2f})",
            refs=["hogg2010"] + MMS_REFS,
            notes=f"chi2_red median {np.median(chi2):.3f}. With uncorrected 2-sigma bands "
                  f"[{0.683 - 2 * sd:.2f}, {0.683 + 2 * sd:.2f}] the outside fractions would be: "
                  + (", ".join(f"{k}={f:.2f}" for k, f in zip(keys, frac1) if not 0.683 - 2 * sd <= f <= 0.683 + 2 * sd)
                     or "none"))
    se = 1.0 / np.sqrt(n_real)
    bias_ok = np.all(np.abs(mean_pull) <= zb * se)
    reg.add("V-23d", V, "estimator bias: mean pull per parameter over realisations",
            PASS if bias_ok else FAIL, value=dict(zip(keys, np.round(mean_pull, 2))),
            expected=f"|mean| <= {zb:.2f} / sqrt({n_real}) = {zb * se:.2f}", refs=MMS_REFS,
            notes="A biased estimator would show a mean pull away from zero even when coverage looks fine.")
    reg.close("V-23c", V, "chi2_red of the correct model with the pipeline's error map", float(np.median(chi2)),
              1.0, atol=0.05, refs=["hogg2010"],
              notes="A value of 1 means ERR x correlation factor describes the injected noise.")
    # negative control: halve the errors, so coverage must fail
    frac_half = np.mean(np.abs(2 * P) < 1, axis=0)
    caught = not np.all((frac_half >= lo) & (frac_half <= hi))  # same corrected band
    reg.add("NC-23", V, "negative control: errors deliberately halved make V-23b fail",
            PASS if caught else FAIL, value=dict(zip(keys, np.round(frac_half, 2))),
            expected="outside binomial band", refs=MMS_REFS)
    _CTX["v23_pulls"] = dict(zip(keys, mean_pull))


@check("V-24")
def v24_emcee_likelihood(reg, fast=False):
    """inversion._log_prob reproduces the emcee docs 'fitting a model to data' likelihood."""
    import emcee
    from m31_photometry.inversion import _log_prob
    from m31_photometry.models import ParamSpec

    np.random.seed(123)  # exactly as in the emcee docs tutorial
    m_true, b_true, f_true = -0.9594, 4.294, 0.534
    N = 50
    x = np.sort(10 * np.random.rand(N))
    yerr = 0.1 + 0.5 * np.random.rand(N)
    y = m_true * x + b_true
    y += np.abs(f_true * y) * np.random.randn(N)
    y += yerr * np.random.randn(N)

    class Line:  # duck-types inversion.Problem
        spec = ParamSpec(["m", "b"], np.array([-1.0, 4.0]), np.array([-5.0, 0.0]), np.array([0.5, 10.0]))
        d, e = y, yerr

        @staticmethod
        def model(p):
            return p[0] * x + p[1]

    def docs_ll(theta):  # verbatim from the emcee docs
        m, b, log_f = theta
        model = m * x + b
        sigma2 = yerr**2 + model**2 * np.exp(2 * log_f)
        return -0.5 * np.sum((y - model) ** 2 / sigma2 + np.log(sigma2))

    rng = np.random.default_rng(24)
    th = np.column_stack([rng.uniform(-2, 0, 50), rng.uniform(2, 6, 50), rng.uniform(-3, 0.5, 50)])
    diff = np.array([_log_prob(t, Line) - docs_ll(t) for t in th])
    reg.close("V-24a", V, "_log_prob - emcee-docs log-likelihood is a constant (-N/2 ln 2pi)",
              [float(diff.std()), float(diff.mean())], [0.0, -0.5 * N * np.log(2 * np.pi)], atol=1e-9,
              refs=["foreman2013", "hogg2010"])
    nw, ns = 32, 5000
    p0 = np.array([-1.0, 4.3, -0.6]) + 1e-4 * rng.standard_normal((nw, 3))
    sam = emcee.EnsembleSampler(nw, 3, _log_prob, args=(Line,))
    sam.run_mcmc(p0, ns, progress=False)
    ch = sam.get_chain(discard=1000, thin=15, flat=True)
    q16, q50, q84 = np.percentile(ch, [16, 50, 84], axis=0)
    truth = np.array([m_true, b_true, np.log(f_true)])
    z = np.abs(q50 - truth) / (0.5 * (q84 - q16))
    reg.add("V-24b", V, "emcee docs example reproduced: |median - truth| / sigma for (m, b, ln f)",
            PASS if np.all(z <= 2) else FAIL, value=np.round(z, 2).tolist(), expected="all <= 2",
            refs=["foreman2013", "goodman2010"],
            notes=f"Posterior medians {np.round(q50, 3).tolist()}; the docs quote m ~ -1.00, b ~ 4.53, "
                  "ln f ~ -0.79 for the same seed.")


@check("V-25")
def v25_mcmc(reg, fast=False):
    c = ctx()
    _, bi = _synthetic_binned(25, b=16)
    spec = make_spec(_init_guess(bi))
    prob = inversion.Problem(bi, spec, None)
    ls = inversion.fit_least_squares(prob)
    mc = inversion.run_mcmc_converged(prob, ls["x"], n_walkers=32, max_steps=600 if fast else int(os.environ.get("VV_V25_MAX_STEPS", "100000")),
                                      check_every=100 if fast else 500, tau_factor=50.0,
                                      n_proc=int(os.environ.get("VV_PROCS", "1")),
                                      log=lambda m: None)
    z = {}
    for k in ("pa", "q", "h", "re", "n"):
        s_ = mc["params"][k]
        z[k] = (s_["median"] - c["truth"][k]) / (0.5 * (s_["plus"] + s_["minus"]))
    reg.add("V-25a", V, "emcee posterior on manufactured image (b = 16): (median - truth)/sigma",
            PASS if max(abs(v) for v in z.values()) <= 3 else FAIL,
            value={k: round(v, 2) for k, v in z.items()}, expected="all |z| <= 3",
            refs=["foreman2013", "goodman2010"] + MMS_REFS)
    tau = max(mc["autocorr_steps"].values())
    reg.add("V-25b", V, "chain-length criterion n_steps > 50 tau, with tau stable to 1% (convergence-monitored run)",
            PASS if mc["chain_ok"] and mc["converged"] else WARN,
            value={"n_steps": mc["n_steps"], "max_tau": round(tau, 1), "N/tau": round(mc["n_over_tau_min"], 1),
                   "converged": mc["converged"]},
            expected="N > 50 tau and |d tau|/tau < 1%", refs=["foreman2013", "goodman2010"],
            notes="Stopping rule of the emcee 'monitoring progress' tutorial, with F = 50 (the minimum the "
                  "emcee autocorrelation tutorial considers trustworthy; the monitor example uses 100). "
                  "FIXED: earlier fixed-length runs of 3000 steps reached only N/tau ~ 8.")


@check("V-25c")
def v25c_production_chain(reg, fast=False):
    s = json.loads((config.OUTPUT_DIR / "geometry_M31_1" / "summary.json").read_text())
    mc = s["inversion_mcmc"]
    tau = max(mc["autocorr_steps"].values())
    ok = mc.get("chain_ok") and mc.get("converged", False)
    reg.add("V-25c", V, "production emcee chain (summary.json) meets the convergence criterion",
            PASS if ok else WARN,
            value={"n_steps": mc["n_steps"], "max_tau": round(tau, 1), "N/tau": round(mc["n_steps"] / tau, 1),
                   "converged": mc.get("converged"), "meets_100_tau": mc.get("meets_100_tau"),
                   "independent samples": mc.get("n_independent_samples")},
            expected="N > 50 tau and tau stable to 1%", refs=["foreman2013", "goodman2010"],
            notes="Produced by scripts/run_long_mcmc.py; burn-in 2 max(tau), thinning 0.5 min(tau).")


@check("V-26")
def v26_near_side(reg, fast=False):
    c = ctx()
    out = {}
    for label, dust in (("dust on '-' side", {"tau_v": 0.3, "side": "-", "r_range": (15, 80)}),
                        ("no dust (null)", None)):
        syn, _ = manufacture(c["prep"], c["truth"], seed=26, corr_sigma_px=c["corr_sigma"], dust=dust)
        bi = bin_prepared(syn, 8, with_channels=True)
        out[label] = sectors.near_side_test(bi, c["truth"])
    ns_dust = out["dust on '-' side"]
    pa = c["truth"]["pa"]
    expect = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int((((pa + 270) % 360) + 22.5) % 360 // 45)]
    ok = ns_dust["darker_side"] == expect and ns_dust.get("redder_side") == expect
    reg.add("V-26a", V, "near_side_test finds an injected dust screen (tau_V = 0.3, CCM89 B/R)",
            PASS if ok else FAIL, value=[ns_dust["darker_side"], ns_dust.get("redder_side")],
            expected=[expect, expect], refs=["hubble1943", "cardelli1989"] + MMS_REFS)
    null = out["no dust (null)"]
    sides = [k for k in null if isinstance(null[k], dict) and "p16_data_over_model" in null[k]]
    d_null = abs(null[sides[0]]["p16_data_over_model"] - null[sides[1]]["p16_data_over_model"])
    s = json.loads((config.OUTPUT_DIR / "geometry_M31_1" / "summary.json").read_text())["near_side"]
    real_sides = [k for k in s if isinstance(s[k], dict) and "p16_data_over_model" in s[k]]
    d_real = abs(s[real_sides[0]]["p16_data_over_model"] - s[real_sides[1]]["p16_data_over_model"])
    reg.add("V-26b", V, "null test: side asymmetry without dust vs the asymmetry measured in M31",
            PASS if d_null < 0.1 * d_real else FAIL, value=float(d_null), expected=f"< 0.1 x {d_real:.3f}",
            refs=["hubble1943"] + MMS_REFS,
            notes="Without dust the two sides must look the same; the real-data signal is the "
                  "16th-percentile data/model difference between NW and SE.")


@check("V-27")
def v27_multistart(reg, fast=False):
    from fit_geometry import multistart

    c = ctx()
    _, bi = _synthetic_binned(27, noise=False)
    init = _init_guess(bi)
    best = inversion.fit_least_squares(inversion.Problem(bi, make_spec(init), None))
    ms = multistart(lambda s: inversion.fit_least_squares(inversion.Problem(bi, s, None)), init,
                    n=6 if fast else 12)
    t = c["truth"]
    dev = {k: best["params"][k] - t[k] for k in GEOM}
    # Tolerance: 10% of the real-data systematic budget (the spread between estimators).
    tol = {"pa": 0.15, "q": 0.0016, "h": 0.15, "re": 0.05, "n": 0.05, "pa_b": 0.6, "q_b": 0.006,
           "log_i0": 0.01, "log_ie": 0.01}
    ok = all(abs(dev[k]) <= tol[k] for k in tol)
    reg.add("V-27a", V, "noiseless manufactured image: best fit - truth (discretisation bias)",
            PASS if ok else FAIL, value={k: float(f"{v:.3g}") for k, v in dev.items()},
            tolerance=tol, refs=["peng2002", "erwin2015"] + MMS_REFS,
            notes="Tolerance is 10% of the spread between estimators on the real data. FIXED "
                  "after the first run: with block-centre evaluation the bias was q_b +0.0031, "
                  "R_e -0.023', log I_e +0.0038 (several statistical sigma; V-23 coverage "
                  "failed). The model is now block-integrated within 10' (GALFIT eq. 4; "
                  "binning.BlockEvaluator), which reduces the bias about 20x.")
    reg.add("V-27b", V, "multi-start basin statistics (noiseless)", INFO, value=ms,
            refs=["peng2002"], notes="Starts that do not reach the best cost end in local minima, mostly "
                                    "with a swapped bulge orientation. The moments start avoids them.")


def _inject_star_field(seed, truth_zp, delta_coeffs=None):
    """Gaussian stars at the Gaia XP standard positions, with fluxes from known (ZP, k)
    per channel and an optional grey illumination gradient Delta(u, v) (mag)."""
    import copy
    from m31_photometry import photometry as ph
    from m31_photometry.prepare import PreparedImage

    c = ctx()
    p = c["prep"]
    stem = config.load_paths()["M31_1"]["path"].stem
    stars = ph.load_syntphot(stem)
    fwhm = p.meta["psf"]["fwhm_px"]
    s = fwhm / 2.3548200450309493
    rng = np.random.default_rng(seed)
    ny, nx = p.data.shape
    chans = {k: (p.error * rng.standard_normal((ny, nx))).astype(np.float32) for k in ("G", "B", "R")}
    x, y = p.wcs.world_to_pixel_values(stars["RA_ICRS"], stars["DE_ICRS"])
    u, v = 2 * x / (nx - 1) - 1, 2 * y / (ny - 1) - 1
    bv = np.asarray(stars["Bmag"] - stars["Vmag"], float)
    delta = np.zeros_like(x) if delta_coeffs is None else delta_coeffs[0] * v + delta_coeffs[1] * u
    for ch, band in (("G", "Vmag"), ("B", "Bmag")):
        zp, k = truth_zp[ch]
        # measured flux too high by 10^(0.4 Delta) where Delta > 0
        flux = 10 ** (-0.4 * (np.asarray(stars[band], float) - zp - k * bv - delta))
        img = chans[ch]
        for xi, yi, f in zip(x, y, flux):
            if not (15 <= xi < nx - 15 and 15 <= yi < ny - 15):
                continue
            x0, y0 = int(xi), int(yi)
            yy, xx = np.mgrid[y0 - 14:y0 + 15, x0 - 14:x0 + 15]
            img[y0 - 14:y0 + 15, x0 - 14:x0 + 15] += (
                f / (2 * np.pi * s * s) * np.exp(-0.5 * ((xx - xi) ** 2 + (yy - yi) ** 2) / s**2))
    return PreparedImage(data=chans["G"], error=p.error, masks=p.masks, sky=p.sky, channels=chans,
                         wcs=p.wcs, channel="G", center_xy=p.center_xy, pixscale_arcsec=p.pixscale_arcsec,
                         catalog=None, xi=p.xi, eta=p.eta, meta=copy.deepcopy(p.meta)), stem


@check("V-28")
def v28_photometry(reg, fast=False):
    """Inject stars with known ZP/colour terms and recover them with photometry.calibrate."""
    from m31_photometry import photometry as ph
    from m31_photometry.binning import galaxy_region
    from m31_photometry.catalogs import get_star_catalog

    c = ctx()
    p = c["prep"]
    truth = {"G": (23.40, 0.03), "B": (23.60, 0.40)}  # (ZP, k)
    syn, stem = _inject_star_field(28, truth)
    deep = get_star_catalog(p.wcs, p.data.shape, stem)
    cal = ph.calibrate(syn, stem, galaxy_region(p), neighbours=deep)
    z = {f"{ch}_zp": (cal[ch]["zp"] - truth[ch][0]) / cal[ch]["zp_err"] for ch in ("G", "B")}
    z.update({f"{ch}_k": (cal[ch]["k"] - truth[ch][1]) / cal[ch]["k_err"] for ch in ("G", "B")})
    reg.add("V-28", V, "photometric calibration recovers injected ZP and colour terms (pulls)",
            PASS if max(abs(v) for v in z.values()) <= 3 else FAIL,
            value={k: round(v, 2) for k, v in z.items()}, expected="all |pull| <= 3",
            refs=["photutils", "landolt1992", "montegriffo2023", "stetson1990"] + MMS_REFS,
            notes=f"{cal['n_stars']} stars; recovered G zp={cal['G']['zp']:.4f} k={cal['G']['k']:.4f}, "
                  f"B zp={cal['B']['zp']:.4f} k={cal['B']['k']:.4f}; aperture-correction degree "
                  f"G={cal['G']['apcorr_map']['degree']}, B={cal['B']['apcorr_map']['degree']}.")


@check("V-31")
def v31_star_flat(reg, fast=False):
    """Star flat: recover an injected grey gradient, and choose no correction when none exists."""
    from m31_photometry import flatfield as ff
    from m31_photometry import photometry as ph
    from m31_photometry.binning import galaxy_region
    from m31_photometry.catalogs import get_star_catalog

    c = ctx()
    p = c["prep"]
    truth = {"G": (23.40, 0.03), "B": (23.60, 0.40)}
    inj = (-0.045, 0.010)  # Delta = c_v v + c_u u (mag), similar to the real data
    for label, coeffs in (("injected gradient", inj), ("null (no gradient)", None)):
        syn, stem = _inject_star_field(31 if coeffs else 32, truth, coeffs)
        deep = get_star_catalog(p.wcs, p.data.shape, stem)
        cal = ph.calibrate(syn, stem, galaxy_region(p), neighbours=deep)
        info = ff.fit_star_flat(cal["_table"], p.data.shape, n_rep=5 if fast else 20)
        if coeffs:
            # compare the recovered correction map with the injected one, both normalised at the
            # nucleus (the constant is absorbed in the zero point), on a frame-wide grid
            ny, nx = p.data.shape
            gy, gx = np.mgrid[0:ny:32, 0:nx:32]
            gu, gv = 2 * gx / (nx - 1) - 1, 2 * gy / (ny - 1) - 1
            cx, cy = p.center_xy
            cu, cv = 2 * cx / (nx - 1) - 1, 2 * cy / (ny - 1) - 1
            true = coeffs[0] * (gv - cv) + coeffs[1] * (gu - cu)
            deg = info.get("degree")
            if deg and info.get("coeffs"):
                fit = ff.delta_map(info, gx, gy, (ny, nx)) - ff.delta_map(info, cx, cy, (ny, nx))
                diff = fit - true
                rms, mx = float(np.sqrt(np.mean(diff**2))), float(np.abs(diff).max())
            else:
                rms = mx = float("inf")
            ok = bool(deg and deg >= 1 and rms <= 0.01 and mx <= 0.02)
            reg.add("V-31a", V, "star flat recovers an injected grey gradient (map difference, mag)",
                    PASS if ok else FAIL, value={"degree": deg, "rms_diff": round(rms, 4), "max_diff": round(mx, 4)},
                    expected={"degree": ">= 1", "rms": "<= 0.01", "max": "<= 0.02"},
                    tolerance={"injected (c_v, c_u)": inj, "injected peak-to-peak":
                               round(float(np.ptp(true)), 3)},
                    refs=["manfroid1996", "regnault2009", "stone1974"] + MMS_REFS,
                    notes="The map is compared, not the polynomial degree. A higher-degree model that "
                          "contains the true plane is acceptable if it reproduces it. 1% is the level "
                          "whose effect on the geometry is below 1/10 of the estimator spread (L-09r). "
                          f"Grey consistency between V and B: {info.get('consistency')}.")
        else:
            deg = info.get("degree")
            small = deg == 0 or (info.get("coeffs") and max(
                abs(np.asarray(info["coeffs"])) / np.sqrt(np.diag(info["cov"]))) < 3)
            reg.add("V-31b", V, "null test: no gradient injected -> no significant star flat",
                    PASS if small else FAIL, value={"degree": deg, "coeffs": info.get("coeffs")},
                    expected="degree 0, or coefficients consistent with 0 (|z| < 3)",
                    refs=["manfroid1996", "stone1974"] + MMS_REFS,
                    notes="Guards against the cross-validation inventing a correction from noise.")


@check("V-32")
def v32_joint_sky(reg, fast=False):
    """Separate vs joint sky: total-flux recovery on a galaxy + real-shaped sky."""
    import copy
    from m31_photometry.background import estimate_sky
    from m31_photometry.binning import galaxy_region
    from m31_photometry.models import bulge_disc, total_fluxes
    from vv.synthetic import correlated_noise

    c = ctx()
    p = c["prep"]
    s = json.loads((config.OUTPUT_DIR / "geometry_M31_1" / "summary.json").read_text())
    truth = dict(s.get("inversion_joint", s["inversion_lsq"])["params"])
    truth["sky"] = 0.0
    T = sum(total_fluxes(truth))
    sky_true = inversion.raw_channel(p, "G") - p.channels["G"]  # the real degree-d sky shape
    deg = int(p.meta["sky"]["degree_selection"]["chosen_degree"])
    gal = bulge_disc(p.xi * 60, p.eta * 60, truth).astype(np.float32)
    init = dict(truth)
    for k in ("h", "q", "re", "n"):
        init[k] *= 1.1
    init["pa"] += 3.0
    rng = np.random.default_rng(32)
    raw = gal + sky_true + p.error * correlated_noise(gal.shape, c["corr_sigma"], rng)
    q = copy.copy(p)
    q.data = raw
    sk, _ = estimate_sky(raw, galaxy_region(p), p.mask, degree=deg, check=False)
    q2 = copy.copy(p)
    q2.data = (raw - sk.sky).astype(np.float32)
    sep = inversion.fit_least_squares(inversion.Problem(bin_prepared(q2, 8), make_spec(init), None))
    jnt = inversion.fit_joint_sky(bin_prepared(q, 8), make_spec(init), p.data.shape, sky_degree=deg)
    e_sep = sum(total_fluxes(sep["params"])) / T - 1
    e_jnt = sum(total_fluxes(jnt["params"])) / T - 1
    eh = jnt["params"]["h"] / truth["h"] - 1
    reg.add("V-32", V, "joint galaxy + sky fit recovers total flux and h (galaxy + real-shaped sky + noise)",
            PASS if abs(e_jnt) <= 0.01 and abs(eh) <= 0.02 else FAIL,
            value={"joint total-flux error": round(e_jnt, 4), "joint h error": round(eh, 4),
                   "separate-sky total-flux error": round(e_sep, 4)},
            expected="|joint flux error| <= 1%, |h error| <= 2%", tolerance={"sky degree": deg},
            refs=["peng2002", "golub1973", "courteau2011"] + MMS_REFS,
            notes="The separate sky (fitted outside 1.2 R25, then subtracted) absorbs galaxy light "
                  "because the polynomial is extrapolated under the disc. In development, joint fits of "
                  "lower degree than the true sky were biased by -7% to -12%, so the degree must come "
                  "from blank-sky cross-validation. Caveat: the true sky here is exactly polynomial.")


CHECKS = [v21_isophotes, v22_sectors, v23_lsq_coverage, v24_emcee_likelihood, v25_mcmc, v25c_production_chain,
          v26_near_side, v27_multistart, v28_photometry, v31_star_flat, v32_joint_sky]


def build_registry(fast: bool = False, select=None) -> Registry:
    """Run all checks, or only those whose check_id is in ``select``."""
    reg = Registry("Verification II: estimators (manufactured solutions)")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fn in CHECKS:
            if select is not None and fn.check_id not in select:
                continue
            reg.run(fn, fast=fast)
    return reg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    r = build_registry(a.fast)
    print(write_report([r], config.OUTPUT_DIR / "vv" / "verify_estimators"))
    sys.exit(1 if r.n_fail else 0)
