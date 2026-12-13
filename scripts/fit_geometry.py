"""Estimate M31's geometry with three independent estimators and compare them.

    .venv/bin/python scripts/fit_geometry.py [--key M31_1] [--steps 2500]

1. Isophote fitting (photutils Ellipse; Jedrzejewski 1987)
2. Octant radial profiles, with a forward-model fit of the sector-binned data
3. 2D inversion of the binned image (least squares, then emcee posterior)

A flux-weighted second-moment estimate provides the data-driven starting
point for all three, so no literature value is used as an initial guess.
Outputs go to outputs/geometry_<key>/.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from m31_photometry import config, inversion, sectors  # noqa: E402
from m31_photometry.binning import bin_prepared  # noqa: E402
from m31_photometry.geometry import inclination_from_axis_ratio  # noqa: E402
from m31_photometry.isophotes import fit_isophotes, summarise_isophotes  # noqa: E402
from m31_photometry.models import make_spec, moments_geometry  # noqa: E402
from m31_photometry.plotting_fits import (plot_2d, plot_comparison, plot_isophotes,  # noqa: E402
                                          plot_posteriors, plot_sectors)
from m31_photometry.prepare import PreparedImage, prepare_image  # noqa: E402

log = logging.getLogger("fit_geometry")


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def load_or_prepare(key: str, channel: str) -> PreparedImage:
    path = config.OUTPUT_DIR / f"{key}_{channel}_prepared.fits"
    if path.exists():
        prep = PreparedImage.load(path)
        if {"R", "B"} <= set(prep.channels):
            return prep
    log.info("Preparing %s (with colour channels)", key)
    prep = prepare_image(key, channel=channel)
    prep.save(path, include_channels=True)
    return PreparedImage.load(path)


def initial_guess(bi) -> tuple[dict, dict]:
    g = bi.good & np.isfinite(bi.data)
    r = np.hypot(bi.xi, bi.eta)
    w = np.where(g & (bi.data > 5 * bi.error) & (r < 60), bi.data, 0)
    pa_m, q_m = moments_geometry(bi.xi[g], bi.eta[g], w[g])

    def ann(a, b):
        return float(np.nanmedian(bi.data[g & (r > a) & (r < b)]))

    init = dict(pa=pa_m, q=q_m, h=20.0, log_i0=np.log10(max(ann(15, 25), 1.0) * 2.7),
                pa_b=pa_m, q_b=0.7, re=4.0, n=2.0, log_ie=np.log10(max(ann(3.5, 4.5), 1.0)), sky=0.0)
    moments = {"method": "flux-weighted second moments (blocks > 5 sigma, r < 60')",
               "pa_deg": pa_m, "q": q_m, "incl_thin_deg": float(inclination_from_axis_ratio(q_m))}
    return init, moments


def multistart(fit_fn, init, n=12, seed=0):
    """Re-run a fit from random starts; report the spread of PA/q and the
    fraction that reach within 1% of the best cost."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        st = dict(init)
        st.update(pa=rng.uniform(0, 180), q=rng.uniform(0.15, 0.8), h=rng.uniform(10, 50),
                  re=rng.uniform(1, 10), n=rng.uniform(1, 4), pa_b=rng.uniform(0, 180),
                  q_b=rng.uniform(0.4, 0.95), log_i0=init["log_i0"] + rng.uniform(-0.5, 0.5),
                  log_ie=init["log_ie"] + rng.uniform(-0.5, 0.5))
        r = fit_fn(make_spec(st))
        out.append((r["chi2_red"], r["params"]["pa"], r["params"]["q"], r["params"]["h"]))
    out = np.array(out)
    best = out[:, 0].min()
    ok = out[:, 0] <= best * 1.01
    return {"n_starts": n, "fraction_converged_to_best": float(ok.mean()),
            "pa_range_converged": [float(out[ok, 1].min()), float(out[ok, 1].max())],
            "q_range_converged": [float(out[ok, 2].min()), float(out[ok, 2].max())],
            "h_range_converged": [float(out[ok, 3].min()), float(out[ok, 3].max())]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--key", default="M31_1")
    ap.add_argument("--channel", default="G")
    ap.add_argument("--bin", type=int, default=8)
    ap.add_argument("--walkers", type=int, default=32)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--skip-isophotes", action="store_true")
    ap.add_argument("--replot", action="store_true",
                    help="only regenerate figures from saved summary/chain/tables")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    out = config.OUTPUT_DIR / f"geometry_{args.key}"
    out.mkdir(parents=True, exist_ok=True)
    if args.replot:
        return replot(args, out)
    T = {}

    prep = load_or_prepare(args.key, args.channel)
    bi = bin_prepared(prep, args.bin, with_channels=True)
    init, moments = initial_guess(bi)
    log.info("moments start: PA %.1f q %.3f; block correlation factor %.2f",
             moments["pa_deg"], moments["q"], bi.corr_factor)
    fwhm = prep.meta["psf"]["fwhm_px"]

    # ---- 1. isophotes ------------------------------------------------------
    iso_sum = None
    if not args.skip_isophotes:
        t0 = time.time()
        itab, _ = fit_isophotes(prep, pa0_sky=moments["pa_deg"])
        itab.write(out / "isophotes.ecsv", overwrite=True)
        iso_sum = summarise_isophotes(itab)
        T["isophotes"] = round(time.time() - t0, 1)
        plot_isophotes(itab, iso_sum, out / "isophotes.png")
        log.info("isophotes: PA %.1f eps %.3f (%.0f s)", iso_sum["pa_deg"], iso_sum["eps"], T["isophotes"])

    # ---- 2. sectors ----------------------------------------------------------
    t0 = time.time()
    prof = sectors.sector_profiles(bi, 8, pa_ref=0.0)
    hfits = sectors.sector_exponential_fits(prof)
    sec_fit = sectors.fit_sector_model(bi, make_spec(init), 8, pa_ref=0.0)
    T["sectors"] = round(time.time() - t0, 1)
    sec_fit["convergence"] = multistart(lambda s: sectors.fit_sector_model(bi, s, 8), init)
    sec_model_grid = inversion.Problem(bi, make_spec(sec_fit["params"]), None).model_grid(
        make_spec(sec_fit["params"]).p0)
    mprof = sectors.sector_profiles(bi, 8, 0.0, values=sec_model_grid)
    mprof.rename_column("mean", "model")
    prof.write(out / "sector_profiles.ecsv", overwrite=True)
    hfits.write(out / "sector_exponential_fits.ecsv", overwrite=True)
    plot_sectors(prof, mprof, hfits, sec_fit, out / "sectors.png")
    log.info("sectors: PA %.1f q %.3f", sec_fit["params"]["pa"], sec_fit["params"]["q"])

    # ---- 3. 2D inversion -----------------------------------------------------
    spec = make_spec(init)
    prob = inversion.Problem(bi, spec, fwhm)
    ls = inversion.fit_least_squares(prob)
    ls["convergence"] = multistart(
        lambda s: inversion.fit_least_squares(inversion.Problem(bi, s, fwhm)), init)
    log.info("2D LSQ: PA %.1f q %.3f; running emcee %dx%d", ls["params"]["pa"], ls["params"]["q"],
             args.walkers, args.steps)
    # joint galaxy + polynomial sky on the raw image (degree = blank-sky CV choice)
    sky_deg = int(prep.meta["sky"]["degree_selection"]["chosen_degree"])
    joint = {}
    for ch in ("G", "B"):
        q = copy.copy(prep)
        q.data = inversion.raw_channel(prep, ch)
        q.error = prep.error * (prep.meta["sky"]["per_channel"][ch]["rms"] / prep.meta["noise"]["sky_rms_adu"])
        joint[ch] = inversion.fit_joint_sky(bin_prepared(q, args.bin), make_spec(ls["params"]),
                                            prep.data.shape, sky_degree=sky_deg)
    log.info("2D joint-sky (deg %d): PA %.1f q %.3f h %.2f kpc", sky_deg, joint["G"]["params"]["pa"],
             joint["G"]["params"]["q"], joint["G"]["params"]["h"] * config.KPC_PER_ARCMIN)
    mc = inversion.run_mcmc(prob, ls["x"], n_walkers=args.walkers, n_steps=args.steps)
    np.save(out / "chain.npy", mc["_chain"])
    plot_posteriors(mc["_chain"], mc["_names"], out / "posteriors.png")
    model_grid = prob.model_grid(ls["x"])

    # ---- near side / asymmetry ------------------------------------------------
    near = sectors.near_side_test(bi, ls["params"])
    prof_rel = sectors.sector_profiles(bi, 8, pa_ref=ls["params"]["pa"])
    sectors.opposite_sector_asymmetry(prof_rel).write(out / "octant_asymmetry.ecsv", overwrite=True)
    plot_2d(bi, model_grid, ls["params"], near, out / "inversion_2d.png")

    # ---- comparison ----------------------------------------------------------------
    def row(label, pa, pa_err, q, h_kpc=None, h_err=None):
        return {"label": label, "pa": pa, "pa_err": pa_err,
                "incl": float(inclination_from_axis_ratio(q)),
                "incl_lo": float(inclination_from_axis_ratio(q)),
                "incl_hi": float(inclination_from_axis_ratio(q, 0.2)),
                "h_kpc": h_kpc, "h_err": h_err}

    k = config.KPC_PER_ARCMIN
    mcp = mc["params"]
    rows = [row("moments (start)", moments["pa_deg"], 0, moments["q"])]
    if iso_sum:
        rows.append(row("1 isophotes", iso_sum["pa_deg"], iso_sum["pa_scatter_deg"], iso_sum["q"]))
    rows += [row("2 octant fwd-model", sec_fit["params"]["pa"], sec_fit["errors"]["pa"],
                 sec_fit["params"]["q"], sec_fit["params"]["h"] * k, sec_fit["errors"]["h"] * k),
             row("3 2D LSQ", ls["params"]["pa"], ls["errors"]["pa"], ls["params"]["q"],
                 ls["params"]["h"] * k, ls["errors"]["h"] * k),
             row("3 2D joint-sky", joint["G"]["params"]["pa"], joint["G"]["errors"]["pa"],
                 joint["G"]["params"]["q"], joint["G"]["params"]["h"] * k, joint["G"]["errors"]["h"] * k),
             row("3 2D emcee", mcp["pa"]["median"], 0.5 * (mcp["pa"]["plus"] + mcp["pa"]["minus"]),
                 mcp["q"]["median"], mcp["h"]["median"] * k,
                 0.5 * (mcp["h"]["plus"] + mcp["h"]["minus"]) * k)]
    plot_comparison(rows, out / "comparison.png")

    summary = {"input": prep.meta["file"], "channel": args.channel, "bin": args.bin,
               "block_correlation_factor": bi.corr_factor, "kpc_per_arcmin": k,
               "moments": moments, "isophotes": iso_sum, "sectors": sec_fit,
               "sector_exponential_fits": [dict(zip(hfits.colnames, map(float, r))) for r in hfits],
               "inversion_lsq": ls, "inversion_joint": joint["G"], "inversion_joint_B": joint["B"],
               "inversion_mcmc": mc, "near_side": near,
               "comparison": rows, "timings_s": T,
               "literature": {"pa_deg": [35, 38], "incl_deg": [77, 77.5], "eps_barmby06": 0.73,
                              **config.LIT_STRUCTURE}}
    (out / "summary.json").write_text(json.dumps(_clean(summary), indent=2, default=str))
    print(json.dumps(_clean({"comparison": rows, "near_side": near,
                             "sector_convergence": sec_fit["convergence"],
                             "lsq_convergence": ls["convergence"],
                             "mcmc": {k2: mc[k2] for k2 in ("params", "derived", "acceptance",
                                                            "autocorr_steps", "chain_ok", "seconds")}}),
                     indent=1, default=str))
    print(f"outputs in {out}")


def replot(args, out: Path):
    from astropy.table import Table

    s = json.loads((out / "summary.json").read_text())
    prep = load_or_prepare(args.key, args.channel)
    bi = bin_prepared(prep, s["bin"], with_channels=True)
    ls = s["inversion_lsq"]["params"]
    spec = make_spec(ls)
    grid = inversion.Problem(bi, spec, prep.meta["psf"]["fwhm_px"]).model_grid(spec.p0)
    plot_2d(bi, grid, ls, s["near_side"], out / "inversion_2d.png")
    sp = make_spec(s["sectors"]["params"])
    mprof = sectors.sector_profiles(bi, 8, 0.0, values=inversion.Problem(bi, sp, None).model_grid(sp.p0))
    mprof.rename_column("mean", "model")
    plot_sectors(Table.read(out / "sector_profiles.ecsv"), mprof,
                 Table.read(out / "sector_exponential_fits.ecsv"), s["sectors"], out / "sectors.png")
    if (out / "isophotes.ecsv").exists() and s["isophotes"]:
        plot_isophotes(Table.read(out / "isophotes.ecsv"), s["isophotes"], out / "isophotes.png")
    names = list(s["inversion_mcmc"]["params"].keys())
    plot_posteriors(np.load(out / "chain.npy"), names, out / "posteriors.png")
    plot_comparison(s["comparison"], out / "comparison.png")
    print(f"figures regenerated in {out}")


if __name__ == "__main__":
    main()
