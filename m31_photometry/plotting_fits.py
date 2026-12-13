"""Figures for the geometry estimators.

The design follows the dataviz skill. Small multiples are used instead of
many overlaid series, so identity never depends on colour alone. The two
roles are data (ink) and model (blue, categorical slot 1). Literature values
are grey bands. Residual maps use a diverging map with a neutral midpoint.
Each panel has a single y-axis.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import config  # noqa: E402
from .sectors import expected_projected_h  # noqa: E402

INK = "#222222"
MUTED = "#8a8a8a"
MODEL = "#257de0"  # categorical slot 1
ALT = "#f47230"  # categorical slot 2
LIT = "#d9d9d9"

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.6,
                     "axes.edgecolor": MUTED, "font.size": 9})


def _lit_band(ax, lo, hi, label=None, horizontal=True):
    (ax.axhspan if horizontal else ax.axvspan)(lo, hi, color=LIT, zorder=0, label=label)


def plot_isophotes(t, summary, out):
    fig, ax = plt.subplots(4, 1, figsize=(7.5, 10), sharex=True, constrained_layout=True)
    x = t["sma_arcmin"]
    ok = t["stop_code"] == 0
    lo, hi = summary["disc_range_arcmin"]
    for a in ax:
        a.axvspan(lo, hi, color="#f3f7fd", zorder=0)
    ax[0].semilogy(x[ok], t["intens"][ok], "o-", color=INK, ms=3, lw=1)
    ax[0].set_ylabel("intensity (ADU/px)")
    ax[0].set_title("Isophote fit (photutils Ellipse); shaded: disc range used for the summary")
    ax[1].errorbar(x, t["eps"], t["eps_err"], fmt="o", ms=3, color=INK, ecolor=MUTED, lw=0.8)
    ax[1].axhline(0.73, color=MODEL, lw=1.5, ls="--", label="Barmby+06 (3.6 µm): 0.73")
    ax[1].set_ylabel("ellipticity 1 − b/a")
    ax[1].legend(loc="lower right", frameon=False)
    ax[2].errorbar(x, t["pa_sky_deg"], t["pa_err_deg"], fmt="o", ms=3, color=INK, ecolor=MUTED, lw=0.8)
    _lit_band(ax[2], 35, 38, "literature 35–38°")
    ax[2].set_ylabel("PA (deg E of N)")
    ax[2].legend(loc="upper right", frameon=False)
    ax[3].plot(x, t["incl_thin_deg"], "o", ms=3, color=INK, label="thin disc (q0 = 0)")
    ax[3].plot(x, t["incl_q0_0.2_deg"], "o", ms=3, mfc="none", color=INK, label="q0 = 0.2")
    _lit_band(ax[3], 77, 77.5, "literature 77–77.5°")
    ax[3].set_ylabel("inclination (deg)")
    ax[3].set_xscale("log")
    ax[3].set_xlabel("semi-major axis (arcmin)")
    ax[3].legend(loc="lower right", frameon=False)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_sectors(prof, model_prof, hfits, fit, out):
    n = prof.meta["n_sectors"]
    fig = plt.figure(figsize=(12, 8.5), constrained_layout=True)
    gs = fig.add_gridspec(3, 4)
    for s in range(n):
        a = fig.add_subplot(gs[s // 4, s % 4])
        p = prof[prof["sector"] == s]
        good = p["mean"] > 0
        a.errorbar(p["r_arcmin"][good], p["mean"][good], p["err"][good], fmt="o", ms=2.5,
                   color=INK, ecolor=MUTED, lw=0.7, label="data")
        m = model_prof[model_prof["sector"] == s]
        a.plot(m["r_arcmin"], m["model"], color=MODEL, lw=1.8, label="forward model")
        a.set_yscale("log")
        a.set_ylim(0.3, 1e4)
        a.set_title(f"octant {s}: centred on PA {p['phi_deg'][0]:.0f}°", fontsize=9)
        if s % 4 == 0:
            a.set_ylabel("mean I (ADU/px)")
        if s == 0:
            a.legend(frameon=False, fontsize=8)
        a.set_xlabel("projected r (arcmin)")
    a = fig.add_subplot(gs[2, :])
    prm = fit["params"]
    phi = np.linspace(0, 360, 721)
    a.plot(phi, expected_projected_h(phi, prm["pa"], prm["q"], prm["h"]), color=MODEL, lw=1.8,
           label=f"thin-disc expectation h_φ (PA {prm['pa']:.1f}°, q {prm['q']:.3f}, h {prm['h']:.1f}′)")
    ok = np.isfinite(hfits["h_proj_arcmin"])
    a.errorbar(hfits["phi_deg"][ok], hfits["h_proj_arcmin"][ok], hfits["h_err"][ok], fmt="o", ms=6,
               color=INK, ecolor=MUTED, label="naive exponential fit per octant (r ≥ 6′)")
    a.set_xlabel("sector direction (deg E of N)")
    a.set_ylabel("projected scale length (arcmin)")
    a.set_xticks(range(0, 361, 45))
    a.legend(frameon=False, loc="upper right")
    a.set_title("Radial decay rate vs direction: slowest along the major axis, fastest along the minor axis")
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_2d(bi, model_grid, prm, near, out):
    d = np.where(bi.good, bi.data, np.nan)
    gal = model_grid - prm.get("sky", 0)
    # fractional residual only where the model is well above the noise
    resid = np.where(gal > 5 * bi.error, (d - model_grid) / np.clip(gal, 1e-3, None), np.nan)
    fig, ax = plt.subplots(1, 3, figsize=(13, 8), constrained_layout=True)
    vmin, vmax = 1, np.nanpercentile(d, 99.9)
    from matplotlib.colors import LogNorm
    for a, img, title in ((ax[0], d, "data (8×8 blocks)"), (ax[1], model_grid, "bulge + disc model")):
        a.imshow(np.clip(img, vmin, None), origin="lower", cmap="gray_r", norm=LogNorm(vmin, vmax))
        a.set_title(title)
    ax[2].set_facecolor("#f0f0f0")
    im = ax[2].imshow(resid, origin="lower", cmap="coolwarm_r", vmin=-0.6, vmax=0.6)
    fig.colorbar(im, ax=ax[2], shrink=0.6,
                 label="(data − model) / model   (red: fainter than model)")
    ax[2].set_title(f"fractional residual where model > 5σ\n"
                    f"darker side: {near.get('darker_side')}, redder side: {near.get('redder_side', 'n/a')}")
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot_posteriors(chain, names, out, keys=("pa", "q", "h", "pa_b", "q_b", "re", "n", "ln_f")):
    keys = [k for k in keys if k in names]
    fig, ax = plt.subplots(2, (len(keys) + 1) // 2, figsize=(12, 5), constrained_layout=True)
    for a, k in zip(ax.flat, keys):
        v = chain[:, names.index(k)]
        a.hist(v, bins=40, color=MODEL, histtype="stepfilled", alpha=0.85)
        q16, q50, q84 = np.percentile(v, [16, 50, 84])
        a.set_title(f"{k} = {q50:.3g} (+{q84 - q50:.2g}/−{q50 - q16:.2g})", fontsize=9)
        a.set_yticks([])
    for a in list(ax.flat)[len(keys):]:
        a.set_visible(False)
    fig.suptitle("emcee marginal posteriors (2D inversion)")
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_comparison(rows, out):
    """rows: list of dicts with keys label, pa, pa_err, incl, incl_lo, incl_hi, h_kpc, h_err."""
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True, constrained_layout=True)
    y = np.arange(len(rows))[::-1]
    labels = [r["label"] for r in rows]
    for a, key, err, title, lit in (
            (ax[0], "pa", "pa_err", "PA (deg E of N)", (35, 38)),
            (ax[1], "incl", None, "inclination (deg); bar: thin → q0 = 0.2", (77, 77.5)),
            (ax[2], "h_kpc", "h_err", "disc scale length (kpc)", (4.8, 6.5))):
        _lit_band(a, *lit, horizontal=False)
        for yi, r in zip(y, rows):
            v = r.get(key)
            if v is None or not np.isfinite(v):
                continue
            if key == "incl":
                a.hlines(yi, r["incl_lo"], r["incl_hi"], color=MODEL, lw=3)
                a.plot(v, yi, "o", color=INK, ms=6)
            else:
                e = r.get(err) or 0
                a.errorbar(v, yi, xerr=e, fmt="o", color=INK, ecolor=MODEL, ms=6, lw=2)
                a.annotate(f"{v:.1f}", (v, yi), textcoords="offset points", xytext=(0, 7),
                           ha="center", fontsize=8)
        a.set_title(title, fontsize=9)
    ax[0].set_yticks(y, labels)
    fig.suptitle("Estimator comparison (grey: literature range)")
    fig.savefig(out, dpi=120)
    plt.close(fig)
