"""Estimator 2: angular-sector (octant) radial profiles.

The image is split into ``n_sectors`` wedges about the nucleus. The mean
surface brightness I_k(r) is computed in each wedge as a function of
*projected* radius r.

For a thin exponential disc at inclination i, the projected profile along
sky direction phi falls with projected scale length

    h_phi = h / sqrt(cos^2(phi - PA) + sin^2(phi - PA) / q^2).

The decay is slowest along the major axis and fastest along the minor axis.

``fit_sector_model`` does not invert this relation sector by sector. A
45-degree wedge at high inclination mixes very different decay rates, which
would bias q high. Instead it forward-models the binned profiles: the
bulge + disc model (``models.bulge_disc``) is evaluated on the same blocks
and averaged into the same (sector, radius) bins as the data. The wedge width
is therefore accounted for exactly. The data are compressed differently from
the 2D estimator (``inversion``), which fits every block.

``sector_exponential_fits`` gives the naive per-sector decay length for
illustration. ``near_side_test`` compares the two halves either side of the
major axis using the dust signature: the near side, where dust lanes are seen
in front of the bulge and disc light, is darker relative to the axisymmetric
model and redder in B - R. Hubble (1943) introduced this criterion. For M31,
Chemin et al. (2009) refer to the NW as the front side.
"""

from __future__ import annotations

import warnings

import numpy as np
from astropy.table import Table
from scipy.optimize import least_squares

from . import config
from .binning import BinnedImage, BlockEvaluator
from .geometry import elliptical_radius
from .models import ParamSpec, bulge_disc, derived_quantities

DEFAULT_R_EDGES = np.unique(np.concatenate([np.geomspace(1.0, 6.0, 7),
                                            np.arange(6.0, 112.0, 3.0)]))


def sector_index(xi, eta, n_sectors: int, pa_ref: float = 0.0):
    """Sector number 0..n-1; sector 0 is centred on sky PA ``pa_ref``."""
    phi = np.rad2deg(np.arctan2(xi, eta)) % 360.0
    width = 360.0 / n_sectors
    return (((phi - pa_ref + width / 2) % 360.0) // width).astype(int)


def sector_profiles(bi: BinnedImage, n_sectors: int = 8, pa_ref: float = 0.0,
                    r_edges=DEFAULT_R_EDGES, values: np.ndarray | None = None) -> Table:
    """Mean intensity per (sector, radius bin). Errors are the scatter of
    block values / sqrt(N), floored by the propagated noise. ``values``
    (e.g. a model grid) replaces the data, using the same blocks and bins."""
    g = bi.good & np.isfinite(bi.data)
    vals = bi.data if values is None else values
    xi, eta, d, e = bi.xi[g], bi.eta[g], vals[g], bi.error[g]
    r = np.hypot(xi, eta)
    k = sector_index(xi, eta, n_sectors, pa_ref)
    j = np.digitize(r, r_edges) - 1
    ok = (j >= 0) & (j < len(r_edges) - 1)
    rows = []
    for s in range(n_sectors):
        for jj in range(len(r_edges) - 1):
            sel = ok & (k == s) & (j == jj)
            n = int(sel.sum())
            if n < 3:
                continue
            mean = d[sel].mean()
            err = max(d[sel].std(ddof=1) / np.sqrt(n), np.sqrt((e[sel] ** 2).sum()) / n)
            rows.append((s, (pa_ref + s * 360.0 / n_sectors) % 360.0,
                         0.5 * (r_edges[jj] + r_edges[jj + 1]), mean, err, n))
    t = Table(rows=rows, names=("sector", "phi_deg", "r_arcmin", "mean", "err", "n"))
    t.meta.update({"n_sectors": n_sectors, "pa_ref": pa_ref, "r_edges": list(map(float, r_edges))})
    return t


def sector_exponential_fits(prof: Table, r_min: float = 6.0, snr_min: float = 5.0) -> Table:
    """Naive per-sector exponential decay: fit ln I = ln I0 - r / h_k (weighted)."""
    out = []
    for s in np.unique(prof["sector"]):
        p = prof[(prof["sector"] == s) & (prof["r_arcmin"] >= r_min)
                 & (prof["mean"] > snr_min * prof["err"])]
        if len(p) < 3:
            out.append((s, p.meta.get("phi", np.nan), np.nan, np.nan, len(p)))
            continue
        w = (p["mean"] / p["err"]) ** 2
        coef, cov = np.polyfit(p["r_arcmin"], np.log(p["mean"]), 1, w=np.sqrt(w), cov="unscaled")
        h = -1.0 / coef[0]
        h_err = np.sqrt(cov[0, 0]) / coef[0] ** 2
        out.append((s, float(p["phi_deg"][0]), h, h_err, len(p)))
    return Table(rows=out, names=("sector", "phi_deg", "h_proj_arcmin", "h_err", "n_bins"))


def expected_projected_h(phi_deg, pa, q, h):
    d = np.deg2rad(np.asarray(phi_deg) - pa)
    return h / np.sqrt(np.cos(d) ** 2 + np.sin(d) ** 2 / q**2)


def fit_sector_model(bi: BinnedImage, spec: ParamSpec, n_sectors: int = 8, pa_ref: float = 0.0,
                     r_edges=DEFAULT_R_EDGES, r_min: float = 1.0) -> dict:
    """Least-squares forward fit of bulge + disc to the binned sector profiles."""
    g = bi.good & np.isfinite(bi.data)
    xi, eta, d, e = bi.xi[g], bi.eta[g], bi.data[g], bi.error[g]
    r = np.hypot(xi, eta)
    k = sector_index(xi, eta, n_sectors, pa_ref)
    j = np.digitize(r, r_edges) - 1
    ok = (j >= 0) & (j < len(r_edges) - 1) & (r >= r_min)
    xi, eta, d, e, k, j = xi[ok], eta[ok], d[ok], e[ok], k[ok], j[ok]
    evaluator = BlockEvaluator(bi)  # block-integrated model near the nucleus (GALFIT eq. 4)
    nr = len(r_edges) - 1
    idx = k * nr + j
    nb = n_sectors * nr
    cnt = np.bincount(idx, minlength=nb)
    use = cnt >= 3
    dmean = np.bincount(idx, weights=d, minlength=nb)[use] / cnt[use]
    d2 = np.bincount(idx, weights=d * d, minlength=nb)[use] / cnt[use]
    scatter = np.sqrt(np.clip(d2 - dmean**2, 0, None) * cnt[use] / (cnt[use] - 1)) / np.sqrt(cnt[use])
    noise = np.sqrt(np.bincount(idx, weights=e * e, minlength=nb)[use]) / cnt[use]
    err = np.maximum(scatter, noise)

    def model_vec(p):
        m = evaluator(bulge_disc, spec.to_dict(p))[g][ok]
        return np.bincount(idx, weights=m, minlength=nb)[use] / cnt[use]

    def resid(p):
        return (dmean - model_vec(p)) / err

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = least_squares(resid, spec.p0, bounds=(spec.lower, spec.upper),
                            loss="soft_l1", f_scale=3.0, x_scale="jac", max_nfev=2000)
    dof = max(res.fun.size - res.x.size, 1)
    chi2r = float(np.sum(res.fun**2) / dof)
    try:  # covariance from the Jacobian, scaled by reduced chi^2
        cov = np.linalg.inv(res.jac.T @ res.jac) * chi2r
        perr = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        perr = np.full(res.x.size, np.nan)
    best = spec.to_dict(res.x)
    return {"method": f"forward model of {n_sectors}-sector binned profiles (least_squares, soft_l1)",
            "params": best, "errors": dict(zip(spec.names, map(float, perr))),
            "chi2_red": chi2r, "n_data": int(res.fun.size), "success": bool(res.success),
            "nfev": int(res.nfev), "message": res.message,
            "derived": derived_quantities(best, config.KPC_PER_ARCMIN)}


def near_side_test(bi: BinnedImage, prm: dict, r_range_r25=(0.25, 0.8)) -> dict:
    """Compare the two sides of the major axis for dust dimming and reddening."""
    g = bi.good & np.isfinite(bi.data)
    r25 = config.M31.major_arcmin / 2
    rd = elliptical_radius(bi.xi, bi.eta, prm["pa"], prm["q"])
    disc = g & (rd >= r_range_r25[0] * r25) & (rd <= r_range_r25[1] * r25)
    t = np.deg2rad(prm["pa"])
    yp = bi.xi * np.cos(t) - bi.eta * np.sin(t)  # minor-axis coordinate
    model = bulge_disc(bi.xi, bi.eta, prm)
    ratio = bi.data / model
    out = {"r_range_R25": list(r_range_r25)}
    # side with yp > 0 lies toward PA + 90 deg
    side_pa = {"+": (prm["pa"] + 90) % 360, "-": (prm["pa"] + 270) % 360}
    names = {}
    for s, sel in (("+", disc & (yp > 0)), ("-", disc & (yp < 0))):
        compass = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int(((side_pa[s] + 22.5) % 360) // 45)]
        names[s] = compass
        entry = {"side_pa_deg": side_pa[s], "n_blocks": int(sel.sum()),
                 "median_data_over_model": float(np.nanmedian(ratio[sel])),
                 "p16_data_over_model": float(np.nanpercentile(ratio[sel], 16))}
        if "B" in bi.channels and "R" in bi.channels:
            B, R = bi.channels["B"][sel], bi.channels["R"][sel]
            okc = (B > 0) & (R > 0)
            entry["median_B_minus_R_instr"] = float(np.median(-2.5 * np.log10(B[okc] / R[okc])))
        out[compass] = entry
    a, b = names["+"], names["-"]
    darker = a if out[a]["p16_data_over_model"] < out[b]["p16_data_over_model"] else b
    out["darker_side"] = darker
    if "median_B_minus_R_instr" in out[a]:
        out["redder_side"] = a if out[a]["median_B_minus_R_instr"] > out[b]["median_B_minus_R_instr"] else b
    out["near_side_estimate"] = darker if out.get("redder_side", darker) == darker else "ambiguous"
    out["literature_near_side"] = config.LIT_STRUCTURE["near_side"]
    return out


def opposite_sector_asymmetry(prof: Table) -> Table:
    """A_k(r) = (I_k - I_{k+n/2}) / (I_k + I_{k+n/2}) for opposite sectors."""
    n = prof.meta["n_sectors"]
    rows = []
    for s in range(n // 2):
        a = prof[prof["sector"] == s]
        b = prof[prof["sector"] == s + n // 2]
        common = np.intersect1d(a["r_arcmin"], b["r_arcmin"])
        for r in common:
            ia = a["mean"][a["r_arcmin"] == r][0]
            ib = b["mean"][b["r_arcmin"] == r][0]
            if ia + ib > 0:
                rows.append((s, s + n // 2, float(a["phi_deg"][0]), r, (ia - ib) / (ia + ib)))
    return Table(rows=rows, names=("sector_a", "sector_b", "phi_a_deg", "r_arcmin", "asym"))
