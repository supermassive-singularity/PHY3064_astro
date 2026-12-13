"""Star flat: a large-scale illumination correction from standard stars.

No flat-field frames exist for this Seestar S30 Pro stack. The Gaia-calibrated
star photometry shows a smooth, grey (same in V and B), position-dependent
residual of a few per cent (validation L-09G4). The sky does not show it in
level, but it does show a strong position dependence in *noise* (top/bottom of
the frame noisier by 30-50%). That is consistent with sub-frames being combined
differently across the field (Seestar framing mode, alt-az field rotation) with
background matching, which hides a multiplicative difference from the sky level
but not from sources.

The standard remedy without flats is a star flat (Manfroid 1996; Regnault et al.
2009, SNLS "grid" corrections). Model the residual magnitude of standard stars
as a smooth function of position, jointly with the zero point and colour term:

    m_std - m_inst = ZP + k (B - V) + Delta(u, v),
    Delta(u, v) = sum_{0 < i+j <= d} c_ij u^i v^j,

with u, v the frame coordinates normalised to [-1, 1]. The degree d (including
d = 0, no correction) is chosen by repeated k-fold cross-validation on held-out
stars (Stone 1974), jointly over the bands: mean held-out RMS relative to no
correction, then the lowest degree within one standard error of the best. If the
bands' coefficients agree (chi^2 test, p > 0.01), one grey correction is used for
all channels (inverse-variance weighted mean). Corrected image = image / F with F = 10^(0.4 Delta), normalised to F = 1
at the M31 nucleus.

A source whose measured flux is too high by 10^(0.4 Delta) gives
m_std - m_inst larger by Delta, hence the division.
"""

from __future__ import annotations

import numpy as np
from astropy.table import Table


def _terms(deg):
    return [(i, j) for i in range(deg + 1) for j in range(deg + 1 - i) if i + j > 0]


def _design(u, v, bv, deg):
    cols = [u**i * v**j for i, j in _terms(deg)]
    return np.column_stack(cols + [bv, np.ones_like(u)])


def _robust_lstsq(A, y, keep0, n_iter=5, clip=3.0):
    keep = keep0.copy()
    for _ in range(n_iter):
        c, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        r = y - A @ c
        keep = keep0 & (np.abs(r) < clip * np.std(r[keep]))
    s2 = np.sum(r[keep] ** 2) / max(keep.sum() - A.shape[1], 1)
    cov = np.linalg.inv(A[keep].T @ A[keep]) * s2
    return c, cov, keep


def _norm_uv(x, y, shape):
    ny, nx = shape
    return 2 * np.asarray(x, float) / (nx - 1) - 1, 2 * np.asarray(y, float) / (ny - 1) - 1


def fit_star_flat(t: Table, shape, bands=(("G", "V"), ("B", "B")), degrees=(0, 1, 2, 3),
                  n_folds: int = 5, n_rep: int = 20, seed: int = 0, flux_scale: dict | None = None) -> dict:
    """Cross-validated star-flat fit. ``t`` is photometry.calibrate()['_table'].
    ``flux_scale`` optionally multiplies each band's fluxes per star (used to undo
    a previously applied flat in validation)."""
    u, v = _norm_uv(t["x"], t["y"], shape)
    bv = np.asarray(t["B"] - t["V"], float)
    rng = np.random.default_rng(seed)
    per = {}
    for ch, band in bands:
        f = np.asarray(t[f"flux_{ch}_ap"], float) * np.asarray(t[f"apcorr_{ch}"], float)
        if flux_scale is not None:
            f = f * flux_scale[ch]
        ok = f > 0
        y = np.full(len(f), np.nan)
        y[ok] = np.asarray(t[band], float)[ok] + 2.5 * np.log10(f[ok])
        cv = {}
        for deg in degrees:
            A = _design(u, v, bv, deg)
            scores = []
            for _ in range(n_rep):
                fold = rng.integers(0, n_folds, len(y))
                res = []
                for k in range(n_folds):
                    c, _, _ = _robust_lstsq(A, y, ok & (fold != k))
                    res.append((y - A @ c)[ok & (fold == k)])
                r = np.concatenate(res)
                r = r[np.abs(r) < 3 * np.std(r)]
                scores.append(np.sqrt(np.mean(r**2)))
            cv[deg] = (float(np.mean(scores)), float(np.std(scores) / np.sqrt(n_rep)))
        per[ch] = {"band": band, "cv_rms": cv, "_y": y, "_ok": ok}
    # Joint degree choice for a grey effect: mean CV score relative to no correction,
    # then the lowest degree within one standard error of the best (parsimony).
    comb = {d: float(np.mean([per[ch]["cv_rms"][d][0] / per[ch]["cv_rms"][0][0] for ch in per]))
            for d in degrees}
    se = {d: float(np.sqrt(np.sum([(per[ch]["cv_rms"][d][1] / per[ch]["cv_rms"][0][0]) ** 2
                                    for ch in per])) / len(per)) for d in degrees}
    best = min(comb, key=comb.get)
    deg_joint = min(d for d in comb if comb[d] <= comb[best] + se[best])
    for ch in per:
        y, ok = per[ch].pop("_y"), per[ch].pop("_ok")
        deg = deg_joint
        A = _design(u, v, bv, deg)
        c, cov, keep = _robust_lstsq(A, y, ok)
        nt = len(_terms(deg))
        per[ch].update({"degree": deg, "terms": _terms(deg), "coeffs": c[:nt].tolist(),
                        "cov": cov[:nt, :nt].tolist(), "zp": float(c[-1]), "k": float(c[-2]),
                        "n_used": int(keep.sum())})
    degs = {per[ch]["degree"] for ch in per}
    out = {"per_channel": per, "method": "star flat (Manfroid 1996; Regnault et al. 2009), CV-selected",
           "cv_joint_relative": comb, "cv_joint_se": se}
    if len(degs) == 1:
        deg = degs.pop()
        out["degree"] = deg
        if deg == 0:
            out.update(grey=True, coeffs=[], terms=[], consistency={"chi2": 0.0, "dof": 0})
            return out
        cs = [np.asarray(per[ch]["coeffs"]) for ch in per]
        ws = [np.linalg.inv(np.asarray(per[ch]["cov"])) for ch in per]
        W = sum(ws)
        cbar = np.linalg.solve(W, sum(w @ c for w, c in zip(ws, cs)))
        chi2 = float(sum((c - cbar) @ w @ (c - cbar) for w, c in zip(ws, cs)))
        dof = len(cbar) * (len(cs) - 1)
        from scipy.stats import chi2 as chi2d
        pval = float(chi2d.sf(chi2, dof))
        out.update(grey=pval > 0.01, coeffs=cbar.tolist(), cov=np.linalg.inv(W).tolist(),
                   terms=_terms(deg), consistency={"chi2": chi2, "dof": dof, "p": pval})
    else:
        out.update(grey=False, degree=None)
    return out


def delta_map(info: dict, x, y, shape, ch: str | None = None) -> np.ndarray:
    """Delta(u, v) in magnitudes at pixel positions (grey model, or per channel)."""
    u, v = _norm_uv(x, y, shape)
    if info.get("grey", False) or ch is None:
        terms, coeffs = info["terms"], info["coeffs"]
    else:
        terms, coeffs = info["per_channel"][ch]["terms"], info["per_channel"][ch]["coeffs"]
    d = np.zeros(np.broadcast(u, v).shape)
    for (i, j), c in zip(terms, coeffs):
        d = d + c * u**i * v**j
    return d


def flat_field(info: dict, shape, ref_xy, ch: str | None = None) -> np.ndarray:
    """F = 10^(0.4 [Delta(x, y) - Delta(ref)]) on the full pixel grid (float32)."""
    ny, nx = shape
    yy, xx = np.mgrid[:ny, :nx]
    d = delta_map(info, xx, yy, shape, ch) - delta_map(info, *ref_xy, shape, ch)
    return (10 ** (0.4 * d)).astype(np.float32)
