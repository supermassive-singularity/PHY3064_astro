"""Shared photometric model: Sérsic bulge + exponential disc on the sky plane.

Both are projected axisymmetric components evaluated in tangent-plane
coordinates (xi east, eta north; arcmin) about the nucleus. Sky PAs are
therefore estimated directly, with no pixel-angle conversion.

    I(xi, eta) = I_e exp(-b_n [(R_b / R_e)^(1/n) - 1])   (bulge; Sérsic 1968)
               + I_0 exp(-R_d / h)                       (disc; Freeman 1970)
               + sky

R_b and R_d are elliptical radii (``geometry.elliptical_radius``) with their
own PA and axis ratio. b_n solves gamma(2n, b_n) = Gamma(2n) / 2, computed
exactly with ``scipy.special.gammaincinv`` (Graham & Driver 2005, their eq. 1).
This is the same parametrisation as GALFIT (Peng et al. 2002) and IMFIT
(Erwin 2015), which fit M31 in Courteau et al. (2011).

Intensities are fitted as log10 values to keep them positive and well scaled.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import gammaincinv

from .geometry import elliptical_radius


def sersic_bn(n):
    return gammaincinv(2.0 * n, 0.5)


def sersic(r, i_e, r_e, n):
    return i_e * np.exp(-sersic_bn(n) * ((r / r_e) ** (1.0 / n) - 1.0))


def exponential(r, i_0, h):
    return i_0 * np.exp(-r / h)


@dataclass
class ParamSpec:
    """Parameter vector definition: names, initial values and bounds."""

    names: list[str]
    p0: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    fixed: dict = field(default_factory=dict)

    def to_dict(self, p) -> dict:
        d = dict(zip(self.names, map(float, p)))
        d.update(self.fixed)
        return d


DEFAULT_BOUNDS = {
    "pa": (0.0, 180.0), "q": (0.05, 1.0), "h": (2.0, 120.0), "log_i0": (-1.0, 5.0),
    "pa_b": (0.0, 180.0), "q_b": (0.2, 1.0), "re": (0.1, 30.0), "n": (0.5, 8.0),
    "log_ie": (-1.0, 5.0), "sky": (-50.0, 50.0),
}


def make_spec(init: dict, fixed: dict | None = None, bounds: dict | None = None) -> ParamSpec:
    """Build a ParamSpec from initial values; keys in ``fixed`` are held constant."""
    fixed = dict(fixed or {})
    b = {**DEFAULT_BOUNDS, **(bounds or {})}
    names = [k for k in DEFAULT_BOUNDS if k in init and k not in fixed]
    lo = np.array([b[k][0] for k in names])
    hi = np.array([b[k][1] for k in names])
    p0 = np.clip(np.array([init[k] for k in names], float), lo + 1e-6, hi - 1e-6)
    return ParamSpec(names, p0, lo, hi, fixed)


def bulge_disc(xi, eta, prm: dict, components: bool = False):
    """Model surface brightness (ADU/pixel) at tangent-plane offsets (arcmin)."""
    r_d = elliptical_radius(xi, eta, prm["pa"], prm["q"])
    disc = exponential(r_d, 10 ** prm["log_i0"], prm["h"])
    if "re" in prm:
        r_b = elliptical_radius(xi, eta, prm.get("pa_b", prm["pa"]), prm["q_b"])
        bulge = sersic(r_b, 10 ** prm["log_ie"], prm["re"], prm["n"])
    else:
        bulge = np.zeros_like(disc)
    sky = prm.get("sky", 0.0)
    if components:
        return bulge, disc, sky
    return bulge + disc + sky


def total_fluxes(prm: dict) -> tuple[float, float]:
    """Total (bulge, disc) flux in intensity units x arcmin^2.

    Bulge: Graham & Driver (2005) eq. 4 with axis ratio q_b,
        L_b = 2 pi q_b R_e^2 I_e n e^{b_n} b_n^{-2n} Gamma(2n).
    Disc: L_d = 2 pi q h^2 I_0. Verified numerically by V-09."""
    from scipy.special import gamma

    l_d = 2 * np.pi * prm["q"] * prm["h"] ** 2 * 10 ** prm["log_i0"]
    if "re" not in prm:
        return 0.0, float(l_d)
    n, re = prm["n"], prm["re"]
    bn = sersic_bn(n)
    l_b = (2 * np.pi * prm["q_b"] * re**2 * 10 ** prm["log_ie"] * n
           * np.exp(bn) / bn ** (2 * n) * gamma(2 * n))
    return float(l_b), float(l_d)


def derived_quantities(prm: dict, kpc_per_arcmin: float) -> dict:
    """Inclination (thin and q0 = 0.2 thick disc), scale lengths in kpc, B/D."""
    from .geometry import inclination_from_axis_ratio

    out = {"incl_thin_deg": float(inclination_from_axis_ratio(prm["q"])),
           "incl_q0_0.2_deg": float(inclination_from_axis_ratio(prm["q"], 0.2)),
           "h_arcmin": prm["h"], "h_kpc": prm["h"] * kpc_per_arcmin}
    if "re" in prm:
        l_b, l_d = total_fluxes(prm)
        out.update({"re_kpc": prm["re"] * kpc_per_arcmin, "B/D": l_b / l_d,
                    "B/T": l_b / (l_b + l_d)})
    return out


def moments_geometry(xi, eta, w):
    """Flux-weighted second moments (Bertin & Arnouts 1996 style) giving
    (PA east of north in deg, axis ratio). Used only as a starting guess."""
    w = np.clip(w, 0, None)
    sw = w.sum()
    mx, my = (w * xi).sum() / sw, (w * eta).sum() / sw
    cxx = (w * (xi - mx) ** 2).sum() / sw
    cyy = (w * (eta - my) ** 2).sum() / sw
    cxy = (w * (xi - mx) * (eta - my)).sum() / sw
    evals, evecs = np.linalg.eigh(np.array([[cxx, cxy], [cxy, cyy]]))
    major = evecs[:, 1]  # (xi, eta) direction of largest variance
    pa = np.rad2deg(np.arctan2(major[0], major[1])) % 180.0
    return float(pa), float(np.sqrt(evals[0] / evals[1]))
