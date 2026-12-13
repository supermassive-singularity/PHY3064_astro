"""Manufactured solutions (Roache 2002; Oberkampf & Roy 2010, ch. 6).

A known bulge + disc image (``models.bulge_disc``) is rendered on the *real*
S30 Pro pixel grid. It uses that frame's TAN-SIP WCS, through the
tangent-plane offset maps ``prep.xi``/``prep.eta``, and its real masks.
Gaussian noise is drawn from the real per-pixel error map. The estimators
should then recover the known parameters to within their stated
uncertainties.

* ``corr_sigma_px``: white noise is smoothed with a Gaussian kernel and
  renormalised so the per-pixel variance is unchanged. This reproduces the
  inter-pixel correlation that stacking interpolation produces in the real
  data.
* ``dust``: a foreground screen exp(-tau) is applied on one side of the
  major axis, with tau_B / tau_R = A_B / A_R of the Cardelli, Clayton &
  Mathis (1989) R_V = 3.1 extinction curve. This is a
  ground-truth test of the near-side criterion (Hubble 1943).
"""

from __future__ import annotations

import copy

import numpy as np
from scipy.ndimage import gaussian_filter

from m31_photometry.models import bulge_disc
from m31_photometry.prepare import PreparedImage


def ccm89(wavelength_um: float, r_v: float = 3.1) -> float:
    """A_lambda / A_V from Cardelli, Clayton & Mathis (1989), eqs. 3a-3b
    (optical/NIR range 1.1 <= x <= 3.3 um^-1)."""
    x = 1.0 / wavelength_um
    if not 1.1 <= x <= 3.3:
        raise ValueError("ccm89: only the optical branch is implemented")
    y = x - 1.82
    a = (1 + 0.17699 * y - 0.50447 * y**2 - 0.02427 * y**3 + 0.72085 * y**4
         + 0.01979 * y**5 - 0.77530 * y**6 + 0.32999 * y**7)
    b = (1.41338 * y + 2.28305 * y**2 + 1.07233 * y**3 - 5.38434 * y**4
         - 0.62251 * y**5 + 5.30260 * y**6 - 2.09002 * y**7)
    return a + b / r_v


# effective wavelengths (um) of Johnson B and Cousins R
CCM_AB_AV, CCM_AR_AV = ccm89(0.44), ccm89(0.64)


def correlated_noise(shape, sigma_px: float | None, rng) -> np.ndarray:
    """Unit-variance Gaussian noise, optionally correlated by a Gaussian kernel."""
    n = rng.standard_normal(shape).astype(np.float32)
    if sigma_px:
        n = gaussian_filter(n, sigma_px)
        n /= n.std()
    return n


def manufacture(prep: PreparedImage, params: dict, noise: bool = True, seed: int = 0,
                corr_sigma_px: float | None = None, use_masks: bool = True,
                dust: dict | None = None) -> tuple[PreparedImage, np.ndarray]:
    """Return (synthetic PreparedImage, truth image).

    ``params`` are those of ``models.bulge_disc``; sky is forced to 0. The
    synthetic centre is the WCS position of the nucleus, the origin of xi/eta.
    ``dust``: {"tau_v": float, "side": "+"|"-", "r_range": (a, b) arcmin}.
    "+" is the side toward PA + 90.
    """
    rng = np.random.default_rng(seed)
    xi, eta = prep.xi * 60.0, prep.eta * 60.0
    p = dict(params)
    p["sky"] = 0.0
    truth = bulge_disc(xi, eta, p).astype(np.float32)
    att = {"G": np.ones_like(truth), "B": np.ones_like(truth), "R": np.ones_like(truth)}
    if dust:
        t = np.deg2rad(p["pa"])
        yp = xi * np.cos(t) - eta * np.sin(t)
        side = yp > 0 if dust.get("side", "-") == "+" else yp < 0
        r = np.hypot(xi, eta)
        lo, hi = dust.get("r_range", (10.0, 80.0))
        screen = side & (r >= lo) & (r <= hi)
        tau_v = dust["tau_v"]
        att["G"] = np.where(screen, np.exp(-tau_v / 1.086), 1.0).astype(np.float32)
        att["B"] = np.where(screen, np.exp(-tau_v * CCM_AB_AV / 1.086), 1.0).astype(np.float32)
        att["R"] = np.where(screen, np.exp(-tau_v * CCM_AR_AV / 1.086), 1.0).astype(np.float32)
    channels = {}
    for k in ("G", "B", "R"):
        img = truth * att[k]
        if noise:
            img = img + prep.error * correlated_noise(truth.shape, corr_sigma_px, rng)
        channels[k] = img.astype(np.float32)
    masks = {k: v.copy() for k, v in prep.masks.items()} if use_masks else \
        {k: np.zeros_like(v) for k, v in prep.masks.items()}
    x0, y0 = prep.meta["center"]["wcs_xy"]
    meta = copy.deepcopy(prep.meta)
    meta["synthetic"] = {"params": p, "noise": noise, "seed": seed,
                         "corr_sigma_px": corr_sigma_px, "dust": dust}
    syn = PreparedImage(data=channels["G"], error=prep.error, masks=masks,
                        sky=np.zeros_like(truth), channels=channels, wcs=prep.wcs, channel="G",
                        center_xy=(x0, y0), pixscale_arcsec=prep.pixscale_arcsec, catalog=None,
                        xi=prep.xi, eta=prep.eta, meta=meta)
    return syn, truth


def corr_sigma_for_factor(target: float, b: int = 8) -> float:
    """Gaussian kernel sigma (px) whose smoothed-and-renormalised noise gives a
    b x b block-mean correlation factor equal to ``target``. Solved numerically
    from the analytic block-variance expression (see verify_math V-14)."""
    from scipy.optimize import brentq

    return brentq(lambda s: analytic_block_factor(s, b) - target, 0.05, 10.0)


def analytic_block_factor(sigma_px: float, b: int) -> float:
    """Exact factor sqrt(var(block mean) / (var_pix / b^2)) for unit-variance
    noise smoothed by a Gaussian kernel of ``sigma_px`` and renormalised.
    The pixel autocorrelation of Gaussian-filtered white noise is
    rho(d) = (k * k)(d) / (k * k)(0). For a b x b block,
    var(mean) = (1/b^4) sum_{i,j} rho(i - j)."""
    half = int(np.ceil(5 * sigma_px)) + 1
    x = np.arange(-half, half + 1)
    k1 = np.exp(-0.5 * (x / sigma_px) ** 2)
    k1 /= k1.sum()
    ac1 = np.convolve(k1, k1[::-1])  # separable autocorrelation
    ac1 /= ac1[len(ac1) // 2]
    c = len(ac1) // 2
    # sum over pairs in a 1D block of length b, then square (separable kernel)
    s1 = sum(ac1[c + (i - j)] if abs(i - j) <= c else 0.0 for i in range(b) for j in range(b))
    var_mean = (s1 / b**2) ** 2
    return float(np.sqrt(var_mean * b**2))
