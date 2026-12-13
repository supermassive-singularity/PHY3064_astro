"""Sky estimation for a galaxy that fills a large part of the frame.

M31 (D25 about 3.2 deg) covers much of the 2.2 x 3.9 deg Seestar mosaic. A
small-mesh ``Background2D`` (Bertin & Arnouts 1996 style) would absorb the
galaxy's outer disc. The primary sky model is therefore a low-order
``Polynomial2D`` fitted only to pixels outside a generous galaxy ellipse,
with all other masks applied. It uses astropy's ``LinearLSQFitter`` wrapped
in ``FittingWithOutlierRemoval(sigma_clip)``.

A large-box ``Background2D`` with the same masks is computed as a cross-check.

The polynomial degree is chosen by spatial block cross-validation
(``select_sky_degree``). The Seestar mosaic has panel seams and vignetting
that a plane cannot follow.

Caveat: M31's stellar halo extends far beyond D25 (Courteau et al. 2011), so
a polynomial fitted at R > 1.2 R25 can absorb a little halo light. The fitted
model inside the excluded region is reported so this can be judged.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from astropy.modeling import fitting, models
from astropy.stats import sigma_clip, sigma_clipped_stats


@dataclass
class SkyModel:
    sky: np.ndarray  # 2D sky model (ADU)
    rms: float  # sigma-clipped per-pixel RMS of (data - sky) on sky pixels
    sky_pixels: np.ndarray  # bool: pixels used for the fit
    coeffs: dict
    degree: int
    residual_median: float
    n_fit: int
    bkg2d_check: dict | None = None


def _norm(x, n):
    return 2.0 * x / (n - 1) - 1.0  # map pixel index to [-1, 1]


def _fit_poly(img, sky_pixels, degree, subsample=4, sigma=3.0, niter=5):
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny:subsample, 0:nx:subsample]
    use = sky_pixels[::subsample, ::subsample] & np.isfinite(img[::subsample, ::subsample])
    if use.sum() < 1000:
        raise RuntimeError(f"Only {use.sum()} sky pixels available for the sky fit")
    x, y = _norm(xx[use], nx), _norm(yy[use], ny)
    z = img[::subsample, ::subsample][use].astype(float)
    fitter = fitting.FittingWithOutlierRemoval(
        fitting.LinearLSQFitter(), sigma_clip, niter=niter, sigma=sigma)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model, _ = fitter(models.Polynomial2D(degree=degree), x, y, z)
    return model, int(use.sum())


def fit_polynomial_sky(img: np.ndarray, sky_pixels: np.ndarray, degree: int = 1,
                       subsample: int = 4, sigma: float = 3.0, niter: int = 5) -> SkyModel:
    """Sigma-clipped least-squares polynomial surface over ``sky_pixels``."""
    ny, nx = img.shape
    model, n_fit = _fit_poly(img, sky_pixels, degree, subsample, sigma, niter)
    gy, gx = np.mgrid[:ny, :nx]
    sky = model(_norm(gx, nx), _norm(gy, ny)).astype(np.float32)
    _, med, std = sigma_clipped_stats((img - sky)[sky_pixels], sigma=3.0)
    return SkyModel(sky=sky, rms=float(std), sky_pixels=sky_pixels,
                    coeffs=dict(zip(model.param_names, map(float, model.parameters))),
                    degree=degree, residual_median=float(med), n_fit=n_fit)


def select_sky_degree(img: np.ndarray, sky_pixels: np.ndarray, degrees=(1, 2, 3, 4),
                      block: int = 192, n_folds: int = 5, subsample: int = 8,
                      seed: int = 0) -> dict:
    """K-fold cross-validation over spatial blocks.

    Sky pixels are grouped into ``block`` x ``block`` tiles, and each tile is
    assigned to a fold. For every degree the polynomial is fitted on the other
    folds, and the held-out tiles' sigma-clipped median residuals are scored
    by RMS. The degree with the lowest held-out RMS is chosen, and ties within
    5 % go to the lower degree. This guards against over-fitting while still
    modelling mosaic/vignetting gradients."""
    ny, nx = img.shape
    by, bx = np.mgrid[:ny, :nx]
    tile = (by // block) * (nx // block + 1) + (bx // block)
    tiles = np.unique(tile[sky_pixels])
    rng = np.random.default_rng(seed)
    lut = np.full(tile.max() + 1, -1)
    lut[tiles] = rng.integers(0, n_folds, tiles.size)
    fold = np.where(sky_pixels, lut[tile], -1)
    # held-out pixels, on a sparser grid for speed
    s = 2
    tp = np.zeros_like(sky_pixels)
    tp[::s, ::s] = sky_pixels[::s, ::s]
    ty, tx = np.nonzero(tp)
    t_tile, t_fold = tile[ty, tx], fold[ty, tx]
    t_val = img[ty, tx]
    xn, yn = _norm(tx, nx), _norm(ty, ny)
    min_n = 0.3 * (block // s) ** 2
    scores = {}
    for deg in degrees:
        res = []
        for k in range(n_folds):
            m, _ = _fit_poly(img, sky_pixels & (fold != k), deg, subsample)
            sel_k = t_fold == k
            r_k = t_val[sel_k] - m(xn[sel_k], yn[sel_k])
            tt = t_tile[sel_k]
            for t in np.unique(tt):
                rr = r_k[tt == t]
                if rr.size > min_n:
                    res.append(sigma_clipped_stats(rr)[1])
        scores[deg] = float(np.sqrt(np.mean(np.square(res))))
    best = min(scores.values())
    chosen = min(d for d, s in scores.items() if s <= 1.05 * best)
    return {"cv_rms_by_degree": scores, "chosen_degree": chosen}


def background2d_check(img: np.ndarray, mask: np.ndarray, sky: np.ndarray,
                       box_size: int = 256) -> dict:
    """Compare the polynomial sky with a masked large-box Background2D."""
    from photutils.background import Background2D, MedianBackground

    try:
        bkg = Background2D(img, box_size, mask=mask, filter_size=(3, 3),
                           bkg_estimator=MedianBackground(), exclude_percentile=80.0)
    except ValueError as exc:  # too many meshes masked
        return {"ok": False, "error": str(exc)}
    diff = (bkg.background - sky)[~mask]
    return {"ok": True, "box_size": box_size, "median_diff": float(np.median(diff)),
            "p05_diff": float(np.percentile(diff, 5)),
            "p95_diff": float(np.percentile(diff, 95))}


def estimate_sky(img: np.ndarray, galaxy_region: np.ndarray, other_mask: np.ndarray,
                 degree: int | str = "auto", check: bool = True) -> tuple[SkyModel, dict]:
    """Fit the sky outside ``galaxy_region`` with ``other_mask`` also excluded.

    ``degree="auto"`` selects the polynomial degree by block cross-validation.
    Returns the sky model and the selection info."""
    sky_pixels = ~(galaxy_region | other_mask)
    sel = {"chosen_degree": degree}
    if degree == "auto":
        sel = select_sky_degree(img, sky_pixels)
    model = fit_polynomial_sky(img, sky_pixels, degree=sel["chosen_degree"])
    if check:
        model.bkg2d_check = background2d_check(img, ~sky_pixels, model.sky)
    return model, sel
