"""Empirical star measurements: PSF FWHM, astrometric check, mask radii.

* PSF FWHM: an astropy ``Gaussian2D + Const2D`` is fitted to isolated
  catalogue stars that are well below saturation. The median FWHM is reused
  later for detection kernels and, in the 2D inversion, as the PSF K.
* Astrometry check: ``photutils.centroids.centroid_sources`` with
  ``centroid_2dg`` is run at the catalogue positions. The median offset
  validates the WCS and the catalogue source.
* Mask radius vs magnitude: the stacked radial profile of stars in each
  magnitude bin is measured. The radius where the profile falls below
  k x sky RMS is found, then log10 r = a + b m is fitted. This follows the
  magnitude-dependent bright-star masks used in survey pipelines.
"""

from __future__ import annotations

import warnings

import numpy as np
from astropy.modeling import fitting, models
from astropy.stats import sigma_clipped_stats
from astropy.table import Table
from photutils.centroids import centroid_2dg, centroid_sources

GAUSS_SIGMA_TO_FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))


def _isolated(tab: Table, min_sep_px: float) -> np.ndarray:
    xy = np.column_stack([tab["x"], tab["y"]])
    from scipy.spatial import cKDTree

    d, _ = cKDTree(xy).query(xy, k=2)
    return d[:, 1] > min_sep_px


def _cutout(img, x, y, half):
    xi, yi = int(round(x)), int(round(y))
    ny, nx = img.shape
    if xi - half < 0 or yi - half < 0 or xi + half >= nx or yi + half >= ny:
        return None, None, None
    sl = (slice(yi - half, yi + half + 1), slice(xi - half, xi + half + 1))
    return img[sl], xi - half, yi - half


def estimate_fwhm(img: np.ndarray, tab: Table, saturation: float,
                  bad: np.ndarray | None = None, n_max: int = 80,
                  half: int = 7) -> dict:
    """Median FWHM (px) from Gaussian2D fits to isolated unsaturated stars."""
    sel = _isolated(tab, 30.0)
    fitter = fitting.TRFLSQFitter()
    fwhms, ells = [], []
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    for row in tab[sel]:
        cut, _, _ = _cutout(img, row["x"], row["y"], half)
        if cut is None or (bad is not None and _cutout(bad, row["x"], row["y"], half)[0].any()):
            continue
        peak = cut.max()
        bkg = np.median(np.concatenate([cut[0], cut[-1], cut[:, 0], cut[:, -1]]))
        amp = peak - bkg
        # avoid non-linear / saturated cores: amplitude above background must stay
        # below half of the headroom between the local background and saturation
        # (found by the DSS2 validation, where the background is 1/3 of the ceiling)
        if amp > 0.5 * (saturation - bkg):
            continue
        if amp < 20 * np.std(cut[0]):  # need decent S/N
            continue
        g = models.Gaussian2D(amp, 0, 0, 1.2, 1.2) + models.Const2D(bkg)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = fitter(g, xx, yy, cut)
        sx, sy = abs(fit.x_stddev_0.value), abs(fit.y_stddev_0.value)
        if not (0.3 < sx < 6 and 0.3 < sy < 6):
            continue
        fwhms.append(GAUSS_SIGMA_TO_FWHM * np.sqrt(sx * sy))
        ells.append(1 - min(sx, sy) / max(sx, sy))
        if len(fwhms) >= n_max:
            break
    fwhms = np.array(fwhms)
    if fwhms.size < 5:
        raise RuntimeError("Too few stars for a FWHM estimate")
    _, med, std = sigma_clipped_stats(fwhms)
    return {"fwhm_px": float(med), "fwhm_std_px": float(std), "n_stars": int(fwhms.size),
            "ellipticity": float(np.median(ells))}


def astrometric_offsets(img: np.ndarray, tab: Table, box_size: int = 11,
                        mag_range=(8.5, 13.0), n_max: int = 300) -> dict:
    """Centroid catalogue stars and return pixel offsets (measured - WCS)."""
    m = (tab["mag"] > mag_range[0]) & (tab["mag"] < mag_range[1]) & _isolated(tab, 20.0)
    t = tab[m][:n_max]
    half = box_size // 2 + 1
    ny, nx = img.shape
    keep = (t["x"] > half) & (t["x"] < nx - half) & (t["y"] > half) & (t["y"] < ny - half)
    t = t[keep]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xc, yc = centroid_sources(img, t["x"], t["y"], box_size=box_size,
                                  centroid_func=centroid_2dg)
    dx, dy = xc - t["x"], yc - t["y"]
    ok = np.isfinite(dx) & np.isfinite(dy) & (np.hypot(dx, dy) < box_size / 2)
    dr = np.hypot(dx[ok], dy[ok])
    return {"n": int(ok.sum()), "median_dx_px": float(np.median(dx[ok])),
            "median_dy_px": float(np.median(dy[ok])), "median_dr_px": float(np.median(dr)),
            "p90_dr_px": float(np.percentile(dr, 90))}


def _radial_profile(cut: np.ndarray, x0: float, y0: float, rmax: int) -> np.ndarray:
    yy, xx = np.indices(cut.shape)
    r = np.hypot(xx - x0, yy - y0).astype(int).ravel()
    v = cut.ravel()
    sel = r <= rmax
    s = np.bincount(r[sel], weights=v[sel], minlength=rmax + 1)
    n = np.bincount(r[sel], minlength=rmax + 1)
    return s / np.maximum(n, 1)


def calibrate_mask_radii(img: np.ndarray, tab: Table, sky_rms: float, k: float = 0.25,
                         r_out: int = 90, bin_width: float = 1.0,
                         r_bounds=(4.0, 90.0), min_stars: int = 3) -> dict:
    """Fit log10 r_mask = a + b * mag from stacked stellar radial profiles.

    For each star the local background is the sigma-clipped median in an
    annulus at [r_out, r_out + 15] px. Each magnitude bin is median-stacked,
    and the radius is the first one where the stacked profile drops below
    k * sky_rms per pixel.
    """
    half = r_out + 15
    profiles, mags = [], []
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    ann = (np.hypot(xx, yy) >= r_out) & (np.hypot(xx, yy) <= r_out + 15)
    for row in tab[_isolated(tab, 25.0)]:
        cut, x0, y0 = _cutout(img, row["x"], row["y"], half)
        if cut is None:
            continue
        _, bkg, _ = sigma_clipped_stats(cut[ann])
        profiles.append(_radial_profile(cut - bkg, row["x"] - x0, row["y"] - y0, r_out))
        mags.append(row["mag"])
    profiles, mags = np.array(profiles), np.array(mags)

    edges = np.arange(np.floor(mags.min()), np.ceil(mags.max()) + bin_width, bin_width)
    centres, radii = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (mags >= lo) & (mags < hi)
        if sel.sum() < min_stars:
            continue
        prof = np.median(profiles[sel], axis=0)
        below = np.nonzero(prof < k * sky_rms)[0]
        if below.size == 0:
            continue
        centres.append(0.5 * (lo + hi))
        radii.append(max(below[0], 1))
    centres, radii = np.array(centres), np.array(radii, dtype=float)
    if centres.size < 2:
        raise RuntimeError("Not enough magnitude bins to calibrate mask radii")
    b, a = np.polyfit(centres, np.log10(radii), 1)
    return {"a": float(a), "b": float(b), "k_sigma": k, "r_bounds": tuple(r_bounds),
            "bin_mag": centres.tolist(), "bin_radius_px": radii.tolist()}


def mask_radius(mag, calib: dict, scale: float = 1.5) -> np.ndarray:
    """Mask radius (px) for magnitude ``mag`` from ``calibrate_mask_radii``."""
    r = scale * 10 ** (calib["a"] + calib["b"] * np.asarray(mag))
    return np.clip(r, *calib["r_bounds"])
