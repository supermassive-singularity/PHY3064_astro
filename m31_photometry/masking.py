"""Pixel masks. Each is a boolean array where True means exclude the pixel.

Kept separate so that later estimators can choose which to apply (e.g. the
octant analysis may want HII regions unmasked). ``MASK_BITS`` defines the
bit-packed form written to the MASK extension of the prepared FITS.
"""

from __future__ import annotations

import numpy as np
from astropy.convolution import convolve
from astropy.table import Table
from photutils.background import Background2D, MedianBackground
from photutils.segmentation import (SourceCatalog, detect_sources, detect_threshold,
                                    make_2dgaussian_kernel)
from photutils.utils import circular_footprint

from .config import EllipticalObject
from .geometry import elliptical_radius, tangent_plane_offsets

MASK_BITS = {"coverage": 1, "edge": 2, "stars": 4, "companions": 8,
             "sources": 16, "saturated": 32}


def edge_mask(shape, width: int = 10) -> np.ndarray:
    m = np.zeros(shape, bool)
    if width > 0:
        m[:width], m[-width:], m[:, :width], m[:, -width:] = True, True, True, True
    return m


def saturation_mask(channels: dict[str, np.ndarray], level: float,
                    grow: int = 3) -> np.ndarray:
    """Pixels at or above ``level`` ADU in any colour channel, then dilated."""
    from scipy.ndimage import binary_dilation

    m = np.zeros(next(iter(channels.values())).shape, bool)
    for k in ("R", "G", "B"):
        if k in channels:
            m |= channels[k] >= level
    return binary_dilation(m, iterations=grow) if m.any() else m


def star_mask(tab: Table, shape, radii_px: np.ndarray) -> np.ndarray:
    """Union of circles at catalogue positions with per-star radius."""
    ny, nx = shape
    m = np.zeros(shape, bool)
    for x, y, r in zip(tab["x"], tab["y"], radii_px):
        r = float(r)
        x0, x1 = max(int(x - r), 0), min(int(x + r) + 2, nx)
        y0, y1 = max(int(y - r), 0), min(int(y + r) + 2, ny)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        m[y0:y1, x0:x1] |= (xx - x) ** 2 + (yy - y) ** 2 <= r * r
    return m


def object_ellipse_mask(xi_map, eta_map, obj: EllipticalObject, ra0, dec0,
                        scale: float = 1.0) -> np.ndarray:
    """Ellipse of ``scale`` x the object's D25 size, from sky-offset maps
    (xi, eta) that are computed about (ra0, dec0)."""
    cx, cy = tangent_plane_offsets(obj.ra, obj.dec, ra0, dec0)
    r = elliptical_radius(xi_map - cx, eta_map - cy, obj.pa_deg, obj.axis_ratio)
    return r <= scale * obj.major_arcmin / 2 / 60.0


def residual_source_mask(img: np.ndarray, base_mask: np.ndarray, fwhm_px: float,
                         box_size: int = 32, n_sigma: float = 1.5, n_pixels: int = 10,
                         max_area: int = 3000, max_sigma_fwhm: float = 2.0,
                         dilate_fwhm: float = 1.5,
                         protect: np.ndarray | None = None):
    """Compact sources not in the catalogue (faint stars, clusters, HII
    regions, background galaxies), detected on a high-pass image.

    The galaxy is removed with a ``Background2D`` mesh model (box_size px).
    Sources are found with the photutils segmentation recipe: convolve with
    a Gaussian kernel of the PSF FWHM, then threshold at 1.5 x the local
    *unconvolved* background RMS with n_pixels=10. These are the photutils
    segmentation guide defaults. Smoothing lowers the noise about 5x for a
    3 px FWHM, so this is roughly a 7 sigma cut in the convolved image.

    Some segments are not compact sources and are discarded:
    * those larger than ``max_area`` px;
    * those whose second-moment ``semimajor_sigma`` (photutils
      ``SourceCatalog``) exceeds ``max_sigma_fwhm`` x FWHM, i.e. elongated
      high-pass residuals of the steep bulge/disc gradient;
    * those whose centroid lies in ``protect`` (bool image; the inner bulge,
      where the mesh cannot follow the steep profile and the high-pass image
      leaves chains of spurious segments along the major axis). Catalogue
      stars are still masked there.

    The remaining segment mask is dilated with
    ``make_source_mask(footprint=circular_footprint(...))``.
    """
    bkg = Background2D(img, box_size, mask=base_mask, filter_size=(3, 3),
                       bkg_estimator=MedianBackground(), exclude_percentile=50.0)
    hp = img - bkg.background
    kernel = make_2dgaussian_kernel(fwhm_px, size=2 * int(2 * fwhm_px) + 1)
    conv = convolve(hp, kernel, mask=base_mask, nan_treatment="fill", fill_value=0.0)
    thr = detect_threshold(conv, n_sigma, background=0.0,
                           error=bkg.background_rms, mask=base_mask)
    segm = detect_sources(conv, thr, n_pixels=n_pixels, mask=base_mask)
    if segm is None:
        return np.zeros(img.shape, bool), bkg
    cat = SourceCatalog(hp, segm)
    extended = np.asarray(cat.semimajor_sigma.value) > max_sigma_fwhm * fwhm_px
    drop = np.union1d(segm.labels[segm.areas > max_area], cat.labels[extended])
    if protect is not None:
        xc = np.clip(np.round(cat.xcentroid).astype(int), 0, img.shape[1] - 1)
        yc = np.clip(np.round(cat.ycentroid).astype(int), 0, img.shape[0] - 1)
        drop = np.union1d(drop, cat.labels[protect[yc, xc]])
    drop = drop[drop > 0]
    if drop.size:
        segm.remove_labels(drop)
    r = max(1, int(np.ceil(dilate_fwhm * fwhm_px)))
    return segm.make_source_mask(footprint=circular_footprint(r)), bkg


def pack_masks(masks: dict[str, np.ndarray]) -> np.ndarray:
    out = np.zeros(next(iter(masks.values())).shape, np.uint16)
    for name, m in masks.items():
        out |= (m.astype(np.uint16) * MASK_BITS[name])
    return out
