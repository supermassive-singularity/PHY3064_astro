"""Block-averaging of the prepared image for the sector and 2D estimators.

Stacking interpolation correlates neighbouring pixels, so the naive error of
a b x b block mean (sigma / b) is too small. The correction factor is
measured on blank sky, as the ratio of the observed scatter of block means to
sigma_pix / sqrt(N). Binned errors are then multiplied by it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.stats import sigma_clipped_stats

from . import config
from .geometry import elliptical_radius


@dataclass
class BinnedImage:
    factor: int
    data: np.ndarray  # mean of good pixels per block (2D, NaN where bad)
    error: np.ndarray  # 1-sigma of the block mean, correlation-corrected
    xi: np.ndarray  # arcmin, block centre
    eta: np.ndarray
    n_good: np.ndarray
    good: np.ndarray  # bool: block usable
    corr_factor: float
    channels: dict  # optional binned R, G, B (sky-subtracted)


def _blocks(a, b):
    ny, nx = (a.shape[0] // b) * b, (a.shape[1] // b) * b
    return a[:ny, :nx].reshape(ny // b, b, nx // b, b)


def block_mean(a, good, b):
    num = _blocks(np.where(good, a, 0.0), b).sum(axis=(1, 3))
    n = _blocks(good.astype(np.int32), b).sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / n, n


def galaxy_region(prep, scale: float = 1.2) -> np.ndarray:
    m31 = config.M31
    r = elliptical_radius(prep.xi, prep.eta, m31.pa_deg, m31.axis_ratio)
    return r <= scale * m31.major_arcmin / 2 / 60.0


def correlation_factor(prep, b: int) -> float:
    """Observed scatter of b x b sky block means divided by sigma / sqrt(N)."""
    sky = ~prep.mask & ~galaxy_region(prep)
    m, n = block_mean(prep.data, sky, b)
    full = n == b * b
    _, _, std_blocks = sigma_clipped_stats(m[full])
    _, _, std_pix = sigma_clipped_stats(prep.data[sky])
    return float(std_blocks / (std_pix / b))


class BlockEvaluator:
    """Evaluate a model as the *block average* (GALFIT eq. 4, Peng et al. 2002).

    Far from the nucleus the profile is nearly linear across a block, so
    sampling the block centre suffices. Within ``r_os`` arcmin of the centre
    the block is integrated on an s x s sub-grid, following GALFIT's
    distance-dependent oversampling and IMFIT's pixel subsampling. The
    sub-grid offsets come from the local Jacobian of (xi, eta) between
    neighbouring blocks, so the WCS (incl. SIP) is respected.

    Added after verification check V-23/V-27 found that block-centre
    evaluation biases the bulge parameters (Jensen's inequality for a convex
    profile) by several times their statistical errors."""

    def __init__(self, bi: "BinnedImage", r_os: float = 10.0, s: int | None = None):
        self.bi = bi
        s = s or bi.factor
        r = np.hypot(bi.xi, bi.eta)
        self.os = r < r_os
        u = (np.arange(s) + 0.5) / s - 0.5  # sub-positions in units of one block
        dxi_dc, dxi_dr = np.gradient(bi.xi, axis=1), np.gradient(bi.xi, axis=0)
        de_dc, de_dr = np.gradient(bi.eta, axis=1), np.gradient(bi.eta, axis=0)
        uc, ur = np.meshgrid(u, u)
        uc, ur = uc.ravel(), ur.ravel()
        o = self.os
        self.xi_sub = bi.xi[o][:, None] + uc * dxi_dc[o][:, None] + ur * dxi_dr[o][:, None]
        self.eta_sub = bi.eta[o][:, None] + uc * de_dc[o][:, None] + ur * de_dr[o][:, None]
        self.s = s

    def __call__(self, model_fn, prm) -> np.ndarray:
        m = model_fn(self.bi.xi, self.bi.eta, prm)
        if self.os.any():
            m[self.os] = model_fn(self.xi_sub, self.eta_sub, prm).mean(axis=1)
        return m


def bin_prepared(prep, b: int = 8, min_good_frac: float = 0.5,
                 exclude: tuple[str, ...] = (), with_channels: bool = False) -> BinnedImage:
    m = np.zeros(prep.data.shape, bool)
    for k, v in prep.masks.items():
        if k not in exclude:
            m |= v
    good_px = ~m & np.isfinite(prep.data)
    data, n = block_mean(prep.data, good_px, b)
    var, _ = block_mean(prep.error.astype(np.float64) ** 2, good_px, b)
    cf = correlation_factor(prep, b)
    with np.errstate(invalid="ignore", divide="ignore"):
        err = np.sqrt(var / n) * cf
    xi, _ = block_mean(prep.xi * 60.0, np.ones_like(good_px), b)
    eta, _ = block_mean(prep.eta * 60.0, np.ones_like(good_px), b)
    good = n >= min_good_frac * b * b
    data = np.where(good, data, np.nan)
    chans = {}
    if with_channels:
        for k in ("R", "G", "B"):
            if k in prep.channels:
                chans[k] = np.where(good, block_mean(prep.channels[k], good_px, b)[0], np.nan)
    return BinnedImage(b, data, err, xi, eta, n, good, cf, chans)
