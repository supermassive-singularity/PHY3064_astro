"""Diagnostic figures for the preparation step."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from astropy.visualization import AsinhStretch, ImageNormalize, PercentileInterval  # noqa: E402

from . import config  # noqa: E402
from .geometry import elliptical_radius  # noqa: E402


def _norm(img, pct=99.5, a=0.02):
    return ImageNormalize(img, interval=PercentileInterval(pct), stretch=AsinhStretch(a))


def plot_preparation(prep, raw: np.ndarray, out_path):
    """Six panels: raw, masks, sky, sky-subtracted + literature ellipse,
    sky residual histogram, star-mask calibration."""
    fig, ax = plt.subplots(2, 3, figsize=(15, 13), constrained_layout=True)
    kw = dict(origin="lower", cmap="gray")

    ax[0, 0].imshow(raw, norm=_norm(raw), **kw)
    ax[0, 0].set_title(f"Raw {prep.channel} (ADU, asinh)")

    ax[0, 1].imshow(prep.data, norm=_norm(prep.data), **kw)
    overlay = np.zeros(prep.data.shape + (4,))
    colours = {"stars": (1, 0, 0), "sources": (1, 0.6, 0), "companions": (0, 0.6, 1),
               "saturated": (1, 0, 1), "edge": (0.5, 0.5, 0.5), "coverage": (0.5, 0.5, 0.5)}
    for k, c in colours.items():
        m = prep.masks.get(k)
        if m is not None:
            overlay[m] = (*c, 0.55)
    ax[0, 1].imshow(overlay, origin="lower")
    ax[0, 1].set_title("Masks: stars (red), sources (orange), companions (blue)")

    im = ax[0, 2].imshow(prep.sky, origin="lower", cmap="viridis")
    sky_px = prep.meta["sky"]
    ax[0, 2].contour(_galaxy_region(prep, sky_px["galaxy_mask_scale_D25"]),
                     levels=[0.5], colors="w", linewidths=1)
    fig.colorbar(im, ax=ax[0, 2], shrink=0.7, label="ADU")
    ax[0, 2].set_title("Sky model (white: excluded galaxy region)")

    ax[1, 0].imshow(prep.data, norm=_norm(prep.data, 99.8, 0.005), **kw)
    lit_q = np.cos(np.deg2rad(config.M31_INCLINATION_DEG))
    r_disc = elliptical_radius(prep.xi, prep.eta, config.M31_PA_DEG, lit_q) * 60  # arcmin
    ax[1, 0].contour(r_disc, levels=[20, 40, 60, 80], colors="c", linewidths=0.8)
    ax[1, 0].plot(*prep.center_xy, "r+", ms=12)
    ax[1, 0].set_title("Sky-subtracted; literature disc ellipses\n"
                       "(PA 38°, i 77°, R = 20/40/60/80')")

    res = (prep.data[~prep.mask & ~_galaxy_region(prep, sky_px["galaxy_mask_scale_D25"])])
    rms = prep.meta["noise"]["sky_rms_adu"]
    ax[1, 1].hist(res, bins=np.linspace(-6 * rms, 6 * rms, 121), histtype="step", color="k")
    ax[1, 1].axvline(0, color="r")
    ax[1, 1].set_xlabel("sky-subtracted value on sky pixels (ADU)")
    ax[1, 1].set_title(f"Sky residuals: median {np.median(res):.2f}, rms {rms:.2f} ADU")

    cal = prep.meta["star_mask_calibration"]
    mags = np.array(cal["bin_mag"])
    ax[1, 2].plot(mags, cal["bin_radius_px"], "ko", label=f"{cal['k_sigma']}σ radius per bin")
    mm = np.linspace(mags.min() - 0.5, mags.max() + 0.5, 50)
    ax[1, 2].plot(mm, 10 ** (cal["a"] + cal["b"] * mm), "b-", label="log-linear fit")
    ax[1, 2].set_yscale("log")
    ax[1, 2].set_xlabel(f"{prep.meta['catalog']['band']} mag")
    ax[1, 2].set_ylabel("radius (px)")
    ax[1, 2].legend()
    ax[1, 2].set_title("Star-mask radius calibration")

    for a in ax.flat[:4]:
        a.set_xticks([]), a.set_yticks([])
    fig.suptitle(f"{prep.meta['file']}  channel {prep.channel}", fontsize=10)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def _galaxy_region(prep, scale):
    m31 = config.M31
    r = elliptical_radius(prep.xi, prep.eta, m31.pa_deg, m31.axis_ratio)
    return r <= scale * m31.major_arcmin / 2 / 60.0
