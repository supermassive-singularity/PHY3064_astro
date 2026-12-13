"""Estimator 1: elliptical isophote fitting (Jedrzejewski 1987, photutils).

``photutils.isophote.Ellipse.fit_image`` is run on the masked, sky-subtracted
image. The workflow follows the photutils isophote guide. Masked pixels
(stars, compact sources, companions) count as flagged sample points.
Sigma-clipping (``n_clip``, ``sclip``) rejects residual outliers along each
ellipse, as in the guide's example 2.

Choices:
* The centre is fixed on the refined nucleus (``fix_center=True``). The
  photutils centerer ignores masks, and M31's dust lanes pull a free centre
  off the nucleus at large radii.
* Geometric growth (``step=0.1``) starts from ``sma0`` and runs inwards and
  outwards. Growth stops where the fraction of good points drops below
  ``fflag`` or the gradient error exceeds ``maxgerr``.
* Photutils angles (radians, counter-clockwise from +x) are converted to sky
  PA (east of north) with the WCS at the nucleus.
* Inclination from the axis ratio q = 1 - eps uses Hubble (1926): thin disc
  (q0 = 0) and q0 = 0.2.

The summary uses the disc-dominated range (default 30'-75' semi-major axis).
Beyond 0.88 deg, Barmby et al. (2006) fixed the ellipse shape because the
fit becomes unstable. The scatter of eps and PA across that range is
reported as a systematic uncertainty, because spiral arms and dust dominate
the error budget rather than photon noise. A change of PA and eps with
radius is the signature of a warp or of the bulge-to-disc transition
(Chemin et al. 2009).
"""

from __future__ import annotations

import warnings

import numpy as np
from astropy.table import Table
from photutils.isophote import Ellipse, EllipseGeometry, build_ellipse_model

from .geometry import inclination_from_axis_ratio, pixel_angle_to_sky_pa, sky_pa_to_pixel_angle
from . import config


def fit_isophotes(prep, sma0_arcmin: float = 10.0, minsma_px: float = 3.0,
                  maxsma_arcmin: float = 95.0, step: float = 0.1, pa0_sky: float | None = None,
                  eps0: float = 0.5, n_clip: int = 3, sclip: float = 3.0, fflag: float = 0.5,
                  maxgerr: float = 0.5, exclude: tuple[str, ...] = ()) -> tuple[Table, object]:
    """Fit isophotes and return (table, IsophoteList)."""
    data = prep.masked(exclude=exclude)
    x0, y0 = prep.center_xy
    scale = prep.pixscale_arcsec / 60.0  # arcmin per pixel
    if pa0_sky is None:  # data-driven start from flux-weighted moments
        pa0_sky = prep.meta.get("moments_pa_deg", config.M31_PA_DEG)
    pa0_pix = sky_pa_to_pixel_angle(prep.wcs, *prep.wcs.pixel_to_world_values(x0, y0), pa0_sky)
    # photutils returns an empty list when the *first* isophote fails ("initial
    # guesses too far off"). Retry from alternative starts, as the photutils docs
    # advise. Found by verification V-21 (noisy disc, PA started 10 deg off).
    attempts = [(sma0_arcmin, eps0), (2 * sma0_arcmin, eps0), (sma0_arcmin, 0.6),
                (0.5 * sma0_arcmin, eps0), (2 * sma0_arcmin, 0.6)]
    isolist, used = [], None
    for s0_am, e0 in attempts:
        sma0 = s0_am / scale
        geom = EllipseGeometry(x0=x0, y0=y0, sma=sma0, eps=e0, pa=np.deg2rad(pa0_pix))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            isolist = Ellipse(data, geometry=geom).fit_image(
                sma0=sma0, minsma=minsma_px, maxsma=maxsma_arcmin / scale, step=step,
                sclip=sclip, n_clip=n_clip, fflag=fflag, maxgerr=maxgerr, fix_center=True)
        if len(isolist):
            used = (s0_am, e0)
            break
    if not len(isolist):
        raise RuntimeError(f"isophote fit failed from all starts {attempts}")
    t = isolist.to_table()
    t.meta["start_used"] = {"sma0_arcmin": used[0], "eps0": used[1]}
    t["sma_px"] = np.asarray(isolist.sma)
    t["sma_arcmin"] = t["sma_px"] * scale
    t["sma_kpc"] = t["sma_arcmin"] * config.KPC_PER_ARCMIN
    t["eps"] = np.asarray(isolist.eps)
    t["eps_err"] = np.asarray(isolist.ellip_err)
    pa_pix = np.rad2deg(np.asarray(isolist.pa)) % 180.0
    t["pa_pix_deg"] = pa_pix
    t["pa_sky_deg"] = pixel_angle_to_sky_pa(prep.wcs, x0, y0, pa_pix)
    t["pa_err_deg"] = np.rad2deg(np.asarray(isolist.pa_err))
    q = 1.0 - t["eps"]
    t["q"] = q
    t["incl_thin_deg"] = inclination_from_axis_ratio(q)
    t["incl_q0_0.2_deg"] = inclination_from_axis_ratio(q, 0.2)
    t["intens"] = np.asarray(isolist.intens)
    t["int_err"] = np.asarray(isolist.int_err)
    t["stop_code"] = np.asarray(isolist.stop_code)
    t["n_flag"] = np.asarray([iso.n_flag for iso in isolist])
    t["a4"] = np.asarray(isolist.a4)
    t["b4"] = np.asarray(isolist.b4)
    t.meta["pa0_sky_start"] = pa0_sky
    return t, isolist


def summarise_isophotes(t: Table, disc_range_arcmin=(30.0, 75.0)) -> dict:
    """Median and scatter of eps, PA and i over converged disc isophotes."""
    sel = ((t["sma_arcmin"] >= disc_range_arcmin[0]) & (t["sma_arcmin"] <= disc_range_arcmin[1])
           & (t["stop_code"] == 0) & np.isfinite(t["eps"]))
    if sel.sum() == 0:
        sel = (t["sma_arcmin"] >= disc_range_arcmin[0]) & np.isfinite(t["eps"])
    s = t[sel]
    pa = np.asarray(s["pa_sky_deg"])
    # angles near the 0/180 wrap: unwrap about the median
    pa = (pa - np.median(pa) + 90) % 180 - 90 + np.median(pa)
    q = 1 - np.median(s["eps"])
    return {
        "method": "photutils.isophote.Ellipse (Jedrzejewski 1987)",
        "disc_range_arcmin": list(disc_range_arcmin), "n_isophotes": int(sel.sum()),
        "n_converged_total": int((t["stop_code"] == 0).sum()), "n_total": len(t),
        "max_sma_arcmin": float(t["sma_arcmin"].max()),
        "pa_deg": float(np.median(pa)), "pa_scatter_deg": float(np.std(pa)),
        "eps": float(np.median(s["eps"])), "eps_scatter": float(np.std(s["eps"])),
        "q": float(q),
        "incl_thin_deg": float(inclination_from_axis_ratio(q)),
        "incl_q0_0.2_deg": float(inclination_from_axis_ratio(q, 0.2)),
        "incl_scatter_deg": float(np.std(s["incl_thin_deg"])),
    }


def model_image(shape, isolist):
    """``build_ellipse_model`` (for residual maps)."""
    return build_ellipse_model(shape, isolist)
