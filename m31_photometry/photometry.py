"""Photometric calibration against Gaia DR3 XP synthetic photometry.

Standard stars: Gaia DR3 synthetic Johnson-Kron-Cousins B and V magnitudes
from XP spectra (Gaia Collaboration, Montegriffo et al. 2023; VizieR
I/360/syntphot), cached in ``fits_data/gaia/<stem>_gaiadr3_syntphot.ecsv``.

Method (the photutils aperture-photometry docs; transformation as in
Landolt 1992):

1. Aperture photometry in r = 4 FWHM, with the local background as the
   sigma-clipped median of an annulus at 8 FWHM + (4..14) px, with other sources
   masked (``ApertureStats(mask=...)``).
2. Aperture correction to r = 8 FWHM from bright isolated stars, by the growth-
   curve method (Stetson 1990). The correction is a smooth function of position
   (``aperture_correction_map``) because the PSF wings, and the background under
   stars near M31, change across the field. A single global factor left a
   position-dependent residual of a few per cent (validation L-09G4). That residual
   was first misread as vignetting; the sky shows no such response variation.
3. Per channel, a sigma-clipped linear transformation
       m_std - m_inst = ZP + k (B - V)
   for G -> V and B -> B.
4. For extended sources the colour is solved self-consistently from the B and
   G channels:
       (B - V) = [dm_inst + ZP_B - ZP_G] / (1 - k_B + k_G),
   where dm_inst = m_inst,B - m_inst,G.

Surface brightness: mu = -2.5 log10(I / Omega_pix) + ZP + k (B - V), in
mag arcsec^-2. Galactic foreground extinction comes from the IRSA DUST
service (Schlafly & Finkbeiner 2011 recalibration of SFD98).
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
from astropy.modeling import fitting, models
from astropy.stats import SigmaClip, sigma_clip
from astropy.table import Table
from photutils.aperture import ApertureStats, CircularAnnulus, CircularAperture

from . import config

log = logging.getLogger(__name__)


def load_syntphot(stem: str) -> Table:
    f = config.GAIA_CACHE_DIR / f"{stem}_gaiadr3_syntphot.ecsv"
    t = Table.read(f)
    t = t[np.isfinite(t["Bmag"]) & np.isfinite(t["Vmag"])]
    return t


def _isolated(x, y, min_sep):
    from scipy.spatial import cKDTree

    d, _ = cKDTree(np.column_stack([x, y])).query(np.column_stack([x, y]), k=2)
    return d[:, 1] > min_sep


def measure_star_fluxes(prep, stars: Table, fwhm: float, exclude_region: np.ndarray,
                        neighbours: Table | None = None, contam_dmag: float = 3.0) -> Table:
    """Aperture fluxes in each colour channel for isolated, unsaturated stars
    outside ``exclude_region``. A star is rejected if ``neighbours`` (a deeper
    catalogue with x, y and mag) holds a star within the large aperture that
    is less than ``contam_dmag`` fainter. That keeps contamination of the
    flux below about 6%, and in practice far less because most such stars lie
    near the aperture edge."""
    x, y = prep.wcs.world_to_pixel_values(stars["RA_ICRS"], stars["DE_ICRS"])
    ny, nx = prep.data.shape
    r_ap, r_big = 4.0 * fwhm, 8.0 * fwhm
    r_in, r_out = r_big + 4.0, r_big + 14.0
    edge = r_out + 2
    ok = (x > edge) & (x < nx - edge) & (y > edge) & (y < ny - edge)
    xi, yi = np.round(x).astype(int).clip(0, nx - 1), np.round(y).astype(int).clip(0, ny - 1)
    ok &= ~exclude_region[yi, xi] & ~prep.masks["saturated"][yi, xi] & ~prep.masks["companions"][yi, xi]
    if neighbours is not None:
        from scipy.spatial import cKDTree

        nx_, ny_, nm = (np.asarray(neighbours[c], float) for c in ("x", "y", "mag"))
        tree = cKDTree(np.column_stack([nx_, ny_]))
        vmag = np.asarray(stars["Vmag"], float)
        for i in np.nonzero(ok)[0]:
            idx = [j for j in tree.query_ball_point([x[i], y[i]], r_big)
                   if np.hypot(nx_[j] - x[i], ny_[j] - y[i]) > 1.5]
            if any(nm[j] < vmag[i] + contam_dmag for j in idx):
                ok[i] = False
    else:
        ok &= _isolated(x, y, r_out)
    t = stars[ok]
    pos = np.column_stack([x[ok], y[ok]])
    out = Table({"x": pos[:, 0], "y": pos[:, 1], "V": np.asarray(t["Vmag"], float),
                 "B": np.asarray(t["Bmag"], float)})
    sc = SigmaClip(sigma=3.0, maxiters=10)
    ann = CircularAnnulus(pos, r_in, r_out)
    bkg_mask = np.zeros(prep.data.shape, bool)
    for k in ("stars", "sources", "companions", "saturated"):
        if k in prep.masks:
            bkg_mask |= prep.masks[k]
    for ch in ("G", "B", "R"):
        if ch not in prep.channels:
            continue
        d = prep.channels[ch]
        # Mask other sources (catalogue stars, detected sources, companions) in the
        # background annulus, as in the photutils aperture docs. Unmasked neighbours
        # beyond the 25 px isolation radius raised the annulus by about 1 ADU/px. That
        # removed a fixed flux from every star and produced a spurious magnitude trend
        # (validation L-09G3; first suspected to be detector non-linearity).
        bkg = ApertureStats(d, ann, sigma_clip=sc, mask=bkg_mask).median
        for tag, r in (("ap", r_ap), ("big", r_big)):
            st = ApertureStats(d, CircularAperture(pos, r), local_bkg=bkg)
            out[f"flux_{ch}_{tag}"] = np.asarray(st.sum, float)
        out[f"peak_{ch}"] = np.asarray(ApertureStats(d, CircularAperture(pos, 2.0)).max, float)
    return out


def aperture_correction(t: Table, ch: str, n_bright: int = 40) -> tuple[float, float]:
    """Global median flux ratio big/ap for the brightest stars (curve of growth)."""
    good = (t[f"flux_{ch}_ap"] > 0) & (t[f"flux_{ch}_big"] > 0)
    tb = t[good]
    tb.sort("V")
    ratio = tb[f"flux_{ch}_big"][:n_bright] / tb[f"flux_{ch}_ap"][:n_bright]
    c = sigma_clip(ratio, sigma=3)
    return float(np.ma.median(c)), float(np.ma.std(c) / np.sqrt(c.count()))


def aperture_correction_map(t: Table, ch: str, shape, n_bright: int = 150,
                            degrees=(0, 1, 2), n_folds: int = 5, seed: int = 0) -> tuple[np.ndarray, dict]:
    """Position-dependent aperture correction (growth-curve method, Stetson 1990).

    For the ``n_bright`` brightest stars, the ratio flux(8 FWHM) / flux(4 FWHM) is
    modelled as a sigma-clipped ``Polynomial2D`` in normalised frame coordinates.
    The degree is chosen by k-fold cross-validation: the lowest degree within 5% of
    the best held-out RMS (Stone 1974). Degree 0 is the global correction.
    Returns the correction for every star in ``t`` and the fit info."""
    ny, nx = shape
    u_all = 2 * np.asarray(t["x"], float) / (nx - 1) - 1
    v_all = 2 * np.asarray(t["y"], float) / (ny - 1) - 1
    good = np.asarray((t[f"flux_{ch}_ap"] > 0) & (t[f"flux_{ch}_big"] > 0))
    order = np.argsort(np.asarray(t["V"], float))
    idx = [i for i in order if good[i]][:n_bright]
    u, v = u_all[idx], v_all[idx]
    ratio = np.asarray(t[f"flux_{ch}_big"][idx] / t[f"flux_{ch}_ap"][idx], float)
    fitter = fitting.FittingWithOutlierRemoval(fitting.LinearLSQFitter(), sigma_clip, niter=5, sigma=3.0)

    def fit(deg, sel):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m, _ = fitter(models.Polynomial2D(deg), u[sel], v[sel], ratio[sel])
        return m

    rng = np.random.default_rng(seed)
    fold = rng.integers(0, n_folds, len(idx))
    cv = {}
    for deg in degrees:
        res = []
        for k in range(n_folds):
            m = fit(deg, fold != k)
            r = ratio[fold == k] - m(u[fold == k], v[fold == k])
            res.append(r)
        r = sigma_clip(np.concatenate(res), sigma=3)
        cv[deg] = float(np.sqrt(np.ma.mean(r**2)))
    best = min(cv.values())
    deg = min(d for d, s in cv.items() if s <= 1.05 * best)
    model = fit(deg, np.ones(len(idx), bool))
    corr = model(u_all, v_all)
    info = {"degree": deg, "cv_rms_by_degree": cv, "n_stars": len(idx),
            "range": [float(np.min(corr)), float(np.max(corr))], "median": float(np.median(corr)),
            "coeffs": dict(zip(model.param_names, map(float, model.parameters)))}
    return np.asarray(corr, float), info


def fit_transformation(t: Table, ch: str, band: str, apcorr) -> dict:
    """m_std - m_inst = ZP + k (B - V), sigma-clipped linear least squares."""
    f = t[f"flux_{ch}_ap"] * apcorr
    good = f > 0
    m_inst = -2.5 * np.log10(f[good])
    col = (t["B"] - t["V"])[good]
    y = np.asarray(t[band][good] - m_inst)
    fitter = fitting.FittingWithOutlierRemoval(fitting.LinearLSQFitter(), sigma_clip,
                                               niter=5, sigma=3.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        line, mask = fitter(models.Linear1D(), np.asarray(col), y)
    res = y - line(np.asarray(col))
    use = ~np.asarray(mask)
    n = int(use.sum())
    # parameter errors from ordinary least-squares covariance on kept points
    A = np.column_stack([np.asarray(col)[use], np.ones(n)])
    s2 = np.sum(res[use] ** 2) / max(n - 2, 1)
    cov = np.linalg.inv(A.T @ A) * s2
    return {"channel": ch, "band": band, "zp": float(line.intercept.value),
            "k": float(line.slope.value), "zp_err": float(np.sqrt(cov[1, 1])),
            "k_err": float(np.sqrt(cov[0, 0])), "rms": float(np.std(res[use])),
            "n_used": n, "n_total": int(good.sum()), "apcorr": float(np.median(apcorr)),
            "colour_range": [float(np.min(col)), float(np.max(col))]}


def calibrate(prep, stem: str, exclude_region: np.ndarray, neighbours: Table | None = None,
              variable_apcorr: bool = True) -> dict:
    stars = load_syntphot(stem)
    fwhm = prep.meta["psf"]["fwhm_px"]
    t = measure_star_fluxes(prep, stars, fwhm, exclude_region, neighbours)
    # unsaturated: peak well below the non-linear regime (sky-subtracted ADU)
    sat = 0.5 * (config.UINT16_MAX - prep.meta["noise"]["sky_level_adu"])
    t = t[(t["peak_G"] < sat) & (t["peak_B"] < sat)]
    cal = {"n_stars": len(t), "fwhm_px": fwhm}
    for ch, band in (("G", "V"), ("B", "B")):
        ac, ac_err = aperture_correction(t, ch)
        if variable_apcorr:
            ac_star, info = aperture_correction_map(t, ch, prep.data.shape)
            t[f"apcorr_{ch}"] = ac_star
        else:
            ac_star, info = np.full(len(t), ac), {"degree": "global"}
            t[f"apcorr_{ch}"] = ac_star
        cal[ch] = fit_transformation(t, ch, band, ac_star)
        cal[ch]["apcorr_err"] = ac_err
        cal[ch]["apcorr_global"] = ac
        cal[ch]["apcorr_map"] = info
    cal["_table"] = t
    return cal


def colour_and_mags(flux_g, flux_b, cal: dict):
    """Calibrated (V, B - V) for fluxes or intensities, with the colour solved
    from the two channels."""
    mg = -2.5 * np.log10(np.asarray(flux_g, float))
    mb = -2.5 * np.log10(np.asarray(flux_b, float))
    g, b = cal["G"], cal["B"]
    bv = ((mb + b["zp"]) - (mg + g["zp"])) / (1.0 - b["k"] + g["k"])
    v = mg + g["zp"] + g["k"] * bv
    return v, bv


def surface_brightness(i_g, i_b, cal: dict, pixscale_arcsec: float):
    """(mu_V, mu_B, B - V) in mag arcsec^-2 from channel intensities in ADU/px."""
    omega = pixscale_arcsec**2
    v, bv = colour_and_mags(np.asarray(i_g) / omega, np.asarray(i_b) / omega, cal)
    return v, v + bv, bv


def foreground_extinction(ring_deg: float = 2.0, n: int = 8, center: bool = True) -> dict:
    """Milky Way foreground A_B, A_V toward M31 from IRSA DUST (SF11 columns).

    SFD98-based maps include M31's *own* dust emission, so the value at the
    nucleus measures internal plus foreground extinction. The foreground is
    estimated as the median over ``n`` positions on a ring ``ring_deg`` from
    the nucleus, well outside the disc (R25 = 1.6 deg along the major axis,
    0.5 deg along the minor axis). The scatter over the ring is reported as
    the uncertainty."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from astroquery.ipac.irsa.irsa_dust import IrsaDust

    c0 = SkyCoord(config.M31_RA * u.deg, config.M31_DEC * u.deg)
    vals = []
    for pa in np.linspace(0, 360, n, endpoint=False):
        c = c0.directional_offset_by(pa * u.deg, ring_deg * u.deg)
        tab = IrsaDust.get_extinction_table(c, show_progress=False)
        a = {str(k): float(v) for k, v in zip(tab["Filter_name"], tab["A_SandF"])}
        vals.append((pa, a["CTIO B"], a["CTIO V"]))
    vals = np.array(vals)
    out = {"A_B": float(np.median(vals[:, 1])), "A_V": float(np.median(vals[:, 2])),
           "A_V_scatter": float(np.std(vals[:, 2])), "ring_deg": ring_deg,
           "ring_values_A_V": vals[:, 2].tolist(), "source": "IRSA DUST A_SandF (SF11), off-galaxy ring"}
    if center:
        tab = IrsaDust.get_extinction_table(c0, show_progress=False)
        a = {str(k): float(v) for k, v in zip(tab["Filter_name"], tab["A_SandF"])}
        out["A_V_at_nucleus_incl_M31_dust"] = a["CTIO V"]
    return out
