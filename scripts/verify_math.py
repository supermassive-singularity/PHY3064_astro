"""Verification, part 1: mathematics and implementation of the building blocks.

Each check compares one function against an analytic identity, an
independent proven implementation (astropy, scipy) or a controlled synthetic
input. Run directly to get a standalone report:

    .venv/bin/python -I scripts/verify_math.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from m31_photometry import config  # noqa: E402
from vv.framework import FAIL, INFO, PASS, WARN, Registry, write_report  # noqa: E402

V = "verification"
_CTX: dict = {}


def prep():
    """The real prepared S30 Pro image (loaded once)."""
    if "prep" not in _CTX:
        from m31_photometry.prepare import PreparedImage
        _CTX["prep"] = PreparedImage.load(config.OUTPUT_DIR / "M31_1_G_prepared.fits")
    return _CTX["prep"]


def check(cid):
    def deco(fn):
        fn.check_id, fn.kind = cid, V
        return fn
    return deco


# --------------------------------------------------------------------------- coordinates
@check("V-01")
def v01_gnomonic(reg):
    """tangent_plane_offsets equals FITS TAN intermediate world coordinates."""
    from astropy.wcs import WCS
    from m31_photometry.geometry import tangent_plane_offsets

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [config.M31_RA, config.M31_DEC]
    w.wcs.crpix = [1.0, 1.0]  # 0-based pixel (0, 0) = tangent point
    w.wcs.cdelt = [1.0, 1.0]  # 1 deg per "pixel", so pixel offsets = (x, y) in deg
    rng = np.random.default_rng(1)
    ra = config.M31_RA + rng.uniform(-3, 3, 2000) / np.cos(np.deg2rad(config.M31_DEC))
    dec = config.M31_DEC + rng.uniform(-3, 3, 2000)
    x, y = w.world_to_pixel_values(ra, dec)
    xi, eta = tangent_plane_offsets(ra, dec, config.M31_RA, config.M31_DEC)
    err = float(max(np.abs(xi - x).max(), np.abs(eta - y).max()))
    reg.close("V-01", V, "gnomonic (xi, eta) vs astropy TAN WCS [max |diff| deg]", err, 0.0,
              atol=1e-9, refs=["calabretta2002", "astropy2022"],
              notes="2000 random points within 3 deg of the nucleus; xi east, eta north.")


@check("V-02")
def v02_position_angles(reg):
    """Sky PA <-> photutils pixel angle, against SkyCoord.position_angle."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from m31_photometry.geometry import pixel_angle_to_sky_pa, sky_pa_to_pixel_angle

    p = prep()
    x0, y0 = p.center_xy
    ra0, dec0 = p.wcs.pixel_to_world_values(x0, y0)
    pas = np.arange(0.0, 180.0, 7.5)
    back = np.array([pixel_angle_to_sky_pa(p.wcs, x0, y0, sky_pa_to_pixel_angle(p.wcs, ra0, dec0, a))
                     for a in pas])
    d_rt = np.abs((back - pas + 90) % 180 - 90)
    # independent: exact spherical PA of a point 50 px along each pixel angle
    ang = np.deg2rad(np.arange(0.0, 180.0, 7.5))
    c0 = SkyCoord(ra0 * u.deg, dec0 * u.deg)
    ra1, dec1 = p.wcs.pixel_to_world_values(x0 + 50 * np.cos(ang), y0 + 50 * np.sin(ang))
    exact = c0.position_angle(SkyCoord(ra1 * u.deg, dec1 * u.deg)).deg % 180
    ours = pixel_angle_to_sky_pa(p.wcs, x0, y0, np.rad2deg(ang))
    d_sc = np.abs((ours - exact + 90) % 180 - 90)
    # Tolerance: both directions use a finite chord (about 50 px). SIP terms of order 2,
    # with coefficient c, bend a chord of length L by about c L^2, so the angle error is
    # about c L per direction.
    sip = p.wcs.sip
    cmax = max(np.abs(sip.a).max(), np.abs(sip.b).max())
    tol = float(np.rad2deg(2 * 2 * cmax * 50.0))
    reg.close("V-02a", V, "sky PA -> pixel angle -> sky PA round trip [max |diff| deg]",
              float(d_rt.max()), 0.0, atol=tol, refs=["calabretta2002", "shupe2005", "astropy2022"],
              notes="FIXED after a first-run FAIL (0.024 deg): sky_pa_to_pixel_angle used a "
                    "flat-sky offset. It now uses an exact great-circle offset. Tolerance = SIP "
                    f"chord-curvature bound 4 c_max L (c_max = {cmax:.2e}, L = 50 px).")
    reg.close("V-02b", V, "pixel_angle_to_sky_pa vs SkyCoord.position_angle [max |diff| deg]",
              float(d_sc.max()), 0.0, atol=1e-6, refs=["astropy2022", "calabretta2002"],
              notes="Zenithal projections preserve azimuth about the tangent point, so "
                    "atan2(xi, eta) is the exact spherical position angle.")


@check("V-03")
def v03_bzero(reg):
    """FITS unsigned-16 scaling: physical = stored + BZERO (FITS 3.0 sec. 5.3)."""
    from astropy.io import fits
    from m31_photometry.fits_io import load_seestar_fits

    path = config.load_paths()["M31_1"]["path"]
    with fits.open(path, do_not_scale_image_data=True) as h:
        raw = h[0].data.astype(np.int64)
        bzero, bscale = h[0].header["BZERO"], h[0].header["BSCALE"]
    im = load_seestar_fits(path)
    manual = (raw * bscale + bzero).astype(np.float64)
    cube = np.stack([im.channels[k] for k in ("R", "G", "B")]).astype(np.float64)
    reg.close("V-03", V, "astropy-scaled data == stored*BSCALE + BZERO [max |diff| ADU]",
              float(np.abs(cube - manual).max()), 0.0, atol=0.0,
              refs=["pence2010", "astropy2022"],
              notes=f"BZERO={bzero}, BSCALE={bscale}; also L == R+G+B checked: "
                    f"{float(np.abs(im.channels['L'] - cube.sum(0)).max())}")


@check("V-04")
def v04_sip(reg):
    """SIP distortion is applied and needed (Gaia offsets with vs without SIP)."""
    from m31_photometry.catalogs import get_star_catalog
    from m31_photometry.stars import astrometric_offsets

    p = prep()
    stem = config.load_paths()["M31_1"]["path"].stem
    cat = get_star_catalog(p.wcs, p.data.shape, stem)
    img = p.channels.get("G", p.data)
    with_sip = astrometric_offsets(img, cat, n_max=400)
    w2 = p.wcs.deepcopy()
    w2.sip = None
    cat2 = cat.copy()
    cat2["x"], cat2["y"] = w2.world_to_pixel_values(cat2["ra"], cat2["dec"])
    no_sip = astrometric_offsets(img, cat2, box_size=15, n_max=400)
    ok = with_sip["median_dr_px"] <= 0.5 and with_sip["p90_dr_px"] < no_sip["p90_dr_px"]
    reg.add("V-04", V, "Gaia offsets: with SIP vs SIP removed [median, p90 px]",
            PASS if ok else FAIL,
            value={"sip_median": with_sip["median_dr_px"], "sip_p90": with_sip["p90_dr_px"],
                   "nosip_median": no_sip["median_dr_px"], "nosip_p90": no_sip["p90_dr_px"]},
            expected="SIP median <= 0.5 px and SIP p90 < no-SIP p90", refs=["shupe2005", "vallenari2023"])


# --------------------------------------------------------------------------- model functions
@check("V-05")
def v05_elliptical_radius(reg):
    from m31_photometry.geometry import elliptical_radius

    rng = np.random.default_rng(2)
    errs = []
    for _ in range(200):
        pa, q, a = rng.uniform(0, 180), rng.uniform(0.1, 1), rng.uniform(1, 100)
        t = np.deg2rad(pa)
        tt = rng.uniform(0, 2 * np.pi, 50)
        xp, yp = a * np.cos(tt), q * a * np.sin(tt)  # points on the ellipse
        xi = np.sin(t) * xp + np.cos(t) * yp  # inverse of the (symmetric, involutory) rotation
        eta = np.cos(t) * xp - np.sin(t) * yp
        errs.append(np.abs(elliptical_radius(xi, eta, pa, q) - a).max() / a)
    conv = [float(elliptical_radius(0.0, 1.0, 0.0, 0.3)),  # PA 0: major axis north
            float(elliptical_radius(1.0, 0.0, 90.0, 0.3)),  # PA 90: major axis east
            float(elliptical_radius(1.0, 0.0, 0.0, 0.3))]  # east is the minor axis at PA 0
    reg.close("V-05a", V, "points on ellipses have R = a [max rel err]", float(max(errs)), 0.0,
              atol=1e-12, refs=["walterbos1987"])
    reg.close("V-05b", V, "PA convention: R(N, PA0), R(E, PA90), R(E, PA0)", conv,
              [1.0, 1.0, 1 / 0.3], rtol=1e-12, refs=["walterbos1987"],
              notes="PA is measured east of north, so the minor-axis radius is stretched by 1/q.")


@check("V-06")
def v06_sersic_bn(reg):
    from m31_photometry.models import sersic_bn

    def cb4(n):  # first four terms of the asymptotic expansion, CB99 eq. 18
        return 2 * n - 1 / 3 + 4 / (405 * n) + 46 / (25515 * n**2)

    rel = [float(abs(sersic_bn(m) - cb4(m)) / sersic_bn(m)) for m in (1, 10)]
    reg.close("V-06a", V, "reproduce CB99 Table 1: rel. error of the 4-term b(m) at m = 1 and 10",
              rel, [6e-7, 4e-9], rtol=0.15, refs=["ciotti1999", "graham2005"],
              notes="CB99 computed the true b(m) to 20 significant digits and quote 6e-7 (m = 1) "
                    "and 4e-9 (m = 10) to one significant figure, hence rtol 0.15. Reproducing "
                    "their error table checks our exact b_n (scipy gammaincinv).")
    grid = np.linspace(1, 10, 91)
    reg.add("V-06e", V, "max rel. error of the 4-term expansion over n = 1-10 (incl. non-integer)", "INFO",
            value=float(np.max(np.abs(sersic_bn(grid) - cb4(grid)) / sersic_bn(grid))),
            expected="about 1e-6 (CB99 abstract)", refs=["ciotti1999", "ciotti1999b"],
            notes="Non-integer n between 1 and 2 reach a few 1e-6, consistent with CB99's "
                  "'~1e-6'; their table lists integer m only.")
    n05 = float(sersic_bn(0.5))
    cb05 = 2 * 0.5 - 1 / 3 + 4 / (405 * 0.5) + 46 / (25515 * 0.25)
    reg.add("V-06c", V, "b_0.5: exact (gammaincinv) vs 4-term expansion [informational]", "INFO",
            value=n05, expected=cb05, refs=["ciotti1999"],
            notes="For n = 0.5 (a Gaussian) b = ln 2 exactly is a stronger check: "
                  f"|b - ln2| = {abs(n05 - np.log(2)):.2e}.")
    reg.close("V-06d", V, "b_0.5 = ln 2 (Sersic n = 0.5 is a Gaussian)", n05, float(np.log(2)),
              atol=1e-12, refs=["graham2005"])
    reg.close("V-06b", V, "b_1, b_4 vs tabulated 1.678347, 7.669249", [float(sersic_bn(1)), float(sersic_bn(4))],
              [1.678347, 7.669249], atol=1e-6, refs=["graham2005"])


@check("V-07")
def v07_half_light(reg):
    from scipy.integrate import quad
    from m31_photometry.models import sersic

    fr = []
    for n in (0.5, 1, 2, 4, 8):
        f = lambda r, n=n: 2 * np.pi * r * sersic(r, 1.0, 1.0, n)  # noqa: E731
        inner = quad(f, 0, 1, limit=200, epsabs=0, epsrel=1e-12)[0]
        total = inner + quad(f, 1, np.inf, limit=400, epsabs=0, epsrel=1e-12)[0]
        fr.append(inner / total)
    reg.close("V-07", V, "Sersic: fraction of light inside R_e for n = 0.5, 1, 2, 4, 8", fr,
              [0.5] * 5, atol=1e-8, refs=["graham2005", "scipy2020"])


@check("V-08")
def v08_sersic_vs_astropy(reg):
    from astropy.modeling.models import Sersic2D
    from m31_photometry.models import bulge_disc

    rng = np.random.default_rng(3)
    xi, eta = rng.uniform(-20, 20, (2, 5000))
    errs = []
    for _ in range(20):
        pa, q, re, n, ie = rng.uniform(0, 180), rng.uniform(0.2, 1), rng.uniform(0.5, 8), \
            rng.uniform(0.5, 6), rng.uniform(1, 1e3)
        prm = {"pa": 0, "q": 1, "h": 1, "log_i0": -50.0,  # disc switched off
               "pa_b": pa, "q_b": q, "re": re, "n": n, "log_ie": np.log10(ie), "sky": 0.0}
        ours = bulge_disc(xi, eta, prm)
        ref = Sersic2D(amplitude=ie, r_eff=re, n=n, x_0=0, y_0=0, ellip=1 - q,
                       theta=np.deg2rad(90.0 - pa))(xi, eta)  # theta from +x(east) CCW
        errs.append(np.max(np.abs(ours - ref) / np.maximum(ref, 1e-300)))
    reg.close("V-08", V, "bulge Sersic vs astropy.modeling Sersic2D [max rel err, 20 random sets]",
              float(max(errs)), 0.0, atol=1e-10, refs=["astropy2022", "graham2005"],
              notes="Convention mapping: astropy theta = 90 deg - PA, with x = xi (east) and y = eta (north).")


@check("V-09")
def v09_total_flux(reg):
    from m31_photometry.models import bulge_disc, derived_quantities

    prm = {"pa": 30.0, "q": 0.3, "h": 2.0, "log_i0": 2.0, "pa_b": 55.0, "q_b": 0.7,
           "re": 0.8, "n": 1.5, "log_ie": 2.5, "sky": 0.0}
    step = 0.02
    g = np.arange(-40, 40 + step / 2, step)
    tot_b = tot_d = 0.0
    for row in np.array_split(g, 40):  # grid sum in strips to bound memory
        xi, eta = np.meshgrid(g, row)
        b, d, _ = bulge_disc(xi, eta, prm, components=True)
        tot_b += b.sum() * step**2
        tot_d += d.sum() * step**2
    der = derived_quantities(prm, 1.0)
    reg.close("V-09", V, "B/D: analytic totals (G&D05 eq. 4; 2 pi q h^2 I0) vs 2D grid integral",
              der["B/D"], tot_b / tot_d, rtol=2e-3, refs=["graham2005", "freeman1970"],
              notes=f"Grid sums: bulge {tot_b:.6g}, disc {tot_d:.6g} (0.02' grid, +/-40', 20h). "
                    "The tolerance covers the pixelisation of the Sersic cusp.")


@check("V-10")
def v10_inclination(reg):
    from m31_photometry.geometry import inclination_from_axis_ratio as inc

    vals = [float(inc(1.0)), float(inc(0.0)), float(inc(0.5)), float(inc(0.2, 0.2)),
            float(inc(np.cos(np.deg2rad(77.0))))]
    reg.close("V-10a", V, "Hubble (1926) i(q): q=1, 0, 0.5, q=q0, cos77", vals,
              [0.0, 90.0, 60.0, 90.0, 77.0], atol=1e-9, refs=["hubble1926"])
    rng = np.random.default_rng(4)
    i, q0 = rng.uniform(0, 89.9, 500), rng.uniform(0, 0.3, 500)
    q = np.sqrt(np.cos(np.deg2rad(i)) ** 2 * (1 - q0**2) + q0**2)
    reg.close("V-10b", V, "i -> q -> i round trip with thickness q0 [max |diff| deg]",
              float(np.abs(inc(q, q0) - i).max()), 0.0, atol=1e-6, refs=["hubble1926"])


@check("V-11")
def v11_moments(reg):
    from m31_photometry.geometry import elliptical_radius
    from m31_photometry.models import moments_geometry

    xi, eta = np.meshgrid(np.linspace(-60, 60, 801), np.linspace(-60, 60, 801))
    out = []
    for pa, q in ((38.0, 0.3), (120.0, 0.6), (5.0, 0.15)):
        w = np.exp(-0.5 * (elliptical_radius(xi, eta, pa, q) / 10.0) ** 2)
        out.append(moments_geometry(xi.ravel(), eta.ravel(), w.ravel()))
    reg.close("V-11", V, "second moments of elliptical Gaussians -> (PA, q)",
              np.array(out).ravel(), [38, 0.3, 120, 0.6, 5, 0.15], atol=2e-3,
              refs=["bertin1996"],
              notes="Gaussian weights make the moment axis ratio exactly q; the tolerance covers grid sampling.")


@check("V-12")
def v12_distance_scale(reg):
    import astropy.units as u

    ref = (config.M31_DISTANCE_KPC * u.kpc * (1 * u.arcmin).to(u.rad).value).to_value(u.kpc)
    reg.close("V-12", V, "KPC_PER_ARCMIN vs astropy units (D x 1')", config.KPC_PER_ARCMIN, ref,
              rtol=1e-12, refs=["mcconnachie2005", "astropy2022"],
              notes="Courteau et al. 2011 quote 1 deg = 13.7 kpc at 785 kpc; this gives "
                    f"{config.KPC_PER_ARCMIN * 60:.3f} kpc/deg.")


# --------------------------------------------------------------------------- image-processing steps
@check("V-13")
def v13_block_mean(reg):
    from m31_photometry.binning import block_mean

    rng = np.random.default_rng(5)
    a = rng.normal(size=(64, 48))
    good = rng.random((64, 48)) > 0.3
    m, n = block_mean(a, good, 8)
    ref = np.array([[a[i:i + 8, j:j + 8][good[i:i + 8, j:j + 8]].mean()
                     for j in range(0, 48, 8)] for i in range(0, 64, 8)])
    reg.close("V-13", V, "block_mean vs explicit per-block masked mean [max |diff|]",
              float(np.abs(m - ref).max()), 0.0, atol=1e-12, refs=["scipy2020"])


@check("V-14")
def v14_correlation_factor(reg):
    from scipy.ndimage import gaussian_filter
    from m31_photometry.binning import correlation_factor
    from vv.synthetic import analytic_block_factor, corr_sigma_for_factor

    p = prep()
    rng = np.random.default_rng(6)
    white = rng.standard_normal(p.data.shape).astype(np.float32)

    class Fake:  # same geometry and masks, controlled data
        pass
    f = Fake()
    f.mask, f.xi, f.eta, f.data = p.mask, p.xi, p.eta, white
    cf_white = correlation_factor(f, 8)
    s = corr_sigma_for_factor(2.25, 8)
    sm = gaussian_filter(rng.standard_normal(p.data.shape), s, truncate=6.0)
    f.data = (sm / sm.std()).astype(np.float32)
    cf_corr = correlation_factor(f, 8)
    pred = analytic_block_factor(s, 8)
    reg.close("V-14a", V, "correlation factor for white noise", cf_white, 1.0, rtol=0.03,
              refs=["janesick2007"], notes="The tolerance is about 6x the sampling error of the "
                                          "estimate from ~1e4 sky blocks.")
    reg.close("V-14b", V, f"correlation factor, Gaussian-smoothed noise (sigma={s:.3f} px) vs analytic",
              cf_corr, pred, rtol=0.03, refs=["janesick2007"],
              notes="The analytic value comes from the kernel autocorrelation summed over block pixel pairs.")


@check("V-15")
def v15_sky(reg):
    from m31_photometry.background import estimate_sky
    from m31_photometry.binning import galaxy_region

    p = prep()
    ny, nx = p.data.shape
    gy, gx = np.mgrid[:ny, :nx]
    u, v = 2 * gx / (nx - 1) - 1, 2 * gy / (ny - 1) - 1
    true_sky = (4350 + 3.0 * u - 2.0 * v + 6.0 * u * u - 4.0 * u * v + 5.0 * v * v).astype(np.float32)
    rng = np.random.default_rng(7)
    img = true_sky + 28.0 * rng.standard_normal((ny, nx)).astype(np.float32)
    other = p.mask
    sky, sel = estimate_sky(img, galaxy_region(p), other, degree="auto", check=False)
    resid = sky.sky - true_sky
    reg.add("V-15a", V, "polynomial sky: CV-selected degree for a true degree-2 sky",
            PASS if sel["chosen_degree"] >= 2 else FAIL, value=sel["chosen_degree"],
            expected=">= 2", refs=["stone1974"], notes=f"CV RMS by degree: {sel['cv_rms_by_degree']}")
    reg.close("V-15b", V, "recovered sky - true sky: RMS over the full frame incl. galaxy hole [ADU]",
              float(np.sqrt(np.mean(resid**2))), 0.0, atol=0.1 * 28.0, refs=["stone1974", "bertin1996"],
              notes="Tolerance 0.1 sigma_pix. Inside the masked galaxy region the sky is extrapolated.")


@check("V-16")
def v16_fwhm_centroids(reg):
    from astropy.table import Table
    from m31_photometry.stars import astrometric_offsets, estimate_fwhm

    rng = np.random.default_rng(8)
    ny = nx = 1200
    img = 28.0 * rng.standard_normal((ny, nx))
    n = 150
    x = rng.uniform(40, nx - 40, n)
    y = rng.uniform(40, ny - 40, n)
    amp = rng.uniform(800, 6000, n)
    fwhm = 3.1
    s = fwhm / 2.3548200450309493
    yy, xx = np.mgrid[:ny, :nx]
    for xi, yi, a in zip(x, y, amp):
        sl = (slice(int(yi) - 12, int(yi) + 13), slice(int(xi) - 12, int(xi) + 13))
        img[sl] += a * np.exp(-0.5 * ((xx[sl] - xi) ** 2 + (yy[sl] - yi) ** 2) / s**2)
    tab = Table({"x": x, "y": y, "mag": np.full(n, 11.0)})
    est = estimate_fwhm(img, tab, saturation=1e9)
    reg.close("V-16a", V, "estimate_fwhm on injected Gaussian stars (true 3.1 px)", est["fwhm_px"], fwhm,
              rtol=0.02, refs=["photutils", "astropy2022"])
    shifted = tab.copy()
    shifted["x"] = shifted["x"] + 0.4
    shifted["y"] = shifted["y"] - 0.25
    off = astrometric_offsets(img, shifted)
    reg.close("V-16b", V, "centroid_2dg recovers sub-pixel offsets (-0.40, +0.25 px)",
              [off["median_dx_px"], off["median_dy_px"]], [-0.40, 0.25], atol=0.02, refs=["photutils"])


@check("V-17")
def v17_masks(reg):
    from m31_photometry.masking import object_ellipse_mask, star_mask
    from m31_photometry.models import moments_geometry
    from astropy.table import Table

    m = star_mask(Table({"x": [100.3], "y": [99.7]}), (201, 201), np.array([30.0]))
    reg.close("V-17a", V, "star_mask area vs pi r^2 (r = 30 px)", float(m.sum()), np.pi * 900,
              rtol=0.01, refs=["photutils"])
    p = prep()
    obj = config.M32
    mk = object_ellipse_mask(p.xi, p.eta, obj, config.M31_RA, config.M31_DEC)
    pix_area = (p.pixscale_arcsec / 60.0) ** 2
    area = float(mk.sum() * pix_area)
    expect = np.pi * obj.major_arcmin / 2 * obj.minor_arcmin / 2
    pa, q = moments_geometry(p.xi[mk] * 60, p.eta[mk] * 60, np.ones(mk.sum()))
    reg.close("V-17b", V, "M32 mask: area [arcmin^2], PA, axis ratio (uniform ellipse moments)",
              [area, pa, q], [expect, obj.pa_deg, obj.axis_ratio], rtol=0.02,
              refs=["rc3"], notes="A uniform ellipse's second moments give the true axis ratio.")


@check("V-18")
def v18_roundtrip(reg):
    from m31_photometry.masking import MASK_BITS, pack_masks
    from m31_photometry.prepare import PreparedImage

    rng = np.random.default_rng(9)
    masks = {k: rng.random((50, 40)) > 0.7 for k in MASK_BITS}
    packed = pack_masks(masks).astype(np.int64)
    ok = all(np.array_equal((packed & b) > 0, masks[k]) for k, b in MASK_BITS.items())
    reg.add("V-18a", V, "pack_masks / unpack round trip", PASS if ok else FAIL, value=ok,
            expected=True, refs=["pence2010"])
    p = prep()
    tmp = config.OUTPUT_DIR / "vv" / "tmp_roundtrip.fits"
    p.save(tmp, include_channels=True)
    q = PreparedImage.load(tmp)
    same = (np.array_equal(p.data, q.data) and np.array_equal(p.error, q.error)
            and all(np.array_equal(p.masks[k], q.masks[k]) for k in p.masks)
            and np.allclose(p.center_xy, q.center_xy)
            and np.allclose(p.wcs.pixel_to_world_values(100.5, 2000.25),
                            q.wcs.pixel_to_world_values(100.5, 2000.25), atol=1e-12, rtol=0))
    for f in (tmp, tmp.with_suffix(".json")):
        f.unlink(missing_ok=True)
    reg.add("V-18b", V, "PreparedImage save -> load round trip (data, err, masks, centre, WCS)",
            PASS if same else FAIL, value=same, expected=True, refs=["pence2010", "shupe2005"])


@check("V-19")
def v19_gain(reg):
    from m31_photometry.noise import sky_level_gain

    rng = np.random.default_rng(10)
    g, pedestal, electrons = 4.0, 1111.0, 13000.0
    adu = rng.poisson(electrons, 2_000_000) / g + pedestal
    est = sky_level_gain(np.median(adu), pedestal, adu.std())
    reg.close("V-19a", V, "sky_level_gain on pure Poisson sky (true g = 4 e-/ADU)", est, g, rtol=0.01,
              refs=["janesick2007"])
    rn = 5.0  # add read noise (ADU) -> estimator must be biased low as documented
    adu2 = adu + rn * rng.standard_normal(adu.size)
    est2 = sky_level_gain(np.median(adu2), pedestal, adu2.std())
    pred = (electrons / g) / (electrons / g**2 + rn**2)
    reg.close("V-19b", V, "with read noise 5 ADU: estimate vs predicted lower bound S/(S/g + rn^2)",
              est2, pred, rtol=0.01, refs=["janesick2007"],
              notes="Confirms the documented direction of the bias: g is underestimated, so errors are conservative.")


@check("V-20")
def v20_psf(reg):
    from m31_photometry.binning import BinnedImage
    from m31_photometry.inversion import FWHM_TO_SIGMA, Problem
    from m31_photometry.models import make_spec

    reg.close("V-20a", V, "FWHM -> sigma constant = 1/(2 sqrt(2 ln 2))", FWHM_TO_SIGMA,
              1 / 2.3548200450309493, rtol=1e-14, refs=["astropy2022"])
    n = 101
    gx, gy = np.meshgrid(np.arange(n) - 50.0, np.arange(n) - 50.0)
    bi = BinnedImage(1, np.zeros((n, n)), np.ones((n, n)), gx * 1e-3, gy * 1e-3,
                     np.ones((n, n)), np.ones((n, n), bool), 1.0, {})
    # a very compact disc acts as a point source at the centre block
    spec = make_spec({"pa": 0.0, "q": 1.0, "h": 2.0, "log_i0": 3.0, "sky": 0.0},
                     bounds={"h": (1e-6, 120.0)})
    spec.p0[spec.names.index("h")] = 1e-6
    fwhm = 6.0
    m = Problem(bi, spec, fwhm).model_grid(spec.p0)
    w = m / m.sum()
    sig = np.sqrt((w * gx**2).sum())
    reg.close("V-20b", V, "Problem PSF convolution: point-source sigma (blocks) vs fwhm/2.3548",
              float(sig), fwhm / 2.3548200450309493, rtol=0.01, refs=["scipy2020"],
              notes="At production b = 8 the PSF sigma is 0.16 blocks, so convolution moves <1% "
                    "of a block's flux; the nucleus (r < 1') is excluded from the fit.")


# --------------------------------------------------------------------------- photometry helpers
@check("V-29")
def v29_colour_inversion(reg):
    from m31_photometry.photometry import colour_and_mags

    cal = {"G": {"zp": 23.4, "k": 0.03}, "B": {"zp": 23.6, "k": 0.40}}
    rng = np.random.default_rng(11)
    v, bv = rng.uniform(8, 14, 300), rng.uniform(-0.2, 1.8, 300)
    b = v + bv
    # forward model: m_std = m_inst + ZP + k (B - V)  =>  flux = 10^(-0.4 (m_std - ZP - k bv))
    fg = 10 ** (-0.4 * (v - 23.4 - 0.03 * bv))
    fb = 10 ** (-0.4 * (b - 23.6 - 0.40 * bv))
    v2, bv2 = colour_and_mags(fg, fb, cal)
    reg.close("V-29", V, "colour_and_mags inverts the 2-band colour-term transformation [max |dV|, |d(B-V)|]",
              [float(np.abs(v2 - v).max()), float(np.abs(bv2 - bv).max())], [0, 0], atol=1e-10,
              refs=["landolt1992"])


@check("V-30")
def v30_ccm(reg):
    from vv.synthetic import ccm89

    reg.close("V-30", V, "CCM89 optical branch: A_V/A_V at 0.549 um, and A_B/A_V (0.44 um)",
              [ccm89(0.549), ccm89(0.44)], [1.0, 1.3245], atol=2e-3, refs=["cardelli1989"],
              notes="CCM89 normalise to A_V at the V effective wavelength (x = 1.82 um^-1).")


CHECKS = [v01_gnomonic, v02_position_angles, v03_bzero, v04_sip, v05_elliptical_radius,
          v06_sersic_bn, v07_half_light, v08_sersic_vs_astropy, v09_total_flux, v10_inclination,
          v11_moments, v12_distance_scale, v13_block_mean, v14_correlation_factor, v15_sky,
          v16_fwhm_centroids, v17_masks, v18_roundtrip, v19_gain, v20_psf, v29_colour_inversion,
          v30_ccm]


def build_registry(fast: bool = False, select=None) -> Registry:
    """Run all checks, or only those whose check_id is in ``select``."""
    reg = Registry("Verification I: mathematics and implementation")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fn in CHECKS:
            if select is not None and fn.check_id not in select:
                continue
            reg.run(fn)
    return reg


if __name__ == "__main__":
    r = build_registry()
    print(write_report([r], config.OUTPUT_DIR / "vv" / "verify_math"))
    sys.exit(1 if r.n_fail else 0)
