"""Load and prepare a Seestar M31 stack for surface photometry.

``prepare_image`` runs these steps:

1. Load the FITS file (linear ADU, R/G/B/L, TAN-SIP WCS).
2. Build the base masks: coverage, frame edge, saturation, and companion
   galaxies (M32, NGC 205).
3. Fetch reference stars (cache, VizieR, MAST Gaia, then MAST PS1), measure
   the PSF FWHM, and check the astrometry.
4. Fit a preliminary planar sky to get the sky RMS, calibrate magnitude-
   dependent star-mask radii, and build the star mask.
5. Detect residual compact sources on a high-pass image (photutils
   segmentation).
6. Fit the final polynomial sky outside 1.2 x the M31 D25 ellipse and
   subtract it from every channel.
7. Build the noise model (effective gain from the photon-transfer relation)
   and the error map.
8. Refine the nucleus position with ``centroid_2dg``.

The result is a ``PreparedImage`` ready for photutils isophote fitting
(``.masked()``), sector profiles, or 2D forward modelling.
"""

from __future__ import annotations

import json
import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from photutils.centroids import centroid_2dg

from . import config
from .background import SkyModel, estimate_sky, fit_polynomial_sky
from .catalogs import get_star_catalog
from .fits_io import SeestarImage, load_seestar_fits
from .geometry import elliptical_radius, offset_maps, sky_pa_to_pixel_angle
from .masking import (MASK_BITS, edge_mask, object_ellipse_mask, pack_masks,
                      residual_source_mask, saturation_mask, star_mask)
from .noise import effective_gain, error_map, sky_level_gain
from .stars import astrometric_offsets, calibrate_mask_radii, estimate_fwhm, mask_radius

log = logging.getLogger(__name__)


@dataclass
class PreparedImage:
    data: np.ndarray  # sky-subtracted analysis channel (ADU)
    error: np.ndarray  # 1-sigma per pixel (ADU)
    masks: dict[str, np.ndarray]  # individual boolean masks
    sky: np.ndarray  # sky model of the analysis channel
    channels: dict[str, np.ndarray]  # sky-subtracted R, G, B, L
    wcs: WCS
    channel: str
    center_xy: tuple[float, float]  # refined nucleus (0-based pixels)
    pixscale_arcsec: float
    catalog: Table
    xi: np.ndarray = field(repr=False)  # tangent-plane offsets about the nucleus (deg)
    eta: np.ndarray = field(repr=False)
    meta: dict = field(default_factory=dict)

    @property
    def mask(self) -> np.ndarray:
        """Union of all masks (True = bad)."""
        out = np.zeros(self.data.shape, bool)
        for m in self.masks.values():
            out |= m
        return out

    def masked(self, channel: str | None = None, exclude: tuple[str, ...] = ()) -> np.ma.MaskedArray:
        """Masked array for photutils.isophote (masked pixels count as flagged)."""
        m = np.zeros(self.data.shape, bool)
        for k, v in self.masks.items():
            if k not in exclude:
                m |= v
        d = self.data if channel is None else self.channels[channel]
        return np.ma.masked_array(d, mask=m)

    def save(self, path: str | Path, include_channels: bool = False) -> Path:
        """Multi-extension FITS: SCI, ERR, MASK (bit-packed), SKY [, R, G, B, L]."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        whdr = self.wcs.to_header(relax=True)
        prim = fits.PrimaryHDU()
        prim.header["CHANNEL"] = self.channel
        prim.header["CEN_X"] = (self.center_xy[0], "M31 nucleus x (0-based)")
        prim.header["CEN_Y"] = (self.center_xy[1], "M31 nucleus y (0-based)")
        prim.header["PIXSCALE"] = (self.pixscale_arcsec, "arcsec/pixel")
        for name, bit in MASK_BITS.items():
            prim.header[f"MBIT_{name[:3].upper()}"] = (bit, f"MASK bit: {name}")
        hdus = [prim]
        for name, arr in (("SCI", self.data), ("ERR", self.error),
                          ("MASK", pack_masks(self.masks)), ("SKY", self.sky)):
            hdus.append(fits.ImageHDU(arr, header=whdr, name=name))
        if include_channels:
            for k, v in self.channels.items():
                hdus.append(fits.ImageHDU(v, header=whdr, name=k))
        fits.HDUList(hdus).writeto(path, overwrite=True)
        meta_path = path.with_suffix(".json")
        meta_path.write_text(json.dumps(self.meta, indent=2, default=_json_default))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "PreparedImage":
        """Read a file written by ``save`` (xi/eta are recomputed from the WCS)."""
        path = Path(path)
        with fits.open(path) as hdul:
            hdr = hdul[0].header
            wcs = WCS(hdul["SCI"].header)
            data = hdul["SCI"].data.astype(np.float32)
            packed = hdul["MASK"].data.astype(np.int64)
            masks = {k: (packed & b) > 0 for k, b in MASK_BITS.items()}
            channels = {k: hdul[k].data.astype(np.float32)
                        for k in ("R", "G", "B", "L") if k in hdul}
            prep = cls(data=data, error=hdul["ERR"].data.astype(np.float32), masks=masks,
                       sky=hdul["SKY"].data.astype(np.float32), channels=channels,
                       wcs=wcs, channel=hdr["CHANNEL"],
                       center_xy=(hdr["CEN_X"], hdr["CEN_Y"]),
                       pixscale_arcsec=hdr["PIXSCALE"], catalog=None,
                       xi=None, eta=None,
                       meta=json.loads(path.with_suffix(".json").read_text()))
        prep.xi, prep.eta = offset_maps(wcs, data.shape, config.M31_RA, config.M31_DEC)
        return prep


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _refine_center(img: np.ndarray, x0: float, y0: float, half: int = 10):
    yi, xi = int(round(y0)), int(round(x0))
    cut = img[yi - half:yi + half + 1, xi - half:xi + half + 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cx, cy = centroid_2dg(cut - np.median(cut))
    return float(xi - half + cx), float(yi - half + cy)


def prepare_image(key: str = "M31_1", channel: str = "G", path: str | Path | None = None,
                  use_cache: bool = True, galaxy_mask_scale: float = 1.2,
                  sky_degree: int | str = "auto", saturation_level: float = 0.9 * config.UINT16_MAX,
                  edge_width: int = 10, star_mask_scale: float = 1.5,
                  protect_r25: float = 0.1, photographic: bool = False,
                  star_flat: bool = True) -> PreparedImage:
    """Load and prepare an M31 image for surface photometry.

    Parameters
    ----------
    key : entry in ``fits_data/paths.yml`` (ignored if ``path`` is given).
    channel : analysis channel, one of R, G, B, L (default G, nearest to V).
    galaxy_mask_scale : sky is fitted outside this multiple of the D25 ellipse.
    sky_degree : polynomial degree of the sky surface, or "auto" (block CV).
    protect_r25 : no residual-source masking inside this fraction of the D25
        ellipse (inner bulge), where the high-pass image is unreliable.
    photographic : the data are scanned photographic densities (e.g. DSS2).
        The response is non-linear, so no gain or Poisson term is estimated
        (errors are sky-only) and the nucleus is not re-centroided (the
        saturated core has no peak). Isophote *shapes* stay valid because a
        monotonic intensity mapping preserves contours.
    star_flat : fit and apply a cross-validated star flat (``flatfield``) from Gaia XP
        synthetic B/V standards, when a synthetic-photometry cache exists.
        Without flat frames this corrects large-scale multiplicative illumination
        errors (Manfroid 1996). Skipped for photographic data.
    """
    path = Path(path) if path else config.load_paths()[key]["path"]
    im: SeestarImage = load_seestar_fits(path)
    chan = im.channels[channel]
    shape = im.shape
    meta = {"file": str(path.relative_to(config.REPO_ROOT)) if path.is_relative_to(config.REPO_ROOT) else str(path),
            "channel": channel, **im.meta, "pixscale_arcsec": im.pixscale_arcsec}

    # --- geometry maps and region masks --------------------------------
    xi, eta = offset_maps(im.wcs, shape, config.M31_RA, config.M31_DEC)
    m31 = config.M31
    r_ell = elliptical_radius(xi, eta, m31.pa_deg, m31.axis_ratio)  # deg, D25-shaped
    galaxy_region = r_ell <= galaxy_mask_scale * m31.major_arcmin / 2 / 60.0
    companions = np.zeros(shape, bool)
    for obj in config.COMPANIONS:
        companions |= object_ellipse_mask(xi, eta, obj, config.M31_RA, config.M31_DEC)

    masks = {
        "coverage": im.coverage_mask,
        "edge": edge_mask(shape, edge_width),
        "saturated": saturation_mask(im.channels, saturation_level),
        "companions": companions,
    }
    base = masks["coverage"] | masks["edge"] | masks["saturated"]

    # --- reference stars, PSF, astrometry ------------------------------
    cat = get_star_catalog(im.wcs, shape, path.stem, use_cache=use_cache)
    meta["catalog"] = {"source": cat.meta["source"], "band": cat.meta["mag_band"],
                       "n_in_frame": len(cat), "mag_range": [float(cat["mag"].min()),
                                                             float(cat["mag"].max())]}
    meta["psf"] = estimate_fwhm(chan, cat, saturation=saturation_level, bad=base)
    fwhm = meta["psf"]["fwhm_px"]
    meta["astrometry"] = astrometric_offsets(chan, cat)

    # --- preliminary sky -> RMS -> star mask radii ---------------------
    prelim = fit_polynomial_sky(chan, ~(galaxy_region | base | companions), degree=1)
    in_galaxy = galaxy_region[np.clip(np.round(cat["y"]).astype(int), 0, shape[0] - 1),
                              np.clip(np.round(cat["x"]).astype(int), 0, shape[1] - 1)]
    calib = calibrate_mask_radii(chan, cat[~in_galaxy], prelim.rms)
    meta["star_mask_calibration"] = calib
    masks["stars"] = star_mask(cat, shape, mask_radius(cat["mag"], calib, star_mask_scale))

    # --- residual compact sources --------------------------------------
    x_wcs, y_wcs = (float(v) for v in im.wcs.world_to_pixel_values(config.M31_RA, config.M31_DEC))
    base_all = base | masks["stars"] | companions
    inner_bulge = r_ell <= protect_r25 * m31.major_arcmin / 2 / 60.0
    masks["sources"], bkg_hp = residual_source_mask(chan, base_all, fwhm,
                                                    protect=inner_bulge)

    # --- final sky, all channels ---------------------------------------
    other = np.zeros(shape, bool)
    for m in masks.values():
        other |= m
    sky_model, deg_sel = estimate_sky(chan, galaxy_region, other, degree=sky_degree)
    channels = {}
    sky_meta = {}
    for k, v in im.channels.items():
        sm = sky_model if k == channel else estimate_sky(
            v, galaxy_region, other, degree=deg_sel["chosen_degree"], check=False)[0]
        channels[k] = (v - sm.sky).astype(np.float32)
        sky_meta[k] = {"rms": sm.rms, "residual_median": sm.residual_median, "coeffs": sm.coeffs}
    data = channels[channel]
    meta["sky"] = {"method": f"Polynomial2D(degree={sky_model.degree}) + sigma-clipped LinearLSQFitter",
                   "degree_selection": deg_sel,
                   "model_ptp_inside_galaxy_region": float(np.ptp(sky_model.sky[galaxy_region])),
                   "galaxy_mask_scale_D25": galaxy_mask_scale,
                   "sky_pixel_fraction": float(sky_model.sky_pixels.mean()),
                   "n_fit": sky_model.n_fit, "bkg2d_check": sky_model.bkg2d_check,
                   "per_channel": sky_meta}

    # --- noise model ----------------------------------------------------
    smooth_signal = bkg_hp.background - sky_model.sky
    pedestal = float(im.meta.get("bias_adu") or 0.0)
    sky_level = float(np.median(sky_model.sky))
    g_sky = float("nan") if photographic else sky_level_gain(sky_level, pedestal, sky_model.rms)
    ptc = effective_gain(chan - bkg_hp.background, smooth_signal, other)
    meta["noise"] = {"sky_rms_adu": sky_model.rms, "sky_level_adu": sky_level,
                     "pedestal_adu": pedestal, "g_eff": g_sky,
                     "g_eff_method": "sky level: (sky - pedestal) / sky_rms^2",
                     "photon_transfer_diagnostic": ptc}
    error = error_map(smooth_signal, sky_model.rms, g_sky)

    # --- centre ----------------------------------------------------------
    cx, cy = (x_wcs, y_wcs) if photographic else _refine_center(data, x_wcs, y_wcs)
    meta["photographic"] = photographic
    meta["center"] = {"wcs_xy": [x_wcs, y_wcs], "refined_xy": [cx, cy],
                      "offset_arcsec": float(np.hypot(cx - x_wcs, cy - y_wcs) * im.pixscale_arcsec)}
    meta["literature"] = {"pa_sky_deg": config.M31_PA_DEG,
                          "inclination_deg": config.M31_INCLINATION_DEG,
                          "pa_pixel_deg_from_x": sky_pa_to_pixel_angle(
                              im.wcs, config.M31_RA, config.M31_DEC, config.M31_PA_DEG)}
    meta["mask_fractions"] = {k: float(v.mean()) for k, v in masks.items()}

    prep = PreparedImage(data=data, error=error, masks=masks, sky=sky_model.sky,
                         channels=channels, wcs=im.wcs, channel=channel,
                         center_xy=(cx, cy), pixscale_arcsec=im.pixscale_arcsec,
                         catalog=cat, xi=xi, eta=eta, meta=meta)
    if star_flat and not photographic:
        apply_star_flat(prep, path.stem, cat)
    return prep


def apply_star_flat(prep: PreparedImage, stem: str, deep_catalog) -> dict:
    """Fit (cross-validated) and apply a star flat in place; records prep.meta['star_flat']."""
    from . import flatfield, photometry
    from .binning import galaxy_region

    syn = config.GAIA_CACHE_DIR / f"{stem}_gaiadr3_syntphot.ecsv"
    if not syn.exists():
        prep.meta["star_flat"] = {"applied": False, "reason": f"no synthetic photometry cache {syn.name}"}
        return prep.meta["star_flat"]
    cal = photometry.calibrate(prep, stem, galaxy_region(prep), neighbours=deep_catalog)
    info = flatfield.fit_star_flat(cal["_table"], prep.data.shape)
    info["n_stars"] = cal["n_stars"]
    if info.get("degree") == 0:
        info["applied"] = False
        info["reason"] = "cross-validation prefers no correction"
    else:
        shape = prep.data.shape
        F = {ch: flatfield.flat_field(info, shape, prep.center_xy, None if info["grey"] else ch)
             for ch in ("G", "B")}
        F["R"] = F["G"] if info["grey"] else 0.5 * (F["G"] + F["B"])
        for ch in ("R", "G", "B"):
            if ch in prep.channels:
                prep.channels[ch] = (prep.channels[ch] / F[ch]).astype(np.float32)
        if "L" in prep.channels:
            prep.channels["L"] = sum(prep.channels[c] for c in ("R", "G", "B") if c in prep.channels)
        prep.data = prep.channels[prep.channel]
        prep.error = (prep.error / F[prep.channel if prep.channel in F else "G"]).astype(np.float32)
        fmap = F[prep.channel if prep.channel in F else "G"]
        info.update(applied=True, normalised_at="M31 nucleus (refined centre)",
                    F_range_frame=[float(fmap.min()), float(fmap.max())])
    prep.meta["star_flat"] = info
    return info
