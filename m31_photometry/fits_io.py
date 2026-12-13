"""Load a ZWO Seestar stacked FITS file into a convenient container.

Follows the astropy.io.fits image-data docs: integer data with
BZERO=32768/BSCALE=1 (unsigned 16 bit) is rescaled automatically and
returned as float32 when ``.data`` is accessed.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from astropy.wcs.utils import proj_plane_pixel_scales

CHANNELS = ("R", "G", "B")


@dataclass
class SeestarImage:
    """Raw (linear, ADU) Seestar stack split by colour channel."""

    path: Path
    header: fits.Header
    wcs: WCS  # 2D celestial WCS incl. SIP
    channels: dict[str, np.ndarray]  # R, G, B and L = R+G+B, float32 ADU
    coverage_mask: np.ndarray  # True where no valid data
    pixscale_arcsec: float
    meta: dict = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return self.channels["G"].shape


def _meta_from_header(hdr: fits.Header) -> dict:
    keys = {
        "exptime": "EXPTIME", "stackcnt": "STACKCNT", "totalexp": "TOTALEXP",
        "date_obs": "DATE-OBS", "filter": "FILTER", "gain_setting": "GAIN",
        "bias_adu": "BIAS", "ccd_temp": "CCD-TEMP", "bayerpat": "BAYERPAT",
        "instrument": "CREATOR", "telescope": "TELESCOP", "focal_mm": "FOCALLEN",
        "pixel_um": "XPIXSZ", "site_lat": "SITELAT", "site_lon": "SITELONG",
        "object": "OBJECT",
    }
    return {k: hdr.get(v) for k, v in keys.items()}


def load_seestar_fits(path: str | Path) -> SeestarImage:
    """Read a Seestar stacked RGB FITS (NAXIS3=3) and its TAN-SIP WCS.

    Returns float32 channels R, G, B and luminance L = R + G + B in ADU,
    a coverage mask (pixels that are zero in every channel or non-finite,
    as produced by mosaic stacking), the celestial WCS and header metadata.
    """
    path = Path(path)
    with fits.open(path, memmap=False) as hdul:
        hdr = hdul[0].header.copy()
        cube = np.asarray(hdul[0].data, dtype=np.float32)  # BZERO applied

    if cube.ndim == 2:  # mono stack: treat as single channel
        cube = cube[None]
    if cube.shape[0] not in (1, 3):
        raise ValueError(f"Unexpected data shape {cube.shape} in {path}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        wcs = WCS(hdr, naxis=2)
    if not wcs.has_celestial:
        raise ValueError("Header has no celestial WCS (plate-solve first)")
    if "SIP" in hdr.get("CTYPE1", "") and wcs.sip is None:
        raise RuntimeError("SIP distortion declared but not parsed")

    names = CHANNELS if cube.shape[0] == 3 else ("G",)
    channels = {n: cube[i] for i, n in enumerate(names)}
    channels["L"] = cube.sum(axis=0, dtype=np.float32)

    coverage = ~np.isfinite(cube).all(axis=0) | (cube == 0).all(axis=0)

    scales = proj_plane_pixel_scales(wcs) * 3600.0  # deg -> arcsec
    meta = _meta_from_header(hdr)
    meta["pixscale_xy_arcsec"] = tuple(float(s) for s in scales)
    meta["has_sip"] = wcs.sip is not None

    return SeestarImage(
        path=path, header=hdr, wcs=wcs, channels=channels,
        coverage_mask=coverage, pixscale_arcsec=float(np.mean(scales)), meta=meta,
    )
