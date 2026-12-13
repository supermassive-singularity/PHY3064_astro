"""Sky-plane geometry: tangent-plane offsets and inclined-disc radii.

The deprojected radius of a thin circular disc with sky position angle
PA (east of north) and axis ratio q = b/a (= cos i for an infinitely thin
disc) is

    x' =  xi sin(PA) + eta cos(PA)      (along the major axis)
    y' =  xi cos(PA) - eta sin(PA)      (along the minor axis)
    R  =  sqrt(x'^2 + (y'/q)^2)

with (xi, eta) the gnomonic standard coordinates about the galaxy centre
(xi to the east, eta to the north). This is the same form used by
Walterbos & Kennicutt (1987) and in 2D fitting codes such as GALFIT
(Peng et al. 2002) and IMFIT (Erwin 2015).
"""

from __future__ import annotations

import numpy as np
from astropy.wcs import WCS


def tangent_plane_offsets(ra, dec, ra0: float, dec0: float):
    """Gnomonic standard coordinates (xi, eta) in degrees about (ra0, dec0)."""
    a, d = np.deg2rad(ra), np.deg2rad(dec)
    a0, d0 = np.deg2rad(ra0), np.deg2rad(dec0)
    cos_c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    xi = np.cos(d) * np.sin(a - a0) / cos_c
    eta = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / cos_c
    return np.rad2deg(xi), np.rad2deg(eta)


def offset_maps(wcs: WCS, shape: tuple[int, int], ra0: float, dec0: float):
    """(xi, eta) maps in degrees for every pixel (uses full SIP transform)."""
    ny, nx = shape
    y, x = np.mgrid[:ny, :nx]
    ra, dec = wcs.pixel_to_world_values(x.ravel(), y.ravel())
    xi, eta = tangent_plane_offsets(ra, dec, ra0, dec0)
    return xi.reshape(shape).astype(np.float32), eta.reshape(shape).astype(np.float32)


def elliptical_radius(xi, eta, pa_deg: float, q: float):
    """Deprojected (elliptical) radius in the same units as xi/eta."""
    t = np.deg2rad(pa_deg)
    xp = xi * np.sin(t) + eta * np.cos(t)
    yp = xi * np.cos(t) - eta * np.sin(t)
    return np.sqrt(xp**2 + (yp / q) ** 2)


def sky_pa_to_pixel_angle(wcs: WCS, ra0: float, dec0: float, pa_deg: float,
                          step_deg: float = 0.05) -> float:
    """Angle (deg) of a sky PA measured counter-clockwise from the +x pixel
    axis, the convention used by photutils ``EllipseGeometry`` (in radians).

    The point ``step_deg`` along PA is found with an exact great-circle offset
    (``SkyCoord.directional_offset_by``). Great circles through the tangent
    point are straight lines in a gnomonic projection, so the angle is exact
    apart from the small SIP curvature. Correct for any WCS rotation or parity.
    (The previous flat-sky offset was in error by up to 0.024 deg; found by
    verification check V-02a.)"""
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    c1 = SkyCoord(ra0 * u.deg, dec0 * u.deg).directional_offset_by(pa_deg * u.deg, step_deg * u.deg)
    x0, y0 = wcs.world_to_pixel_values(ra0, dec0)
    x1, y1 = wcs.world_to_pixel_values(c1.ra.deg, c1.dec.deg)
    return float(np.rad2deg(np.arctan2(y1 - y0, x1 - x0)) % 180.0)


def pixel_angle_to_sky_pa(wcs: WCS, x0: float, y0: float, angle_deg,
                          step_px: float = 50.0):
    """Inverse of ``sky_pa_to_pixel_angle``: convert a photutils angle (deg,
    counter-clockwise from +x at pixel x0, y0) to a sky PA (east of north,
    folded to [0, 180))."""
    ang = np.deg2rad(np.atleast_1d(angle_deg))
    ra0, dec0 = wcs.pixel_to_world_values(x0, y0)
    ra1, dec1 = wcs.pixel_to_world_values(x0 + step_px * np.cos(ang),
                                          y0 + step_px * np.sin(ang))
    xi, eta = tangent_plane_offsets(ra1, dec1, ra0, dec0)
    pa = np.rad2deg(np.arctan2(xi, eta)) % 180.0
    return pa if np.ndim(angle_deg) else float(pa[0])


def inclination_from_axis_ratio(q, q0: float = 0.0):
    """Hubble (1926) relation: cos^2 i = (q^2 - q0^2) / (1 - q0^2).

    q0 = 0 is the infinitely-thin-disc case i = arccos(q); q0 ~ 0.1-0.2 is the
    usual intrinsic thickness correction."""
    q = np.asarray(q, dtype=float)
    cos2 = np.clip((q**2 - q0**2) / (1.0 - q0**2), 0.0, 1.0)
    return np.rad2deg(np.arccos(np.sqrt(cos2)))
