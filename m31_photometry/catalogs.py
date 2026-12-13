"""Reference star catalogue for the image footprint, with service fallbacks.

The Gaia archive (gea.esac.esa.int) is not used directly because it can be
unavailable. Instead the same Gaia DR3 data are fetched from mirrors, in this order:

1. a local ECSV cache in ``fits_data/gaia/`` (``<fits stem>_*.ecsv``)
2. VizieR ``I/355/gaiadr3`` (astroquery.vizier), on the CDS server then the CfA mirror
3. MAST Catalogs, ``catalog="Gaia"``. The MAST docs only document DR1/DR2,
   so DR3 is requested with ``version=3`` and DR2 is used if that fails.
4. MAST Pan-STARRS DR2 ``mean`` table. It is deeper but saturates at about
   r = 13-14, so it is the last resort for bright-star masking.

The returned table always has columns ``ra, dec, mag, x, y`` plus
``meta["source"]`` and ``meta["mag_band"]``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

from .config import GAIA_CACHE_DIR

log = logging.getLogger(__name__)

# column-name aliases for each source: (ra, dec, mag, band)
_ALIASES = [
    ("RA_ICRS", "DE_ICRS", "Gmag", "Gaia G"),
    ("RA_ICRS", "DE_ICRS", "Vmag", "Johnson V (Gaia XP synthetic)"),
    ("ra", "dec", "phot_g_mean_mag", "Gaia G"),
    ("raMean", "decMean", "rMeanPSFMag", "PS1 r"),
    ("ra", "dec", "mag", None),
]


def footprint_cone(wcs: WCS, shape: tuple[int, int]) -> tuple[SkyCoord, u.Quantity]:
    """Centre and radius of a cone enclosing the whole image."""
    ny, nx = shape
    centre = wcs.pixel_to_world((nx - 1) / 2, (ny - 1) / 2)
    corners = wcs.pixel_to_world([0, nx - 1, 0, nx - 1], [0, 0, ny - 1, ny - 1])
    return centre, centre.separation(corners).max().to(u.deg) * 1.02


def _standardise(tab: Table, source: str) -> Table:
    for ra_c, dec_c, mag_c, band in _ALIASES:
        if {ra_c, dec_c, mag_c} <= set(tab.colnames):
            out = Table()
            out["ra"] = np.asarray(tab[ra_c], dtype=float)
            out["dec"] = np.asarray(tab[dec_c], dtype=float)
            out["mag"] = np.asarray(np.ma.filled(tab[mag_c], np.nan), dtype=float)
            out.meta["source"] = source
            out.meta["mag_band"] = band or tab.meta.get("mag_band", "unknown")
            return out[np.isfinite(out["mag"])]
    raise KeyError(f"No recognised ra/dec/mag columns in {tab.colnames}")


def _attach_pixels(tab: Table, wcs: WCS, shape) -> Table:
    x, y = wcs.world_to_pixel_values(tab["ra"], tab["dec"])
    tab["x"], tab["y"] = x, y
    ny, nx = shape
    inside = (x >= -0.5) & (x < nx - 0.5) & (y >= -0.5) & (y < ny - 0.5)
    tab = tab[inside]
    tab.sort("mag")
    return tab


def _from_cache(stem: str, cache_dir: Path) -> Table | None:
    """Deepest (most rows) usable cached catalogue for this image."""
    best = None
    for f in sorted(cache_dir.glob(f"{stem}_*.ecsv")):
        if f.stat().st_size == 0:
            continue
        try:
            t = _standardise(Table.read(f), f"cache:{f.name}")
        except (KeyError, ValueError) as exc:
            log.warning("Unusable cache %s: %s", f.name, exc)
            continue
        if best is None or len(t) > len(best):
            best = t
    return best


VIZIER_SERVERS = ("vizier.cds.unistra.fr", "vizier.cfa.harvard.edu")


def _from_vizier(centre, radius, mag_limit, timeout=120) -> Table:
    """Gaia DR3 from VizieR, trying the CDS server and then the CfA mirror."""
    from astroquery.vizier import Vizier

    last = None
    for server in VIZIER_SERVERS:
        try:
            viz = Vizier(columns=["RA_ICRS", "DE_ICRS", "Gmag"],
                         column_filters={"Gmag": f"<{mag_limit}"}, row_limit=-1,
                         timeout=timeout, vizier_server=server)
            res = viz.query_region(centre, radius=radius, catalog="I/355/gaiadr3")
            if len(res) == 0:
                raise RuntimeError("no tables returned")
            return _standardise(res[0], f"VizieR I/355/gaiadr3 ({server})")
        except Exception as exc:  # noqa: BLE001 - try the next mirror
            log.warning("VizieR %s failed: %s", server, exc)
            last = exc
    raise RuntimeError(f"VizieR failed on all servers: {last}")


def _from_mast_gaia(centre, radius, mag_limit, wcs=None, shape=None,
                    tile_radius_deg=0.5, timeout=180) -> Table:
    """Gaia from MAST Catalogs.

    MAST supports only cone queries for Gaia (``query_criteria`` raises
    InvalidQueryError), and a single cone of about 2 deg returns about 1e6
    rows. The footprint is therefore covered with small overlapping cones,
    filtered on G locally, and de-duplicated on ``source_id``. ``version=3``
    works even though the docs list only DR1/DR2; DR2 is the fallback."""
    from astroquery.mast import Catalogs
    from astropy.table import unique, vstack

    Catalogs.TIMEOUT = timeout
    if wcs is not None and shape is not None:
        ny, nx = shape
        step_px = tile_radius_deg * np.sqrt(2) / np.mean(proj_plane_pixel_scales(wcs))
        xs = np.arange(step_px / 2, nx + step_px / 2, step_px)
        ys = np.arange(step_px / 2, ny + step_px / 2, step_px)
        centres = [wcs.pixel_to_world(x, y) for y in ys for x in xs]
        rad = tile_radius_deg * u.deg
    else:
        centres, rad = [centre], radius
    last = None
    for version in (3, 2):
        try:
            parts = []
            for c in centres:
                t = Catalogs.query_region(c, radius=rad, catalog="Gaia", version=version)
                parts.append(t[np.ma.filled(t["phot_g_mean_mag"], 99) < mag_limit][
                    ["source_id", "ra", "dec", "phot_g_mean_mag"]])
            t = unique(vstack(parts), keys="source_id")
            return _standardise(t, f"MAST Gaia DR{version} ({len(centres)} cones)")
        except Exception as exc:  # noqa: BLE001 - try next version
            log.warning("MAST Gaia DR%d failed: %s", version, exc)
            last = exc
    raise RuntimeError(f"MAST Gaia failed: {last}")


def _from_mast_panstarrs(centre, radius, mag_limit) -> Table:
    from astroquery.mast import Catalogs

    t = Catalogs.query_criteria(
        coordinates=centre, radius=radius, catalog="Panstarrs", data_release="dr2",
        table="mean", nDetections=[("gte", 3)], rMeanPSFMag=[("lte", mag_limit)],
        columns=["objID", "raMean", "decMean", "rMeanPSFMag"],
    )
    return _standardise(t, "MAST Pan-STARRS DR2 mean")


def get_star_catalog(wcs: WCS, shape: tuple[int, int], fits_stem: str,
                     cache_dir: Path = GAIA_CACHE_DIR, mag_limit: float = 15.0,
                     use_cache: bool = True, write_cache: bool = True,
                     skip: tuple[str, ...] = ()) -> Table:
    """Return stars inside the image footprint, trying each service in turn.

    ``skip`` names services to bypass ("vizier", "mast_gaia", "mast_panstarrs"),
    which is useful for testing the fallbacks."""
    if use_cache:
        tab = _from_cache(fits_stem, cache_dir)
        if tab is not None:
            log.info("Star catalogue from %s (%d rows)", tab.meta["source"], len(tab))
            return _attach_pixels(tab, wcs, shape)

    centre, radius = footprint_cone(wcs, shape)
    errors = {}
    services = (("vizier", lambda: _from_vizier(centre, radius, mag_limit)),
                ("mast_gaia", lambda: _from_mast_gaia(centre, radius, mag_limit, wcs, shape)),
                ("mast_panstarrs", lambda: _from_mast_panstarrs(centre, radius, mag_limit)))
    for name, fn in services:
        if skip and name in skip:
            continue
        try:
            tab = fn()
        except Exception as exc:  # noqa: BLE001 - network services fail variously
            errors[name] = repr(exc)
            log.warning("%s query failed: %s", name, exc)
            continue
        log.info("Star catalogue from %s (%d rows)", tab.meta["source"], len(tab))
        if write_cache:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tab.write(cache_dir / f"{fits_stem}_{name}.ecsv", overwrite=True)
        return _attach_pixels(tab, wcs, shape)
    raise RuntimeError(f"All catalogue services failed: {errors}")
