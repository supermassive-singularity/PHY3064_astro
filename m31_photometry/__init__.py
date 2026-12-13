"""Surface photometry of M31 from Seestar stacks.

Modules
-------
config      paths (fits_data/paths.yml) and literature reference values
fits_io     load_seestar_fits: FITS -> R/G/B/L channels + TAN-SIP WCS
geometry    tangent-plane offsets, inclined-disc radius, PA conversions
catalogs    reference stars: local cache -> VizieR Gaia DR3 -> MAST Gaia -> MAST PS1
stars       PSF FWHM, astrometric check, star-mask radius calibration
masking     coverage / edge / saturation / star / companion / compact-source masks
background  polynomial sky outside the galaxy (+ Background2D cross-check)
noise       effective gain (photon transfer) and per-pixel error map
prepare     prepare_image(): the full load-and-prepare pipeline; PreparedImage.load
plotting    diagnostic figure for the preparation step

Geometry estimators (scripts/fit_geometry.py runs and compares them):
models        Sérsic bulge + exponential disc on the sky plane; moments start
binning       block averaging with an empirical noise-correlation factor
isophotes     estimator 1: photutils Ellipse isophotes -> eps, PA, i vs radius
sectors       estimator 2: octant profiles, forward-model fit, near-side test
inversion     estimator 3: 2D least squares + emcee posterior (PSF-convolved)
plotting_fits figures for the estimators
"""

from .fits_io import load_seestar_fits
from .prepare import PreparedImage, prepare_image

__all__ = ["load_seestar_fits", "prepare_image", "PreparedImage"]
