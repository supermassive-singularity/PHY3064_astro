"""Project paths and literature reference values for M31.

All reference numbers carry their source so that later estimators can be
validated against published values (see docs/literature/README.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
PATHS_FILE = REPO_ROOT / "fits_data" / "paths.yml"
GAIA_CACHE_DIR = REPO_ROOT / "fits_data" / "gaia"
OUTPUT_DIR = REPO_ROOT / "outputs"


def load_paths(paths_file: Path = PATHS_FILE) -> dict[str, dict]:
    """Read ``fits_data/paths.yml`` -> {key: {"instrument": str, "path": Path}}."""
    with open(paths_file) as fh:
        raw = yaml.safe_load(fh)
    out = {}
    for key, (instrument, rel) in raw.items():
        out[key] = {
            "instrument": None if instrument in (None, "null") else instrument,
            "path": REPO_ROOT / rel,
        }
    return out


@dataclass(frozen=True)
class EllipticalObject:
    """A galaxy described by centre, D25-like size and sky position angle."""

    name: str
    ra: float  # deg, ICRS
    dec: float  # deg, ICRS
    major_arcmin: float  # full major-axis diameter
    minor_arcmin: float  # full minor-axis diameter
    pa_deg: float  # east of north
    source: str

    @property
    def axis_ratio(self) -> float:
        return self.minor_arcmin / self.major_arcmin


# --- M31 ---------------------------------------------------------------
# Nucleus position: SIMBAD (00h42m44.33s +41d16m07.5s).
M31_RA = 10.684708
M31_DEC = 41.268750

# Disc geometry. PA = 38 deg and i = 77 deg are the classical values of
# de Vaucouleurs (1958), adopted by Walterbos & Kennicutt (1987). Checked
# against the downloaded papers (docs/literature):
#   Barmby et al. 2006 (IRAC 3.6um, ellipse fit at a > 0.88 deg): eps = 0.73, PA = 38
#   Chemin et al. 2009 (HI, Table 1): i = 77, PA = 35, R25 = 95.3'
#   Tamm et al. 2012: i = 77.5
#   Seigar et al. 2008 (bulge-dominated 3.6um fit): PA = 45
M31_PA_DEG = 38.0
M31_INCLINATION_DEG = 77.0

# Distance 785 +/- 25 kpc (McConnachie et al. 2005), as adopted by Courteau et al. 2011.
M31_DISTANCE_KPC = 785.0
KPC_PER_ARCMIN = M31_DISTANCE_KPC * (3.141592653589793 / 180.0 / 60.0)  # 0.228

# Structural reference values (Courteau et al. 2011, the range across their models):
# Sersic bulge n = 2.2 +/- 0.3 and R_e = 1.0 +/- 0.2 kpc; disc scale length
# R_d = 5.3 +/- 0.5 kpc (I/3.6um). V band runs about 10-25% longer (Kent's V-band
# fit, as quoted by Courteau: 6.5 kpc). Barmby et al. 2006 quote R_d = 5.9 kpc
# (R band, Walterbos & Kennicutt 1988). Near side: north-west (Chemin et al.
# 2009, "north-western front side"; dust lanes are prominent there).
LIT_STRUCTURE = {
    "bulge_n": (2.2, 0.3), "bulge_re_kpc": (1.0, 0.2), "disc_h_kpc": (5.3, 0.5),
    "disc_h_kpc_V": 6.5, "near_side": "NW",
}

# RC3 (de Vaucouleurs et al. 1991) D25 isophote: log D25 = 3.28 (0.1'), log R25 = 0.49.
M31 = EllipticalObject(
    name="M31", ra=M31_RA, dec=M31_DEC, major_arcmin=190.5, minor_arcmin=61.7,
    pa_deg=M31_PA_DEG, source="RC3 D25; PA de Vaucouleurs (1958)",
)

# Companions to be masked (RC3 D25 sizes, approximate).
M32 = EllipticalObject(
    name="M32", ra=10.674300, dec=40.865264, major_arcmin=8.7, minor_arcmin=6.5,
    pa_deg=170.0, source="RC3 / SIMBAD",
)
NGC205 = EllipticalObject(
    name="NGC 205", ra=10.092083, dec=41.685278, major_arcmin=21.9,
    minor_arcmin=10.9, pa_deg=170.0, source="RC3 / SIMBAD",
)
COMPANIONS = (M32, NGC205)

# Seestar raw-frame full well proxy: uint16 ceiling after BZERO scaling.
UINT16_MAX = 65535.0
