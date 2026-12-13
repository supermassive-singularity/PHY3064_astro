"""Draw the pipeline flowchart used as Fig. 1 of the report.

    .venv/bin/python -I docs/report/make_flowchart.py

Writes docs/report/figures/flowchart.png (sized for the full text width, 600 dpi).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures" / "flowchart.png"

FS = 7.6  # font size in points at the printed size (6.7 in wide)
C_IN, C_PREP, C_GEO, C_OUT, C_VV = "#e8e8e8", "#dbe9f6", "#fde7c8", "#e3f1dd", "#efe0f3"


def box(ax, x, y, w, h, text, fc, title=None, fs=FS, bold_title=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                fc=fc, ec="0.25", lw=0.7))
    if title:
        ax.text(x + w / 2, y + h - 0.012, title, ha="center", va="top", fontsize=fs,
                fontweight="bold" if bold_title else "normal")
        ax.text(x + w / 2, y + h - 0.040, text, ha="center", va="top", fontsize=fs - 0.6, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs - 0.6, linespacing=1.25)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.8, color="0.2"))


def main():
    fig = plt.figure(figsize=(6.7, 6.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 0. input
    box(ax, 0.10, 0.905, 0.80, 0.085,
        "Seestar S30 Pro on-board stack: 60 x 30 s, IR-cut filter, GRBG Bayer sensor;\n"
        "R, G, B planes of 2160 x 3840 px at 3.676 arcsec/px; TAN-SIP WCS from the on-board plate solve",
        C_IN, title="Input FITS")
    arrow(ax, 0.5, 0.905, 0.5, 0.885)

    # 1. preparation (left column of steps inside a frame)
    ax.add_patch(FancyBboxPatch((0.02, 0.525), 0.96, 0.355, boxstyle="round,pad=0.004,rounding_size=0.012",
                                fc="white", ec="0.35", lw=0.8, ls="--"))
    ax.text(0.03, 0.872, "1  Preparation (prepare_m31.py)", ha="left", va="top", fontsize=FS + 0.4,
            fontweight="bold")
    steps = [
        ("1a Load", "BZERO scaling,\nR, G, B planes\n(G used as V)"),
        ("1b Gaia DR3", "5813 stars;\nWCS offset 0.30 px;\nPSF FWHM 3.09 px"),
        ("1c Masks", "stars r(m) fitted,\nsources, M32, M110,\nedges, saturation"),
        ("1d Sky", "Polynomial2D,\ndegree by blank-sky\ncross-validation (4)"),
        ("1e Noise", "g_eff = 4.23 e-/ADU,\nblock correlation\nfactor 2.25"),
    ]
    w, h, y = 0.176, 0.135, 0.695
    for i, (t, s) in enumerate(steps):
        x = 0.035 + i * 0.19
        box(ax, x, y, w, h, s, C_PREP, title=t)
        if i:
            arrow(ax, x - 0.014, y + h / 2, x, y + h / 2)
    steps2 = [
        ("1f Star flat", "grey degree-1 response\nfrom 246 Gaia stars\n(F = 0.96-1.04)"),
        ("1g Calibration", "Gaia XP synthetic B, V;\nzero point + colour\nterm (227 stars)"),
        ("1h Extinction", "SF11 foreground,\noff-galaxy ring:\nA_V = 0.16 +/- 0.03"),
    ]
    y2 = 0.545
    for i, (t, s) in enumerate(steps2):
        x = 0.035 + i * 0.19
        box(ax, x, y2, w, h, s, C_PREP, title=t)
        if i:
            arrow(ax, x - 0.014, y2 + h / 2, x, y2 + h / 2)
    # snake from 1e down to 1f
    ym = (y + y2 + h) / 2
    xa, xb = 0.035 + 4 * 0.19 + w / 2, 0.035 + w / 2
    ax.plot([xa, xa, xb], [y, ym, ym], color="0.2", lw=0.8)
    arrow(ax, xb, ym, xb, y2 + h)
    box(ax, 0.62, y2 + 0.01, 0.345, h - 0.02,
        "PreparedImage: calibrated data,\nerror map, mask bits, WCS,\nmetadata (JSON) -> outputs/",
        "#f6f6f6", title="Product")
    arrow(ax, 0.035 + 2 * 0.19 + w + 0.002, y2 + h / 2, 0.62, y2 + h / 2)

    arrow(ax, 0.5, 0.525, 0.5, 0.5)

    # 2. geometry estimators
    ax.add_patch(FancyBboxPatch((0.02, 0.29), 0.96, 0.205, boxstyle="round,pad=0.004,rounding_size=0.012",
                                fc="white", ec="0.35", lw=0.8, ls="--"))
    ax.text(0.03, 0.488, "2  Geometry and structure (fit_geometry.py, run_long_mcmc.py)", ha="left", va="top",
            fontsize=FS + 0.4, fontweight="bold")
    est = [
        ("Estimator 1: isophotes", "photutils Ellipse\n(Jedrzejewski 1987);\nPA, eps vs a;\ndisc range 30-75'"),
        ("Estimator 2: octants", "8 sector profiles;\nforward model of\nSersic bulge +\nexponential disc"),
        ("Estimator 3: 2D inversion", "8x8 blocks, PSF, block-\nintegrated model: least\nsquares -> joint sky fit\n-> emcee (N > 50 tau)"),
        ("Near-side test", "data/model and B-R\ncolour on the two sides\nof the major axis\n(dust lane)"),
    ]
    for i, (t, s) in enumerate(est):
        box(ax, 0.035 + i * 0.237, 0.305, 0.222, 0.15, s, C_GEO, title=t)

    arrow(ax, 0.5, 0.29, 0.5, 0.27)
    box(ax, 0.06, 0.175, 0.88, 0.095,
        "PA, axis ratio q -> inclination i (eq. 2); disc scale length h; bulge R_e, n, B/D; near side;\n"
        "calibrated surface brightness, D25, total magnitudes B_T, V_T",
        C_OUT, title="Results (summary.json, CSV)")
    arrow(ax, 0.5, 0.175, 0.5, 0.155)

    # 3. V&V
    box(ax, 0.035, 0.01, 0.30, 0.145,
        "58 checks: analytic identities,\nindependent libraries, manufactured\ngalaxies on the real WCS + noise,\n"
        "coverage tests, negative controls", C_VV, title="3a Verification")
    box(ax, 0.35, 0.01, 0.30, 0.145,
        "55 checks: literature values (z-test),\nindependent DSS2 blue plate,\nnoise model, photometric\n"
        "zero point, D25, B_T", C_VV, title="3b Validation")
    box(ax, 0.665, 0.01, 0.30, 0.145,
        "full rerun from raw data on a\nsecond computer (tailscale ssh);\nlocal vs remote: 92 PASS,\n0 WARN, 0 FAIL",
        C_VV, title="3c Reproducibility")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=600)
    print(OUT)


if __name__ == "__main__":
    main()
