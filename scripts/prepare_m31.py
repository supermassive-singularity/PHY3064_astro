"""Prepare a Seestar M31 stack for surface photometry.

Usage (from the repo root):
    .venv/bin/python scripts/prepare_m31.py --key M31_1 --channel G
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from m31_photometry import config  # noqa: E402
from m31_photometry.fits_io import load_seestar_fits  # noqa: E402
from m31_photometry.plotting import plot_preparation  # noqa: E402
from m31_photometry.prepare import prepare_image  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--key", default="M31_1", help="entry in fits_data/paths.yml")
    p.add_argument("--channel", default="G", choices=["R", "G", "B", "L"])
    p.add_argument("--no-cache", action="store_true", help="query catalogue services")
    p.add_argument("--sky-degree", default="auto", type=lambda s: s if s == "auto" else int(s))
    p.add_argument("--outdir", type=Path, default=config.OUTPUT_DIR)
    p.add_argument("--channels", action="store_true", help="also save R/G/B/L extensions")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    t0 = time.time()
    prep = prepare_image(args.key, channel=args.channel, use_cache=not args.no_cache,
                         sky_degree=args.sky_degree)
    stem = f"{args.key}_{args.channel}_prepared"
    out = prep.save(args.outdir / f"{stem}.fits", include_channels=args.channels)
    raw = load_seestar_fits(config.load_paths()[args.key]["path"]).channels[args.channel]
    png = plot_preparation(prep, raw, args.outdir / f"{stem}_diagnostics.png")
    print(json.dumps({k: prep.meta[k] for k in
                      ("catalog", "psf", "astrometry", "center", "sky", "noise",
                       "mask_fractions", "literature")}, indent=2, default=str))
    print(f"wrote {out}\nwrote {png}\n({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
