"""Run the whole verification & validation suite and write one report.

    .venv/bin/python -I scripts/run_vv.py [--fast] [--skip-dss2] [--only verify|validate]

Writes outputs/vv/report.md and outputs/vv/report.json. Exit code 1 if any check FAILs.
Prerequisites: scripts/prepare_m31.py and scripts/fit_geometry.py have been run.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from m31_photometry import config  # noqa: E402
from vv.framework import write_report  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fast", action="store_true", help="fewer noise realisations / shorter chains")
    ap.add_argument("--skip-dss2", action="store_true")
    ap.add_argument("--only", choices=["verify", "validate"])
    ap.add_argument("--checks", nargs="+", metavar="ID",
                    help="run only these checks (check-function ids, e.g. V-25 L-11)")
    ap.add_argument("--merge", action="store_true",
                    help="merge the results into the existing outputs/vv report instead of replacing it")
    ap.add_argument("--v25-max-steps", type=int, help="step cap for the converged emcee check V-25")
    a = ap.parse_args(argv)
    if a.v25_max_steps:
        import os

        os.environ["VV_V25_MAX_STEPS"] = str(a.v25_max_steps)

    import validate_dss2
    import validate_physics
    import verify_estimators
    import verify_math

    plan = []
    if a.only != "validate":
        plan += [verify_math, verify_estimators]
    if a.only != "verify":
        plan += [validate_physics] + ([] if a.skip_dss2 else [validate_dss2])
    regs, t0 = [], time.time()
    sel = set(a.checks) if a.checks else None
    if sel is not None:
        known = {fn.check_id for mod in plan for fn in mod.CHECKS}
        unknown = sel - known
        if unknown:
            ap.error(f"unknown check ids {sorted(unknown)}; known: {sorted(known)}")
        plan = [mod for mod in plan if any(fn.check_id in sel for fn in mod.CHECKS)]
    for mod in plan:
        print(f"\n=== {mod.__name__} ===")
        regs.append(mod.build_registry(fast=a.fast, select=sel))
    extra = (f"\nRun: {time.strftime('%Y-%m-%d %H:%M')} ({time.time() - t0:.0f} s); mode "
             f"{'fast' if a.fast else 'full'}. Inputs: outputs/M31_1_G_prepared.fits, "
             "outputs/geometry_M31_1/summary.json.\n")
    out = config.OUTPUT_DIR / "vv"
    if a.merge:
        from vv.framework import load_report, merge_reports

        regs = merge_reports(load_report(out), regs)
        extra += (f"Merged: checks {sorted(sel) if sel else 'all'} re-run at "
                  f"{time.strftime('%Y-%m-%d %H:%M')}; other rows from the previous full run.\n")
    md = write_report(regs, out, extra)
    n_fail = sum(r.n_fail for r in regs)
    print(f"\nreport: {md}\nFAIL: {n_fail}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
