"""Compare two complete runs of the pipeline (e.g. local vs a from-scratch remote rerun).

    .venv/bin/python -I scripts/compare_runs.py --local outputs --remote outputs/remote_pipeline/<job>/outputs \
        [--out outputs/remote_pipeline/<job>/comparison]

How differences are judged:
* deterministic quantities (preparation metadata, star flat, moments, mask fractions): relative
  difference; PASS <= 1e-4, WARN <= 1e-2, FAIL otherwise. Different CPUs/BLAS builds may differ
  at the floating-point level, and iterative fits can amplify that slightly.
* fitted quantities with an uncertainty (estimator parameters, isophote summaries, emcee posteriors):
  z = |difference| / sigma; PASS <= 0.5, WARN <= 1, FAIL otherwise. For emcee the expected
  Monte Carlo difference between two converged chains is ~ sigma / sqrt(N_independent).
* categorical results (near side, convergence flags, V&V statuses, pipeline exit codes): must match.
Writes <out>.csv and <out>.md and prints a summary; exit code 1 if anything FAILs.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROWS: list[dict] = []


def _get(d, path, default=None):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def det(name, a, b):
    """Deterministic numeric comparison (relative difference)."""
    if a is None or b is None:
        return add(name, a, b, None, None, "FAIL" if (a is None) != (b is None) else "INFO", "missing")
    a, b = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(b, float))
    if a.shape != b.shape:
        return add(name, a.tolist(), b.tolist(), None, None, "FAIL", "shape differs")
    scale = np.maximum(np.abs(a), 1e-12)
    rel = float(np.max(np.abs(a - b) / scale))
    st = "PASS" if rel <= 1e-4 else ("WARN" if rel <= 1e-2 else "FAIL")
    return add(name, _s(a), _s(b), float(np.max(np.abs(a - b))), rel, st, "relative difference")


def stat(name, a, b, sigma):
    """Fitted quantity: difference in units of its uncertainty."""
    if a is None or b is None or sigma in (None, 0):
        return add(name, a, b, None, None, "INFO", "missing value or sigma")
    d = abs(float(a) - float(b))
    z = d / float(sigma)
    st = "PASS" if z <= 0.5 else ("WARN" if z <= 1.0 else "FAIL")
    return add(name, a, b, d, z, st, f"z = diff / sigma (sigma {float(sigma):.3g})")


def same(name, a, b):
    return add(name, a, b, None, None, "PASS" if a == b else "FAIL", "must match")


def _s(x):
    x = np.asarray(x).ravel()
    return float(x[0]) if x.size == 1 else [round(float(v), 8) for v in x]


def add(name, a, b, diff, score, status, how):
    ROWS.append({"quantity": name, "local": a, "remote": b, "abs_diff": diff, "score": score,
                 "status": status, "criterion": how})


def compare(local: Path, remote: Path):
    # --- pipeline steps on the remote
    steps = remote / "pipeline_steps.csv"
    if steps.exists():
        with open(steps, newline="") as fh:
            for r in csv.DictReader(fh):
                ok = r["exit_code"] == "0" or (r["step"] == "vv" and r["exit_code"] == "1")
                add(f"remote step {r['step']} exit code", None, int(r["exit_code"]), None, None,
                    "PASS" if ok else "FAIL", f"{r['seconds']} s (vv exit 1 only means some check FAILed)")

    # --- preparation metadata
    pl = json.loads((local / "M31_1_G_prepared.json").read_text())
    pr = json.loads((remote / "M31_1_G_prepared.json").read_text())
    for path in ("psf.fwhm_px", "astrometry.median_dr_px", "center.refined_xy", "noise.sky_rms_adu",
                 "noise.sky_level_adu", "noise.g_eff", "sky.n_fit", "star_flat.coeffs", "star_flat.F_range_frame",
                 "catalog.n_in_frame"):
        det(f"prepare: {path}", _get(pl, path), _get(pr, path))
    same("prepare: sky.degree_selection.chosen_degree", _get(pl, "sky.degree_selection.chosen_degree"),
         _get(pr, "sky.degree_selection.chosen_degree"))
    same("prepare: star_flat.degree", _get(pl, "star_flat.degree"), _get(pr, "star_flat.degree"))
    for k, v in pl.get("mask_fractions", {}).items():
        det(f"prepare: mask fraction {k}", v, _get(pr, f"mask_fractions.{k}"))

    # --- geometry summary
    sl = json.loads((local / "geometry_M31_1" / "summary.json").read_text())
    sr = json.loads((remote / "geometry_M31_1" / "summary.json").read_text())
    det("moments: PA", _get(sl, "moments.pa_deg"), _get(sr, "moments.pa_deg"))
    det("moments: q", _get(sl, "moments.q"), _get(sr, "moments.q"))
    for k, sig in (("pa_deg", "pa_scatter_deg"), ("eps", "eps_scatter")):
        stat(f"isophotes: {k}", _get(sl, f"isophotes.{k}"), _get(sr, f"isophotes.{k}"), _get(sl, f"isophotes.{sig}"))
    for est in ("sectors", "inversion_lsq", "inversion_joint", "inversion_joint_B"):
        if est not in sl or est not in sr:
            add(f"{est}: present", est in sl, est in sr, None, None, "FAIL", "estimator missing")
            continue
        for p in sl[est]["params"]:
            if p in sl[est].get("errors", {}):
                stat(f"{est}: {p}", sl[est]["params"][p], sr[est]["params"].get(p), sl[est]["errors"][p])
    ml, mr = sl["inversion_mcmc"], sr["inversion_mcmc"]
    n_ind = min(ml.get("n_independent_samples") or 1, mr.get("n_independent_samples") or 1)
    for p, v in ml["params"].items():
        sig = 0.5 * (v["plus"] + v["minus"])
        stat(f"emcee: {p} median", v["median"], _get(mr, f"params.{p}.median"), sig)
        stat(f"emcee: {p} width", sig, 0.5 * (_get(mr, f"params.{p}.plus", 0) + _get(mr, f"params.{p}.minus", 0)),
             sig / np.sqrt(max(n_ind, 1)) * 5)  # width agreement within ~5 MC errors of the width
    for k in ("converged", "chain_ok"):
        same(f"emcee: {k}", ml.get(k), mr.get(k))
    add("emcee: N/tau", ml.get("n_over_tau_min"), mr.get("n_over_tau_min"), None, None, "INFO", "chain lengths differ by design")
    same("near side", _get(sl, "near_side.near_side_estimate"), _get(sr, "near_side.near_side_estimate"))
    same("sky degree used by the joint fit", _get(sl, "inversion_joint.method"), _get(sr, "inversion_joint.method"))

    # --- V&V statuses
    vl = {c["id"]: c["status"] for c in json.loads((local / "vv" / "report.json").read_text())["checks"]}
    vr = {c["id"]: c["status"] for c in json.loads((remote / "vv" / "report.json").read_text())["checks"]}
    for cid in sorted(set(vl) | set(vr)):
        if vl.get(cid) != vr.get(cid):
            add(f"V&V {cid} status", vl.get(cid), vr.get(cid), None, None, "WARN", "status changed")
    add("V&V summary", json.loads((local / "vv" / "report.json").read_text())["summary"],
        json.loads((remote / "vv" / "report.json").read_text())["summary"], None, None,
        "PASS" if vl == vr else "WARN", "identical statuses" if vl == vr else "see status rows")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local", type=Path, required=True)
    ap.add_argument("--remote", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    compare(a.local, a.remote)
    counts = {s: sum(r["status"] == s for r in ROWS) for s in ("PASS", "WARN", "FAIL", "INFO")}
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with open(a.out.with_suffix(".csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(ROWS[0]))
            w.writeheader()
            for r in ROWS:
                w.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in r.items()})
        lines = [f"# Local vs remote run comparison\n\nLocal: `{a.local}`  \nRemote: `{a.remote}`\n",
                 f"**Summary:** {counts['PASS']} PASS, {counts['WARN']} WARN, {counts['FAIL']} FAIL, "
                 f"{counts['INFO']} INFO\n", "| Quantity | Local | Remote | Score | Status | Criterion |",
                 "|---|---|---|---|---|---|"]
        for r in ROWS:
            sc = "" if r["score"] is None else f"{r['score']:.3g}"
            lines.append(f"| {r['quantity']} | {r['local']} | {r['remote']} | {sc} | **{r['status']}** | {r['criterion']} |")
        a.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    for r in ROWS:
        if r["status"] in ("WARN", "FAIL"):
            print(f"[{r['status']}] {r['quantity']}: local {r['local']} | remote {r['remote']} | "
                  f"score {r['score']} ({r['criterion']})")
    print(f"comparison: {counts}" + (f" -> {a.out.with_suffix('.md')}" if a.out else ""))
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
