"""Run the production emcee chain to convergence: locally, or as a remote job.

Modes
-----
export  Build the production 2D problem from the local prepared image: same binning,
        same data-driven starting spec, and the least-squares solution as the start.
        Save it as a small self-contained ``problem.npz`` + ``problem.json``.
run     Load ``problem.npz`` (no FITS images or catalogues needed), run emcee with
        convergence monitoring, and write every result as CSV into ``--csv-dir``.
        This is the part that runs on a remote machine (scripts/remote_mcmc.sh).
bench   Time the log-probability with different worker-pool sizes, to choose --procs.
ingest  Read the CSV results and update outputs/geometry_<key>/summary.json,
        chain.npy, mcmc_history.json and the figures.
local   export -> run -> ingest in one process (the original behaviour).

    .venv/bin/python -I scripts/run_long_mcmc.py export --out outputs/remote_mcmc/stage
    python -I scripts/run_long_mcmc.py run --problem problem.npz --csv-dir results --procs 8
    .venv/bin/python -I scripts/run_long_mcmc.py ingest --csv-dir outputs/remote_mcmc/<job>/results

Convergence follows the emcee "Saving & monitoring progress" tutorial: tau is
estimated every --check-every steps, and the run stops when N > tau_factor x tau for
every parameter and tau changed by < 1% between checks. F >= 50 is the emcee
autocorrelation tutorial's minimum. Burn-in = 2 max(tau), thinning = 0.5 min(tau).

CSV outputs (``--csv-dir``):
  posterior_summary.csv  parameter, median, minus, plus, tau_steps
  derived_summary.csv    quantity, median, minus, plus
  chain.csv              post-burn-in, thinned flat chain (one column per parameter)
  history.csv            step, tau_max, tau_mean, max_rel_change, seconds (written during the run)
  chain_partial.csv      checkpoint of the raw chain (thinned x10), replaced while running
  run_info.csv           key, value (steps, convergence flags, timings, host, versions)
  DONE                   written last; its presence means the run finished
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # emcee parallel tutorial: avoid numpy over-subscription

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

BI_FIELDS = ("data", "error", "xi", "eta", "n_good", "good")


# --------------------------------------------------------------------------- problem I/O
def export_problem(key: str, channel: str, out: Path) -> Path:
    """Serialise the production 2D problem (binned arrays + spec + start) to out/problem.npz."""
    import fit_geometry  # local only: needs the prepared FITS image
    from m31_photometry import config
    from m31_photometry.binning import bin_prepared
    from m31_photometry.models import make_spec
    from m31_photometry.prepare import PreparedImage

    gdir = config.OUTPUT_DIR / f"geometry_{key}"
    s = json.loads((gdir / "summary.json").read_text())
    prep = PreparedImage.load(config.OUTPUT_DIR / f"{key}_{channel}_prepared.fits")
    bi = bin_prepared(prep, s["bin"])
    spec = make_spec(fit_geometry.initial_guess(bi)[0])
    x0 = np.array([s["inversion_lsq"]["params"][n] for n in spec.names])
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "problem.npz", **{f: getattr(bi, f) for f in BI_FIELDS},
                        p0=spec.p0, lower=spec.lower, upper=spec.upper, x0=x0)
    meta = {"key": key, "channel": channel, "bin": bi.factor, "corr_factor": bi.corr_factor,
            "names": spec.names, "fixed": spec.fixed, "fwhm_px": prep.meta["psf"]["fwhm_px"],
            "r_min_arcmin": 1.0, "source_summary": str(gdir / "summary.json"),
            "prepared_file": prep.meta.get("file"), "exported": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "problem.json").write_text(json.dumps(meta, indent=2, default=str))
    return out / "problem.npz"


def load_problem(npz: Path):
    from m31_photometry import inversion
    from m31_photometry.binning import BinnedImage
    from m31_photometry.models import ParamSpec

    meta = json.loads(npz.with_suffix(".json").read_text())
    z = np.load(npz)
    bi = BinnedImage(meta["bin"], *(z[f] for f in BI_FIELDS[:4]), z["n_good"], z["good"].astype(bool),
                     meta["corr_factor"], {})
    spec = ParamSpec(list(meta["names"]), z["p0"], z["lower"], z["upper"], dict(meta["fixed"]))
    prob = inversion.Problem(bi, spec, meta["fwhm_px"], r_min=meta["r_min_arcmin"])
    return prob, z["x0"], meta


# --------------------------------------------------------------------------- CSV helpers
def _write_rows(path: Path, header, rows):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    tmp.replace(path)  # atomic: a reader never sees a half-written file


def _read_rows(path: Path):
    with open(path, newline="") as fh:
        r = csv.reader(fh)
        header = next(r)
        return header, list(r)


def write_results(mc: dict, csv_dir: Path, meta: dict, extra: dict):
    names = mc["_names"]
    _write_rows(csv_dir / "posterior_summary.csv", ["parameter", "median", "minus", "plus", "tau_steps"],
                [[n, mc["params"][n]["median"], mc["params"][n]["minus"], mc["params"][n]["plus"],
                  mc["autocorr_steps"][n]] for n in names])
    _write_rows(csv_dir / "derived_summary.csv", ["quantity", "median", "minus", "plus"],
                [[k, v["median"], v["minus"], v["plus"]] for k, v in mc["derived"].items()])
    _write_rows(csv_dir / "chain.csv", names, mc["_chain"].tolist())
    _write_rows(csv_dir / "history.csv", ["step", "tau_max", "tau_mean", "max_rel_change", "seconds"],
                [[h["step"], h["tau_max"], h["tau_mean"], h["max_rel_change"], h["seconds"]] for h in mc["history"]])
    info = {k: mc[k] for k in ("n_walkers", "n_steps", "burn", "thin", "converged", "tau_factor_required",
                               "n_over_tau_min", "chain_ok", "meets_100_tau", "n_independent_samples",
                               "acceptance", "seconds", "n_proc", "method")}
    info.update(extra)
    info.update({"problem_exported": meta.get("exported"), "problem_key": meta.get("key"),
                 "problem_bin": meta.get("bin")})
    _write_rows(csv_dir / "run_info.csv", ["key", "value"], [[k, v] for k, v in info.items()])
    (csv_dir / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S\n"))


def read_results(csv_dir: Path) -> dict:
    """Rebuild the run_mcmc_converged result dict from the CSV files."""
    _, rows = _read_rows(csv_dir / "posterior_summary.csv")
    params = {r[0]: {"median": float(r[1]), "minus": float(r[2]), "plus": float(r[3])} for r in rows}
    tau = {r[0]: float(r[4]) for r in rows}
    _, rows = _read_rows(csv_dir / "derived_summary.csv")
    derived = {r[0]: {"median": float(r[1]), "minus": float(r[2]), "plus": float(r[3])} for r in rows}
    names, rows = _read_rows(csv_dir / "chain.csv")
    chain = np.array(rows, float)
    _, rows = _read_rows(csv_dir / "history.csv")
    history = [{"step": int(r[0]), "tau_max": float(r[1]), "tau_mean": float(r[2]),
                "max_rel_change": float(r[3]), "seconds": float(r[4])} for r in rows]
    _, rows = _read_rows(csv_dir / "run_info.csv")

    def conv(v):
        for f in (int, float):
            try:
                return f(v)
            except ValueError:
                pass
        return {"True": True, "False": False}.get(v, v)

    info = {r[0]: conv(r[1]) for r in rows}
    mc = {**info, "autocorr_steps": tau, "params": params, "derived": derived, "history": history,
          "_chain": chain, "_names": names}
    return mc


# --------------------------------------------------------------------------- modes
def mode_run(a):
    import emcee
    import scipy

    from m31_photometry import inversion

    prob, x0, meta = load_problem(Path(a.problem))
    csv_dir = Path(a.csv_dir)
    csv_dir.mkdir(parents=True, exist_ok=True)
    (csv_dir / "DONE").unlink(missing_ok=True)
    started = time.strftime("%Y-%m-%dT%H:%M:%S")

    def log(msg):
        print(msg, flush=True)

    def checkpoint(sampler):
        ch = sampler.get_chain(thin=10)  # (steps/10, walkers, ndim)
        st, nw, nd = ch.shape
        rows = [[(i + 1) * 10, w, *ch[i, w]] for i in range(st) for w in range(nw)]
        _write_rows(csv_dir / "chain_partial.csv", ["step", "walker"] + prob.spec.names + ["ln_f"], rows)

    def on_check(history):
        _write_rows(csv_dir / "history.csv", ["step", "tau_max", "tau_mean", "max_rel_change", "seconds"],
                    [[h["step"], h["tau_max"], h["tau_mean"], h["max_rel_change"], h["seconds"]] for h in history])

    mc = inversion.run_mcmc_converged(prob, x0, n_walkers=a.walkers, max_steps=a.max_steps,
                                      check_every=a.check_every, tau_factor=a.tau_factor,
                                      n_proc=a.procs, checkpoint=checkpoint, log=log, on_check=on_check)
    extra = {"host": socket.gethostname(), "platform": platform.platform(),
             "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
             "emcee": emcee.__version__, "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
    write_results(mc, csv_dir, meta, extra)
    (csv_dir / "chain_partial.csv").unlink(missing_ok=True)
    log(f"results written to {csv_dir}")


def mode_bench(a):
    import multiprocessing as mp

    from m31_photometry import inversion

    prob, x0, _ = load_problem(Path(a.problem))
    th = [np.concatenate([x0, [np.log(0.2)]]) * (1 + 1e-4 * i) for i in range(64)]
    t = time.time()
    for x in th[:16]:
        inversion._log_prob(x, prob)
    ser = (time.time() - t) / 16
    print(f"procs 1: {ser * 1e3:.1f} ms/eval", flush=True)
    inversion._GLOBAL_PROB = prob
    best = (1, ser)
    for n in [int(v) for v in a.pools.split(",")]:
        with mp.get_context("fork").Pool(n) as pool:
            pool.map(inversion._log_prob_global, th[:n])  # warm-up
            t = time.time()
            pool.map(inversion._log_prob_global, th)
            par = (time.time() - t) / len(th)
        print(f"procs {n}: {par * 1e3:.1f} ms/eval (speed-up {ser / par:.2f})", flush=True)
        if par < best[1]:
            best = (n, par)
    print(f"BEST_PROCS={best[0]}", flush=True)


def mode_ingest(a):
    import fit_geometry
    from m31_photometry import config
    from m31_photometry.geometry import inclination_from_axis_ratio

    csv_dir = Path(a.csv_dir)
    if not (csv_dir / "DONE").exists():
        sys.exit(f"{csv_dir}/DONE missing: the run did not finish")
    mc = read_results(csv_dir)
    out = config.OUTPUT_DIR / f"geometry_{a.key}"
    s = json.loads((out / "summary.json").read_text())
    np.save(out / "chain.npy", mc["_chain"])
    (out / "mcmc_history.json").write_text(json.dumps(mc["history"], indent=1))
    prev = s.get("inversion_mcmc", {})
    s["inversion_mcmc_previous"] = {k: prev.get(k) for k in ("n_steps", "autocorr_steps", "chain_ok", "params")}
    s["inversion_mcmc"] = fit_geometry._clean({**mc, "results_dir": str(csv_dir)})
    K = config.KPC_PER_ARCMIN
    p = mc["params"]
    for row in s["comparison"]:
        if row["label"] == "3 2D emcee":
            q = p["q"]["median"]
            row.update(pa=p["pa"]["median"], pa_err=0.5 * (p["pa"]["plus"] + p["pa"]["minus"]),
                       incl=float(inclination_from_axis_ratio(q)), incl_lo=float(inclination_from_axis_ratio(q)),
                       incl_hi=float(inclination_from_axis_ratio(q, 0.2)),
                       h_kpc=p["h"]["median"] * K, h_err=0.5 * (p["h"]["plus"] + p["h"]["minus"]) * K)
    (out / "summary.json").write_text(json.dumps(s, indent=2, default=str))
    fit_geometry.main(["--key", a.key, "--replot"])
    print(json.dumps({k: mc.get(k) for k in ("host", "n_steps", "converged", "n_over_tau_min", "chain_ok",
                                             "meets_100_tau", "n_independent_samples", "seconds")}, indent=1))
    for k in ("pa", "q", "h", "re", "n", "ln_f"):
        v = p[k]
        print(f"{k}: {v['median']:.5g} +{v['plus']:.3g} -{v['minus']:.3g}  (tau {mc['autocorr_steps'][k]:.0f})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    e = sub.add_parser("export")
    e.add_argument("--key", default="M31_1")
    e.add_argument("--channel", default="G")
    e.add_argument("--out", required=True)
    for name in ("run", "local"):
        r = sub.add_parser(name)
        if name == "run":
            r.add_argument("--problem", required=True)
            r.add_argument("--csv-dir", required=True)
        else:
            r.add_argument("--key", default="M31_1")
            r.add_argument("--channel", default="G")
        r.add_argument("--procs", type=int, default=4)
        r.add_argument("--walkers", type=int, default=32)
        r.add_argument("--max-steps", type=int, default=30000)
        r.add_argument("--check-every", type=int, default=500)
        r.add_argument("--tau-factor", type=float, default=50.0)
    b = sub.add_parser("bench")
    b.add_argument("--problem", required=True)
    b.add_argument("--pools", default="2,4,8,12,16,24")
    i = sub.add_parser("ingest")
    i.add_argument("--key", default="M31_1")
    i.add_argument("--csv-dir", required=True)
    a = ap.parse_args(argv)

    if a.mode == "export":
        print(export_problem(a.key, a.channel, Path(a.out)))
    elif a.mode == "run":
        mode_run(a)
    elif a.mode == "bench":
        mode_bench(a)
    elif a.mode == "ingest":
        mode_ingest(a)
    elif a.mode == "local":
        from m31_photometry import config

        stage = config.OUTPUT_DIR / "remote_mcmc" / "local"
        npz = export_problem(a.key, a.channel, stage)
        a.problem, a.csv_dir = str(npz), str(stage / "results")
        mode_run(a)
        mode_ingest(argparse.Namespace(key=a.key, csv_dir=a.csv_dir))


if __name__ == "__main__":
    main()
