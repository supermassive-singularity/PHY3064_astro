"""Estimator 3: 2D forward-model inversion of the binned image.

    argmin_m || (I_obs - K * I_model(m)) / sigma ||^2

I_model is the Sérsic bulge + exponential disc + sky (``models.bulge_disc``),
averaged over each b x b block in tangent-plane coordinates. Blocks within 10'
of the nucleus are integrated on a sub-grid (``binning.BlockEvaluator``;
GALFIT eq. 4); elsewhere the block centre is sampled. This is
the GALFIT/IMFIT approach (Peng et al. 2002; Erwin 2015) applied to a
block-averaged image.

PSF K: the measured stellar FWHM (about 3.1 px, 11 arcsec) is a sixth of a
block at b = 8. The model is convolved with the matching Gaussian
(``scipy.ndimage.gaussian_filter`` on the block grid), and blocks within
``r_min`` arcmin of the nucleus are excluded. There the PSF and the
unresolved nuclear cusp matter, and a block-centre evaluation of the steep
bulge is inaccurate.

Two stages:
1. ``scipy.optimize.least_squares`` (trust-region reflective, soft-L1 loss)
   gives the maximum-likelihood point.
2. ``emcee`` (Foreman-Mackey et al. 2013) samples the posterior with flat
   priors inside the bounds. The likelihood is the one in the emcee docs
   tutorial "Fitting a model to data":
       sigma_i^2 = sigma_noise,i^2 + f^2 model_i^2,  ln f free.
   This absorbs structure the axisymmetric model cannot represent (spiral
   arms, dust lanes, the 10 kpc ring). Without it the posteriors would be
   unrealistically narrow.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares

from . import config
from .binning import BinnedImage, BlockEvaluator
from .models import ParamSpec, bulge_disc, derived_quantities

FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


class Problem:
    def __init__(self, bi: BinnedImage, spec: ParamSpec, fwhm_px: float | None,
                 r_min: float = 1.0, r_oversample: float = 10.0):
        self.bi, self.spec = bi, spec
        self.evaluator = BlockEvaluator(bi, r_oversample)
        r = np.hypot(bi.xi, bi.eta)
        self.sel = bi.good & np.isfinite(bi.data) & (r >= r_min)
        self.d = bi.data[self.sel]
        self.e = bi.error[self.sel]
        self.psf_sigma_blocks = None if not fwhm_px else fwhm_px * FWHM_TO_SIGMA / bi.factor

    def model_grid(self, p) -> np.ndarray:
        m = self.evaluator(bulge_disc, self.spec.to_dict(p))
        if self.psf_sigma_blocks:
            sky = self.spec.to_dict(p).get("sky", 0.0)
            m = gaussian_filter(m - sky, self.psf_sigma_blocks, mode="nearest") + sky
        return m

    def model(self, p) -> np.ndarray:
        return self.model_grid(p)[self.sel]

    def resid(self, p):
        return (self.d - self.model(p)) / self.e


def fit_least_squares(prob: Problem) -> dict:
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = least_squares(prob.resid, prob.spec.p0, bounds=(prob.spec.lower, prob.spec.upper),
                            loss="soft_l1", f_scale=3.0, x_scale="jac", max_nfev=3000)
    dof = max(res.fun.size - res.x.size, 1)
    chi2r = float(np.sum(((prob.d - prob.model(res.x)) / prob.e) ** 2) / dof)
    try:
        perr = np.sqrt(np.diag(np.linalg.inv(res.jac.T @ res.jac) * chi2r))
    except np.linalg.LinAlgError:
        perr = np.full(res.x.size, np.nan)
    best = prob.spec.to_dict(res.x)
    return {"method": f"2D least_squares on {prob.bi.factor}x{prob.bi.factor} blocks (soft_l1)",
            "x": res.x, "params": best, "errors": dict(zip(prob.spec.names, map(float, perr))),
            "chi2_red": chi2r, "n_data": int(prob.d.size), "nfev": int(res.nfev),
            "success": bool(res.success), "message": res.message,
            "seconds": round(time.time() - t0, 1),
            "derived": derived_quantities(best, config.KPC_PER_ARCMIN)}


def _log_prob(theta, prob: Problem):
    p, lnf = theta[:-1], theta[-1]
    if np.any(p < prob.spec.lower) or np.any(p > prob.spec.upper) or not (-6 < lnf < 1):
        return -np.inf
    m = prob.model(p)
    s2 = prob.e**2 + np.exp(2 * lnf) * m**2
    return -0.5 * np.sum((prob.d - m) ** 2 / s2 + np.log(2 * np.pi * s2))


def run_mcmc(prob: Problem, x0: np.ndarray, n_walkers: int = 32, n_steps: int = 2000,
             burn: int | None = None, seed: int = 1, progress: bool = False) -> dict:
    """emcee EnsembleSampler around the least-squares solution."""
    import emcee

    rng = np.random.default_rng(seed)
    ndim = x0.size + 1
    scale = 1e-3 * np.maximum(np.abs(x0), 1e-2)
    start = np.concatenate([x0, [np.log(0.2)]])
    p0 = start + rng.normal(size=(n_walkers, ndim)) * np.concatenate([scale, [1e-2]])
    p0[:, :-1] = np.clip(p0[:, :-1], prob.spec.lower + 1e-9, prob.spec.upper - 1e-9)
    t0 = time.time()
    sampler = emcee.EnsembleSampler(n_walkers, ndim, _log_prob, args=(prob,))
    # emcee seeds each sampler from OS entropy; seed it so runs are reproducible
    sampler.random_state = np.random.RandomState(seed).get_state()
    sampler.run_mcmc(p0, n_steps, progress=progress)
    try:
        tau = sampler.get_autocorr_time(tol=0)
    except Exception:  # noqa: BLE001
        tau = np.full(ndim, np.nan)
    if burn is None:
        burn = int(min(n_steps // 2, 3 * np.nanmax(tau))) if np.isfinite(tau).all() else n_steps // 2
    thin = max(1, int(np.nanmin(tau) / 2)) if np.isfinite(tau).all() else 1
    chain = sampler.get_chain(discard=burn, thin=thin, flat=True)
    names = prob.spec.names + ["ln_f"]
    pct = np.percentile(chain, [16, 50, 84], axis=0)
    summary = {n: {"median": float(pct[1, i]), "minus": float(pct[1, i] - pct[0, i]),
                   "plus": float(pct[2, i] - pct[1, i])} for i, n in enumerate(names)}
    # derived quantities propagated through the chain
    der = [derived_quantities(prob.spec.to_dict(s[:-1]), config.KPC_PER_ARCMIN)
           for s in chain[:: max(1, len(chain) // 2000)]]
    der_summary = {}
    for k in der[0]:
        v = np.array([dd[k] for dd in der], float)
        q16, q50, q84 = np.percentile(v, [16, 50, 84])
        der_summary[k] = {"median": float(q50), "minus": float(q50 - q16), "plus": float(q84 - q50)}
    return {"method": "emcee EnsembleSampler, Gaussian likelihood with fractional model error f",
            "n_walkers": n_walkers, "n_steps": n_steps, "burn": burn, "thin": thin,
            "autocorr_steps": dict(zip(names, map(float, tau))),
            "chain_ok": bool(np.isfinite(tau).all() and n_steps > 50 * np.nanmax(tau)),
            "acceptance": float(np.mean(sampler.acceptance_fraction)),
            "seconds": round(time.time() - t0, 1), "params": summary,
            "derived": der_summary, "_chain": chain, "_names": names}


_GLOBAL_PROB = None  # set before forking the worker pool (emcee parallel tutorial pattern)


def _log_prob_global(theta):
    return _log_prob(theta, _GLOBAL_PROB)


def _initial_walkers(prob, x0, n_walkers, rng):
    ndim = x0.size + 1
    scale = 1e-3 * np.maximum(np.abs(x0), 1e-2)
    start = np.concatenate([x0, [np.log(0.2)]])
    p0 = start + rng.normal(size=(n_walkers, ndim)) * np.concatenate([scale, [1e-2]])
    p0[:, :-1] = np.clip(p0[:, :-1], prob.spec.lower + 1e-9, prob.spec.upper - 1e-9)
    return p0


def summarise_chain(prob, chain, names) -> tuple[dict, dict]:
    pct = np.percentile(chain, [16, 50, 84], axis=0)
    summary = {n: {"median": float(pct[1, i]), "minus": float(pct[1, i] - pct[0, i]),
                   "plus": float(pct[2, i] - pct[1, i])} for i, n in enumerate(names)}
    der = [derived_quantities(prob.spec.to_dict(s[:-1]), config.KPC_PER_ARCMIN)
           for s in chain[:: max(1, len(chain) // 2000)]]
    der_summary = {}
    for k in der[0]:
        v = np.array([dd[k] for dd in der], float)
        q16, q50, q84 = np.percentile(v, [16, 50, 84])
        der_summary[k] = {"median": float(q50), "minus": float(q50 - q16), "plus": float(q84 - q50)}
    return summary, der_summary


def run_mcmc_converged(prob: Problem, x0: np.ndarray, n_walkers: int = 32, max_steps: int = 30000,
                       check_every: int = 500, tau_factor: float = 50.0, rel_change: float = 0.01,
                       n_proc: int = 1, seed: int = 1, checkpoint=None, log=print,
                       on_check=None) -> dict:
    """emcee run with convergence monitoring (emcee docs, "Saving & monitoring progress").

    Every ``check_every`` steps the integrated autocorrelation time tau is estimated
    (per-walker estimator, ``get_autocorr_time(tol=0)``). The run stops when, for every
    parameter, the chain is longer than ``tau_factor`` x tau and tau changed by less
    than ``rel_change`` since the previous check. The emcee autocorrelation tutorial
    gives F >= 50 as the minimum for trustworthy tau; its monitoring example uses 100.
    Burn-in = 2 max(tau), thin = 0.5 min(tau) (monitor tutorial). With n_proc > 1 a
    forked multiprocessing pool evaluates walkers in parallel, with the problem held
    as a module global so it is pickled once (emcee parallel tutorial)."""
    import multiprocessing as mp

    import emcee

    global _GLOBAL_PROB
    rng = np.random.default_rng(seed)
    p0 = _initial_walkers(prob, x0, n_walkers, rng)
    ndim = p0.shape[1]
    _GLOBAL_PROB = prob
    pool = mp.get_context("fork").Pool(n_proc) if n_proc > 1 else None
    t0 = time.time()
    history, old_tau, converged = [], np.inf, False
    try:
        sampler = emcee.EnsembleSampler(n_walkers, ndim, _log_prob_global, pool=pool)
        # emcee seeds each sampler from OS entropy (np.random.mtrand.RandomState()); seed it from
        # ``seed`` so a run is reproducible regardless of what ran before (found via V-25 reruns)
        sampler.random_state = np.random.RandomState(seed).get_state()
        for _ in sampler.sample(p0, iterations=max_steps):
            it = sampler.iteration
            if it % check_every:
                continue
            tau = sampler.get_autocorr_time(tol=0)
            change = float(np.max(np.abs(old_tau - tau) / tau)) if np.all(np.isfinite(old_tau)) else np.inf
            history.append({"step": it, "tau_max": float(tau.max()), "tau_mean": float(tau.mean()),
                            "max_rel_change": change, "seconds": round(time.time() - t0, 1)})
            log(f"step {it}: tau_max {tau.max():.1f} (N/tau {it / tau.max():.1f}), "
                f"max rel. change {change:.3f}, {time.time() - t0:.0f} s")
            if on_check is not None:
                on_check(history)
            if checkpoint is not None and it % (5 * check_every) == 0:
                checkpoint(sampler)
            if np.all(tau * tau_factor < it) and change < rel_change:
                converged = True
                break
            old_tau = tau
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        _GLOBAL_PROB = None
    n_steps = sampler.iteration
    tau = sampler.get_autocorr_time(tol=0)
    burn, thin = int(2 * tau.max()), max(1, int(0.5 * tau.min()))
    chain = sampler.get_chain(discard=burn, thin=thin, flat=True)
    names = prob.spec.names + ["ln_f"]
    summary, der_summary = summarise_chain(prob, chain, names)
    return {"method": "emcee EnsembleSampler, Gaussian likelihood with fractional model error f; "
                      "convergence-monitored run",
            "n_walkers": n_walkers, "n_steps": int(n_steps), "burn": burn, "thin": thin,
            "autocorr_steps": dict(zip(names, map(float, tau))),
            "converged": converged, "tau_factor_required": tau_factor,
            "n_over_tau_min": float(n_steps / tau.max()),
            "chain_ok": bool(n_steps > 50 * tau.max()),
            "meets_100_tau": bool(n_steps > 100 * tau.max()),
            "n_independent_samples": int(n_walkers * (n_steps - burn) / tau.max()),
            "acceptance": float(np.mean(sampler.acceptance_fraction)),
            "seconds": round(time.time() - t0, 1), "n_proc": n_proc, "history": history,
            "params": summary, "derived": der_summary, "_chain": chain, "_names": names}


# --------------------------------------------------------------------------- joint sky + galaxy
def raw_channel(prep, ch: str) -> np.ndarray:
    """Channel *before* sky subtraction: sky-subtracted data + that channel's polynomial sky."""
    from astropy.modeling.models import Polynomial2D

    ny, nx = prep.data.shape
    co = prep.meta["sky"]["per_channel"][ch]["coeffs"]
    deg = max(int(n.split("_")[0][1:]) + int(n.split("_")[1]) for n in co)
    P = Polynomial2D(deg)
    P.parameters = [co[n] for n in P.param_names]
    gy, gx = np.mgrid[:ny, :nx]
    return (prep.channels[ch] + P(2 * gx / (nx - 1) - 1, 2 * gy / (ny - 1) - 1)).astype(np.float32)


def fit_joint_sky(bi: BinnedImage, spec: ParamSpec, shape, sky_degree: int = 4, r_min: float = 1.0) -> dict:
    """Galaxy model + polynomial sky fitted simultaneously to the *raw* binned image.

    The sky polynomial is linear in its coefficients, so it is solved exactly for
    every trial galaxy model by weighted linear least squares (variable projection,
    Golub & Pereyra 1973). Only the galaxy parameters go to the non-linear soft-L1
    optimiser. This is the floating-sky approach of GALFIT (Peng et al. 2002) and
    the test of Courteau et al. (2011). It stops a sky fitted separately outside
    1.2 R25 from absorbing faint outer-disc light. The degree should be the one
    cross-validation selects on blank sky (prepare_image), not tuned to the galaxy.
    """
    ny, nx = shape
    r = np.hypot(bi.xi, bi.eta)
    sel = bi.good & np.isfinite(bi.data) & (r >= r_min)
    by, bx = np.mgrid[:bi.data.shape[0], :bi.data.shape[1]]
    bu = 2 * ((bx + 0.5) * bi.factor) / (nx - 1) - 1
    bv = 2 * ((by + 0.5) * bi.factor) / (ny - 1) - 1
    terms = [(i, j) for i in range(sky_degree + 1) for j in range(sky_degree + 1 - i)]
    A = np.column_stack([bu[sel] ** i * bv[sel] ** j for i, j in terms])
    w = 1.0 / bi.error[sel]
    M = np.linalg.pinv(A * w[:, None])
    ev = BlockEvaluator(bi)
    d = bi.data[sel]
    names = [n for n in spec.names if n != "sky"]
    idx = [spec.names.index(n) for n in names]
    lo, hi, x0 = spec.lower[idx], spec.upper[idx], spec.p0[idx]

    def gal(x):
        prm = dict(zip(names, x))
        prm.update({k: v for k, v in spec.fixed.items() if k != "sky"})
        prm["sky"] = 0.0
        return ev(bulge_disc, prm)[sel], prm

    def resid(x):
        g, _ = gal(x)
        c = M @ ((d - g) * w)
        return (d - g - A @ c) * w

    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = least_squares(resid, x0, bounds=(lo, hi), loss="soft_l1", f_scale=3.0,
                            x_scale="jac", max_nfev=1000)
    g, prm = gal(res.x)
    c = M @ ((d - g) * w)
    dof = max(res.fun.size - res.x.size - len(terms), 1)
    chi2r = float(np.sum(((d - g - A @ c) * w) ** 2) / dof)
    try:
        perr = np.sqrt(np.diag(np.linalg.inv(res.jac.T @ res.jac) * chi2r))
    except np.linalg.LinAlgError:
        perr = np.full(res.x.size, np.nan)
    return {"method": f"joint galaxy + degree-{sky_degree} polynomial sky (variable projection, soft_l1)",
            "params": prm, "errors": dict(zip(names, map(float, perr))), "sky_terms": terms,
            "sky_coeffs": c.tolist(), "chi2_red": chi2r, "n_data": int(sel.sum()), "nfev": int(res.nfev),
            "success": bool(res.success), "seconds": round(time.time() - t0, 1),
            "derived": derived_quantities(prm, config.KPC_PER_ARCMIN)}
