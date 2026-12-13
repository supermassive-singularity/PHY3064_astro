"""Per-pixel uncertainty map.

The Seestar header gives the gain setting (``GAIN=200``) but not the
conversion in e-/ADU, and the stack is an average of registered,
interpolated frames. An *effective* gain is therefore derived from the image
itself. The noise model is

    var(S) = var_sky + S / g_eff,

where S is the local smooth (sky-subtracted) signal.

* ``sky_level_gain`` (used): g_eff = (sky - pedestal) / var_sky.
* ``effective_gain`` (diagnostic): a photon-transfer fit of block variance
  against S. For M31 in this frame the galaxy is fainter than the sky almost
  everywhere, and resolved structure inflates the variance where it is
  bright, so this fit is not reliable.

Caveat: interpolation during stacking correlates neighbouring pixels, so
per-pixel variance underestimates the noise in binned quantities. Later
estimators should inflate binned errors or use a correlation correction.
"""

from __future__ import annotations

import numpy as np
from astropy.stats import sigma_clipped_stats


def _block_view(a, b):
    ny, nx = (a.shape[0] // b) * b, (a.shape[1] // b) * b
    return a[:ny, :nx].reshape(ny // b, b, nx // b, b).swapaxes(1, 2).reshape(ny // b, nx // b, b * b)


def effective_gain(highpass: np.ndarray, smooth_signal: np.ndarray, mask: np.ndarray,
                   block: int = 16, n_bins: int = 20, min_count: int = 10) -> dict:
    """Fit var = a + S / g over blocks. Returns g_eff in ADU^-1 (NaN if it fails)."""
    hp = np.where(mask, np.nan, highpass)
    hb, sb = _block_view(hp, block), _block_view(smooth_signal, block)
    good = np.isfinite(hb).sum(axis=2) > 0.7 * block * block
    _, _, std = sigma_clipped_stats(hb[good], axis=1, sigma=3.0)
    sig = np.nanmean(sb[good], axis=1)
    var = std**2
    ok = np.isfinite(var) & np.isfinite(sig) & (sig > 0)
    sig, var = sig[ok], var[ok]
    if sig.size < 50:
        return {"g_eff": np.nan, "var0": np.nan, "n_blocks": int(sig.size)}
    # Median variance in log-spaced signal bins. Most blocks are sky, so
    # quantile bins would give no leverage at high S. Bins need >= min_count
    # blocks, and each is weighted by sqrt(count).
    edges = np.geomspace(max(sig.min(), 1.0), sig.max(), n_bins + 1)
    idx = np.digitize(sig, edges) - 1
    s_b, v_b, w_b = [], [], []
    for i in range(n_bins):
        sel = idx == i
        if sel.sum() >= min_count:
            s_b.append(np.median(sig[sel]))
            v_b.append(np.median(var[sel]))
            w_b.append(np.sqrt(sel.sum()))
    s_b, v_b = np.array(s_b), np.array(v_b)
    if s_b.size < 3:
        return {"g_eff": np.nan, "var0": np.nan, "n_blocks": int(sig.size)}
    slope, var0 = np.polyfit(s_b, v_b, 1, w=np.array(w_b))
    g = 1.0 / slope if slope > 0 else np.nan
    return {"g_eff": float(g), "var0": float(var0), "n_blocks": int(sig.size),
            "bin_signal": s_b.tolist(), "bin_var": v_b.tolist()}


def sky_level_gain(sky_level_adu: float, pedestal_adu: float, sky_rms_adu: float) -> float:
    """Effective gain assuming sky photon noise dominates the sky variance.

    g_eff = (sky - pedestal) / sigma_sky^2. Read noise and the pedestal
    uncertainty both lower this value, which makes the source Poisson term
    S / g_eff conservative (overestimated). This is the estimator used for
    the error map. The photon-transfer fit (``effective_gain``) is kept only
    as a diagnostic, because M31 is far fainter than the sky over most of
    the frame, and resolved structure dominates the variance where it is
    bright."""
    return float((sky_level_adu - pedestal_adu) / sky_rms_adu**2)


def error_map(smooth_signal: np.ndarray, sky_rms: float, g_eff: float) -> np.ndarray:
    """sigma = sqrt(sky_rms^2 + max(S, 0) / g_eff), from the smooth signal S."""
    var = np.full(smooth_signal.shape, sky_rms**2, dtype=np.float32)
    if np.isfinite(g_eff) and g_eff > 0:
        var += np.clip(smooth_signal, 0, None).astype(np.float32) / np.float32(g_eff)
    return np.sqrt(var)
