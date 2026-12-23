# -*- coding: utf-8 -*-
"""
Exponential decay of pairwise correlations with delta RF, corr = a * exp(-dRF / tau) + c (a >= 0): weighted fits per
session, fits of the mean curve over sessions with a bootstrap over sessions, and the comparison of tau between two
pair groups (07a: PM L2/3 vs PM L5 targets; 08a: labeled vs unlabeled sources).
Single-session fits often fail at k = 1 (shallow, noisy curves), so the paired test between groups is used only when
most sessions have both fits (compare_session_tau), and the mean-curve bootstrap (bootstrap_mean_tau) is the more
robust comparison: the same resampled sessions are used for every group, so the difference between groups is paired.
"""

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import wilcoxon, mannwhitneyu

TAU_BOUNDS  = (0.5, 200)    # deg; fits ending on a bound are discarded
RELSE_THR   = 1.0           # per-session fits with SE(tau) / tau above this are discarded (tau undetermined)
MIN_BINS    = 4             # min number of delta RF bins with data to fit a curve


def expdecay(x, a, tau, c):
    return a * np.exp(-x / tau) + c


def _p0(x, y, tau_bounds):
    return [max(y[0] - y[-1], 1e-4), np.clip((x[-1] - x[0]) / 3, tau_bounds[0] * 1.01, tau_bounds[1] * 0.99), y[-1]]


def _on_bound(tau, tau_bounds):
    return np.isclose(tau, tau_bounds[0], rtol=1e-3) or np.isclose(tau, tau_bounds[1], rtol=1e-3)


def fit_decay(x, y, n, min_counts, tau_bounds=TAU_BOUNDS, relse_thr=RELSE_THR, min_bins=MIN_BINS):
    """Weighted fit (n pairs per bin, sigma = 1/sqrt(n)) of one session's curve, bins with n >= min_counts. Returns
    (a, tau, c, relSE of tau); NaN if the fit fails, tau ends on a bound, there is no decay (a ~ 0) or tau is
    undetermined (relSE > relse_thr)."""
    ok = np.isfinite(y) & (n >= min_counts)
    if ok.sum() < min_bins:
        return np.full(4, np.nan)
    x, y, n = x[ok], y[ok], n[ok]
    try:
        popt, pcov = curve_fit(expdecay, x, y, p0=_p0(x, y, tau_bounds), sigma=1 / np.sqrt(n), maxfev=10000,
                               bounds=([0, tau_bounds[0], -np.inf], [np.inf, tau_bounds[1], np.inf]))
    except (RuntimeError, ValueError):
        return np.full(4, np.nan)
    relse = np.sqrt(pcov[1, 1]) / popt[1]
    if _on_bound(popt[1], tau_bounds) or popt[0] < 1e-6 or not np.isfinite(relse) or relse > relse_thr:
        return np.append(np.full(3, np.nan), relse)
    return np.append(popt, relse)


def mean_curve(M, min_frac=0.5):
    """Mean over sessions (first axis) per bin; NaN where fewer than min_frac of the sessions have data."""
    M   = np.asarray(M, dtype=float)
    n   = np.sum(np.isfinite(M), axis=0)
    with np.errstate(invalid='ignore'):
        m = np.nanmean(M, axis=0) if len(M) else np.full(M.shape[1:], np.nan)
    m   = np.where(n < min_frac * len(M), np.nan, m)
    return m


def fit_mean_curve(x, y, tau_bounds=TAU_BOUNDS, min_bins=MIN_BINS):
    """Unweighted fit to a mean curve. Returns (a, tau, c); NaN if it fails, there is no decay or tau ends on a bound
    (no SE criterion: the bootstrap gives the uncertainty)."""
    ok  = np.isfinite(y)
    if ok.sum() < min_bins:
        return np.full(3, np.nan)
    x, y = x[ok], y[ok]
    try:
        popt, _ = curve_fit(expdecay, x, y, p0=_p0(x, y, tau_bounds), maxfev=10000,
                            bounds=([0, tau_bounds[0], -np.inf], [np.inf, tau_bounds[1], np.inf]))
    except (RuntimeError, ValueError):
        return np.full(3, np.nan)
    if _on_bound(popt[1], tau_bounds) or popt[0] < 1e-6:
        return np.full(3, np.nan)
    return popt


def bootstrap_mean_tau(M, x, n_boot=1000, seed=0, **fitkw):
    """M: sessions x groups x bins (per-session bin means). Fits the mean curve of every group (obs: groups x 3) and,
    per bootstrap resample of the sessions (the same sessions for all groups), its tau (tb: n_boot x groups)."""
    rng     = np.random.default_rng(seed)
    nS, nG  = M.shape[:2]
    obs     = np.array([fit_mean_curve(x, mean_curve(M[:, ig]), **fitkw) for ig in range(nG)]).reshape(nG, 3)
    tb      = np.full((n_boot, nG), np.nan)
    for ib in range(n_boot):
        idx = rng.integers(0, nS, nS)
        tb[ib] = [fit_mean_curve(x, mean_curve(M[idx, ig]), **fitkw)[1] for ig in range(nG)]
    return obs, tb


def boot_ci(v, alpha=0.05):
    """Percentile CI of the finite values of v."""
    v   = v[np.isfinite(v)]
    return (np.percentile(v, 100 * alpha / 2), np.percentile(v, 100 * (1 - alpha / 2))) if len(v) else (np.nan, np.nan)


def boot_diff(tb_a, tb_b, alpha=0.05):
    """Bootstrap difference tb_a - tb_b (same resamples): CI and two-sided p (twice the smaller tail fraction)."""
    d   = tb_a - tb_b
    d   = d[np.isfinite(d)]
    if not len(d):
        return np.nan, np.nan, np.nan
    lo, hi = boot_ci(d, alpha)
    return lo, hi, min(1, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))


def compare_session_tau(ta, tb, min_paired_frac=0.8):
    """Per-session tau of two groups (NaN = no valid fit). Wilcoxon signed-rank on the sessions with both fits if
    these are >= min_paired_frac of all sessions, else Mann-Whitney on all valid fits of each group.
    Returns (test name, p, n label)."""
    both = np.isfinite(ta) & np.isfinite(tb)
    if both.sum() >= min_paired_frac * len(ta) and both.sum() > 1:
        return 'Wilcoxon', wilcoxon(ta[both], tb[both])[1], 'n=%d paired' % both.sum()
    a, b = ta[np.isfinite(ta)], tb[np.isfinite(tb)]
    p   = mannwhitneyu(a, b)[1] if min(len(a), len(b)) > 1 else np.nan
    return 'Mann-Whitney', p, 'n=%d vs %d' % (len(a), len(b))
