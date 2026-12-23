# -*- coding: utf-8 -*-
"""
Significance of individual pairwise correlations (sign of the correlation of a pair) and the fraction of
significantly positive / negative pairs as a function of pair geometry. signed_logp_matrix runs the whole test on one
data matrix: used by 01b_run_pairwise (stored for every session as <corr>_logp, loaded by load_pairwise and used by
corr_lib.bin_corr_deltarf_ses for filtersign / method='frac') and by 06i_run_corr_sign (calibration, k = 3, V1/PM).

Summary of the test (details below): z = r / Bartlett sd per pair, then one-sided p-values per tail from a
circular-shift null stratified by the pair's tail shape (StratifiedNull); the Gaussian p-value alone is not valid for
sparse deconvolved activity (asymmetric heavy-tailed null, see the stratified null section).

The variance: under H0 (two independent, autocorrelated series of T samples) the sample correlation r has, to first
order, variance (Bartlett 1935, 1946; Pyper & Peterman 1998)
    var(r) = (1/T_dof) * [1 + 2 * sum_{k=1..L} w_k rho_x(k) rho_y(k)],   w_k = (T - k) / T
with rho_x, rho_y the autocorrelation functions of the two series. With A the neurons x L matrix of autocorrelations
this is one matrix product for all pairs at once: S = 1 + 2 (A * w) A^T. z = r / sqrt(var(r)) is ~N(0,1) under H0;
a pair is significantly positive (negative) if z > z_crit (z < -z_crit), z_crit = norm.isf(alpha / 2). The test is
calibrated against a circular-shift null (each neuron's series shifted by an independent random offset: independence
with the autocorrelation kept).

Two kinds of data, both turned into a standardized neurons x samples matrix Z (rows mean 0, variance 1), so that the
correlation matrix is Z Z^T / T:
    SP (trace correlation): the traces binned as in 01b (params['trace_corr_binwidth'], last incomplete bin dropped);
       T_dof = number of bins.
    GR (noise correlation): the trial responses (respmat) minus the condition (direction) mean, standardized per
       condition and pooled over conditions in trial order; Z Z^T / T is then the trial-weighted mean of the
       per-condition correlations (= the 01b noise_corr, which averages the conditions unweighted; GR conditions have
       equal trial numbers up to 1). T_dof = trials - conditions.
FA mode removal (Rosenbaum et al. 2017, Nat Neurosci; bioRxiv 2016): the first k factors of a factor analysis
(rfgeometry.utils.corr_lib.remove_fa_mode, as in 01b) are removed from the (binned / residual) data before standardizing;
for GR per condition, as 01b's noise_corr_FA.
"""
import numpy as np
from scipy import stats
from scipy.optimize import brentq

from rfgeometry.utils.corr_lib import remove_fa_mode
from rfgeometry.utils.params import params


# ---------------------------------------------------------------------------------------------------------------
# Data matrices
# ---------------------------------------------------------------------------------------------------------------
def binned_traces(calciumdata, fs, binwidth=None):
    """Traces (time x neurons, as ses.calciumdata) averaged in bins of binwidth s (default
    params['trace_corr_binwidth']), last incomplete bin dropped, as corr_lib.compute_trace_correlation. Returns
    neurons x bins (float64) and the number of frames per bin."""
    binwidth    = params['trace_corr_binwidth'] if binwidth is None else binwidth
    nfr         = max(int(np.round(fs * binwidth)), 1)
    data        = np.asarray(calciumdata, dtype=float).T
    nbins       = data.shape[1] // nfr
    return data[:, :nbins * nfr].reshape(data.shape[0], nbins, nfr).mean(axis=2), nfr


def standardize_rows(X):
    """Rows to mean 0, variance 1 (ddof 0). Rows without variance become NaN."""
    X           = X - X.mean(axis=1, keepdims=True)
    sd          = X.std(axis=1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        Z       = X / sd
    Z[(sd == 0).ravel()] = np.nan
    return Z


def trace_matrix(B, k_fa=0, areas=None):
    """SP: binned traces B (neurons x bins) -> standardized Z after removing the first k_fa FA factors, fitted per
    area (areas: label per neuron; None = one area), as 01b's trace_corr_FA."""
    B           = B - B.mean(axis=1, keepdims=True)
    areas       = np.zeros(B.shape[0]) if areas is None else np.asarray(areas)
    if k_fa > 0:
        B       = remove_fa_mode(B, areas, n_components=k_fa)
    return standardize_rows(B)


def noise_matrix(respmat, cond, k_fa=0, min_trials=None, areas=None, fa_scope='condition'):
    """GR/GN: responses (neurons x trials) -> residuals per condition (minus the condition mean), first k_fa FA
    factors removed per area (areas: label per neuron; None = one area; as corr_lib.compute_noise_corr_fa),
    standardized per condition, pooled in trial order. fa_scope 'condition' (default): FA fitted per condition (01b
    noise_corr_FA); 'pooled': one FA per area on the residuals of all kept conditions together (01b noise_corr_FApool).
    Conditions with < min_trials (default params['noise_min_trials']) trials are dropped. Returns Z (neurons x
    kept trials, trial order) and the number of conditions kept."""
    if fa_scope not in ('condition', 'pooled'):
        raise ValueError("fa_scope must be 'condition' or 'pooled'")
    min_trials  = params['noise_min_trials'] if min_trials is None else min_trials
    X           = np.asarray(respmat, dtype=float)
    areas       = np.zeros(X.shape[0]) if areas is None else np.asarray(areas)
    R           = np.full(X.shape, np.nan)
    keep        = np.zeros(X.shape[1], dtype=bool)
    groups      = []
    for c in np.unique(cond):
        idx     = np.where(cond == c)[0]
        if len(idx) < min_trials:
            continue
        Rc      = X[:, idx] - X[:, idx].mean(axis=1, keepdims=True)
        if k_fa > 0 and fa_scope == 'condition':
            Rc  = remove_fa_mode(Rc, areas, n_components=k_fa)
        R[:, idx] = Rc
        keep[idx] = True
        groups.append(idx)
    if k_fa > 0 and fa_scope == 'pooled' and len(groups):
        R[:, keep] = remove_fa_mode(R[:, keep], areas, n_components=k_fa)
    Z           = np.full(X.shape, np.nan)
    for idx in groups:
        Z[:, idx] = standardize_rows(R[:, idx])
    return Z[:, keep], len(groups)


def corr_from_Z(Z):
    """Correlation matrix Z Z^T / T of standardized rows; rows with NaN give NaN. NaN diagonal, float64."""
    bad         = np.any(~np.isfinite(Z), axis=1)
    Zc          = np.where(bad[:, None], 0, Z)
    r           = Zc @ Zc.T / Z.shape[1]
    r[bad, :]   = np.nan
    r[:, bad]   = np.nan
    np.fill_diagonal(r, np.nan)
    return r


# ---------------------------------------------------------------------------------------------------------------
# Autocorrelation and the null variance of r
# ---------------------------------------------------------------------------------------------------------------
def acf_rows(Z, maxlag):
    """Autocorrelation of each row of Z (neurons x T, standardized) at lags 1..maxlag (biased estimator, FFT).
    Returns neurons x maxlag (float32); NaN rows stay NaN."""
    T           = Z.shape[1]
    nfft        = int(2 ** np.ceil(np.log2(2 * T)))
    Zc          = np.where(np.isfinite(Z), Z, 0)
    f           = np.fft.rfft(Zc, n=nfft, axis=1)
    acov        = np.fft.irfft(f * np.conj(f), n=nfft, axis=1)[:, :maxlag + 1]
    with np.errstate(invalid='ignore', divide='ignore'):
        A       = acov[:, 1:] / acov[:, [0]]
    A[np.any(~np.isfinite(Z), axis=1)] = np.nan
    return A.astype(np.float32)


def null_sd(A, T, T_dof=None, L=None, min_factor=0.5):
    """Bartlett standard deviation of r under H0 for all pairs: sqrt(S / T_dof), S = 1 + 2 sum_k w_k A_ik A_jk over
    lags 1..L (default all columns of A), w_k = (T - k) / T. L=0 gives the naive 1/sqrt(T_dof). S is clipped below at
    min_factor (guards against noisy, alternating autocorrelation estimates). Returns neurons x neurons."""
    T_dof       = T if T_dof is None else T_dof
    L           = A.shape[1] if L is None else L
    N           = A.shape[0]
    if L == 0:
        return np.full((N, N), 1 / np.sqrt(T_dof))
    Al          = np.asarray(A[:, :L], dtype=float)
    w           = 1 - np.arange(1, L + 1) / T
    S           = 1 + 2 * (Al * w) @ Al.T
    S           = np.clip(S, min_factor, None)
    return np.sqrt(S / T_dof)


def zcrit(alpha):
    """Two-sided critical z for significance level alpha."""
    return stats.norm.isf(alpha / 2)


def old_rcrit(n, p_thr):
    """|r| threshold of the old corr_lib.filter_corr_p criterion: t-distribution *pdf* (not a p-value) of
    t = r sqrt((n-2)/(1-r^2)) below p_thr, with n the number of imaging frames (SP) or trials (GR) as in
    bin_corr_deltarf_ses. Kept to compare with the earlier posf/negf maps."""
    tstar       = brentq(lambda t: stats.t.pdf(t, n - 2) - p_thr, 0, 50)
    return tstar / np.sqrt(n - 2 + tstar ** 2)


# ---------------------------------------------------------------------------------------------------------------
# Circular-shift null
# ---------------------------------------------------------------------------------------------------------------
def circular_shift_null(Z, nshift=10, minshift=None, seed=0):
    """Null correlations: per surrogate every neuron's (row's) series is circularly shifted by an independent random
    offset (minshift .. T - minshift samples, default T // 10) and correlated with the unshifted data (all ordered
    pairs i != j: shifted i with unshifted j are independent series with the original autocorrelation). Yields
    (neurons x neurons) null correlation matrices with NaN diagonal."""
    rng         = np.random.default_rng(seed)
    N, T        = Z.shape
    minshift    = T // 10 if minshift is None else minshift
    bad         = np.any(~np.isfinite(Z), axis=1)
    Zc          = np.where(bad[:, None], 0, Z)
    tidx        = np.arange(T)[None, :]
    for _ in range(nshift):
        off     = rng.integers(minshift, T - minshift, size=N)[:, None]
        Zs      = np.take_along_axis(Zc, (tidx + off) % T, axis=1)
        r       = Zs @ Zc.T / T
        r[bad, :] = np.nan
        r[:, bad] = np.nan
        np.fill_diagonal(r, np.nan)
        yield r


# ---------------------------------------------------------------------------------------------------------------
# Stratified empirical null (the test used in 06i/06j)
# ---------------------------------------------------------------------------------------------------------------
# The Gaussian approximation fails in the tails for sparse (deconvolved) activity: the products x_t y_t of two skewed,
# heavy-tailed series give a null distribution of r with skew ~ m3x m3y / sqrt(T) and excess kurtosis
# ~ (m4x m4y - 3) / T (m3, m4: third and fourth moments of the standardized series). The positive tail is then too
# heavy and the negative tail too light, more so for sparser pairs (06i pilot: at alpha = 0.01, 1.2-4x the nominal
# false positives in the positive tail, 0.1-0.8x in the negative tail, SP V1). Therefore: z = r / Bartlett sd per pair,
# pairs grouped in strata of log(m4_i m4_j) (quantiles over the session's pairs), and per stratum the circular-shift
# null distribution of z gives one-sided empirical p-values for both tails.

def neuron_moments(Z):
    """Third and fourth moments of the standardized rows of Z (skewness and kurtosis, not excess)."""
    return np.nanmean(Z ** 3, axis=1), np.nanmean(Z ** 4, axis=1)


def pair_strata(m4, nstrata=20, edges=None):
    """Stratum per pair (neurons x neurons, int16; -1 for NaN pairs and the diagonal) from log(m4_i m4_j), with edges
    at quantiles of the off-diagonal pairs (or given edges). Returns strata, edges."""
    lm          = np.log(m4)
    K           = lm[:, None] + lm[None, :]
    np.fill_diagonal(K, np.nan)
    if edges is None:
        edges   = np.nanquantile(K, np.linspace(0, 1, nstrata + 1))
        edges[0], edges[-1] = -np.inf, np.inf
    S           = (np.digitize(K, edges) - 1).astype(np.int16)
    S           = np.clip(S, 0, len(edges) - 2)
    S[~np.isfinite(K)] = -1
    return S, edges


class StratifiedNull:
    """Sorted null z values per stratum (from circular-shift surrogates); signed one-sided p-values for data."""

    def __init__(self, z_null, s_null, nstrata):
        self.sorted = [np.sort(z_null[s_null == i]) for i in range(nstrata)]

    def signed_logp(self, z, s):
        """Signed -log10 one-sided p for each value of z (1D) in stratum s (1D): +(-log10 p_upper) if z lies in the
        upper tail (p_upper < p_lower), -(-log10 p_lower) otherwise. p = (#null at least as extreme + 1) / (n + 1).
        Significantly positive at level alpha (two-sided): out > -log10(alpha / 2); negative: out < log10(alpha / 2).
        NaN where z is NaN or s < 0."""
        out         = np.full(z.shape, np.nan)
        for i, zs in enumerate(self.sorted):
            idx     = np.where((s == i) & np.isfinite(z))[0]
            if len(idx) == 0 or len(zs) == 0:
                continue
            n       = len(zs)
            pu      = (n - np.searchsorted(zs, z[idx], side='left') + 1) / (n + 1)
            pl      = (np.searchsorted(zs, z[idx], side='right') + 1) / (n + 1)
            out[idx] = np.where(pu < pl, -np.log10(pu), np.log10(pl))
        return out


def bh_reject(p, q=0.05):
    """Benjamini-Hochberg: boolean rejections for p-values p (1D, NaN ignored = not rejected) at FDR q."""
    rej         = np.zeros(p.shape, dtype=bool)
    ok          = np.where(np.isfinite(p))[0]
    if len(ok) == 0:
        return rej
    order       = ok[np.argsort(p[ok])]
    m           = len(ok)
    below       = p[order] <= q * np.arange(1, m + 1) / m
    if np.any(below):
        rej[order[:np.max(np.where(below)[0]) + 1]] = True
    return rej


def signed_logp_matrix(Z, T_dof=None, maxlag=20, nstrata=20, nnull=20e6, seed=0):
    """The full test for one data matrix Z (neurons x samples, standardized rows, e.g. from trace_matrix or
    noise_matrix): z = r / Bartlett sd (lags 1..maxlag), circular-shift null (max(8, nnull / N^2) surrogates, seed)
    pooled in nstrata tail-shape strata, signed -log10 one-sided p per pair (StratifiedNull.signed_logp; + = upper
    tail). Same settings as 06i_run_corr_sign (calibrated there). Returns the full symmetric N x N matrix (float16,
    NaN diagonal and NaN for neurons without variance) and the correlation matrix r (float64)."""
    N, T        = Z.shape
    T_dof       = T if T_dof is None else T_dof
    r           = corr_from_Z(Z)
    sd          = null_sd(acf_rows(Z, maxlag), T, T_dof)
    _, m4       = neuron_moments(Z)
    S, _        = pair_strata(m4, nstrata)
    nshift      = int(max(8, np.ceil(nnull / max(N, 1) ** 2)))
    zs, ss      = [], []
    for rn in circular_shift_null(Z, nshift=nshift, seed=seed):
        ok      = np.isfinite(rn) & (S >= 0)
        zs.append((rn[ok] / sd[ok]).astype(np.float32))
        ss.append(S[ok])
    snull       = StratifiedNull(np.concatenate(zs), np.concatenate(ss), nstrata)
    del zs, ss
    iu          = np.triu_indices(N, k=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        v       = snull.signed_logp(r[iu] / sd[iu], S[iu])
    out         = np.full((N, N), np.nan, dtype=np.float16)
    out[iu]     = v
    out.T[iu]   = v
    return out, r


# ---------------------------------------------------------------------------------------------------------------
# Upper-triangle storage
# ---------------------------------------------------------------------------------------------------------------
def to_triu(M):
    """Upper triangle (k=1) of a symmetric matrix as a float32 vector."""
    return M[np.triu_indices(M.shape[0], k=1)].astype(np.float32)


def from_triu(v, N):
    """Symmetric N x N matrix (NaN diagonal) from its upper-triangle vector."""
    M           = np.full((N, N), np.nan, dtype=np.float32)
    iu          = np.triu_indices(N, k=1)
    M[iu]       = v
    M.T[iu]     = v
    return M


# ---------------------------------------------------------------------------------------------------------------
# Pair geometry and fast binning (same conventions as corr_lib.bin_corr_deltarf_ses)
# ---------------------------------------------------------------------------------------------------------------
def delta_rf_vectors(celldata, rf_type=None, rotate=False):
    """delta_az, delta_el (neurons x neurons): TARGET minus SOURCE (row i = source), optionally rotated by the source's
    preferred orientation (celldata['pref_ori']) exactly as bin_corr_deltarf_ses (x = delta az = collinear axis,
    +y = delta el = the source's preferred motion direction)."""
    rf_type     = params['rf_type'] if rf_type is None else rf_type
    el          = celldata['rf_el_' + rf_type].to_numpy(dtype=float)
    az          = celldata['rf_az_' + rf_type].to_numpy(dtype=float)
    delta_el    = el[None, :] - el[:, None]
    delta_az    = az[None, :] - az[:, None]
    if rotate:
        theta   = np.deg2rad(360 - celldata['pref_ori'].to_numpy(dtype=float))[:, None]
        c, s    = np.cos(theta), np.sin(theta)
        delta_el, delta_az = c * delta_el - s * delta_az, s * delta_el + c * delta_az
    return delta_az, delta_el


def bin_pairs_1d(x, mask, values, edges):
    """Mean of each matrix in values (dict name -> neurons x neurons) over the pairs in mask (symmetric boolean,
    diagonal False), binned by x. Every ordered pair has weight 1/2, so an unordered pair counts once. Returns
    (dict name -> bins means, counts per bin)."""
    xv          = x[mask]
    count       = np.histogram(xv, bins=edges)[0] / 2
    out         = {}
    for name, v in values.items():
        vv      = v[mask]
        ok      = np.isfinite(vv)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[name] = np.histogram(xv[ok], bins=edges, weights=vv[ok])[0] / (np.histogram(xv[ok], bins=edges)[0])
    return out, count


def bin_pairs_2d(delta_az, delta_el, mask, values, edges):
    """As bin_pairs_1d, in 2D: rows = delta el, columns = delta az (as bin_corr_deltarf_ses, for pcolor with
    x = delta az, y = delta el). mask need not be symmetric (e.g. a source-only tuning filter); each ordered pair in
    mask has weight 1/2."""
    xe, xa      = delta_el[mask], delta_az[mask]
    count       = np.histogram2d(xe, xa, bins=edges)[0] / 2
    out         = {}
    for name, v in values.items():
        vv      = v[mask]
        ok      = np.isfinite(vv)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[name] = (np.histogram2d(xe[ok], xa[ok], bins=edges, weights=vv[ok])[0] /
                         np.histogram2d(xe[ok], xa[ok], bins=edges)[0])
    return out, count


# ---------------------------------------------------------------------------------------------------------------
# Radial profiles per area pair from the 06i store, and the peak of the negative fraction (06k, 07h)
# ---------------------------------------------------------------------------------------------------------------
def rf_ok(celldata, rf_filter, rf_type=None):
    """Neurons with a usable RF: 'r2' = fit r2 > params['r2_thr']; 'sig' = v2 RF above the shuffle threshold
    (rf_sig_<rf_type>) and not an outlier (rf_outlier_<rf_type>)."""
    rf_type     = params['rf_type'] if rf_type is None else rf_type
    if rf_filter == 'r2':
        return (celldata['rf_r2_' + rf_type] > params['r2_thr']).to_numpy()
    if rf_filter == 'sig':
        return ((celldata['rf_sig_' + rf_type] == True) & (celldata['rf_outlier_' + rf_type] != True)).to_numpy()
    raise ValueError("rf_filter must be 'r2' or 'sig'")


def sign_profiles(sessions, corr_fields, areapairs, redges, rf_filter='sig', alpha=None, min_dist=None, xvar='drf'):
    """Per session, area pair and correlation field (e.g. ['trace_corr', 'trace_corr_FA'] = 0 and 1 FA factors removed):
    pair-weighted profiles (bins redges of xvar: 'drf' = |delta RF| in deg, 'dxy' = anatomical distance in um,
    within-area pairs only) of the mean correlation and the fractions of significantly positive and negative pairs
    (two-sided alpha, default params['corr_thr']; the stored 01b test <corr>_logp, corr_lib.corr_sign_masks),
    unordered pairs counted once. Needs load_pairwise(sessions, protocol, corr_fields=corr_fields,
    pair_fields=['distmat_xy']) (the significance is loaded with the correlations). Within-area pairs need an
    anatomical distance >= min_dist (default params['min_dist']); across-area pairs have none.
    rf_filter None: no RF requirement (for xvar='dxy'; with xvar='drf' pairs still need finite RFs).
    Returns dict stat -> array (areapairs, corr_fields, sessions, bins) for 'mean', 'pos', 'neg', and 'count'
    (areapairs, sessions, bins)."""
    from rfgeometry.utils.corr_lib import corr_sign_masks
    if xvar not in ('drf', 'dxy'):
        raise ValueError("xvar must be 'drf' or 'dxy'")
    min_dist    = params['min_dist'] if min_dist is None else min_dist
    nA, nK, nS, nB = len(areapairs), len(corr_fields), len(sessions), len(redges) - 1
    out         = {s: np.full((nA, nK, nS, nB), np.nan) for s in ['mean', 'pos', 'neg']}
    out['count'] = np.zeros((nA, nS, nB))
    for ises, ses in enumerate(sessions):
        cd      = ses.celldata
        N       = len(cd)
        areas   = cd['roi_name'].to_numpy()
        daz, dele = delta_rf_vectors(cd)
        drf     = np.sqrt(daz ** 2 + dele ** 2)
        dxy     = ses.distmat_xy
        ok      = np.ones(N, dtype=bool) if rf_filter is None else rf_ok(cd, rf_filter)
        base    = np.outer(ok, ok)
        if xvar == 'drf' or rf_filter is not None:
            base = base & np.isfinite(drf)
        np.fill_diagonal(base, False)
        x       = drf if xvar == 'drf' else dxy
        masks   = []
        for ap in areapairs:
            a1, a2  = ap.split('-')
            m       = np.outer(areas == a1, areas == a2)
            m       = m | m.T
            if a1 == a2:
                m   = m & (dxy >= min_dist)
            masks.append(base & m)
        for ik, field in enumerate(corr_fields):
            r       = np.asarray(getattr(ses, field), dtype=float)
            pos, neg = corr_sign_masks(ses, field, alpha)
            fin     = np.isfinite(r)
            vals    = {'mean': r, 'pos': np.where(fin, pos, np.nan), 'neg': np.where(fin, neg, np.nan)}
            for ia, m in enumerate(masks):
                res, cnt = bin_pairs_1d(x, m & fin, vals, redges)
                for s in ['mean', 'pos', 'neg']:
                    out[s][ia, ik, ises] = res[s]
                out['count'][ia, ises] = cnt
            del r, pos, neg, vals
    return out


def _bump(d, b, a, mu, sig):
    return b + a * np.exp(-(d - mu) ** 2 / (2 * sig ** 2))


def fit_peak(cent, prof, weights, mu_bounds=None, sig_bounds=(4, 30)):
    """Weighted least-squares fit of a Gaussian bump on a constant baseline, f(d) = b + a exp(-(d - mu)^2 / 2 sig^2),
    a >= 0, to a radial profile (NaN bins ignored; weights e.g. pair counts). mu is bounded to the bin range (or
    mu_bounds); several starting values of mu, the best fit kept. Returns dict b, a, mu, sig, interior (mu at least one
    bin from the bounds, i.e. a rise and a fall within the range), or NaNs if the fit fails."""
    from scipy.optimize import curve_fit
    ok          = np.isfinite(prof) & (weights > 0)
    nan         = dict(b=np.nan, a=np.nan, mu=np.nan, sig=np.nan, interior=False)
    if ok.sum() < 5:
        return nan
    x, y, w     = cent[ok], prof[ok], weights[ok]
    lo, hi      = (cent[0], cent[-1]) if mu_bounds is None else mu_bounds
    best, bestsse = None, np.inf
    for mu0 in np.linspace(lo, hi, 7):
        p0      = [np.min(y), max(np.max(y) - np.min(y), 1e-6), mu0, min(max(10, sig_bounds[0]), sig_bounds[1])]
        try:
            p, _ = curve_fit(_bump, x, y, p0=p0, sigma=1 / np.sqrt(w), maxfev=5000,
                             bounds=([-np.inf, 0, lo, sig_bounds[0]], [np.inf, np.inf, hi, sig_bounds[1]]))
        except (RuntimeError, ValueError):
            continue
        sse     = np.sum(w * (y - _bump(x, *p)) ** 2)
        if sse < bestsse:
            best, bestsse = p, sse
    if best is None:
        return nan
    step        = cent[1] - cent[0]
    return dict(b=best[0], a=best[1], mu=best[2], sig=best[3],
                interior=bool((best[2] > lo + step) and (best[2] < hi - step) and best[1] > 0))


def ses_profiles(prof, count, min_counts=None):
    """Sessions x bins with bins of < min_counts pairs (default params['min_counts']) set to NaN."""
    min_counts  = params['min_counts'] if min_counts is None else min_counts
    prof        = np.array(prof, dtype=float)
    prof[~(count >= min_counts)] = np.nan
    return prof


def peak_stats(cent, prof, count, nboot=1000, seed=0, near=(0, 10), far_offset=20, halfwidth=5, min_sessions=3,
               sig_bounds=(4, 30)):
    """Peak of a radial profile across sessions (prof, count: sessions x bins).
    group: bump fit to the session-mean profile (bins with >= min_sessions sessions; weights = total pairs per bin, so
    sparsely sampled far bins weigh less); boot: the same on sessions resampled with replacement (nboot) -> mu
    percentile CI, fraction of resamples with an interior peak (NOT a test of a peak: a bump fit to noise is usually
    interior too, see 06k); per_session: the bump fit per session (weights = pairs);
    loo: leave-one-session-out test, free of peak-selection bias: mu from the other sessions' mean profile, then this
    session's pair-weighted value in [mu - halfwidth, mu + halfwidth] minus its value at near |delta RF| (near) and at
    far |delta RF| (>= mu + far_offset), paired t-tests across sessions. Returns a dict."""
    from scipy import stats as _st
    prof        = ses_profiles(prof, count)
    nses_bin    = np.sum(np.isfinite(prof), axis=0)

    def group_fit(P, C):
        n       = np.sum(np.isfinite(P), axis=0)
        with np.errstate(invalid='ignore'):
            m   = np.nanmean(P, axis=0)
        m[n < min_sessions] = np.nan
        return fit_peak(cent, m, np.sum(np.where(np.isfinite(P), C, 0), axis=0).astype(float), sig_bounds=sig_bounds)

    sesok       = np.any(np.isfinite(prof), axis=1)
    P           = prof[sesok]
    C           = count[sesok]
    grp         = group_fit(P, C)
    rng         = np.random.default_rng(seed)
    bidx        = [rng.integers(0, len(P), len(P)) for _ in range(nboot)]
    boot        = [group_fit(P[b], C[b]) for b in bidx]
    mus         = np.array([b['mu'] for b in boot])
    amps        = np.array([b['a'] for b in boot])
    inter       = np.array([b['interior'] for b in boot])
    per_ses     = [fit_peak(cent, P[i], np.where(np.isfinite(P[i]), C[i], 0), sig_bounds=sig_bounds) for i in range(len(P))]

    def band(i, lo, hi):
        sel     = (cent >= lo) & (cent <= hi) & np.isfinite(P[i])
        return np.nan if not sel.any() else np.sum(P[i, sel] * C[i, sel]) / np.sum(C[i, sel])

    loo_mu, pk, nr, fr = [], [], [], []
    for i in range(len(P)):
        g       = group_fit(np.delete(P, i, axis=0), np.delete(C, i, axis=0))
        loo_mu.append(g['mu'])
        if not np.isfinite(g['mu']):
            pk.append(np.nan); nr.append(np.nan); fr.append(np.nan)
            continue
        pk.append(band(i, g['mu'] - halfwidth, g['mu'] + halfwidth))
        nr.append(band(i, *near))
        fr.append(band(i, g['mu'] + far_offset, cent[-1]))
    pk, nr, fr  = np.array(pk), np.array(nr), np.array(fr)

    def paired(a, b):
        ok      = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 3:
            return np.nan, np.nan, np.nan, ok.sum()
        t, p    = _st.ttest_rel(a[ok], b[ok])
        return np.mean(a[ok] - b[ok]), _st.sem(a[ok] - b[ok]), p, ok.sum()

    d_near, s_near, p_near, n_near = paired(pk, nr)
    d_far, s_far, p_far, n_far = paired(pk, fr)
    with np.errstate(invalid='ignore'):
        gm  = np.nanmean(P, axis=0)
    gm[nses_bin[:] < min_sessions] = np.nan
    return dict(group=grp, mean_profile=gm, sessions=prof, nses=len(P),
                mu_ci=np.nanpercentile(mus, [2.5, 50, 97.5]), amp_ci=np.nanpercentile(amps, [2.5, 50, 97.5]),
                frac_interior=np.mean(inter),
                per_session_mu=np.array([f['mu'] for f in per_ses]),
                per_session_interior=np.array([f['interior'] for f in per_ses]),
                loo_mu=np.array(loo_mu),
                loo_peak_minus_near=(d_near, s_near, p_near, n_near),
                loo_peak_minus_far=(d_far, s_far, p_far, n_far))


def plot_peak_panel(ax, cent, ps, color, title=None, ylabel='Fraction sig. negative', xlabel=u'|ΔRF| (deg)', unit=u'°'):
    """Session-mean profile +- SEM, the group bump fit, and the peak with its bootstrap 95% CI."""
    P           = ps['sessions']
    n           = np.sum(np.isfinite(P), axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        m, se   = np.nanmean(P, axis=0), np.nanstd(P, axis=0) / np.sqrt(n)
    ax.plot(cent, m, color=color, linewidth=0.8)
    ax.fill_between(cent, m - se, m + se, color=color, alpha=0.25, linewidth=0)
    g           = ps['group']
    if np.isfinite(g['mu']):
        xf      = np.linspace(cent[0], cent[-1], 200)
        ax.plot(xf, _bump(xf, g['b'], g['a'], g['mu'], g['sig']), color='k', linestyle='--', linewidth=0.6)
        lo, med, hi = ps['mu_ci']
        ax.axvspan(lo, hi, color='grey', alpha=0.15, linewidth=0)
        ax.axvline(g['mu'], color='grey', linestyle=':', linewidth=0.6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    dn, dfar    = ps['loo_peak_minus_near'], ps['loo_peak_minus_far']
    ax.text(0.02, 0.98, 'peak %.0f%s [%.0f, %.0f]\nLOO peak-near %+.4f, p=%.2g\nLOO peak-far %+.4f, p=%.2g'
            % (g['mu'], unit, ps['mu_ci'][0], ps['mu_ci'][2], dn[0], dn[2], dfar[0], dfar[2]),
            transform=ax.transAxes, va='top', fontsize=5)
