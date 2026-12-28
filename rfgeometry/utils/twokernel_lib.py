# -*- coding: utf-8 -*-
"""
Two-kernel model of the ΔRF structure of pairwise correlations (09d simulation, 09e fit to the data).

The correlation of a pair (i, j) at retinotopic distance d = |ΔRF| (deg) is modelled as
    c_ij = b_i + m_i Kc(d_ij) + s_i Ks(d_ij) + noise
with two kernels shared by all cells of an area pair:
    matched kernel   Kc(d) = exp(-d / lam)                         (exponential decay, matched RFs)
    surround kernel  Ks(d) = exp(-(d - mu)^2 / (2 sig^2))          (Gaussian bump at distant RFs)
and per-cell loadings (m_i, s_i): cell i's coupling to its partners in the other area (or the same area) as a
function of ΔRF. b_i absorbs the cell's overall level (residual gain). A cell's profile is read from the signs:
matched-dominant (m > 0, s ~ 0), surround-dominant (m ~ 0, s > 0), push-pull (m > 0, s < 0: center excitation,
surround suppression) and pull-push (m < 0, s > 0: center suppression, surround excitation).

Orthogonalized kernels (Kernels.ortho): over the empirical distribution of d of the pairs (once per area pair, not per
cell) the matched kernel is centered and scaled to unit SD, and the surround kernel is the residual of the bump after
regressing out a constant and the exponential, scaled to unit SD. So the surround loading means 'bump beyond what the
exponential predicts' (the orthogonalized surround kernel dips below zero near the center), and the loadings do not
trade off through overlapping regressors (on null data with independent loadings the matched-vs-surround correlation
estimated from the same trials is ~0.24 with raw kernels and ~0 with orthogonalized ones, 09d). Cells still have
different partner distributions, so estimate loadings to be compared from different trial halves.

Population shape (fit_profile): the same model on the mean correlation vs |ΔRF| without per-cell loadings,
c(d) = b + a_c exp(-d / lam) + a_s exp(-(d - mu)^2 / (2 sig^2)), to choose lam, mu, sig (09e).
"""
import numpy as np


# ---------------------------------------------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------------------------------------------
def kern_matched(d, lam):
    """Exponential matched-RF kernel exp(-d / lam)."""
    return np.exp(-np.asarray(d, dtype=float) / lam)


def kern_surround(d, mu, sig):
    """Gaussian surround kernel exp(-(d - mu)^2 / (2 sig^2))."""
    return np.exp(-(np.asarray(d, dtype=float) - mu) ** 2 / (2 * sig ** 2))


class Kernels:
    """Matched (exponential) and surround (Gaussian bump) kernels in |ΔRF| (deg), with the orthogonalization fixed by
    the pair distances d_ref (any array; NaNs ignored), e.g. all pairs of one area pair in a session.
    raw(d) returns (Kc, Ks); ortho(d) returns the orthogonalized pair (see the module docstring)."""

    def __init__(self, d_ref, lam=8.0, mu=35.0, sig=10.0):
        self.lam, self.mu, self.sig = lam, mu, sig
        d_ref   = np.asarray(d_ref, dtype=float).ravel()
        d_ref   = d_ref[np.isfinite(d_ref)]
        c, s    = self.raw(d_ref)
        self.mc, self.sc = c.mean(), c.std()
        X       = np.c_[np.ones(c.size), c]
        self.beta = np.linalg.lstsq(X, s, rcond=None)[0]
        self.ss = (s - X @ self.beta).std()

    def raw(self, d):
        return kern_matched(d, self.lam), kern_surround(d, self.mu, self.sig)

    def ortho(self, d):
        c, s    = self.raw(d)
        return (c - self.mc) / self.sc, (s - self.beta[0] - self.beta[1] * c) / self.ss


# ---------------------------------------------------------------------------------------------------------------
# Per-cell loadings
# ---------------------------------------------------------------------------------------------------------------
def fit_rows(C, kc, ks, min_partners=10):
    """Per-cell loadings: regress each row of C (cells x partners; NaN = pair not used) on [1, kc, ks] (same shape
    as C). Returns cells x 3 (offset b, matched loading m, surround loading s); NaN for rows with < min_partners
    usable partners."""
    out     = np.full((C.shape[0], 3), np.nan)
    for i in range(C.shape[0]):
        ok  = np.isfinite(C[i]) & np.isfinite(kc[i]) & np.isfinite(ks[i])
        if ok.sum() < min_partners:
            continue
        X   = np.c_[np.ones(ok.sum()), kc[i, ok], ks[i, ok]]
        out[i] = np.linalg.lstsq(X, C[i, ok], rcond=None)[0]
    return out


def predict_rows(F, kc, ks):
    """Matrix predicted by per-row loadings F (rows x 3: b, m, s)."""
    return F[:, 0:1] + F[:, 1:2] * kc + F[:, 2:3] * ks


# ---------------------------------------------------------------------------------------------------------------
# Population profile: choice of lam, mu, sig
# ---------------------------------------------------------------------------------------------------------------
def profile_model(d, b, ac, lam, as_, mu, sig):
    """b + ac exp(-d / lam) + as_ exp(-(d - mu)^2 / (2 sig^2))."""
    return b + ac * kern_matched(d, lam) + as_ * kern_surround(d, mu, sig)


def exp_model(d, b, ac, lam):
    return b + ac * kern_matched(d, lam)


PROFILE_BOUNDS = dict(lam=(1, 60), mu=(15, 55), sig=(4, 20))   # deg


def fit_profile(cent, prof, weights, surround=True, bounds=None, mu_starts=(20, 30, 40, 50)):
    """Weighted least-squares fit of the population profile (NaN bins ignored; weights e.g. pairs per bin).
    surround=False: exponential only (b, ac, lam). surround=True: exponential + Gaussian bump, the bump amplitude
    as_ of either sign (a dip or a bump beyond the exponential), several starting values of mu, best kept.
    bounds: dict lam, mu, sig (deg), default PROFILE_BOUNDS. Returns dict b, ac, lam, as_, mu, sig, wsse (NaNs if the
    fit fails; as_, mu, sig NaN without surround)."""
    from scipy.optimize import curve_fit
    bd      = dict(PROFILE_BOUNDS, **(bounds or {}))
    out     = dict(b=np.nan, ac=np.nan, lam=np.nan, as_=np.nan, mu=np.nan, sig=np.nan, wsse=np.nan)
    ok      = np.isfinite(prof) & (weights > 0)
    if ok.sum() < (7 if surround else 4):
        return out
    x, y, w = cent[ok], prof[ok], weights[ok] / np.mean(weights[ok])
    sigma   = 1 / np.sqrt(w)
    try:
        pe, _ = curve_fit(exp_model, x, y, p0=[y[-3:].mean(), max(y[0] - y[-3:].mean(), 1e-6), 10], sigma=sigma,
                          bounds=([-np.inf, -np.inf, bd['lam'][0]], [np.inf, np.inf, bd['lam'][1]]), maxfev=20000)
    except (RuntimeError, ValueError):
        return out
    if not surround:
        out.update(b=pe[0], ac=pe[1], lam=pe[2], wsse=np.sum(w * (y - exp_model(x, *pe)) ** 2))
        return out
    best, bestsse = None, np.inf
    for mu0 in mu_starts:
        for sgn in (1, -1):
            p0  = [pe[0], pe[1], pe[2], sgn * 0.1 * max(abs(pe[1]), 1e-4), mu0, 10]
            try:
                p, _ = curve_fit(profile_model, x, y, p0=p0, sigma=sigma, maxfev=20000,
                                 bounds=([-np.inf, -np.inf, bd['lam'][0], -np.inf, bd['mu'][0], bd['sig'][0]],
                                         [np.inf, np.inf, bd['lam'][1], np.inf, bd['mu'][1], bd['sig'][1]]))
            except (RuntimeError, ValueError):
                continue
            sse = np.sum(w * (y - profile_model(x, *p)) ** 2)
            if sse < bestsse:
                best, bestsse = p, sse
    if best is None:
        return out
    out.update(b=best[0], ac=best[1], lam=best[2], as_=best[3], mu=best[4], sig=best[5], wsse=bestsse)
    return out


def predict_profile(fit, d):
    """Profile predicted by a fit_profile result (exponential only if the surround terms are NaN)."""
    if np.isfinite(fit['as_']):
        return profile_model(d, fit['b'], fit['ac'], fit['lam'], fit['as_'], fit['mu'], fit['sig'])
    return exp_model(d, fit['b'], fit['ac'], fit['lam'])


# ---------------------------------------------------------------------------------------------------------------
# Full-matrix fit by alternating least squares (09e)
# ---------------------------------------------------------------------------------------------------------------
# Model for a V1 x PM block C (rows = V1 cells i, columns = PM cells j; W = 0/1 weights of the pairs used):
#     C_ij = b_i + b'_j + sum_t x^t_i x'^t_j K^t_ij
# over terms t, e.g. gain (K = 1: a non-retinotopic rank-1 term g_i g'_j, the shared structure left after the FA
# mode removal), matched (Kc) and surround (Ks). Without the gain term the kernel products absorb that shared
# structure (a kernel that is roughly constant for most pairs is a free rank-1 term): in 09e the per-cell fits then
# gained as much held-out R^2 with shuffled RF positions as with the real ones.
# With one side fixed, each cell of the other side is a linear regression on [1, x'^t_j K^t_ij ...] (minus the fixed
# offsets), solved for all cells at once from the normal equations (small ridge). Products are invariant to
# (x, x') -> (g x, x' / g); after every iteration each term is balanced (equal RMS on both sides) and signed so that
# the mean column loading is positive. Effective loadings (side-invariant): V1 cell i: x_i mean_j(x'_j), PM cell j:
# x'_j mean_i(x_i) = its coupling (correlation per unit kernel) to the average partner, as in 09d.
# Shared terms (one amplitude a_u for all pairs, e.g. the full kernels Kc, Ks) carry the population ΔRF structure, so
# it does not leak into the offsets (a cell with many matched partners has a higher row mean because of the decay);
# per-cell terms on the kernel band (remove_lowrank) with a ridge (term_ridge) carry the cell-specific deviations.

def _batched_ls(Y, W, regs, ridge=1e-6):
    """Per row of Y (rows x cols), weighted LS of Y on [1, regs...] (each rows x cols). ridge: scalar or one value per
    regressor in regs; the penalty of regressor t is ridge_t times its own diagonal element of X'WX (scale-free:
    ridge 1 shrinks an orthogonal regressor's coefficient by half); the intercept is not penalized.
    Returns rows x (1 + len(regs))."""
    X       = [np.ones_like(Y)] + list(regs)
    p       = len(X)
    XtX     = np.empty((Y.shape[0], p, p))
    Xty     = np.empty((Y.shape[0], p))
    for a in range(p):
        Xty[:, a] = np.sum(W * X[a] * Y, axis=1)
        for b in range(a, p):
            XtX[:, a, b] = XtX[:, b, a] = np.sum(W * X[a] * X[b], axis=1)
    lam     = np.r_[0.0, np.broadcast_to(np.asarray(ridge, dtype=float), (p - 1,))]
    diag    = np.diagonal(XtX, axis1=1, axis2=2)                    # rows x p
    pen     = lam[None, :] * diag + 1e-12 * (diag.mean(axis=1, keepdims=True) + 1e-12)
    XtX     = XtX + pen[:, :, None] * np.eye(p)[None]
    return np.linalg.solve(XtX, Xty[..., None])[..., 0]


def als_predict(P, terms, shared=()):
    """Prediction of a fit_als result; terms and shared as passed to fit_als."""
    pred    = P['b'][:, None] + P['b2'][None, :]
    for name, K in terms:
        pred = pred + np.outer(P[name], P[name + '2']) * (1.0 if K is None else K)
    for name, K in shared:
        pred = pred + P[name] * K
    return pred


def fit_als(C, terms, W, shared=(), term_ridge=None, n_iter=200, tol=1e-7, ridge=1e-6, seed=0):
    """Alternating least squares of
        C_ij = b_i + b'_j + sum_t x^t_i x'^t_j K^t_ij + sum_u a_u K^u_ij
    on the pairs with W > 0 (C NaN where W = 0 is fine).
    terms: per-cell (bilinear) terms, list of (name, K), K rows x cols or None (= 1, a gain term), e.g.
        [('g', None), ('m', Bc), ('s', Bs)]; several gain terms (('g0', None), ('g1', None), ...) = a rank-r
        non-retinotopic part. Kernel column loadings start at 1, the first gain term at the column means of C, further
        gain terms random (seed).
    shared: terms with one amplitude for all pairs, list of (name, K), e.g. [('ac', Kc), ('as', Ks)]; refitted jointly
        (least squares on the residual of the other terms) every iteration.
    term_ridge: dict name -> ridge of that per-cell term (shrinkage of its loadings toward 0 on both sides, see
        _batched_ls); other terms get ridge (tiny, numerical).
    Returns dict b, b2, <name>, <name>2, <name>_eff, <name>2_eff (effective loadings) for terms, <name> for shared,
    sse, n_iter, converged."""
    C       = np.where(W > 0, C, 0.0)
    W       = W.astype(float)
    n1, n2  = C.shape
    Ks      = [np.ones_like(C) if K is None else K for _, K in terms]
    names   = [n for n, _ in terms]
    lam     = [ridge if term_ridge is None else term_ridge.get(n, ridge) for n in names]
    S       = [K for _, K in shared]
    snames  = [n for n, _ in shared]
    P       = dict(b=np.zeros(n1), b2=np.zeros(n2))
    for n in snames:
        P[n] = 0.0
    rng     = np.random.default_rng(seed)
    ngain   = 0
    for n, (_, K) in zip(names, terms):
        P[n], P[n + '2'] = np.ones(n1), np.ones(n2)
        if K is None:                                   # gain terms: first from the column means, further random
            if ngain == 0:
                P[n + '2'] = np.sum(W * C, axis=0) / np.maximum(W.sum(axis=0), 1)
                P[n + '2'] = P[n + '2'] - P[n + '2'].mean() + 1
            else:
                P[n + '2'] = rng.standard_normal(n2)
            ngain += 1
    if S:
        XtXs    = np.array([[np.sum(W * x * y) for y in S] for x in S]) + 1e-12 * np.eye(len(S))

    def shared_part():
        return sum(P[n] * K for n, K in zip(snames, S)) if S else 0.0

    sse_old = np.inf
    for it in range(n_iter):
        Cs      = C - shared_part()
        B       = _batched_ls(Cs - P['b2'][None, :], W, [K * P[n + '2'][None, :] for n, K in zip(names, Ks)], lam)
        P['b']  = B[:, 0]
        for t, n in enumerate(names):
            P[n] = B[:, 1 + t]
        B       = _batched_ls(Cs.T - P['b'][None, :], W.T, [K.T * P[n][None, :] for n, K in zip(names, Ks)], lam)
        P['b2'] = B[:, 0]
        for t, n in enumerate(names):
            P[n + '2'] = B[:, 1 + t]
        for n in names:                                 # balance and sign
            r1, r2 = np.sqrt(np.mean(P[n] ** 2)), np.sqrt(np.mean(P[n + '2'] ** 2))
            if r1 > 0 and r2 > 0:
                g = np.sqrt(r2 / r1)
                P[n], P[n + '2'] = P[n] * g, P[n + '2'] / g
            if np.mean(P[n + '2']) < 0:
                P[n], P[n + '2'] = -P[n], -P[n + '2']
        if S:                                           # shared amplitudes on the residual of everything else
            R   = C - als_predict(P, terms) 
            a   = np.linalg.solve(XtXs, [np.sum(W * K * R) for K in S])
            for n, ai in zip(snames, a):
                P[n] = float(ai)
        sse     = float(np.sum(W * (C - als_predict(P, terms, shared)) ** 2))
        if abs(sse_old - sse) <= tol * max(sse, 1e-12):
            break
        sse_old = sse
    for n in names:
        P[n + '_eff'], P[n + '2_eff'] = P[n] * P[n + '2'].mean(), P[n + '2'] * P[n].mean()
    P.update(sse=sse, n_iter=it + 1, converged=it + 1 < n_iter)
    return P


def fit_common(C, Kc, Ks, W, n_iter=100, tol=1e-8):
    """Same kernels for every cell: C_ij = b_i + b'_j + a_c Kc_ij [+ a_s Ks_ij] (backfitting). Ks None = matched
    only. Returns dict b, b2, ac, as_, sse."""
    C       = np.where(W > 0, C, 0.0)
    W       = W.astype(float)
    b, b2   = np.zeros(C.shape[0]), np.zeros(C.shape[1])
    regs    = [Kc] + ([Ks] if Ks is not None else [])
    sse_old = np.inf
    for _ in range(n_iter):
        R       = C - b[:, None] - b2[None, :]
        XtX     = np.array([[np.sum(W * x * y) for y in regs] for x in regs])
        a       = np.linalg.solve(XtX + 1e-12 * np.eye(len(regs)), [np.sum(W * x * R) for x in regs])
        K       = sum(ai * x for ai, x in zip(a, regs))
        b       = np.sum(W * (C - b2[None, :] - K), axis=1) / np.maximum(W.sum(axis=1), 1)
        b2      = np.sum(W * (C - b[:, None] - K), axis=0) / np.maximum(W.sum(axis=0), 1)
        sse     = float(np.sum(W * (C - b[:, None] - b2[None, :] - K) ** 2))
        if abs(sse_old - sse) <= tol * max(sse, 1e-12):
            break
        sse_old = sse
    return dict(b=b, b2=b2, ac=a[0], as_=a[1] if len(a) > 1 else np.nan, sse=sse)


def common_predict(P, Kc, Ks):
    pred    = P['b'][:, None] + P['b2'][None, :] + P['ac'] * Kc
    if Ks is not None and np.isfinite(P['as_']):
        pred = pred + P['as_'] * Ks
    return pred


def remove_lowrank(K, q):
    """K minus its rank-q SVD approximation, scaled to unit RMS: the retinotopic 'band' of a kernel matrix (rows x cols).
    The leading components of K (RF position x RF position, close to low rank: rank 1 holds ~70-100% of its variance)
    give no retinotopic constraint on per-cell loadings: m_i m'_j phi_i psi_j = (m_i phi_i)(m'_j psi_j) is a free
    rank-1 term when m, m' are free (09e). q = 0 returns K unchanged."""
    if q == 0:
        return K
    U, s, Vt = np.linalg.svd(K, full_matrices=False)
    B       = K - (U[:, :q] * s[:q]) @ Vt[:q]
    return B / np.sqrt(np.mean(B ** 2))
