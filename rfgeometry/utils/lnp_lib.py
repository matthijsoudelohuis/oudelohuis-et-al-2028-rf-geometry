"""
Linear-nonlinear-Poisson (LNP) model of a single neuron's responses to static natural images (10j simulation, 10k fit).

    drive    g_i  = k . x_i + b         (x_i: image i on the RF pixel grid, z-scored per pixel over images)
    rate     mu_i = f(g_i)               (f = exp: the canonical link of the Poisson GLM; softplus also keeps the
                                          log-likelihood concave)
    response y_it ~ Poisson(mu_i)        (presentation t of image i; variance = mean)

Fitting by maximum likelihood with an L2 (ridge) penalty on k is the Poisson GLM (Paninski 2004, Truccolo et al. 2005,
Pillow et al. 2008). The image grid is the one of 10h (right screen, az 0-135 deg, downsampled DS x, row 0 = bottom).
"""

import numpy as np
from scipy.optimize import minimize

AZ_FULL     = (-135, 135)       # image columns span this azimuth (1 deg / pixel), as 10h
ROW0_EL, ROWN_EL = -16.7, 50.2  # image rows: row 0 = bottom of the screen (10h)
AZ_RANGE    = (0, 135)          # right monitor, where the RFs are
DS          = 3                 # downsampling (RF pixel = 3 x 3 deg)


def image_matrix(imgs, az_range=AZ_RANGE, ds=DS):
    """Images (68, 270, nimg) -> X (nimg, npix), az_range part, downsampled ds x, z-scored per pixel; plus ny, nx and
    the az / el (deg) of the pixel centers (el increasing = up). Same as 10h's image_matrix."""
    az      = np.linspace(*AZ_FULL, imgs.shape[1])
    el      = np.linspace(ROW0_EL, ROWN_EL, imgs.shape[0])
    cols    = np.where((az >= az_range[0]) & (az <= az_range[1]))[0]
    I       = imgs[:, cols, :].astype(float)
    ny, nx  = I.shape[0] // ds, I.shape[1] // ds
    I       = I[:ny * ds, :nx * ds].reshape(ny, ds, nx, ds, -1).mean(axis=(1, 3))
    X       = I.reshape(ny * nx, -1).T
    X       = (X - X.mean(0)) / (X.std(0) + 1e-9)
    az_c    = az[cols][:nx * ds].reshape(nx, ds).mean(1)
    el_c    = el[:ny * ds].reshape(ny, ds).mean(1)
    return X, ny, nx, az_c, el_c


def gabor(az_c, el_c, az0, el0, sigma, sf, ori, phase=0.0, aspect=1.0):
    """Gabor filter on the grid (rows el_c, columns az_c, deg). ori = bar axis (deg, 0 = horizontal, counter-
    clockwise, as the 10h filter orientation); the carrier modulates perpendicular to it with spatial frequency sf
    (cycles / deg); sigma (deg) is the envelope SD across the bars, aspect = SD along / across the bars."""
    A, E    = np.meshgrid(az_c - az0, el_c - el0)
    th      = np.deg2rad(ori)
    u       = A * np.cos(th) + E * np.sin(th)             # along the bar axis
    v       = -A * np.sin(th) + E * np.cos(th)            # across the bars (modulation direction)
    env     = np.exp(-0.5 * ((v / sigma) ** 2 + (u / (aspect * sigma)) ** 2))
    return env * np.cos(2 * np.pi * sf * v + np.deg2rad(phase))


def poisson_negll(w, X, y, lam, b_idx=None):
    """Penalized Poisson negative log-likelihood (exp link, constant log y! dropped) and its gradient.
    w = [k, b]; the offset b is not penalized."""
    k, b    = w[:-1], w[-1]
    g       = X @ k + b
    mu      = np.exp(np.clip(g, -30, 30))
    f       = np.sum(mu - y * g) + 0.5 * lam * k @ k
    r       = mu - y
    grad    = np.concatenate([X.T @ r + lam * k, [r.sum()]])
    return f, grad


def fit_poisson_glm(X, y, lam, w0=None, maxiter=2000):
    """MAP filter and offset of the exp-link Poisson GLM with L2 penalty lam (L-BFGS). y: nonnegative responses per
    trial (counts; non-integer y gives the quasi-Poisson fit, same estimate). maxiter caps the L-BFGS iterations
    (a few hundred suffice for ~1000 pixels). Returns k, b."""
    if w0 is None:
        w0  = np.concatenate([np.zeros(X.shape[1]), [np.log(max(y.mean(), 1e-6))]])
    res     = minimize(poisson_negll, w0, args=(X, y, lam), jac=True, method='L-BFGS-B',
                       options=dict(maxiter=maxiter))
    return res.x[:-1], res.x[-1]


def poisson_ll(y, mu):
    """Poisson log-likelihood per trial without the log y! term (cancels in model comparisons)."""
    return y * np.log(np.maximum(mu, 1e-12)) - mu


def bits_per_spike(y, mu, mu0=None):
    """Held-out log-likelihood gain over a constant-rate model (mean of y unless mu0), in bits per spike."""
    mu0     = np.full_like(mu, y.mean()) if mu0 is None else mu0
    return (poisson_ll(y, mu).sum() - poisson_ll(y, mu0).sum()) / (np.log(2) * max(y.sum(), 1e-12))


def fit_poisson_glm_cv(X, y, lambdas, nfold=5, groups=None, seed=0, maxiter=300):
    """L2 penalty by K-fold cross-validated Poisson log-likelihood (folds by group, e.g. image, so that the
    presentations of one image are never split over train and test), then the fit on all trials.
    Returns k, b, best lambda and the CV log-likelihood per lambda."""
    groups  = np.arange(len(y)) if groups is None else groups
    ug      = np.unique(groups)
    fold_g  = np.random.default_rng(seed).permutation(len(ug)) % nfold
    folds   = fold_g[np.searchsorted(ug, groups)]
    cvll    = np.zeros(len(lambdas))
    for f in range(nfold):
        tr, te  = folds != f, folds == f
        w0      = None
        for il, lam in enumerate(sorted(lambdas)[::-1]):           # strong to weak penalty, warm starts
            k, b = fit_poisson_glm(X[tr], y[tr], lam, w0, maxiter)
            w0   = np.concatenate([k, [b]])
            cvll[list(lambdas).index(lam)] += poisson_ll(y[te], np.exp(X[te] @ k + b)).sum()
    best    = lambdas[int(np.argmax(cvll))]
    k, b    = fit_poisson_glm(X, y, best, maxiter=4 * maxiter)
    return k, b, best, cvll


def ridge_cv(X, y, lambdas, nfold=5, seed=0):
    """Ridge regression of one response vector (rows of X: images) with the penalty from K-fold CV of the held-out
    correlation, as 10h's ridge_cv for one neuron. Returns w (intercept = mean of y), best lambda."""
    n       = X.shape[0]
    folds   = np.random.default_rng(seed).permutation(n) % nfold
    cvr     = np.zeros(len(lambdas))
    for f in range(nfold):
        tr, te  = folds != f, folds == f
        U, s, Vt = np.linalg.svd(X[tr], full_matrices=False)
        Uty     = U.T @ (y[tr] - y[tr].mean())
        for il, lam in enumerate(lambdas):
            p   = X[te] @ (Vt.T @ (s / (s ** 2 + lam) * Uty))
            cvr[il] += np.corrcoef(p, y[te])[0, 1] / nfold
    best    = lambdas[int(np.argmax(cvr))]
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    return Vt.T @ (s / (s ** 2 + best) * (U.T @ (y - y.mean()))), best


def binned_nonlinearity(g, y, nbins=12):
    """Nonparametric estimate of the output nonlinearity: mean response per quantile bin of the drive g
    (Chichilnisky 2001). Returns bin centers (mean g per bin), mean y and its SEM."""
    edges   = np.quantile(g, np.linspace(0, 1, nbins + 1))
    idx     = np.clip(np.searchsorted(edges, g, side='right') - 1, 0, nbins - 1)
    gc      = np.array([g[idx == i].mean() for i in range(nbins)])
    ym      = np.array([y[idx == i].mean() for i in range(nbins)])
    ys      = np.array([y[idx == i].std(ddof=1) / np.sqrt((idx == i).sum()) for i in range(nbins)])
    return gc, ym, ys


# ---------------------------------------------------------------------------------------------------------------------
# Real neurons (10k): crop around the RF, smoothness (Laplacian) penalty, softplus link with output gain, evaluation
# on the repeated test images.
# ---------------------------------------------------------------------------------------------------------------------
from scipy.special import expit
from scipy.ndimage import gaussian_filter


def crop_index(az_c, el_c, az0, el0, half):
    """Pixels of the (ny, nx) grid within +-half deg of (az0, el0): flat indices into X's columns, the crop's
    shape and its az / el pixel centers."""
    ia      = np.where(np.abs(az_c - az0) <= half)[0]
    ie      = np.where(np.abs(el_c - el0) <= half)[0]
    idx     = (ie[:, None] * len(az_c) + ia[None, :]).ravel()
    return idx, len(ie), len(ia), az_c[ia], el_c[ie]


def laplacian_penalty(ny, nx, alpha=0.1):
    """Penalty matrix P = L'L + alpha I for filters on an (ny, nx) grid: L = 5-point Laplacian (missing neighbours at
    the border dropped), so k'Pk penalizes curvature (smoothness, Cossell et al. 2015) plus a small L2 term."""
    n       = ny * nx
    L       = np.zeros((n, n))
    for r in range(ny):
        for c in range(nx):
            i   = r * nx + c
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                rr, cc = r + dr, c + dc
                if 0 <= rr < ny and 0 <= cc < nx:
                    L[i, i] -= 1
                    L[i, rr * nx + cc] += 1
    return L.T @ L + alpha * np.eye(n)


def lnp_negll(w, X, y, P, lam, link):
    """Penalized quasi-Poisson negative log-likelihood and gradient. exp: mu = exp(g), w = [k, b];
    softplus: mu = s * log(1 + exp(g)), w = [k, b, log s]. g = X k + b; penalty 0.5 lam k'Pk."""
    n       = X.shape[1]
    k, b    = w[:n], w[n]
    g       = X @ k + b
    if link == 'exp':
        mu  = np.exp(np.clip(g, -30, 30))
        f   = np.sum(mu - y * g)
        dg  = mu - y
        extra = []
    else:
        s   = np.exp(w[n + 1])
        sp  = np.maximum(np.logaddexp(0, g), 1e-12)
        mu  = s * sp
        f   = np.sum(mu - y * np.log(mu))
        dg  = (s - y / sp) * expit(g)
        extra = [np.sum(mu - y)]
    Pk      = P @ k
    f       = f + 0.5 * lam * k @ Pk
    return f, np.concatenate([X.T @ dg + lam * Pk, [dg.sum()], extra])


def lnp_predict(X, w, link):
    n       = X.shape[1]
    g       = X @ w[:n] + w[n]
    return np.exp(np.clip(g, -30, 30)) if link == 'exp' else np.exp(w[n + 1]) * np.logaddexp(0, g)


def lnp_init(X, y, link, k0=None):
    """Start: filter k0 (e.g. the ridge filter) scaled to a drive SD of 0.5, offset / gain matching the mean of y."""
    k       = np.zeros(X.shape[1]) if k0 is None else k0 * 0.5 / (np.std(X @ k0) + 1e-12)
    g       = X @ k
    if link == 'exp':
        return np.concatenate([k, [np.log(y.mean()) - np.log(np.mean(np.exp(g)))]])
    return np.concatenate([k, [0.0, np.log(y.mean() / np.mean(np.logaddexp(0, g)))]])


def fit_lnp(X, y, P, lam, link='softplus', w0=None, maxiter=500):
    """MAP fit (L-BFGS). Returns w and the number of iterations used (== maxiter: not converged)."""
    w0      = lnp_init(X, y, link) if w0 is None else w0
    res     = minimize(lnp_negll, w0, args=(X, y, P, lam, link), jac=True, method='L-BFGS-B',
                       options=dict(maxiter=maxiter))
    return res.x, res.nit


def fit_lnp_cv(X, y, P, lambdas, link='softplus', groups=None, nfold=5, seed=0, maxiter=300, w0=None):
    """Penalty by K-fold CV of the quasi-Poisson log-likelihood, folds by group (image); fits from strong to weak
    penalty with warm starts, from w0. Returns w (all trials, best penalty), best lambda, CV log-lik per lambda
    (per trial) and the max iterations used in any fit."""
    groups  = np.arange(len(y)) if groups is None else groups
    ug      = np.unique(groups)
    folds   = (np.random.default_rng(seed).permutation(len(ug)) % nfold)[np.searchsorted(ug, groups)]
    order   = np.argsort(lambdas)[::-1]
    cvll    = np.zeros(len(lambdas))
    nit_max = 0
    for f in range(nfold):
        tr, te  = folds != f, folds == f
        w       = lnp_init(X[tr], y[tr], link) if w0 is None else w0.copy()
        for il in order:
            w, nit  = fit_lnp(X[tr], y[tr], P, lambdas[il], link, w, maxiter)
            nit_max = max(nit_max, nit)
            cvll[il] += poisson_ll(y[te], lnp_predict(X[te], w, link)).sum()
    best    = int(np.argmax(cvll))
    w, nit  = fit_lnp(X, y, P, lambdas[best], link, lnp_init(X, y, link) if w0 is None else w0, 3 * maxiter)
    return w, lambdas[best], cvll / len(y), max(nit_max, nit)


def test_metrics(pred, Y):
    """Prediction pred (n_img) against the responses Y (n_img, n_rep) to the repeated test images:
    r with the repeat means, r_max = sqrt(explainable variance) and q = r / r_max (10h), FEVE (fraction of
    explainable variance explained, single trials, Cadena et al. 2019: needs calibrated predictions) and the
    single-trial r."""
    m       = Y.mean(1)
    nrep    = Y.shape[1]
    noise   = Y.var(1, ddof=1).mean()
    ev      = np.clip((m.var(ddof=1) - noise / nrep) / m.var(ddof=1), 0, 1)
    r       = np.corrcoef(pred, m)[0, 1]
    mse     = np.mean((Y - pred[:, None]) ** 2)
    feve    = 1 - (mse - noise) / (Y.var() - noise)
    r_st    = np.corrcoef(np.repeat(pred, nrep), Y.ravel())[0, 1]
    return dict(r=r, r_max=np.sqrt(ev), q=r / np.sqrt(max(ev, 1e-6)), feve=feve, r_single=r_st)


def rf_properties(w, ny, nx, az_c, el_c, ds=DS):
    """Center (az, el), orientation (deg, bar axis, 0 = horizontal, counter-clockwise), orientation selectivity and
    spatial frequency (cycles / deg) of a filter on an (ny, nx) grid with el_c increasing (as 10h's rf_properties)."""
    F       = w.reshape(ny, nx)
    E       = gaussian_filter(F ** 2, 1)
    m       = E >= 0.5 * E.max()
    az0     = np.average(np.broadcast_to(az_c, E.shape)[m], weights=E[m])
    el0     = np.average(np.broadcast_to(el_c[:, None], E.shape)[m], weights=E[m])
    P       = np.abs(np.fft.fftshift(np.fft.fft2(F - F.mean(), s=(64, 64)))) ** 2
    dk      = 1 / (64 * ds)
    ky, kx  = np.meshgrid((np.arange(64) - 32) * dk, (np.arange(64) - 32) * dk, indexing='ij')
    k       = np.hypot(kx, ky)
    P[k == 0] = 0
    z       = np.sum(P * np.exp(2j * np.arctan2(ky, kx))) / (P.sum() + 1e-12)
    ori     = np.mod(np.rad2deg(np.angle(z) / 2) + 90, 180)
    return az0, el0, ori, np.abs(z), np.sum(P * k) / (P.sum() + 1e-12)


# ---------------------------------------------------------------------------------------------------------------------
# Output nonlinearities on a fixed 1D drive (10k): which shape, expansive (exp), threshold-linear (softplus with free
# scale) or saturating (sigmoid with baseline), fits the responses best?
# ---------------------------------------------------------------------------------------------------------------------
NL_FAMILIES = ['exp', 'softplus', 'sigmoid']


def nl_eval(g, p, family):
    """Rate for drive g. exp: exp(a g + c); softplus: s * log(1 + exp(a g + c)); sigmoid: b0 + s / (1 + exp(-(a g + c)))
    (s, b0 as logs in p)."""
    u       = p[0] * g + p[1]
    if family == 'exp':
        return np.exp(np.clip(u, -30, 30))
    if family == 'softplus':
        return np.exp(p[2]) * np.logaddexp(0, u)
    return np.exp(p[3]) + np.exp(p[2]) * expit(u)


def fit_nl_1d(g, y, family, inits=None):
    """Quasi-Poisson ML fit of one output nonlinearity to the responses y on the drive g (standardize g first).
    Several starts (the sigmoid likelihood is not concave); returns the best parameters and the mean log-lik."""
    def negll(p):
        mu  = np.maximum(nl_eval(g, p, family), 1e-12)
        return np.sum(mu - y * np.log(mu))
    ym      = max(y.mean(), 1e-6)
    if inits is None:
        if family == 'exp':
            inits = [[0.5, np.log(ym)]]
        elif family == 'softplus':
            inits = [[a, c, np.log(ym / np.logaddexp(0, c))] for a in (0.5, 2) for c in (-3, 0, 2)]
        else:
            yhi = max(np.percentile(y, 99), 2 * ym)
            inits = [[a, c, np.log(yhi), np.log(0.2 * ym)] for a in (1, 3) for c in (-3, -1, 1)]
    best    = None
    for p0 in inits:
        res = minimize(negll, np.asarray(p0, float), method='L-BFGS-B', options=dict(maxiter=500))
        if best is None or res.fun < best.fun:
            best = res
    return best.x, -best.fun / len(y)
