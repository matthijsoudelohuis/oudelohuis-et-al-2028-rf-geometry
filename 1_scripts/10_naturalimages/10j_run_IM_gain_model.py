# -*- coding: utf-8 -*-
"""
Natural images (IM, the 5 sessions with repeats): why do pairs with similar RF filters have higher noise correlations
(k = 1) even when their RFs are far apart (10i, section 5)? Run script for 10k (no plots). Two tests per session:

1. Shared multiplicative gain. If a population gain g(t) scales every neuron's response to the image,
   r_i(t) = g(t) mu_i(s_t) + ..., the residual covariance of a pair on image s is var(g) mu_i(s) mu_j(s), and averaged
   over images it follows the similarity of the image responses (signal covariance, hence filter similarity), at any
   RF distance. Removing one FA mode with fixed loadings (k = 1) only removes the part of this that does not depend on
   the image. Test on the 100 images x 10 repeats (10h's 'rep' variant, 900 dof): per area the first FA factor score
   f(t) of the residuals; per neuron the residuals regressed on
     'k1reg':  f(t)                          (additive shared mode, as k = 1 but by regression on the score)
     'gain':   f(t), f(t) * m_i(t)           (plus a gain term: the mode scales with the neuron's image response)
     'shuf':   f(t), f(t) * m_i(t_perm)      (control: same number of parameters, image labels permuted)
   with m_i(t) = the neuron's mean response to the image of trial t over the OTHER 9 presentations (leave-one-out, so
   the trial's own noise is not in the regressor), centered per neuron. Noise correlations of the cleaned residuals.
   The filter similarity comes from the 2300-image fits (10h), so no trials are shared with the repeat trials.
2. Which spatial scale of the filters carries the similarity: the cross-fitted cosine (presentation-1 filter of one
   neuron vs presentation-2 filter of the other, as 10h cell 5) split into the dot product of the low-pass parts
   (Gaussian sigma LP_SIGMA RF pixels) and of the remainders (cross terms are the rest), both divided by the norms of
   the full filters. A broad luminance sensitivity (e.g. upper vs lower screen) gives similarity in the low-pass part
   without RF overlap.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import FactorAnalysis

from rfgeometry.loaddata.session_info import filter_sessions
from rfgeometry.utils.imagelib import load_natural_images
from rfgeometry.utils.corrsign_lib import standardize_rows
from rfgeometry.paths import pipeline_dir

resultdir   = pipeline_dir('10j_run_IM_gain_model', 'store')
h_dir       = pipeline_dir('10h_run_IM_rf_noisecorr', 'store')
SESSIONS    = ['LPE11495_2024_02_29', 'LPE11622_2024_03_27', 'LPE11998_2024_05_08', 'LPE12223_2024_06_11',
               'LPE13959_2025_02_24']
AZ_FULL, ROW0_EL, ROWN_EL, AZ_RANGE, DS = (-135, 135), -16.7, 50.2, (0, 135), 3     # as 10h
LP_SIGMA    = 3                         # RF pixels (3 deg each): low-pass part = structure on scales of ~9 deg and up
NPERM_SEED  = 0


def image_matrix(imgs):
    """As 10h: images -> X (nimg, npix), AZ_RANGE part, downsampled DS x, z-scored per pixel."""
    az      = np.linspace(*AZ_FULL, imgs.shape[1])
    cols    = np.where((az >= AZ_RANGE[0]) & (az <= AZ_RANGE[1]))[0]
    I       = imgs[:, cols, :].astype(float)
    ny, nx  = I.shape[0] // DS, I.shape[1] // DS
    I       = I[:ny * DS, :nx * DS].reshape(ny, DS, nx, DS, -1).mean(axis=(1, 3))
    X       = I.reshape(ny * nx, -1).T
    return (X - X.mean(0)) / (X.std(0) + 1e-9)


def ridge_fixed(X, Y, lam):
    """As 10h: ridge weights with a given penalty per neuron (one SVD)."""
    U, sv, Vt = np.linalg.svd(X, full_matrices=False)
    UtY     = U.T @ (Y - Y.mean(0))
    W       = np.zeros((X.shape[1], Y.shape[1]))
    for l in np.unique(lam):
        m   = lam == l
        W[:, m] = Vt.T @ ((sv / (sv ** 2 + l))[:, None] * UtY[:, m])
    return W


def regress_out(Rres, regs):
    """Per neuron OLS of the residuals (N x T) on its own regressors (N x T x k); returns the cleaned residuals."""
    A       = np.einsum('ntk,ntl->nkl', regs, regs)
    b       = np.einsum('ntk,nt->nk', regs, Rres)
    beta    = np.linalg.solve(A + 1e-9 * np.eye(A.shape[1]), b[..., None])[..., 0]
    return Rres - np.einsum('ntk,nk->nt', regs, beta), beta


def corr(Z):
    r       = standardize_rows(Z)
    r       = r @ r.T / r.shape[1]
    np.fill_diagonal(r, np.nan)
    return r.astype(np.float16)


#%% Per session
Ximg    = image_matrix(load_natural_images())
sessions, _ = filter_sessions(protocols=['IM'], only_session_id=SESSIONS)
rng     = np.random.default_rng(NPERM_SEED)
for ses in sessions:
    fn      = os.path.join(resultdir, 'IM_gain_%s.npz' % ses.session_id)
    if os.path.exists(fn):
        print(ses.session_id, 'done')
        continue
    rf      = pd.read_csv(os.path.join(h_dir, 'IM_rf_%s.csv' % ses.session_id))
    d       = np.load(os.path.join(h_dir, 'IM_%s.npz' % ses.session_id))
    ny, nx  = int(d['ny']), int(d['nx'])
    ses.load_respmat(calciumversion='deconv', keepraw=False)
    R       = np.asarray(ses.respmat, float) / ses.celldata['meanF'].to_numpy()[:, None]   # as 10h
    img     = ses.trialdata['ImageNumber'].to_numpy()
    uimg, cnt = np.unique(img, return_counts=True)
    areas   = ses.celldata['roi_name'].to_numpy()
    N       = R.shape[0]

    # 1. gain model on the repeat trials (images with >= 10 presentations)
    rep10   = uimg[cnt >= 10]
    trials  = np.where(np.isin(img, rep10))[0]
    im_t    = img[trials]
    Rt      = R[:, trials]
    Rres    = np.empty_like(Rt)
    mloo    = np.empty_like(Rt)
    for i in rep10:
        m   = im_t == i
        s   = Rt[:, m].sum(1, keepdims=True)
        n   = m.sum()
        Rres[:, m] = Rt[:, m] - s / n
        mloo[:, m] = (s - Rt[:, m]) / (n - 1)                   # leave-one-out image mean
    mloo    -= mloo.mean(1, keepdims=True)
    perm    = dict(zip(rep10, rng.permutation(rep10)))
    mshuf   = np.empty_like(mloo)                               # m_i of a permuted image (same permutation for all)
    for i in rep10:
        src = im_t == perm[i]
        mshuf[:, im_t == i] = mloo[:, src][:, :1]
    f       = np.zeros_like(Rres)                               # each neuron's area factor score per trial
    for area in np.unique(areas):
        idx     = areas == area
        keep    = Rres[idx].std(1) > 0
        sc      = FactorAnalysis(n_components=1, random_state=0).fit_transform(Rres[idx][keep].T)[:, 0]
        f[idx]  = sc[None, :]
    out     = {}
    for name, regs in [('k1reg', [f]), ('gain', [f, f * mloo]), ('shuf', [f, f * mshuf])]:
        clean, beta = regress_out(Rres, np.stack(regs, -1))
        out['nc_%s' % name] = corr(clean)
        if name == 'gain':
            out['beta_gain'] = beta.astype(np.float32)          # (N, 2): additive and gain loading
    out['nc_k0rep'] = corr(Rres)
    out['ntrials'] = len(trials)

    # 2. cross-fitted cosine split into low-pass and remainder parts
    rep2    = uimg[(cnt >= 2) & (cnt < 10)]
    first   = np.array([np.where(img == i)[0][0] for i in rep2])
    second  = np.array([np.where(img == i)[0][1] for i in rep2])
    lam     = rf['lam'].to_numpy()
    W1      = ridge_fixed(Ximg[rep2], R[:, first].T, lam)
    W2      = ridge_fixed(Ximg[rep2], R[:, second].T, lam)
    den     = np.linalg.norm(W1, axis=0)[:, None] * np.linalg.norm(W2, axis=0)[None, :] + 1e-12
    L1      = gaussian_filter(W1.T.reshape(N, ny, nx), (0, LP_SIGMA, LP_SIGMA)).reshape(N, -1)
    L2      = gaussian_filter(W2.T.reshape(N, ny, nx), (0, LP_SIGMA, LP_SIGMA)).reshape(N, -1)
    H1, H2  = W1.T - L1, W2.T - L2
    for name, A, B in [('cos_lp', L1, L2), ('cos_hp', H1, H2)]:
        C   = (A @ B.T) / den
        out[name] = ((C + C.T) / 2).astype(np.float16)
    np.savez(fn, **out)
    print(ses.session_id, 'N=%d, %d repeat trials; median gain loading V1 %.3f PM %.3f' % (
        N, len(trials), np.median(out['beta_gain'][areas == 'V1', 1]), np.median(out['beta_gain'][areas == 'PM', 1])),
        flush=True)
    del ses.respmat, R, Rt, Rres, mloo, mshuf, f, out
