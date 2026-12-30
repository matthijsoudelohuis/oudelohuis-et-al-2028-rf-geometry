# -*- coding: utf-8 -*-
"""
Linear-nonlinear-Poisson (LNP) fits of single V1 neurons with high SNR to the natural images (IM, 5 sessions with
repeats), for 10l (no plots). Model and simulation: 10j; library: rfgeometry/utils/lnp_lib.py.

Data: deconvolved / meanF, mean over the IM response window (Session.load_respmat, as 10h), one observation per
presentation. Training: the 2300 images shown twice; test: the 100 images shown 10 times. Each neuron's responses are
divided by their training mean (softplus is not invariant to the units of y; the filter of the exp model is).
Pixels: the 10h grid (right screen, az 0-135 deg, 3 deg pixels, z-scored per pixel over the 2800 images).

Neurons: V1, explainable variance of the 10-repeat means > EV_THR, the N_TOP highest per session (model-free SNR, not 10h's q, which favours linear
neurons). Crop: +-HALF deg around the RF center of a full-grid ridge filter fitted on the training images only (the
test images stay untouched; the CV folds below share the crop, a negligible leak). Centers within MARGIN deg of the
grid edge are dropped.

Models, all on the same crop and training trials:
  M0  ridge regression of the image means on the pixels (10h), L2 penalty by 5-fold CV of the correlation.
  M1  two-step LN: the M0 drive (out of fold on the training images) through a fitted softplus with output gain.
  M2  LNP: penalized quasi-Poisson GLM, mu = s * softplus(k.x + b), penalty 0.5 lam k'(L'L + ALPHA I)k (Laplacian
      smoothness, Cossell et al. 2015), lam by 5-fold CV of the likelihood (folds by image), started from the M0
      filter. M2exp: the same with mu = exp(k.x + b) (10j's model).
Per model: test r with the 10-repeat means, r_max, q = r / r_max, FEVE, single-trial r; filter properties (10h's
rf_properties on the crop), split-half filter cosine (presentation 1 vs 2, best penalty).
Per neuron: repeat reliability (presentation 1 vs 2 correlation over the 2300 images, split-half of the 10 repeats),
mean-variance slope on the 10-repeat images (log var vs log mean).

1. Responses and reliability per session (cached).
2. Example neurons for testing the procedure: by rule, the V1 neuron with the highest presentation 1 vs 2 correlation
   (whose RF center is inside the grid) in each session; the two sessions whose best neuron is highest.
3. Validation on the examples: CV curves, convergence (iteration caps), semi-synthetic recovery (responses simulated
   from the neuron's own M2 fit with gamma noise matched to its mean-variance relation, refitted).
4. All selected neurons (RUN_ALL): per session the N_TOP neurons with the highest ev (> EV_THR) whose RF center is
   inside the grid, 3-fold CV, L-BFGS capped at 100 iterations, no M2exp.
"""

#%% ###################################################
import os
import pickle
import time
import numpy as np
import pandas as pd

from rfgeometry.loaddata.session_info import filter_sessions
from rfgeometry.utils.imagelib import load_natural_images
from rfgeometry.utils.lnp_lib import (image_matrix, crop_index, laplacian_penalty, ridge_cv, fit_lnp, fit_lnp_cv,
                                      lnp_predict, lnp_init, test_metrics, rf_properties, poisson_ll)
from rfgeometry.paths import pipeline_dir

resultdir   = pipeline_dir('10k_run_IM_LNP', 'store')
SESSIONS    = ['LPE11495_2024_02_29', 'LPE11622_2024_03_27', 'LPE11998_2024_05_08', 'LPE12223_2024_06_11',
               'LPE13959_2025_02_24']
EV_THR      = 0.3                       # explainable variance of the 10-repeat means (selection)
EV_KEEP     = 0.1                       # V1 neurons whose responses are cached
HALF        = 22.5                      # deg, half width of the crop (15 x 15 pixels of 3 deg)
MARGIN      = 10                        # deg, RF center at least this far inside the grid
ALPHA       = 0.1                       # L2 part of the penalty, relative to the Laplacian
LAM_RIDGE   = np.logspace(1, 6, 11)     # as 10h
LAM_LNP     = np.logspace(-1, 6, 15)     # half-decade steps; up to 1e4 before, where 60% of the full-run M2 fits chose 1e4
MAXITER     = 100                       # L-BFGS cap in the CV fits (final fit 3x); converged by ~50 in the examples
NFOLD       = 3                         # CV folds (by image) for all penalties and the out-of-fold M1 drive
N_TOP       = 300                       # per session: the N_TOP neurons with the highest ev (> EV_THR), RF inside
FIT_EXP     = False                     # M2exp in the full run (identical to M2 in the examples: softplus fits in its
                                        # exponential regime)
RUN_ALL     = True

natimg      = load_natural_images()
X, ny, nx, az_c, el_c = image_matrix(natimg)


#%% 1. Responses and reliability per session (cached)
def split_images(img):
    uimg, cnt = np.unique(img, return_counts=True)
    return uimg[cnt >= 10], uimg[(cnt >= 2) & (cnt < 10)]


sessions, _ = filter_sessions(protocols=['IM'], only_session_id=SESSIONS)
for ses in sessions:
    fn      = os.path.join(resultdir, 'resp_%s.npz' % ses.session_id)
    if os.path.exists(fn):
        continue
    t0      = time.time()
    ses.load_respmat(calciumversion='deconv', keepraw=False)
    cd      = ses.celldata
    R       = np.asarray(ses.respmat, float) / cd['meanF'].to_numpy()[:, None]
    img     = ses.trialdata['ImageNumber'].to_numpy()
    rep10, rep2 = split_images(img)
    Y10     = np.stack([R[:, img == i][:, :10] for i in rep10], 1)                 # N x 100 x 10
    m10     = Y10.mean(2)
    noise   = Y10.var(2, ddof=1).mean(1)
    ev      = np.clip((m10.var(1, ddof=1) - noise / 10) / (m10.var(1, ddof=1) + 1e-12), 0, 1)
    p1      = np.stack([R[:, np.where(img == i)[0][0]] for i in rep2], 1)
    p2      = np.stack([R[:, np.where(img == i)[0][1]] for i in rep2], 1)
    A, B    = p1 - p1.mean(1, keepdims=True), p2 - p2.mean(1, keepdims=True)
    r_rep2  = (A * B).sum(1) / np.sqrt((A ** 2).sum(1) * (B ** 2).sum(1) + 1e-12)
    rs      = np.random.default_rng(0)
    r_half  = np.zeros(len(R))
    for _ in range(20):
        p   = rs.permutation(10)
        h1, h2 = Y10[:, :, p[:5]].mean(2), Y10[:, :, p[5:]].mean(2)
        h1, h2 = h1 - h1.mean(1, keepdims=True), h2 - h2.mean(1, keepdims=True)
        r_half += (h1 * h2).sum(1) / np.sqrt((h1 ** 2).sum(1) * (h2 ** 2).sum(1) + 1e-12) / 20
    mm, vv  = np.maximum(m10, 1e-9), np.maximum(Y10.var(2, ddof=1), 1e-12)
    mv_slope = np.array([np.polyfit(np.log(mm[n]), np.log(vv[n]), 1)[0] for n in range(len(R))])
    rel     = pd.DataFrame(dict(cell_id=cd['cell_id'].to_numpy(), roi_name=cd['roi_name'].to_numpy(),
                                depth=cd['depth'].to_numpy(), labeled=cd['labeled'].to_numpy(),
                                ev=ev, r_rep2=r_rep2, r_half10=r_half, mean_resp=R.mean(1), mv_slope=mv_slope,
                                **{c: cd[c].to_numpy() if c in cd else np.full(len(R), np.nan)   # sparse noise, if mapped
                                   for c in ['rf_az_F', 'rf_el_F', 'rf_r2_F']}))
    keep    = np.where((rel.roi_name == 'V1') & (rel.ev > EV_KEEP))[0]
    rel     = rel.iloc[keep].reset_index(drop=True)
    rel.to_csv(os.path.join(resultdir, 'reliab_%s.csv' % ses.session_id), index=False)
    np.savez(fn, R=R[keep].astype(np.float32), img=img, cell_idx=keep)
    print('%s: %d V1 neurons with ev > %.1f (%d > %.1f), %.0f s' % (ses.session_id, len(keep), EV_KEEP,
          (rel.ev > EV_THR).sum(), EV_THR, time.time() - t0), flush=True)
    del ses.respmat, R


#%% Fitting
def load_session(sid):
    d       = np.load(os.path.join(resultdir, 'resp_%s.npz' % sid))
    return d['R'].astype(float), d['img'], pd.read_csv(os.path.join(resultdir, 'reliab_%s.csv' % sid))


def full_ridge_center(r, img, rep2):
    """RF center from a full-grid ridge filter on the training images (image means)."""
    ybar    = np.array([r[img == i].mean() for i in rep2])
    w, _    = ridge_cv(X[rep2], ybar, LAM_RIDGE)
    return rf_properties(w, ny, nx, az_c, el_c)[:2], w


def ridge_fixed(Xc, y, lam):
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Vt.T @ (s / (s ** 2 + lam) * (U.T @ (y - y.mean())))


def fit_neuron(r, img, center=None, lam_lnp=LAM_LNP, maxiter=MAXITER, nfold=NFOLD, fit_exp=True, keep_filters=False):
    """M0, M1, M2 (softplus) and (fit_exp) M2exp for one neuron's responses r (all trials). Returns a flat dict of results
    (+ filters and CV curves if keep_filters)."""
    rep10, rep2 = split_images(img)
    tr      = np.isin(img, rep2)
    if center is None:
        center, _ = full_ridge_center(r, img, rep2)
    idx, cny, cnx, caz, cel = crop_index(az_c, el_c, center[0], center[1], HALF)
    Xc      = X[:, idx]
    P       = laplacian_penalty(cny, cnx, ALPHA)
    y       = r / r[tr].mean()
    ytr, gtr = y[tr], img[tr]
    Xtr     = Xc[gtr]
    Y10     = np.stack([y[img == i][:10] for i in rep10], 0)
    Xte     = Xc[rep10]
    out     = dict(az_center=center[0], el_center=center[1], npix=len(idx))
    filt    = {}
    pred    = {}

    # M0 ridge on the image means
    ybar    = np.array([y[img == i].mean() for i in rep2])
    w0, lam0 = ridge_cv(Xc[rep2], ybar, LAM_RIDGE, nfold)
    filt['M0'], out['lam_M0'] = w0, lam0
    pred['M0'] = Xte @ w0 + ybar.mean()

    # M1 two-step LN: out-of-fold M0 drive on the training images, softplus with output gain on the trials
    folds   = np.random.default_rng(0).permutation(len(rep2)) % nfold
    g_oof   = np.zeros(len(rep2))
    for f in range(nfold):
        g_oof[folds == f] = Xc[rep2[folds == f]] @ ridge_fixed(Xc[rep2[folds != f]], ybar[folds != f], lam0)
    g_img   = dict(zip(rep2, g_oof))
    G       = np.array([g_img[i] for i in gtr])[:, None]
    w1, _   = fit_lnp(G, ytr, np.zeros((1, 1)), 0.0, 'softplus', lnp_init(G, ytr, 'softplus', np.ones(1)), 1000)
    out['M1_a'], out['M1_b'] = w1[0], w1[1]
    pred['M1'] = lnp_predict((Xte @ w0)[:, None], w1, 'softplus')

    # M2 LNP, softplus and exp, Laplacian penalty, CV of the likelihood
    for name, link in [('M2', 'softplus'), ('M2exp', 'exp')][:2 if fit_exp else 1]:
        winit   = lnp_init(Xtr, ytr, link, w0)
        w, lam, cvll, nit = fit_lnp_cv(Xtr, ytr, P, lam_lnp, link, groups=gtr, nfold=nfold, maxiter=maxiter, w0=winit)
        filt[name], pred[name] = w[:len(idx)], lnp_predict(Xte, w, link)
        out['lam_' + name], out['nit_' + name] = lam, nit
        out['lam_edge_' + name] = lam in (lam_lnp[0], lam_lnp[-1])
        if keep_filters:
            out['cvll_' + name], out['w_' + name] = cvll, w

    # test metrics and filter properties
    for name in pred:
        for key, v in test_metrics(pred[name], Y10).items():
            out['%s_%s' % (key, name)] = v
        if name in pred and name != 'M1':
            ll  = poisson_ll(Y10.ravel(), np.repeat(np.maximum(pred[name], 1e-6), 10)).mean() if name != 'M0' else np.nan
            out['ll_' + name] = ll
    out['ll_M1'] = poisson_ll(Y10.ravel(), np.repeat(pred['M1'], 10)).mean()
    out['ll_null'] = poisson_ll(Y10.ravel(), np.full(Y10.size, ytr.mean())).mean()
    for name in [n for n in ['M0', 'M2', 'M2exp'] if n in filt]:
        p       = rf_properties(filt[name], cny, cnx, caz, cel)
        for key, v in zip(['rf_az', 'rf_el', 'ori', 'osi', 'sf'], p):
            out['%s_%s' % (key, name)] = v

    # split-half filters: presentation 1 vs 2 of the training images, best penalties
    first   = np.array([np.where(img == i)[0][0] for i in rep2])
    second  = np.array([np.where(img == i)[0][1] for i in rep2])
    halves  = {}
    for h, tri in [(1, first), (2, second)]:
        halves[('M0', h)] = ridge_fixed(Xc[rep2], y[tri], lam0)
        w, _    = fit_lnp(Xc[rep2], y[tri], P, out['lam_M2'], 'softplus',
                          lnp_init(Xc[rep2], y[tri], 'softplus', w0), 3 * maxiter)
        halves[('M2', h)] = w[:len(idx)]
    for name in ['M0', 'M2']:
        a, b    = halves[(name, 1)], halves[(name, 2)]
        out['split_cos_' + name] = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    out['cos_M0_M2'] = filt['M0'] @ filt['M2'] / (np.linalg.norm(filt['M0']) * np.linalg.norm(filt['M2']))
    if keep_filters:
        out.update(filters=filt, halves=halves, pred=pred, Y10=Y10, crop=(cny, cnx, caz, cel, idx), P=P,
                   g_oof=g_oof, ybar=ybar)
    return out


#%% 2. Example neurons: highest presentation 1 vs 2 correlation with the RF inside the grid, two best sessions
fe          = os.path.join(resultdir, 'examples_choice.csv')
if not os.path.exists(fe):
    rows    = []
    for sid in SESSIONS:
        R, img, rel = load_session(sid)
        _, rep2 = split_images(img)
        for n in np.argsort(-rel['r_rep2'].to_numpy())[:20]:                        # best first
            c, _ = full_ridge_center(R[n], img, rep2)
            inside = (az_c[0] + MARGIN <= c[0] <= az_c[-1] - MARGIN) and (el_c[0] + MARGIN <= c[1] <= el_c[-1] - MARGIN)
            if inside:
                rows.append(dict(session_id=sid, n=n, az_center=c[0], el_center=c[1],
                                 **rel.iloc[n][['cell_id', 'ev', 'r_rep2', 'r_half10', 'mean_resp', 'mv_slope',
                                                'rf_az_F', 'rf_el_F', 'rf_r2_F', 'depth']].to_dict()))
                break
    choice  = pd.DataFrame(rows).sort_values('r_rep2', ascending=False).head(2)
    choice.to_csv(fe, index=False)
choice      = pd.read_csv(fe)
print(choice.to_string())


#%% 3. Validation on the examples: fits with diagnostics, convergence, semi-synthetic recovery
fv          = os.path.join(resultdir, 'examples_validation.pkl')
if not os.path.exists(fv):
    val     = []
    for _, row in choice.iterrows():
        R, img, rel = load_session(row.session_id)
        r       = R[int(row.n)]
        t0      = time.time()
        res     = fit_neuron(r, img, center=(row.az_center, row.el_center), keep_filters=True)
        res['fit_time'] = time.time() - t0
        print('%s n=%d: fit %.0f s' % (row.session_id, row.n, res['fit_time']), flush=True)

        # convergence: final M2 fit at the chosen penalty with different iteration caps
        rep10, rep2 = split_images(img)
        tr      = np.isin(img, rep2)
        y       = r / r[tr].mean()
        Xtr     = X[:, res['crop'][4]][img[tr]]
        winit   = lnp_init(Xtr, y[tr], 'softplus', res['filters']['M0'])
        conv    = {}
        for mi in [25, 50, 100, 200, 400, 800, 3000]:
            w, nit = fit_lnp(Xtr, y[tr], res['P'], res['lam_M2'], 'softplus', winit, mi)
            conv[mi] = (w, nit, poisson_ll(y[tr], lnp_predict(Xtr, w, 'softplus')).mean())
        res['convergence'] = conv

        # semi-synthetic recovery: rates from the neuron's own M2 fit on all images, gamma noise with the neuron's
        # mean-variance relation (var = c * mu^p on the 10-repeat images), same images and trials, refitted
        mu_all  = lnp_predict(X[:, res['crop'][4]], res['w_M2'], 'softplus')
        m10, v10 = res['Y10'].mean(1), res['Y10'].var(1, ddof=1)
        ok      = (m10 > 0) & (v10 > 0)
        p, logc = np.polyfit(np.log(m10[ok]), np.log(v10[ok]), 1)
        rs      = np.random.default_rng(1)
        mu_tr   = mu_all[img]
        var     = np.exp(logc) * np.maximum(mu_tr, 1e-6) ** p
        y_syn   = rs.gamma(mu_tr ** 2 / var, var / mu_tr)
        res_syn = fit_neuron(y_syn, img, center=(row.az_center, row.el_center), keep_filters=True)
        res['synthetic'] = dict(mv_p=p, mv_c=np.exp(logc), true_k=res['w_M2'][:res['npix']], fit=res_syn)
        for m in ['M0', 'M2', 'M2exp']:
            print('  synthetic: filter r with planted %s %.2f' % (m, np.corrcoef(res_syn['filters'][m],
                                                                             res['w_M2'][:res['npix']])[0, 1]))
        val.append(dict(row=row.to_dict(), res=res))
        print('  q M0 %.2f M1 %.2f M2 %.2f M2exp %.2f | FEVE M0 %.2f M1 %.2f M2 %.2f | lam M2 %.3g (edge %s), nit %d'
              % (res['q_M0'], res['q_M1'], res['q_M2'], res['q_M2exp'], res['feve_M0'], res['feve_M1'],
                 res['feve_M2'], res['lam_M2'], res['lam_edge_M2'], res['nit_M2']), flush=True)
    with open(fv, 'wb') as f:
        pickle.dump(val, f)


#%% 4. All selected neurons
if RUN_ALL:
    for sid in SESSIONS:
        fo      = os.path.join(resultdir, 'LNP_%s.csv' % sid)
        if os.path.exists(fo):
            continue
        R, img, rel = load_session(sid)
        _, rep2 = split_images(img)
        rows    = []
        t0      = time.time()
        cand    = np.where(rel['ev'] > EV_THR)[0]
        cand    = cand[np.argsort(-rel['ev'].to_numpy()[cand])]                 # highest ev first
        for n in cand:
            c, _ = full_ridge_center(R[n], img, rep2)
            if not ((az_c[0] + MARGIN <= c[0] <= az_c[-1] - MARGIN) and (el_c[0] + MARGIN <= c[1] <= el_c[-1] - MARGIN)):
                continue
            rows.append(dict(n=n, **rel.iloc[n].to_dict(), **fit_neuron(R[n], img, center=c, fit_exp=FIT_EXP)))
            if len(rows) == N_TOP:
                break
        pd.DataFrame(rows).to_csv(fo, index=False)
        print('%s: %d neurons, %.0f min' % (sid, len(rows), (time.time() - t0) / 60), flush=True)
