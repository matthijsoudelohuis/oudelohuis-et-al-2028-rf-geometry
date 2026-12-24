# -*- coding: utf-8 -*-
"""
Natural images (IM): linear RFs, RF properties and pairwise correlations per session, for 10i/10l (no plots).
Sessions: the 5 IM sessions with repeats (analysis_plan.md §8): 100 images x 10 presentations + 2300 images x 2 (10i
uses these), and the 9 earlier IM sessions without repeats: 2800 images x 2 (added for the labeled analyses of 10l). In
those, a fixed random 10% of the images (280, both presentations) is the test set in place of the 10-repeat images, the
other 2520 the training set; the noise ceiling then comes from the 2 presentations (nrep = 2, noisier) and there is no
'rep' noise-correlation variant.
Activity: deconvolved / meanF (as the datasets of 01a), mean over the response window (Session.load_respmat).

1. Linear RF per neuron: ridge regression of the image-mean response (2300 images shown twice, mean of the two) on the
   image pixels (right part of the screen, azimuth AZ_RANGE, downsampled DS x; pixels z-scored over images); ridge
   penalty per neuron from 5-fold cross-validation on a grid. Tested on the 100 held-out images (mean of 10
   repeats): r_test and the noise ceiling r_max = sqrt(explainable variance fraction of the 10-repeat means); RF
   quality q = r_test / r_max.
   RF properties from the filter W (az x el, degrees): center = centroid of the smoothed filter energy above half its
   maximum; orientation = axial mean of the 2D power spectrum angle + 90 deg (bar axis; 0 = horizontal bar,
   counter-clockwise, screen coordinates az right / el up), orientation selectivity of the filter (resultant length of
   the doubled spectral angle) and spatial frequency (power-weighted |k|, cycles/deg). Static images: orientation only,
   no direction.
2. Noise correlations: residuals to the image mean for every image with >= 2 presentations (all 2400 images, 5600
   trials, 3200 dof), standardized per neuron, correlated over the pooled trials (k = 0) and after removing the first
   FA mode per area from the pooled residuals (k = 1); per-pair significance as 01b
   (corrsign_lib.signed_logp_matrix, dof = trials - images). Variant 'rep': only the 100 x 10 repeat trials (900 dof).
3. Signal correlation: correlation over the 2400 images between presentation 1 of one neuron and presentation 2 of
   the other (symmetrized): no shared trial noise.
4. RF similarity per pair: cosine similarity of the filters (position x feature) and correlation of the filter energy
   maps (envelope overlap).
Image rows: row 0 = bottom of the screen (ROW0_EL), checked in 10i against the sparse-noise RFs of LPE13959.
Sparse-noise RFs (for the check in 10i, LPE13959 only): RF v2 (locate_rf_v2: block-center coordinates, shuffle
significance rf_sig_F), read from RF_F_v2.npy in the raw suite2p plane folders, because 00b writes v2 only into the
celldata of GR/GN/SP sessions and this IM-only day has none. The IM celldata.csv is v1 (half a block = 2.6 deg left
and down on this 5 deg grid); kept in the RF table as rf_*_F_v1. Cell 1b adds these columns to existing tables.
5. Cross-fitted RFs (second cell): filters fitted on presentation 1 (W1) and on presentation 2 (W2) of the 2300
   images separately (each neuron's penalty from the mean fit). Pair measures from different presentations for the
   two neurons (ΔRF, Δori, filter cosine and envelope overlap between W1 of one and W2 of the other, symmetrized)
   carry no shared trial noise: with filters fitted on the same trials, noise correlation leaks into filter
   similarity and RF centers (correlated noise makes the fitted filters alike).
ImageNumber indexes the image array directly (0-based offset checked: the CV prediction of held-out images drops to
chance with an offset of +-1).
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from natsort import natsorted

from rfgeometry.loaddata.session_info import filter_sessions
from rfgeometry.loaddata.get_data_folder import get_rawdata_drive
from rfgeometry.utils.imagelib import load_natural_images
from rfgeometry.utils.corr_lib import remove_fa_mode
from rfgeometry.utils.corrsign_lib import standardize_rows, signed_logp_matrix
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

resultdir   = pipeline_dir('10h_run_IM_rf_noisecorr', 'store')
SESSIONS    = ['LPE11495_2024_02_29', 'LPE11622_2024_03_27', 'LPE11998_2024_05_08', 'LPE12223_2024_06_11',
               'LPE13959_2025_02_24',                                   # with repeats: 100 images x 10 + 2300 x 2
               'LPE09665_2023_03_15', 'LPE09665_2023_03_20', 'LPE10883_2023_10_23', 'LPE10883_2023_10_31',
               'LPE10884_2023_10_12', 'LPE10885_2023_10_20', 'LPE10919_2023_11_09', 'LPE11086_2023_12_16',
               'LPE11086_2024_01_09']                                   # without: 2800 images x 2
TEST_FRAC   = 0.1                       # sessions without repeats: fraction of the images held out as test set
AZ_FULL    = (-135, 135)               # image columns span this azimuth (1 deg / pixel)
ROW0_EL, ROWN_EL = -16.7, 50.2         # image rows: row 0 = BOTTOM of the screen (checked against sparse noise in
                                        # 10i: with row 0 = top the IM and sparse-noise elevations correlate at r = -0.6)
AZ_RANGE    = (0, 135)                  # deg, part of the image used for the RFs (right monitor, where the RFs are)
DS          = 3                         # downsampling (pixels per RF pixel; 1 image pixel ~ 1 deg)
LAMBDAS     = np.logspace(1, 6, 11)     # ridge penalties (on z-scored pixels)
NFOLD       = 5


SN_VARS     = ['az', 'el', 'sx', 'sy', 'r2', 'r2thr', 'sig', 'split']   # first columns of RF_F_v2.npy
                                        # (locate_rf_v2.RF_V2_COLUMNS; not imported: analysis code does not import
                                        # from rfgeometry.preprocessing)


def sparse_noise_rf(celldata):
    """Sparse-noise RFs of the neurons in celldata: v2 (rf_<var>_F, from RF_F_v2.npy in the raw suite2p plane folders,
    matched on cell_id) and v1 (rf_az_F_v1, rf_el_F_v1, rf_r2_F_v1, from celldata.csv). NaN (rf_sig_F False) for
    neurons or sessions without RF mapping."""
    N       = len(celldata)
    out     = pd.DataFrame({'rf_%s_F_v1' % v: celldata['rf_%s_F' % v].to_numpy() if 'rf_%s_F' % v in celldata
                            else np.full(N, np.nan) for v in ['az', 'el', 'r2']})
    for v in SN_VARS:
        out['rf_%s_F' % v] = np.nan
    animal_id, sessiondate = celldata['session_id'].iloc[0][:8], celldata['session_id'].iloc[0][9:]
    s2p     = os.path.join(get_rawdata_drive(animal_id, ['IM']), animal_id, sessiondate, 'suite2p')
    planes  = natsorted([f.path for f in os.scandir(s2p) if f.is_dir() and f.name[:5] == 'plane']) \
        if os.path.exists(s2p) else []
    if planes and all(os.path.exists(os.path.join(p, 'RF_F_v2.npy')) for p in planes):
        v2  = []
        for iplane, p in enumerate(planes):
            a   = np.load(os.path.join(p, 'RF_F_v2.npy'))
            df  = pd.DataFrame(a[:, :len(SN_VARS)], columns=['rf_%s_F' % v for v in SN_VARS])
            df['cell_id'] = ['%s_%d_%04d' % (celldata['session_id'].iloc[0], iplane, k) for k in range(len(a))]
            v2.append(df)
        m   = celldata[['cell_id']].merge(pd.concat(v2), on='cell_id', how='left')
        assert len(m) == N, 'cell_id not unique'
        out[m.columns.drop('cell_id')] = m.drop(columns='cell_id').to_numpy()
    out['rf_sig_F'] = out['rf_sig_F'].fillna(0).astype(bool)
    return out


def image_matrix(imgs):
    """Images (68, 270, nimg) -> X (nimg, npix) of the AZ_RANGE part, downsampled DS x, z-scored per pixel, plus the
    az / el (deg) of the RF pixel centers (el up)."""
    az      = np.linspace(*AZ_FULL, imgs.shape[1])
    el      = np.linspace(ROW0_EL, ROWN_EL, imgs.shape[0])
    cols    = np.where((az >= AZ_RANGE[0]) & (az <= AZ_RANGE[1]))[0]
    I       = imgs[:, cols, :].astype(float)
    ny, nx  = I.shape[0] // DS, I.shape[1] // DS
    I       = I[:ny * DS, :nx * DS].reshape(ny, DS, nx, DS, -1).mean(axis=(1, 3))
    X       = I.reshape(ny * nx, -1).T
    X       = (X - X.mean(0)) / (X.std(0) + 1e-9)
    az_c    = az[cols][:nx * DS].reshape(nx, DS).mean(1)
    el_c    = el[:ny * DS].reshape(ny, DS).mean(1)
    return X, ny, nx, az_c, el_c


def split_images(img):
    """Train and test images of a session. With repeats: train = the 2-repeat images, test = the 10-repeat images.
    Without (2800 images x 2): test = a fixed random TEST_FRAC of the images (seed 0), train = the rest."""
    uimg, cnt = np.unique(img, return_counts=True)
    if (cnt >= 10).any():
        return uimg[(cnt >= 2) & (cnt < 10)], uimg[cnt >= 10]
    u2      = uimg[cnt >= 2]
    test    = np.zeros(len(u2), bool)
    test[np.random.default_rng(0).permutation(len(u2))[:int(round(TEST_FRAC * len(u2)))]] = True
    return u2[~test], u2[test]


def ridge_cv(X, Y, lambdas, nfold, seed=0):
    """Per-neuron ridge penalty by K-fold CV (correlation of held-out predictions); returns the weights (npix x N)
    fitted on all rows with each neuron's best penalty, and the CV correlation at that penalty."""
    n       = X.shape[0]
    folds   = np.random.default_rng(seed).permutation(n) % nfold
    cvr     = np.zeros((len(lambdas), Y.shape[1]))
    for f in range(nfold):
        tr, te  = folds != f, folds == f
        U, s, Vt = np.linalg.svd(X[tr], full_matrices=False)
        UtY     = U.T @ (Y[tr] - Y[tr].mean(0))
        for il, lam in enumerate(lambdas):
            W   = Vt.T @ ((s / (s ** 2 + lam))[:, None] * UtY)
            P   = X[te] @ W
            Pc, Yc = P - P.mean(0), Y[te] - Y[te].mean(0)
            cvr[il] += (Pc * Yc).sum(0) / np.sqrt((Pc ** 2).sum(0) * (Yc ** 2).sum(0) + 1e-12) / nfold
    best    = np.argmax(cvr, axis=0)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    UtY     = U.T @ (Y - Y.mean(0))
    W       = np.zeros((X.shape[1], Y.shape[1]))
    for il, lam in enumerate(lambdas):
        m   = best == il
        if m.any():
            W[:, m] = Vt.T @ ((s / (s ** 2 + lam))[:, None] * UtY[:, m])
    return W, cvr[best, np.arange(Y.shape[1])], lambdas[best]


def rf_properties(w, ny, nx, az_c, el_c):
    """Center (az, el), orientation (deg, bar axis, 0 = horizontal, counter-clockwise), orientation selectivity and
    spatial frequency (cycles / deg) of one filter (rows = el_c, columns = az_c)."""
    F       = w.reshape(ny, nx)
    elu     = el_c
    if el_c[0] > el_c[-1]:                                        # make rows el increasing (el up)
        F, elu = F[::-1], el_c[::-1]
    E       = gaussian_filter(F ** 2, 1)
    m       = E >= 0.5 * E.max()
    az0     = np.average(np.broadcast_to(az_c, E.shape)[m], weights=E[m])
    el0     = np.average(np.broadcast_to(elu[:, None], E.shape)[m], weights=E[m])
    P       = np.abs(np.fft.fftshift(np.fft.fft2(F - F.mean(), s=(64, 64)))) ** 2
    dk      = 1 / (64 * DS)                                       # cycles per deg per FFT bin
    ky, kx  = np.meshgrid((np.arange(64) - 32) * dk, (np.arange(64) - 32) * dk, indexing='ij')
    k       = np.hypot(kx, ky)
    P[k == 0] = 0
    phi     = np.arctan2(ky, kx)                                  # direction of modulation (kx = az, ky = el)
    z       = np.sum(P * np.exp(2j * phi)) / (P.sum() + 1e-12)
    ori     = np.mod(np.rad2deg(np.angle(z) / 2) + 90, 180)       # bar axis = modulation direction + 90
    return az0, el0, ori, np.abs(z), np.sum(P * k) / (P.sum() + 1e-12)


#%% Per session
natimg  = load_natural_images()
Ximg, ny, nx, az_c, el_c = image_matrix(natimg)
sessions, _ = filter_sessions(protocols=['IM'], only_session_id=SESSIONS)
for ses in sessions:
    fn      = os.path.join(resultdir, 'IM_%s.npz' % ses.session_id)
    if os.path.exists(fn):
        print(ses.session_id, 'done')
        continue
    ses.load_respmat(calciumversion='deconv', keepraw=False)
    cd      = ses.celldata
    R       = np.asarray(ses.respmat, float) / cd['meanF'].to_numpy()[:, None]   # deconv / meanF (as 01a)
    img     = ses.trialdata['ImageNumber'].to_numpy()
    uimg, cnt = np.unique(img, return_counts=True)
    rep2, rep10 = split_images(img)                               # train, test images (rep10: test, 10 or 2 repeats)
    N       = R.shape[0]

    # 1. linear RFs: train on the 2-repeat images (mean of the two), test on the held-out images (mean of their
    # repeats; without repeat images the noise ceiling comes from the 2 presentations of the test images)
    Ytr     = np.stack([R[:, img == i].mean(1) for i in rep2], 0)
    Yte     = np.stack([R[:, img == i].mean(1) for i in rep10], 0)
    W, r_cv, lam = ridge_cv(Ximg[rep2], Ytr, LAMBDAS, NFOLD)      # ImageNumber indexes the image array directly
    Pte     = Ximg[rep10] @ W
    Pc, Yc  = Pte - Pte.mean(0), Yte - Yte.mean(0)
    r_test  = (Pc * Yc).sum(0) / np.sqrt((Pc ** 2).sum(0) * (Yc ** 2).sum(0) + 1e-12)
    within  = np.stack([R[:, img == i].var(1, ddof=1) for i in rep10], 0).mean(0)
    nrep    = cnt[np.isin(uimg, rep10)].min()
    ev      = np.clip((Yte.var(0, ddof=1) - within / nrep) / (Yte.var(0, ddof=1) + 1e-12), 0, 1)
    props   = np.array([rf_properties(W[:, n], ny, nx, az_c, el_c) for n in range(N)])
    rf      = pd.DataFrame(dict(roi_name=cd['roi_name'].to_numpy(), labeled=cd['labeled'].to_numpy(),
                                depth=cd['depth'].to_numpy(), xloc=cd['xloc'].to_numpy(), yloc=cd['yloc'].to_numpy(),
                                rf_az_IM=props[:, 0], rf_el_IM=props[:, 1], ori_IM=props[:, 2], osi_IM=props[:, 3],
                                sf_IM=props[:, 4], r_cv=r_cv, lam=lam, r_test=r_test, ev=ev,
                                q=r_test / np.sqrt(np.maximum(ev, 1e-6))))
    rf      = pd.concat([rf, sparse_noise_rf(cd)], axis=1)                    # sparse noise v2 (and v1), if mapped

    # 2. noise correlations from the image residuals (all images with >= 2 presentations), k = 0 and k = 1
    multi   = np.isin(img, uimg[cnt >= 2])
    Rres    = np.full(R.shape, np.nan)
    for i in uimg[cnt >= 2]:
        m   = img == i
        Rres[:, m] = R[:, m] - R[:, m].mean(1, keepdims=True)
    Rres    = Rres[:, multi]
    areas   = cd['roi_name'].to_numpy()
    dof     = multi.sum() - (cnt >= 2).sum()
    out     = {}
    for k in [0, 1]:
        Z       = standardize_rows(remove_fa_mode(Rres, areas, n_components=1) if k else Rres)
        logp, r = signed_logp_matrix(Z, dof)
        np.fill_diagonal(r, np.nan)
        out['nc_k%d' % k], out['nc_k%d_logp' % k] = r.astype(np.float16), logp
    # variant: repeat trials only (100 x 10; sessions with repeats only)
    mrep    = np.isin(img[multi], rep10)
    for k in ([0, 1] if (cnt >= 10).any() else []):
        Rr      = Rres[:, mrep]
        Z       = standardize_rows(remove_fa_mode(Rr, areas, n_components=1) if k else Rr)
        r       = Z @ Z.T / Z.shape[1]
        np.fill_diagonal(r, np.nan)
        out['nc_rep_k%d' % k] = r.astype(np.float16)

    # 3. signal correlation: presentation 1 vs 2 of every image with >= 2 presentations
    first   = np.stack([R[:, np.where(img == i)[0][0]] for i in uimg[cnt >= 2]], 1)
    second  = np.stack([R[:, np.where(img == i)[0][1]] for i in uimg[cnt >= 2]], 1)
    A, B    = standardize_rows(first), standardize_rows(second)
    sc      = (A @ B.T + B @ A.T) / (2 * A.shape[1])
    np.fill_diagonal(sc, np.nan)
    out['sig_corr'] = sc.astype(np.float16)

    # 4. RF similarity: filter cosine similarity and energy-map correlation
    Wn      = W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-12)
    out['rf_cos'] = (Wn.T @ Wn).astype(np.float16)
    E       = np.stack([gaussian_filter(W[:, n].reshape(ny, nx) ** 2, 1).ravel() for n in range(N)], 1)
    out['rf_env'] = np.corrcoef(E.T).astype(np.float16)
    out['distmat_xy'] = np.hypot(cd['xloc'].to_numpy()[:, None] - cd['xloc'].to_numpy()[None],
                                 cd['yloc'].to_numpy()[:, None] - cd['yloc'].to_numpy()[None]).astype(np.float32)
    np.savez(fn, W=W.astype(np.float32), ny=ny, nx=nx, az_c=az_c, el_c=el_c, **out)
    rf.to_csv(os.path.join(resultdir, 'IM_rf_%s.csv' % ses.session_id), index=False)
    print(ses.session_id, 'N=%d, dof=%d, median q V1 %.2f PM %.2f' % (N, dof, np.nanmedian(rf.q[rf.roi_name == 'V1']),
                                                                      np.nanmedian(rf.q[rf.roi_name == 'PM'])), flush=True)
    del ses.respmat, R, Rres, out


#%% 1b. Sparse-noise RFs v2 (and v1 as rf_*_F_v1) into existing RF tables (tables made before December 2026 had v1)
for ses in sessions:
    frf     = os.path.join(resultdir, 'IM_rf_%s.csv' % ses.session_id)
    if not os.path.exists(frf):
        continue
    rf      = pd.read_csv(frf)
    assert len(rf) == len(ses.celldata)
    sn      = sparse_noise_rf(ses.celldata)
    rf      = pd.concat([rf.drop(columns=[c for c in rf.columns if c in sn.columns]), sn], axis=1)
    rf.to_csv(frf, index=False)
    print(ses.session_id, 'sparse-noise RFs: %d v2 fits, %d significant' % (rf['rf_az_F'].notna().sum(),
                                                                            rf['rf_sig_F'].sum()))


#%% 5. Cross-fitted RFs (presentation 1 vs 2) and RF properties with the corrected elevation axis
def ridge_fixed(X, Y, lam):
    """Ridge weights with a given penalty per neuron (one SVD)."""
    U, sv, Vt = np.linalg.svd(X, full_matrices=False)
    UtY     = U.T @ (Y - Y.mean(0))
    W       = np.zeros((X.shape[1], Y.shape[1]))
    for l in np.unique(lam):
        m   = lam == l
        W[:, m] = Vt.T @ ((sv / (sv ** 2 + l))[:, None] * UtY[:, m])
    return W


def props_frame(W, suffix):
    p   = np.array([rf_properties(W[:, n], ny, nx, az_c, el_c) for n in range(W.shape[1])])
    return pd.DataFrame({'rf_az_IM' + suffix: p[:, 0], 'rf_el_IM' + suffix: p[:, 1], 'ori_IM' + suffix: p[:, 2],
                         'osi_IM' + suffix: p[:, 3], 'sf_IM' + suffix: p[:, 4]})


for ses in sessions:
    fx      = os.path.join(resultdir, 'IM_xfit_%s.npz' % ses.session_id)
    if os.path.exists(fx):
        print(ses.session_id, 'cross-fit done')
        continue
    d       = np.load(os.path.join(resultdir, 'IM_%s.npz' % ses.session_id))
    rf      = pd.read_csv(os.path.join(resultdir, 'IM_rf_%s.csv' % ses.session_id))
    ses.load_respmat(calciumversion='deconv', keepraw=False)
    R       = np.asarray(ses.respmat, float) / ses.celldata['meanF'].to_numpy()[:, None]
    img     = ses.trialdata['ImageNumber'].to_numpy()
    rep2, _ = split_images(img)                                   # the training images of the mean fit
    first   = np.array([np.where(img == i)[0][0] for i in rep2])
    second  = np.array([np.where(img == i)[0][1] for i in rep2])
    lam     = rf['lam'].to_numpy()
    W1      = ridge_fixed(Ximg[rep2], R[:, first].T, lam)
    W2      = ridge_fixed(Ximg[rep2], R[:, second].T, lam)
    base    = props_frame(d['W'].astype(float), '')
    rf[base.columns] = base.to_numpy()                            # mean-fit properties, corrected elevation axis
    rf      = pd.concat([rf.drop(columns=[c for c in rf.columns if c.endswith(('_h1', '_h2'))]),
                         props_frame(W1, '_h1'), props_frame(W2, '_h2')], axis=1)
    rf.to_csv(os.path.join(resultdir, 'IM_rf_%s.csv' % ses.session_id), index=False)
    n1      = W1 / (np.linalg.norm(W1, axis=0, keepdims=True) + 1e-12)
    n2      = W2 / (np.linalg.norm(W2, axis=0, keepdims=True) + 1e-12)
    C       = n1.T @ n2
    E1      = np.stack([gaussian_filter(W1[:, n].reshape(ny, nx) ** 2, 1).ravel() for n in range(W1.shape[1])], 1)
    E2      = np.stack([gaussian_filter(W2[:, n].reshape(ny, nx) ** 2, 1).ravel() for n in range(W2.shape[1])], 1)
    E1      = (E1 - E1.mean(0)) / (E1.std(0) + 1e-12)
    E2      = (E2 - E2.mean(0)) / (E2.std(0) + 1e-12)
    Ex      = E1.T @ E2 / E1.shape[0]
    np.savez(fx, rf_cos_x=((C + C.T) / 2).astype(np.float16), rf_env_x=((Ex + Ex.T) / 2).astype(np.float16),
             rf_cos_self=np.diag(C).astype(np.float32))           # split-half reliability of each filter
    print(ses.session_id, 'cross-fit: median split-half filter cosine %.2f' % np.median(np.diag(C)), flush=True)
    del ses.respmat, R


#%% 6. Example neurons for 10i: filters (mean fit, presentation 1, presentation 2) and held-out predictions
# Chosen by rule, not by eye: in LPE13959 (has sparse-noise RFs), per area the included neurons (10i criteria; V1 also
# sparse-noise r2 > 0.2, PM not: only one included PM neuron passes that) at fixed percentiles of the RF quality q.
# The r2 rule is on the v1 fit (rf_r2_F_v1), with which the stored examples were chosen; v2 r2 differs.
EX_SESSION  = 'LPE13959_2025_02_24'
EX_PCT      = [95, 75, 50, 5]
fe          = os.path.join(resultdir, 'IM_examples.npz')
if not os.path.exists(fe):
    ses     = [s for s in sessions if s.session_id == EX_SESSION][0]
    d       = np.load(os.path.join(resultdir, 'IM_%s.npz' % EX_SESSION))
    rf      = pd.read_csv(os.path.join(resultdir, 'IM_rf_%s.csv' % EX_SESSION))
    ok      = (rf['q'] > 0.3) & (rf['r_test'] > 0.15) & (rf['ev'] > 0.1)
    ex      = []
    for area in ['V1', 'PM']:
        idx = np.where(ok & (rf['roi_name'] == area) & ((area == 'PM') | (rf['rf_r2_F_v1'] > 0.2)))[0]
        idx = idx[np.argsort(rf['q'].to_numpy()[idx])]
        ex += [idx[int(round(p / 100 * (len(idx) - 1)))] for p in EX_PCT]
    ex      = np.array(ex)
    ses.load_respmat(calciumversion='deconv', keepraw=False)
    R       = np.asarray(ses.respmat, float)[ex] / ses.celldata['meanF'].to_numpy()[ex][:, None]
    img     = ses.trialdata['ImageNumber'].to_numpy()
    uimg, cnt = np.unique(img, return_counts=True)
    rep10, rep2 = uimg[cnt >= 10], uimg[(cnt >= 2) & (cnt < 10)]
    lam     = rf['lam'].to_numpy()[ex]
    Yh      = [np.array([R[:, np.where(img == i)[0][p]] for i in rep2]) for p in (0, 1)]
    W       = d['W'][:, ex].astype(float)
    base    = np.mean([R[:, img == i].mean(1) for i in rep2], axis=0)
    np.savez(fe, ex=ex, W=W, W1=ridge_fixed(Ximg[rep2], Yh[0], lam), W2=ridge_fixed(Ximg[rep2], Yh[1], lam),
             pred=Ximg[rep10] @ W + base, obs=np.array([R[:, img == i].mean(1) for i in rep10]),
             obs_sem=np.array([R[:, img == i].std(1, ddof=1) / np.sqrt((img == i).sum()) for i in rep10]),
             ny=ny, nx=nx, az_c=az_c, el_c=el_c)
    print('examples saved', ex)
