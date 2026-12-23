# -*- coding: utf-8 -*-
"""
Eye-movement control for the GR within-area noise correlations with per-trial eye-movement regressors, computation
only (analysis and figures: 06s). 06m regressed out the mean pupil position over the response window, which mostly
measures where the eye points (across-trial SD 2-3 px), not how it moves during the stimulus (optokinetic drift ~0.4 px,
saccades; 11b). Here the regressors describe the movement itself, from the per-trial pupil traces of 11a:
  pos    x0, y0      mean pupil position before the stimulus (BASE window)
  mean   xm, ym      mean pupil position over the response window (= 06m's regressor, for comparison)
  disp   dx, dy      pupil position at the end of the response window (END) minus x0, y0: the net movement
  sacc   ns, sdx, sdy  number of saccades in SACC_WIN and their summed displacement
  full   all of pos, disp and sacc (the slow phase is disp - sacc, so it is included)
Variants per session, all on the same trials (trials with all regressors finite), each without (k0) and with (k1) the
first FA mode per area and direction removed after the regression (as 01b's noise_corr_FA):
  base        no regression
  mean, pos, disp, sacc, full   the regressor sets above, fitted per neuron and direction (compute_noise_corr_fa
              logic: residuals per direction, regressors centered per direction)
  fullshuf    full with the regressors permuted across trials within each direction: what removing 7 random
              regressors does by itself
  nosacc      no regression, only trials without a saccade in SACC_WIN
  nosaccctrl  no regression, the same number of trials per direction drawn at random (control for the trial count)
Only the 9 GR sessions with saccade detection (video >= 14 Hz, 11a) are used, so all variants share sessions and
trials. Neurons: V1 and PM with RF fit r2 > params['r2_thr'] (the neuron filter of every ΔRF analysis).
Stored per session in store/<session_id>_<calciumversion>.npz: cell_id, roi_name, and per variant and k a float16
N x N noise correlation (average over directions; across-area pairs NaN). Per-direction summaries in
store/<session_id>_<calciumversion>_perdir.pkl:
  - mean noise correlation of matched (params['deltarf_center']) and distant (params['deltarf_surround']) RF pairs per
    area, with the neuron and pair filters of 06b's per-direction section (RF r2, gOSI top params['tuned_thr'] %,
    >= params['min_dist'] um);
  - variance of the population-mean residual of the stimulus-driven V1 neurons (06p section B: tuning_var > 0.025,
    preferred axis within 22.5 deg of the stimulus axis; z-scored residuals), k0 only;
  - residual variance explained by the regressors (mean over neurons, per area), k0 only.
Per-trial regressors in store/<session_id>_regressors.pkl.
"""

#%% ###################################################
import os
import warnings
import numpy as np
import pandas as pd
from tqdm import tqdm

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.utils.corr_lib import remove_fa_mode
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

resultdir   = pipeline_dir('06r_run_eye_regressors', 'store')
eyedir      = pipeline_dir('11a_run_eye_trials', 'store', create=False)

AREAS       = ['V1', 'PM']
BASE        = (-0.5, 0)         # s, pre-stimulus window for the eye position x0, y0
WIN         = (0, 1)            # s, response window of the deconv respmat for GR (Session.load_respmat)
END         = (0.85, 1.0)       # s, end of the response window: position for the net displacement
SACC_WIN    = (-0.25, 1.0)      # s, saccades that can affect the response (incl. just before onset)
REGSETS     = {'mean': ['xm', 'ym'], 'pos': ['x0', 'y0'], 'disp': ['dx', 'dy'], 'sacc': ['ns', 'sdx', 'sdy'],
               'full': ['x0', 'y0', 'dx', 'dy', 'ns', 'sdx', 'sdy']}
VARIANTS    = ['base', 'mean', 'pos', 'disp', 'sacc', 'full', 'fullshuf', 'nosacc', 'nosaccctrl']
TUNED_VAR   = 0.025             # local override of params['tuned_thr'] (tuning_var of 'driven' neurons, as 06p)
DRIVEN      = 22.5              # deg, |stimulus axis - preferred axis| of driven neurons (06p)
OVERWRITE   = False
in_range    = lambda x, lohi: (x >= lohi[0]) & (x <= lohi[1])


def axial_offset(stim_dir, pref):
    """|stimulus orientation axis - preferred orientation axis|, 0-90 deg."""
    return np.abs(((np.mod(stim_dir, 180) - np.mod(pref, 180)) + 90) % 180 - 90)


def eye_regressors(e):
    """Per-trial eye regressors from an 11a store (see the docstring)."""
    t   = e['t_grid']
    wm  = lambda tr, lo_hi: np.nanmean(tr[:, in_range(t, lo_hi)], axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        R   = dict(x0=wm(e['x'], BASE), y0=wm(e['y'], BASE), xm=wm(e['x'], WIN), ym=wm(e['y'], WIN))
        R['dx'], R['dy'] = wm(e['x'], END) - R['x0'], wm(e['y'], END) - R['y0']
    st      = e['sacc_t'][None, :] - e['onset'][:, None]                 # trials x saccades, s from onset
    insac   = (st >= SACC_WIN[0]) & (st <= SACC_WIN[1])
    R['ns'] = insac.sum(axis=1).astype(float)
    R['sdx'] = (insac * e['sacc_dx'][None, :]).sum(axis=1)
    R['sdy'] = (insac * e['sacc_dy'][None, :]).sum(axis=1)
    return pd.DataFrame(R)


def regress_out(R, Z):
    """Residuals R (neurons x trials, centered) minus their least-squares fit on the centered regressors Z (trials x k)."""
    Z   = Z - Z.mean(axis=0, keepdims=True)
    return R - np.linalg.lstsq(Z, R.T, rcond=None)[0].T @ Z.T


#%% Compute per session
sessions, nSessions = load_dataset('dataset_GR_%s_2_all' % params['calciumversion'])
rng = np.random.default_rng(0)
for ses in tqdm(sessions, desc='Eye regressors'):
    fn      = os.path.join(resultdir, '%s_%s.npz' % (ses.session_id, params['calciumversion']))
    efn     = os.path.join(eyedir, ses.session_id + '.npz')
    if not os.path.exists(efn):
        print('%s: no 11a eye data, skipped' % ses.session_id)
        continue
    e       = np.load(efn)
    if not np.isfinite(e['sacc_thr']):
        print('%s: video %.0f Hz, no saccade detection, skipped' % (ses.session_id, e['fs']))
        continue
    if os.path.exists(fn) and not OVERWRITE:
        continue
    td      = ses.trialdata
    assert len(e['onset']) == len(td) and np.allclose(e['onset'], td['tOnset'].to_numpy(float)), ses.session_id
    assert np.array_equal(e['direction'], td['Orientation'].to_numpy(float)), ses.session_id
    E       = eye_regressors(e)
    E['direction'] = td['Orientation'].to_numpy(float)
    E.to_pickle(os.path.join(resultdir, '%s_regressors.pkl' % ses.session_id))

    # neurons: V1 and PM with an RF fit
    load_pairwise([ses], protocol='GR', corr_fields=[], pair_fields=['distmat_xyz', 'distmat_rf_' + params['rf_type']],
                  delta_pref=False, sign=False)
    cd      = ses.celldata
    keep    = np.where(cd['roi_name'].isin(AREAS).to_numpy() & (cd['rf_r2_' + params['rf_type']] > params['r2_thr']).to_numpy())[0]
    area    = cd['roi_name'].to_numpy()[keep]
    X       = np.asarray(ses.respmat, float)[keep]
    N       = len(keep)
    pref    = cd['pref_ori'].to_numpy(float)[keep]
    tvar    = cd['tuning_var'].to_numpy(float)[keep]
    gosi    = cd['gOSI'].to_numpy(float)[keep]

    # pair masks of 06b's per-direction section (gOSI top params['tuned_thr'] %, within area, min_dist)
    i, j    = np.triu_indices(N, 1)
    drf     = ses.distmat_rf[np.ix_(keep, keep)][i, j]
    dist    = ses.distmat_xyz[np.ix_(keep, keep)][i, j]
    tuned   = gosi > np.nanpercentile(gosi, 100 - params['tuned_thr'])
    pmask   = {}
    for a in AREAS:
        pa  = (area[i] == a) & (area[j] == a) & tuned[i] & tuned[j] & (dist >= params['min_dist'])
        pmask[a] = dict(all=pa, matched=pa & in_range(drf, params['deltarf_center']),
                        distant=pa & in_range(drf, params['deltarf_surround']))
    for f in ['distmat_xyz', 'distmat_rf', 'distmat_rf_' + params['rf_type']]:
        if hasattr(ses, f):
            delattr(ses, f)

    # trials and regressors
    cols    = REGSETS['full'] + REGSETS['mean']
    ok      = np.all(np.isfinite(E[cols].to_numpy()), axis=1)
    cond    = E['direction'].to_numpy()
    Zall    = E[cols].to_numpy(float)
    Zshuf   = E[REGSETS['full']].to_numpy(float).copy()
    for c in np.unique(cond):
        idx = np.where((cond == c) & ok)[0]
        Zshuf[idx] = Zshuf[rng.permutation(idx)]
    colidx  = {k: [cols.index(c) for c in v] for k, v in REGSETS.items()}

    sums    = {(v, k): np.zeros((N, N)) for v in VARIANTS for k in (0, 1)}
    cnts    = {(v, k): np.zeros((N, N), dtype=np.int32) for v in VARIANTS for k in (0, 1)}
    rows    = []
    sameA   = area[:, None] == area[None, :]
    for d in np.unique(cond):
        idx     = np.where((cond == d) & ok)[0]
        if len(idx) < params['noise_min_trials']:
            continue
        R0      = X[:, idx] - X[:, idx].mean(axis=1, keepdims=True)
        nosac   = E['ns'].to_numpy()[idx] == 0
        sub     = {'nosacc': np.where(nosac)[0],
                   'nosaccctrl': np.sort(rng.choice(len(idx), nosac.sum(), replace=False))}
        drv     = (area == 'V1') & (tvar > TUNED_VAR) & (axial_offset(d, pref) <= DRIVEN)
        for v in VARIANTS:
            if v in REGSETS:
                R   = regress_out(R0, Zall[idx][:, colidx[v]])
            elif v == 'fullshuf':
                R   = regress_out(R0, Zshuf[idx])
            elif v in sub:
                if len(sub[v]) < params['noise_min_trials']:
                    continue
                R   = X[:, idx[sub[v]]] - X[:, idx[sub[v]]].mean(axis=1, keepdims=True)
            else:
                R   = R0
            row     = dict(session_id=ses.session_id, direction=d, variant=v, ntrials=R.shape[1])
            with np.errstate(invalid='ignore', divide='ignore'):
                if v not in sub:
                    ev  = 1 - R.var(axis=1) / R0.var(axis=1)
                    for a in AREAS:
                        row['r2_' + a] = np.nanmean(ev[area == a])
                Zs  = R / (R.std(axis=1, keepdims=True) + 1e-12)
                row['var_drv'] = np.var(Zs[drv].mean(0)) if drv.sum() else np.nan
                row['n_drv'] = drv.sum()
                for k in (0, 1):
                    Rk  = remove_fa_mode(R, area, 1) if k else R
                    C   = np.corrcoef(Rk)
                    C[~sameA] = np.nan
                    fin = np.isfinite(C)
                    sums[(v, k)][fin] += C[fin]
                    cnts[(v, k)] += fin
                    cij = C[i, j]
                    for a in AREAS:
                        for pr, m in pmask[a].items():
                            m2  = m & np.isfinite(cij)
                            row['k%d_%s_%s' % (k, a, pr)] = cij[m2].mean() if m2.sum() >= params['min_counts'] else np.nan
                            row['k%d_%s_%s_n' % (k, a, pr)] = m2.sum()
            rows.append(row)
    out     = {}
    for (v, k), s in sums.items():
        with np.errstate(invalid='ignore', divide='ignore'):
            M   = (s / cnts[(v, k)]).astype(np.float16)
        np.fill_diagonal(M, np.nan)
        out['%s_k%d' % (v, k)] = M
    np.savez_compressed(fn, cell_id=cd['cell_id'].to_numpy()[keep].astype(str), roi_name=area, **out)
    pd.DataFrame(rows).to_pickle(os.path.join(resultdir, '%s_%s_perdir.pkl' % (ses.session_id, params['calciumversion'])))
    print('%s: %d neurons, %d trials with eye data, %.0f%% without saccade' % (ses.session_id, N, ok.sum(),
                                                                               100 * (E['ns'][ok] == 0).mean()))
    del ses.respmat

# %%
