# -*- coding: utf-8 -*-
"""
Eye-movement control for the GR within-V1 geometry (06e), computation only (analysis and figures: 06n). Per GR
session and stimulus direction, the trial residuals of the V1 neurons (respmat minus the direction mean) are regressed
on the pupil x and y position of each trial (respmat_pupilx / respmat_pupily: mean over the response window,
centered per direction; coefficients per neuron and direction), optionally followed by removal of the first FA mode
(k = 1, as 01b's noise_corr_FA); noise correlations per direction, averaged over directions
(corr_lib.compute_noise_corr_fa(regressors=...)). Variants, all on the same trials (trials without pupil data are
left out of all of them, so differences are due to the regression only):
  k0          no regression, no FA mode removed (= 01b noise_corr on these trials)
  k0_eye      pupil x, y regressed out
  k1          first FA mode removed (= 01b noise_corr_FA on these trials)
  k1_eye      pupil x, y regressed out, then the first FA mode removed
  k1_eyeshuf  as k1_eye with the pupil positions permuted across trials within each direction: what removing two
              random regressors does by itself (two degrees of freedom out of ~200 trials per direction)
Only V1 neurons are computed and stored (V1-V1 pairs; the FA is per area, so this is the same as on all neurons).
Stored per session in store/<session_id>_<calciumversion>.npz: cell_id (V1), one float16 V1 x V1 matrix per variant,
the per-neuron variance of the residuals explained by pupil x, y (mean over directions) and the pupil SD per session.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.utils.corr_lib import compute_noise_corr_fa
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

resultdir   = pipeline_dir('06m_run_eye_regression', 'store')
AREA        = 'V1'
VARIANTS    = {'k0': (0, None), 'k0_eye': (0, 'eye'), 'k1': (1, None), 'k1_eye': (1, 'eye'),
               'k1_eyeshuf': (1, 'eyeshuf')}
OVERWRITE   = False


def pupil_r2(X, eye, cond, min_trials):
    """Per neuron the fraction of the residual variance (per direction) explained by the pupil regressors, averaged
    over the directions with >= min_trials trials."""
    r2 = []
    for c in np.unique(cond):
        idx = np.where(cond == c)[0]
        if len(idx) < min_trials:
            continue
        R   = X[:, idx] - X[:, idx].mean(axis=1, keepdims=True)
        Z   = eye[idx] - eye[idx].mean(axis=0, keepdims=True)
        F   = np.linalg.lstsq(Z, R.T, rcond=None)[0].T @ Z.T
        with np.errstate(invalid='ignore', divide='ignore'):
            r2.append(1 - np.var(R - F, axis=1) / np.var(R, axis=1))
    return np.nanmean(r2, axis=0)


#%% Compute per session
sessions, nSessions = load_dataset('dataset_GR_%s_2_all' % params['calciumversion'])
rng = np.random.default_rng(0)
rows = []
for ses in sessions:
    fn      = os.path.join(resultdir, '%s_%s.npz' % (ses.session_id, params['calciumversion']))
    px, py  = getattr(ses, 'respmat_pupilx', None), getattr(ses, 'respmat_pupily', None)
    if px is None or py is None or np.all(np.isnan(px)):
        print('%s: no pupil position, skipped' % ses.session_id)
        continue
    eye     = np.column_stack((px, py)).astype(float)
    ok      = np.all(np.isfinite(eye), axis=1)
    cond    = ses.trialdata['Orientation'].to_numpy()
    rows.append(dict(session_id=ses.session_id, ntrials=len(ok), frac_eye_ok=ok.mean(),
                     sd_pupilx=np.nanstd(px), sd_pupily=np.nanstd(py)))
    if os.path.exists(fn) and not OVERWRITE:
        continue
    iv1     = np.where(ses.celldata['roi_name'] == AREA)[0]
    sub     = type('S', (), {})()                       # V1-only view of the session for compute_noise_corr_fa
    sub.trialdata, sub.respmat = ses.trialdata, np.asarray(ses.respmat)[iv1]
    sub.celldata = ses.celldata.iloc[iv1].reset_index(drop=True)
    # within-direction permutation of the pupil positions (control)
    eyeshuf = eye.copy()
    for c in np.unique(cond):
        idx = np.where((cond == c) & ok)[0]
        eyeshuf[idx] = eye[rng.permutation(idx)]
    regs    = {None: None, 'eye': eye, 'eyeshuf': eyeshuf}
    out     = {}
    for name, (k, reg) in VARIANTS.items():
        out[name] = compute_noise_corr_fa(sub, 'GR', n_components=k, trial_filter=ok, regressors=regs[reg]).astype(np.float16)
        print(ses.session_id, name, 'mean corr %.4f' % np.nanmean(out[name].astype(np.float32)))
    r2      = pupil_r2(sub.respmat[:, ok].astype(float), eye[ok], cond[ok], params['noise_min_trials'])
    np.savez(fn, cell_id=sub.celldata['cell_id'].to_numpy().astype(str), pupil_r2=r2, **out)

pd.DataFrame(rows).to_csv(os.path.join(resultdir, 'pupil_sessions_%s.csv' % params['calciumversion']), index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))

# %%
