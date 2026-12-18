# -*- coding: utf-8 -*-
"""
Run script: noise correlations (GR, GN) and trace correlations (SP) without the first FA mode, per session, for the
labeled analyses (07a, 07c with CORR_VARIANT = 'noise_corr_FA', 07b with CORR_VARIANT = 'trace_corr_FA'). Same construction as 04c's noise_corr_condFA (corr_lib.compute_noise_corr_fa): per
stimulus condition (GR: direction, GN: center orientation x speed) the residuals, the first factor of a one-factor FA
removed per area, correlations per condition, then averaged over the conditions with >= params['noise_min_trials']
trials. SP: 04c's trace_corr_FA (corr_lib.compute_trace_corr_fa): traces binned in params['trace_corr_binwidth'] s
bins, the first FA factor removed per area, then correlated. 04c stores only binned sums; the labeled analyses need
the full matrices.
No plotting.

Results: 2_pipeline/07d_run_noisecorr_FA/store/<protocol>_<calciumversion>/<session_id>.npz with noise_corr_FA
(GR, GN) or trace_corr_FA (SP) (N x N, float32, NaN diagonal) and cell_id (row order, checked when loading).
"""

#%% ###################################################
import os
import time
import numpy as np
from tqdm import tqdm

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.utils.corr_lib import compute_noise_corr_fa, compute_trace_corr_fa
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

protocols   = ['GR', 'GN', 'SP']
overwrite   = False         # recompute sessions that already have a result file

#%% Compute and store per session
for protocol in protocols:
    storedir = pipeline_dir('07d_run_noisecorr_FA', 'store', '%s_%s' % (protocol, params['calciumversion']))
    sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
    for ses in tqdm(sessions, desc='Correlations without FA mode 1, %s' % protocol):
        fname = os.path.join(storedir, '%s.npz' % ses.session_id)
        if os.path.exists(fname) and not overwrite:
            continue
        t0 = time.time()
        key = 'trace_corr_FA' if protocol == 'SP' else 'noise_corr_FA'
        nc  = compute_trace_corr_fa(ses) if protocol == 'SP' else compute_noise_corr_fa(ses, protocol)
        np.savez(fname, **{key: nc}, cell_id=ses.celldata['cell_id'].to_numpy().astype(str),
                 time=time.time() - t0)
    del sessions

# Load with rfgeometry.loaddata.pairwise.load_noise_corr_fa(ses, protocol).
