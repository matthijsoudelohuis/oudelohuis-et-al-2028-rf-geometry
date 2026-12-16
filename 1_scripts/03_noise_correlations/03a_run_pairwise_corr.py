# -*- coding: utf-8 -*-
"""
Run script: computes the pairwise matrices that the correlation analyses start from, once per session, and
saves them to 2_pipeline/03a_run_pairwise_corr/store/ (layout and loader: rfgeometry/loaddata/pairwise.py).

For every session of the GR, GN and SP datasets:
    Correlations, for both calcium versions (dF, deconv / meanF):
        trace_corr  full traces binned in params['trace_corr_binwidth'] s, then correlated (GR, GN, SP).
                    The GR/GN datasets only keep trial responses, so their traces are re-read from the data
                    folder here (deconv divided by meanF, as in 01a; no high-pass filter).
        sig_corr    signal correlation, split-half across trials (GR, GN; corr_lib.compute_signal_noise_correlation)
        noise_corr  noise correlation: GR per orientation then averaged; GN all trials after removing the
                    mean per orientation x speed condition
    Geometry (independent of the calcium version):
        delta_pref                      difference in preferred orientation, 0-90 deg, from celldata['pref_ori']
        distmat_xyz, distmat_xy         anatomical distance (um), NaN across areas
        distmat_rf_F/_Fneu/_Fsmooth     Euclidean delta RF (deg) for each RF estimate

Later scripts:
    sessions, nSessions = load_dataset('dataset_GR_%s_2_all' % params['calciumversion'])
    sessions = load_pairwise(sessions, protocol='GR')
No plotting here. Takes about 6 min for all protocols and both versions; about 5.5 GB on disk.
Matthijs Oude Lohuis, 2026, Champalimaud Center
"""

#%% ###################################################
import copy
import numpy as np
from tqdm import tqdm

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import save_pairwise, CORR_FIELDS, PAIR_FIELDS, RF_TYPES
from rfgeometry.utils.corr_lib import compute_trace_correlation, compute_signal_noise_correlation
from rfgeometry.utils.pair_lib import compute_pairwise_anatomical_distance, compute_pairwise_delta_rf
from rfgeometry.utils.params import params

protocols       = ['GR', 'GN', 'SP']
calciumversions = ['dF', 'deconv']
binwidth        = params['trace_corr_binwidth']
seed            = 0     # signal correlations use a random split of trials into halves

#%% Helper functions
def load_traces(ses, calciumversion):
    """Full calcium traces of a trial-based session, re-read from the data folder into a shallow copy (so the
    dataset's celldata with tuning and layers is not overwritten). Same processing as 01a: deconv / meanF."""
    tmp = copy.copy(ses)
    tmp.load_data(load_behaviordata=False, load_calciumdata=True, load_videodata=False,
                  calciumversion=calciumversion)
    assert np.array_equal(tmp.celldata['cell_id'].to_numpy(), ses.celldata['cell_id'].to_numpy()), \
        'cells of the reloaded traces do not match the dataset for %s' % ses.session_id
    if calciumversion == 'deconv':
        tmp.calciumdata = tmp.calciumdata / ses.celldata['meanF'].to_numpy()[None, :]
    return tmp.calciumdata

def compute_delta_pref(ses):
    """Difference in preferred orientation, 0-90 deg (direction ignored), symmetric, NaN diagonal. Same as 06b.
    (compute_signal_noise_correlation also sets a delta_pref, |mod(a-b,180)|, which is not symmetric; it is
    overwritten here.)"""
    pref                = ses.celldata['pref_ori'].to_numpy().astype(float)
    delta_pref          = np.abs(np.mod(np.subtract.outer(pref, pref) + 90, 180) - 90)
    np.fill_diagonal(delta_pref, np.nan)
    return delta_pref

def compute_geometry(ses):
    """Anatomical distance, delta RF per RF type and delta pref ori; sets the PAIR_FIELDS attributes."""
    ses = compute_pairwise_anatomical_distance([ses])[0]
    for rf_type in RF_TYPES:
        ses = compute_pairwise_delta_rf([ses], rf_type=rf_type)[0]
        dm  = ses.distmat_rf
        np.fill_diagonal(dm, np.nan)
        setattr(ses, 'distmat_rf_' + rf_type, dm)
    ses.delta_pref = compute_delta_pref(ses)
    for f in ['distmat_xyz', 'distmat_xy']:
        np.fill_diagonal(getattr(ses, f), np.nan)
    return ses

def compute_correlations(ses, protocol, calciumversion):
    """trace_corr for all protocols, sig_corr and noise_corr for GR/GN; sets the CORR_FIELDS attributes."""
    if protocol in ['GR', 'GN']:
        np.random.seed(seed)
        ses = compute_signal_noise_correlation([ses], uppertriangular=False)[0]
        ses.calciumdata = load_traces(ses, calciumversion)
    ses = compute_trace_correlation([ses], binwidth=binwidth, uppertriangular=False)[0]
    if protocol in ['GR', 'GN']:
        ses.calciumdata = None      # drop the re-read traces again
    return ses

def clear_pairwise(ses):
    for f in CORR_FIELDS + PAIR_FIELDS + ['distmat_rf']:
        if hasattr(ses, f):
            delattr(ses, f)

#%% Compute and save, per protocol and calcium version
for protocol in protocols:
    for icv, calciumversion in enumerate(calciumversions):
        sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (protocol, calciumversion))
        for ses in tqdm(sessions, desc='Pairwise %s %s' % (protocol, calciumversion)):
            ses = compute_correlations(ses, protocol, calciumversion)
            save_pairwise(ses, CORR_FIELDS, protocol, calciumversion)
            if icv == 0:   # geometry does not depend on the calcium version: save it once
                ses = compute_geometry(ses)
                save_pairwise(ses, PAIR_FIELDS, protocol)
            clear_pairwise(ses)
        del sessions

# %%
