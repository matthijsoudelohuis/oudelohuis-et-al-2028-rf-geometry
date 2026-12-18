# -*- coding: utf-8 -*-
"""
Run script: computes for every GR, GN and SP session the trace, signal and noise correlations and the trace and
noise covariances (dF and deconv), the trace and noise correlations without the first FA mode per area
(trace_corr_FA: FA on the binned traces; noise_corr_FA: FA per stimulus condition on the trial residuals; as 04c),
plus the pair geometry (delta preferred orientation, anatomical distance and
delta RF for F, Fneu and Fsmooth). Noise correlations are computed per stimulus condition (min.
params['noise_min_trials'] trials) and averaged. Results go to 2_pipeline/01b_run_pairwise/store and are
attached by rfgeometry.loaddata.pairwise.load_pairwise; no plotting.
"""

#%% ###################################################
import copy
import numpy as np
from tqdm import tqdm

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import save_pairwise, CORR_FIELDS, COV_FIELDS, FA_FIELDS, PAIR_FIELDS, RF_TYPES
from rfgeometry.utils.corr_lib import (compute_trace_correlation, compute_signal_noise_correlation,
                                       compute_noise_corr_fa, compute_trace_corr_fa)
from rfgeometry.utils.pair_lib import compute_pairwise_anatomical_distance, compute_pairwise_delta_rf
from rfgeometry.utils.params import params

protocols       = ['GR', 'GN', 'SP']
calciumversions = ['dF', 'deconv']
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
    from rfgeometry.loaddata.pairwise import compute_delta_pref as _compute_delta_pref
    return _compute_delta_pref(ses.celldata)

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
    """trace_corr/trace_cov/trace_corr_FA for all protocols, sig_corr, noise_corr/noise_cov/noise_corr_FA for GR/GN;
    sets the CORR_FIELDS, COV_FIELDS and FA_FIELDS attributes."""
    if protocol in ['GR', 'GN']:
        np.random.seed(seed)
        ses = compute_signal_noise_correlation([ses], uppertriangular=False, compute_cov=True)[0]
        ses.noise_corr_FA = compute_noise_corr_fa(ses, protocol)
        ses.calciumdata = load_traces(ses, calciumversion)
    ses = compute_trace_correlation([ses], binwidth=params['trace_corr_binwidth'], uppertriangular=False, compute_cov=True)[0]
    ses.trace_corr_FA = compute_trace_corr_fa(ses, binwidth=params['trace_corr_binwidth'])
    if protocol in ['GR', 'GN']:
        ses.calciumdata = None      # drop the re-read traces again
    return ses

def clear_pairwise(ses):
    for f in CORR_FIELDS + COV_FIELDS + FA_FIELDS + PAIR_FIELDS + ['distmat_rf']:
        if hasattr(ses, f):
            delattr(ses, f)

#%% Compute and save, per protocol and calcium version
for protocol in protocols:
    for icv, calciumversion in enumerate(calciumversions):
        sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (protocol, calciumversion))
        for ses in tqdm(sessions, desc='Pairwise %s %s' % (protocol, calciumversion)):
            ses = compute_correlations(ses, protocol, calciumversion)
            save_pairwise(ses, CORR_FIELDS + COV_FIELDS + FA_FIELDS, protocol, calciumversion)
            if icv == 0:   # geometry does not depend on the calcium version: save it once
                ses = compute_geometry(ses)
                save_pairwise(ses, PAIR_FIELDS, protocol)
            clear_pairwise(ses)
        del sessions

# %%
