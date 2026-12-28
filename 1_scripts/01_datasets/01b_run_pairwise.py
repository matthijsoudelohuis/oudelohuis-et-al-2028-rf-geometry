# -*- coding: utf-8 -*-
"""
Run script: computes for every GR, GN and SP session the trace, signal and noise correlations and the trace and
noise covariances (dF and deconv), the trace and noise correlations without the first FA mode per area
(trace_corr_FA: FA on the binned traces; noise_corr_FA: FA per stimulus condition on the trial residuals;
noise_corr_FApool: one FA per area on the residuals of all conditions together, used by 05c and 06o),
the significance of each trace and noise correlation, with and without the FA mode (<corr>_logp: signed -log10 p of
the calibrated per-pair test, rfgeometry.utils.corrsign_lib.signed_logp_matrix, validated in the former 06i/06j (git history; report in 06w's out/); used for the
fractions of significantly positive / negative pairs), plus the pair geometry (delta preferred orientation,
anatomical distance and delta RF for F, Fneu and Fsmooth). Noise correlations are computed per stimulus condition (min.
params['noise_min_trials'] trials) and averaged. State-split noise correlations (GR, GN): noise_corr and noise_corr_FA
from the stationary (mean running speed < params['still_thr']) and running (> params['run_thr']) trials separately,
trial counts matched per condition (corr_lib.state_trial_masks), with their significance (STATE_FIELDS, used by the
12_* scripts); for SP the same for trace_corr / trace_corr_FA from the stationary and running time bins (bins next to
a state transition dropped, bin counts matched in whole epochs, corr_lib.state_bin_masks; STATE_FIELDS_SP). The last
two sections add them to an existing store without recomputing the rest. Results go to 2_pipeline/01b_run_pairwise/store and are
attached by rfgeometry.loaddata.pairwise.load_pairwise; no plotting.
"""

#%% ###################################################
import copy
import numpy as np
from tqdm import tqdm

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import (save_pairwise, update_pairwise, CORR_FIELDS, COV_FIELDS, FA_FIELDS,
                                          SIGN_FIELDS, PAIR_FIELDS, STATE_FIELDS, STATE_FIELDS_SP, RF_TYPES)
from rfgeometry.utils.corr_lib import (compute_trace_correlation, compute_signal_noise_correlation,
                                       compute_noise_corr_fa, compute_trace_corr_fa, noise_conditions,
                                       state_trial_masks, state_bin_masks)
from rfgeometry.utils.corrsign_lib import binned_traces, trace_matrix, noise_matrix, signed_logp_matrix
from rfgeometry.utils.pair_lib import compute_pairwise_anatomical_distance, compute_pairwise_delta_rf
from rfgeometry.utils.params import params

protocols       = ['GR', 'GN', 'SP']
STORE_FIELDS    = (CORR_FIELDS + COV_FIELDS + FA_FIELDS + STATE_FIELDS + STATE_FIELDS_SP + SIGN_FIELDS
                   + ['state_ntrials'])   # saved if present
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
    """Difference in preferred orientation, 0-90 deg (direction ignored), symmetric, NaN diagonal. Same as 07b.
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

def compute_significance(ses, kind, protocol=None):
    """Signed -log10 p of every pairwise correlation (corrsign_lib.signed_logp_matrix) without (k=0) and with (k=1)
    the first FA factor per area: sets <kind>_logp and <kind>_FA_logp, kind 'trace_corr' (binned ses.calciumdata, as
    compute_trace_correlation) or 'noise_corr' (residuals per condition, as compute_noise_corr_fa; also
    noise_corr_FApool_logp, the FA fitted once on the residuals of all conditions)."""
    areas   = ses.celldata['roi_name'].to_numpy()
    if kind == 'trace_corr':
        B, _    = binned_traces(ses.calciumdata, ses.sessiondata['fs'][0])
        variants = [(0, kind, None), (1, kind + '_FA', None)]
    else:
        variants = [(0, kind, 'condition'), (1, kind + '_FA', 'condition'), (1, kind + '_FApool', 'pooled')]
    for k, field, fa_scope in variants:
        if kind == 'trace_corr':
            Z       = trace_matrix(B, k, areas=areas)
            Tdof    = Z.shape[1]
        else:
            Z, nc   = noise_matrix(ses.respmat, noise_conditions(ses, protocol), k, areas=areas, fa_scope=fa_scope)
            Tdof    = Z.shape[1] - nc
        logp, _ = signed_logp_matrix(Z, Tdof)
        setattr(ses, field + '_logp', logp)
    return ses

def compute_state_correlations(ses, protocol):
    """noise_corr and noise_corr_FA (FA per area and condition, as compute_noise_corr_fa) from the stationary and
    running trials separately, trial counts matched per condition (corr_lib.state_trial_masks), each with its
    significance (as compute_significance): sets the STATE_FIELDS, their _logp and state_ntrials ([still, run]
    trials; [0, 0] and no STATE_FIELDS if no condition has params['noise_min_trials'] trials in both states)."""
    masks   = state_trial_masks(ses, protocol, seed=seed)
    ses.state_ntrials = np.array([masks['still'].sum(), masks['run'].sum()])
    if ses.state_ntrials[0] == 0:
        return ses
    areas   = ses.celldata['roi_name'].to_numpy()
    cond    = noise_conditions(ses, protocol)
    for state, m in masks.items():
        for k, field in [(0, 'noise_corr_' + state), (1, 'noise_corr_FA_' + state)]:
            setattr(ses, field, compute_noise_corr_fa(ses, protocol, n_components=k, trial_filter=m))
            Z, nc   = noise_matrix(ses.respmat[:, m], cond[m], k, areas=areas)
            logp, _ = signed_logp_matrix(Z, Z.shape[1] - nc)
            setattr(ses, field + '_logp', logp)
    return ses

def compute_state_trace_correlations(ses):
    """SP: trace_corr and trace_corr_FA (FA per area on the binned traces, as compute_trace_corr_fa) from the
    stationary and running time bins separately (corr_lib.state_bin_masks on the running speed binned like the
    traces: transitions dropped, bin counts matched in whole epochs), each with its significance (as
    compute_significance). Sets the STATE_FIELDS_SP, their _logp and state_ntrials ([still, run] bins)."""
    fs      = ses.sessiondata['fs'][0]
    B, _    = binned_traces(ses.calciumdata, fs)
    S, _    = binned_traces(np.asarray(ses.runspeed_F, dtype=float)[:, None], fs)
    masks   = state_bin_masks(S.ravel(), seed=seed)
    ses.state_ntrials = np.array([masks['still'].sum(), masks['run'].sum()])
    if ses.state_ntrials[0] < 2:
        ses.state_ntrials[:] = 0
        return ses
    areas   = ses.celldata['roi_name'].to_numpy()
    for state, m in masks.items():
        for k, field in [(0, 'trace_corr_' + state), (1, 'trace_corr_FA_' + state)]:
            Z       = trace_matrix(B[:, m], k, areas=areas)
            logp, r = signed_logp_matrix(Z)
            setattr(ses, field, r.astype(np.float32))
            setattr(ses, field + '_logp', logp)
    return ses

def compute_correlations(ses, protocol, calciumversion):
    """trace_corr/trace_cov/trace_corr_FA for all protocols, sig_corr, noise_corr/noise_cov/noise_corr_FA for GR/GN;
    sets the CORR_FIELDS, COV_FIELDS and FA_FIELDS attributes."""
    if protocol in ['GR', 'GN']:
        np.random.seed(seed)
        ses = compute_signal_noise_correlation([ses], uppertriangular=False, compute_cov=True)[0]
        ses.noise_corr_FA = compute_noise_corr_fa(ses, protocol)
        ses.noise_corr_FApool = compute_noise_corr_fa(ses, protocol, fa_scope='pooled')
        ses = compute_significance(ses, 'noise_corr', protocol)
        ses = compute_state_correlations(ses, protocol)
        ses.calciumdata = load_traces(ses, calciumversion)
    ses = compute_trace_correlation([ses], binwidth=params['trace_corr_binwidth'], uppertriangular=False, compute_cov=True)[0]
    ses.trace_corr_FA = compute_trace_corr_fa(ses, binwidth=params['trace_corr_binwidth'])
    ses = compute_significance(ses, 'trace_corr')
    if protocol == 'SP':
        ses = compute_state_trace_correlations(ses)
    if protocol in ['GR', 'GN']:
        ses.calciumdata = None      # drop the re-read traces again
    return ses

def clear_pairwise(ses):
    for f in (CORR_FIELDS + COV_FIELDS + FA_FIELDS + STATE_FIELDS + STATE_FIELDS_SP + SIGN_FIELDS + PAIR_FIELDS
              + ['distmat_rf', 'state_ntrials']):
        if hasattr(ses, f):
            delattr(ses, f)

#%% Compute and save, per protocol and calcium version
for protocol in protocols:
    for icv, calciumversion in enumerate(calciumversions):
        sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (protocol, calciumversion))
        for ses in tqdm(sessions, desc='Pairwise %s %s' % (protocol, calciumversion)):
            ses = compute_correlations(ses, protocol, calciumversion)
            save_pairwise(ses, STORE_FIELDS, protocol, calciumversion)
            if icv == 0:   # geometry does not depend on the calcium version: save it once
                ses = compute_geometry(ses)
                save_pairwise(ses, PAIR_FIELDS, protocol)
            clear_pairwise(ses)
        del sessions

#%% Datasets with AL (01a's last section, dataset_<protocol>_deconv_3_V1PMAL): same computations, stored under
# <protocol>_V1PMAL (load with load_pairwise(sessions, protocol='<protocol>_V1PMAL')), deconv only
for protocol in protocols:
    tag     = protocol + '_V1PMAL'
    sessions, nSessions = load_dataset('dataset_%s_%s_3_V1PMAL' % (protocol, params['calciumversion']))
    for ses in tqdm(sessions, desc='Pairwise %s' % tag):
        ses = compute_correlations(ses, protocol, params['calciumversion'])
        save_pairwise(ses, STORE_FIELDS, tag, params['calciumversion'])
        ses = compute_geometry(ses)
        save_pairwise(ses, PAIR_FIELDS, tag)
        clear_pairwise(ses)
    del sessions

#%% State-split noise correlations only (stationary vs running trials, STATE_FIELDS): added to the existing stores of
# the GR and GN datasets (update_pairwise keeps the other fields), so the full computation above need not be rerun
for protocol in ['GR', 'GN']:
    for calciumversion in calciumversions:
        sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (protocol, calciumversion))
        for ses in tqdm(sessions, desc='State split %s %s' % (protocol, calciumversion)):
            ses = compute_state_correlations(ses, protocol)
            update_pairwise(ses, STATE_FIELDS + [f + '_logp' for f in STATE_FIELDS] + ['state_ntrials'],
                            protocol, calciumversion)
            clear_pairwise(ses)
        del sessions

#%% State-split trace correlations only (SP, stationary vs running time bins, STATE_FIELDS_SP): added to the existing
# SP stores
for calciumversion in calciumversions:
    sessions, nSessions = load_dataset('dataset_SP_%s_2_all' % calciumversion)
    for ses in tqdm(sessions, desc='State split SP %s' % calciumversion):
        ses = compute_state_trace_correlations(ses)
        update_pairwise(ses, STATE_FIELDS_SP + [f + '_logp' for f in STATE_FIELDS_SP] + ['state_ntrials'],
                        'SP', calciumversion)
        clear_pairwise(ses)
    del sessions
