# -*- coding: utf-8 -*-
"""
Saving and loading of the pairwise (neuron x neuron) matrices computed by
1_scripts/01_datasets/01b_run_pairwise.py.

Layout in 2_pipeline/01b_run_pairwise/store/:
    <protocol>_<calciumversion>/<session_id>.npz   correlations (depend on the calcium version):
        trace_corr  correlation of the full traces, binned in params['trace_corr_binwidth'] s (GR, GN, SP)
        sig_corr    signal correlation, split-half (GR, GN)
        noise_corr  noise correlation of the trial residuals, per condition then averaged (GR: direction;
                    GN: orientation x speed)
        trace_cov   covariance of the same binned traces (GR, GN, SP)
        noise_cov   covariance of the same trial residuals (per condition, then averaged; GR, GN)
        trace_corr_FA   trace_corr after removing the first FA factor of the binned traces per area (GR, GN, SP)
        noise_corr_FA   noise_corr after removing per area and per condition the first FA factor of the residuals
                        (GR, GN); see corr_lib.compute_trace_corr_fa / compute_noise_corr_fa
        noise_corr_FApool  noise_corr after removing per area the first factor of ONE FA fitted on the residuals of
                        all conditions together (one stimulus-independent set of loadings; compute_noise_corr_fa
                        fa_scope='pooled'), then correlations per condition, averaged (GR, GN; added December 2026,
                        used by 05c and 06o; older stores lack it: rerun 01b)
        <corr>_logp     significance of each pairwise correlation, for trace_corr, noise_corr, trace_corr_FA,
                        noise_corr_FA and noise_corr_FApool (float16): signed -log10 one-sided p of the calibrated test of
                        corrsign_lib.signed_logp_matrix (Bartlett z, circular-shift null stratified by tail shape;
                        validated in the former 06i/06j). > 0: upper tail. Significantly positive at two-sided alpha:
                        logp > -log10(alpha / 2); negative: logp < log10(alpha / 2) (corr_lib.corr_sign_masks).
        noise_corr_still, noise_corr_FA_still, noise_corr_run, noise_corr_FA_run   (STATE_FIELDS; GR, GN; added
                        December 2026) noise_corr / noise_corr_FA from the stationary (mean running speed <
                        params['still_thr']) and running (> params['run_thr']) trials only, trial counts matched per
                        condition (corr_lib.state_trial_masks), each with its _logp. Missing for sessions where no
                        condition has params['noise_min_trials'] trials in both states. state_ntrials: [still, run]
                        trials used (0 if none; always stored, marks that the state split was run).
        trace_corr_still, trace_corr_FA_still, trace_corr_run, trace_corr_FA_run   (STATE_FIELDS_SP; SP) the same
                        for trace_corr / trace_corr_FA from the stationary and running time bins
                        (params['trace_corr_binwidth'], mean running speed per bin; bins next to another state
                        dropped; bin counts matched in whole epochs, corr_lib.state_bin_masks); state_ntrials: [still,
                        run] bins.
    <protocol>_pairs/<session_id>.npz              geometry (same for both calcium versions):
        delta_pref                      difference in preferred orientation, 0-90 deg (direction ignored)
        distmat_xyz, distmat_xy         anatomical distance (um); across-area pairs are NaN
        distmat_rf_F, _Fneu, _Fsmooth   Euclidean delta RF (deg) for each RF estimate

All matrices are full and symmetric (N x N, float32; the _logp fields float16) with NaN on the diagonal, except the
covariances, which keep the variances on the diagonal. Rows/columns are in the order of ses.celldata (checked against celldata['cell_id']).

Usage, after loading a dataset:
    from rfgeometry.loaddata.pairwise import load_pairwise
    sessions = load_pairwise(sessions, protocol='GR')
Then ses.noise_corr, ses.sig_corr, ses.trace_corr, ses.delta_pref, ses.distmat_xyz, ses.distmat_xy,
ses.distmat_rf_<rf_type> are set, and ses.distmat_rf = ses.distmat_rf_<params['rf_type']> (what corr_lib uses).
Two tuning differences are computed on load from the session's own celldata['pref_ori'] (cheap):
    ses.delta_pref_ori   difference in preferred orientation, 0-90 deg (ses.delta_pref is the same array)
    ses.delta_pref_dir   difference in preferred direction, 0-180 deg (0 = same direction, 180 = opposite); all NaN
                         when the tuning has no direction (GN, or SP with tuning from GN: sessiondata
                         'tuning_protocol'). Only meaningful for direction-selective neurons: filter on DSI
                         (bin_corr_deltarf_ses dsi_thr, dsi_filter='source' or 'both').
Select one in bin_corr_deltarf_ses with dpref_field='delta_pref_ori' (default 'delta_pref') or 'delta_pref_dir'.
!! The delta_pref stored by 01b comes from the dF dataset's pref_ori (geometry is saved once, from the first calcium
version), while pref_ori is computed per calcium version (deconv and dF differ for ~15% of neurons). With
delta_pref=True (default) load_pairwise therefore overwrites ses.delta_pref with the one computed from the loaded
celldata, so the delta ori always matches the pref_ori used for the rotation and tuning filters.
The covariances and the FA-removed correlations are not loaded by default (memory); ask for them with
    sessions = load_pairwise(sessions, protocol='GR', cov_fields=COV_FIELDS)
    sessions = load_pairwise(sessions, protocol='GR', corr_fields=['noise_corr_FA'], pair_fields=[])
The significance (<corr>_logp) of every loaded correlation in SIGN_CORR is loaded with it (sign=True, default);
bin_corr_deltarf_ses uses it for filtersign='pos'/'neg' (method 'frac' or 'mean') at two-sided alpha
params['corr_thr']. sign=False skips it (memory).
State-split noise correlations (stationary vs running trials, STATE_FIELDS; SP trace correlations: STATE_FIELDS_SP):
corr_fields=STATE_FIELDS also sets ses.state_ntrials ([still, run] trials, or bins for SP); a session without enough
running has 0 and no state fields.
"""
import os
import numpy as np

from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

SCRIPT          = '01b_run_pairwise'
CORR_FIELDS     = ['trace_corr', 'sig_corr', 'noise_corr']
COV_FIELDS      = ['trace_cov', 'noise_cov']
FA_FIELDS       = ['trace_corr_FA', 'noise_corr_FA', 'noise_corr_FApool']   # stored with the correlations, loaded only on request
STATE_FIELDS    = ['noise_corr_still', 'noise_corr_FA_still', 'noise_corr_run', 'noise_corr_FA_run']   # on request
STATE_FIELDS_SP = ['trace_corr_still', 'trace_corr_FA_still', 'trace_corr_run', 'trace_corr_FA_run']   # on request
SIGN_CORR       = (['trace_corr', 'noise_corr', 'trace_corr_FA', 'noise_corr_FA', 'noise_corr_FApool'] + STATE_FIELDS
                   + STATE_FIELDS_SP)   # with a significance
SIGN_FIELDS     = [f + '_logp' for f in SIGN_CORR]       # their signed -log10 p, loaded with the correlation
RF_TYPES        = ['F', 'Fneu', 'Fsmooth']
PAIR_FIELDS     = ['delta_pref', 'distmat_xyz', 'distmat_xy'] + ['distmat_rf_' + r for r in RF_TYPES]


def compute_delta_pref(celldata, direction=False):
    """Pairwise difference in preferred orientation (direction=False: 0-90 deg, direction ignored) or preferred
    direction (direction=True: 0-180 deg), from celldata['pref_ori']; symmetric, NaN diagonal, float32."""
    pref    = celldata['pref_ori'].to_numpy(dtype=float)
    d       = np.subtract.outer(pref, pref)
    if direction:
        dpref   = np.abs(np.mod(d + 180, 360) - 180)
    else:
        dpref   = np.abs(np.mod(d + 90, 180) - 90)
    np.fill_diagonal(dpref, np.nan)
    return dpref.astype(np.float32)


def tuning_has_direction(ses):
    """True if ses.celldata['pref_ori'] is a preferred direction (tuning from GR, 16 directions)."""
    sd = ses.sessiondata
    tprotocol = sd['tuning_protocol'].iloc[0] if 'tuning_protocol' in sd else sd['protocol'].iloc[0]
    return tprotocol == 'GR'


def add_delta_pref(ses):
    """Set ses.delta_pref = ses.delta_pref_ori (0-90) and ses.delta_pref_dir (0-180, NaN without direction
    tuning), both from ses.celldata['pref_ori'] (overwrites a stored delta_pref, see the module docstring)."""
    if 'pref_ori' not in ses.celldata:
        return ses
    ses.delta_pref      = compute_delta_pref(ses.celldata)
    ses.delta_pref_ori  = ses.delta_pref
    if tuning_has_direction(ses):
        ses.delta_pref_dir = compute_delta_pref(ses.celldata, direction=True)
    else:
        ses.delta_pref_dir = np.full(np.shape(ses.delta_pref), np.nan, dtype=np.float32)
    return ses


def pairwise_path(protocol, session_id, calciumversion=None, create=False):
    """Path of a session's correlation file (calciumversion given) or geometry file (calciumversion None)."""
    sub = '%s_%s' % (protocol, calciumversion) if calciumversion is not None else '%s_pairs' % protocol
    return os.path.join(pipeline_dir(SCRIPT, 'store', sub, create=create), session_id + '.npz')


def save_pairwise(ses, fields, protocol, calciumversion=None):
    """Save the attributes `fields` of session `ses` (float32) plus its cell_ids."""
    data = {f: np.asarray(getattr(ses, f), dtype=np.float16 if f.endswith('_logp') else np.float32)
            for f in fields if hasattr(ses, f)}
    data['cell_id'] = ses.celldata['cell_id'].to_numpy().astype(str)
    path = pairwise_path(protocol, ses.session_id, calciumversion, create=True)
    np.savez(path, **data)
    return path


def update_pairwise(ses, fields, protocol, calciumversion=None):
    """Add (or overwrite) the attributes `fields` of session `ses` in its existing store file, keeping the other
    fields (save_pairwise rewrites the file with only the fields given)."""
    path = pairwise_path(protocol, ses.session_id, calciumversion)
    if not os.path.exists(path):
        return save_pairwise(ses, fields, protocol, calciumversion)
    with np.load(path) as f:
        assert np.array_equal(f['cell_id'], ses.celldata['cell_id'].to_numpy().astype(str)), \
            'cells in %s do not match the session celldata' % path
        data = {k: f[k] for k in f.files}
    data.update({fl: np.asarray(getattr(ses, fl), dtype=np.float16 if fl.endswith('_logp') else np.float32)
                 for fl in fields if hasattr(ses, fl)})
    np.savez(path, **data)
    return path


def _load_into(ses, path, fields):
    if not os.path.exists(path):
        raise FileNotFoundError('%s not found: run 1_scripts/01_datasets/01b_run_pairwise.py' % path)
    with np.load(path) as f:
        assert np.array_equal(f['cell_id'], ses.celldata['cell_id'].to_numpy().astype(str)), \
            'cells in %s do not match the session celldata' % path
        for field in fields:
            if field in STATE_FIELDS + STATE_FIELDS_SP + ['state_ntrials'] and 'state_ntrials' not in f.files:
                raise KeyError('%s has no state-split noise correlations (added to 01b December 2026): run the state '
                               'section of 1_scripts/01_datasets/01b_run_pairwise.py' % path)
            if field in f.files:
                setattr(ses, field, f[field])
            elif field == 'noise_corr_FApool' and ses.sessiondata['protocol'].iloc[0] in ('GR', 'GN'):
                raise KeyError('%s has no %s (added to 01b after this store was made): rerun '
                               '1_scripts/01_datasets/01b_run_pairwise.py' % (path, field))
            elif field.endswith('_logp') and field[:-5] in f.files:
                raise KeyError('%s has %s but not its significance %s: rerun 1_scripts/01_datasets/01b_run_pairwise.py'
                               % (path, field[:-5], field))


def load_pairwise(sessions, protocol, calciumversion=None, corr_fields=CORR_FIELDS, pair_fields=PAIR_FIELDS,
                  rf_type=None, cov_fields=(), delta_pref=True, sign=True):
    """Attach stored pairwise matrices to each session (in place; also returned).
    calciumversion and rf_type default to params['calciumversion'] and params['rf_type']. Pass corr_fields=[]
    or pair_fields=[] to skip either file (saves memory); cov_fields=COV_FIELDS also loads the covariances.
    delta_pref=True (default) also sets ses.delta_pref_ori and ses.delta_pref_dir (see the module docstring).
    sign=True (default) also loads <corr>_logp for every loaded correlation in SIGN_CORR (see the module docstring)."""
    corr_fields     = list(corr_fields) + list(cov_fields)
    if any(f in STATE_FIELDS + STATE_FIELDS_SP for f in corr_fields):
        corr_fields += ['state_ntrials']        # sessions without enough running trials lack the STATE_FIELDS
    if sign:
        corr_fields += [f + '_logp' for f in corr_fields if f in SIGN_CORR]
    calciumversion  = params['calciumversion'] if calciumversion is None else calciumversion
    rf_type         = params['rf_type'] if rf_type is None else rf_type
    for ses in sessions:
        if len(corr_fields):
            _load_into(ses, pairwise_path(protocol, ses.session_id, calciumversion), corr_fields)
        if len(pair_fields):
            _load_into(ses, pairwise_path(protocol, ses.session_id), pair_fields)
            if hasattr(ses, 'distmat_rf_' + rf_type):
                ses.distmat_rf = getattr(ses, 'distmat_rf_' + rf_type)
        if delta_pref:
            add_delta_pref(ses)
    return sessions
