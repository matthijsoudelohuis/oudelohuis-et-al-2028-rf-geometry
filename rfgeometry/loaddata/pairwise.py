# -*- coding: utf-8 -*-
"""
Saving and loading of the pairwise (neuron x neuron) matrices computed by
1_scripts/03_noise_correlations/03a_run_pairwise_corr.py.

Layout in 2_pipeline/03a_run_pairwise_corr/store/:
    <protocol>_<calciumversion>/<session_id>.npz   correlations (depend on the calcium version):
        trace_corr  correlation of the full traces, binned in params['trace_corr_binwidth'] s (GR, GN, SP)
        sig_corr    signal correlation, split-half (GR, GN)
        noise_corr  noise correlation of the trial residuals, per condition then averaged (GR: direction;
                    GN: orientation x speed)
        trace_cov   covariance of the same binned traces (GR, GN, SP)
        noise_cov   covariance of the same trial residuals (per condition, then averaged; GR, GN)
    <protocol>_pairs/<session_id>.npz              geometry (same for both calcium versions):
        delta_pref                      difference in preferred orientation, 0-90 deg (direction ignored)
        distmat_xyz, distmat_xy         anatomical distance (um); across-area pairs are NaN
        distmat_rf_F, _Fneu, _Fsmooth   Euclidean delta RF (deg) for each RF estimate

All matrices are full and symmetric (N x N, float32) with NaN on the diagonal, except the covariances, which keep
the variances on the diagonal. Rows/columns are in the order of ses.celldata (checked against celldata['cell_id']).

Usage, after loading a dataset:
    from rfgeometry.loaddata.pairwise import load_pairwise
    sessions = load_pairwise(sessions, protocol='GR')
Then ses.noise_corr, ses.sig_corr, ses.trace_corr, ses.delta_pref, ses.distmat_xyz, ses.distmat_xy,
ses.distmat_rf_<rf_type> are set, and ses.distmat_rf = ses.distmat_rf_<params['rf_type']> (what corr_lib uses).
The covariances are not loaded by default (memory); ask for them with
    sessions = load_pairwise(sessions, protocol='GR', cov_fields=COV_FIELDS)
"""
import os
import numpy as np

from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

SCRIPT          = '03a_run_pairwise_corr'
CORR_FIELDS     = ['trace_corr', 'sig_corr', 'noise_corr']
COV_FIELDS      = ['trace_cov', 'noise_cov']
RF_TYPES        = ['F', 'Fneu', 'Fsmooth']
PAIR_FIELDS     = ['delta_pref', 'distmat_xyz', 'distmat_xy'] + ['distmat_rf_' + r for r in RF_TYPES]


def pairwise_path(protocol, session_id, calciumversion=None, create=False):
    """Path of a session's correlation file (calciumversion given) or geometry file (calciumversion None)."""
    sub = '%s_%s' % (protocol, calciumversion) if calciumversion is not None else '%s_pairs' % protocol
    return os.path.join(pipeline_dir(SCRIPT, 'store', sub, create=create), session_id + '.npz')


def save_pairwise(ses, fields, protocol, calciumversion=None):
    """Save the attributes `fields` of session `ses` (float32) plus its cell_ids."""
    data = {f: np.asarray(getattr(ses, f), dtype=np.float32) for f in fields if hasattr(ses, f)}
    data['cell_id'] = ses.celldata['cell_id'].to_numpy().astype(str)
    path = pairwise_path(protocol, ses.session_id, calciumversion, create=True)
    np.savez(path, **data)
    return path


def _load_into(ses, path, fields):
    if not os.path.exists(path):
        raise FileNotFoundError('%s not found: run 1_scripts/03_noise_correlations/03a_run_pairwise_corr.py' % path)
    with np.load(path) as f:
        assert np.array_equal(f['cell_id'], ses.celldata['cell_id'].to_numpy().astype(str)), \
            'cells in %s do not match the session celldata' % path
        for field in fields:
            if field in f.files:
                setattr(ses, field, f[field])


def load_pairwise(sessions, protocol, calciumversion=None, corr_fields=CORR_FIELDS, pair_fields=PAIR_FIELDS,
                  rf_type=None, cov_fields=()):
    """Attach stored pairwise matrices to each session (in place; also returned).
    calciumversion and rf_type default to params['calciumversion'] and params['rf_type']. Pass corr_fields=[]
    or pair_fields=[] to skip either file (saves memory); cov_fields=COV_FIELDS also loads the covariances."""
    corr_fields     = list(corr_fields) + list(cov_fields)
    calciumversion  = params['calciumversion'] if calciumversion is None else calciumversion
    rf_type         = params['rf_type'] if rf_type is None else rf_type
    for ses in sessions:
        if len(corr_fields):
            _load_into(ses, pairwise_path(protocol, ses.session_id, calciumversion), corr_fields)
        if len(pair_fields):
            _load_into(ses, pairwise_path(protocol, ses.session_id), pair_fields)
            if hasattr(ses, 'distmat_rf_' + rf_type):
                ses.distmat_rf = getattr(ses, 'distmat_rf_' + rf_type)
    return sessions
