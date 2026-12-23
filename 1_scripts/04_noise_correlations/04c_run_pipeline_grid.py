# -*- coding: utf-8 -*-
"""
Run script: effect of analysis choices on three established results, without plotting.
    1) correlations decay with anatomical distance within area
    2) correlations decay with delta RF within area
    3) across V1-PM, correlations are highest for matched RFs and decay with delta RF (esp. co-tuned pairs)

Stage A loads, per session and calcium version (dF / deconv), the pairwise matrices stored by 01b_run_pairwise
(nothing is recomputed here; 01b must have been run for both calcium versions):
    GR, GN  noise_{corr,cov}_cond     01b noise_corr / noise_cov: residuals per stimulus condition, corr/cov per
                                      condition, then averaged (conditions with >= params['noise_min_trials'] trials)
            noise_corr_condFA         01b noise_corr_FA: as _cond, after removing per area and per condition the
                                      first FA mode of that area's residuals
            trace_{corr,cov}          01b trace_corr / trace_cov: binned full traces (stimuli and gray periods)
    SP      trace_{corr,cov}          01b trace_corr / trace_cov: binned traces (params['trace_corr_binwidth'] s)
            trace_corr_FA             01b trace_corr_FA: same, after removing per area the first FA mode
The variant names are kept from the earlier version of this script (which also had pooled-residual, raw-trial and
FA-removed covariance variants, computed here; removed December 2026), so 04d, 05a and 06a read them unchanged.
Stage B bins every matrix over the upper-triangle pairs, for every neuron filter and RF type, and stores
sum, sum of squares and count per bin and per pair group (area pair x same/different plane x depth pair, and
for delta RF also x tuning-similarity class). All effect metrics are computed from these sums in 04d.

Results: 2_pipeline/04c_run_pipeline_grid/store/<protocol>_<calciumversion>/<session_id>.npz
"""

#%% ###################################################
import os
import time
import numpy as np
from tqdm import tqdm

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

SCRIPT          = '04c_run_pipeline_grid'

#%% Settings
protocols       = ['GR', 'GN', 'SP']
calciumversions = ['dF', 'deconv']
only_session_id = None          # e.g. ['LPE10919_2023_11_06'] to run a single session
overwrite       = False         # recompute sessions that already have a result file


dist_edges      = np.arange(params['min_dist'], 500 + 1e-9, 5)    # um, within-area anatomical distance (xyz)
drf_edges       = np.arange(0, 75 + 1e-9, 2.5)          # deg, delta RF
cotuned_max     = 22.5      # deg delta pref ori: co-tuned
orthotuned_min  = 75        # deg delta pref ori: ortho-tuned

RF_TYPES        = ['F', 'Fneu', 'Fsmooth']
FILTERS         = ['none', 'noise', 'r2_0.1', 'r2_0.2', 'tuning_var', 'OSI']
tuning_var_thr  = 0.025
OSI_thr         = 0.4

# variant name in this grid -> 01b field (load_pairwise: correlations, _FA versions and covariances)
VARIANTS = {'trial': {'noise_corr_cond': 'noise_corr', 'noise_cov_cond': 'noise_cov',
                      'noise_corr_condFA': 'noise_corr_FA', 'trace_corr': 'trace_corr', 'trace_cov': 'trace_cov'},
            'SP':    {'trace_corr': 'trace_corr', 'trace_cov': 'trace_cov', 'trace_corr_FA': 'trace_corr_FA'}}

AREAPAIRS   = ['V1-V1', 'PM-PM', 'V1-PM']
PLANEPAIRS  = ['same', 'diff']
DEPTHPAIRS  = ['sup-sup', 'deep-deep', 'sup-deep']
TUNECLASSES = ['cotuned', 'orthotuned', 'other']
GROUPS      = ['%s|%s|%s' % (a, p, d) for a in AREAPAIRS for p in PLANEPAIRS for d in DEPTHPAIRS]

#%% Stage A: pairwise matrices (stored by 01b)
def stored_matrices(ses, protocol, calciumversion, iu):
    """The grid's variants for one session as upper-triangle float32 vectors, loaded from 01b_run_pairwise
    (load_pairwise; correlations, _FA correlations and covariances). Raises if 01b has not stored a field."""
    fields  = VARIANTS['SP' if protocol == 'SP' else 'trial']
    corr    = [f for f in fields.values() if '_cov' not in f]
    cov     = [f for f in fields.values() if '_cov' in f]
    load_pairwise([ses], protocol=protocol, calciumversion=calciumversion, corr_fields=corr, cov_fields=cov,
                  pair_fields=[], delta_pref=False, sign=False)
    out     = {v: np.asarray(getattr(ses, f))[iu].astype(np.float32) for v, f in fields.items()}
    for f in fields.values():
        delattr(ses, f)
    return out

#%% Stage B: pair geometry, groups and binned sums
def pair_geometry(ses, iu):
    """Per upper-triangle pair: anatomical distance, delta RF per RF type, group and tuning-class codes."""
    cd      = ses.celldata
    i, j    = iu
    xyz     = cd[['xloc', 'yloc', 'depth']].to_numpy(dtype=float)
    g       = {'dist': np.sqrt(((xyz[i] - xyz[j]) ** 2).sum(axis=1))}
    for rf in RF_TYPES:
        az, el  = cd['rf_az_' + rf].to_numpy(dtype=float), cd['rf_el_' + rf].to_numpy(dtype=float)
        g['drf_' + rf] = np.sqrt((az[i] - az[j]) ** 2 + (el[i] - el[j]) ** 2)
    pref    = cd['pref_ori'].to_numpy(dtype=float)
    dpref   = np.abs(np.mod(pref[i] - pref[j] + 90, 180) - 90)

    v1      = (cd['roi_name'] == 'V1').to_numpy()
    sup     = (cd['depth'].to_numpy(dtype=float) < params['layer_splitdepth'])
    plane   = cd['plane_idx'].to_numpy()
    areapair    = np.where(v1[i] & v1[j], 0, np.where(~v1[i] & ~v1[j], 1, 2))
    planepair   = (plane[i] != plane[j]).astype(int)
    depthpair   = np.where(sup[i] & sup[j], 0, np.where(~sup[i] & ~sup[j], 1, 2))
    g['group']  = (areapair * len(PLANEPAIRS) + planepair) * len(DEPTHPAIRS) + depthpair
    g['tclass'] = np.where(dpref <= cotuned_max, 0, np.where(dpref > orthotuned_min, 1, 2))
    g['within'] = areapair < 2
    return g

def neuron_filter(cd, name, rf):
    if name == 'none':          return np.ones(len(cd), bool)
    if name == 'noise':         return (cd['noise_level'] < 20).to_numpy()   # grid option; the former params['noise_thr']
    if name.startswith('r2_'):  return (cd['rf_r2_' + rf] > float(name[3:])).to_numpy()
    if name == 'tuning_var':    return (cd['tuning_var'] > tuning_var_thr).to_numpy()
    if name == 'OSI':
        return (cd['OSI'] > OSI_thr).to_numpy() if 'OSI' in cd and cd['OSI'].notna().any() else np.zeros(len(cd), bool)

def binned_sums(vecs, variants, key, sel, nkeys):
    """sum, sum of squares and count of every variant's values per key, over the selected pairs."""
    out = np.zeros((3, len(variants), nkeys))
    k0  = key[sel]
    for iv, v in enumerate(variants):
        vals    = vecs[v][sel]
        ok      = np.isfinite(vals)
        k, x    = k0[ok], vals[ok].astype(float)
        out[0, iv] = np.bincount(k, weights=x, minlength=nkeys)
        out[1, iv] = np.bincount(k, weights=x * x, minlength=nkeys)
        out[2, iv] = np.bincount(k, minlength=nkeys)
    return out

def bin_session(ses, vecs, variants, iu):
    """Binned sums for distance (within area) and delta RF (all area pairs) for every filter and RF type.
    Returns dist (3, V, F, R, G, nbins_dist) and drf (3, V, F, R, G, T, nbins_drf) and neuron counts."""
    cd      = ses.celldata
    i, j    = iu
    g       = pair_geometry(ses, iu)
    nG, nT  = len(GROUPS), len(TUNECLASSES)
    nbd, nbr = len(dist_edges) - 1, len(drf_edges) - 1

    dbin    = np.floor((g['dist'] - dist_edges[0]) / np.diff(dist_edges[:2])).astype(np.int64)
    d_ok    = g['within'] & (g['dist'] >= dist_edges[0]) & (g['dist'] < dist_edges[-1])
    dkey    = g['group'] * nbd + np.where(d_ok, dbin, 0)
    far_ok  = ~g['within'] | (g['dist'] >= params['min_dist'])            # within area: exclude too-close pairs

    dist    = np.zeros((3, len(variants), len(FILTERS), len(RF_TYPES), nG * nbd))
    drf     = np.zeros((3, len(variants), len(FILTERS), len(RF_TYPES), nG * nT * nbr))
    nneu    = np.zeros((len(FILTERS), len(RF_TYPES), 2), dtype=int)     # V1, PM neurons passing the filter
    v1      = (cd['roi_name'] == 'V1').to_numpy()
    for ifl, fl in enumerate(FILTERS):
        for ir, rf in enumerate(RF_TYPES):
            fmask   = neuron_filter(cd, fl, rf)
            nneu[ifl, ir] = [np.sum(fmask & v1), np.sum(fmask & ~v1)]
            pmask   = fmask[i] & fmask[j]
            if ir == 0 or fl.startswith('r2_'):     # distance binning does not depend on the RF type otherwise
                dist[:, :, ifl, ir] = binned_sums(vecs, variants, dkey, pmask & d_ok, nG * nbd)
            else:
                dist[:, :, ifl, ir] = dist[:, :, ifl, 0]
            r       = g['drf_' + rf]
            r_ok    = pmask & far_ok & np.isfinite(r) & (r < drf_edges[-1])
            rbin    = np.floor(np.where(r_ok, r, 0) / np.diff(drf_edges[:2])).astype(np.int64)
            rkey    = (g['group'] * nT + g['tclass']) * nbr + rbin
            drf[:, :, ifl, ir] = binned_sums(vecs, variants, rkey, r_ok, nG * nT * nbr)
    dist = dist.reshape(3, len(variants), len(FILTERS), len(RF_TYPES), nG, nbd)
    drf  = drf.reshape(3, len(variants), len(FILTERS), len(RF_TYPES), nG, nT, nbr)
    return dist, drf, nneu

#%% Run
def run_session(ses, protocol, calciumversion):
    t0      = time.time()
    N       = len(ses.celldata)
    iu      = np.triu_indices(N, k=1)
    timing  = {}
    variants = list(VARIANTS['SP' if protocol == 'SP' else 'trial'])
    vecs     = stored_matrices(ses, protocol, calciumversion, iu)
    timing['stageA'] = time.time() - t0

    t1 = time.time()
    dist, drf, nneu = bin_session(ses, vecs, variants, iu)
    timing['stageB'] = time.time() - t1
    return dict(dist=dist.astype(np.float64), drf=drf.astype(np.float64), nneurons=nneu,
                variants=np.array(variants), filters=np.array(FILTERS), rf_types=np.array(RF_TYPES),
                groups=np.array(GROUPS), tuneclasses=np.array(TUNECLASSES),
                dist_edges=dist_edges, drf_edges=drf_edges, N=N,
                tuning_protocol=str(ses.sessiondata['tuning_protocol'][0]) if 'tuning_protocol' in ses.sessiondata
                                else protocol,
                **{'time_' + k: v for k, v in timing.items()})

def result_path(protocol, calciumversion, session_id):
    return os.path.join(pipeline_dir(SCRIPT, 'store', '%s_%s' % (protocol, calciumversion)), session_id + '.npz')

for protocol in protocols:
    for calciumversion in calciumversions:
        sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (protocol, calciumversion))
        if only_session_id is not None:
            sessions = [s for s in sessions if s.session_id in only_session_id]
        for ses in tqdm(sessions, desc='Pipeline grid %s %s' % (protocol, calciumversion)):
            path = result_path(protocol, calciumversion, ses.session_id)
            if os.path.exists(path) and not overwrite:
                continue
            res = run_session(ses, protocol, calciumversion)
            np.savez_compressed(path, **res)
            print('%s %s %s: N=%d, stage A %.0f s, stage B %.0f s' % (protocol, calciumversion, ses.session_id,
                  res['N'], res['time_stageA'], res['time_stageB']))
            if hasattr(ses, 'calciumdata'):     # SP datasets keep the traces; not needed here
                del ses.calciumdata
        del sessions

# %%
