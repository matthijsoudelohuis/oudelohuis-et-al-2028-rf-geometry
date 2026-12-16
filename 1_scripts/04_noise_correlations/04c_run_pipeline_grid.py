# -*- coding: utf-8 -*-
"""
Run script: effect of analysis choices on three established results, without plotting.
    1) correlations decay with anatomical distance within area
    2) correlations decay with delta RF within area
    3) across V1-PM, correlations are highest for matched RFs and decay with delta RF (esp. co-tuned pairs)

Stage A computes, per session and calcium version (dF / deconv), several pairwise matrices:
    GR, GN  noise_{corr,cov}_cond     residuals per stimulus condition, corr/cov per condition, then averaged
                                      (conditions with >= params['noise_min_trials'] trials, as in 01b)
            noise_{corr,cov}_pool     residuals of all trials pooled, one corr/cov
            raw_{corr,cov}            trial responses without subtracting the condition mean (includes signal)
            noise_{corr,cov}_condFA   as _cond, after removing per area and per condition the first factor of a
                                      one-factor FA fitted on that area's residuals
            trace_{corr,cov}          binned full traces, from 01b_run_pairwise (datasets do not keep traces)
    SP      trace_{corr,cov}          binned traces (params['trace_corr_binwidth'] s)
            trace_{corr,cov}_FA       same, after removing per area the first FA factor of the binned traces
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
from sklearn.decomposition import FactorAnalysis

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

min_trials      = params['noise_min_trials']
binwidth        = params['trace_corr_binwidth']
min_dist        = params['min_dist']            # um, pairs closer than this are excluded (within area)
depth_split     = params['layer_splitdepth']    # um, superficial < depth_split <= deep
noise_thr       = params['noise_thr']

dist_edges      = np.arange(min_dist, 500 + 1e-9, 5)    # um, within-area anatomical distance (xyz)
drf_edges       = np.arange(0, 75 + 1e-9, 2.5)          # deg, delta RF
cotuned_max     = 22.5      # deg delta pref ori: co-tuned
orthotuned_min  = 75        # deg delta pref ori: ortho-tuned

RF_TYPES        = ['F', 'Fneu', 'Fsmooth']
FILTERS         = ['none', 'noise', 'r2_0.1', 'r2_0.2', 'tuning_var', 'OSI']
tuning_var_thr  = 0.025
OSI_thr         = 0.4

VARIANTS = {'trial': ['noise_corr_cond', 'noise_cov_cond', 'noise_corr_pool', 'noise_cov_pool',
                      'raw_corr', 'raw_cov', 'noise_corr_condFA', 'noise_cov_condFA', 'trace_corr', 'trace_cov'],
            'SP':    ['trace_corr', 'trace_cov', 'trace_corr_FA', 'trace_cov_FA']}

AREAPAIRS   = ['V1-V1', 'PM-PM', 'V1-PM']
PLANEPAIRS  = ['same', 'diff']
DEPTHPAIRS  = ['sup-sup', 'deep-deep', 'sup-deep']
TUNECLASSES = ['cotuned', 'orthotuned', 'other']
GROUPS      = ['%s|%s|%s' % (a, p, d) for a in AREAPAIRS for p in PLANEPAIRS for d in DEPTHPAIRS]

#%% Stage A: pairwise matrices
def condition_labels(ses, protocol):
    """Stimulus condition of every trial: direction (GR) or center orientation x speed (GN)."""
    td = ses.trialdata
    if protocol == 'GR':
        return td['Orientation'].to_numpy()
    return (td['centerOrientation'].astype(int).astype(str) + '_' + td['centerSpeed'].astype(int).astype(str)).to_numpy()

def remove_fa_mode(R, areas):
    """Remove from residuals R (neurons x samples, centered) the first factor of a one-factor FA, fitted
    separately per area. Returns the cleaned copy."""
    Rc = R.copy()
    for area in np.unique(areas):
        idx     = areas == area
        X       = R[idx].T                                  # samples x neurons
        keep    = X.std(axis=0) > 0                         # FA needs nonzero variance
        fa      = FactorAnalysis(n_components=1, random_state=0).fit(X[:, keep])
        z       = fa.transform(X[:, keep])                  # samples x 1, posterior mean of the factor
        sub     = np.zeros_like(X)
        sub[:, keep] = z @ fa.components_
        Rc[idx] = (X - sub).T
    return Rc

class NanMeanAccumulator:
    """Running nan-ignoring mean of N x N matrices (per-condition corr/cov averaged over conditions)."""
    def __init__(self, N):
        self.s = np.zeros((N, N)); self.n = np.zeros((N, N), dtype=np.int32)
    def add(self, M):
        ok = np.isfinite(M); self.s[ok] += M[ok]; self.n += ok
    def mean(self):
        with np.errstate(invalid='ignore', divide='ignore'):
            return self.s / self.n

def trial_matrices(ses, protocol, iu):
    """Noise (per condition, pooled, FA-removed) and raw trial corr/cov, as upper-triangle vectors."""
    X       = np.asarray(ses.respmat, dtype=float)          # neurons x trials
    areas   = ses.celldata['roi_name'].to_numpy()
    cond    = condition_labels(ses, protocol)
    N       = X.shape[0]
    out     = {}
    acc     = {k: NanMeanAccumulator(N) for k in ['noise_corr_cond', 'noise_cov_cond',
                                                  'noise_corr_condFA', 'noise_cov_condFA']}
    R_pool  = []
    with np.errstate(invalid='ignore', divide='ignore'):
        for c in np.unique(cond):
            idx = np.where(cond == c)[0]
            if len(idx) < min_trials:
                continue
            R = X[:, idx] - X[:, idx].mean(axis=1, keepdims=True)
            R_pool.append(R)
            acc['noise_corr_cond'].add(np.corrcoef(R))
            acc['noise_cov_cond'].add(np.cov(R))
            Rc = remove_fa_mode(R, areas)
            acc['noise_corr_condFA'].add(np.corrcoef(Rc))
            acc['noise_cov_condFA'].add(np.cov(Rc))
        for k, a in acc.items():
            out[k] = a.mean()[iu].astype(np.float32)
        R_pool = np.concatenate(R_pool, axis=1)
        out['noise_corr_pool']  = np.corrcoef(R_pool)[iu].astype(np.float32)
        out['noise_cov_pool']   = np.cov(R_pool)[iu].astype(np.float32)
        out['raw_corr']         = np.corrcoef(X)[iu].astype(np.float32)
        out['raw_cov']          = np.cov(X)[iu].astype(np.float32)
    return out

def stored_trace_matrices(ses, protocol, calciumversion, iu):
    """trace_corr/trace_cov of trial-based sessions from 01b_run_pairwise."""
    load_pairwise([ses], protocol=protocol, calciumversion=calciumversion, corr_fields=['trace_corr', 'noise_corr'],
                  pair_fields=[], cov_fields=['trace_cov'])
    out = {'trace_corr': ses.trace_corr[iu].astype(np.float32), 'trace_cov': ses.trace_cov[iu].astype(np.float32)}
    check = ses.noise_corr[iu]          # kept to check the per-condition noise corr against 01b
    del ses.trace_corr, ses.trace_cov, ses.noise_corr
    return out, check

def sp_matrices(ses, iu):
    """Trace corr/cov of binned SP traces, with and without the first FA mode per area."""
    nfr     = int(np.round(ses.sessiondata['fs'][0] * binwidth))
    data    = np.asarray(ses.calciumdata, dtype=float).T            # neurons x time
    nbins   = data.shape[1] // nfr
    B       = data[:, :nbins * nfr].reshape(data.shape[0], nbins, nfr).mean(axis=2)
    B       = B - B.mean(axis=1, keepdims=True)
    Bc      = remove_fa_mode(B, ses.celldata['roi_name'].to_numpy())
    with np.errstate(invalid='ignore', divide='ignore'):
        return {'trace_corr':    np.corrcoef(B)[iu].astype(np.float32),
                'trace_cov':     np.cov(B)[iu].astype(np.float32),
                'trace_corr_FA': np.corrcoef(Bc)[iu].astype(np.float32),
                'trace_cov_FA':  np.cov(Bc)[iu].astype(np.float32)}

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
    sup     = (cd['depth'].to_numpy(dtype=float) < depth_split)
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
    if name == 'noise':         return (cd['noise_level'] < noise_thr).to_numpy()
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
    far_ok  = ~g['within'] | (g['dist'] >= min_dist)            # within area: exclude too-close pairs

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
    if protocol == 'SP':
        variants = VARIANTS['SP']
        vecs     = sp_matrices(ses, iu)
        check    = None
    else:
        variants = VARIANTS['trial']
        vecs     = trial_matrices(ses, protocol, iu)
        trace, check = stored_trace_matrices(ses, protocol, calciumversion, iu)
        vecs.update(trace)
    timing['stageA'] = time.time() - t0
    if check is not None:   # per-condition noise corr must equal the one stored by 01b
        ok = np.isfinite(check) & np.isfinite(vecs['noise_corr_cond'])
        timing['max_diff_noise_corr_vs_01b'] = float(np.max(np.abs(check[ok] - vecs['noise_corr_cond'][ok])))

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
                  res['N'], res['time_stageA'], res['time_stageB'])
                  + ('' if 'time_max_diff_noise_corr_vs_01b' not in res else
                     ', max |noise_corr - 01b| %.1e' % res['time_max_diff_noise_corr_vs_01b']))
        del sessions

# %%
