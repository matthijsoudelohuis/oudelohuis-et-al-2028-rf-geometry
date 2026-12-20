# -*- coding: utf-8 -*-
"""
Development and calibration of the per-pair significance test. The same test (corrsign_lib.signed_logp_matrix, same
settings; identical p-values, checked) is now computed by 01b_run_pairwise for every trace and noise correlation with
0 and 1 FA factors (<corr>_logp, loaded by load_pairwise): other scripts use that. This script adds the held-out
calibration, the comparison with the old criterion and k = 3.
Run script: significance of every pairwise correlation among V1 and PM neurons (V1-V1, PM-PM, V1-PM), for the
fraction of significantly positive and negative pairs as a function of delta RF (06j_ana_corr_sign: V1-V1 in detail;
06k_ana_corr_sign_peak: peak of the negative fraction within area; 07h_ana_corr_sign_peak_across: V1-PM).
SP: trace correlations (binned traces, as 01b); GR: noise correlations (per-direction residuals, as 01b), each
without and with the first k FA factors removed per area (Rosenbaum et al. 2017; for GR per condition as well, as
01b's noise_corr_FA), k in FA_KS.

Test (rfgeometry.utils.corrsign_lib): z = r / Bartlett sd (autocorrelation of both series, lags 1..MAXLAG), then
one-sided empirical p-values for both tails from a circular-shift null (each neuron's series shifted by an independent
random offset) pooled within strata of pairs with similar tail shape (log of the product of the two neurons' 4th
moments, NSTRATA quantile strata). Needed because sparse deconvolved activity gives a skewed, heavy-tailed null:
Gaussian p-values over-call positive and under-call negative correlations, more so for sparser pairs.
Calibration: false positive rates per tail on held-out surrogates (other seed) for four tests: the old criterion
(corr_lib.filter_corr_p: t-distribution pdf < alpha with n = frames (SP) / trials (GR), as in bin_corr_deltarf_ses),
naive Gaussian (n = samples), Bartlett Gaussian, and the stratified empirical null; overall ('all'), per quintile of
the pair's tail-shape stratum ('0'-'4') and per area pair ('V1-V1', 'PM-PM', 'V1-PM') in column 'group'.

Stored per protocol and session in 2_pipeline/06i_run_corr_sign/store/<protocol>/<session_id>.npz: the V1 and PM
neurons in the dataset's celldata order (cell_id and roi_name to check and select), upper triangles of r (float32)
and of the signed -log10 one-sided p (float16, + = upper tail) per k, neuron moments, sample counts; calibration
tables in store/calibration_<protocol>.csv. Takes ~45 min for SP + GR.
"""

#%% ###################################################
import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
from rfgeometry.utils.corrsign_lib import (binned_traces, trace_matrix, noise_matrix, corr_from_Z, acf_rows, null_sd,
                                           zcrit, old_rcrit, circular_shift_null, neuron_moments, pair_strata,
                                           StratifiedNull, to_triu)
resultdir = pipeline_dir('06i_run_corr_sign', 'store')

PROTOCOLS   = ['SP', 'GR']
AREAS       = ['V1', 'PM']
AREAPAIRS   = ['V1-V1', 'PM-PM', 'V1-PM']
FA_KS       = [0, 1, 3]         # number of FA factors removed per area (0 = raw correlations)
MAXLAG      = 20                # samples (SP: 0.5 s bins; GR: trials) for the Bartlett variance
NSTRATA     = 20                # tail-shape strata of the empirical null
NNULL       = 20e6              # target number of null pair values per session (sets the number of surrogates)
NHOLDOUT    = 3                 # held-out surrogates for the calibration
ALPHAS      = [0.05, 0.01, 0.001]   # two-sided; each tail gets alpha / 2


#%% Helper functions
def session_matrix(ses, protocol, k, sel, areas):
    """Standardized data matrix Z (selected neurons x samples, FA per area), degrees of freedom and n for the old
    criterion."""
    if protocol == 'SP':
        B, _        = binned_traces(ses.calciumdata, ses.sessiondata['fs'][0])
        Z           = trace_matrix(B[sel], k, areas=areas)
        return Z, Z.shape[1], len(ses.ts_F)
    cond            = ses.trialdata['Orientation'].to_numpy()
    Z, nconds       = noise_matrix(ses.respmat[sel], cond, k, areas=areas)
    return Z, Z.shape[1] - nconds, ses.respmat.shape[1]


def calibration(sd, r_null_gen, S, snull, Tdof, n_old, groups):
    """Held-out false positive rate per tail (fraction / (alpha/2)) for the four tests, per group of pairs (groups:
    dict name -> boolean neurons x neurons). Returns a list of dict rows."""
    acc         = {}
    for rn in r_null_gen:
        ok      = np.isfinite(rn) & (S >= 0)
        r       = rn[ok]
        z       = r / sd[ok]
        sp      = snull.signed_logp(z, S[ok])
        gsel    = {g: m[ok] for g, m in groups.items()}
        for a in ALPHAS:
            zc, lp  = zcrit(a), -np.log10(a / 2)
            rc_old  = old_rcrit(n_old, a)
            tests   = {'old': (r > rc_old, r < -rc_old),
                       'naive': (r * np.sqrt(Tdof) > zc, r * np.sqrt(Tdof) < -zc),
                       'bartlett': (z > zc, z < -zc),
                       'stratified': (sp > lp, sp < -lp)}
            for test, (pos, neg) in tests.items():
                for g, m in gsel.items():
                    key     = (test, a, g)
                    acc[key] = acc.get(key, np.zeros(3)) + [pos[m].sum(), neg[m].sum(), m.sum()]
    return [dict(test=test, alpha=a, group=g, fpr_pos=npos / n / (a / 2), fpr_neg=nneg / n / (a / 2), npairs=n)
            for (test, a, g), (npos, nneg, n) in acc.items() if n > 0]


def run_session(ses, protocol):
    roi         = ses.celldata['roi_name'].to_numpy()
    sel         = np.isin(roi, AREAS)
    areas       = roi[sel]
    out         = dict(cell_id=ses.celldata['cell_id'][sel].to_numpy().astype(str), roi_name=areas.astype(str))
    calrows     = []
    for k in FA_KS:
        Z, Tdof, n_old  = session_matrix(ses, protocol, k, sel, areas)
        N, T            = Z.shape
        r               = corr_from_Z(Z)
        sd              = null_sd(acf_rows(Z, MAXLAG), T, Tdof)
        m3, m4          = neuron_moments(Z)
        S, edges        = pair_strata(m4, NSTRATA)

        # Null from circular shifts (seed 0), pooled per stratum:
        nshift          = int(max(8, np.ceil(NNULL / N ** 2)))
        zs, ss          = [], []
        for rn in circular_shift_null(Z, nshift=nshift, seed=0):
            ok          = np.isfinite(rn) & (S >= 0)
            zs.append((rn[ok] / sd[ok]).astype(np.float32))
            ss.append(S[ok])
        snull           = StratifiedNull(np.concatenate(zs), np.concatenate(ss), NSTRATA)
        del zs, ss

        iu              = np.triu_indices(N, k=1)
        sp              = snull.signed_logp(r[iu] / sd[iu], S[iu])
        out['r_k%d' % k]    = to_triu(r)
        out['sp_k%d' % k]   = sp.astype(np.float16)
        out['m3_k%d' % k], out['m4_k%d' % k] = m3.astype(np.float32), m4.astype(np.float32)
        out['nnull_k%d' % k] = nshift
        del sp, iu

        # Held-out calibration (other seed), overall, per tail-shape quintile and per area pair:
        groups          = {'all': S >= 0}
        quint           = S // (NSTRATA // 5)
        groups.update({str(q): quint == q for q in range(5)})
        for ap in AREAPAIRS:
            a1, a2      = ap.split('-')
            m           = np.outer(areas == a1, areas == a2)
            groups[ap]  = m | m.T
        rows            = calibration(sd, circular_shift_null(Z, nshift=NHOLDOUT, seed=1), S, snull, Tdof, n_old, groups)
        calrows        += [dict(row, k=k, session_id=ses.session_id, protocol=protocol) for row in rows]
        del snull, groups, r, sd, S
    out['T'], out['Tdof'], out['n_old'] = T, Tdof, n_old
    return out, calrows


#%% Compute and save
for protocol in PROTOCOLS:
    sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
    os.makedirs(os.path.join(resultdir, protocol), exist_ok=True)
    calib_all   = []
    for ses in tqdm(sessions, desc='Correlation significance %s' % protocol):
        t0          = time.time()
        out, calrows = run_session(ses, protocol)
        np.savez(os.path.join(resultdir, protocol, ses.session_id + '.npz'), **out)
        calib_all  += calrows
        print('%s %s: %d V1 + PM neurons, %.0f s' % (protocol, ses.session_id, len(out['cell_id']), time.time() - t0))
    pd.DataFrame(calib_all).to_csv(os.path.join(resultdir, 'calibration_%s.csv' % protocol), index=False)
    del sessions

# %%
