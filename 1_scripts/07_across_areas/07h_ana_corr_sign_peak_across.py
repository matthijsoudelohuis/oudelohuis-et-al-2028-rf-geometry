# -*- coding: utf-8 -*-
"""
Fraction of significantly positive and negative pairwise correlations as a function of retinotopic distance |ΔRF|,
across areas (V1-PM; undirected: |ΔRF| does not depend on the order), for SP trace correlations and GR noise
correlations with the first FA factor removed per area (and condition) (k=1, Rosenbaum et al. 2017). The across-area
version of 06w (within area, V1-V1 and PM-PM) and of 05b (ΔXY), same layout. Across-area pairs have no anatomical
distance, so there is no distance-band control here.
Data: per-pair correlations and their significance (01b <corr>_logp: signed -log10 p of the calibrated per-pair test,
corrsign_lib.signed_logp_matrix, loaded by load_pairwise), v2 RFs from the datasets (01a).
Pairs: both neurons with a v2 RF (F) above the session's shuffle threshold and not an outlier (rf_sig_F,
rf_outlier_F; corrsign_lib.rf_ok 'sig'; not the r2 filter, whose mislocalized RFs add pairs at large |ΔRF|, see 06w),
unordered pairs counted once. Fractions at two-sided alpha = params['corr_thr'], per session (bins with
< params['min_counts'] pairs left out per session); markers are the means across sessions.
Fraction positive: exponential decay b + a exp(-|ΔRF| / lambda), weighted least squares on the session-mean profile
(weights = pairs per bin), 95% CI of lambda from bootstrapping sessions.
Fraction negative: Gaussian bump fit, bootstrap CI of the peak and a leave-one-session-out test free of peak-selection
bias (corrsign_lib.peak_stats): the peak from the other sessions, then this session's fraction at the peak (+-5 deg) vs
near (0-10 deg) and vs far (>= peak + 20 deg), paired t-tests across sessions. A peak counts as present only if both
differences are positive with p < 0.05.
(Until December 2026 this script fitted only the negative-fraction peak, for k = 0 and 1 and both RF filters.)
"""

#%% ###################################################
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.corrsign_lib import sign_profiles, peak_stats, exp_stats, plot_sign_panel
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

savedir     = pipeline_dir('07h_ana_corr_sign_peak_across', 'out')
resultdir   = pipeline_dir('07h_ana_corr_sign_peak_across', 'store')

AREAPAIRS   = ['V1-PM']
PROTOCOLS   = ['SP', 'GR']
K           = 1                         # FA factors removed per area
CORR_FIELD  = {'SP': 'trace_corr_FA', 'GR': 'noise_corr_FA'}     # k = 1
RF_FILTER   = 'sig'                     # v2 shuffle-significant, non-outlier RFs (as 06w)
redges      = np.arange(0, 60, 5)       # |ΔRF| bins (deg), 0-55: beyond ~55 deg the fractions are unreliable (few pairs), as 06w
rcent       = redges[:-1] + 2.5
NBOOT       = 1000
EXP_KW      = dict(lam0=15, lam_bounds=(1, 500))                 # deg
PEAK_KW     = dict(near=(0, 10), halfwidth=5, far_offset=20, sig_bounds=(4, 30))   # deg


#%% Profiles vs |ΔRF|, exponential fits (positive) and peaks (negative)
profiles, expfits, peaks, rows = {}, {}, {}, []
for protocol in PROTOCOLS:
    sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
    for ses in sessions:
        if hasattr(ses, 'calciumdata'):
            del ses.calciumdata
    sessions    = load_pairwise(sessions, protocol=protocol, corr_fields=[CORR_FIELD[protocol]], pair_fields=['distmat_xy'],
                                delta_pref=False)
    pr          = sign_profiles(sessions, [CORR_FIELD[protocol]], AREAPAIRS, redges, rf_filter=RF_FILTER)
    profiles[protocol] = pr
    for ia, ap in enumerate(AREAPAIRS):
        es      = exp_stats(rcent, pr['pos'][ia, 0], pr['count'][ia], nboot=NBOOT, **EXP_KW)
        ps      = peak_stats(rcent, pr['neg'][ia, 0], pr['count'][ia], nboot=NBOOT, **PEAK_KW)
        expfits[(protocol, ap)], peaks[(protocol, ap)] = es, ps
        g       = ps['group']
        rows.append(dict(protocol=protocol, areapair=ap, k=K, rf_filter=RF_FILTER, nses=ps['nses'],
                         median_pairs=np.median(pr['count'][ia].sum(axis=1)),
                         pos_lambda=es['group']['lam'], pos_lambda_ci_lo=es['lam_ci'][0], pos_lambda_ci_hi=es['lam_ci'][1],
                         pos_baseline=es['group']['b'], pos_amplitude=es['group']['a'],
                         neg_peak=g['mu'], neg_peak_ci_lo=ps['mu_ci'][0], neg_peak_ci_hi=ps['mu_ci'][2],
                         neg_width_sd=g['sig'], neg_baseline=g['b'], neg_amplitude=g['a'],
                         loo_peak_minus_near=ps['loo_peak_minus_near'][0], loo_p_near=ps['loo_peak_minus_near'][2],
                         loo_peak_minus_far=ps['loo_peak_minus_far'][0], loo_p_far=ps['loo_peak_minus_far'][2],
                         peak_exists=bool(ps['loo_peak_minus_near'][0] > 0 and ps['loo_peak_minus_near'][2] < 0.05
                                          and ps['loo_peak_minus_far'][0] > 0 and ps['loo_peak_minus_far'][2] < 0.05)))
    del sessions

table       = pd.DataFrame(rows)
table.to_csv(os.path.join(savedir, 'Frac_sign_drf_fits_across.csv'), index=False)
pd.set_option('display.width', 250)
print(table.round(4).to_string(index=False))
with open(os.path.join(resultdir, 'frac_sign_drf_across.pkl'), 'wb') as fh:
    pickle.dump(dict(profiles=profiles, expfits=expfits, peaks=peaks), fh)


#%% Or load the stored profiles and fits instead of recomputing (for the figures only)
with open(os.path.join(resultdir, 'frac_sign_drf_across.pkl'), 'rb') as fh:
    res = pickle.load(fh)
profiles, expfits, peaks = res['profiles'], res['expfits'], res['peaks']


#%% Figure (layout of 05b/06w): fraction positive (red, left axis, exponential fit) and fraction negative (blue, right
# axis, bump fit with the peak +- bootstrap CI) in one panel; columns = SP, GR
ap          = AREAPAIRS[0]
fig, axes   = plt.subplots(1, len(PROTOCOLS), figsize=panel_figsize(len(PROTOCOLS), 1))
for ip, protocol in enumerate(PROTOCOLS):
    es      = expfits[(protocol, ap)]
    plot_sign_panel(axes[ip], rcent, redges[-1], es, peaks[(protocol, ap)], xlabel=u'|ΔRF| (deg)', unit='deg',
                    title='%s %s (n=%d sessions)' % (protocol, ap, es['nses']))
fig.suptitle('%s, k=%d FA factor removed, RF %s, alpha=%g' % (ap, K, RF_FILTER, params['corr_thr']))
fig.tight_layout(w_pad=3)
my_savefig(fig, savedir, 'Drf_frac_sign_across')

# %%
