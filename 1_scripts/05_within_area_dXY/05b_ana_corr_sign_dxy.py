# -*- coding: utf-8 -*-
"""
Fraction of significantly positive and negative pairwise correlations as a function of anatomical distance (ΔXY,
lateral distance in the imaging plane, um), within area (V1-V1, PM-PM), for SP trace correlations and GR noise
correlations with the first FA factor removed per area (k=1, Rosenbaum et al. 2016). All neurons (ΔXY needs no RF).
The ΔXY counterpart of the |ΔRF| profiles of 06w (same layout).
Data: per-pair correlations and their significance (01b <corr>_logp: stratified circular-shift null, loaded by
load_pairwise);
anatomical distance from 01b. Fractions at two-sided alpha = params['corr_thr'], per session (unordered pairs, ΔXY >= params['min_dist'],
bins with < params['min_counts'] pairs left out per session); markers are the means across sessions.
Fraction positive: exponential decay b + a exp(-ΔXY / lambda), weighted least squares on the session-mean profile
(weights = pairs per bin), 95% CI of lambda from bootstrapping sessions.
Fraction negative: Gaussian bump fit, bootstrap CI of the peak and leave-one-session-out test as in 06w
(corrsign_lib.peak_stats), with distance windows scaled to um: near 0-50 um, peak +- 25 um, far >= peak + 100 um.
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

savedir     = pipeline_dir('05b_ana_corr_sign_dxy', 'out')
resultdir   = pipeline_dir('05b_ana_corr_sign_dxy', 'store')

AREAPAIRS   = ['V1-V1', 'PM-PM']
PROTOCOLS   = ['SP', 'GR']
K           = 1                         # FA factors removed per area
CORR_FIELD  = {'SP': 'trace_corr_FA', 'GR': 'noise_corr_FA'}     # k = 1
xyedges     = np.arange(0, 625, 25)     # anatomical distance bins (um); the first bin holds 15-25 um (min_dist)
xycent      = xyedges[:-1] + 12.5
NBOOT       = 1000
PEAK_KW     = dict(near=(0, 50), halfwidth=25, far_offset=100, sig_bounds=(25, 250))   # um


#%% Profiles vs anatomical distance, exponential fits (positive) and peak statistics (negative)
profiles, expfits, peaks, rows = {}, {}, {}, []
for protocol in PROTOCOLS:
    sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
    for ses in sessions:
        if hasattr(ses, 'calciumdata'):
            del ses.calciumdata
    sessions    = load_pairwise(sessions, protocol=protocol, corr_fields=[CORR_FIELD[protocol]], pair_fields=['distmat_xy'],
                                delta_pref=False)
    pr          = sign_profiles(sessions, [CORR_FIELD[protocol]], AREAPAIRS, xyedges, rf_filter=None,
                                xvar='dxy')
    profiles[protocol] = pr
    for ia, ap in enumerate(AREAPAIRS):
        es      = exp_stats(xycent, pr['pos'][ia, 0], pr['count'][ia], nboot=NBOOT)
        ps      = peak_stats(xycent, pr['neg'][ia, 0], pr['count'][ia], nboot=NBOOT, **PEAK_KW)
        expfits[(protocol, ap)], peaks[(protocol, ap)] = es, ps
        g       = ps['group']
        rows.append(dict(protocol=protocol, areapair=ap, k=K, nses=ps['nses'],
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
table.to_csv(os.path.join(savedir, 'Frac_sign_dxy_fits.csv'), index=False)
pd.set_option('display.width', 250)
print(table.round(4).to_string(index=False))
with open(os.path.join(resultdir, 'frac_sign_dxy.pkl'), 'wb') as fh:
    pickle.dump(dict(profiles=profiles, expfits=expfits, peaks=peaks), fh)


#%% Or load the stored profiles and fits instead of recomputing (for the figure only)
with open(os.path.join(resultdir, 'frac_sign_dxy.pkl'), 'rb') as fh:
    res = pickle.load(fh)
profiles, expfits, peaks = res['profiles'], res['expfits'], res['peaks']


#%% Figure per protocol: fraction positive (red, left axis, exponential fit) and fraction negative (blue, right axis,
# bump fit with the peak +- bootstrap CI) in one panel; columns = V1-V1, PM-PM
for protocol in PROTOCOLS:
    fig, axes = plt.subplots(1, len(AREAPAIRS), figsize=panel_figsize(len(AREAPAIRS), 1))
    for ia, ap in enumerate(AREAPAIRS):
        es      = expfits[(protocol, ap)]
        plot_sign_panel(axes[ia], xycent, xyedges[-1], es, peaks[(protocol, ap)], xlabel=u'ΔXY (µm)', unit=u'µm',
                        title='%s (n=%d sessions)' % (ap, es['nses']))
    fig.suptitle('%s, k=%d FA factor removed, all neurons, alpha=%g' % (protocol, K, params['corr_thr']))
    fig.tight_layout(w_pad=3)
    my_savefig(fig, savedir, 'Dxy_frac_sign_%s' % protocol)

# %%
