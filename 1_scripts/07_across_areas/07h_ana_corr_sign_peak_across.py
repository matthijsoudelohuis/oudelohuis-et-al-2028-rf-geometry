# -*- coding: utf-8 -*-
"""
Peak of the fraction of significantly negative pairs as a function of |delta RF|, across areas (V1-PM; undirected:
|delta RF| does not depend on the order), for SP trace correlations and GR noise correlations, with 0 and 1 FA
factors removed per area. Is there an intermediate |delta RF| at which negative correlations are most frequent
(surround), and where is it? The same within area
(V1-V1, PM-PM): 06k_ana_corr_sign_peak.
Data: per-pair correlations and their significance (01b <corr>_logp: stratified circular-shift null, calibrated in
06i/06j, loaded by load_pairwise); RFs from
the datasets (01a), anatomical distance from 01b. Fractions at two-sided alpha = params['corr_thr'], per session (unordered pairs, bins with
< params['min_counts'] pairs left out per session).
Peak (rfgeometry.utils.corrsign_lib.peak_stats): Gaussian bump on a constant baseline fitted (weighted least squares)
to the session-mean profile; 95% CI of the peak |delta RF| from 1000 bootstraps over sessions and the fraction of
bootstraps whose peak lies inside the range (a rise and a fall); per-session bump fits; and a leave-one-session-out
test free of peak-selection bias: the peak from the other sessions, then this session's negative fraction at the
peak (+-5 deg) vs near (0-10 deg) and vs far (>= peak + 20 deg), paired t-tests across sessions. A peak counts as
present (peak_exists) only if both differences are positive with p < 0.05: the bump fit and its bootstrap CI alone
are not a test (on a flat synthetic profile the fit still returns an interior peak with a narrow CI).
RF_FILTERS: 'sig' (v2 shuffle-significant, non-outlier RFs; few PM neurons) and 'r2' (fit r2 > params['r2_thr']; more
pairs, but mislocalized RFs add pairs at large |delta RF|, see 06j).
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.corrsign_lib import sign_profiles, peak_stats, plot_peak_panel
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

savedir     = pipeline_dir('07h_ana_corr_sign_peak_across', 'out')

AREAPAIRS   = ['V1-PM']
PROTOCOLS   = ['SP', 'GR']
RF_FILTERS  = ['sig', 'r2']
KS          = [0, 1]                    # FA factors removed per area (k=3 only in 06i/06j)
CORR_FIELDS = {'SP': ['trace_corr', 'trace_corr_FA'], 'GR': ['noise_corr', 'noise_corr_FA']}   # per k
redges      = np.arange(0, 85, 5)       # |delta RF| bins (deg), up to 80 for the larger PM RFs
rcent       = redges[:-1] + 2.5
NBOOT       = 1000


#%% Profiles and peak statistics per protocol and RF filter
profiles, peaks, rows = {}, {}, []
for protocol in PROTOCOLS:
    sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
    for ses in sessions:
        if hasattr(ses, 'calciumdata'):
            del ses.calciumdata
    sessions    = load_pairwise(sessions, protocol=protocol, corr_fields=CORR_FIELDS[protocol], pair_fields=['distmat_xy'],
                                delta_pref=False)
    for rf_filter in RF_FILTERS:
        pr      = sign_profiles(sessions, CORR_FIELDS[protocol], AREAPAIRS, redges, rf_filter=rf_filter)
        profiles[(protocol, rf_filter)] = pr
        for ia, ap in enumerate(AREAPAIRS):
            for ik, k in enumerate(KS):
                ps      = peak_stats(rcent, pr['neg'][ia, ik], pr['count'][ia], nboot=NBOOT)
                peaks[(protocol, rf_filter, ap, k)] = ps
                g       = ps['group']
                rows.append(dict(protocol=protocol, rf_filter=rf_filter, areapair=ap, k=k, nses=ps['nses'],
                                 median_pairs=np.median(pr['count'][ia].sum(axis=1)),
                                 peak=g['mu'], peak_ci_lo=ps['mu_ci'][0], peak_ci_hi=ps['mu_ci'][2],
                                 width_sd=g['sig'], baseline=g['b'], amplitude=g['a'],
                                 amp_ci_lo=ps['amp_ci'][0], amp_ci_hi=ps['amp_ci'][2],
                                 frac_boot_interior=ps['frac_interior'],
                                 ses_peak_median=np.nanmedian(ps['per_session_mu']),
                                 ses_peak_iqr_lo=np.nanpercentile(ps['per_session_mu'], 25),
                                 ses_peak_iqr_hi=np.nanpercentile(ps['per_session_mu'], 75),
                                 ses_n_interior=int(np.sum(ps['per_session_interior'])),
                                 loo_peak_minus_near=ps['loo_peak_minus_near'][0],
                                 loo_peak_minus_near_sem=ps['loo_peak_minus_near'][1],
                                 loo_p_near=ps['loo_peak_minus_near'][2],
                                 loo_peak_minus_far=ps['loo_peak_minus_far'][0],
                                 loo_peak_minus_far_sem=ps['loo_peak_minus_far'][1],
                                 loo_p_far=ps['loo_peak_minus_far'][2], loo_n_far=ps['loo_peak_minus_far'][3],
                                 peak_exists=bool(ps['loo_peak_minus_near'][0] > 0 and ps['loo_peak_minus_near'][2] < 0.05
                                                  and ps['loo_peak_minus_far'][0] > 0 and ps['loo_peak_minus_far'][2] < 0.05)))
    del sessions

table       = pd.DataFrame(rows)
table.to_csv(os.path.join(savedir, 'Peak_fracneg_across.csv'), index=False)
pd.set_option('display.width', 250)
print(table[['protocol', 'rf_filter', 'areapair', 'k', 'nses', 'median_pairs', 'peak', 'peak_ci_lo', 'peak_ci_hi',
             'frac_boot_interior', 'ses_peak_median', 'ses_n_interior', 'loo_peak_minus_near', 'loo_p_near',
             'loo_peak_minus_far', 'loo_p_far', 'peak_exists']].round(4).to_string(index=False))


#%% Profiles with the bump fit and the peak CI: rows = area pairs, columns = FA factors removed
clrs_ap     = get_clr_area_pairs(AREAPAIRS)
clrs_ap     = [clrs_ap] if len(AREAPAIRS) == 1 else clrs_ap     # a single area pair gives one color
for protocol in PROTOCOLS:
    for rf_filter in RF_FILTERS:
        fig, axes = plt.subplots(len(AREAPAIRS), len(KS), figsize=panel_figsize(len(KS), len(AREAPAIRS)), squeeze=False)
        for ia, ap in enumerate(AREAPAIRS):
            for ik, k in enumerate(KS):
                plot_peak_panel(axes[ia, ik], rcent, peaks[(protocol, rf_filter, ap, k)], clrs_ap[ia],
                                title='%s, k=%d' % (ap, k))
        fig.suptitle('%s, RF filter %s, alpha=%g: fraction sig. negative (n=%d sessions)'
                     % (protocol, rf_filter, params['corr_thr'], peaks[(protocol, rf_filter, AREAPAIRS[0], 0)]['nses']))
        fig.tight_layout()
        my_savefig(fig, savedir, 'Peak_fracneg_%s_rf%s' % (protocol, rf_filter))


#%% Summary: peak |delta RF| (group fit, bootstrap 95% CI) and per-session peaks, per area pair and k
fig, axes   = plt.subplots(1, len(PROTOCOLS) * len(RF_FILTERS),
                           figsize=panel_figsize(len(PROTOCOLS) * len(RF_FILTERS), 1), sharey=True)
for ip, (protocol, rf_filter) in enumerate([(p, f) for p in PROTOCOLS for f in RF_FILTERS]):
    ax  = axes[ip]
    for ia, ap in enumerate(AREAPAIRS):
        for ik, k in enumerate(KS):
            ps  = peaks[(protocol, rf_filter, ap, k)]
            x   = ik + (ia - (len(AREAPAIRS) - 1) / 2) * 0.3
            lo, _, hi = ps['mu_ci']
            ax.errorbar(x, ps['group']['mu'], yerr=[[ps['group']['mu'] - lo], [hi - ps['group']['mu']]], fmt='o',
                        color=clrs_ap[ia], markersize=3, label=ap if ik == 0 else None)
            mu  = ps['per_session_mu'][ps['per_session_interior']]
            ax.scatter(np.full(len(mu), x + 0.08), mu, s=2, color=clrs_ap[ia], alpha=0.4)
    ax.set_xticks(range(len(KS)))
    ax.set_xticklabels(['k=%d' % k for k in KS])
    ax.set_title('%s, RF %s' % (protocol, rf_filter))
    ax.set_xlabel('FA factors removed')
axes[0].set_ylabel(u'Peak |ΔRF| of fraction negative (deg)')
axes[0].legend(frameon=False)
fig.tight_layout()
my_savefig(fig, savedir, 'Peak_fracneg_summary_across')

# %%
