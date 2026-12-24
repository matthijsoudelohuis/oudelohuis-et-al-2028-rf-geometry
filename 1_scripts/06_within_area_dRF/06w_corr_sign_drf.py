# -*- coding: utf-8 -*-
"""
Fraction of significantly positive and negative pairwise correlations as a function of retinotopic distance |ΔRF|,
within area (V1-V1, PM-PM), for SP trace correlations and GR noise correlations with the first FA factor removed per
area (and condition) (k=1, Rosenbaum et al. 2017). Same layout as 05b (the ΔXY version), so the two can be compared
directly. Across areas (V1-PM): 07h. Replaces 06i/06j/06k (removed December 2026; the development and calibration of the per-pair test are in the
git history and in out/report_corr_sign_calibration.md).
Data: per-pair correlations and their significance (01b <corr>_logp: signed -log10 p of the calibrated per-pair test,
corrsign_lib.signed_logp_matrix, loaded by load_pairwise), v2 RFs from the datasets (01a), anatomical distance from 01b.
Pairs: both neurons with a v2 RF (F) above the session's shuffle threshold and not an outlier (rf_sig_F,
rf_outlier_F; corrsign_lib.rf_ok 'sig'), anatomical distance >= params['min_dist'], unordered pairs counted once. Not
the r2 filter (RF fit r2 > params['r2_thr']): with r2, mislocalized RFs put anatomically nearby pairs (15-100 um) at
|ΔRF| of 50-80 deg, impossible given the cortical magnification, and both fractions rise again beyond ~40 deg in V1
(06w run with r2, December 2026; also seen in the former 06j; r2 > 0.2 does not remove it). |ΔRF| is clipped at 55 deg:
beyond that the fractions are noisy (few pairs per session and bin), with any RF filter. Fractions at two-sided alpha = params['corr_thr'], per session (bins with < params['min_counts']
pairs left out per session); markers are the means across sessions.
Fraction positive: exponential decay b + a exp(-|ΔRF| / lambda), weighted least squares on the session-mean profile
(weights = pairs per bin), 95% CI of lambda from bootstrapping sessions.
Fraction negative: Gaussian bump fit, bootstrap CI of the peak and a leave-one-session-out test free of peak-selection
bias (corrsign_lib.peak_stats): the peak from the other sessions, then this session's fraction at the peak (+-5 deg) vs
near (0-10 deg) and vs far (>= peak + 20 deg), paired t-tests across sessions. The bump fit alone is not a test (on a
flat profile it still returns an interior peak with a narrow CI); a peak counts as present only if both p < 0.05.
Second figure: does |ΔRF| predict the correlation on top of anatomical distance (retinotopy makes them correlated, and
nearby pairs share neuropil)? |ΔRF| profiles of the mean correlation and the fractions within anatomical distance bands.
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
from rfgeometry.utils.corrsign_lib import (sign_profiles, peak_stats, exp_stats, plot_sign_panel, ses_profiles,
                                           CLR_POS, CLR_NEG)
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params


AREAPAIRS   = ['V1-V1', 'PM-PM']
PROTOCOLS   = ['SP', 'GR']
K           = 1                         # FA factors removed per area
CORR_FIELD  = {'SP': 'trace_corr_FA', 'GR': 'noise_corr_FA'}     # k = 1
CORRNAME    = {'SP': 'trace corr', 'GR': 'noise corr'}
RF_FILTER   = 'sig'                     # v2 shuffle-significant, non-outlier RFs (not r2, see the docstring)
NOISE_THR   = None                      # None: no noise_level filter (the default); 20: both neurons noise_level < 20
VARIANT     = '' if NOISE_THR is None else 'noise%g' % NOISE_THR                 # non-default -> out/<variant>/
savedir     = os.path.join(pipeline_dir('06w_corr_sign_drf', 'out'), VARIANT)
resultdir   = os.path.join(pipeline_dir('06w_corr_sign_drf', 'store'), VARIANT)
os.makedirs(resultdir, exist_ok=True)
os.makedirs(savedir, exist_ok=True)
redges      = np.arange(0, 60, 5)       # |ΔRF| bins (deg), 0-55: beyond ~55 deg the fractions are unreliable (few pairs)
rcent       = redges[:-1] + 2.5
XY_BANDS    = [(15, 100), (100, 200), (200, 350), (350, 700)]   # anatomical distance bands (um)
NBOOT       = 1000
EXP_KW      = dict(lam0=15, lam_bounds=(1, 500))                 # deg
PEAK_KW     = dict(near=(0, 10), halfwidth=5, far_offset=20, sig_bounds=(4, 30))   # deg


#%% Profiles vs |ΔRF| (all pairs and per anatomical distance band), exponential fits (positive), peaks (negative)
profiles, bandprofiles, expfits, peaks, rows = {}, {}, {}, {}, []
for protocol in PROTOCOLS:
    sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
    for ses in sessions:
        if hasattr(ses, 'calciumdata'):
            del ses.calciumdata
    sessions    = load_pairwise(sessions, protocol=protocol, corr_fields=[CORR_FIELD[protocol]], pair_fields=['distmat_xy'],
                                delta_pref=False)
    pr          = sign_profiles(sessions, [CORR_FIELD[protocol]], AREAPAIRS, redges, rf_filter=RF_FILTER,
                                noise_thr=NOISE_THR)
    profiles[protocol] = pr
    for band in XY_BANDS:
        bandprofiles[(protocol, band)] = sign_profiles(sessions, [CORR_FIELD[protocol]], AREAPAIRS, redges,
                                                       rf_filter=RF_FILTER, dxy_range=band, noise_thr=NOISE_THR)
    for ia, ap in enumerate(AREAPAIRS):
        es      = exp_stats(rcent, pr['pos'][ia, 0], pr['count'][ia], nboot=NBOOT, **EXP_KW)
        ps      = peak_stats(rcent, pr['neg'][ia, 0], pr['count'][ia], nboot=NBOOT, **PEAK_KW)
        expfits[(protocol, ap)], peaks[(protocol, ap)] = es, ps
        g       = ps['group']
        rows.append(dict(protocol=protocol, areapair=ap, k=K, rf_filter=RF_FILTER, noise_thr=NOISE_THR, nses=ps['nses'],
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
table.to_csv(os.path.join(savedir, 'Frac_sign_drf_fits.csv'), index=False)
pd.set_option('display.width', 250)
print(table.round(4).to_string(index=False))
with open(os.path.join(resultdir, 'frac_sign_drf.pkl'), 'wb') as fh:
    pickle.dump(dict(profiles=profiles, bandprofiles=bandprofiles, expfits=expfits, peaks=peaks), fh)


#%% Or load the stored profiles and fits instead of recomputing (for the figures only)
with open(os.path.join(resultdir, 'frac_sign_drf.pkl'), 'rb') as fh:
    res = pickle.load(fh)
profiles, bandprofiles, expfits, peaks = res['profiles'], res['bandprofiles'], res['expfits'], res['peaks']


#%% Figure per protocol (layout of 05b): fraction positive (red, left axis, exponential fit) and fraction negative
# (blue, right axis, bump fit with the peak +- bootstrap CI) in one panel; columns = V1-V1, PM-PM
for protocol in PROTOCOLS:
    fig, axes = plt.subplots(1, len(AREAPAIRS), figsize=panel_figsize(len(AREAPAIRS), 1))
    for ia, ap in enumerate(AREAPAIRS):
        es      = expfits[(protocol, ap)]
        plot_sign_panel(axes[ia], rcent, redges[-1], es, peaks[(protocol, ap)], xlabel=u'|ΔRF| (deg)', unit='deg',
                        title='%s (n=%d sessions)' % (ap, es['nses']))
    fig.suptitle('%s, k=%d FA factor removed, RF %s %s, alpha=%g' % (protocol, K, RF_FILTER, VARIANT, params['corr_thr']))
    fig.tight_layout(w_pad=3)
    my_savefig(fig, savedir, 'Drf_frac_sign_%s' % protocol)


#%% |ΔRF| profiles within anatomical distance bands: rows = mean correlation, fraction positive, fraction negative;
# columns = V1-V1, PM-PM; mean +- SEM across sessions
bclrs       = plt.cm.viridis(np.linspace(0, 0.85, len(XY_BANDS)))
stats_rows  = [('mean', 'k'), ('pos', CLR_POS), ('neg', CLR_NEG)]
for protocol in PROTOCOLS:
    fig, axes = plt.subplots(len(stats_rows), len(AREAPAIRS), figsize=panel_figsize(len(AREAPAIRS), len(stats_rows)),
                             sharex=True)
    for ia, ap in enumerate(AREAPAIRS):
        for irow, (stat, _) in enumerate(stats_rows):
            ax  = axes[irow, ia]
            for ib, band in enumerate(XY_BANDS):
                bp  = bandprofiles[(protocol, band)]
                shaded_error(rcent, ses_profiles(bp[stat][ia, 0], bp['count'][ia]), error='sem', ax=ax,
                             color=bclrs[ib], alpha=0.15, label=u'%d-%d µm' % band)
            if stat == 'mean':
                ax.axhline(0, color='grey', linestyle=':')
        axes[0, ia].set_title(ap)
        axes[-1, ia].set_xlabel(u'|ΔRF| (deg)')
    for irow, (lab, clr) in enumerate(zip(['Mean %s' % CORRNAME[protocol], 'Fraction sig. positive',
                                           'Fraction sig. negative'], [s[1] for s in stats_rows])):
        axes[irow, 0].set_ylabel(lab, color=clr)
    axes[0, 0].legend(frameon=False, fontsize=5, title='anatomical distance')
    fig.suptitle('%s, k=%d, RF %s, alpha=%g: |ΔRF| profiles within anatomical distance bands'
                 % (protocol, K, RF_FILTER, params['corr_thr']))
    fig.tight_layout()
    my_savefig(fig, savedir, 'DeltaRF_by_distance_band_%s' % protocol)

# %%
