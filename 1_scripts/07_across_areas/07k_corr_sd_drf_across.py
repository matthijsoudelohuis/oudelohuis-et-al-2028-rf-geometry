# -*- coding: utf-8 -*-
"""
Spread (SD) of the pairwise correlations as a function of retinotopic distance |ΔRF|, across areas (V1-PM), for SP
trace correlations and GR noise correlations, without (k = 0) and with (k = 1) the first FA factor removed per area
(and direction). The across-area version of 06z (within area, V1-V1 and PM-PM), same layout and measures; V1-PM pairs
have no anatomical distance. Brainstorm item 6b (2026-12-26).
Why: a mean that decays with |ΔRF| can hide changes in the width of the distribution. If cells differ in the sign of
their surround coupling (push-pull: center +, surround -; pull-push: center -, surround +), these cancel in the mean
but widen the distribution at surround distances, so the excess variance would rise there. The per-cell two-kernel
fits of 09e could not resolve this (signal-to-noise per cell too low); the spread is a population-level readout.
Measures per session and |ΔRF| bin (corrsign_lib.sd_profiles): mean and SD of the correlations, SD of a circular-shift
null (every neuron's series shifted by an independent random offset >= T / 10 samples, N_SHIFT surrogates; same data
matrices as the 01b significance test: binned traces (SP), trial residuals per direction (GR)), and the excess variance
SD^2 - null SD^2 = the variance of the true correlations across pairs beyond sampling noise (additive, so comparable
across bins; the null SD can differ between bins through which cells populate them, e.g. autocorrelation in SP).
Correlations computed from the same matrices match the stored 01b correlations (r = 1.0000; for GR the residuals pooled
over directions, the trial-weighted version of 01b's per-direction average). Next to them the mean and the fractions of
significantly positive / negative pairs from the stored correlations and their 01b test (sign_profiles, as 06w).
Pairs: both neurons with a v2 shuffle-significant, non-outlier RF (rf_ok 'sig'), unordered pairs counted once, |ΔRF| 0-55 deg in 5 deg bins (as 06w); bins with < params['min_counts']
pairs left out per session; mean +- SEM across sessions.
Statistics (corrsign_lib.sd_stats): excess variance center (params['deltarf_center']) vs surround
(params['deltarf_surround']) per session (paired t-test), and the peak test of 06w on the excess-variance profile (bump
fit, leave-one-session-out peak vs near and vs far; a ring = a peak with both p < 0.05).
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
from rfgeometry.utils.corrsign_lib import sd_profiles, sign_profiles, plot_sd_figure, sd_stats
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

savedir     = pipeline_dir('07k_corr_sd_drf_across', 'out')
resultdir   = pipeline_dir('07k_corr_sd_drf_across', 'store')

AREAPAIRS   = ['V1-PM']
PROTOCOLS   = ['SP', 'GR']
KS          = [0, 1]                    # FA factors removed per area
CORR_FIELDS = {'SP': ['trace_corr', 'trace_corr_FA'], 'GR': ['noise_corr', 'noise_corr_FA']}   # stored, k = 0, 1
CORRNAME    = {'SP': 'trace corr', 'GR': 'noise corr'}
RF_FILTER   = 'sig'
N_SHIFT     = 3                         # circular-shift surrogates per session and k
redges      = np.arange(0, 60, 5)       # |ΔRF| bins (deg), as 06w / 07h
rcent       = redges[:-1] + 2.5
PEAK_KW     = dict(near=(0, 10), halfwidth=5, far_offset=20, sig_bounds=(4, 30))   # deg, as 06w / 07h


#%% SD profiles (circular-shift null) and sign profiles (stored 01b test) per protocol
sdprof, sgprof = {}, {}
for protocol in PROTOCOLS:
    sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
    sessions    = load_pairwise(sessions, protocol=protocol, corr_fields=CORR_FIELDS[protocol], pair_fields=['distmat_xy'],
                                delta_pref=False)
    sdprof[protocol] = sd_profiles(sessions, protocol, AREAPAIRS, redges, ks=KS, nshift=N_SHIFT, rf_filter=RF_FILTER)
    sgprof[protocol] = sign_profiles(sessions, CORR_FIELDS[protocol], AREAPAIRS, redges, rf_filter=RF_FILTER)
    del sessions
with open(os.path.join(resultdir, 'corr_sd_drf_across.pkl'), 'wb') as fh:
    pickle.dump(dict(sdprof=sdprof, sgprof=sgprof, redges=redges, ks=KS, areapairs=AREAPAIRS), fh)


#%% Or load the stored profiles
with open(os.path.join(resultdir, 'corr_sd_drf_across.pkl'), 'rb') as fh:
    res = pickle.load(fh)
sdprof, sgprof = res['sdprof'], res['sgprof']


#%% Statistics: excess variance center vs surround, peak test
tables      = []
for protocol in PROTOCOLS:
    t       = sd_stats(rcent, sdprof[protocol], AREAPAIRS, KS, **PEAK_KW)
    t.insert(0, 'protocol', protocol)
    tables.append(t)
table       = pd.concat(tables, ignore_index=True)
table.to_csv(os.path.join(savedir, 'Corr_sd_drf_across_stats.csv'), index=False)
pd.set_option('display.width', 250)
print(table.round(6).to_string(index=False))


#%% Figure per protocol: mean, SD (observed vs null), excess variance, fractions positive / negative vs |ΔRF|
for protocol in PROTOCOLS:
    fig     = plot_sd_figure(rcent, sdprof[protocol], sgprof[protocol], AREAPAIRS, KS, CORRNAME[protocol])
    fig.suptitle('%s: spread of the correlations vs |ΔRF| (RF %s, %d circular shifts)' % (protocol, RF_FILTER, N_SHIFT))
    my_savefig(fig, savedir, 'Corr_sd_drf_across_%s' % protocol)
