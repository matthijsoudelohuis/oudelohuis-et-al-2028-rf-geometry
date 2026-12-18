# -*- coding: utf-8 -*-
"""
Exploratory: alternative constructions of the rotated delta RF maps across areas (V1-PM and PM-V1, directed: the
source is rotated). The standard map (06b/06c) is the session-mean correlation per rotated delta RF bin; its structure can come from uneven delta RF
sampling (RF coverage per session, preference distribution, analysis_plan sections 5-6 and key check 2). Here each map
is the difference of two maps built on comparable delta RF sampling, per session, then averaged over sessions:
(1) tuned vs untuned: pairs of two neurons above vs at or below the median tuning_var (per session and area), both
    rotated by their own preferred direction. Untuned neurons have a noisy preferred direction, so their map carries
    the delta RF sampling and isotropic structure but little tuning-related geometry.
(2) observed vs a preferred direction shuffle within area (rfgeometry.utils.geom_lib.pref_shuffle_maps):
    'target': source keeps its preference (identical rotated delta RFs), target preference permuted: delta ori
              destroyed. obs - null per delta ori = the delta ori-specific part of the geometry.
    'all':    preferences permuted across neurons (null (b) of the plan): unrotated delta RFs kept, the relation of a
              neuron's tuning to its RF position destroyed. obs - null = geometry beyond what RF sampling and the
              preference distribution produce after rotation.
Both validated on planted structure (co-tuned collinear, tuned-only collinear, raw-coordinate anisotropy) and the
observed maps and sector CSI are identical to bin_corr_deltarf_ses / collinear_selectivity_index.
CSI = surround sector CSI (collinear - perpendicular, params['geom_surround']); the tuned vs untuned comparison also
gives the harmonic CSI (4/pi A2, matched |delta RF|, geom_lib). Within area: 05h (GR), 05i (SP). In the 'all' shuffle preferences
are permuted within each area, so a systematic offset between the V1 and PM RF populations stays in the null
(analysis_plan key check 2).
"""

#%% ###################################################
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.loaddata.session_info import report_sessions
from rfgeometry.utils.plot_lib import *
from rfgeometry.utils.geom_lib import (tuning_split_maps, pref_shuffle_maps, plot_map_difference, plot_csi_difference,
                                       mean_sem_t, group_label)
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir     = pipeline_dir('06f_map_construction_across', 'out')
resultdir   = pipeline_dir('06f_map_construction_across', 'store')

#%% Protocol: GR (noise correlations) or SP (trace correlations, tuning from the same-day GR or GN session)
protocol    = 'GR'
corr_type   = {'GR': params['corr_type'], 'SP': params['corr_type_SP']}[protocol]   # per protocol, from params

sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
sessions            = load_pairwise(sessions, protocol=protocol, corr_fields=[corr_type],
                                    pair_fields=['delta_pref', 'distmat_xy'])
report_sessions(sessions)

#%% Pair selection and delta ori groups
areapairs   = ['V1-PM', 'PM-V1']
deltaoris   = np.unique(np.concatenate([s.delta_pref[np.isfinite(s.delta_pref)] for s in sessions]))
groups      = [None] + list(deltaoris)                 # None = all pairs
glabels     = [group_label(g) for g in groups]
pairkwargs  = dict(corr_type=corr_type, rf_type=params['rf_type'], r2_thr=params['r2_thr'])
nshuf       = 100
tag         = '%s_%s' % (corr_type, protocol)


#%% ##############################################################################################################
# (1) Tuned vs untuned neurons (median split of tuning_var per session and area; no other tuning filter)
# ##############################################################################################################
res_t       = tuning_split_maps(sessions, areapairs, groups, split_field='tuning_var', split_perc=50, **pairkwargs)
with open(os.path.join(resultdir, 'tuning_split_%s.pkl' % tag), 'wb') as f:
    pickle.dump(res_t, f)

#%% Maps: tuned, untuned, tuned - untuned (session mean of per-session differences) and its t across sessions
for iap, areapair in enumerate(areapairs):
    fig = plot_map_difference([res_t['tuned']['map'][..., iap], res_t['untuned']['map'][..., iap]],
                              [res_t['tuned']['cnt'][..., iap], res_t['untuned']['cnt'][..., iap]],
                              res_t['bincenters'], groups, ['tuned', 'untuned'],
                              title='%s %s: tuned vs untuned (median tuning_var)' % (areapair, protocol))
    my_savefig(fig, savedir, 'TunedUntuned_maps_%s_%s' % (areapair, tag))

#%% Delta RF sampling: fraction of pairs per bin, tuned vs untuned (does the rotated delta RF coverage differ?)
for iap, areapair in enumerate(areapairs):
    dens    = [res_t[c]['cnt'][..., iap] / np.sum(res_t[c]['cnt'][..., iap], axis=(2, 3), keepdims=True)
               for c in ('tuned', 'untuned')]
    fig = plot_map_difference(dens, [res_t[c]['cnt'][..., iap] for c in ('tuned', 'untuned')], res_t['bincenters'],
                              groups, ['tuned', 'untuned'], gaussian_sigma=0,
                              title='%s %s: fraction of pairs per bin' % (areapair, protocol))
    my_savefig(fig, savedir, 'TunedUntuned_density_%s_%s' % (areapair, tag))

#%% Surround CSI, sector and harmonic (matched |delta RF|): tuned vs untuned per delta ori group, paired across sessions
stats_t = []
for key, lab in (('csi', 'sector'), ('hcsi', 'harmonic')):
    fig, df = plot_csi_difference(res_t['tuned'][key], res_t['untuned'][key], groups, areapairs, ['tuned', 'untuned'],
                                  ylabel='Surround CSI, %s (corr)' % lab)
    fig.suptitle('%s: tuned vs untuned' % protocol)
    my_savefig(fig, savedir, 'TunedUntuned_CSI_%s_%s' % (lab, tag))
    stats_t.append(df.assign(measure=lab))
stats_t = pd.concat(stats_t)
stats_t.to_csv(os.path.join(savedir, 'TunedUntuned_CSI_stats_%s.csv' % tag), index=False)
print(stats_t.round(4).to_string())


#%% ##############################################################################################################
# (2) Observed vs preferred direction shuffles ('target': delta ori destroyed at identical rotated delta RFs; 'all':
# preference-RF position relation destroyed). Tuning filter params['tuned_thr'] as in the geometry scripts.
# ##############################################################################################################
res_s       = pref_shuffle_maps(sessions, areapairs, groups, nshuf=nshuf, tuned_thr=params['tuned_thr'], **pairkwargs)
with open(os.path.join(resultdir, 'pref_shuffle_%s.pkl' % tag), 'wb') as f:
    pickle.dump(res_s, f)

#%% Maps: observed, shuffle null, observed - null and its t across sessions, per mode and area pair
for mode in res_s['modes']:
    for iap, areapair in enumerate(areapairs):
        fig = plot_map_difference([res_s['obs']['map'][..., iap], res_s[mode]['map'][..., iap]],
                                  [res_s['obs']['cnt'][..., iap], res_s[mode]['cnt'][..., iap]],
                                  res_s['bincenters'], groups, ['observed', 'null'],
                                  title='%s %s: observed vs %s-shuffle null (%d shuffles)' % (areapair, protocol, mode, nshuf))
        my_savefig(fig, savedir, 'PrefShuffle_%s_maps_%s_%s' % (mode, areapair, tag))

#%% Surround CSI: observed vs mean null per session (paired across sessions), and per-session permutation p
stats_s = []
for mode in res_s['modes']:
    null_csi    = res_s[mode]['csi']                                # (nshuf, groups, sessions, areapairs)
    null_mean   = np.nanmean(null_csi, axis=0)
    fig, df     = plot_csi_difference(res_s['obs']['csi'], null_mean, groups, areapairs, ['observed', '%s null' % mode])
    fig.suptitle('%s: observed vs %s-shuffle null' % (protocol, mode))
    my_savefig(fig, savedir, 'PrefShuffle_%s_CSI_%s' % (mode, tag))
    # per session: z relative to the null distribution and two-sided permutation p; count significant sessions
    with np.errstate(invalid='ignore', divide='ignore'):
        z       = (res_s['obs']['csi'] - null_mean) / np.nanstd(null_csi, axis=0)
        pses    = (1 + np.sum(np.abs(null_csi - null_mean) >= np.abs(res_s['obs']['csi'] - null_mean), axis=0)) / (1 + nshuf)
    pses[~np.isfinite(z)] = np.nan
    df['z_mean']        = [np.nanmean(z[ig, :, iap]) for iap in range(len(areapairs)) for ig in range(len(groups))]
    df['nses_p05_pos']  = [np.sum((pses[ig, :, iap] < 0.05) & (z[ig, :, iap] > 0)) for iap in range(len(areapairs)) for ig in range(len(groups))]
    df['nses_p05_neg']  = [np.sum((pses[ig, :, iap] < 0.05) & (z[ig, :, iap] < 0)) for iap in range(len(areapairs)) for ig in range(len(groups))]
    stats_s.append(df.assign(mode=mode))
stats_s = pd.concat(stats_s)
stats_s.to_csv(os.path.join(savedir, 'PrefShuffle_CSI_stats_%s.csv' % tag), index=False)
print(stats_s.round(4).to_string())
