# -*- coding: utf-8 -*-
"""
Exploratory: alternative constructions of the rotated delta RF maps across areas (V1-PM and PM-V1, directed: the
source is rotated). The standard map (06b/06c) is the session-mean correlation per rotated delta RF bin; its structure
can come from uneven delta RF sampling (RF coverage per session, preference distribution, analysis_plan sections 5-6
and key check 2). Here each map is the difference of two maps built on comparable delta RF sampling, per session, then
averaged over sessions:
(1) tuned vs untuned: pairs of two neurons above vs at or below the median tuning_var (per session and area), both
    rotated by their own preferred direction. Untuned neurons have a noisy preferred direction, so their map carries
    the delta RF sampling and isotropic structure but little tuning-related geometry.
(2) observed vs a preferred direction shuffle within area (rfgeometry.utils.geom_lib.pref_shuffle_maps):
    'target': source keeps its preference (identical rotated delta RFs), target preference permuted: delta ori
              destroyed. obs - null per category = the delta ori-specific part of the geometry.
    'all':    preferences permuted across neurons (null (b) of the plan): unrotated delta RFs kept, the relation of a
              neuron's tuning to its RF position destroyed. Preferences are permuted within each area, so a systematic
              offset between the V1 and PM RF populations stays in the null (analysis_plan key check 2).
Delta ori categories: iso-tuned (delta ori 0-22.5) and ortho-tuned (67.5-90). Surround CSI (collinear -
perpendicular, params['geom_surround']): sector CSI, and for tuned vs untuned also the harmonic CSI (4/pi A2 at
matched |delta RF|, geom_lib); tested against 0, iso vs ortho and between the two classes (tuned vs untuned, observed
vs null; t-tests across sessions, corrected per family with params['multcomp_method']). Validated on planted structure;
the pair-level maps and sector CSI are identical to bin_corr_deltarf_ses / collinear_selectivity_index.
Within area (tuned vs untuned only): 05h (GR), 05i (SP).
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
from rfgeometry.utils.geom_lib import (tuning_split_maps, pref_shuffle_maps, plot_map_difference, csi_iso_ortho_tests,
                                       plot_csi_iso_ortho)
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

#%% Pair selection and delta ori categories
areapairs   = ['V1-PM', 'PM-V1']
cats        = ['iso-tuned', 'ortho-tuned']
groups      = [[0, 22.5], [67.5, 90]]                   # delta ori ranges (inclusive) of cats; GN-tuned SP sessions
                                                        # (0, 60 deg) only enter iso-tuned (delta ori 0)
classes     = ['tuned', 'untuned']
pairkwargs  = dict(corr_type=corr_type, rf_type=params['rf_type'], r2_thr=params['r2_thr'])
nshuf       = 100
tag         = '%s_%s' % (corr_type, protocol)
recompute   = False      # False: load the results stored by an earlier run (store/) if they have the same groups


def load_or_compute(fname, compute):
    """Stored result if it exists, recompute is False and it has the same delta ori groups; else compute and store."""
    if not recompute and os.path.exists(fname):
        with open(fname, 'rb') as f:
            res = pickle.load(f)
        if [g if g is None or np.isscalar(g) else list(g) for g in res['groups']] == groups:
            print('Loaded %s (set recompute = True to recompute)' % fname)
            return res
        print('Stored results in %s have other delta ori groups: recomputing' % fname)
    res = compute()
    with open(fname, 'wb') as f:
        pickle.dump(res, f)
    return res


#%% ##############################################################################################################
# (1) Tuned vs untuned neurons (median split of tuning_var per session and area; no other tuning filter)
# ##############################################################################################################
res_t       = load_or_compute(os.path.join(resultdir, 'tuning_split_%s.pkl' % tag),
                              lambda: tuning_split_maps(sessions, areapairs, groups, split_field='tuning_var',
                                                        split_perc=50, **pairkwargs))

#%% Maps per category: tuned, untuned and tuned - untuned (session mean of the per-session differences), each map on
# its own color scale
for iap, areapair in enumerate(areapairs):
    fig = plot_map_difference([res_t['tuned']['map'][..., iap], res_t['untuned']['map'][..., iap]],
                              [res_t['tuned']['cnt'][..., iap], res_t['untuned']['cnt'][..., iap]],
                              res_t['bincenters'], groups, classes,
                              title='%s %s: tuned vs untuned (median tuning_var)' % (areapair, protocol))
    my_savefig(fig, savedir, 'TunedUntuned_maps_%s_%s' % (areapair, tag))

#%% Delta RF sampling: fraction of pairs per bin, tuned vs untuned (does the rotated delta RF coverage differ?)
for iap, areapair in enumerate(areapairs):
    dens    = [res_t[c]['cnt'][..., iap] / np.sum(res_t[c]['cnt'][..., iap], axis=(2, 3), keepdims=True)
               for c in classes]
    fig = plot_map_difference(dens, [res_t[c]['cnt'][..., iap] for c in classes], res_t['bincenters'],
                              groups, classes, gaussian_sigma=0,
                              title='%s %s: fraction of pairs per bin' % (areapair, protocol))
    my_savefig(fig, savedir, 'TunedUntuned_density_%s_%s' % (areapair, tag))

#%% Surround CSI, sector and harmonic (matched |delta RF|), iso- vs ortho-tuned pairs of tuned and untuned neurons:
# x < 0 perpendicular, x > 0 collinear enhanced; tests vs 0, iso vs ortho, tuned vs untuned
stats_t = []
for key, lab in (('csi', 'sector'), ('hcsi', 'harmonic')):
    csi     = {cl: res_t[cl][key] for cl in classes}
    tests   = csi_iso_ortho_tests(csi, classes, cats, areapairs)
    fig     = plot_csi_iso_ortho(csi, classes, cats, areapairs, tests, xlabel='Surround CSI, %s (corr)' % lab)
    fig.suptitle('%s: tuned vs untuned' % protocol, fontsize=7)
    my_savefig(fig, savedir, 'TunedUntuned_CSI_%s_%s' % (lab, tag))
    stats_t.append(tests.assign(measure=lab))
stats_t = pd.concat(stats_t)
stats_t.to_csv(os.path.join(savedir, 'TunedUntuned_CSI_stats_%s.csv' % tag), index=False)
print(stats_t.round(4).to_string())


#%% ##############################################################################################################
# (2) Observed vs preferred direction shuffles ('target': delta ori destroyed at identical rotated delta RFs; 'all':
# preference-RF position relation destroyed). Tuning filter params['tuned_thr'] as in the geometry scripts.
# ##############################################################################################################
res_s       = load_or_compute(os.path.join(resultdir, 'pref_shuffle_%s.pkl' % tag),
                              lambda: pref_shuffle_maps(sessions, areapairs, groups, nshuf=nshuf,
                                                        tuned_thr=params['tuned_thr'], **pairkwargs))

#%% Maps per category: observed, shuffle null and observed - null, per mode and area pair, each map on its own scale
for mode in res_s['modes']:
    for iap, areapair in enumerate(areapairs):
        fig = plot_map_difference([res_s['obs']['map'][..., iap], res_s[mode]['map'][..., iap]],
                                  [res_s['obs']['cnt'][..., iap], res_s[mode]['cnt'][..., iap]],
                                  res_s['bincenters'], groups, ['observed', 'null'],
                                  title='%s %s: observed vs %s-shuffle null (%d shuffles)'
                                        % (areapair, protocol, mode, res_s['nshuf']))
        my_savefig(fig, savedir, 'PrefShuffle_%s_maps_%s_%s' % (mode, areapair, tag))

#%% Surround sector CSI, observed vs the mean null per session, iso- vs ortho-tuned: x < 0 perpendicular, x > 0
# collinear enhanced; tests vs 0, iso vs ortho, observed vs null
stats_s = []
for mode in res_s['modes']:
    shuf_classes = ['observed', '%s null' % mode]
    csi     = {shuf_classes[0]: res_s['obs']['csi'], shuf_classes[1]: np.nanmean(res_s[mode]['csi'], axis=0)}
    tests   = csi_iso_ortho_tests(csi, shuf_classes, cats, areapairs)
    fig     = plot_csi_iso_ortho(csi, shuf_classes, cats, areapairs, tests, xlabel='Surround CSI, sector (corr)')
    fig.suptitle('%s: observed vs %s-shuffle null' % (protocol, mode), fontsize=7)
    my_savefig(fig, savedir, 'PrefShuffle_%s_CSI_%s' % (mode, tag))
    stats_s.append(tests.assign(mode=mode))
stats_s = pd.concat(stats_s)
stats_s.to_csv(os.path.join(savedir, 'PrefShuffle_CSI_stats_%s.csv' % tag), index=False)
print(stats_s.round(4).to_string())
