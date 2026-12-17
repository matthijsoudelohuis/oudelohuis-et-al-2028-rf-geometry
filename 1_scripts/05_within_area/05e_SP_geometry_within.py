# -*- coding: utf-8 -*-
"""
Tuning-dependent RF geometry of within-area correlations during spontaneous activity (SP; V1-V1 and PM-PM), using the
orientation tuning of the same-day GR session. Delta RF rotated by the source neuron's preferred orientation
(collinear vs perpendicular axis): 2D maps and surround CSI (collinear - perpendicular, params['geom_surround'])
for all pairs (no delta ori split), per delta ori (mean, fraction positive / negative), co-tuned (delta ori <= 22.5)
vs orthogonal (>= 67.5) pairs with two-sided tests, and the same for PM L2/3 vs PM L5 pairs.
Data: the SP dataset (01a: tuning copied from the same-day GR session, layers, RFs) with the trace correlations and
the pair geometry precomputed by 01b (load_pairwise). SP sessions whose tuning comes from a GN session are left out
(3 orientations only, no gOSI). The same analysis on GR noise correlations: 05f.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.formula.api import ols

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.loaddata.session_info import report_sessions
from rfgeometry.utils.plot_lib import * #get all the fixed color schemes
from rfgeometry.utils.corr_lib import *

from scipy import stats

from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir = pipeline_dir('05e_SP_geometry_within','out')

colors = [(0, 0, 0), (1, 0, 0), (1, 1, 1)] # first color is black, last is red
cm_red = LinearSegmentedColormap.from_list("Custom", colors, N=20)
colors = [(0, 0, 0), (0, 0, 1), (1, 1, 1)] # first color is black, last is red
cm_blue = LinearSegmentedColormap.from_list("Custom", colors, N=20)

#%% Load the SP dataset (01a: drift sessions excluded, tuning and layers assigned), keep sessions with GR tuning,
# and load the trace correlations and pair geometry (01b). bin_corr_deltarf_ses takes the RFs from celldata and
# needs distmat_xy and delta_pref. The full traces are dropped: the correlations are precomputed.
sessions, nSessions = load_dataset('dataset_SP_%s_2_all' % params['calciumversion'])
sessions            = [ses for ses in sessions if ses.sessiondata['tuning_protocol'][0] == 'GR']
nSessions           = len(sessions)
for ses in sessions:
    del ses.calciumdata
sessions            = load_pairwise(sessions, protocol='SP', corr_fields=[params['corr_type_SP']],
                                    pair_fields=['delta_pref', 'distmat_xy'])
report_sessions(sessions)


#%% Pair selection shared by the sections below: within-area pairs, RF fit r2, noise level and tuning filters.
areapairs           = ['V1-V1', 'PM-PM']
layerpairs          = ' '
projpairs           = ' '

deltaoris           = np.unique(sessions[0].delta_pref[~np.isnan(sessions[0].delta_pref)])
params['tuned_thr'] = 0.05
# params['tuned_thr'] = 50
binkwargs   = dict(areapairs=areapairs, layerpairs=layerpairs, projpairs=projpairs, corr_type=params['corr_type_SP'],
                   binresolution=params['binresolution'], rotate_prefori=params['rotate_prefori'], r2_thr=params['r2_thr'],
                   rf_type=params['rf_type'], noise_thr=params['noise_thr'], tuned_thr=params['tuned_thr'])
# One call per statistic: mean correlation, fraction of significantly positive / negative pairs.
statistics  = {'mean': dict(method='mean', filtersign=None),
               'posf': dict(method='frac', filtersign='pos'),
               'negf': dict(method='frac', filtersign='neg')}


#%% ##############################################################################################################
# Rotated delta RF maps, all pairs (no delta ori split)
# ##############################################################################################################
# delta RF rotated by the preferred orientation of the source neuron, all target neurons whatever their tuning: is the
# correlation of a neuron with its surround higher along its own preferred orientation (collinear) than
# perpendicular to it, regardless of the tuning of the other neuron? (From the old all-pairs section of 05f.)
# Output order of bin_corr_deltarf_ses: bincenters_2d, bin_2d, bin_2d_count, bin_dist, bin_dist_count, bincenters_dist,
# bin_angle_cent, bin_angle_cent_count, bin_angle_surr, bin_angle_surr_count, bincenters_angle
res_all     = bin_corr_deltarf_ses(sessions, deltaori=None, method='mean', **binkwargs)
bincenters_2d, bincenters_angle = res_all[0], res_all[10]
# surround CSI per session (collinear - perpendicular, mean correlation): (sessions, areapairs, 1, 1)
csi_all     = collinear_selectivity_index(res_all[8], bincenters_angle, res_all[9], axis=1)

fig = plot_2D_mean_corr_dori(res_all[1][None], res_all[2][None], bincenters_2d, [None], areapairs=areapairs,
                             layerpairs=layerpairs, projpairs=projpairs, centerthr=params['centerthr'],
                             min_counts=params['min_counts'], gaussian_sigma=params['gaussian_sigma'], cmap='magma')
for iap, areapair in enumerate(areapairs):
    c       = csi_all[:, iap, 0, 0]
    c       = c[~np.isnan(c)]
    _, p    = stats.ttest_1samp(c, 0)
    fig.axes[iap].set_title('%s (n=%d)\nCSI %.4f +- %.4f, p=%.3f' % (areapair, len(c), c.mean(), stats.sem(c), p),
                            fontsize=6, color=fig.axes[iap].title.get_color())
    print('%s all pairs (n=%d sessions): surround CSI %.4f +- %.4f, p=%.3f (two-sided)'
          % (areapair, len(c), c.mean(), stats.sem(c), p))
my_savefig(fig, savedir, 'Rotated_DeltaRF_2D_allpairs_areas_%s_mean_SP' % params['corr_type_SP'])


#%% ##############################################################################################################
# Rotated delta RF maps per delta preferred orientation
# ##############################################################################################################
# All delta oris binned in one pass: arrays (deltaoris, sessions, bins..., areapairs, layerpairs, projpairs).
res         = {stat: bin_corr_deltarf_ses(sessions, deltaoris=deltaoris, **binkwargs, **kw)
               for stat, kw in statistics.items()}

# Output order of bin_corr_deltarf_ses: bincenters_2d, bin_2d, bin_2d_count, bin_dist, bin_dist_count, bincenters_dist,
# bin_angle_cent, bin_angle_cent_count, bin_angle_surr, bin_angle_surr_count, bincenters_angle
stack = lambda stat, i: res[stat][i]
bincenters_2d, bincenters_dist, bincenters_angle = [res['mean'][i] for i in (0, 5, 10)]

bin_2d_mean_oris_ses,         bin_2d_count_oris_ses         = stack('mean', 1), stack('mean', 2)
bin_dist_mean_oris_ses,       bin_dist_count_oris_ses       = stack('mean', 3), stack('mean', 4)
bin_angle_cent_mean_oris_ses, bin_angle_cent_count_oris_ses = stack('mean', 6), stack('mean', 7)
bin_angle_surr_mean_oris_ses, bin_angle_surr_count_oris_ses = stack('mean', 8), stack('mean', 9)

bin_2d_posf_oris_ses,  bin_dist_posf_oris_ses  = stack('posf', 1), stack('posf', 3)
bin_angle_cent_posf_oris_ses, bin_angle_surr_posf_oris_ses = stack('posf', 6), stack('posf', 8)
bin_2d_negf_oris_ses,  bin_dist_negf_oris_ses  = stack('negf', 1), stack('negf', 3)
bin_angle_cent_negf_oris_ses, bin_angle_surr_negf_oris_ses = stack('negf', 6), stack('negf', 8)

#%% Show spatial maps per delta ori for the mean correlation
fig = plot_2D_mean_corr_dori(bin_2d_mean_oris_ses,bin_2d_count_oris_ses,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=params['centerthr'],min_counts=params['min_counts'],gaussian_sigma=params['gaussian_sigma'],cmap='magma')
my_savefig(fig,savedir,'Collinear_DeltaRF_2D_areas_%s_mean_SP' % (params['corr_type_SP']))

#%% Show spatial maps per delta ori for the mean correlation
fig = plot_2D_mean_corr_dori(bin_2d_posf_oris_ses,bin_2d_count_oris_ses,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=params['centerthr'],min_counts=params['min_counts'],gaussian_sigma=params['gaussian_sigma'],cmap=cm_red)
my_savefig(fig,savedir,'Collinear_DeltaRF_2D_areas_%s_posf_SP' % (params['corr_type_SP']))

#%% Show spatial maps per delta ori for the mean correlation
fig = plot_2D_mean_corr_dori(bin_2d_negf_oris_ses,bin_2d_count_oris_ses,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=params['centerthr'],gaussian_sigma=params['gaussian_sigma'],cmap=cm_blue)
my_savefig(fig,savedir,'Collinear_DeltaRF_2D_areas_%s_negf_SP' % (params['corr_type_SP']))

#%% Compute collinear selectivity index:
csi_surr_mean_oris =  collinear_selectivity_index(bin_angle_surr_mean_oris_ses,bincenters_angle,bin_angle_surr_count_oris_ses,axis=2)
csi_surr_posf_oris =  collinear_selectivity_index(bin_angle_surr_posf_oris_ses,bincenters_angle,bin_angle_surr_count_oris_ses,axis=2)
csi_surr_negf_oris =  collinear_selectivity_index(bin_angle_surr_negf_oris_ses,bincenters_angle,bin_angle_surr_count_oris_ses,axis=2)

# Plot the CSI values as function of delta ori for the three different areapairs
fig = plot_csi_mean_deltaori_areas_ses(csi_surr_mean_oris,deltaoris,areapairs)
my_savefig(fig,savedir,'Collinear_CSI_mean_Surr_areas_%s_SP' % (params['corr_type_SP']))
# fig = plot_csi_frac_deltaori_areas_ses(csi_surr_posf_oris,csi_surr_negf_oris,deltaoris,areapairs)
# my_savefig(fig,savedir,'Collinear_CSI_frac_Surr_areas_%s_SP' % (params['corr_type_SP']))

#%% Co-tuned vs orthogonally tuned pairs: surround CSI (collinear - perpendicular, mean correlation) per session for
# pairs with delta ori <= 22.5 (co-tuned) and >= 67.5 deg (orthogonal), pairs pooled within each range. Hypothesis
# (association field): co-tuned pairs are more correlated along the collinear axis. Two-sided tests across sessions
# (GR shows the opposite, orthogonal > collinear): co-tuned CSI != 0 (one-sample t-test), co-tuned vs orthogonal
# CSI (paired t-test).
dori_groups = {'co-tuned': [0, 22.5], 'orthogonal': [67.5, 90]}

def plot_csi_cotuned_orthogonal(csi_grp, sessions, labels, clrs):
    """csi_grp: (2 groups, sessions, panels); one panel per label (area or layer pair), sessions as grey lines.
    Returns the figure and a table of the per-session values."""
    table = pd.DataFrame([{'session_id': ses.session_id, 'pairs': label,
                           **{g: csi_grp[ig, ises, ipanel] for ig, g in enumerate(dori_groups)}}
                          for ipanel, label in enumerate(labels) for ises, ses in enumerate(sessions)])
    fig, axes = plt.subplots(1, len(labels), figsize=panel_figsize(len(labels), 1), sharey=True)
    axes    = np.atleast_1d(axes)
    for ipanel, label in enumerate(labels):
        ax  = axes[ipanel]
        d   = table[table['pairs'] == label][list(dori_groups)].dropna()
        co, orth = d['co-tuned'].to_numpy(), d['orthogonal'].to_numpy()
        if len(d) < 2:
            ax.set_title('%s (n=%d)' % (label, len(d)), color=clrs[ipanel], fontsize=6)
            continue
        _, p_co     = stats.ttest_1samp(co, 0)
        _, p_orth   = stats.ttest_1samp(orth, 0)
        _, p_diff   = stats.ttest_rel(co, orth)
        ax.plot([0, 1], [co, orth], color='grey', lw=0.4, alpha=0.6)
        ax.errorbar([0, 1], [co.mean(), orth.mean()], yerr=[stats.sem(co), stats.sem(orth)], color='k', marker='o', ms=3)
        ax.axhline(0, linestyle='--', color='k')
        ax.set_xticks([0, 1], ['%s\n(%s)' % (g, '-'.join('%g' % x for x in r)) for g, r in dori_groups.items()])
        ax.set_xlim([-0.5, 1.5])
        ax.set_title('%s (n=%d)\nco p=%.3f, orth p=%.3f\nco vs orth p=%.3f' % (label, len(d), p_co, p_orth, p_diff),
                     color=clrs[ipanel], fontsize=6)
        print('%s (n=%d sessions): co-tuned CSI %.4f +- %.4f (p=%.3f), orthogonal %.4f +- %.4f (p=%.3f), '
              'co vs orth: p=%.3f (two-sided)' % (label, len(d), co.mean(), stats.sem(co), p_co, orth.mean(),
                                                 stats.sem(orth), p_orth, p_diff))
    axes[0].set_ylabel('Collinear - perpendicular\n(mean corr.)')
    plt.tight_layout()
    sns.despine(fig=fig, top=True, right=True, offset=3)
    return fig, table

res_grp     = bin_corr_deltarf_ses(sessions, deltaoris=list(dori_groups.values()), method='mean', **binkwargs)
csi_grp     = collinear_selectivity_index(res_grp[8], bincenters_angle, res_grp[9], axis=2)  # (groups, sessions, areapairs, 1, 1)
fig, csi_cotuned = plot_csi_cotuned_orthogonal(csi_grp[:, :, :, 0, 0], sessions, areapairs, get_clr_area_pairs(areapairs))
csi_cotuned.to_csv(os.path.join(savedir, 'CSI_cotuned_orthogonal_%s_SP.csv' % params['corr_type_SP']), index=False)
my_savefig(fig, savedir, 'Collinear_CSI_cotuned_orthogonal_%s_SP' % params['corr_type_SP'])


#%% ##############################################################################################################
# PM L2/3 vs PM L5: rotated delta RF maps and surround CSI per delta ori, within-layer PM pairs
# ##############################################################################################################
layerpairs_PM   = ['L2/3-L2/3', 'L5-L5']
binkwargs_PM    = {**binkwargs, 'areapairs': ['PM-PM'], 'layerpairs': layerpairs_PM}
res_PM          = {stat: bin_corr_deltarf_ses(sessions, deltaoris=deltaoris, **binkwargs_PM, **kw)
                   for stat, kw in statistics.items()}
cmaps           = {'mean': 'magma', 'posf': cm_red, 'negf': cm_blue}
for ilp, layerpair in enumerate(layerpairs_PM):
    lname = 'PM%s' % layerpair.split('-')[0].replace('/', '')
    for stat in statistics:
        fig = plot_2D_mean_corr_dori(res_PM[stat][1], res_PM['mean'][2], bincenters_2d, deltaoris, areapairs=['PM-PM'],
                                     layerpairs=layerpairs_PM, projpairs=projpairs, ilp=ilp, centerthr=params['centerthr'],
                                     min_counts=params['min_counts'], gaussian_sigma=params['gaussian_sigma'], cmap=cmaps[stat])
        fig.suptitle('PM %s pairs' % layerpair)
        my_savefig(fig, savedir, 'Collinear_DeltaRF_2D_%s_%s_%s_SP' % (lname, params['corr_type_SP'], stat))

    csi_PM = collinear_selectivity_index(res_PM['mean'][8], bincenters_angle, res_PM['mean'][9], axis=2)
    fig = plot_csi_mean_deltaori_areas_ses(csi_PM, deltaoris, ['PM-PM'], ilp=ilp)
    fig.suptitle('PM %s pairs' % layerpair)
    my_savefig(fig, savedir, 'Collinear_CSI_mean_Surr_%s_%s_SP' % (lname, params['corr_type_SP']))

#%% PM L2/3 vs PM L5: co-tuned vs orthogonal surround CSI (two-sided tests as above)
res_grp_PM  = bin_corr_deltarf_ses(sessions, deltaoris=list(dori_groups.values()), method='mean', **binkwargs_PM)
csi_grp_PM  = collinear_selectivity_index(res_grp_PM[8], bincenters_angle, res_grp_PM[9], axis=2)  # (groups, sessions, 1, layerpairs, 1)
fig, csi_cotuned_PM = plot_csi_cotuned_orthogonal(csi_grp_PM[:, :, 0, :, 0], sessions,
                                                  ['PM %s' % lp for lp in layerpairs_PM], [get_clr_area_pairs(['PM-PM'])] * 2)
csi_cotuned_PM.to_csv(os.path.join(savedir, 'CSI_cotuned_orthogonal_PMlayers_%s_SP.csv' % params['corr_type_SP']), index=False)
my_savefig(fig, savedir, 'Collinear_CSI_cotuned_orthogonal_PMlayers_%s_SP' % params['corr_type_SP'])
