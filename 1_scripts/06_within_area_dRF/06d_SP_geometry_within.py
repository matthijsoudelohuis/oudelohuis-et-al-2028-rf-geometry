# -*- coding: utf-8 -*-
"""
Tuning-dependent RF geometry of within-area correlations during spontaneous activity (SP; V1-V1 and PM-PM), using the
orientation tuning of the same-day GR session. Delta RF rotated by the source neuron's preferred orientation
(collinear vs perpendicular axis): 2D maps and surround CSI (collinear - perpendicular, params['deltarf_surround'])
for all pairs (no delta ori split), per delta ori (mean, fraction positive / negative), co-tuned (delta ori <= 22.5)
vs orthogonal (>= 67.5) pairs with two-sided tests, and the same for PM L2/3 vs PM L5 pairs.
Data: the SP dataset (01a: tuning copied from the same-day GR session, layers, RFs) with the trace correlations and
the pair geometry precomputed by 01b (load_pairwise). SP sessions whose tuning comes from a GN session are left out
(3 orientations only, no gOSI). The same analysis on GR noise correlations: 06e.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.formula.api import ols
from scipy import stats

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.loaddata.session_info import report_sessions
from rfgeometry.utils.plot_lib import * #get all the fixed color schemes
from rfgeometry.utils.corr_lib import *
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir = pipeline_dir('06d_SP_geometry_within','out')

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
                   rf_type=params['rf_type'], tuned_thr=params['tuned_thr'])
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

#%% ##############################################################################################################
# Harmonic decomposition of the rotated delta RF maps per Δori (rfgeometry.utils.geom_lib; validated on model maps
# in 06c): per session, area pair and Δori, corr = ring(r) + A2(r) cos 2theta + B2(r) sin 2theta + A1(r) sin theta
# fitted on the individual pairs per 5 deg |delta RF| bin (same pair filters and rotation as the maps above), so the
# angular terms are estimated at matched |delta RF| and not biased by uneven delta RF sampling. A2 > 0: collinear >
# perpendicular (4/pi * surround A2 = the sector CSI at matched |delta RF|); B2: oblique, a control (~0); A1 > 0: ahead >
# behind along the source's motion axis. Surround terms tested against 0 across sessions (one-sample t-tests, corrected
# over Δori x terms with params['multcomp_method']).
# Within area each pair enters twice (both neurons as source, weight 1/2): A2 and B2 are damped by cos(delta ori) and are
# 0 by construction at delta ori 90.
# ##############################################################################################################
from rfgeometry.utils.geom_lib import (fit_harmonic_sessions, harmonic_surround_tests, plot_harmonic_maps,
                                       plot_harmonic_vs_sector, plot_harmonic_profile)

redges      = np.arange(0, 55, 5)
hres        = fit_harmonic_sessions(sessions, areapairs, deltaoris, redges, bincenters_2d=bincenters_2d,
                                    corr_type=params['corr_type_SP'], rf_type=params['rf_type'], r2_thr=params['r2_thr'],
                                    tuned_thr=params['tuned_thr'])
pcorr       = harmonic_surround_tests(hres, areapairs, deltaoris)

#%% Harmonic (matched |delta RF|) vs sector CSI per Δori, and the other surround terms
fig = plot_harmonic_vs_sector(csi_surr_mean_oris[:, :, :, 0, 0], hres, deltaoris, areapairs, dlabel='Δ pref ori (deg)')
my_savefig(fig, savedir, 'Harmonic_CSI_vs_sector_deltaori_%s_SP' % params['corr_type_SP'])

#%% A2(r) per Δori: where in |delta RF| the collinear / perpendicular structure lies
fig = plot_harmonic_profile(hres, redges, deltaoris, areapairs, term='A2', dlabel='Δori')
my_savefig(fig, savedir, 'Harmonic_A2_profile_deltaori_%s_SP' % params['corr_type_SP'])

#%% Observed vs harmonic-fitted maps per Δori, ring and angular coefficients vs |delta RF| (asterisks: surround tests)
for iap, areapair in enumerate(areapairs):
    fig = plot_harmonic_maps(hres, bin_2d_mean_oris_ses[..., 0, 0], bin_2d_count_oris_ses[..., 0, 0], bincenters_2d, redges, deltaoris, iap, areapair,
                             pcorr=pcorr, dlabel='Δori')
    my_savefig(fig, savedir, 'Harmonic_maps_deltaori_%s_%s_SP' % (areapair, params['corr_type_SP']))

#%% Co-tuned vs orthogonally tuned pairs: surround CSI (collinear - perpendicular, mean correlation) per session for
# pairs with delta ori <= 22.5 (co-tuned) and >= 67.5 deg (orthogonal), pairs pooled within each range. Hypothesis
# (association field): co-tuned pairs are more correlated along the collinear axis. Two-sided tests across sessions
# (GR shows the opposite, orthogonal > collinear): co-tuned CSI != 0 (one-sample t-test), co-tuned vs orthogonal
# CSI (paired t-test).
dori_groups = {'co-tuned': [0, 22.5], 'orthogonal': [67.5, 90]}

res_grp     = bin_corr_deltarf_ses(sessions, deltaoris=list(dori_groups.values()), method='mean', **binkwargs)
csi_grp     = collinear_selectivity_index(res_grp[8], bincenters_angle, res_grp[9], axis=2)  # (groups, sessions, areapairs, 1, 1)
fig, csi_cotuned = plot_csi_cotuned_orthogonal(csi_grp[:, :, :, 0, 0], sessions, areapairs, get_clr_area_pairs(areapairs), dori_groups)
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
                                                  ['PM %s' % lp for lp in layerpairs_PM], [get_clr_area_pairs(['PM-PM'])] * 2, dori_groups)
csi_cotuned_PM.to_csv(os.path.join(savedir, 'CSI_cotuned_orthogonal_PMlayers_%s_SP.csv' % params['corr_type_SP']), index=False)
my_savefig(fig, savedir, 'Collinear_CSI_cotuned_orthogonal_PMlayers_%s_SP' % params['corr_type_SP'])
