# -*- coding: utf-8 -*-
"""
Tuning-dependent RF geometry of across-area noise correlations in GR sessions (V1-PM and PM-V1); the same analysis
as 07b (SP) on gratings, and the across-area counterpart of 06e. Area pairs are directed: in V1-PM the V1 neuron is
the source, whose preferred orientation rotates the delta RF to the target PM neuron (collinear vs perpendicular
axis); PM-V1 the reverse. Surround: params['deltarf_surround'].
Sections: rotated 2D maps and surround CSI (collinear - perpendicular) for all pairs (rotation by the source neuron
only, no delta ori split), per delta ori (mean, fraction positive / negative), co-tuned (delta ori <= 22.5) vs
orthogonal (>= 67.5) pairs with two-sided tests, and the same per layer combination (V1 L2/3 with PM L2/3 or PM L5).
Data: the GR dataset (01a: tuning, layers, RFs) with the noise correlations (per direction, then averaged) and the
pair geometry precomputed by 01b (load_pairwise).
At the end, OLD sections (not maintained, from the previous version of this script): per center orientation, per
delta preferred DIRECTION (0-180), and the tuning threshold.

Sign of the delta RF (fixed December 2026): delta RF = target - source. After rotation by the source's preferred
DIRECTION its motion direction points along +y: a target RF AHEAD of the source along its preferred motion direction
is plotted in the upper half of the map (+y), one BEHIND it in the lower half (-y). Maps made before the fix are
point-reflected (ahead and behind swapped); collinear vs perpendicular and CSI were never affected.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.loaddata.session_info import report_sessions
from rfgeometry.utils.plot_lib import * #get all the fixed color schemes
from rfgeometry.utils.corr_lib import *
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir = pipeline_dir('07c_GR_geometry_across','out')

#%% Load the GR dataset (01a: drift sessions excluded, tuning and layers assigned) and the noise correlations and
# pair geometry (01b). bin_corr_deltarf_ses takes the RFs from celldata and needs distmat_xy and delta_pref.
sessions, nSessions = load_dataset('dataset_GR_%s_2_all' % params['calciumversion'])
sessions            = load_pairwise(sessions, protocol='GR', corr_fields=[params['corr_type']],
                                    pair_fields=['delta_pref', 'distmat_xy'])
report_sessions(sessions)


#%% Pair selection shared by the sections below: directed across-area pairs, RF fit r2 and tuning (both neurons tuned,
# except in the all-pairs map, where only the source neuron must be tuned).
areapairs           = ['V1-PM', 'PM-V1']
layerpairs          = ' '
projpairs           = ' '

deltaoris           = np.unique(sessions[0].delta_pref[~np.isnan(sessions[0].delta_pref)])
params['tuned_thr'] = 0.025
binkwargs   = dict(areapairs=areapairs, layerpairs=layerpairs, projpairs=projpairs, corr_type=params['corr_type'],
                   binresolution=params['binresolution'], rotate_prefori=params['rotate_prefori'], r2_thr=params['r2_thr'],
                   rf_type=params['rf_type'], tuned_thr=params['tuned_thr'])
# One call per statistic: mean correlation, fraction of significantly positive / negative pairs.
statistics  = {'mean': dict(method='mean', filtersign=None),
               'posf': dict(method='frac', filtersign='pos'),
               'negf': dict(method='frac', filtersign='neg')}
cmaps       = {'mean': 'magma', 'posf': cm_red, 'negf': cm_blue}
dori_groups = {'co-tuned': [0, 22.5], 'orthogonal': [67.5, 90]}


#%% ##############################################################################################################
# Rotated delta RF maps, all pairs: rotation by the source neuron only (no delta ori split)
# ##############################################################################################################
# Is a neuron more correlated with neurons in the other area whose RFs lie along its own preferred orientation
# (collinear) than perpendicular to it, regardless of the tuning of the other neuron? Only the source neuron has to
# pass the tuning threshold here (tuned_filter='source'); the target neurons are not filtered on tuning.
# Output order of bin_corr_deltarf_ses: bincenters_2d, bin_2d, bin_2d_count, bin_dist, bin_dist_count, bincenters_dist,
# bin_angle_cent, bin_angle_cent_count, bin_angle_surr, bin_angle_surr_count, bincenters_angle
res_all     = bin_corr_deltarf_ses(sessions, deltaori=None, method='mean', tuned_filter='source', **binkwargs)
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
my_savefig(fig, savedir, 'Rotated_DeltaRF_2D_allpairs_areas_%s_mean_GR' % params['corr_type'])


#%% ##############################################################################################################
# Rotated delta RF maps per delta preferred orientation
# ##############################################################################################################
# All delta oris binned in one pass: arrays (deltaoris, sessions, bins..., areapairs, layerpairs, projpairs).
res         = {stat: bin_corr_deltarf_ses(sessions, deltaoris=deltaoris, **binkwargs, **kw)
               for stat, kw in statistics.items()}
for stat in statistics:
    fig = plot_2D_mean_corr_dori(res[stat][1], res['mean'][2], bincenters_2d, deltaoris, areapairs=areapairs,
                                 layerpairs=layerpairs, projpairs=projpairs, centerthr=params['centerthr'],
                                 min_counts=params['min_counts'], gaussian_sigma=params['gaussian_sigma'], cmap=cmaps[stat])
    my_savefig(fig, savedir, 'Collinear_DeltaRF_2D_areas_%s_%s_GR' % (params['corr_type'], stat))

#%% Surround CSI (collinear - perpendicular, mean correlation) per delta ori
csi_oris    = collinear_selectivity_index(res['mean'][8], bincenters_angle, res['mean'][9], axis=2)
fig = plot_csi_mean_deltaori_areas_ses(csi_oris, deltaoris, areapairs)
my_savefig(fig, savedir, 'Collinear_CSI_mean_Surr_areas_%s_GR' % params['corr_type'])

#%% ##############################################################################################################
# Harmonic decomposition of the rotated delta RF maps per Δori (rfgeometry.utils.geom_lib; validated on model maps
# in 06c): per session, area pair and Δori, corr = ring(r) + A2(r) cos 2theta + B2(r) sin 2theta + A1(r) sin theta
# fitted on the individual pairs per 5 deg |delta RF| bin (same pair filters and rotation as the maps above), so the
# angular terms are estimated at matched |delta RF| and not biased by uneven delta RF sampling. A2 > 0: collinear >
# perpendicular (4/pi * surround A2 = the sector CSI at matched |delta RF|); B2: oblique, a control (~0); A1 > 0: ahead >
# behind along the source's motion axis. Surround terms tested against 0 across sessions (one-sample t-tests, corrected
# over Δori x terms with params['multcomp_method']).
# Across areas (directed V1-PM / PM-V1) each pair enters once, with a defined source: no damping with delta ori.
# ##############################################################################################################
from rfgeometry.utils.geom_lib import (fit_harmonic_sessions, harmonic_surround_tests, plot_harmonic_maps,
                                       plot_harmonic_vs_sector, plot_harmonic_profile)

redges      = np.arange(0, 55, 5)
hres        = fit_harmonic_sessions(sessions, areapairs, deltaoris, redges, bincenters_2d=bincenters_2d,
                                    corr_type=params['corr_type'], rf_type=params['rf_type'], r2_thr=params['r2_thr'],
                                    tuned_thr=params['tuned_thr'])
pcorr       = harmonic_surround_tests(hres, areapairs, deltaoris)

#%% Harmonic (matched |delta RF|) vs sector CSI per Δori, and the other surround terms
fig = plot_harmonic_vs_sector(csi_oris[:, :, :, 0, 0], hres, deltaoris, areapairs, dlabel='Δ pref ori (deg)')
my_savefig(fig, savedir, 'Harmonic_CSI_vs_sector_deltaori_%s_GR' % params['corr_type'])

#%% A2(r) per Δori: where in |delta RF| the collinear / perpendicular structure lies
fig = plot_harmonic_profile(hres, redges, deltaoris, areapairs, term='A2', dlabel='Δori')
my_savefig(fig, savedir, 'Harmonic_A2_profile_deltaori_%s_GR' % params['corr_type'])

#%% Observed vs harmonic-fitted maps per Δori, ring and angular coefficients vs |delta RF| (asterisks: surround tests)
for iap, areapair in enumerate(areapairs):
    fig = plot_harmonic_maps(hres, res['mean'][1][..., 0, 0], res['mean'][2][..., 0, 0], bincenters_2d, redges, deltaoris, iap, areapair,
                             pcorr=pcorr, dlabel='Δori')
    my_savefig(fig, savedir, 'Harmonic_maps_deltaori_%s_%s_GR' % (areapair, params['corr_type']))

#%% Co-tuned vs orthogonally tuned pairs: surround CSI per session for pairs with delta ori <= 22.5 (co-tuned) and
# >= 67.5 deg (orthogonal), pairs pooled within each range; two-sided tests across sessions.
res_grp     = bin_corr_deltarf_ses(sessions, deltaoris=list(dori_groups.values()), method='mean', **binkwargs)
csi_grp     = collinear_selectivity_index(res_grp[8], bincenters_angle, res_grp[9], axis=2)  # (groups, sessions, areapairs, 1, 1)
fig, csi_cotuned = plot_csi_cotuned_orthogonal(csi_grp[:, :, :, 0, 0], sessions, areapairs,
                                               get_clr_area_pairs(areapairs), dori_groups)
csi_cotuned.to_csv(os.path.join(savedir, 'CSI_cotuned_orthogonal_%s_GR.csv' % params['corr_type']), index=False)
my_savefig(fig, savedir, 'Collinear_CSI_cotuned_orthogonal_%s_GR' % params['corr_type'])


#%% ##############################################################################################################
# Layer combinations: V1 L2/3 with PM L2/3 vs PM L5, in both directions
# ##############################################################################################################
# Layer pairs follow the area pair order (source first): V1-PM 'L2/3-L5' = V1 L2/3 source, PM L5 target;
# PM-V1 'L5-L2/3' = PM L5 source, V1 L2/3 target.
layercombis = [('V1-PM', 'L2/3-L2/3'), ('V1-PM', 'L2/3-L5'), ('PM-V1', 'L2/3-L2/3'), ('PM-V1', 'L5-L2/3')]
layerpairs_ac = ['L2/3-L2/3', 'L2/3-L5', 'L5-L2/3']
binkwargs_lay = {**binkwargs, 'layerpairs': layerpairs_ac}

def combi_label(areapair, layerpair):
    """e.g. ('V1-PM', 'L2/3-L5') -> 'V1L2/3-PML5'."""
    return '-'.join(a + l for a, l in zip(areapair.split('-'), layerpair.split('-')))

res_lay     = {stat: bin_corr_deltarf_ses(sessions, deltaoris=deltaoris, **binkwargs_lay, **kw)
               for stat, kw in statistics.items()}
csi_lay     = collinear_selectivity_index(res_lay['mean'][8], bincenters_angle, res_lay['mean'][9], axis=2)
for areapair, layerpair in layercombis:
    iap, ilp    = areapairs.index(areapair), layerpairs_ac.index(layerpair)
    label       = combi_label(areapair, layerpair)
    fname       = label.replace('/', '')
    for stat in statistics:
        fig = plot_2D_mean_corr_dori(res_lay[stat][1][..., [iap], :, :], res_lay['mean'][2][..., [iap], :, :],
                                     bincenters_2d, deltaoris, areapairs=[areapair], layerpairs=layerpairs_ac,
                                     projpairs=projpairs, ilp=ilp, centerthr=params['centerthr'],
                                     min_counts=params['min_counts'], gaussian_sigma=params['gaussian_sigma'], cmap=cmaps[stat])
        fig.suptitle(label)
        my_savefig(fig, savedir, 'Collinear_DeltaRF_2D_%s_%s_%s_GR' % (fname, params['corr_type'], stat))

    fig = plot_csi_mean_deltaori_areas_ses(csi_lay[:, :, [iap]], deltaoris, [areapair], ilp=ilp)
    fig.suptitle(label)
    my_savefig(fig, savedir, 'Collinear_CSI_mean_Surr_%s_%s_GR' % (fname, params['corr_type']))

#%% Layer combinations: co-tuned vs orthogonal surround CSI (two-sided tests as above)
res_grp_lay = bin_corr_deltarf_ses(sessions, deltaoris=list(dori_groups.values()), method='mean', **binkwargs_lay)
csi_grp_lay = collinear_selectivity_index(res_grp_lay[8], bincenters_angle, res_grp_lay[9], axis=2)  # (groups, sessions, areapairs, layerpairs, 1)
csi_grp_lay = np.stack([csi_grp_lay[:, :, areapairs.index(a), layerpairs_ac.index(l), 0] for a, l in layercombis], axis=2)
fig, csi_cotuned_lay = plot_csi_cotuned_orthogonal(csi_grp_lay, sessions, [combi_label(a, l) for a, l in layercombis],
                                                   [get_clr_area_pairs([a]) for a, _ in layercombis], dori_groups)
csi_cotuned_lay.to_csv(os.path.join(savedir, 'CSI_cotuned_orthogonal_layers_%s_GR.csv' % params['corr_type']), index=False)
my_savefig(fig, savedir, 'Collinear_CSI_cotuned_orthogonal_layers_%s_GR' % params['corr_type'])


#%% ##############################################################################################################
# ##############################################################################################################
#
#   OLD CODE BELOW: not maintained, kept for reference (from the previous version of this script)
#   - per center preferred orientation (centeroris)
#   - per delta preferred DIRECTION (0-180 deg; overwrites ses.delta_pref)
#   - tuning threshold
#   The direction and tuning threshold sections call bin_corr_deltarf, which no longer exists (commented out in
#   corr_lib): port them to bin_corr_deltarf_ses before running. The temporal binning section was removed (see git
#   history, and deprecated/05f_GR_geometry_within_old.py for the within-area version).
#
# ##############################################################################################################
# ##############################################################################################################
#%% Setup for the old sections
import seaborn as sns
from tqdm import tqdm
centerthr           = [params['centerthr']]*4

#%% ##############################################################################################################
# Per center preferred orientation
# (from 06c_GR_collinear lines 697-893)
# ##############################################################################################################
#%%
 #####  ####### #     # ####### ####### ######     ####### ######  ### 
#     # #       ##    #    #    #       #     #    #     # #     #  #  
#       #       # #   #    #    #       #     #    #     # #     #  #  
#       #####   #  #  #    #    #####   ######     #     # ######   #  
#       #       #   # #    #    #       #   #      #     # #   #    #  
#     # #       #    ##    #    #       #    #     #     # #    #   #  
 #####  ####### #     #    #    ####### #     #    ####### #     # ### 

#%% Loop over all center preferred orientations and store mean correlations as well as distribution of pos and neg correlations:
areapairs           = ['V1-V1','PM-PM','V1-PM','PM-V1']
areapairs           = ['V1-PM']
layerpairs          = ' '
projpairs           = ' '

centeroris          = np.unique(sessions[0].celldata['pref_ori'])
ncenteroris         = len(centeroris)
rotate_prefori      = False  # local override of params['rotate_prefori']

# corr_type           = 'trace_corr'
tuned_thr           = 0.01  # local override of params['tuned_thr']

# rf_type             = 'F'
# corr_type           = 'noise_cov'
deltaori            = 0

[bincenters_2d,bin_2d_mean_ses,bin_2d_count_ses,bin_dist_mean_ses,bin_dist_count_ses,bincenters_dist,
bin_angle_cent_mean_ses,bin_angle_cent_count_ses,bin_angle_surr_mean_ses,
bin_angle_surr_count_ses,bincenters_angle] = bin_corr_deltarf_ses(sessions,method='mean',areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                            corr_type=params['corr_type'],binresolution=params['binresolution'],rotate_prefori=rotate_prefori,
                            r2_thr=1,deltaori=deltaori,rf_type=params['rf_type'],tuned_thr=tuned_thr)

#Init output arrays of the (commented out) fraction pos/neg calls below:
bin_2d_posf_oris_ses        = np.full((ncenteroris,*np.shape(bin_2d_mean_ses)),np.nan)
bin_2d_negf_oris_ses        = np.full((ncenteroris,*np.shape(bin_2d_mean_ses)),np.nan)
bin_dist_posf_oris_ses      = np.full((ncenteroris,*np.shape(bin_dist_mean_ses)),np.nan)
bin_dist_negf_oris_ses      = np.full((ncenteroris,*np.shape(bin_dist_mean_ses)),np.nan)
bin_angle_cent_posf_oris_ses      = np.full((ncenteroris,*np.shape(bin_angle_cent_mean_ses)),np.nan)
bin_angle_cent_negf_oris_ses      = np.full((ncenteroris,*np.shape(bin_angle_cent_mean_ses)),np.nan)
bin_angle_surr_posf_oris_ses      = np.full((ncenteroris,*np.shape(bin_angle_surr_mean_ses)),np.nan)
bin_angle_surr_negf_oris_ses      = np.full((ncenteroris,*np.shape(bin_angle_surr_mean_ses)),np.nan)

# all center oris in one call (bin_corr_deltarf_ses centeroris=): arrays (centeroris, sessions, ...)
[_,bin_2d_mean_oris_ses,bin_2d_count_oris_ses,
 bin_dist_mean_oris_ses,bin_dist_count_oris_ses,_,
 bin_angle_cent_mean_oris_ses,bin_angle_cent_count_oris_ses,
 bin_angle_surr_mean_oris_ses,bin_angle_surr_count_oris_ses,_] = bin_corr_deltarf_ses(sessions,
                                                method='mean',filtersign=None,areapairs=areapairs,layerpairs=layerpairs,deltaori=deltaori,
                                                projpairs=projpairs,corr_type=params['corr_type'],binresolution=params['binresolution'],rotate_prefori=rotate_prefori,
                                                r2_thr=params['r2_thr'],centeroris=centeroris,rf_type=params['rf_type'],tuned_thr=tuned_thr)

# [_,bin_2d_posf_oris_ses,_,
#  bin_dist_posf_oris_ses,_,_,
#  bin_angle_cent_posf_oris_ses,_,
#  bin_angle_surr_posf_oris_ses,_,_] = bin_corr_deltarf_ses(sessions,method='frac',filtersign='pos',
#                                                 areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
#                                                 corr_type=params['corr_type'],binresolution=params['binresolution'],rotate_prefori=rotate_prefori,centeroris=centeroris,
#                                                 r2_thr=params['r2_thr'],rf_type=params['rf_type'],tuned_thr=tuned_thr)

# [_,bin_2d_negf_oris_ses,_,
#  bin_dist_negf_oris_ses,_,_,
#  bin_angle_cent_negf_oris_ses,_,
#  bin_angle_surr_negf_oris_ses,_,_] = bin_corr_deltarf_ses(sessions,method='frac',filtersign='neg',
#                                                 areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
#                                                 corr_type=params['corr_type'],binresolution=params['binresolution'],rotate_prefori=rotate_prefori,centeroris=centeroris,
#                                                 r2_thr=params['r2_thr'],rf_type=params['rf_type'],tuned_thr=tuned_thr)

# Make an angular tuning plot each aligned to the preferred orientation such that you can see that each of the sessions and for 
# each of the stimuli the pattern is observed but most pronounced for certain orientations probably (cardinal?)

# #%% Compute mean over sessions for each orientation
# bin_2d_count_oris = np.nanmean(bin_2d_count_oris_ses,1)
# bin_2d_mean_oris = np.nanmean(bin_2d_mean_oris_ses,1)
# bin_2d_posf_oris = np.nanmean(bin_2d_posf_oris_ses,1)
# bin_2d_negf_oris = np.nanmean(bin_2d_negf_oris_ses,1)

# bin_dist_count_oris = np.nanmean(bin_dist_count_oris_ses,1)
# bin_dist_mean_oris = np.nanmean(bin_dist_mean_oris_ses,1)
# bin_dist_posf_oris = np.nanmean(bin_dist_posf_oris_ses,1)
# bin_dist_negf_oris = np.nanmean(bin_dist_negf_oris_ses,1)

# bin_angle_cent_count_oris = np.nanmean(bin_angle_cent_count_oris_ses,1)
# bin_angle_cent_mean_oris = np.nanmean(bin_angle_cent_mean_oris_ses,1)
# bin_angle_cent_posf_oris = np.nanmean(bin_angle_cent_posf_oris_ses,1)    
# bin_angle_cent_negf_oris = np.nanmean(bin_angle_cent_negf_oris_ses,1)

# bin_angle_surr_count_oris = np.nanmean(bin_angle_surr_count_oris_ses,1)
# bin_angle_surr_mean_oris = np.nanmean(bin_angle_surr_mean_oris_ses,1)
# bin_angle_surr_posf_oris = np.nanmean(bin_angle_surr_posf_oris_ses,1)    
# bin_angle_surr_negf_oris = np.nanmean(bin_angle_surr_negf_oris_ses,1)

#%% Compute mean over sessions for each orientation
bin_2d_count_oris = np.nansum(bin_2d_count_oris_ses,1)
bin_2d_mean_oris = nanweightedaverage(bin_2d_mean_oris_ses,weights=bin_2d_count_oris_ses,axis=1)
bin_2d_posf_oris = nanweightedaverage(bin_2d_posf_oris_ses,weights=bin_2d_count_oris_ses,axis=1)
bin_2d_negf_oris = nanweightedaverage(bin_2d_negf_oris_ses,weights=bin_2d_count_oris_ses,axis=1)

bin_dist_count_oris = np.nansum(bin_dist_count_oris_ses,1)
bin_dist_mean_oris = nanweightedaverage(bin_dist_mean_oris_ses,weights=bin_dist_count_oris_ses,axis=1)
bin_dist_posf_oris = nanweightedaverage(bin_dist_posf_oris_ses,weights=bin_dist_count_oris_ses,axis=1)
bin_dist_negf_oris = nanweightedaverage(bin_dist_negf_oris_ses,weights=bin_dist_count_oris_ses,axis=1)

bin_angle_cent_count_oris = np.nansum(bin_angle_cent_count_oris_ses,1)
bin_angle_cent_mean_oris = nanweightedaverage(bin_angle_cent_mean_oris_ses,weights=bin_angle_cent_count_oris_ses,axis=1)
bin_angle_cent_posf_oris = nanweightedaverage(bin_angle_cent_posf_oris_ses,weights=bin_angle_cent_count_oris_ses,axis=1)    
bin_angle_cent_negf_oris = nanweightedaverage(bin_angle_cent_negf_oris_ses,weights=bin_angle_cent_count_oris_ses,axis=1)

bin_angle_surr_count_oris = np.nansum(bin_angle_surr_count_oris_ses,1)
bin_angle_surr_mean_oris = nanweightedaverage(bin_angle_surr_mean_oris_ses,weights=bin_angle_surr_count_oris_ses,axis=1)
bin_angle_surr_posf_oris = nanweightedaverage(bin_angle_surr_posf_oris_ses,weights=bin_angle_surr_count_oris_ses,axis=1)    
bin_angle_surr_negf_oris = nanweightedaverage(bin_angle_surr_negf_oris_ses,weights=bin_angle_surr_count_oris_ses,axis=1)

#%% 
gaussian_sigma = 2  # local override of params['gaussian_sigma']

#%% Show spatial maps per delta ori for the mean correlation
fig = plot_2D_mean_corr_dori(bin_2d_mean_oris_ses,bin_2d_count_oris_ses,bincenters_2d,centeroris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,gaussian_sigma=gaussian_sigma,cmap='magma')
# fig.savefig(os.path.join(savedir,'Collinear_DeltaRF_2D_perOri_%s_mean' % (params['corr_type']) + '.png'), format = 'png')

#%% Show angular tuning of center area (matched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_cent_mean_oris,bin_angle_cent_count_oris,bincenters_angle,
            centeroris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Collinear_Tuning_Cent_perOri_%s_mean' % params['corr_type'])

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_mean_oris,bin_angle_surr_count_oris,bincenters_angle,
            centeroris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Collinear_Tuning_Surr_perOri_%s_mean' % params['corr_type'])

#%% Show spatial maps per delta ori for the fraction positive
fig = plot_2D_mean_corr_dori(bin_2d_posf_oris_ses,bin_2d_count_oris_ses,bincenters_2d,centeroris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,gaussian_sigma=gaussian_sigma)
# fig.savefig(os.path.join(savedir,'Collinear_DeltaRF_2D_perOri_%s_posf' % (params['corr_type']) + '.png'), format = 'png')

#%% Show angular tuning of center area (matched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_cent_posf_oris,bin_angle_cent_count_oris,bincenters_angle,
            centeroris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Cent_perOri_%s_posf' % (params['corr_type']) + '.png'), format = 'png')

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_posf_oris,bin_angle_surr_count_oris,bincenters_angle,
            centeroris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Surr_perOri_%s_posf' % (params['corr_type']) + '.png'), format = 'png')

#%% Show spatial maps per delta ori for the fraction negative:
fig = plot_2D_mean_corr_dori(bin_2d_negf_oris_ses,bin_2d_count_oris_ses,bincenters_2d,centeroris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,gaussian_sigma=gaussian_sigma)
# fig.savefig(os.path.join(savedir,'Collinear_DeltaRF_2D_perOri_%s_negf' % (params['corr_type']) + '.png'), format = 'png')

#%% Show angular tuning of center area (matched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_cent_negf_oris,bin_angle_cent_count_oris,bincenters_angle,
            centeroris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Cent_perOri_%s_negf' % (params['corr_type']) + '.png'), format = 'png')

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_negf_oris,bin_angle_surr_count_oris,bincenters_angle,
            centeroris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Surr_perOri_%s_negf' % (params['corr_type']) + '.png'), format = 'png')

#%% Plot the CSI values as function of delta ori for the three different areapairs
fig = plot_csi_deltaori_areas(csi_cent_mean_oris,csi_cent_posf_oris,csi_cent_negf_oris,centeroris,areapairs)
# fig.savefig(os.path.join(savedir,'Collinear_CSI_Cent_perOri_%s' % (params['corr_type']) + '.png'), format = 'png')

fig = plot_csi_deltaori_areas(csi_surr_mean_oris,csi_surr_posf_oris,csi_surr_negf_oris,centeroris,areapairs)
# fig.savefig(os.path.join(savedir,'Collinear_CSI_Surr_areas_%s' % (params['corr_type']) + '.png'), format = 'png')


#%% ##############################################################################################################
# Per delta preferred orientation, V1-PM and PM-V1
# (from 06c_GR_collinear lines 1173-1327)
# ##############################################################################################################
#%% 
       ####### ######  ###    ######  ### ######  #######  #####  ####### ### ####### #     # 
#####  #     # #     #  #     #     #  #  #     # #       #     #    #     #  #     # ##    # 
#    # #     # #     #  #     #     #  #  #     # #       #          #     #  #     # # #   # 
#    # #     # ######   #     #     #  #  ######  #####   #          #     #  #     # #  #  # 
#    # #     # #   #    #     #     #  #  #   #   #       #          #     #  #     # #   # # 
#    # #     # #    #   #     #     #  #  #    #  #       #     #    #     #  #     # #    ## 
#####  ####### #     # ###    ######  ### #     # #######  #####     #    ### ####### #     # 

#%% Loop over all delta preferred orientations and store mean correlations as well as distribution of pos and neg correlations:
areapairs           = ['V1-PM','PM-V1']
layerpairs          = ' '
projpairs           = ' '

# deltaoris           = np.array([0,22.5,45,67.5,90])
for ises in range(len(sessions)):
    dpref = np.subtract.outer(sessions[ises].celldata['pref_ori'].to_numpy(),sessions[ises].celldata['pref_ori'].to_numpy())
    sessions[ises].delta_pref = np.min(np.array([np.abs(dpref+360),np.abs(dpref-0),np.abs(dpref-360)]),axis=0)

deltaoris           = np.unique(sessions[0].delta_pref[~np.isnan(sessions[0].delta_pref)])
deltaoris           = np.array([0.,90.,180.])
ndeltaoris          = len(deltaoris)
rotate_prefori      = params['rotate_prefori']
# corr_type           = 'noise_corr'
tuned_thr           = 0.0  # local override of params['tuned_thr']

#Do for one session to get the dimensions: (data is discarded)
[bincenters_2d,bin_2d_mean,bin_2d_count,bin_dist_mean,bin_dist_count,bincenters_dist,
    bin_angle_cent_mean,bin_angle_cent_count,bin_angle_surr_mean,
    bin_angle_surr_count,bincenters_angle] = bin_corr_deltarf([sessions[0]],method='mean',areapairs=areapairs,
                                                              layerpairs=layerpairs,projpairs=projpairs,binresolution=5)

#Init output arrays:
bin_2d_mean_oris        = np.empty((ndeltaoris,*np.shape(bin_2d_mean)))
bin_2d_posf_oris        = np.empty((ndeltaoris,*np.shape(bin_2d_mean)))
bin_2d_negf_oris        = np.empty((ndeltaoris,*np.shape(bin_2d_mean)))
bin_2d_count_oris       = np.empty((ndeltaoris,*np.shape(bin_2d_count)))

bin_dist_mean_oris      = np.empty((ndeltaoris,*np.shape(bin_dist_mean)))
bin_dist_posf_oris      = np.empty((ndeltaoris,*np.shape(bin_dist_mean)))
bin_dist_negf_oris      = np.empty((ndeltaoris,*np.shape(bin_dist_mean)))
bin_dist_count_oris     = np.empty((ndeltaoris,*np.shape(bin_dist_count)))

bin_angle_cent_mean_oris      = np.empty((ndeltaoris,*np.shape(bin_angle_cent_mean)))
bin_angle_cent_posf_oris      = np.empty((ndeltaoris,*np.shape(bin_angle_cent_mean)))
bin_angle_cent_negf_oris      = np.empty((ndeltaoris,*np.shape(bin_angle_cent_mean)))
bin_angle_cent_count_oris     = np.empty((ndeltaoris,*np.shape(bin_angle_cent_count)))

bin_angle_surr_mean_oris      = np.empty((ndeltaoris,*np.shape(bin_angle_surr_mean)))
bin_angle_surr_posf_oris      = np.empty((ndeltaoris,*np.shape(bin_angle_surr_mean)))
bin_angle_surr_negf_oris      = np.empty((ndeltaoris,*np.shape(bin_angle_surr_mean)))
bin_angle_surr_count_oris     = np.empty((ndeltaoris,*np.shape(bin_angle_surr_count)))

for idOri,deltaori in enumerate(deltaoris):
    [_,bin_2d_mean_oris[idOri,:,:,:,:,:],bin_2d_count_oris[idOri,:,:,:,:,:],
     bin_dist_mean_oris[idOri,:,:,:,:],bin_dist_count_oris[idOri,:,:,:],_,
     bin_angle_cent_mean_oris[idOri,:,:,:,:],bin_angle_cent_count_oris[idOri,:,:,:,:],
     bin_angle_surr_mean_oris[idOri,:,:,:,:],bin_angle_surr_count_oris[idOri,:,:,:,:],_] = bin_corr_deltarf(sessions,
                                                    method='mean',filtersign=None,areapairs=areapairs,layerpairs=layerpairs,
                                                    projpairs=projpairs,corr_type=params['corr_type'],binresolution=5,rotate_prefori=rotate_prefori,
                                                    deltaori=deltaori,rf_type=params['rf_type'],tuned_thr=tuned_thr)
    
    [_,bin_2d_posf_oris[idOri,:,:,:,:,:],_,
     bin_dist_posf_oris[idOri,:,:,:,:],_,_,
     bin_angle_cent_posf_oris[idOri,:,:,:,:],_,
     bin_angle_surr_posf_oris[idOri,:,:,:,:],_,_] = bin_corr_deltarf(sessions,method='frac',filtersign='pos',
                                                    areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                                                    corr_type=params['corr_type'],binresolution=5,rotate_prefori=rotate_prefori,corr_thr=params['corr_thr'],
                                                    deltaori=deltaori,rf_type=params['rf_type'],tuned_thr=tuned_thr)

    [_,bin_2d_negf_oris[idOri,:,:,:,:,:],_,
     bin_dist_negf_oris[idOri,:,:,:,:],_,_,
     bin_angle_cent_negf_oris[idOri,:,:,:,:],_,
     bin_angle_surr_negf_oris[idOri,:,:,:,:],_,_] = bin_corr_deltarf(sessions,method='frac',filtersign='neg',
                                                    areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                                                    corr_type=params['corr_type'],binresolution=5,rotate_prefori=rotate_prefori,corr_thr=params['corr_thr'],
                                                    deltaori=deltaori,rf_type=params['rf_type'],tuned_thr=tuned_thr)


#%% 

#%% Show spatial maps per delta ori for the mean correlation
fig = plot_2D_mean_corr_dori(bin_2d_mean_oris,bin_2d_count_oris,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=params['min_counts'],gaussian_sigma=params['gaussian_sigma'],cmap='magma')
# fig.savefig(os.path.join(savedir,'Collinear_DeltaRF_2D_areas_%s_mean' % (params['corr_type']) + '.png'), format = 'png')

#%% Show angular tuning of center area (matched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_cent_mean_oris,bin_angle_cent_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Cent_areas_%s_mean' % (params['corr_type']) + '.png'), format = 'png')

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_mean_oris,bin_angle_surr_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Surr_areas_%s_mean' % (params['corr_type']) + '.png'), format = 'png')

#%% Show spatial maps per delta ori for the fraction positive 
fig = plot_2D_mean_corr_dori(bin_2d_posf_oris,bin_2d_count_oris,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=params['min_counts'],gaussian_sigma=params['gaussian_sigma'],cmap=cm_red)
# fig.savefig(os.path.join(savedir,'Collinear_DeltaRF_2D_areas_%s_posf' % (params['corr_type']) + '.png'), format = 'png')

#%% Show angular tuning of center area (matched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_cent_posf_oris,bin_angle_cent_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Cent_areas_%s_posf' % (params['corr_type']) + '.png'), format = 'png')

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_posf_oris,bin_angle_surr_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Surr_areas_%s_posf' % (params['corr_type']) + '.png'), format = 'png')



#%% Show spatial maps per delta ori for the fraction negative 
fig = plot_2D_mean_corr_dori(bin_2d_negf_oris,bin_2d_count_oris,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=params['min_counts'],gaussian_sigma=params['gaussian_sigma'],cmap=cm_blue)
# fig.savefig(os.path.join(savedir,'Collinear_DeltaRF_2D_areas_%s_negf' % (params['corr_type']) + '.png'), format = 'png')

#%% Show angular tuning of center area (matched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_cent_negf_oris,bin_angle_cent_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Cent_areas_%s_negf' % (params['corr_type']) + '.png'), format = 'png')

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_negf_oris,bin_angle_surr_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Surr_areas_%s_negf' % (params['corr_type']) + '.png'), format = 'png')



#%% Compute collinear selectivity index:
print('Compute direction selectivity index')
csi_cent_mean_oris =  collinear_selectivity_index(bin_angle_cent_mean_oris,bincenters_angle)
csi_surr_mean_oris =  collinear_selectivity_index(bin_angle_surr_mean_oris,bincenters_angle)    

csi_cent_posf_oris =  collinear_selectivity_index(bin_angle_cent_posf_oris,bincenters_angle)
csi_surr_posf_oris =  collinear_selectivity_index(bin_angle_surr_posf_oris,bincenters_angle)

csi_cent_negf_oris =  collinear_selectivity_index(bin_angle_cent_negf_oris,bincenters_angle)
csi_surr_negf_oris =  collinear_selectivity_index(bin_angle_surr_negf_oris,bincenters_angle)


#%% Plot the CSI values as function of delta ori for the three different areapairs
fig = plot_csi_deltaori_areas(csi_cent_mean_oris,csi_cent_posf_oris,csi_cent_negf_oris,deltaoris,areapairs)
my_savefig(fig,savedir,'Collinear_CSI_Cent_areas_%s' % params['corr_type'])

fig = plot_csi_deltaori_areas(csi_surr_mean_oris,csi_surr_posf_oris,csi_surr_negf_oris,deltaoris,areapairs)
my_savefig(fig,savedir,'Collinear_CSI_Surr_areas_%s' % params['corr_type'])


#%% ##############################################################################################################
# Tuning threshold
# (from 06c_GR_collinear lines 1658-1752)
# ##############################################################################################################
#%% 
####### #     # #     # ### #     #  #####     ####### #     # ######  #######  #####  #     # 
   #    #     # ##    #  #  ##    # #     #       #    #     # #     # #       #     # #     # 
   #    #     # # #   #  #  # #   # #             #    #     # #     # #       #       #     # 
   #    #     # #  #  #  #  #  #  # #  ####       #    ####### ######  #####    #####  ####### 
   #    #     # #   # #  #  #   # # #     #       #    #     # #   #   #             # #     # 
   #    #     # #    ##  #  #    ## #     #       #    #     # #    #  #       #     # #     # 
   #     #####  #     # ### #     #  #####        #    #     # #     # #######  #####  #     # 

#%% What is the optimal tuning threshold:
# Loop over a few tuning thresholds and show spatial selectivity to see how effect depends on level of tuning:
# areapairs           = ['V1-V1','PM-PM','V1-PM']
areapairs           = ['V1-PM','PM-V1']
layerpairs          = ' '
projpairs           = ' '

for ises in range(len(sessions)):
    dpref = np.subtract.outer(sessions[ises].celldata['pref_ori'].to_numpy(),sessions[ises].celldata['pref_ori'].to_numpy())
    sessions[ises].delta_pref = np.abs(np.mod(dpref,180))
    sessions[ises].delta_pref[dpref == 180] = 180

deltaori            = 0
rotate_prefori      = params['rotate_prefori']

#Do for one session to get the dimensions: (data is discarded)
[bincenters_2d,bin_2d_mean,bin_2d_count,bin_dist_mean,bin_dist_count,bincenters_dist,
    bin_angle_cent_mean,bin_angle_cent_count,bin_angle_surr_mean,
    bin_angle_surr_count,bincenters_angle] = bin_corr_deltarf([sessions[0]],method='mean',areapairs=areapairs,
                                                              layerpairs=layerpairs,projpairs=projpairs,binresolution=5)

tuned_thrs = [0,0.01,0.02,0.03,0.05,0.1]
ntuned_thr  = len(tuned_thrs)

#Init output arrays:
bin_2d_mean_thrs        = np.empty((ntuned_thr,*np.shape(bin_2d_mean)))
bin_2d_count_thrs        = np.empty((ntuned_thr,*np.shape(bin_2d_mean)))

bin_dist_mean_thrs      = np.empty((ntuned_thr,*np.shape(bin_dist_mean)))
bin_dist_count_thrs     = np.empty((ntuned_thr,*np.shape(bin_dist_count)))

bin_angle_cent_mean_thrs      = np.empty((ntuned_thr,*np.shape(bin_angle_cent_mean)))
bin_angle_cent_count_thrs     = np.empty((ntuned_thr,*np.shape(bin_angle_cent_count)))

bin_angle_surr_mean_thrs      = np.empty((ntuned_thr,*np.shape(bin_angle_surr_mean)))
bin_angle_surr_count_thrs     = np.empty((ntuned_thr,*np.shape(bin_angle_surr_count)))

for ithr,tuned_thr in enumerate(tuned_thrs):
    [_,bin_2d_mean_thrs[ithr,:,:,:,:,:],bin_2d_count_thrs[ithr,:,:,:,:,:],
     bin_dist_mean_thrs[ithr,:,:,:,:],bin_dist_count_thrs[ithr,:,:,:],_,
     bin_angle_cent_mean_thrs[ithr,:,:,:,:],bin_angle_cent_count_thrs[ithr,:,:,:,:],
     bin_angle_surr_mean_thrs[ithr,:,:,:,:],bin_angle_surr_count_thrs[ithr,:,:,:,:],_] = bin_corr_deltarf(sessions,
                                                    method='mean',filtersign=None,areapairs=areapairs,layerpairs=layerpairs,
                                                    projpairs=projpairs,corr_type=params['corr_type'],binresolution=5,rotate_prefori=rotate_prefori,
                                                    deltaori=deltaori,rf_type=params['rf_type'],tuned_thr=tuned_thr)


#%% Compute collinear selectivity index:
csi_cent_mean_thrs =  collinear_selectivity_index(bin_angle_cent_mean_thrs,bincenters_angle)
csi_surr_mean_thrs =  collinear_selectivity_index(bin_angle_surr_mean_thrs,bincenters_angle)    

#%% Show spatial maps per delta ori for the mean correlation
fig = plot_2D_mean_corr_dori(bin_2d_mean_thrs,bin_2d_count_thrs,bincenters_2d,tuned_thrs,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=params['min_counts'],gaussian_sigma=1)
my_savefig(fig,savedir,'Tuning_Threshold_%ddeg_%s_mean' % (deltaori, params['corr_type']))

#%% 
plt.figure(figsize=panel_figsize())
for ithr,tuned_thr in enumerate(tuned_thrs):
    plt.plot(bincenters_angle,bin_angle_surr_mean_thrs[ithr,:,1,0,0],label=tuned_thr)

plt.legend(frameon=False)
sns.despine(fig=plt.gcf(),top=True,right=True,offset=3)
plt.tight_layout()
plt.xticks(bincenters_angle[::2],np.rad2deg(bincenters_angle[::2]))
plt.xlabel('Angle (deg)')
plt.ylabel('Mean Correlation, surround')
plt.tight_layout()
my_savefig(plt.gcf(),savedir,'Tuning_Threshold_%ddeg_%s_mean' % (deltaori, params['corr_type']))

#%% 
plt.figure(figsize=panel_figsize())
plt.plot(tuned_thrs,csi_surr_mean_thrs[:,0,0,0])
plt.xticks(tuned_thrs)
plt.xlabel('Tuning Threshold (tuning variance)')
plt.ylabel('CSI surround (45 deg delta ori)')
plt.ylim([-1,1])
sns.despine(fig=plt.gcf(),top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(plt.gcf(),savedir,'CSI_Tuning_Threshold_%ddeg_%s' % (deltaori, params['corr_type']))

#%%
