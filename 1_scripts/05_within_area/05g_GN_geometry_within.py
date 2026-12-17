# -*- coding: utf-8 -*-
"""
Tuning-dependent RF geometry of within-area noise correlations in GN sessions (V1-V1 and PM-PM): rotated 2D delta
RF maps, radial and angular profiles and the collinear selectivity index per delta ori.
Data: the GN dataset (01a: tuning, layers, RFs) with the noise correlations (per orientation x speed condition, then
averaged) and the pair geometry precomputed by 01b (load_pairwise). GN tuning has 3 orientations (pref_ori 60 deg
apart) and tuning_var only (no OSI/gOSI).
"""


# TODO: 
# Make scripts load either GR or SP
# Separate one for GN with speed extent
# Make within and across areas separate code blocks
# Change all to 15 degrees radius for the center
# do not take (weighted) mean across sessions outside plotting script, but within
# Run on behaviorally predicted or unrelated activity
# Run with and without locomotion

#%% ###################################################
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.utils.plot_lib import panel_figsize, my_savefig
from rfgeometry.utils.corr_lib import *

protocol = 'GN'
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir = pipeline_dir('05g_GN_geometry_within','out',protocol)

colors = [(0, 0, 0), (1, 0, 0), (1, 1, 1)] # first color is black, last is red
cm_red = LinearSegmentedColormap.from_list("Custom", colors, N=20)
colors = [(0, 0, 0), (0, 0, 1), (1, 1, 1)] # first color is black, last is red
cm_blue = LinearSegmentedColormap.from_list("Custom", colors, N=20)

binresolution       = 5  # local override of params['binresolution']
gaussian_sigma      = 12 / binresolution  # 12 deg smoothing, in bins (local override of params['gaussian_sigma'])

#%% Load the GN dataset (01a: drift sessions excluded, tuning and layers assigned) and the noise correlations and
# pair geometry (01b). bin_corr_deltarf_ses takes the RFs from celldata and needs distmat_xy and delta_pref.
sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
sessions            = load_pairwise(sessions, protocol=protocol, corr_fields=[params['corr_type']],
                                    pair_fields=['delta_pref', 'distmat_xy'])

#%% ##############################################################################################################
# Per delta preferred orientation
# (from 06e_GN_collinear lines 337-560, restricted to within pairs)
# ##############################################################################################################
#%% 
######  ####### #       #######    #       ####### ######  ### 
#     # #       #          #      # #      #     # #     #  #  
#     # #       #          #     #   #     #     # #     #  #  
#     # #####   #          #    #     #    #     # ######   #  
#     # #       #          #    #######    #     # #   #    #  
#     # #       #          #    #     #    #     # #    #   #  
######  ####### #######    #    #     #    ####### #     # ### 

#%% Loop over all delta preferred orientations and store mean correlations as well as distribution of pos and neg correlations:
areapairs           = ['V1-V1', 'PM-PM']
# areapairs           = ['V1-V1']
layerpairs          = ' '
projpairs           = ' '

# deltaoris           = np.array([0,22.5,45,67.5,90])
for ises in range(len(sessions)):
    dpref = np.subtract.outer(sessions[ises].celldata['pref_ori'].to_numpy(),sessions[ises].celldata['pref_ori'].to_numpy())
    sessions[ises].delta_pref = np.min(np.array([np.abs(dpref+360),np.abs(dpref+180),np.abs(dpref-0),np.abs(dpref-180),np.abs(dpref-360)]),axis=0)
    # sessions[ises].delta_pref = np.min(np.array([np.abs(dpref+360),np.abs(dpref-0),np.abs(dpref-360)]),axis=0)
deltaoris           = np.unique(sessions[0].delta_pref[~np.isnan(sessions[0].delta_pref)]).astype(float)

for ises in range(len(sessions)):
    dpref = np.subtract.outer(sessions[ises].celldata['pref_ori'].to_numpy(),sessions[ises].celldata['pref_ori'].to_numpy())
    sessions[ises].delta_pref = np.min(np.array([np.abs(dpref+360),np.abs(dpref+180),np.abs(dpref-0),np.abs(dpref-180),np.abs(dpref-360)]),axis=0)
deltaoris           = np.array([[0,30],[60,90]])

ndeltaoris          = len(deltaoris)

noise_thr           = 100  # local override of params['noise_thr']
tuned_thr           = 0  # local override of params['tuned_thr']: GN has no gOSI (tuning_var only), so no tuning filter

# Run function once to get dimensions of output data:
[bincenters_2d,bin_2d_mean_ses,bin_2d_count_ses,bin_dist_mean_ses,bin_dist_count_ses,bincenters_dist,
bin_angle_cent_mean_ses,bin_angle_cent_count_ses,bin_angle_surr_mean_ses,
bin_angle_surr_count_ses,bincenters_angle] = bin_corr_deltarf_ses(sessions,method='mean',areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                            corr_type=params['corr_type'],binresolution=binresolution,rotate_prefori=params['rotate_prefori'],
                            r2_thr=1,deltaori=None,rf_type=params['rf_type'],noise_thr=noise_thr,tuned_thr=tuned_thr)

#Init output arrays:




# all delta oris in one call per statistic (bin_corr_deltarf_ses deltaoris=): arrays (deltaoris, sessions, ...)
[_,bin_2d_mean_oris_ses,bin_2d_count_oris_ses,
 bin_dist_mean_oris_ses,bin_dist_count_oris_ses,_,
 bin_angle_cent_mean_oris_ses,bin_angle_cent_count_oris_ses,bin_angle_surr_mean_oris_ses,
 bin_angle_surr_count_oris_ses,_] = bin_corr_deltarf_ses(sessions,
                                                    method='mean',filtersign=None,areapairs=areapairs,layerpairs=layerpairs,
                                                    projpairs=projpairs,corr_type=params['corr_type'],binresolution=binresolution,rotate_prefori=params['rotate_prefori'],
                                                    r2_thr=params['r2_thr'],deltaoris=deltaoris,rf_type=params['rf_type'],noise_thr=noise_thr,tuned_thr=tuned_thr)

[_,bin_2d_posf_oris_ses,_,
 bin_dist_posf_oris_ses,_,_,
 bin_angle_cent_posf_oris_ses,_,bin_angle_surr_posf_oris_ses,
 _,_] = bin_corr_deltarf_ses(sessions,method='frac',filtersign='pos',
                                                    areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,corr_type=params['corr_type'],
                                                    binresolution=binresolution,rotate_prefori=params['rotate_prefori'],corr_thr=params['corr_thr'],
                                                    r2_thr=params['r2_thr'],deltaoris=deltaoris,rf_type=params['rf_type'],noise_thr=noise_thr,tuned_thr=tuned_thr)

[_,bin_2d_negf_oris_ses,_,
 bin_dist_negf_oris_ses,_,_,
 bin_angle_cent_negf_oris_ses,_,bin_angle_surr_negf_oris_ses,
 _,_] = bin_corr_deltarf_ses(sessions,method='frac',filtersign='neg',
                                                    areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,corr_type=params['corr_type'],
                                                    binresolution=binresolution,rotate_prefori=params['rotate_prefori'],corr_thr=params['corr_thr'],
                                                    r2_thr=params['r2_thr'],deltaoris=deltaoris,rf_type=params['rf_type'],noise_thr=noise_thr,tuned_thr=tuned_thr)
    
#%%
deltaoris           = np.array([0,90])

#%%
bin_2d_posf_oris_ses[np.isinf(bin_2d_posf_oris_ses)] = np.nan
bin_2d_negf_oris_ses[np.isinf(bin_2d_negf_oris_ses)] = np.nan

#%% Compute mean over sessions for each orientation
bin_2d_count_oris = np.nansum(bin_2d_count_oris_ses,1)
bin_2d_mean_oris = np.nanmean(bin_2d_mean_oris_ses,1)
bin_2d_posf_oris = np.nanmean(bin_2d_posf_oris_ses,1)
bin_2d_negf_oris = np.nanmean(bin_2d_negf_oris_ses,1)

bin_dist_count_oris = np.nansum(bin_dist_count_oris_ses,1)
bin_dist_mean_oris = np.nanmean(bin_dist_mean_oris_ses,1)
bin_dist_posf_oris = np.nanmean(bin_dist_posf_oris_ses,1)
bin_dist_negf_oris = np.nanmean(bin_dist_negf_oris_ses,1)

bin_angle_cent_count_oris = np.nansum(bin_angle_cent_count_oris_ses,1)
bin_angle_cent_mean_oris = np.nanmean(bin_angle_cent_mean_oris_ses,1)
bin_angle_cent_posf_oris = np.nanmean(bin_angle_cent_posf_oris_ses,1)    
bin_angle_cent_negf_oris = np.nanmean(bin_angle_cent_negf_oris_ses,1)

bin_angle_surr_count_oris = np.nansum(bin_angle_surr_count_oris_ses,1)
bin_angle_surr_mean_oris = np.nanmean(bin_angle_surr_mean_oris_ses,1)
bin_angle_surr_posf_oris = np.nanmean(bin_angle_surr_posf_oris_ses,1)    
bin_angle_surr_negf_oris = np.nanmean(bin_angle_surr_negf_oris_ses,1)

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
min_counts = 250  # local override of params['min_counts']

#%% Show spatial maps per delta ori for the mean correlation
fig = plot_2D_mean_corr_dori(bin_2d_mean_oris,bin_2d_count_oris,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        centerthr=15,projpairs=projpairs,min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap='magma')
my_savefig(fig,savedir,'Collinear_DeltaRF_2D_areas_%s_%dsessions_%s_mean' % (protocol, nSessions, params['corr_type']))

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_mean_oris,bin_angle_surr_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Collinear_Tuning_Surr_areas_%s_%s_%dsessions_mean' % (protocol, params['corr_type'], nSessions))

#%% Show radial tuning for each delta ori:
fig = plot_corr_radial_tuning_dori(bincenters_dist,bin_dist_count_oris,bin_dist_mean_oris,deltaoris,	
                           areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Radial_Tuning_areas_%s_%s_%dsessions_mean' % (protocol, params['corr_type'], nSessions))

#%% Show spatial maps per delta ori for the fraction positive 
fig = plot_2D_mean_corr_dori(bin_2d_posf_oris,bin_2d_count_oris,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap=cm_red)
my_savefig(fig,savedir,'Collinear_DeltaRF_2D_areas_%s_%dsessions_%s_posf' % (protocol, nSessions, params['corr_type']))

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_posf_oris,bin_angle_surr_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Collinear_Tuning_Surr_areas_%s_%s_%dsessions_posf' % (protocol, params['corr_type'], nSessions))
# 
#%% Show radial tuning for each delta ori:
fig = plot_corr_radial_tuning_dori(bincenters_dist,bin_dist_count_oris,bin_dist_posf_oris,deltaoris,	
                           areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Radial_Tuning_areas_%s_%s_%dsessions_posf' % (protocol, params['corr_type'], nSessions))

#%% Show spatial maps per delta ori for the fraction negative 
fig = plot_2D_mean_corr_dori(bin_2d_negf_oris,bin_2d_count_oris,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap=cm_blue)
my_savefig(fig,savedir,'Collinear_DeltaRF_2D_areas_%s_%dsessions_%s_negf' % (protocol, nSessions, params['corr_type']))

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_negf_oris,bin_angle_surr_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Collinear_Tuning_Surr_areas_%s_%s_%dsessions_negf' % (protocol, params['corr_type'], nSessions))

#%% Show radial tuning for each delta ori:
fig = plot_corr_radial_tuning_dori(bincenters_dist,bin_dist_count_oris,bin_dist_negf_oris,deltaoris,	
                           areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Radial_Tuning_areas_%s_%s_%dsessions_negf' % (protocol, params['corr_type'], nSessions))

#%%
min_counts = 250  # local override of params['min_counts']
centerthr = 15  # local override of params['centerthr']
rai_mean_oris_ses  = retinotopic_alignment_index(bin_dist_mean_oris_ses,bincenters_dist,bin_dist_count_oris_ses,min_counts=min_counts,centerthr=centerthr)
rai_posf_oris_ses  = retinotopic_alignment_index(bin_dist_posf_oris_ses,bincenters_dist,bin_dist_count_oris_ses,min_counts=min_counts,centerthr=centerthr)
rai_negf_oris_ses  = retinotopic_alignment_index(bin_dist_negf_oris_ses,bincenters_dist,bin_dist_count_oris_ses,min_counts=min_counts,centerthr=centerthr)
fig = plot_csi_deltaori_areas_ses(rai_mean_oris_ses,rai_posf_oris_ses,rai_negf_oris_ses,deltaoris,areapairs)
my_savefig(fig,savedir,'RAI_areas_%s_%s_%dsessions' % (protocol, params['corr_type'], nSessions))

#%% Compute collinear selectivity index:
min_counts = 250  # local override of params['min_counts']
csi_surr_mean_oris =  collinear_selectivity_index(bin_angle_surr_mean_oris_ses,bincenters_angle,bin_angle_surr_count_oris_ses,min_counts=min_counts)    
csi_surr_posf_oris =  collinear_selectivity_index(bin_angle_surr_posf_oris_ses,bincenters_angle,bin_angle_surr_count_oris_ses,min_counts=min_counts)  
csi_surr_negf_oris =  collinear_selectivity_index(bin_angle_surr_negf_oris_ses,bincenters_angle,bin_angle_surr_count_oris_ses,min_counts=min_counts)  

# Plot the CSI values as function of delta ori for the three different areapairs
fig = plot_csi_deltaori_areas_ses(csi_surr_mean_oris,csi_surr_posf_oris,csi_surr_negf_oris,deltaoris,areapairs)
# fig = plot_csi_deltaori_areas_ses(csi_surr_mean_oris,csi_surr_posf_oris,csi_surr_negf_oris,deltaoris,areapairs)
my_savefig(fig,savedir,'CSI_areas_%s_%s_%dsessions' % (protocol, params['corr_type'], nSessions))


     #    ####### ######  ###    ######  ######  #######       #  #####  
     #    #     # #     #  #     #     # #     # #     #       # #     # 
     #    #     # #     #  #     #     # #     # #     #       # #       
######    #     # ######   #     ######  ######  #     #       #  #####  
#    #    #     # #   #    #     #       #   #   #     # #     #       # 
#    #    #     # #    #   #     #       #    #  #     # #     # #     # 
######    ####### #     # ###    #       #     # #######  #####   #####  
