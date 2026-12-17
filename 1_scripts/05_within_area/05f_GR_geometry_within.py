# -*- coding: utf-8 -*-
"""
Tuning-dependent RF geometry of within-area noise correlations in GR sessions (V1-V1 and PM-PM): 2D delta RF maps
rotated to the preferred orientation (collinear vs orthogonal axis), radial and angular profiles, RAI and CSI for
mean, positive and negative correlations, per delta ori, and the effect of temporal binning.
Data: the GR dataset (01a: tuning, layers, RFs) with the noise correlations (per direction, then averaged) and the pair
geometry precomputed by 01b (load_pairwise).
"""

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

from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir = pipeline_dir('05f_GR_geometry_within','out')

colors = [(0, 0, 0), (1, 0, 0), (1, 1, 1)] # first color is black, last is red
cm_red = LinearSegmentedColormap.from_list("Custom", colors, N=20)
colors = [(0, 0, 0), (0, 0, 1), (1, 1, 1)] # first color is black, last is red
cm_blue = LinearSegmentedColormap.from_list("Custom", colors, N=20)

#%% Load the GR dataset (01a: drift sessions excluded, tuning and layers assigned) and the noise correlations and
# pair geometry (01b). bin_corr_deltarf_ses takes the RFs from celldata and needs distmat_xy and delta_pref.
sessions, nSessions = load_dataset('dataset_GR_%s_2_all' % params['calciumversion'])
sessions            = load_pairwise(sessions, protocol='GR', corr_fields=[params['corr_type']],
                                    pair_fields=['delta_pref', 'distmat_xy'])

#%% ##############################################################################################################
# Rotated delta RF maps
# (from 06c_GR_collinear lines 421-552, restricted to within pairs)
# ##############################################################################################################
#%% 
######  ####### #######    #    ####### ####### ######        #    ######  #######    #     #####  
#     # #     #    #      # #      #    #       #     #      # #   #     # #         # #   #     # 
#     # #     #    #     #   #     #    #       #     #     #   #  #     # #        #   #  #       
######  #     #    #    #     #    #    #####   #     #    #     # ######  #####   #     #  #####  
#   #   #     #    #    #######    #    #       #     #    ####### #   #   #       #######       # 
#    #  #     #    #    #     #    #    #       #     #    #     # #    #  #       #     # #     # 
#     # #######    #    #     #    #    ####### ######     #     # #     # ####### #     #  #####  

#%% #########################################################################################
# Contrast: across areas
areapairs           = ['V1-V1', 'PM-PM']
layerpairs          = ' '
# layerpairs          = ['L2/3-L2/3']
projpairs           = ' '

deltaori            = None
tuned_thr           = 0.0  # local override of params['tuned_thr']
noise_thr           = 100  # local override of params['noise_thr']
min_counts          = 100  # local override of params['min_counts']

[bincenters_2d,bin_2d_mean_ses,bin_2d_count_ses,bin_dist_mean_ses,bin_dist_count_ses,bincenters_dist,
bin_angle_cent_mean_ses,bin_angle_cent_count_ses,bin_angle_surr_mean_ses,
bin_angle_surr_count_ses,bincenters_angle] = bin_corr_deltarf_ses(sessions,method='mean',areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                            corr_type=params['corr_type'],binresolution=5,rotate_prefori=params['rotate_prefori'],
                            r2_thr=params['r2_thr'],
                            deltaori=deltaori,rf_type=params['rf_type'],noise_thr=noise_thr,tuned_thr=tuned_thr)

[bincenters_2d,bin_2d_posf_ses,bin_2d_count_ses,bin_dist_posf_ses,bin_dist_count_ses,bincenters_dist,
bin_angle_cent_posf_ses,bin_angle_cent_count_ses,bin_angle_surr_posf_ses,
bin_angle_surr_count_ses,bincenters_angle] = bin_corr_deltarf_ses(sessions,method='frac',filtersign='pos',
                            areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                            corr_type=params['corr_type'],binresolution=5,rotate_prefori=params['rotate_prefori'],corr_thr=params['corr_thr'],
                            r2_thr=params['r2_thr'],
                            deltaori=deltaori,rf_type=params['rf_type'],noise_thr=noise_thr,tuned_thr=tuned_thr)

[bincenters_2d,bin_2d_negf_ses,bin_2d_count_ses,bin_dist_negf_ses,bin_dist_count_ses,bincenters_dist,
bin_angle_cent_negf_ses,bin_angle_cent_count_ses,bin_angle_surr_negf_ses,
bin_angle_surr_count_ses,bincenters_angle] = bin_corr_deltarf_ses(sessions,method='frac',filtersign='neg',
                            areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                            corr_type=params['corr_type'],binresolution=5,rotate_prefori=params['rotate_prefori'],corr_thr=params['corr_thr'],
                            r2_thr=params['r2_thr'],
                            deltaori=deltaori,rf_type=params['rf_type'],noise_thr=noise_thr,tuned_thr=tuned_thr)

#%% Take the (weighted) mean across sessions:
bin_2d_mean = nanweightedaverage(bin_2d_mean_ses,weights=bin_2d_count_ses,axis=0)
bin_2d_count = np.nansum(bin_2d_count_ses,axis=0)

#Huge difference! 
bin_dist_count = np.nansum(bin_dist_count_ses,axis=0)
bin_dist_mean = np.nanmean(bin_dist_mean_ses,axis=0)
bin_dist_posf = np.nanmean(bin_dist_posf_ses,axis=0)
bin_dist_negf = np.nanmean(bin_dist_negf_ses,axis=0)

bin_2d_count = np.nansum(bin_2d_count_ses,axis=0)
bin_2d_mean = np.nanmean(bin_2d_mean_ses,axis=0)
bin_2d_posf = np.nanmean(bin_2d_posf_ses,axis=0)
bin_2d_negf = np.nanmean(bin_2d_negf_ses,axis=0)

bin_angle_cent_count = np.nansum(bin_angle_cent_count_ses,axis=0)
bin_angle_cent_mean = np.nanmean(bin_angle_cent_mean_ses,axis=0)
bin_angle_cent_posf = np.nanmean(bin_angle_cent_posf_ses,axis=0)
bin_angle_cent_negf = np.nanmean(bin_angle_cent_negf_ses,axis=0)

bin_angle_surr_count = np.nansum(bin_angle_surr_count_ses,axis=0)
bin_angle_surr_mean = np.nanmean(bin_angle_surr_mean_ses,axis=0)
bin_angle_surr_posf = np.nanmean(bin_angle_surr_posf_ses,axis=0)
bin_angle_surr_negf = np.nanmean(bin_angle_surr_negf_ses,axis=0)

#%% Compute collinear selectivity index:
csi_cent_mean =  collinear_selectivity_index(bin_angle_cent_mean,bincenters_angle)
csi_surr_mean =  collinear_selectivity_index(bin_angle_surr_mean,bincenters_angle)    

csi_cent_posf =  collinear_selectivity_index(bin_angle_cent_posf,bincenters_angle)
csi_surr_posf =  collinear_selectivity_index(bin_angle_surr_posf,bincenters_angle)

csi_cent_negf =  collinear_selectivity_index(bin_angle_cent_negf,bincenters_angle)
csi_surr_negf =  collinear_selectivity_index(bin_angle_surr_negf,bincenters_angle)

#%% Show spatial maps for the mean correlation
fig = plot_2D_mean_corr(bin_2d_mean,bin_2d_count,bincenters_2d,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=params['centerthr'],min_counts=min_counts,gaussian_sigma=params['gaussian_sigma'],cmap='magma')
# fig.savefig(os.path.join(savedir,'Rotated_DeltaRF_2D_areas_%s_mean' % (params['corr_type']) + '.png'), format = 'png')

#%% Show spatial maps for the fraction positive
fig = plot_2D_mean_corr(bin_2d_posf,bin_2d_count,bincenters_2d,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=params['centerthr'],min_counts=min_counts,gaussian_sigma=params['gaussian_sigma'],cmap=cm_red)
# fig.savefig(os.path.join(savedir,'Rotated_DeltaRF_2D_areas_%s_posf' % (params['corr_type']) + '.png'), format = 'png')

#%% Show spatial maps for the fraction negative
fig = plot_2D_mean_corr(bin_2d_negf,bin_2d_count,bincenters_2d,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=params['centerthr'],min_counts=min_counts,gaussian_sigma=params['gaussian_sigma'],cmap=cm_blue)
# fig.savefig(os.path.join(savedir,'Rotated_DeltaRF_2D_areas_%s_negf' % (params['corr_type']) + '.png'), format = 'png')


#%% Plot radial tuning:
fig = plot_corr_radial_tuning_areas_mean(bincenters_dist,bin_dist_count,bin_dist_mean,areapairs,layerpairs,projpairs)
my_savefig(fig,savedir,'Rotated_RadialTuning_areas_%s_mean' % params['corr_type'])

fig = plot_corr_radial_tuning_areas_mean(bincenters_dist,bin_dist_count,bin_dist_posf,areapairs,layerpairs,projpairs)
my_savefig(fig,savedir,'Rotated_RadialTuning_areas_%s_posf' % params['corr_type'])

fig = plot_corr_radial_tuning_areas_mean(bincenters_dist,bin_dist_count,bin_dist_negf,areapairs,layerpairs,projpairs)
my_savefig(fig,savedir,'Rotated_RadialTuning_areas_%s_negf' % params['corr_type'])


#%% Plot angular tuning of the surround:
fig = plot_corr_angular_tuning(sessions,bin_angle_surr_mean,bin_angle_surr_count,
                               bincenters_angle,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Rotated_AngularTuning_areas_%s_mean' % params['corr_type'])

fig = plot_corr_angular_tuning(sessions,bin_angle_surr_posf,bin_angle_surr_count,
                               bincenters_angle,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Rotated_AngularTuning_areas_%s_posf' % params['corr_type'])

fig = plot_corr_angular_tuning(sessions,bin_angle_surr_negf,bin_angle_surr_count,
                               bincenters_angle,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Rotated_AngularTuning_areas_%s_negf' % params['corr_type'])








#%% ##############################################################################################################
# Per delta preferred orientation
# (from 06c_GR_collinear lines 894-1172, restricted to within pairs)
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

    sessions[ises].delta_pref = np.min(np.array([np.abs(dpref+360),np.abs(dpref-0),np.abs(dpref-360)]),axis=0)

deltaoris           = np.unique(sessions[0].delta_pref[~np.isnan(sessions[0].delta_pref)]).astype(float)
# deltaoris           = np.array([[0,30],[60,90]])

ndeltaoris          = len(deltaoris)

tuned_thr           = 0.01  # local override of params['tuned_thr'] (here a tuning_var threshold)

#Run function once to get dimensions of output data:
[bincenters_2d,bin_2d_mean_ses,bin_2d_count_ses,bin_dist_mean_ses,bin_dist_count_ses,bincenters_dist,
bin_angle_cent_mean_ses,bin_angle_cent_count_ses,bin_angle_surr_mean_ses,
bin_angle_surr_count_ses,bincenters_angle] = bin_corr_deltarf_ses(sessions,method='mean',areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                            corr_type=params['corr_type'],binresolution=params['binresolution'],rotate_prefori=params['rotate_prefori'],
                            r2_thr=1,deltaori=0,rf_type=params['rf_type'],noise_thr=params['noise_thr'],tuned_thr=tuned_thr)

#Init output arrays:
bin_2d_posf_oris_ses        = np.full((ndeltaoris,*np.shape(bin_2d_mean_ses)),np.nan)
bin_2d_negf_oris_ses        = np.full((ndeltaoris,*np.shape(bin_2d_mean_ses)),np.nan)

bin_dist_posf_oris_ses      = np.full((ndeltaoris,*np.shape(bin_dist_mean_ses)),np.nan)
bin_dist_negf_oris_ses      = np.full((ndeltaoris,*np.shape(bin_dist_mean_ses)),np.nan)

bin_angle_cent_posf_oris_ses      = np.full((ndeltaoris,*np.shape(bin_angle_cent_mean_ses)),np.nan)
bin_angle_cent_negf_oris_ses      = np.full((ndeltaoris,*np.shape(bin_angle_cent_mean_ses)),np.nan)

bin_angle_surr_posf_oris_ses      = np.full((ndeltaoris,*np.shape(bin_angle_surr_mean_ses)),np.nan)
bin_angle_surr_negf_oris_ses      = np.full((ndeltaoris,*np.shape(bin_angle_surr_mean_ses)),np.nan)

# all delta oris in one call per statistic (bin_corr_deltarf_ses deltaoris=): arrays (deltaoris, sessions, ...)
[_,bin_2d_mean_oris_ses,bin_2d_count_oris_ses,
 bin_dist_mean_oris_ses,bin_dist_count_oris_ses,_,
 bin_angle_cent_mean_oris_ses,bin_angle_cent_count_oris_ses,bin_angle_surr_mean_oris_ses,
 bin_angle_surr_count_oris_ses,_] = bin_corr_deltarf_ses(sessions,
                                                    method='mean',filtersign=None,areapairs=areapairs,layerpairs=layerpairs,normalize=True,
                                                    projpairs=projpairs,corr_type=params['corr_type'],binresolution=params['binresolution'],rotate_prefori=params['rotate_prefori'],
                                                    r2_thr=params['r2_thr'],deltaoris=deltaoris,rf_type=params['rf_type'],noise_thr=params['noise_thr'],tuned_thr=tuned_thr)
    
    # [_,bin_2d_posf_oris_ses[idOri,:,:,:,:,:],_,
    #  bin_dist_posf_oris_ses[idOri,:,:,:,:],_,_,
    #  bin_angle_cent_posf_oris_ses[idOri,:,:,:,:],_,
    #  bin_angle_surr_posf_oris_ses[idOri,:,:,:,:],_,_] = bin_corr_deltarf_ses(sessions,method='frac',filtersign='pos',
    #                                                 areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,corr_type=params['corr_type'],
    #                                                 binresolution=params['binresolution'],rotate_prefori=params['rotate_prefori'],corr_thr=params['corr_thr'],
    #                                                 r2_thr=params['r2_thr'],deltaori=deltaori,rf_type=params['rf_type'],noise_thr=params['noise_thr'],tuned_thr=tuned_thr)
    
    # [_,bin_2d_negf_oris_ses[idOri,:,:,:,:,:],_,
    #  bin_dist_negf_oris_ses[idOri,:,:,:,:],_,_,
    #  bin_angle_cent_negf_oris_ses[idOri,:,:,:,:],_,
    #  bin_angle_surr_negf_oris_ses[idOri,:,:,:,:],_,_] = bin_corr_deltarf_ses(sessions,method='frac',filtersign='neg',
    #                                                 areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,corr_type=params['corr_type'],
    #                                                 binresolution=params['binresolution'],rotate_prefori=params['rotate_prefori'],corr_thr=params['corr_thr'],
    #                                                 r2_thr=params['r2_thr'],deltaori=deltaori,rf_type=params['rf_type'],noise_thr=params['noise_thr'],tuned_thr=tuned_thr)

#%%
deltaoris           = np.array([0,90])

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
gaussian_sigma = 1.2  # local override of params['gaussian_sigma']
min_counts = 1000  # local override of params['min_counts']

#%% Show spatial maps per delta ori for the mean correlation
fig = plot_2D_mean_corr_dori(bin_2d_mean_oris,bin_2d_count_oris,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=params['centerthr'],min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap='magma')
# fig.savefig(os.path.join(savedir,'Collinear_DeltaRF_2D_areas_GR%dsessions_%s_mean' % (nSessions,params['corr_type']) + '.png'), format = 'png')

#%% Show angular tuning of center area (matched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_cent_mean_oris,bin_angle_cent_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Cent_areas_%s_mean' % (params['corr_type']) + '.png'), format = 'png')

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_mean_oris,bin_angle_surr_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Surr_areas_%s_mean' % (params['corr_type']) + '.png'), format = 'png')

#%% Show radial tuning for each delta ori:
fig = plot_corr_radial_tuning_dori(bincenters_dist,bin_dist_count_oris,bin_dist_mean_oris,deltaoris,	
                           areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Radial_Tuning_areas_%s_mean' % (params['corr_type']) + '.png'), format = 'png')



#%% Show spatial maps per delta ori for the fraction positive 
fig = plot_2D_mean_corr_dori(bin_2d_posf_oris,bin_2d_count_oris,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=params['centerthr'],min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap=cm_red)
my_savefig(fig,savedir,'Collinear_DeltaRF_2D_areas_GR%dsessions_%s_posf' % (nSessions, params['corr_type']))

#%% Show angular tuning of center area (matched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_cent_posf_oris,bin_angle_cent_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Collinear_Tuning_Cent_areas_GR%dsessions_%s_posf' % (nSessions, params['corr_type']))

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_posf_oris,bin_angle_surr_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Collinear_Tuning_Surr_areas_GR%dsessions_%s_posf' % (nSessions, params['corr_type']))

#%% Show radial tuning for each delta ori:
fig = plot_corr_radial_tuning_dori(bincenters_dist,bin_dist_count_oris,bin_dist_posf_oris,deltaoris,	
                           areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Collinear_Radial_Tuning_areas_GR%dsessions_%s_posf' % (nSessions, params['corr_type']))

#%% Show spatial maps per delta ori for the fraction negative 
fig = plot_2D_mean_corr_dori(bin_2d_negf_oris,bin_2d_count_oris,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=params['centerthr'],min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap=cm_blue)
my_savefig(fig,savedir,'Collinear_DeltaRF_2D_areas_GR%dsessions_%s_negf' % (nSessions, params['corr_type']))

# #%% Show angular tuning of center area (matched RF) for each delta ori:
# fig = plot_corr_angular_tuning_dori(bin_angle_cent_negf_oris,bin_angle_cent_count_oris,bincenters_angle,
#             deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Cent_areas_GR%dsessions_%s_negf' % (nSessions,params['corr_type']) + '.png'), format = 'png')

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_negf_oris,bin_angle_surr_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Collinear_Tuning_Surr_areas_GR%dsessions_%s_negf' % (nSessions, params['corr_type']))

#%% Show radial tuning for each delta ori:
fig = plot_corr_radial_tuning_dori(bincenters_dist,bin_dist_count_oris,bin_dist_negf_oris,deltaoris,	
                           areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Collinear_Radial_Tuning_areas_GR%dsessions_%s_negf' % (nSessions, params['corr_type']))


#%% Compute collinear selectivity index:
# csi_cent_mean_oris =  collinear_selectivity_index(bin_angle_cent_mean_oris_ses,bincenters_angle)
csi_surr_mean_oris =  collinear_selectivity_index(bin_angle_surr_mean_oris_ses,bincenters_angle,bin_angle_surr_count_oris_ses,min_counts=min_counts)    

# csi_cent_posf_oris =  collinear_selectivity_index(bin_angle_cent_posf_oris_ses,bincenters_angle)
csi_surr_posf_oris =  collinear_selectivity_index(bin_angle_surr_posf_oris_ses,bincenters_angle,bin_angle_surr_count_oris_ses,min_counts=min_counts)

# csi_cent_negf_oris =  collinear_selectivity_index(bin_angle_cent_negf_oris_ses,bincenters_angle)
csi_surr_negf_oris =  collinear_selectivity_index(bin_angle_surr_negf_oris_ses,bincenters_angle,bin_angle_surr_count_oris_ses,min_counts=min_counts)

# Plot the CSI values as function of delta ori for the three different areapairs
fig = plot_csi_deltaori_areas_ses(csi_surr_mean_oris,csi_surr_posf_oris,csi_surr_negf_oris,deltaoris,areapairs)

#%% Compute collinear selectivity index:
# csi_cent_mean_oris =  collinear_selectivity_index(bin_angle_cent_mean_oris,bincenters_angle)
csi_surr_mean_oris =  collinear_selectivity_index(bin_angle_surr_mean_oris,bincenters_angle,bin_angle_surr_count_oris,min_counts=min_counts)    

# csi_cent_posf_oris =  collinear_selectivity_index(bin_angle_cent_posf_oris,bincenters_angle)
csi_surr_posf_oris =  collinear_selectivity_index(bin_angle_surr_posf_oris,bincenters_angle,bin_angle_surr_count_oris,min_counts=min_counts)

# csi_cent_negf_oris =  collinear_selectivity_index(bin_angle_cent_negf_oris,bincenters_angle)
csi_surr_negf_oris =  collinear_selectivity_index(bin_angle_surr_negf_oris,bincenters_angle,bin_angle_surr_count_oris,min_counts=min_counts)

fig = plot_csi_deltaori_areas(csi_surr_mean_oris,csi_surr_posf_oris,csi_surr_negf_oris,deltaoris,areapairs)
# fig.savefig(os.path.join(savedir,'Collinear_CSI_Surr_areas_%s_SP' % (params['corr_type']) + '.png'), format = 'png')


# #%% Plot the CSI values as function of delta ori for the three different areapairs
# # fig = plot_csi_deltaori_areas(csi_cent_mean_oris,csi_cent_posf_oris,csi_cent_negf_oris,deltaoris,areapairs)
# # fig.savefig(os.path.join(savedir,'Collinear_CSI_Cent_areas_%s' % (nSessions,params['corr_type']) + '.png'), format = 'png')

# fig = plot_csi_deltaori_areas(csi_surr_mean_oris,csi_surr_posf_oris,csi_surr_negf_oris,deltaoris,areapairs)
# # fig.savefig(os.path.join(savedir,'Collinear_CSI_Surr_areas_GR%dsessions__%s' % (nSessions,params['corr_type']) + '.png'), format = 'png')

#%%
rai_mean_oris_ses  = retinotopic_alignment_index(bin_dist_mean_oris_ses,bincenters_dist,bin_dist_count_oris_ses,min_counts=min_counts,
                                                centerthr=params['centerthr'])
rai_posf_oris_ses  = retinotopic_alignment_index(bin_dist_posf_oris_ses,bincenters_dist,bin_dist_count_oris_ses,min_counts=min_counts,
                                                centerthr=params['centerthr'])
rai_negf_oris_ses  = retinotopic_alignment_index(bin_dist_negf_oris_ses,bincenters_dist,bin_dist_count_oris_ses,min_counts=min_counts,
                                                centerthr=params['centerthr'])
fig = plot_csi_deltaori_areas_ses(rai_mean_oris_ses,rai_posf_oris_ses,rai_negf_oris_ses,deltaoris,areapairs)

#%%
rai_mean_oris  = retinotopic_alignment_index(bin_dist_mean_oris,bincenters_dist,bin_dist_count_oris,min_counts=min_counts,
                                            centerthr=params['centerthr'])
rai_posf_oris  = retinotopic_alignment_index(bin_dist_posf_oris,bincenters_dist,bin_dist_count_oris,min_counts=min_counts,
                                            centerthr=params['centerthr'])
rai_negf_oris  = retinotopic_alignment_index(bin_dist_negf_oris,bincenters_dist,bin_dist_count_oris,min_counts=min_counts,
                                            centerthr=params['centerthr'])
fig = plot_csi_deltaori_areas(rai_mean_oris,rai_posf_oris,rai_negf_oris,deltaoris,areapairs)
# fig.savefig(os.path.join(savedir,'Radial_RAI_areas_%s_SP' % (params['corr_type']) + '.png'), format = 'png')




















#%% ##############################################################################################################
# Effect of temporal binning
# (from 06c_GR_collinear lines 1753-1855, restricted to within pairs)
# ##############################################################################################################
####### ### #     # #######    ######  ### #     # #     # ### #     #  #####  
   #     #  ##   ## #          #     #  #  ##    # ##    #  #  ##    # #     # 
   #     #  # # # # #          #     #  #  # #   # # #   #  #  # #   # #       
   #     #  #  #  # #####      ######   #  #  #  # #  #  #  #  #  #  # #  #### 
   #     #  #     # #          #     #  #  #   # # #   # #  #  #   # # #     # 
   #     #  #     # #          #     #  #  #    ## #    ##  #  #    ## #     # 
   #    ### #     # #######    ######  ### #     # #     # ### #     #  #####  

#%% Trace correlations at several bin widths need the raw traces, which the GR dataset does not keep:
for ises in range(nSessions):
    sessions[ises].load_data(load_behaviordata=False, load_calciumdata=True,calciumversion=params['calciumversion'])

#%% What is the effect of temporal binning on the orthogonal correlational structure?
# Loop over a few time bin widths + show spatial selectivity to see how effect depends
areapairs           = ['V1-V1', 'PM-PM']
layerpairs          = ' '
projpairs           = ' '

for ises in range(len(sessions)):
    dpref = np.subtract.outer(sessions[ises].celldata['pref_ori'].to_numpy(),sessions[ises].celldata['pref_ori'].to_numpy())
    sessions[ises].delta_pref = np.abs(np.mod(dpref,180))
    sessions[ises].delta_pref[dpref == 180] = 180

deltaori            = 0
corr_type           = 'trace_corr'  # local override of params['corr_type']
centerthr           = 15  # local override of params['centerthr']
tuned_thr           = 0  # local override of params['tuned_thr']

#Do for one session to get the dimensions: (data is discarded)
[bincenters_2d,bin_2d_mean,bin_2d_count,bin_dist_mean,bin_dist_count,bincenters_dist,
    bin_angle_cent_mean,bin_angle_cent_count,bin_angle_surr_mean,
    bin_angle_surr_count,bincenters_angle] = bin_corr_deltarf([sessions[0]],method='mean',areapairs=areapairs,
                                                              layerpairs=layerpairs,projpairs=projpairs,binresolution=5)

binwidths = np.array([1,2,3,5,10])*(1/sessions[0].sessiondata['fs'][0]).round(2)
ntimebins  = len(binwidths)

#Init output arrays:
bin_2d_mean_thrs        = np.empty((ntimebins,*np.shape(bin_2d_mean)))
bin_2d_count_thrs        = np.empty((ntimebins,*np.shape(bin_2d_mean)))

bin_dist_mean_thrs      = np.empty((ntimebins,*np.shape(bin_dist_mean)))
bin_dist_count_thrs     = np.empty((ntimebins,*np.shape(bin_dist_count)))

bin_angle_cent_mean_thrs      = np.empty((ntimebins,*np.shape(bin_angle_cent_mean)))
bin_angle_cent_count_thrs     = np.empty((ntimebins,*np.shape(bin_angle_cent_count)))

bin_angle_surr_mean_thrs      = np.empty((ntimebins,*np.shape(bin_angle_surr_mean)))
bin_angle_surr_count_thrs     = np.empty((ntimebins,*np.shape(bin_angle_surr_count)))

for ibin,binwidth in enumerate(binwidths):

    sessions = compute_trace_correlation(sessions,binwidth=binwidth,uppertriangular=False)

    [_,bin_2d_mean_thrs[ibin,:,:,:,:,:],bin_2d_count_thrs[ibin,:,:,:,:,:],
     bin_dist_mean_thrs[ibin,:,:,:,:],bin_dist_count_thrs[ibin,:,:,:],_,
     bin_angle_cent_mean_thrs[ibin,:,:,:,:],bin_angle_cent_count_thrs[ibin,:,:,:,:],
     bin_angle_surr_mean_thrs[ibin,:,:,:,:],bin_angle_surr_count_thrs[ibin,:,:,:,:],_] = bin_corr_deltarf(sessions,
                                                    method='mean',filtersign=None,areapairs=areapairs,layerpairs=layerpairs,
                                                    projpairs=projpairs,corr_type=corr_type,binresolution=5,rotate_prefori=params['rotate_prefori'],
                                                    deltaori=deltaori,rf_type=params['rf_type'],noise_thr=params['noise_thr'],tuned_thr=tuned_thr)

#%% Compute collinear selectivity index:
csi_cent_mean_thrs =  collinear_selectivity_index(bin_angle_cent_mean_thrs,bincenters_angle)
csi_surr_mean_thrs =  collinear_selectivity_index(bin_angle_surr_mean_thrs,bincenters_angle)   

#%% Show spatial maps per delta ori for the mean correlation
fig = plot_2D_mean_corr_dori(bin_2d_mean_thrs,bin_2d_count_thrs,bincenters_2d,binwidths,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=params['min_counts'],gaussian_sigma=1)
my_savefig(fig,savedir,'Time_Bins_%ddeg_%s_mean' % (deltaori, corr_type))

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
my_savefig(plt.gcf(),savedir,'Tuning_Threshold_%ddeg_%s_mean' % (deltaori, corr_type))

#%% 
plt.figure(figsize=panel_figsize())
plt.plot(tuned_thrs,csi_surr_mean_thrs[:,0,0,0])
plt.xticks(tuned_thrs)
plt.xlabel('Tuning Threshold (tuning variance)')
plt.ylabel('CSI surround (45 deg delta ori)')
plt.ylim([-1,1])
sns.despine(fig=plt.gcf(),top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(plt.gcf(),savedir,'CSI_Tuning_Threshold_%ddeg_%s' % (deltaori, corr_type))
