# -*- coding: utf-8 -*-
"""
Tuning-dependent RF geometry of across-area noise correlations in GN sessions (V1-PM and PM-V1): rotated 2D delta
RF maps, radial and angular profiles and the collinear selectivity index per delta ori.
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

from rfgeometry.loaddata.session_info import filter_sessions
from rfgeometry.utils.plot_lib import panel_figsize, my_savefig
from rfgeometry.utils.corr_lib import *
from rfgeometry.utils.tuning import compute_tuning_wrapper,ori_remapping
from rfgeometry.utils.layer_lib import assign_layer2

protocol = 'GN'   # the old 06e_GN_collinear set 'SP' here, loading SP sessions
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir = pipeline_dir('06e_GN_geometry_across','out',protocol)

colors = [(0, 0, 0), (1, 0, 0), (1, 1, 1)] # first color is black, last is red
cm_red = LinearSegmentedColormap.from_list("Custom", colors, N=20)
colors = [(0, 0, 0), (0, 0, 1), (1, 1, 1)] # first color is black, last is red
cm_blue = LinearSegmentedColormap.from_list("Custom", colors, N=20)

gaussian_sigma      = 12 #in degrees (local override of params['gaussian_sigma'])
binresolution       = 5  # local override of params['binresolution']
gaussian_sigma      = gaussian_sigma / binresolution
# protocol = 'GN'

#%% #############################################################################
# session_list        = np.array([['LPE12223_2024_06_08']])
# sessions,nSessions   = filter_sessions(protocols = ['GR','GN'],only_session_id=session_list)

#%% Load all sessions from certain protocols: 
# sessions,nSessions   = filter_sessions(protocols = ['SP','GR','IM','GN','RF'],filter_areas=['V1','PM']) 
sessions,nSessions   = filter_sessions(protocols = [protocol],filter_areas=['V1','PM'],session_rf=True) 

#%% Remove two sessions with too much drift in them:
sessiondata         = pd.concat([ses.sessiondata for ses in sessions]).reset_index(drop=True)
sessions_in_list    = np.where(~sessiondata['session_id'].isin(params['exclude_sessions_drift']))[0]
sessions            = [sessions[i] for i in sessions_in_list]
nSessions           = len(sessions)

#%%  Load data properly:      
# calciumversion = 'deconv'
calciumversion = params['calciumversion']

for ises in range(nSessions):
    # sessions[ises].load_data(load_behaviordata=False, load_calciumdata=True,calciumversion='dF')
    sessions[ises].load_respmat(load_behaviordata=True, load_calciumdata=True,load_videodata=True,
                                calciumversion=calciumversion,keepraw=False)

#%%
sessions = ori_remapping(sessions)

#%% ########################### Compute tuning metrics: ###################################
sessions = compute_tuning_wrapper(sessions)

#%% ########################## Compute signal and noise correlations: ###################################
# sessions = compute_signal_noise_correlation(sessions,uppertriangular=False)
sessions = compute_signal_noise_correlation(sessions,uppertriangular=False,filter_stationary=True)
# sessions = compute_signal_noise_correlation(sessions,uppertriangular=False,remove_method='GM')

#%% ##################### Compute pairwise neuronal distances: ##############################
sessions = compute_pairwise_anatomical_distance(sessions)

#%%  #assign arealayerlabel
for ises in range(nSessions):   
    # sessions[ises].celldata = assign_layer(sessions[ises].celldata)
    # sessions[ises].celldata = assign_layer2(sessions[ises].celldata,splitdepth=250)
    sessions[ises].celldata = assign_layer2(sessions[ises].celldata,splitdepth=params['layer_splitdepth'])
    sessions[ises].celldata['arealayerlabel'] = sessions[ises].celldata['arealabel'] + sessions[ises].celldata['layer'] 
    sessions[ises].celldata['arealayer'] = sessions[ises].celldata['roi_name'] + sessions[ises].celldata['layer'] 


#%%
from sklearn.decomposition import FactorAnalysis as FA

areas = ['V1','PM']
n_components = 20
fa = FA(n_components=n_components)

# comps = np.array([0,1,2,3,4,5,6,7,8,9])
# comps = np.array([1,2,3,4,5,6,7,8])
comps = np.arange(1,n_components)
# comps = np.array(0,)
# comps = np.arange(2,n_components)

for ises,ses in tqdm(enumerate(sessions),total=nSessions,desc='Computing noise correlations'):
    
    [N,K]                           = np.shape(sessions[ises].respmat) #get dimensions of response matrix
    if sessions[ises].sessiondata['protocol'][0]=='GR':
        resp_meanori,respmat_res        = mean_resp_gr(sessions[ises])
    elif sessions[ises].sessiondata['protocol'][0]=='GN':
        resp_meanori,respmat_res        = mean_resp_gn(sessions[ises])

    # # Compute noise correlations from residuals:
    # data = zscore(respmat_res,axis=1)
    # sessions[ises].noise_corr       = np.corrcoef(data)
    # fa.fit(data.T)
    # data_T              = fa.transform(data.T)
    # data_hat            = np.dot(data_T[:,comps], fa.components_[comps,:]).T        # Reconstruct data
    # sessions[ises].noise_cov    = np.cov(data_hat)

    stims        = np.sort(sessions[ises].trialdata['stimCond'].unique())
    trial_stim   = sessions[ises].trialdata['stimCond']
    noise_corr  = np.empty((N,N,len(stims)))  
    noise_cov   = np.empty((N,N,len(stims))) 
    # nc_behavout = np.empty((N,N,len(stims)))  

    for i,stim in enumerate(stims):
        data                = zscore(respmat_res[:,trial_stim==stim],axis=1)

        noise_corr[:,:,i]   = np.corrcoef(data)

        for iarea,area in enumerate(areas):
            idx_N               = ses.celldata['roi_name']==area

            fa.fit(data[idx_N,:].T)
            data_T              = fa.transform(data[idx_N,:].T)
            data[idx_N,:]       = np.dot(data_T[:,comps], fa.components_[comps,:]).T        # Reconstruct data
        
        noise_cov[:,:,i]  = np.cov(data)

    sessions[ises].noise_corr       = np.mean(noise_corr,axis=2)
    sessions[ises].noise_cov        = np.mean(noise_cov,axis=2)
    # sessions[ises].nc_behavout      = np.mean(nc_behavout,axis=2)

#%% ##################### Compute pairwise receptive field distances: ##############################
# sessions = smooth_rf(sessions,radius=50,rf_type='Fneu',mincellsFneu=5)
# sessions = exclude_outlier_rf(sessions) 
# sessions = replace_smooth_with_Fsig(sessions) 



#%% ##############################################################################################################
# Per delta preferred orientation
# (from 06e_GN_collinear lines 337-560, restricted to across pairs)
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
areapairs           = ['V1-PM', 'PM-V1']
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

rotate_prefori      = params['rotate_prefori']
corr_type           = params['corr_type']
# corr_type           = 'trace_corr'
corr_thr            = params['corr_thr']
# 
# rf_type             = 'F'
rf_type             = params['rf_type']
# corr_type           = 'noise_cov'
# corr_type           = 'noise_corr'
noise_thr           = 100  # local override of params['noise_thr']
r2_thr              = params['r2_thr']
binresolution       = 5  # local override of params['binresolution']
tuned_thr           = params['tuned_thr']

# Run function once to get dimensions of output data:
[bincenters_2d,bin_2d_mean_ses,bin_2d_count_ses,bin_dist_mean_ses,bin_dist_count_ses,bincenters_dist,
bin_angle_cent_mean_ses,bin_angle_cent_count_ses,bin_angle_surr_mean_ses,
bin_angle_surr_count_ses,bincenters_angle] = bin_corr_deltarf_ses(sessions,method='mean',areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                            corr_type=corr_type,binresolution=binresolution,rotate_prefori=rotate_prefori,
                            r2_thr=1,deltaori=None,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)

#Init output arrays:
bin_2d_mean_oris_ses        = np.full((ndeltaoris,*np.shape(bin_2d_mean_ses)),np.nan)
bin_2d_posf_oris_ses        = np.full((ndeltaoris,*np.shape(bin_2d_mean_ses)),np.nan)
bin_2d_negf_oris_ses        = np.full((ndeltaoris,*np.shape(bin_2d_mean_ses)),np.nan)
bin_2d_count_oris_ses       = np.full((ndeltaoris,*np.shape(bin_2d_count_ses)),np.nan)

bin_dist_mean_oris_ses      = np.full((ndeltaoris,*np.shape(bin_dist_mean_ses)),np.nan)
bin_dist_posf_oris_ses      = np.full((ndeltaoris,*np.shape(bin_dist_mean_ses)),np.nan)
bin_dist_negf_oris_ses      = np.full((ndeltaoris,*np.shape(bin_dist_mean_ses)),np.nan)
bin_dist_count_oris_ses     = np.full((ndeltaoris,*np.shape(bin_dist_count_ses)),np.nan)

bin_angle_cent_mean_oris_ses      = np.full((ndeltaoris,*np.shape(bin_angle_cent_mean_ses)),np.nan)
bin_angle_cent_posf_oris_ses      = np.full((ndeltaoris,*np.shape(bin_angle_cent_mean_ses)),np.nan)
bin_angle_cent_negf_oris_ses      = np.full((ndeltaoris,*np.shape(bin_angle_cent_mean_ses)),np.nan)
bin_angle_cent_count_oris_ses     = np.full((ndeltaoris,*np.shape(bin_angle_cent_count_ses)),np.nan)

bin_angle_surr_mean_oris_ses      = np.full((ndeltaoris,*np.shape(bin_angle_surr_mean_ses)),np.nan)
bin_angle_surr_posf_oris_ses      = np.full((ndeltaoris,*np.shape(bin_angle_surr_mean_ses)),np.nan)
bin_angle_surr_negf_oris_ses      = np.full((ndeltaoris,*np.shape(bin_angle_surr_mean_ses)),np.nan)
bin_angle_surr_count_oris_ses     = np.full((ndeltaoris,*np.shape(bin_angle_surr_count_ses)),np.nan)

for idOri,deltaori in enumerate(deltaoris):
# for idOri,centerori in enumerate(centeroris):
    [_,bin_2d_mean_oris_ses[idOri,:,:,:,:,:],bin_2d_count_oris_ses[idOri,:,:,:,:,:],
     bin_dist_mean_oris_ses[idOri,:,:,:,:],bin_dist_count_oris_ses[idOri,:,:,:],_,
     bin_angle_cent_mean_oris_ses[idOri,:,:,:,:],bin_angle_cent_count_oris_ses[idOri,:,:,:,:],
     bin_angle_surr_mean_oris_ses[idOri,:,:,:,:],bin_angle_surr_count_oris_ses[idOri,:,:,:,:],_] = bin_corr_deltarf_ses(sessions,
                                                    method='mean',filtersign=None,areapairs=areapairs,layerpairs=layerpairs,
                                                    projpairs=projpairs,corr_type=corr_type,binresolution=binresolution,rotate_prefori=rotate_prefori,
                                                    r2_thr=r2_thr,deltaori=deltaori,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)
    
    [_,bin_2d_posf_oris_ses[idOri,:,:,:,:,:],_,
     bin_dist_posf_oris_ses[idOri,:,:,:,:],_,_,
     bin_angle_cent_posf_oris_ses[idOri,:,:,:,:],_,
     bin_angle_surr_posf_oris_ses[idOri,:,:,:,:],_,_] = bin_corr_deltarf_ses(sessions,method='frac',filtersign='pos',
                                                    areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,corr_type=corr_type,
                                                    binresolution=binresolution,rotate_prefori=rotate_prefori,corr_thr=corr_thr,
                                                    r2_thr=r2_thr,deltaori=deltaori,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)
    
    [_,bin_2d_negf_oris_ses[idOri,:,:,:,:,:],_,
     bin_dist_negf_oris_ses[idOri,:,:,:,:],_,_,
     bin_angle_cent_negf_oris_ses[idOri,:,:,:,:],_,
     bin_angle_surr_negf_oris_ses[idOri,:,:,:,:],_,_] = bin_corr_deltarf_ses(sessions,method='frac',filtersign='neg',
                                                    areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,corr_type=corr_type,
                                                    binresolution=binresolution,rotate_prefori=rotate_prefori,corr_thr=corr_thr,
                                                    r2_thr=r2_thr,deltaori=deltaori,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)
    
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
my_savefig(fig,savedir,'Collinear_DeltaRF_2D_areas_%s_%dsessions_%s_mean' % (protocol, nSessions, corr_type))

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_mean_oris,bin_angle_surr_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Collinear_Tuning_Surr_areas_%s_%s_%dsessions_mean' % (protocol, corr_type, nSessions))

#%% Show radial tuning for each delta ori:
fig = plot_corr_radial_tuning_dori(bincenters_dist,bin_dist_count_oris,bin_dist_mean_oris,deltaoris,	
                           areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Radial_Tuning_areas_%s_%s_%dsessions_mean' % (protocol, corr_type, nSessions))

#%% Show spatial maps per delta ori for the fraction positive 
fig = plot_2D_mean_corr_dori(bin_2d_posf_oris,bin_2d_count_oris,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap=cm_red)
my_savefig(fig,savedir,'Collinear_DeltaRF_2D_areas_%s_%dsessions_%s_posf' % (protocol, nSessions, corr_type))

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_posf_oris,bin_angle_surr_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Collinear_Tuning_Surr_areas_%s_%s_%dsessions_posf' % (protocol, corr_type, nSessions))
# 
#%% Show radial tuning for each delta ori:
fig = plot_corr_radial_tuning_dori(bincenters_dist,bin_dist_count_oris,bin_dist_posf_oris,deltaoris,	
                           areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Radial_Tuning_areas_%s_%s_%dsessions_posf' % (protocol, corr_type, nSessions))

#%% Show spatial maps per delta ori for the fraction negative 
fig = plot_2D_mean_corr_dori(bin_2d_negf_oris,bin_2d_count_oris,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap=cm_blue)
my_savefig(fig,savedir,'Collinear_DeltaRF_2D_areas_%s_%dsessions_%s_negf' % (protocol, nSessions, corr_type))

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_negf_oris,bin_angle_surr_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Collinear_Tuning_Surr_areas_%s_%s_%dsessions_negf' % (protocol, corr_type, nSessions))

#%% Show radial tuning for each delta ori:
fig = plot_corr_radial_tuning_dori(bincenters_dist,bin_dist_count_oris,bin_dist_negf_oris,deltaoris,	
                           areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Radial_Tuning_areas_%s_%s_%dsessions_negf' % (protocol, corr_type, nSessions))

#%%
min_counts = 250  # local override of params['min_counts']
centerthr = 15  # local override of params['centerthr']
rai_mean_oris_ses  = retinotopic_alignment_index(bin_dist_mean_oris_ses,bincenters_dist,bin_dist_count_oris_ses,min_counts=min_counts,centerthr=centerthr)
rai_posf_oris_ses  = retinotopic_alignment_index(bin_dist_posf_oris_ses,bincenters_dist,bin_dist_count_oris_ses,min_counts=min_counts,centerthr=centerthr)
rai_negf_oris_ses  = retinotopic_alignment_index(bin_dist_negf_oris_ses,bincenters_dist,bin_dist_count_oris_ses,min_counts=min_counts,centerthr=centerthr)
fig = plot_csi_deltaori_areas_ses(rai_mean_oris_ses,rai_posf_oris_ses,rai_negf_oris_ses,deltaoris,areapairs)
my_savefig(fig,savedir,'RAI_areas_%s_%s_%dsessions' % (protocol, corr_type, nSessions))

#%% Compute collinear selectivity index:
min_counts = 250  # local override of params['min_counts']
csi_surr_mean_oris =  collinear_selectivity_index(bin_angle_surr_mean_oris_ses,bincenters_angle,bin_angle_surr_count_oris_ses,min_counts=min_counts)    
csi_surr_posf_oris =  collinear_selectivity_index(bin_angle_surr_posf_oris_ses,bincenters_angle,bin_angle_surr_count_oris_ses,min_counts=min_counts)  
csi_surr_negf_oris =  collinear_selectivity_index(bin_angle_surr_negf_oris_ses,bincenters_angle,bin_angle_surr_count_oris_ses,min_counts=min_counts)  

# Plot the CSI values as function of delta ori for the three different areapairs
fig = plot_csi_deltaori_areas_ses(csi_surr_mean_oris,csi_surr_posf_oris,csi_surr_negf_oris,deltaoris,areapairs)
# fig = plot_csi_deltaori_areas_ses(csi_surr_mean_oris,csi_surr_posf_oris,csi_surr_negf_oris,deltaoris,areapairs)
my_savefig(fig,savedir,'CSI_areas_%s_%s_%dsessions' % (protocol, corr_type, nSessions))


     #    ####### ######  ###    ######  ######  #######       #  #####  
     #    #     # #     #  #     #     # #     # #     #       # #     # 
     #    #     # #     #  #     #     # #     # #     #       # #       
######    #     # ######   #     ######  ######  #     #       #  #####  
#    #    #     # #   #    #     #       #   #   #     # #     #       # 
#    #    #     # #    #   #     #       #    #  #     # #     # #     # 
######    ####### #     # ###    #       #     # #######  #####   #####  
