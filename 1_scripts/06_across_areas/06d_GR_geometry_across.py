# -*- coding: utf-8 -*-
"""
Tuning-dependent RF geometry of across-area noise correlations in GR sessions (V1-PM and PM-V1, directed: the
first area holds the rotated source neuron): rotated 2D delta RF maps, radial and angular profiles, RAI and CSI
for mean, positive and negative correlations, per center orientation and per delta ori, and controls for the
tuning threshold and the temporal binning.
"""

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

from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir = pipeline_dir('06d_GR_geometry_across','out')

colors = [(0, 0, 0), (1, 0, 0), (1, 1, 1)] # first color is black, last is red
cm_red = LinearSegmentedColormap.from_list("Custom", colors, N=20)
colors = [(0, 0, 0), (0, 0, 1), (1, 1, 1)] # first color is black, last is red
cm_blue = LinearSegmentedColormap.from_list("Custom", colors, N=20)

centerthr           = [15,15,15,15]  # local override of params['centerthr']
centerthr           = [params['centerthr']]*4
gaussian_sigma      = params['gaussian_sigma']

#%% #############################################################################

#%% Load all sessions from certain protocols: 
# sessions,nSessions   = filter_sessions(protocols = ['SP','GR','IM','GN','RF'],filter_areas=['V1','PM']) 
sessions,nSessions   = filter_sessions(protocols = ['GR'],filter_areas=['V1','PM'],session_rf=True) 
# sessions,nSessions   = filter_sessions(protocols = ['GR','GN'],filter_areas=['V1','PM'],session_rf=True) 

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
                                # calciumversion=calciumversion,keepraw=True)
                                # calciumversion=calciumversion,keepraw=True,filter_hp=0.01)
                                calciumversion=calciumversion,keepraw=False)
    
    # sessions[ises] = compute_trace_correlation([sessions[ises]],binwidth=0.5,uppertriangular=False)[0]
    # delattr(sessions[ises],'videodata')
    # delattr(sessions[ises],'behaviordata')
    # delattr(sessions[ises],'calciumdata')


#%%
sessions = ori_remapping(sessions)

#%% ########################### Compute tuning metrics: ###################################
sessions = compute_tuning_wrapper(sessions)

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
# Rotated delta RF maps
# (from 06c_GR_collinear lines 421-552, restricted to across pairs)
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
areapairs           = ['V1-PM', 'PM-V1']
layerpairs          = ' '
# layerpairs          = ['L2/3-L2/3']
projpairs           = ' '

deltaori            = None
rotate_prefori      = params['rotate_prefori']
# rf_type             = 'Fsmooth'
rf_type             = 'F'  # local override of params['rf_type']
corr_type           = params['corr_type']
# corr_type           = 'noise_cov'
# corr_type           = 'trace_corr'
tuned_thr           = 0.0  # local override of params['tuned_thr']
noise_thr           = 100  # local override of params['noise_thr']
min_counts          = 100  # local override of params['min_counts']
corr_thr            = params['corr_thr']
r2_thr              = params['r2_thr']

[bincenters_2d,bin_2d_mean_ses,bin_2d_count_ses,bin_dist_mean_ses,bin_dist_count_ses,bincenters_dist,
bin_angle_cent_mean_ses,bin_angle_cent_count_ses,bin_angle_surr_mean_ses,
bin_angle_surr_count_ses,bincenters_angle] = bin_corr_deltarf_ses(sessions,method='mean',areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                            corr_type=corr_type,binresolution=5,rotate_prefori=rotate_prefori,
                            r2_thr=r2_thr,
                            deltaori=deltaori,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)

[bincenters_2d,bin_2d_posf_ses,bin_2d_count_ses,bin_dist_posf_ses,bin_dist_count_ses,bincenters_dist,
bin_angle_cent_posf_ses,bin_angle_cent_count_ses,bin_angle_surr_posf_ses,
bin_angle_surr_count_ses,bincenters_angle] = bin_corr_deltarf_ses(sessions,method='frac',filtersign='pos',
                            areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                            corr_type=corr_type,binresolution=5,rotate_prefori=rotate_prefori,corr_thr=corr_thr,
                            r2_thr=r2_thr,
                            deltaori=deltaori,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)

[bincenters_2d,bin_2d_negf_ses,bin_2d_count_ses,bin_dist_negf_ses,bin_dist_count_ses,bincenters_dist,
bin_angle_cent_negf_ses,bin_angle_cent_count_ses,bin_angle_surr_negf_ses,
bin_angle_surr_count_ses,bincenters_angle] = bin_corr_deltarf_ses(sessions,method='frac',filtersign='neg',
                            areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                            corr_type=corr_type,binresolution=5,rotate_prefori=rotate_prefori,corr_thr=corr_thr,
                            r2_thr=r2_thr,
                            deltaori=deltaori,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)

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
                        projpairs=projpairs,centerthr=centerthr,min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap='magma')
# fig.savefig(os.path.join(savedir,'Rotated_DeltaRF_2D_areas_%s_mean' % (corr_type) + '.png'), format = 'png')

#%% Show spatial maps for the fraction positive
fig = plot_2D_mean_corr(bin_2d_posf,bin_2d_count,bincenters_2d,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap=cm_red)
# fig.savefig(os.path.join(savedir,'Rotated_DeltaRF_2D_areas_%s_posf' % (corr_type) + '.png'), format = 'png')

#%% Show spatial maps for the fraction negative
fig = plot_2D_mean_corr(bin_2d_negf,bin_2d_count,bincenters_2d,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap=cm_blue)
# fig.savefig(os.path.join(savedir,'Rotated_DeltaRF_2D_areas_%s_negf' % (corr_type) + '.png'), format = 'png')


#%% Plot radial tuning:
fig = plot_corr_radial_tuning_areas_mean(bincenters_dist,bin_dist_count,bin_dist_mean,areapairs,layerpairs,projpairs)
my_savefig(fig,savedir,'Rotated_RadialTuning_areas_%s_mean' % corr_type)

fig = plot_corr_radial_tuning_areas_mean(bincenters_dist,bin_dist_count,bin_dist_posf,areapairs,layerpairs,projpairs)
my_savefig(fig,savedir,'Rotated_RadialTuning_areas_%s_posf' % corr_type)

fig = plot_corr_radial_tuning_areas_mean(bincenters_dist,bin_dist_count,bin_dist_negf,areapairs,layerpairs,projpairs)
my_savefig(fig,savedir,'Rotated_RadialTuning_areas_%s_negf' % corr_type)


#%% Plot angular tuning of the surround:
fig = plot_corr_angular_tuning(sessions,bin_angle_surr_mean,bin_angle_surr_count,
                               bincenters_angle,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Rotated_AngularTuning_areas_%s_mean' % corr_type)

fig = plot_corr_angular_tuning(sessions,bin_angle_surr_posf,bin_angle_surr_count,
                               bincenters_angle,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Rotated_AngularTuning_areas_%s_posf' % corr_type)

fig = plot_corr_angular_tuning(sessions,bin_angle_surr_negf,bin_angle_surr_count,
                               bincenters_angle,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Rotated_AngularTuning_areas_%s_negf' % corr_type)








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

rf_type             = params['rf_type']
corr_type           = params['corr_type']
# corr_type           = 'trace_corr'
tuned_thr           = 0.01  # local override of params['tuned_thr']
noise_thr           = params['noise_thr']

# rf_type             = 'F'
# corr_type           = 'noise_cov'
# noise_thr           = 100
r2_thr              = params['r2_thr']
binresolution       = params['binresolution']
deltaori            = 0

[bincenters_2d,bin_2d_mean_ses,bin_2d_count_ses,bin_dist_mean_ses,bin_dist_count_ses,bincenters_dist,
bin_angle_cent_mean_ses,bin_angle_cent_count_ses,bin_angle_surr_mean_ses,
bin_angle_surr_count_ses,bincenters_angle] = bin_corr_deltarf_ses(sessions,method='mean',areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                            corr_type=corr_type,binresolution=binresolution,rotate_prefori=rotate_prefori,
                            r2_thr=1,deltaori=deltaori,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)

#Init output arrays:
bin_2d_mean_oris_ses        = np.full((ncenteroris,*np.shape(bin_2d_mean_ses)),np.nan)
bin_2d_posf_oris_ses        = np.full((ncenteroris,*np.shape(bin_2d_mean_ses)),np.nan)
bin_2d_negf_oris_ses        = np.full((ncenteroris,*np.shape(bin_2d_mean_ses)),np.nan)
bin_2d_count_oris_ses       = np.full((ncenteroris,*np.shape(bin_2d_count_ses)),np.nan)

bin_dist_mean_oris_ses      = np.full((ncenteroris,*np.shape(bin_dist_mean_ses)),np.nan)
bin_dist_posf_oris_ses      = np.full((ncenteroris,*np.shape(bin_dist_mean_ses)),np.nan)
bin_dist_negf_oris_ses      = np.full((ncenteroris,*np.shape(bin_dist_mean_ses)),np.nan)
bin_dist_count_oris_ses     = np.full((ncenteroris,*np.shape(bin_dist_count_ses)),np.nan)

bin_angle_cent_mean_oris_ses      = np.full((ncenteroris,*np.shape(bin_angle_cent_mean_ses)),np.nan)
bin_angle_cent_posf_oris_ses      = np.full((ncenteroris,*np.shape(bin_angle_cent_mean_ses)),np.nan)
bin_angle_cent_negf_oris_ses      = np.full((ncenteroris,*np.shape(bin_angle_cent_mean_ses)),np.nan)
bin_angle_cent_count_oris_ses     = np.full((ncenteroris,*np.shape(bin_angle_cent_count_ses)),np.nan)

bin_angle_surr_mean_oris_ses      = np.full((ncenteroris,*np.shape(bin_angle_surr_mean_ses)),np.nan)
bin_angle_surr_posf_oris_ses      = np.full((ncenteroris,*np.shape(bin_angle_surr_mean_ses)),np.nan)
bin_angle_surr_negf_oris_ses      = np.full((ncenteroris,*np.shape(bin_angle_surr_mean_ses)),np.nan)
bin_angle_surr_count_oris_ses     = np.full((ncenteroris,*np.shape(bin_angle_surr_count_ses)),np.nan)

for idOri,centerori in enumerate(centeroris):
    [_,bin_2d_mean_oris_ses[idOri,:,:,:,:,:],bin_2d_count_oris_ses[idOri,:,:,:,:,:],
     bin_dist_mean_oris_ses[idOri,:,:,:,:],bin_dist_count_oris_ses[idOri,:,:,:],_,
     bin_angle_cent_mean_oris_ses[idOri,:,:,:,:],bin_angle_cent_count_oris_ses[idOri,:,:,:,:],
     bin_angle_surr_mean_oris_ses[idOri,:,:,:,:],bin_angle_surr_count_oris_ses[idOri,:,:,:,:],_] = bin_corr_deltarf_ses(sessions,
                                                    method='mean',filtersign=None,areapairs=areapairs,layerpairs=layerpairs,deltaori=deltaori,
                                                    projpairs=projpairs,corr_type=corr_type,binresolution=binresolution,rotate_prefori=rotate_prefori,
                                                    r2_thr=r2_thr,centerori=centerori,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)
    
    # [_,bin_2d_posf_oris_ses[idOri,:,:,:,:,:],_,
    #  bin_dist_posf_oris_ses[idOri,:,:,:,:],_,_,
    #  bin_angle_cent_posf_oris_ses[idOri,:,:,:,:],_,
    #  bin_angle_surr_posf_oris_ses[idOri,:,:,:,:],_,_] = bin_corr_deltarf_ses(sessions,method='frac',filtersign='pos',
    #                                                 areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
    #                                                 corr_type=corr_type,binresolution=binresolution,rotate_prefori=rotate_prefori,centerori=centerori,
    #                                                 r2_thr=r2_thr,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)

    # [_,bin_2d_negf_oris_ses[idOri,:,:,:,:,:],_,
    #  bin_dist_negf_oris_ses[idOri,:,:,:,:],_,_,
    #  bin_angle_cent_negf_oris_ses[idOri,:,:,:,:],_,
    #  bin_angle_surr_negf_oris_ses[idOri,:,:,:,:],_,_] = bin_corr_deltarf_ses(sessions,method='frac',filtersign='neg',
    #                                                 areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
    #                                                 corr_type=corr_type,binresolution=binresolution,rotate_prefori=rotate_prefori,centerori=centerori,
    #                                                 r2_thr=r2_thr,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)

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
fig = plot_2D_mean_corr_dori(bin_2d_mean_oris,bin_2d_count_oris,bincenters_2d,centeroris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=0,gaussian_sigma=gaussian_sigma,cmap='magma')
# fig.savefig(os.path.join(savedir,'Collinear_DeltaRF_2D_perOri_%s_mean' % (corr_type) + '.png'), format = 'png')

#%% Show angular tuning of center area (matched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_cent_mean_oris,bin_angle_cent_count_oris,bincenters_angle,
            centeroris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Collinear_Tuning_Cent_perOri_%s_mean' % corr_type)

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_mean_oris,bin_angle_surr_count_oris,bincenters_angle,
            centeroris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Collinear_Tuning_Surr_perOri_%s_mean' % corr_type)

#%% Show spatial maps per delta ori for the fraction positive
fig = plot_2D_mean_corr_dori(bin_2d_posf_oris,bin_2d_count_oris,bincenters_2d,centeroris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=min_counts,gaussian_sigma=gaussian_sigma)
# fig.savefig(os.path.join(savedir,'Collinear_DeltaRF_2D_perOri_%s_posf' % (corr_type) + '.png'), format = 'png')

#%% Show angular tuning of center area (matched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_cent_posf_oris,bin_angle_cent_count_oris,bincenters_angle,
            centeroris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Cent_perOri_%s_posf' % (corr_type) + '.png'), format = 'png')

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_posf_oris,bin_angle_surr_count_oris,bincenters_angle,
            centeroris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Surr_perOri_%s_posf' % (corr_type) + '.png'), format = 'png')

#%% Show spatial maps per delta ori for the fraction negative:
fig = plot_2D_mean_corr_dori(bin_2d_negf_oris,bin_2d_count_oris,bincenters_2d,centeroris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=min_counts,gaussian_sigma=gaussian_sigma)
# fig.savefig(os.path.join(savedir,'Collinear_DeltaRF_2D_perOri_%s_negf' % (corr_type) + '.png'), format = 'png')

#%% Show angular tuning of center area (matched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_cent_negf_oris,bin_angle_cent_count_oris,bincenters_angle,
            centeroris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Cent_perOri_%s_negf' % (corr_type) + '.png'), format = 'png')

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_negf_oris,bin_angle_surr_count_oris,bincenters_angle,
            centeroris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Surr_perOri_%s_negf' % (corr_type) + '.png'), format = 'png')

#%% Plot the CSI values as function of delta ori for the three different areapairs
fig = plot_csi_deltaori_areas(csi_cent_mean_oris,csi_cent_posf_oris,csi_cent_negf_oris,centeroris,areapairs)
# fig.savefig(os.path.join(savedir,'Collinear_CSI_Cent_perOri_%s' % (corr_type) + '.png'), format = 'png')

fig = plot_csi_deltaori_areas(csi_surr_mean_oris,csi_surr_posf_oris,csi_surr_negf_oris,centeroris,areapairs)
# fig.savefig(os.path.join(savedir,'Collinear_CSI_Surr_areas_%s' % (corr_type) + '.png'), format = 'png')
















#%% ##############################################################################################################
# Per delta preferred orientation (all area pairs, across-area pairs kept)
# (from 06c_GR_collinear lines 894-1172, restricted to across pairs)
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

    sessions[ises].delta_pref = np.min(np.array([np.abs(dpref+360),np.abs(dpref-0),np.abs(dpref-360)]),axis=0)

deltaoris           = np.unique(sessions[0].delta_pref[~np.isnan(sessions[0].delta_pref)]).astype(float)
# deltaoris           = np.array([[0,30],[60,90]])

ndeltaoris          = len(deltaoris)

rotate_prefori      = params['rotate_prefori']
corr_type           = params['corr_type']
# corr_type           = 'trace_corr'
corr_thr            = params['corr_thr']

rf_type             = 'F'  # local override of params['rf_type']
rf_type             = params['rf_type']
# corr_type           = 'noise_cov'
# corr_type           = 'noise_corr'
noise_thr           = params['noise_thr']
r2_thr              = params['r2_thr']
binresolution       = params['binresolution']
tuned_thr           = 0.01  # local override of params['tuned_thr']

# tuned_thr           = 50 #percentile of neurons with gOSI values above this value that are included
# rf_type             = 'F'
# corr_type           = 'trace_corr'
# # corr_type           = 'noise_cov'
# noise_thr           = 20
# binresolution       = 10

#Run function once to get dimensions of output data:
[bincenters_2d,bin_2d_mean_ses,bin_2d_count_ses,bin_dist_mean_ses,bin_dist_count_ses,bincenters_dist,
bin_angle_cent_mean_ses,bin_angle_cent_count_ses,bin_angle_surr_mean_ses,
bin_angle_surr_count_ses,bincenters_angle] = bin_corr_deltarf_ses(sessions,method='mean',areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                            corr_type=corr_type,binresolution=binresolution,rotate_prefori=rotate_prefori,
                            r2_thr=1,deltaori=0,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)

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
                                                    method='mean',filtersign=None,areapairs=areapairs,layerpairs=layerpairs,normalize=True,
                                                    projpairs=projpairs,corr_type=corr_type,binresolution=binresolution,rotate_prefori=rotate_prefori,
                                                    r2_thr=r2_thr,deltaori=deltaori,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)
    
    # [_,bin_2d_posf_oris_ses[idOri,:,:,:,:,:],_,
    #  bin_dist_posf_oris_ses[idOri,:,:,:,:],_,_,
    #  bin_angle_cent_posf_oris_ses[idOri,:,:,:,:],_,
    #  bin_angle_surr_posf_oris_ses[idOri,:,:,:,:],_,_] = bin_corr_deltarf_ses(sessions,method='frac',filtersign='pos',
    #                                                 areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,corr_type=corr_type,
    #                                                 binresolution=binresolution,rotate_prefori=rotate_prefori,corr_thr=corr_thr,
    #                                                 r2_thr=r2_thr,deltaori=deltaori,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)
    
    # [_,bin_2d_negf_oris_ses[idOri,:,:,:,:,:],_,
    #  bin_dist_negf_oris_ses[idOri,:,:,:,:],_,_,
    #  bin_angle_cent_negf_oris_ses[idOri,:,:,:,:],_,
    #  bin_angle_surr_negf_oris_ses[idOri,:,:,:,:],_,_] = bin_corr_deltarf_ses(sessions,method='frac',filtersign='neg',
    #                                                 areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,corr_type=corr_type,
    #                                                 binresolution=binresolution,rotate_prefori=rotate_prefori,corr_thr=corr_thr,
    #                                                 r2_thr=r2_thr,deltaori=deltaori,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)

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
                        projpairs=projpairs,centerthr=centerthr,min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap='magma')
# fig.savefig(os.path.join(savedir,'Collinear_DeltaRF_2D_areas_GR%dsessions_%s_mean' % (nSessions,corr_type) + '.png'), format = 'png')

#%% Show angular tuning of center area (matched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_cent_mean_oris,bin_angle_cent_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Cent_areas_%s_mean' % (corr_type) + '.png'), format = 'png')

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_mean_oris,bin_angle_surr_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Surr_areas_%s_mean' % (corr_type) + '.png'), format = 'png')

#%% Show radial tuning for each delta ori:
fig = plot_corr_radial_tuning_dori(bincenters_dist,bin_dist_count_oris,bin_dist_mean_oris,deltaoris,	
                           areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Radial_Tuning_areas_%s_mean' % (corr_type) + '.png'), format = 'png')



#%% Show spatial maps per delta ori for the fraction positive 
fig = plot_2D_mean_corr_dori(bin_2d_posf_oris,bin_2d_count_oris,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap=cm_red)
my_savefig(fig,savedir,'Collinear_DeltaRF_2D_areas_GR%dsessions_%s_posf' % (nSessions, corr_type))

#%% Show angular tuning of center area (matched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_cent_posf_oris,bin_angle_cent_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Collinear_Tuning_Cent_areas_GR%dsessions_%s_posf' % (nSessions, corr_type))

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_posf_oris,bin_angle_surr_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Collinear_Tuning_Surr_areas_GR%dsessions_%s_posf' % (nSessions, corr_type))

#%% Show radial tuning for each delta ori:
fig = plot_corr_radial_tuning_dori(bincenters_dist,bin_dist_count_oris,bin_dist_posf_oris,deltaoris,	
                           areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Collinear_Radial_Tuning_areas_GR%dsessions_%s_posf' % (nSessions, corr_type))

#%% Show spatial maps per delta ori for the fraction negative 
fig = plot_2D_mean_corr_dori(bin_2d_negf_oris,bin_2d_count_oris,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap=cm_blue)
my_savefig(fig,savedir,'Collinear_DeltaRF_2D_areas_GR%dsessions_%s_negf' % (nSessions, corr_type))

# #%% Show angular tuning of center area (matched RF) for each delta ori:
# fig = plot_corr_angular_tuning_dori(bin_angle_cent_negf_oris,bin_angle_cent_count_oris,bincenters_angle,
#             deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Cent_areas_GR%dsessions_%s_negf' % (nSessions,corr_type) + '.png'), format = 'png')

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_negf_oris,bin_angle_surr_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Collinear_Tuning_Surr_areas_GR%dsessions_%s_negf' % (nSessions, corr_type))

#%% Show radial tuning for each delta ori:
fig = plot_corr_radial_tuning_dori(bincenters_dist,bin_dist_count_oris,bin_dist_negf_oris,deltaoris,	
                           areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Collinear_Radial_Tuning_areas_GR%dsessions_%s_negf' % (nSessions, corr_type))


#%% Compute collinear selectivity index:
# csi_cent_mean_oris =  collinear_selectivity_index(bin_angle_cent_mean_oris_ses,bincenters_angle)
csi_surr_mean_oris =  collinear_selectivity_index(bin_angle_surr_mean_oris_ses,bincenters_angle)    

# csi_cent_posf_oris =  collinear_selectivity_index(bin_angle_cent_posf_oris_ses,bincenters_angle)
csi_surr_posf_oris =  collinear_selectivity_index(bin_angle_surr_posf_oris_ses,bincenters_angle)

# csi_cent_negf_oris =  collinear_selectivity_index(bin_angle_cent_negf_oris_ses,bincenters_angle)
csi_surr_negf_oris =  collinear_selectivity_index(bin_angle_surr_negf_oris_ses,bincenters_angle)

# Plot the CSI values as function of delta ori for the three different areapairs
fig = plot_csi_deltaori_areas_ses(csi_surr_mean_oris,csi_surr_posf_oris,csi_surr_negf_oris,deltaoris,areapairs)

#%% Compute collinear selectivity index:
# csi_cent_mean_oris =  collinear_selectivity_index(bin_angle_cent_mean_oris,bincenters_angle)
csi_surr_mean_oris =  collinear_selectivity_index(bin_angle_surr_mean_oris,bincenters_angle)    

# csi_cent_posf_oris =  collinear_selectivity_index(bin_angle_cent_posf_oris,bincenters_angle)
csi_surr_posf_oris =  collinear_selectivity_index(bin_angle_surr_posf_oris,bincenters_angle)

# csi_cent_negf_oris =  collinear_selectivity_index(bin_angle_cent_negf_oris,bincenters_angle)
csi_surr_negf_oris =  collinear_selectivity_index(bin_angle_surr_negf_oris,bincenters_angle)

fig = plot_csi_deltaori_areas(csi_surr_mean_oris,csi_surr_posf_oris,csi_surr_negf_oris,deltaoris,areapairs)
# fig.savefig(os.path.join(savedir,'Collinear_CSI_Surr_areas_%s_SP' % (corr_type) + '.png'), format = 'png')


# #%% Plot the CSI values as function of delta ori for the three different areapairs
# # fig = plot_csi_deltaori_areas(csi_cent_mean_oris,csi_cent_posf_oris,csi_cent_negf_oris,deltaoris,areapairs)
# # fig.savefig(os.path.join(savedir,'Collinear_CSI_Cent_areas_%s' % (nSessions,corr_type) + '.png'), format = 'png')

# fig = plot_csi_deltaori_areas(csi_surr_mean_oris,csi_surr_posf_oris,csi_surr_negf_oris,deltaoris,areapairs)
# # fig.savefig(os.path.join(savedir,'Collinear_CSI_Surr_areas_GR%dsessions__%s' % (nSessions,corr_type) + '.png'), format = 'png')

#%%
rai_mean_oris_ses  = retinotopic_alignment_index(bin_dist_mean_oris_ses,bincenters_dist,centerthr=20)
rai_posf_oris_ses  = retinotopic_alignment_index(bin_dist_posf_oris_ses,bincenters_dist,centerthr=20)
rai_negf_oris_ses  = retinotopic_alignment_index(bin_dist_negf_oris_ses,bincenters_dist,centerthr=20)
fig = plot_csi_deltaori_areas_ses(rai_mean_oris_ses,rai_posf_oris_ses,rai_negf_oris_ses,deltaoris,areapairs)

#%%
rai_mean_oris  = retinotopic_alignment_index(bin_dist_mean_oris,bincenters_dist,centerthr=20)
rai_posf_oris  = retinotopic_alignment_index(bin_dist_posf_oris,bincenters_dist,centerthr=20)
rai_negf_oris  = retinotopic_alignment_index(bin_dist_negf_oris,bincenters_dist,centerthr=20)
fig = plot_csi_deltaori_areas(rai_mean_oris,rai_posf_oris,rai_negf_oris,deltaoris,areapairs)
# fig.savefig(os.path.join(savedir,'Radial_RAI_areas_%s_SP' % (corr_type) + '.png'), format = 'png')




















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
rf_type             = params['rf_type']
# corr_type           = 'noise_corr'
corr_type           = 'trace_corr'  # local override of params['corr_type']
tuned_thr           = 0.0  # local override of params['tuned_thr']
noise_thr           = params['noise_thr']
min_counts          = params['min_counts']
corr_thr            = params['corr_thr']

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
                                                    projpairs=projpairs,corr_type=corr_type,binresolution=5,rotate_prefori=rotate_prefori,
                                                    deltaori=deltaori,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)
    
    [_,bin_2d_posf_oris[idOri,:,:,:,:,:],_,
     bin_dist_posf_oris[idOri,:,:,:,:],_,_,
     bin_angle_cent_posf_oris[idOri,:,:,:,:],_,
     bin_angle_surr_posf_oris[idOri,:,:,:,:],_,_] = bin_corr_deltarf(sessions,method='frac',filtersign='pos',
                                                    areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                                                    corr_type=corr_type,binresolution=5,rotate_prefori=rotate_prefori,corr_thr=corr_thr,
                                                    deltaori=deltaori,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)

    [_,bin_2d_negf_oris[idOri,:,:,:,:,:],_,
     bin_dist_negf_oris[idOri,:,:,:,:],_,_,
     bin_angle_cent_negf_oris[idOri,:,:,:,:],_,
     bin_angle_surr_negf_oris[idOri,:,:,:,:],_,_] = bin_corr_deltarf(sessions,method='frac',filtersign='neg',
                                                    areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                                                    corr_type=corr_type,binresolution=5,rotate_prefori=rotate_prefori,corr_thr=corr_thr,
                                                    deltaori=deltaori,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)


#%% 
gaussian_sigma = params['gaussian_sigma']

#%% Show spatial maps per delta ori for the mean correlation
fig = plot_2D_mean_corr_dori(bin_2d_mean_oris,bin_2d_count_oris,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap='magma')
# fig.savefig(os.path.join(savedir,'Collinear_DeltaRF_2D_areas_%s_mean' % (corr_type) + '.png'), format = 'png')

#%% Show angular tuning of center area (matched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_cent_mean_oris,bin_angle_cent_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Cent_areas_%s_mean' % (corr_type) + '.png'), format = 'png')

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_mean_oris,bin_angle_surr_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Surr_areas_%s_mean' % (corr_type) + '.png'), format = 'png')

#%% Show spatial maps per delta ori for the fraction positive 
fig = plot_2D_mean_corr_dori(bin_2d_posf_oris,bin_2d_count_oris,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap=cm_red)
# fig.savefig(os.path.join(savedir,'Collinear_DeltaRF_2D_areas_%s_posf' % (corr_type) + '.png'), format = 'png')

#%% Show angular tuning of center area (matched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_cent_posf_oris,bin_angle_cent_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Cent_areas_%s_posf' % (corr_type) + '.png'), format = 'png')

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_posf_oris,bin_angle_surr_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Surr_areas_%s_posf' % (corr_type) + '.png'), format = 'png')



#%% Show spatial maps per delta ori for the fraction negative 
fig = plot_2D_mean_corr_dori(bin_2d_negf_oris,bin_2d_count_oris,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap=cm_blue)
# fig.savefig(os.path.join(savedir,'Collinear_DeltaRF_2D_areas_%s_negf' % (corr_type) + '.png'), format = 'png')

#%% Show angular tuning of center area (matched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_cent_negf_oris,bin_angle_cent_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Cent_areas_%s_negf' % (corr_type) + '.png'), format = 'png')

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_dori(bin_angle_surr_negf_oris,bin_angle_surr_count_oris,bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Collinear_Tuning_Surr_areas_%s_negf' % (corr_type) + '.png'), format = 'png')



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
my_savefig(fig,savedir,'Collinear_CSI_Cent_areas_%s' % corr_type)

fig = plot_csi_deltaori_areas(csi_surr_mean_oris,csi_surr_posf_oris,csi_surr_negf_oris,deltaoris,areapairs)
my_savefig(fig,savedir,'Collinear_CSI_Surr_areas_%s' % corr_type)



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
rf_type             = params['rf_type']
corr_type           = 'trace_corr'  # local override of params['corr_type']
noise_thr           = params['noise_thr']
min_counts          = params['min_counts']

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
                                                    projpairs=projpairs,corr_type=corr_type,binresolution=5,rotate_prefori=rotate_prefori,
                                                    deltaori=deltaori,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)


#%% Compute collinear selectivity index:
csi_cent_mean_thrs =  collinear_selectivity_index(bin_angle_cent_mean_thrs,bincenters_angle)
csi_surr_mean_thrs =  collinear_selectivity_index(bin_angle_surr_mean_thrs,bincenters_angle)    

#%% Show spatial maps per delta ori for the mean correlation
fig = plot_2D_mean_corr_dori(bin_2d_mean_thrs,bin_2d_count_thrs,bincenters_2d,tuned_thrs,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=min_counts,gaussian_sigma=1)
my_savefig(fig,savedir,'Tuning_Threshold_%ddeg_%s_mean' % (deltaori, corr_type))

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

#%% 


#%% ##############################################################################################################
# Effect of temporal binning
# (from 06c_GR_collinear lines 1753-1855, restricted to across pairs)
# ##############################################################################################################
####### ### #     # #######    ######  ### #     # #     # ### #     #  #####  
   #     #  ##   ## #          #     #  #  ##    # ##    #  #  ##    # #     # 
   #     #  # # # # #          #     #  #  # #   # # #   #  #  # #   # #       
   #     #  #  #  # #####      ######   #  #  #  # #  #  #  #  #  #  # #  #### 
   #     #  #     # #          #     #  #  #   # # #   # #  #  #   # # #     # 
   #     #  #     # #          #     #  #  #    ## #    ##  #  #    ## #     # 
   #    ### #     # #######    ######  ### #     # #     # ### #     #  #####  

# #%%  Load data fully:      
# for ises in range(nSessions):
#     sessions[ises].load_data(load_behaviordata=False, load_calciumdata=True,calciumversion=calciumversion,filter_hp=0.01)

#%% What is the effect of temporal binning on the orthogonal correlational structure?
# Loop over a few time bin widths + show spatial selectivity to see how effect depends
areapairs           = ['V1-PM']
layerpairs          = ' '
projpairs           = ' '

for ises in range(len(sessions)):
    dpref = np.subtract.outer(sessions[ises].celldata['pref_ori'].to_numpy(),sessions[ises].celldata['pref_ori'].to_numpy())
    sessions[ises].delta_pref = np.abs(np.mod(dpref,180))
    sessions[ises].delta_pref[dpref == 180] = 180

deltaori            = 0
rotate_prefori      = params['rotate_prefori']
rf_type             = params['rf_type']
corr_type           = 'trace_corr'  # local override of params['corr_type']
noise_thr           = params['noise_thr']
centerthr           = [15,15,15,15]  # local override of params['centerthr']
min_counts          = params['min_counts']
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
                                                    projpairs=projpairs,corr_type=corr_type,binresolution=5,rotate_prefori=rotate_prefori,
                                                    deltaori=deltaori,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)

#%% Compute collinear selectivity index:
csi_cent_mean_thrs =  collinear_selectivity_index(bin_angle_cent_mean_thrs,bincenters_angle)
csi_surr_mean_thrs =  collinear_selectivity_index(bin_angle_surr_mean_thrs,bincenters_angle)   

#%% Show spatial maps per delta ori for the mean correlation
fig = plot_2D_mean_corr_dori(bin_2d_mean_thrs,bin_2d_count_thrs,bincenters_2d,binwidths,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=min_counts,gaussian_sigma=1)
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
