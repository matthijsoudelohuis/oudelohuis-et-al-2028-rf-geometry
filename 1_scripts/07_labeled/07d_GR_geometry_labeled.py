# -*- coding: utf-8 -*-
"""
Tuning-dependent RF geometry of noise correlations in GR sessions per projection pair (unlabeled/labeled) and
layer pair: non-rotated and rotated 2D delta RF maps, radial and angular profiles, CSI and RAI per delta ori, for
V1-PM and PM-V1 (feedforward and feedback motifs).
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
savedir = pipeline_dir('07d_GR_geometry_labeled','out')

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
# Center-surround per layer and projection pair (not rotated)
# (from 06c_GR_collinear lines 302-420)
# ##############################################################################################################
#%% Center surround Layers:

#%%  #assign arealayerlabel
for ises in range(nSessions):   
    # sessions[ises].celldata = assign_layer(sessions[ises].celldata)
    sessions[ises].celldata = assign_layer2(sessions[ises].celldata,splitdepth=params['layer_splitdepth'])
    # sessions[ises].celldata = assign_layer2(sessions[ises].celldata,splitdepth=300)
    sessions[ises].celldata['arealayerlabel'] = sessions[ises].celldata['arealabel'] + sessions[ises].celldata['layer'] 

    sessions[ises].celldata['arealayer'] = sessions[ises].celldata['roi_name'] + sessions[ises].celldata['layer'] 


#%% #########################################################################################
# Contrast: across areas
areapairs           = ['V1-V1','PM-PM','V1-PM','PM-V1']
# areapairs           = ['V1-PM','PM-V1']
# layerpairs          = ' '
layerpairs          = ['L2/3-L2/3','L2/3-L5']
projpairs           = ['unl-unl','unl-lab','lab-unl']
# projpairs           = ['unl-unl','unl-lab','lab-unl','lab-lab']

deltaori            = None
rotate_prefori      = False  # local override of params['rotate_prefori']
rf_type             = params['rf_type']
# rf_type             = 'F'
corr_type           = params['corr_type']
# corr_type           = 'noise_cov'
# corr_type           = 'trace_corr'
tuned_thr           = 0.0  # local override of params['tuned_thr']
noise_thr           = 100  # local override of params['noise_thr']
corr_thr            = params['corr_thr']
r2_thr              = params['r2_thr']
binresolution       = params['binresolution']

[bincenters_2d,bin_2d_mean_ses,bin_2d_count_ses,bin_dist_mean_ses,bin_dist_count_ses,bincenters_dist,
bin_angle_cent_mean_ses,bin_angle_cent_count_ses,bin_angle_surr_mean_ses,
bin_angle_surr_count_ses,bincenters_angle] = bin_corr_deltarf_ses(sessions,method='mean',areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                            corr_type=corr_type,binresolution=binresolution,rotate_prefori=rotate_prefori,
                            r2_thr=r2_thr,
                            deltaori=deltaori,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)

[bincenters_2d,bin_2d_posf_ses,bin_2d_count_ses,bin_dist_posf_ses,bin_dist_count_ses,bincenters_dist,
bin_angle_cent_posf_ses,bin_angle_cent_count_ses,bin_angle_surr_posf_ses,
bin_angle_surr_count_ses,bincenters_angle] = bin_corr_deltarf_ses(sessions,method='frac',filtersign='pos',
                            areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                            corr_type=corr_type,binresolution=binresolution,rotate_prefori=rotate_prefori,corr_thr=corr_thr,
                            r2_thr=r2_thr,
                            deltaori=deltaori,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)

[bincenters_2d,bin_2d_negf_ses,bin_2d_count_ses,bin_dist_negf_ses,bin_dist_count_ses,bincenters_dist,
bin_angle_cent_negf_ses,bin_angle_cent_count_ses,bin_angle_surr_negf_ses,
bin_angle_surr_count_ses,bincenters_angle] = bin_corr_deltarf_ses(sessions,method='frac',filtersign='neg',
                            areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                            corr_type=corr_type,binresolution=binresolution,rotate_prefori=rotate_prefori,corr_thr=corr_thr,
                            r2_thr=r2_thr,
                            deltaori=deltaori,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)

#%% Compute mean over sessions
bin_2d_count = np.nansum(bin_2d_count_ses,0)
bin_2d_mean = nanweightedaverage(bin_2d_mean_ses,weights=bin_2d_count_ses,axis=0)
bin_2d_posf = nanweightedaverage(bin_2d_posf_ses,weights=bin_2d_count_ses,axis=0)
bin_2d_negf = nanweightedaverage(bin_2d_negf_ses,weights=bin_2d_count_ses,axis=0)

bin_dist_count = np.nansum(bin_dist_count_ses,0)
bin_dist_mean = nanweightedaverage(bin_dist_mean_ses,weights=bin_dist_count_ses,axis=0)
bin_dist_posf = nanweightedaverage(bin_dist_posf_ses,weights=bin_dist_count_ses,axis=0)
bin_dist_negf = nanweightedaverage(bin_dist_negf_ses,weights=bin_dist_count_ses,axis=0)

bin_angle_cent_count = np.nansum(bin_angle_cent_count_ses,0)
bin_angle_cent_mean = nanweightedaverage(bin_angle_cent_mean_ses,weights=bin_angle_cent_count_ses,axis=0)
bin_angle_cent_posf = nanweightedaverage(bin_angle_cent_posf_ses,weights=bin_angle_cent_count_ses,axis=0)    
bin_angle_cent_negf = nanweightedaverage(bin_angle_cent_negf_ses,weights=bin_angle_cent_count_ses,axis=0)

bin_angle_surr_count = np.nansum(bin_angle_surr_count_ses,0)
bin_angle_surr_mean = nanweightedaverage(bin_angle_surr_mean_ses,weights=bin_angle_surr_count_ses,axis=0)
bin_angle_surr_posf = nanweightedaverage(bin_angle_surr_posf_ses,weights=bin_angle_surr_count_ses,axis=0)    
bin_angle_surr_negf = nanweightedaverage(bin_angle_surr_negf_ses,weights=bin_angle_surr_count_ses,axis=0)

#%% Plot radial tuning:
ilp = 0
# ilp = 1
min_counts = 500  # local override of params['min_counts']
fig = plot_corr_radial_tuning_projs(bincenters_dist,bin_dist_count_ses[:,:,:,[ilp],:],
                                    bin_dist_mean_ses[:,:,:,[ilp],:],areapairs,layerpairs,projpairs,min_counts=min_counts)
fig.suptitle(layerpairs[ilp])
my_savefig(fig,savedir,'RadialTuning_areas_projs_GRGN_%s_mean' % corr_type)

fig = plot_corr_radial_tuning_projs(bincenters_dist,bin_dist_count_ses[:,:,:,[ilp],:],
                                    bin_dist_posf_ses[:,:,:,[ilp],:],areapairs,layerpairs,projpairs,min_counts=min_counts)
fig.suptitle(layerpairs[ilp])
my_savefig(fig,savedir,'RadialTuning_areas_projs_GRGN_%s_posf' % corr_type)

fig = plot_corr_radial_tuning_projs(bincenters_dist,bin_dist_count_ses[:,:,:,[ilp],:],
                                    bin_dist_negf_ses[:,:,:,[ilp],:],areapairs,layerpairs,projpairs,min_counts=min_counts)
fig.suptitle(layerpairs[ilp])
my_savefig(fig,savedir,'RadialTuning_areas_projs_GRGN_%s_negf' % corr_type)

#%% Show spatial maps for the mean correlation
fig = plot_2D_mean_corr(bin_2d_mean,bin_2d_count,bincenters_2d,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap='magma')
# fig.savefig(os.path.join(savedir,'Rotated_DeltaRF_2D_projs_%s_mean' % (corr_type) + '.png'), format = 'png')




















#%% ##############################################################################################################
# Rotated delta RF maps per projection pair
# (from 06c_GR_collinear lines 553-696)
# ##############################################################################################################
#%% 
######  ####### #######    #    ####### ####### ######     ######  ######  #######       #  #####  
#     # #     #    #      # #      #    #       #     #    #     # #     # #     #       # #     # 
#     # #     #    #     #   #     #    #       #     #    #     # #     # #     #       # #       
######  #     #    #    #     #    #    #####   #     #    ######  ######  #     #       #  #####  
#   #   #     #    #    #######    #    #       #     #    #       #   #   #     # #     #       # 
#    #  #     #    #    #     #    #    #       #     #    #       #    #  #     # #     # #     # 
#     # #######    #    #     #    #    ####### ######     #       #     # #######  #####   #####  

#%% #########################################################################################
# Contrast: across areas
areapairs           = ['V1-PM','PM-V1']
layerpairs          = ['L2/3-L2/3']
# layerpairs          = ['L2/3-L5']

# layerpairs          = ['L2/3-L2/3','L2/3-L5','L5-L2/3','L5-L5']
projpairs           = ['unl-unl','unl-lab','lab-unl','lab-lab']

deltaori            = None
rotate_prefori      = params['rotate_prefori']
# rf_type             = 'Fsmooth'
corr_type           = params['corr_type']
# noise_thr           = 20
# min_counts          = 100
# corr_thr            = 0.01

rf_type             = 'F'  # local override of params['rf_type']
# corr_type           = 'noise_cov'
# tuned_thr           = 0.025
tuned_thr           = params['tuned_thr']
noise_thr           = params['noise_thr']
min_counts          = 10  # local override of params['min_counts']
corr_thr            = params['corr_thr']
r2_thr              = params['r2_thr']

[bincenters_2d,bin_2d_mean_ses,bin_2d_count_ses,bin_dist_mean_ses,bin_dist_count_ses,bincenters_dist,
bin_angle_cent_mean_ses,bin_angle_cent_count_ses,bin_angle_surr_mean_ses,
bin_angle_surr_count_ses,bincenters_angle] = bin_corr_deltarf_ses(sessions,method='mean',areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                            corr_type=corr_type,binresolution=5,rotate_prefori=rotate_prefori,
                            r2_thr=r2_thr,
                            deltaori=deltaori,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)

# [bincenters_2d,bin_2d_posf_ses,bin_2d_count_ses,bin_dist_posf_ses,bin_dist_count_ses,bincenters_dist,
# bin_angle_cent_posf_ses,bin_angle_cent_count_ses,bin_angle_surr_posf_ses,
# bin_angle_surr_count_ses,bincenters_angle] = bin_corr_deltarf_ses(sessions,method='frac',filtersign='pos',
#                             areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
#                             corr_type=corr_type,binresolution=5,rotate_prefori=rotate_prefori,corr_thr=corr_thr,
#                             r2_thr=r2_thr,
#                             deltaori=deltaori,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)

# [bincenters_2d,bin_2d_negf_ses,bin_2d_count_ses,bin_dist_negf_ses,bin_dist_count_ses,bincenters_dist,
# bin_angle_cent_negf_ses,bin_angle_cent_count_ses,bin_angle_surr_negf_ses,
# bin_angle_surr_count_ses,bincenters_angle] = bin_corr_deltarf_ses(sessions,method='frac',filtersign='neg',
#                             areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
#                             corr_type=corr_type,binresolution=5,rotate_prefori=rotate_prefori,corr_thr=corr_thr,
#                             r2_thr=r2_thr,
#                             deltaori=deltaori,rf_type=rf_type,noise_thr=noise_thr,tuned_thr=tuned_thr)

#%% Take the (weighted) mean across sessions:
# bin_2d_mean = nanweightedaverage(bin_2d_mean_ses,weights=bin_2d_count_ses,axis=0)
# bin_2d_count = np.nansum(bin_2d_count_ses,axis=0)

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


#%% 
# corr_type           = 'noise_corr_GM'

gaussian_sigma = params['gaussian_sigma']

#%% Show spatial maps for the mean correlation
fig = plot_2D_mean_corr(bin_2d_mean,bin_2d_count,bincenters_2d,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap='magma')
# fig.savefig(os.path.join(savedir,'Rotated_DeltaRF_2D_projs_%s_mean' % (corr_type) + '.png'), format = 'png')

#%% Show spatial maps for the fraction positive
fig = plot_2D_mean_corr(bin_2d_posf,bin_2d_count,bincenters_2d,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap=cm_red)
my_savefig(fig,savedir,'Rotated_DeltaRF_2D_projs_%s_posf' % corr_type)

#%% Show spatial maps for the fraction negative
fig = plot_2D_mean_corr(bin_2d_negf,bin_2d_count,bincenters_2d,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap=cm_blue)
my_savefig(fig,savedir,'Rotated_DeltaRF_2D_projs_%s_negf' % corr_type)

#%% Plot radial tuning:
fig = plot_corr_radial_tuning_projs(bincenters_dist,bin_dist_count_ses,bin_dist_mean_ses,areapairs,layerpairs,projpairs)
# fig = plot_corr_radial_tuning_projs(bincenters_dist,bin_dist_count,bin_dist_mean,areapairs,layerpairs,projpairs)
# fig.savefig(os.path.join(savedir,'Rotated_RadialTuning_projs_%s_mean' % (corr_type) + '.png'), format = 'png')

fig = plot_corr_radial_tuning_projs(bincenters_dist,bin_dist_count_ses,bin_dist_posf_ses,areapairs,layerpairs,projpairs)
# fig.savefig(os.path.join(savedir,'Rotated_RadialTuning_projs_%s_posf' % (corr_type) + '.png'), format = 'png')

fig = plot_corr_radial_tuning_projs(bincenters_dist,bin_dist_count_ses,bin_dist_negf_ses,areapairs,layerpairs,projpairs)
# fig.savefig(os.path.join(savedir,'Rotated_RadialTuning_projs_%s_negf' % (corr_type) + '.png'), format = 'png')


#%% Plot angular tuning:
fig = plot_corr_angular_tuning(sessions,bin_angle_surr_mean,bin_angle_surr_count,
                               bincenters_angle,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Rotated_AngularTuning_2D_projs_%s_mean' % corr_type)

fig = plot_corr_angular_tuning(sessions,bin_angle_surr_posf,bin_angle_surr_count,
                               bincenters_angle,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Rotated_AngularTuning_2D_projs_%s_posf' % corr_type)

fig = plot_corr_angular_tuning(sessions,bin_angle_surr_negf,bin_angle_surr_count,
                               bincenters_angle,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,savedir,'Rotated_AngularTuning_2D_projs_%s_negf' % corr_type)








#%% ##############################################################################################################
# Per delta preferred orientation and projection pair
# (from 06c_GR_collinear lines 1328-1657)
# ##############################################################################################################
#%% 









     #    ####### ######  ###    ######  ######  #######       #  #####  
     #    #     # #     #  #     #     # #     # #     #       # #     # 
     #    #     # #     #  #     #     # #     # #     #       # #       
######    #     # ######   #     ######  ######  #     #       #  #####  
#    #    #     # #   #    #     #       #   #   #     # #     #       # 
#    #    #     # #    #   #     #       #    #  #     # #     # #     # 
######    ####### #     # ###    #       #     # #######  #####   #####  

#%% Loop over all delta preferred orientations and store mean correlations as well as distribution of pos and neg correlations:
areapairs           = ['V1-PM','PM-V1']
layerpairs          = ' '
# layerpairs          = ['L2/3-L2/3','L2/3-L5','L5-L2/3','L5-L5']
layerpairs          = ['L2/3-L2/3']
# layerpairs          = ['L2/3-L5']
projpairs           = ['unl-unl','unl-lab','lab-unl','lab-lab']

for ises in range(len(sessions)):
    dpref = np.subtract.outer(sessions[ises].celldata['pref_ori'].to_numpy(),sessions[ises].celldata['pref_ori'].to_numpy())
    # sessions[ises].delta_pref = np.abs(np.mod(dpref,180))
    # sessions[ises].delta_pref[dpref == 180] = 180
    sessions[ises].delta_pref = np.min(np.array([np.abs(dpref+360),np.abs(dpref+180),np.abs(dpref-0),np.abs(dpref-180),np.abs(dpref-360)]),axis=0)

deltaoris           = np.unique(sessions[0].delta_pref[~np.isnan(sessions[0].delta_pref)])
deltaoris           = np.array([[0,30],[60,90]])
ndeltaoris          = len(deltaoris)
rotate_prefori      = params['rotate_prefori']
corr_thr            = params['corr_thr']

rf_type             = 'F'  # local override of params['rf_type']
rf_type             = params['rf_type']
# corr_type           = 'noise_cov'
corr_type           = params['corr_type']
noise_thr           = 100  # local override of params['noise_thr']
r2_thr              = params['r2_thr']
binresolution       = params['binresolution']
tuned_thr           = 50  # local override of params['tuned_thr']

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
                                                    method='mean',filtersign=None,areapairs=areapairs,layerpairs=layerpairs,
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

#%% Compute collinear selectivity index:
csi_cent_mean_oris =  collinear_selectivity_index(bin_angle_cent_mean_oris,bincenters_angle)
csi_surr_mean_oris =  collinear_selectivity_index(bin_angle_surr_mean_oris,bincenters_angle)    

csi_cent_posf_oris =  collinear_selectivity_index(bin_angle_cent_posf_oris,bincenters_angle)
csi_surr_posf_oris =  collinear_selectivity_index(bin_angle_surr_posf_oris,bincenters_angle)

csi_cent_negf_oris =  collinear_selectivity_index(bin_angle_cent_negf_oris,bincenters_angle)
csi_surr_negf_oris =  collinear_selectivity_index(bin_angle_surr_negf_oris,bincenters_angle)


#%% Compute collinear selectivity index:
# csi_cent_mean_oris =  collinear_selectivity_index(bin_angle_cent_mean_oris_ses,bincenters_angle)
csi_surr_mean_oris =  collinear_selectivity_index(bin_angle_surr_mean_oris_ses,bincenters_angle,bin_angle_surr_count_oris_ses,min_counts=50)    

# csi_cent_posf_oris =  collinear_selectivity_index(bin_angle_cent_posf_oris_ses,bincenters_angle)
# csi_surr_posf_oris =  collinear_selectivity_index(bin_angle_surr_posf_oris_ses,bincenters_angle)

# csi_cent_negf_oris =  collinear_selectivity_index(bin_angle_cent_negf_oris_ses,bincenters_angle)
# csi_surr_negf_oris =  collinear_selectivity_index(bin_angle_surr_negf_oris_ses,bincenters_angle)

# Plot the CSI values as function of delta ori for the three different areapairs
fig = plot_csi_deltaori_areas_ses(csi_surr_mean_oris,csi_surr_posf_oris,csi_surr_negf_oris,deltaoris,areapairs)


#%% 
gaussian_sigma = 1.2  # local override of params['gaussian_sigma']

#%% Show spatial maps per delta ori for the mean correlation
min_counts = params['min_counts']
iap = 1
# iap = 1
fig = plot_2D_mean_corr_projs_dori(bin_2d_mean_oris[:,:,:,[iap],:,:],bin_2d_count_oris[:,:,:,[iap],:,:],bincenters_2d,deltaoris,
                                   areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,cmap='magma',
                                   centerthr=centerthr,min_counts=min_counts,gaussian_sigma=gaussian_sigma)
fig.suptitle(areapairs[iap])
# fig.savefig(os.path.join(savedir,'Projs','Collinear_DeltaRF_2D_projs_%s_%s_mean' % (corr_type,areapairs[iap]) + '.png'), format = 'png')
# fig.savefig(os.path.join(savedir,'Projs','Collinear_DeltaRF_2D_projs_%s_%s_mean_L23L23' % (corr_type,areapairs[iap]) + '.png'), format = 'png')

#%% Show angular tuning of center area (matched RF) for each delta ori:
fig = plot_corr_angular_tuning_projs_dori(bin_angle_cent_mean_oris[:,:,[iap],:,:],bin_angle_cent_count_oris[:,:,[iap],:,:],bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
fig.suptitle(areapairs[iap])
# fig.savefig(os.path.join(savedir,'Projs','Collinear_Tuning_Cent_projs_%s_%s_mean' % (corr_type,areapairs[iap]) + '.png'), format = 'png')

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_projs_dori(bin_angle_surr_mean_oris[:,:,[iap],:,:],bin_angle_surr_count_oris[:,:,[iap],:,:],bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
fig.suptitle(areapairs[iap])
# fig.savefig(os.path.join(savedir,'Projs','Collinear_Tuning_Surr_projs_%s_%s_mean' % (corr_type,areapairs[iap]) + '.png'), format = 'png')

#%% Show radial tuning for each delta ori:
fig = plot_corr_radial_tuning_projs_dori(bincenters_dist,bin_dist_count_oris,bin_dist_mean_oris,deltaoris,	
                           areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,os.path.join(savedir,'Projs'),'Collinear_Radial_Tuning_projs_%s_mean' % corr_type)
# fig.savefig(os.path.join(savedir,'Projs','Collinear_Radial_Tuning_projs_%s_mean_L23L23' % (corr_type) + '.png'), format = 'png')


#%% Show spatial maps per delta ori for the fraction positive 
fig = plot_2D_mean_corr_projs_dori(bin_2d_posf_oris[:,:,:,[iap],:,:],bin_2d_count_oris[:,:,:,[iap],:,:],bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap=cm_red)
fig.suptitle(areapairs[iap])
# fig.savefig(os.path.join(savedir,'Projs','Collinear_DeltaRF_2D_projs_%s_%s_posf' % (corr_type,areapairs[iap]) + '.png'), format = 'png')

#%% Show angular tuning of center area (matched RF) for each delta ori:
fig = plot_corr_angular_tuning_projs_dori(bin_angle_cent_posf_oris[:,:,[iap],:,:],bin_angle_cent_count_oris[:,:,[iap],:,:],bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
fig.suptitle(areapairs[iap])
my_savefig(fig,os.path.join(savedir,'Projs'),'Collinear_Tuning_Cent_projs_%s_%s_posf' % (corr_type, areapairs[iap]))

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_projs_dori(bin_angle_surr_posf_oris[:,:,[iap],:,:],bin_angle_surr_count_oris[:,:,[iap],:,:],bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
fig.suptitle(areapairs[iap])
my_savefig(fig,os.path.join(savedir,'Projs'),'Collinear_Tuning_Surr_projs_%s_%s_posf' % (corr_type, areapairs[iap]))

#%% Show radial tuning for each delta ori:
fig = plot_corr_radial_tuning_projs_dori(bincenters_dist,bin_dist_count_oris,bin_dist_posf_oris,deltaoris,	
                           areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,os.path.join(savedir,'Projs'),'Collinear_Radial_Tuning_projs_%s_posf' % corr_type)

#%% Show spatial maps per delta ori for the fraction negative 
fig = plot_2D_mean_corr_projs_dori(bin_2d_negf_oris[:,:,:,[iap],:,:],bin_2d_count_oris[:,:,:,[iap],:,:],bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=centerthr,min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap=cm_blue)
fig.suptitle(areapairs[iap])
my_savefig(fig,os.path.join(savedir,'Projs'),'Collinear_DeltaRF_2D_projs_%s_%s_negf' % (corr_type, areapairs[iap]))

#%% Show angular tuning of center area (matched RF) for each delta ori:
fig = plot_corr_angular_tuning_projs_dori(bin_angle_cent_negf_oris[:,:,[iap],:,:],bin_angle_cent_count_oris[:,:,[iap],:,:],bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
fig.suptitle(areapairs[iap])
my_savefig(fig,os.path.join(savedir,'Projs'),'Collinear_Tuning_Cent_projs_%s_%s_negf' % (corr_type, areapairs[iap]))

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_projs_dori(bin_angle_surr_negf_oris[:,:,[iap],:,:],bin_angle_surr_count_oris[:,:,[iap],:,:],bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
fig.suptitle(areapairs[iap])
my_savefig(fig,os.path.join(savedir,'Projs'),'Collinear_Tuning_Surr_projs_%s_%s_negf' % (corr_type, areapairs[iap]))

#%% Show radial tuning for each delta ori:
fig = plot_corr_radial_tuning_projs_dori(bincenters_dist,bin_dist_count_oris,bin_dist_negf_oris,deltaoris,	
                           areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,os.path.join(savedir,'Projs'),'Collinear_Radial_Tuning_projs_%s_negf' % corr_type)

#%% Plot the CSI values as function of delta ori for the three different areapairs
# fig = plot_csi_deltaori_projs(csi_cent_mean_oris[:,[iap],:,:],csi_cent_posf_oris[:,[iap],:,:],csi_cent_negf_oris[:,[iap],:,:],deltaoris,projpairs)
# fig.savefig(os.path.join(savedir,'Projs','Collinear_CSI_Cent_projs_%s_%s' % (corr_type,areapairs[iap]) + '.png'), format = 'png')

fig = plot_csi_deltaori_projs(csi_surr_mean_oris[:,[iap],:,:],csi_surr_posf_oris[:,[iap],:,:],csi_surr_negf_oris[:,[iap],:,:],deltaoris,projpairs)
# fig.savefig(os.path.join(savedir,'Projs','Collinear_CSI_Surr_projs_%s_%s' % (corr_type,areapairs[iap]) + '.png'), format = 'png')

#%% Plot the CSI values as function of delta ori for the three different areapairs
# fig = plot_csi_deltaori_projs(csi_cent_mean_oris[:,[iap],:,:],csi_cent_posf_oris[:,[iap],:,:],csi_cent_negf_oris[:,[iap],:,:],deltaoris,projpairs)
# fig.savefig(os.path.join(savedir,'Projs','Collinear_CSI_Cent_projs_%s_%s' % (corr_type,areapairs[iap]) + '.png'), format = 'png')

fig = plot_csi_deltaori_projs_ses(csi_surr_mean_oris_ses[:,[iap],:,:],csi_surr_posf_oris[:,[iap],:,:],csi_surr_negf_oris[:,[iap],:,:],deltaoris,projpairs)
# fig.savefig(os.path.join(savedir,'Projs','Collinear_CSI_Surr_projs_%s_%s' % (corr_type,areapairs[iap]) + '.png'), format = 'png')

#%%



#%%
iap = 0
rai_mean_oris_ses  = retinotopic_alignment_index(bin_dist_mean_oris_ses[:,:,:,[iap],:,:],bincenters_dist,centerthr=15)
rai_posf_oris_ses  = retinotopic_alignment_index(bin_dist_posf_oris_ses,bincenters_dist,centerthr=15)
rai_negf_oris_ses  = retinotopic_alignment_index(bin_dist_negf_oris_ses,bincenters_dist,centerthr=15)
fig = plot_csi_deltaori_projs_ses(rai_mean_oris_ses,rai_posf_oris_ses,rai_negf_oris_ses,deltaoris,projpairs)
fig.suptitle(areapairs[iap])
# fig.savefig(os.path.join(savedir,'Projs','RAI_projs_ses_%s_%s' % (corr_type,areapairs[iap]) + '.png'), format = 'png')
# fig.savefig(os.path.join(savedir,'Projs','RAI_projs_ses_%s_%s_L23L23' % (corr_type,areapairs[iap]) + '.png'), format = 'png')

#%%
rai_mean_oris  = retinotopic_alignment_index(bin_dist_mean_oris[:,:,[iap],:,:],bincenters_dist,centerthr=20)
rai_posf_oris  = retinotopic_alignment_index(bin_dist_posf_oris,bincenters_dist,centerthr=20)
rai_negf_oris  = retinotopic_alignment_index(bin_dist_negf_oris,bincenters_dist,centerthr=20)
fig = plot_csi_deltaori_projs(rai_mean_oris,rai_posf_oris,rai_negf_oris,deltaoris,projpairs)
fig.suptitle(areapairs[iap])
# fig.savefig(os.path.join(savedir,'Projs','RAI_projs_%s_%s' % (corr_type,areapairs[iap]) + '.png'), format = 'png')

#%% 
fig,axes = plt.subplots(len(projpairs),len(areapairs),figsize=panel_figsize(len(areapairs),len(projpairs)))
if len(projpairs)==1 and len(areapairs)==1:
    axes = np.array([axes])
axes = axes.reshape(len(areapairs),len(projpairs))

for iap,areapair in enumerate(areapairs):
    for ilp,layerpair in enumerate(layerpairs):
        for ipp,projpair in enumerate(projpairs):
            ax = axes[iap,ipp]
            ax.imshow(np.log10(bin_2d_count[:,:,iap,ilp,ipp]),vmax=np.nanpercentile(np.log10(bin_2d_count),99.9),
                cmap="hot",interpolation="none",extent=np.flipud(bincenters_2d).flatten())
            # ax.imshow(binmean[:,:,iap,ilp,ipp],vmin=np.nanpercentile(binmean[:,:,iap,ilp,ipp],5),
            #                     vmax=np.nanpercentile(binmean[:,:,iap,ilp,ipp],99),cmap="hot",interpolation="none",extent=np.flipud(binrange).flatten())
            ax.set_title('%s\n%s' % (areapair, layerpair))
            # ax.set_xlim([-75,75])
            # ax.set_ylim([-75,75])
plt.tight_layout()

#%% 

celldata    = pd.concat([ses.celldata for ses in sessions]).reset_index(drop=True)

fig,ax = plt.subplots(figsize=panel_figsize())
ax.hist(celldata['DSI'],bins=50, histtype='step', color='k', density=True)
for perc in [10,25,50,75,90]:
    ax.axvline(np.nanpercentile(celldata['DSI'],perc),color='k',linestyle='--')
    ax.text(np.nanpercentile(celldata['DSI'],perc),ax.get_ylim()[1]*0.95,u'%dth' % perc,ha='center',va='top')
ax.set_xlabel('DSI')
ax.set_ylabel('% of data')
ax.set_xlim([0,1])

# #%% #########################################################################################
# # Contrasts: across areas and projection identity      

# [noiseRFmat_mean,countsRFmat,binrange,legendlabels] = noisecorr_rfmap_areas_projections(sessions_subset,corr_type='trace_corr',
#                                                                 binresolution=10,rotate_prefori=False,thr_tuned=0.0,
#                                                                 thr_rf_p=0.001,rf_type='F')

# min_counts = 50
# noiseRFmat_mean[countsRFmat<min_counts] = np.nan

# fig,axes = plt.subplots(4,4,figsize=(10,7))
# for i in range(4):
#     for j in range(4):
#         axes[i,j].imshow(noiseRFmat_mean[i,j,:,:],vmin=np.nanpercentile(noiseRFmat_mean[i,j,:,:],10),
#                          vmax=np.nanpercentile(noiseRFmat_mean[i,j,:,:],99),cmap="hot",interpolation="none",extent=np.flipud(binrange).flatten())
#         axes[i,j].set_title(legendlabels[i,j])
# plt.tight_layout()
# plt.savefig(os.path.join(savedir,'2D_NC_smooth_Map_Area_Proj_AllProt_%dsessions' %nSessions  + '.png'), format = 'png')
# # plt.savefig(os.path.join(savedir,'2D_NC_smooth_Map_Area_Proj_GN_F_%dsessions' %nSessions  + '.png'), format = 'png')

# fig,axes = plt.subplots(4,4,figsize=(10,7))
# for i in range(4):
#     for j in range(4):
#         axes[i,j].imshow(np.log10(countsRFmat[i,j,:,:]),vmax=np.nanpercentile(np.log10(countsRFmat),99.9),cmap="hot",interpolation="none",extent=np.flipud(binrange).flatten())
#         axes[i,j].set_title(legendlabels[i,j])
# plt.tight_layout()
# plt.savefig(os.path.join(savedir,'2D_NC_Map_smooth_Area_Proj_Counts_%dsessions' %nSessions  + '.png'), format = 'png')


5.35525
sns.despine(fig=fig,top=True,right=True,offset=3)
