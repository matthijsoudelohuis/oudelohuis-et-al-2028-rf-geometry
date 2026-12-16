# -*- coding: utf-8 -*-
"""
Tuning-dependent RF geometry of correlations during spontaneous activity (SP) per projection pair
(unlabeled/labeled), using the orientation tuning of the same-day GR session: rotated 2D delta RF maps, radial and
angular profiles and CSI per delta ori for V1-PM and PM-V1.
"""

#%% ###################################################
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.decomposition import FactorAnalysis as FA
from statsmodels.formula.api import ols

from rfgeometry.loaddata.session_info import *
from rfgeometry.utils.plot_lib import * #get all the fixed color schemes
from rfgeometry.utils.corr_lib import *
from rfgeometry.utils.tuning import *
from rfgeometry.utils.gain_lib import * 
from rfgeometry.utils.layer_lib import assign_layer2

from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir = pipeline_dir('07f_SP_geometry_labeled','out')
calciumversion = params['calciumversion']

colors = [(0, 0, 0), (1, 0, 0), (1, 1, 1)] # first color is black, last is red
cm_red = LinearSegmentedColormap.from_list("Custom", colors, N=20)
colors = [(0, 0, 0), (0, 0, 1), (1, 1, 1)] # first color is black, last is red
cm_blue = LinearSegmentedColormap.from_list("Custom", colors, N=20)

#%% ###### Load SP sessions: ###############################
sessions,nSessions  = filter_sessions(protocols = ['SP'])
sessiondata         = pd.concat([ses.sessiondata for ses in sessions]).reset_index(drop=True)

#%% 
session_list        = np.array([['LPE11086_2024_01_05']])
session_list        = np.array([['LPE12223_2024_06_10','LPE11086_2024_01_05']])

#%%  Load data and transfer GR tuning to SP celldata info:      
idx_ses             = np.zeros(len(sessiondata),dtype=bool)
tuning_metrics      = ['OSI','gOSI','tuning_var','pref_ori','DSI']
for ises in tqdm(range(nSessions),total=nSessions,desc='Transfer GR tuning info to SP celldata'):
    GRsessions,nGRsessions  = filter_sessions(protocols = ['GR'],only_session_id=[sessiondata['session_id'][ises]])

    if nGRsessions:
        idx_ses[ises]   = True # SP session has corresponding GR session
        #load per trial response and compute tuning metrics
        GRsessions[0].load_respmat(load_calciumdata=True,calciumversion=calciumversion) 
        GRsessions      = ori_remapping(GRsessions)

        GRsessions      = compute_tuning_wrapper(GRsessions)
        #Load SP data:
        sessions[ises].load_data(load_calciumdata=True,calciumversion=calciumversion,filter_hp=params['filter_hp_SP'])

        for metric in tuning_metrics:
            sessions[ises].celldata[metric] = GRsessions[0].celldata[metric]

#%% Keep only those SP sessions that have a corresponding GR session:
sessions        = [ses for ises,ses in enumerate(sessions) if idx_ses[ises]]
sessiondata     = pd.concat([ses.sessiondata for ses in sessions]).reset_index(drop=True)
nSessions       = len(sessions)
report_sessions(sessions)

#%% ##################### Compute pairwise neuronal distances: ##############################
sessions        = compute_pairwise_anatomical_distance(sessions)

#%%  #assign arealayerlabel
for ises in range(nSessions):   
    # sessions[ises].celldata = assign_layer(sessions[ises].celldata)
    # sessions[ises].celldata = assign_layer2(sessions[ises].celldata,splitdepth=250)
    sessions[ises].celldata = assign_layer2(sessions[ises].celldata,splitdepth=params['layer_splitdepth'])
    sessions[ises].celldata['arealayerlabel'] = sessions[ises].celldata['arealabel'] + sessions[ises].celldata['layer'] 

    sessions[ises].celldata['arealayer'] = sessions[ises].celldata['roi_name'] + sessions[ises].celldata['layer'] 


#%% Compute noise correlations / covariance after subtracting X modes of covariance:
# areas = ['V1','PM','AL','RSP']
areas = ['V1','PM']
n_components = 20
fa = FA(n_components=n_components)
zthr = 3 # zscore threshold, remove outliers - Kohn and Smith, 2005, Ruff and Cohen, 2016 
zthr = 5 # zscore threshold, remove outliers - Kohn and Smith, 2005, Ruff and Cohen, 2016 

# comps = np.array([0,1,2,3,4,5,6,7,8,9])
comps = np.arange(1,n_components)
# comps = np.array(0,)
# comps = np.arange(2,n_components)
# comps = np.arange(0,n_components)

for ises,ses in tqdm(enumerate(sessions),total=nSessions,desc='Computing noise correlations'):
    # Compute noise correlations from spontaneous activity:
    data                            = zscore(sessions[ises].calciumdata,axis=0)
    data                            = np.clip(data,-zthr,zthr)
    # sessions[ises].trace_corr       = np.corrcoef(data.T)
    sessions[ises].noise_corr       = np.corrcoef(data.T)

    fa.fit(data)
    data_T                          = fa.transform(data)
    data_hat                        = np.dot(data_T[:,comps], fa.components_[comps,:])       # Reconstruct data
    sessions[ises].noise_cov        = np.cov(data_hat.T)



#%% ##############################################################################################################
# Per delta preferred orientation and projection pair
# (from 06b_SP_collinear lines 591-791)
# ##############################################################################################################
#%% Loop over all delta preferred orientations and store mean correlations as well as distribution of pos and neg correlations:
areapairs           = ['V1-PM','PM-V1']
layerpairs          = ' '
# layerpairs          = ['L2/3-L2/3','L2/3-L5']
projpairs           = ['unl-unl','unl-lab','lab-unl','lab-lab']

for ises in range(len(sessions)):
    dpref = np.subtract.outer(sessions[ises].celldata['pref_ori'].to_numpy(),sessions[ises].celldata['pref_ori'].to_numpy())
    #orientation diff:
    sessions[ises].delta_pref = np.min(np.array([np.abs(dpref+360),np.abs(dpref+180),np.abs(dpref-0),np.abs(dpref-180),np.abs(dpref-360)]),axis=0)
    #direction diff:
    sessions[ises].delta_pref = np.min(np.array([np.abs(dpref+360),np.abs(dpref-0),np.abs(dpref-360)]),axis=0)

deltaoris           = np.unique(sessions[0].delta_pref[~np.isnan(sessions[0].delta_pref)])
ndeltaoris          = len(deltaoris)
rotate_prefori      = params['rotate_prefori']
noise_thr           = params['noise_thr']
corr_thr            = params['corr_thr']

# rf_type             = 'F'
rf_type             = params['rf_type']
# corr_type           = 'noise_cov'
corr_type           = params['corr_type']
noise_thr           = params['noise_thr']
r2_thr              = params['r2_thr']
binresolution       = params['binresolution']
tuned_thr           = params['tuned_thr'] #top percentile of tuned neurons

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
protocol = 'SP'

#%% Show spatial maps per delta ori for the mean correlation
min_counts = params['min_counts']
iap = 0
fig = plot_2D_mean_corr_projs_dori(bin_2d_mean_oris[:,:,:,[iap],:,:],bin_2d_count_oris[:,:,:,[iap],:,:],bincenters_2d,deltaoris,
                                   areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,cmap='magma',
                                   centerthr=centerthr,min_counts=min_counts,gaussian_sigma=gaussian_sigma)
fig.suptitle(areapairs[iap])
my_savefig(fig,os.path.join(savedir,'Projs'),'Collinear_DeltaRF_2D_projs_%s_%s_%s_mean' % (protocol, corr_type, areapairs[iap]))

#%% Show angular tuning of center area (matched RF) for each delta ori:
# fig = plot_corr_angular_tuning_projs_dori(bin_angle_cent_mean_oris[:,:,[iap],:,:],bin_angle_cent_count_oris[:,:,[iap],:,:],bincenters_angle,
#             deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.suptitle(areapairs[iap])
# fig.savefig(os.path.join(savedir,'Projs','Collinear_Tuning_Cent_projs_%s_%s_mean' % (corr_type,areapairs[iap]) + '.png'), format = 'png')

#%% Show angular tuning of surround area (mismatched RF) for each delta ori:
fig = plot_corr_angular_tuning_projs_dori(bin_angle_surr_mean_oris[:,:,[iap],:,:],bin_angle_surr_count_oris[:,:,[iap],:,:],bincenters_angle,
            deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
fig.suptitle(areapairs[iap])
my_savefig(fig,os.path.join(savedir,'Projs'),'Collinear_Tuning_Surr_projs_%s_%s_%s_mean' % (protocol, corr_type, areapairs[iap]))

#%% Show radial tuning for each delta ori:
fig = plot_corr_radial_tuning_projs_dori(bincenters_dist,bin_dist_count_oris,bin_dist_mean_oris,deltaoris,	
                           areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
my_savefig(fig,os.path.join(savedir,'Projs'),'Collinear_Radial_Tuning_projs_%s_%s_%s_mean' % (protocol, corr_type, areapairs[iap]))

# %% Show spatial maps per delta ori for the fraction positive 
# fig = plot_2D_mean_corr_projs_dori(bin_2d_posf_oris[:,:,:,[iap],:,:],bin_2d_count_oris[:,:,:,[iap],:,:],bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
#                         projpairs=projpairs,centerthr=centerthr,min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap=cm_red)
# fig.suptitle(areapairs[iap])
# fig.savefig(os.path.join(savedir,'Projs','Collinear_DeltaRF_2D_projs_%s_%s_posf' % (corr_type,areapairs[iap]) + '.png'), format = 'png')

# #%% Show angular tuning of center area (matched RF) for each delta ori:
# fig = plot_corr_angular_tuning_projs_dori(bin_angle_cent_posf_oris[:,:,[iap],:,:],bin_angle_cent_count_oris[:,:,[iap],:,:],bincenters_angle,
#             deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.suptitle(areapairs[iap])
# fig.savefig(os.path.join(savedir,'Projs','Collinear_Tuning_Cent_projs_%s_%s_posf' % (corr_type,areapairs[iap]) + '.png'), format = 'png')

# #%% Show angular tuning of surround area (mismatched RF) for each delta ori:
# fig = plot_corr_angular_tuning_projs_dori(bin_angle_surr_posf_oris[:,:,[iap],:,:],bin_angle_surr_count_oris[:,:,[iap],:,:],bincenters_angle,
#             deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.suptitle(areapairs[iap])
# fig.savefig(os.path.join(savedir,'Projs','Collinear_Tuning_Surr_projs_%s_%s_posf' % (corr_type,areapairs[iap]) + '.png'), format = 'png')

# #%% Show radial tuning for each delta ori:
# fig = plot_corr_radial_tuning_projs_dori(bincenters_dist,bin_dist_count_oris,bin_dist_posf_oris,deltaoris,	
#                            areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Projs','Collinear_Radial_Tuning_projs_%s_posf' % (corr_type) + '.png'), format = 'png')

# #%% Show spatial maps per delta ori for the fraction negative 
# fig = plot_2D_mean_corr_projs_dori(bin_2d_negf_oris[:,:,:,[iap],:,:],bin_2d_count_oris[:,:,:,[iap],:,:],bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
#                         projpairs=projpairs,centerthr=centerthr,min_counts=min_counts,gaussian_sigma=gaussian_sigma,cmap=cm_blue)
# fig.suptitle(areapairs[iap])
# fig.savefig(os.path.join(savedir,'Projs','Collinear_DeltaRF_2D_projs_%s_%s_negf' % (corr_type,areapairs[iap]) + '.png'), format = 'png')

# #%% Show angular tuning of center area (matched RF) for each delta ori:
# fig = plot_corr_angular_tuning_projs_dori(bin_angle_cent_negf_oris[:,:,[iap],:,:],bin_angle_cent_count_oris[:,:,[iap],:,:],bincenters_angle,
#             deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.suptitle(areapairs[iap])
# fig.savefig(os.path.join(savedir,'Projs','Collinear_Tuning_Cent_projs_%s_%s_negf' % (corr_type,areapairs[iap]) + '.png'), format = 'png')

# #%% Show angular tuning of surround area (mismatched RF) for each delta ori:
# fig = plot_corr_angular_tuning_projs_dori(bin_angle_surr_negf_oris[:,:,[iap],:,:],bin_angle_surr_count_oris[:,:,[iap],:,:],bincenters_angle,
#             deltaoris,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.suptitle(areapairs[iap])
# fig.savefig(os.path.join(savedir,'Projs','Collinear_Tuning_Surr_projs_%s_%s_negf' % (corr_type,areapairs[iap]) + '.png'), format = 'png')

# #%% Show radial tuning for each delta ori:
# fig = plot_corr_radial_tuning_projs_dori(bincenters_dist,bin_dist_count_oris,bin_dist_negf_oris,deltaoris,	
#                            areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)
# fig.savefig(os.path.join(savedir,'Projs','Collinear_Radial_Tuning_projs_%s_negf' % (corr_type) + '.png'), format = 'png')

# #%% Plot the CSI values as function of delta ori for the three different areapairs
# # fig = plot_csi_deltaori_projs(csi_cent_mean_oris[:,[iap],:,:],csi_cent_posf_oris[:,[iap],:,:],csi_cent_negf_oris[:,[iap],:,:],deltaoris,projpairs)
# # fig.savefig(os.path.join(savedir,'Projs','Collinear_CSI_Cent_projs_%s_%s' % (corr_type,areapairs[iap]) + '.png'), format = 'png')

#%% Compute collinear selectivity index:
# csi_cent_mean_oris =  collinear_selectivity_index(bin_angle_cent_mean_oris_ses,bincenters_angle)
iap = 0
csi_surr_mean_oris =  collinear_selectivity_index(bin_angle_surr_mean_oris_ses[:,:,:,[iap],:,:],
                                                  bincenters_angle,bin_angle_surr_count_oris_ses[:,:,:,[iap],:,:],min_counts=200)    
# csi_cent_posf_oris =  collinear_selectivity_index(bin_angle_cent_posf_oris_ses,bincenters_angle)
csi_surr_posf_oris =  collinear_selectivity_index(bin_angle_surr_posf_oris_ses,bincenters_angle,bin_angle_surr_count_oris_ses,min_counts=0)   

# csi_cent_negf_oris =  collinear_selectivity_index(bin_angle_cent_negf_oris_ses,bincenters_angle)
csi_surr_negf_oris =  collinear_selectivity_index(bin_angle_surr_negf_oris_ses,bincenters_angle,bin_angle_surr_count_oris_ses,min_counts=0)   

# Plot the CSI values as function of delta ori for the three different areapairs
fig = plot_csi_deltaori_projs_ses(csi_surr_mean_oris,csi_surr_posf_oris,csi_surr_negf_oris,deltaoris,projpairs)
fig.suptitle(areapairs[iap])
my_savefig(fig,savedir,'Collinear_CSI_Surr_areas_projs_%s_%s' % (corr_type,areapairs[iap]), formats = ['png'])
