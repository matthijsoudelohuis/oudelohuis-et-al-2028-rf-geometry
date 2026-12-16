# -*- coding: utf-8 -*-
"""
Within-area trace correlations during spontaneous activity (SP; V1-V1 and PM-PM) as a function of anatomical
distance and of delta RF, with and without the first FA mode, and split into behavior-related (predicted from
running and video PCs) and behavior-unrelated covariance.
"""

#%% ###################################################
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.decomposition import FactorAnalysis as FA

from rfgeometry.loaddata.session_info import filter_sessions
from rfgeometry.utils.layer_lib import assign_layer
from rfgeometry.utils.plot_lib import * #get all the fixed color schemes
from rfgeometry.utils.corr_lib import *
from rfgeometry.utils.tuning import compute_tuning_wrapper
from rfgeometry.utils.gain_lib import * 
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir = pipeline_dir('05b_SP_distance_deltaRF','out')



#%% ##############################################################################################################
# Load SP sessions, trace correlations and covariance without the first FA mode
# (from 05b_spatial_cov_radial lines 683-728)
# ##############################################################################################################
#%% 

 #####  ######  ####### #     # #######    #    #     # ####### ####### #     #  #####  
#     # #     # #     # ##    #    #      # #   ##    # #       #     # #     # #     # 
#       #     # #     # # #   #    #     #   #  # #   # #       #     # #     # #       
 #####  ######  #     # #  #  #    #    #     # #  #  # #####   #     # #     #  #####  
      # #       #     # #   # #    #    ####### #   # # #       #     # #     #       # 
#     # #       #     # #    ##    #    #     # #    ## #       #     # #     # #     # 
 #####  #       ####### #     #    #    #     # #     # ####### #######  #####   #####  


#%% Load all sessions from certain protocols: 
# sessions,nSessions   = filter_sessions(protocols = ['SP','GR','IM','GN','RF'],filter_areas=['V1','PM']) 
# sessions,nSessions   = filter_sessions(protocols = ['GR','GN'],filter_areas=['V1','PM']) 
sessions,nSessions   = filter_sessions(protocols = ['SP'],filter_areas=['V1','PM'],session_rf=True)  

#%%  Load data properly:                      
for ises in range(nSessions):
    sessions[ises].load_data(load_behaviordata=True, load_calciumdata=True,load_videodata=True,
                                calciumversion=params['calciumversion'])

#%% ##################### Compute pairwise neuronal distances: ##############################
sessions = compute_pairwise_anatomical_distance(sessions)

#%% Compute noise correlations / covariance after subtracting X modes of covariance:
areas = ['V1','PM']
n_components = 20
fa = FA(n_components=n_components)

# comps = np.array([0,1,2,3,4,5,6,7,8,9])
# comps = np.array([1,2,3,4,5,6,7,8])
comps = np.arange(1,n_components)
# comps = np.array(0,)
# comps = np.arange(2,n_components)

for ises,ses in tqdm(enumerate(sessions),total=nSessions,desc='Computing noise correlations'):
    
    [K,N]                           = np.shape(sessions[ises].calciumdata) #get dimensions of response matrix

    # Compute noise correlations from spontaneous activity:
    data                            = zscore(sessions[ises].calciumdata,axis=0)
    sessions[ises].trace_corr       = np.corrcoef(data.T)
    fa.fit(data)
    data_T              = fa.transform(data)
    data_hat            = np.dot(data_T[:,comps], fa.components_[comps,:])       # Reconstruct data
    sessions[ises].noise_cov    = np.cov(data_hat.T)


#%% ##############################################################################################################
# Correlation vs anatomical distance
# (from 05b_spatial_cov_radial lines 730-742)
# ##############################################################################################################
#%% Define the areapairs:
areapairs       = ['V1-V1','PM-PM']
clrs_areapairs  = get_clr_area_pairs(areapairs)

#%% Compute pairwise correlations as a function of pairwise anatomical distance ###################################################################
for corr_type in ['trace_corr','noise_cov']:
    [binmean,binedges] = bin_corr_distance(sessions,areapairs,corr_type=corr_type,
                                           absolute=False)

    #Make the figure per protocol:
    fig = plot_bin_corr_distance(sessions,binmean,binedges,areapairs,corr_type=corr_type)
    my_savefig(fig,savedir,'Corr_anatomicaldist_SP_%s' % (corr_type),formats = ['png'])



#%% ##############################################################################################################
# Correlation vs delta RF: radial profiles
# (from 05b_spatial_cov_radial lines 744-777, restricted to within pairs)
# ##############################################################################################################
#%% #########################################################################################
# Contrast: across areas
areapairs           = ['V1-V1', 'PM-PM']
layerpairs          = ' '
projpairs           = ' '

rf_type             = 'F'  # local override of params['rf_type']
# rf_type             = 'Fsmooth'
# corr_type           = 'trace_corr'
corr_type           = 'noise_cov'  # local override of params['corr_type']
binresolution       = params['binresolution']
normalize           = False
# normalize = True
absolute            = False
# absolute            = True
shufflefield        = None

[bins2d,bin_2d_mean_ses,bin_2d_count_ses,bin_dist_mean_ses,bin_dist_count_ses,binsdRF,
bin_angle_cent_mean_ses,bin_angle_cent_count_ses,bin_angle_surr_mean_ses,
bin_angle_surr_count_ses,binsangle] = bin_corr_deltarf_ses(sessions,rf_type=rf_type,
                        areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                        method='mean',filtersign=None,corr_type=corr_type,noise_thr=100,
                        binresolution=binresolution,normalize=normalize,absolute=absolute,
                        shufflefield=shufflefield,r2_thr=0.1)

#%% Plot radial tuning:
fig = plot_corr_radial_tuning_areas_sessions(binsdRF,bin_dist_count_ses,bin_dist_mean_ses,
                                             areapairs,layerpairs,projpairs,min_counts=100)
my_savefig(fig,savedir,'RadialTuning_Areas_SP_%s' % (corr_type),formats = ['png'])

#%% Plot radial tuning with exponential fits:
fig = plot_corr_radial_tuning_areas(binsdRF,bin_dist_count_ses,bin_dist_mean_ses,areapairs,layerpairs,projpairs)
my_savefig(fig,savedir,'RadialTuning_ExponentialFits_areas_SP_%s_' % (corr_type),formats = ['png'])



#%% ##############################################################################################################
# Behavior-related vs behavior-unrelated covariance (NB: pools all area pairs, areapairs=' ')
# (from 05b_spatial_cov_radial lines 810-977)
# ##############################################################################################################
#%% Behavior related vs non-behavior related variability: 

from sklearn.impute import SimpleImputer
from rfgeometry.utils.regress_lib import *
from rfgeometry.utils.RRRlib import *

#%% 
areas           = ['V1','PM']
n_components    = 20
vidfields       = np.concatenate((['videoPC_%d'%i for i in range(30)],
                            ['pupil_area','pupil_ypos','pupil_xpos']),axis=0)
si              = SimpleImputer()

for ises,ses in tqdm(enumerate(sessions),total=nSessions,desc='Computing noise correlations'):
    
    [K,N]                           = np.shape(sessions[ises].calciumdata) #get dimensions of response matrix

    Y                            = zscore(sessions[ises].calciumdata,axis=0).to_numpy()

    B = np.empty((len(sessions[ises].ts_F),len(vidfields)+1))
    for ifie,field in enumerate(vidfields):
        B[:,ifie] = np.interp(x=sessions[ises].ts_F, xp=sessions[ises].videodata['ts'],
                                        # fp=sessions[ises].videodata['runspeed'])
                                        fp=sessions[ises].videodata[field])
    B[:,-1] = np.interp(x=sessions[ises].ts_F, xp=sessions[ises].behaviordata['ts'],
                                        fp=sessions[ises].behaviordata['runspeed'])

    B                   = si.fit_transform(B)
    B                   = zscore(B,axis=0,nan_policy='omit')

    #Reduced rank regression: 
    B_hat               = LM(Y,B,lam=0)
    Y_hat               = B @ B_hat

    # decomposing and low rank approximation of Y_hat
    rank                = 5
    U, s, V             = svds(Y_hat,k=rank)
    U, s, V             = U[:, ::-1], s[::-1], V[::-1, :]

    S                   = linalg.diagsvd(s,U.shape[0],s.shape[0])

    Y_hat_rr            = U[:,:rank] @ S[:rank,:rank] @ V[:rank,:]

    sessions[ises].noise_cov_B    = np.cov(Y_hat_rr.T)
    np.fill_diagonal(sessions[ises].noise_cov_B,np.nan)

    sessions[ises].noise_cov_noB  = np.cov((Y-Y_hat_rr).T)
    np.fill_diagonal(sessions[ises].noise_cov_noB,np.nan)
 
 
#%% Define the areapairs:
areapairs       = ['V1-V1','PM-PM']
clrs_areapairs  = get_clr_area_pairs(areapairs)

#%% Compute pairwise correlations as a function of pairwise anatomical distance ###################################################################
# for corr_type in ['noise_cov_B','noise_cov_noB']:
#     [binmean,binedges] = bin_corr_distance(sessions,areapairs,corr_type=corr_type,
#                                            absolute=False)

#     #Make the figure per protocol:
#     fig = plot_bin_corr_distance(sessions,binmean,binedges,areapairs,corr_type=corr_type)
#     # my_savefig(fig,savedir,'Corr_anatomicaldist_SP_%s' % (corr_type),formats = ['png'])

[binmean_B,binedges] = bin_corr_distance(sessions,areapairs=' ',corr_type='noise_cov_B',absolute=False)
[binmean_noB,binedges] = bin_corr_distance(sessions,areapairs=' ',corr_type='noise_cov_noB',absolute=False)

binmean = np.concatenate((binmean_B,binmean_noB),axis=1)

#%% Plot correlation as a function of anatomical distance

corrtypes = ['noise_cov_B','noise_cov_noB']
corrtypelabelss = ['Beh. related','Beh. unrelated']

clrs = ['#7F7F7F','#D55E00']
fig,axes = plt.subplots(1,1,figsize=panel_figsize())
handles = []
ax = axes
for ict,corr_type in enumerate(corrtypes):
    for ises in range(len(sessions)):
        ax.plot(binedges[:-1],binmean[ises,ict,:].squeeze(),color=clrs[ict])
    handles.append(shaded_error(ax=ax,x=binedges[:-1],y=binmean[:,ict,:].squeeze(),
                                error='sem',color=clrs[ict]))
    # plt.savefig(os.path.join(savedir,'NoiseCorr_distRF_RegressOut_' + areapair + '_' + sessions[sesidx].sessiondata['session_id'][0] + '.png'), format = 'png')

ax.legend(handles,corrtypelabelss,loc='upper right',frameon=False)	
ax.set_xlabel('Anatomical distance ($\mu$m)')
ax.set_ylabel('Correlation')
ax.set_xlim([20,600])
ax_nticks(ax,3)
ax.set_ylim([0,0.03])
ax.set_aspect('auto')
ax.tick_params(axis='both', which='major')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,savedir,'RadialTuning_BehaviorRelated_SP_%dsessions' % nSessions,formats = ['png'])


#%% #########################################################################################
# Contrast: across areas
areapairs           = ['V1-V1','PM-PM','V1-PM']
areapairs           = ' '
layerpairs          = ' '
projpairs           = ' '

rf_type             = 'F'  # local override of params['rf_type']
# rf_type             = 'Fsmooth'
# corr_type           = 'trace_corr'
corr_type           = 'noise_cov_B'  # local override of params['corr_type']
binresolution       = 5  # local override of params['binresolution']
normalize           = False
# normalize = True
absolute            = False
# absolute            = True
shufflefield        = None

[bins2d,bin_2d_mean_ses,bin_2d_count_ses,bin_dist_mean_ses_B,bin_dist_count_ses,binsdRF,
bin_angle_cent_mean_ses,bin_angle_cent_count_ses,bin_angle_surr_mean_ses,
bin_angle_surr_count_ses,binsangle] = bin_corr_deltarf_ses(sessions,rf_type=rf_type,
                        areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                        method='mean',filtersign=None,corr_type=corr_type,noise_thr=100,
                        binresolution=binresolution,normalize=normalize,absolute=absolute,
                        shufflefield=shufflefield,r2_thr=0.1)

corr_type           = 'noise_cov_noB'  # local override of params['corr_type']

[bins2d,bin_2d_mean_ses,bin_2d_count_ses,bin_dist_mean_ses_noB,bin_dist_count_ses,binsdRF,
bin_angle_cent_mean_ses,bin_angle_cent_count_ses,bin_angle_surr_mean_ses,
bin_angle_surr_count_ses,binsangle] = bin_corr_deltarf_ses(sessions,rf_type=rf_type,
                        areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                        method='mean',filtersign=None,corr_type=corr_type,noise_thr=100,
                        binresolution=binresolution,normalize=normalize,absolute=absolute,
                        shufflefield=shufflefield,r2_thr=0.1)

#%% 
np.shape(bin_dist_mean_ses)

binmean = np.concatenate((np.squeeze(bin_dist_mean_ses_B),np.squeeze(bin_dist_mean_ses_noB)),axis=2)
binmean = np.concatenate((bin_dist_mean_ses_B,bin_dist_mean_ses_noB),axis=2)
binmean = np.squeeze(binmean)
binmean = np.transpose(binmean,(0,2,1))

#%% Plot correlation as a function of delta RF:
corrtypes = ['noise_cov_B','noise_cov_noB']
corrtypelabelss = ['Beh. related','Beh. unrelated']

clrs = ['#7F7F7F','#D55E00']
fig,axes = plt.subplots(1,1,figsize=panel_figsize())
handles = []
ax = axes
for ict,corr_type in enumerate(corrtypes):
    for ises in range(len(sessions)):
        ax.plot(binsdRF,binmean[ises,ict,:].squeeze(),color=clrs[ict])
    handles.append(shaded_error(ax=ax,x=binsdRF,y=binmean[:,ict,:].squeeze(),
                                error='sem',color=clrs[ict]))
    # plt.savefig(os.path.join(savedir,'NoiseCorr_distRF_RegressOut_' + areapair + '_' + sessions[sesidx].sessiondata['session_id'][0] + '.png'), format = 'png')

ax.legend(handles,corrtypelabelss,loc='upper right',frameon=False)	
ax.set_xlabel('Delta RF (deg)')
ax.set_ylabel('Correlation')
# ax.set_xticks([20,600])
ax_nticks(ax,5)
ax.set_ylim([0,0.017])
ax.set_aspect('auto')
ax.tick_params(axis='both', which='major')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,savedir,'DeltaRF_RadialTuning_BehaviorRelated_SP_%dsessions' % nSessions,formats = ['png'])
