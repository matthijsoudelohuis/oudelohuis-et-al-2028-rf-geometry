# -*- coding: utf-8 -*-
"""
Across-area (V1-PM) trace correlations during spontaneous activity (SP) as a function of delta RF: radial
profiles per session and with exponential fits.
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
savedir = pipeline_dir('06b_SP_deltaRF_across','out')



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
# Correlation vs delta RF: radial profiles
# (from 05b_spatial_cov_radial lines 744-777, restricted to across pairs)
# ##############################################################################################################
#%% #########################################################################################
# Contrast: across areas
areapairs           = ['V1-PM']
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
