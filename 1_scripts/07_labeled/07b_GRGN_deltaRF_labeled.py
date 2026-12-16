# -*- coding: utf-8 -*-
"""
Pairwise correlations in GR and GN sessions per projection pair (unlabeled/labeled) as a function of anatomical
distance and delta RF, within V1 and PM and across V1-PM: radial profiles with RF and label shuffles, the
covariance dimensions per projection pair, 2D distributions of correlation values per delta RF bin and the
fraction of positively and negatively correlated pairs.
"""

#%% ###################################################
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from rfgeometry.loaddata.session_info import filter_sessions
from rfgeometry.utils.layer_lib import assign_layer
from rfgeometry.utils.plot_lib import * #get all the fixed color schemes
from rfgeometry.utils.corr_lib import *
from rfgeometry.utils.tuning import compute_tuning_wrapper
from rfgeometry.utils.gain_lib import * 
from rfgeometry.utils.arrayop_lib import nanweightedaverage
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir = pipeline_dir('07b_GRGN_deltaRF_labeled','out')


#%% #############################################################################
session_list        = np.array([['LPE10919','2023_11_06']])

session_list        = np.array([['LPE09665','2023_03_21'], #GR
                                ['LPE10919','2023_11_06']]) #GR

sessions,nSessions   = filter_sessions(protocol = 'GR',session_list=session_list)
# sessions,nSessions   = load_sessions(protocol = 'SP',session_list=session_list)

#%% Load all sessions from certain protocols: 
# sessions,nSessions   = filter_sessions(protocols = ['SP','GR','IM','GN','RF'],filter_areas=['V1','PM']) 
sessions,nSessions   = filter_sessions(protocols = ['GR','GN'],filter_areas=['V1','PM'],session_rf=True)  
# sessions,nSessions   = filter_sessions(protocols = ['RF'],filter_areas=['V1','PM'],session_rf=True)  

#%% Remove sessions with too much drift in them:
sessiondata         = pd.concat([ses.sessiondata for ses in sessions]).reset_index(drop=True)
sessions_in_list    = np.where(~sessiondata['session_id'].isin(params['exclude_sessions_drift']))[0]
# sessions_in_list    = np.where(~sessiondata['session_id'].isin(['LPE12013_2024_05_02','LPE10884_2023_10_20','LPE10885_2023_10_19','LPE09830_2023_04_12']))[0]
sessions            = [sessions[i] for i in sessions_in_list]
nSessions           = len(sessions)

#%%  Load data properly:        
calciumversion = params['calciumversion']
# calciumversion = 'deconv'
for ises in range(nSessions):
    sessions[ises].load_respmat(load_behaviordata=True, load_calciumdata=True,load_videodata=True,
                                calciumversion=calciumversion,keepraw=False)
                                # calciumversion=calciumversion,keepraw=True,filter_hp=0.01)

#%%  Load data properly:        
# calciumversion = 'dF'
calciumversion = params['calciumversion']

for ises in range(nSessions):
    sessions[ises].load_respmat(load_behaviordata=True, load_calciumdata=True,load_videodata=True,
                                calciumversion=calciumversion,keepraw=True)
                                # calciumversion=calciumversion,keepraw=True,filter_hp=0.01)
    
    # detrend(sessions[ises].calciumdata,type='linear',axis=0,overwrite_data=True)
    # sessions[ises] = compute_trace_correlation([sessions[ises]],binwidth=0.2,uppertriangular=False)[0]
    sessions[ises] = compute_trace_correlation([sessions[ises]],binwidth=0.5,uppertriangular=False)[0]
    delattr(sessions[ises],'videodata')
    delattr(sessions[ises],'behaviordata')
    delattr(sessions[ises],'calciumdata')

#%% ##################### Compute pairwise neuronal distances: ##############################
sessions = compute_pairwise_anatomical_distance(sessions)

#%% ##################### Smooth receptive field from Fneu gauss fit again #################
# This is overriding any Fsmooth values from preprocessing
# sessions = smooth_rf(sessions,radius=50,rf_type='Fneu',mincellsFneu=5)
# sessions = exclude_outlier_rf(sessions) 
# sessions = replace_smooth_with_Fsig(sessions) 

#%% ########################### Compute tuning metrics: ###################################
sessions = compute_tuning_wrapper(sessions)

#%% ########################## Compute signal and noise correlations: ############################
sessions = compute_signal_noise_correlation(sessions,uppertriangular=False)
# sessions = compute_signal_noise_correlation(sessions,uppertriangular=False,filter_stationary=True)
# sessions = compute_signal_noise_correlation(sessions,uppertriangular=False,remove_method='GM')
# sessions = compute_signal_noise_correlation(sessions,uppertriangular=False,remove_method='PCA',remove_rank=1)
# sessions = compute_signal_noise_correlation(sessions,uppertriangular=False,filtersig=False,remove_method='RRR',remove_rank=2)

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

# plt.imshow(sessions[0].noise_corr,vmin=-0.03,vmax=0.05)

# #%% 
# sessions = corr_shuffle(sessions,method='random')

#%%
colors = [(0, 0, 0), (1, 0, 0), (1, 1, 1)] # first color is black, last is red
cm_red = LinearSegmentedColormap.from_list("Custom", colors, N=20)
colors = [(0, 0, 0), (0, 0, 1), (1, 1, 1)] # first color is black, last is red
cm_blue = LinearSegmentedColormap.from_list("Custom", colors, N=20)

centerthr           = [15,15,15,15]  # local override of params['centerthr']

# 2024_11_03:
# df or deconv? dF
# Fsmooth of Fneu overriding
# taking Fsmooth RF as rf_type
# noise correlations without any gain subtraction or PCA removal
# Results: within area NC drop with distance, across areas, NC increase with distance
# V1-PM lab and unl show different pattern: V1lab-PMunl show decrease that increases with delta RF
# V1unl-PMlab show peak at intermediate delta RF (30 deg)
# V1lab-PMlab too little data?
# for across area comparison (without labeling), no filternear to get more neuron pairs



#%% ##############################################################################################################
# Correlation vs anatomical distance per projection pair
# (from 05b_spatial_cov_radial lines 165-185)
# ##############################################################################################################
#%% 
#%% #########################################################################################
# Contrast: across areas
areapairs           = ['V1-V1','PM-PM']
# areapairs           = ['V1-PM']
# areapairs           = ['PM-PM']
# layerpairs          = ['L2/3-L2/3']
# layerpairs          = ['L2/3-L5']
# layerpairs          = ['L5-L5']
layerpairs          = ' '
projpairs           = ' '
projpairs           = ['unl-unl', 'unl-lab', 'lab-lab']

[bincenters_2d,bin_2d,bin_2d_count,bin_dist,bin_dist_count,binsdRF,bin_angle_cent,bin_angle_cent_count,bin_angle_surr,bin_angle_surr_count,bincenters_angle] = \
    bin_corr_deltaxy(sessions,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                 corr_type='noise_cov',  # local override of params['corr_type']
                 noise_thr=20,onlysameplane=False,binresolution=20,
                 normalize=False,filtersign=None,corr_thr=0.05,shufflefield=None)

fig = plot_bin_corr_distance_projs(binsdRF,bin_dist,areapairs,layerpairs,projpairs)



#%% ##############################################################################################################
# Correlation vs delta RF per projection pair
# (from 05a_GRGN_spatial_corr lines 377-475)
# ##############################################################################################################
#%% #########################################################################################
# Contrast: across projections:
areapairs           = ['V1-V1','PM-PM','V1-PM']
# areapairs           = ['V1-PM']
projpairs           = ['unl-unl','unl-lab','lab-unl','lab-lab']
layerpairs          = ' '
# layerpairs          = ['L2/3-L2/3']
# layerpairs          = ['L2/3-L5']

corr_thr            = params['corr_thr'] #thr in percentile of total corr for significant pos or neg
rf_type             = 'F'  # local override of params['rf_type']
corr_type           = params['corr_type']
corr_type           = 'noise_cov'  # local override of params['corr_type']
# corr_type           = 'trace_corr'
# corr_type           = 'sig_corr'
binresolution       = params['binresolution']
shufflefield        = None
# shufflefield        = 'corrdata'
# shufflefield      = 'labeled'
shufflefield      = 'RF'

# [bins2d,bin_2d_mean,bin_2d_count,bin_dist_mean,bin_dist_count,binsdRF,
# bin_angle_cent_mean,bin_angle_cent_count,bin_angle_surr_mean,
# bin_angle_surr_count,binsangle] = bin_corr_deltarf(sessions,rf_type=rf_type,
#                         areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
#                         method='mean',filtersign=None,corr_type=corr_type,noise_thr=20,
#                         binresolution=7.5,normalize=False)

# [_,bin_2d_posf,_,bin_dist_posf,_,_,bin_angle_cent_posf,_,bin_angle_surr_posf,_,_] = bin_corr_deltarf(sessions,
#                         areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,rf_type=rf_type,
#                         method='frac',filtersign='pos',corr_type=corr_type,noise_thr=20,corr_thr=corr_thr,
#                         binresolution=7.5)

# [_,bin_2d_negf,_,bin_dist_negf,_,_,bin_angle_cent_negf,_,bin_angle_surr_negf,_,_] = bin_corr_deltarf(sessions,
#                         areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,rf_type=rf_type,
#                         method='frac',filtersign='neg',corr_type=corr_type,noise_thr=20,corr_thr=corr_thr,
#                         binresolution=7.5)

[bins2d,bin_2d_mean_ses,bin_2d_count_ses,bin_dist_mean_ses,bin_dist_count_ses,binsdRF,
bin_angle_cent_mean_ses,bin_angle_cent_count_ses,bin_angle_surr_mean_ses,
bin_angle_surr_count_ses,binsangle] = bin_corr_deltarf_ses(sessions,rf_type=rf_type,
                        areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                        method='mean',filtersign=None,corr_type=corr_type,noise_thr=20,
                        binresolution=binresolution,normalize=False,shufflefield=shufflefield)

# [_,bin_2d_posf_ses,_,bin_dist_posf_ses,_,_,
#  bin_angle_cent_posf_ses,_,bin_angle_surr_posf_ses,_,_] = bin_corr_deltarf_ses(sessions,
#                         areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,rf_type=rf_type,
#                         method='frac',filtersign='pos',corr_type=corr_type,noise_thr=20,corr_thr=corr_thr,
#                         binresolution=binresolution,shufflefield=shufflefield)

# [_,bin_2d_negf_ses,_,bin_dist_negf_ses,_,_,bin_angle_cent_negf_ses,_,bin_angle_surr_negf_ses,_,_] = bin_corr_deltarf_ses(sessions,
#                         areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,rf_type=rf_type,
#                         method='frac',filtersign='neg',corr_type=corr_type,noise_thr=20,corr_thr=corr_thr,
#                         binresolution=binresolution,shufflefield=shufflefield)

# bin_2d_mean = nanweightedaverage(bin_2d_mean_ses,weights=bin_2d_count_ses,axis=0)
# bin_2d_posf = nanweightedaverage(bin_2d_posf_ses,weights=bin_2d_count_ses,axis=0)
# bin_2d_negf = nanweightedaverage(bin_2d_negf_ses,weights=bin_2d_count_ses,axis=0)
# bin_2d_count = np.nansum(bin_2d_count_ses,axis=0)

# bin_dist_mean = nanweightedaverage(bin_dist_mean_ses,weights=bin_dist_count_ses,axis=0)
# bin_dist_posf = nanweightedaverage(bin_dist_posf_ses,weights=bin_dist_count_ses,axis=0)
# bin_dist_negf = nanweightedaverage(bin_dist_negf_ses,weights=bin_dist_count_ses,axis=0)
# bin_dist_count = np.nansum(bin_dist_count_ses,axis=0)

#%% Plot radial tuning:
fig = plot_corr_radial_tuning_projs(binsdRF,bin_dist_count_ses,bin_dist_mean_ses,areapairs,layerpairs,projpairs,datatype='Correlation')
# fig,fig2 = plot_corr_radial_tuning_projs(binsdRF,bin_dist_count_ses,bin_dist_mean_ses,areapairs,layerpairs,projpairs,datatype='Correlation')
# fig = plot_corr_radial_tuning_projs(binsdRF,bin_dist_count,bin_dist_mean,areapairs,layerpairs,projpairs,datatype='Correlation')
# axes = fig.get_axes()
# axes[0].set_ylim([-0.05,0.05])

my_savefig(fig,savedir,'RadialTuning_projs_%s_mean_GRGN_shuf' % corr_type)
# fig.savefig(os.path.join(savedir,'RadialTuning_projs_%s_mean_GRGN' % (corr_type) + '.png'), format = 'png')
# fig.savefig(os.path.join(savedir,'RadialTuning_projs_%s_mean_GRGN' % (corr_type) + '.pdf'), format = 'pdf')
# fig2.savefig(os.path.join(savedir,'RadialTuning_projs_%s_mean_GRGN_stats' % (corr_type) + '.png'), format = 'png')
# fig2.savefig(os.path.join(savedir,'RadialTuning_projs_%s_mean_GRGN_stats' % (corr_type) + '.pdf'), format = 'pdf')

fig = plot_corr_radial_tuning_projs(binsdRF,bin_dist_count_ses,bin_dist_posf_ses,areapairs,layerpairs,projpairs,datatype='Fraction')
my_savefig(fig,savedir,'RadialTuning_projs_%s_posf_GRGN' % corr_type)
my_savefig(fig2,savedir,'RadialTuning_projs_%s_posf_GRGN_stats' % corr_type)

fig = plot_corr_radial_tuning_projs(binsdRF,bin_dist_count_ses,bin_dist_negf_ses,areapairs,layerpairs,projpairs,datatype='Fraction')
my_savefig(fig,savedir,'RadialTuning_projs_%s_negf_GRGN' % corr_type)
my_savefig(fig2,savedir,'RadialTuning_projs_%s_negf_GRGN_stats' % corr_type)


#%% 
# fig = plot_mean_corr_projs(binsdRF,bin_dist_count,bin_dist_mean,areapairs,layerpairs,projpairs)
# # fig.savefig(os.path.join(savedir,'deltaRF','Corr_deltaRF_V1PM_%s_%s_%s_GMsub_projs_GRGN' % (rf_type,corr_type,calciumversion) + '.pdf'), format = 'pdf')
# # fig.savefig(os.path.join(savedir,'deltaRF','Corr_deltaRF_V1PM_%s_%s_%s_GMsub_projs_GRGN' % (rf_type,corr_type,calciumversion) + '.png'), format = 'png')
# fig.savefig(os.path.join(savedir,'deltaRF','1DRF','Corr_deltaRF_V1PM_%s_%s_%s_projs_GRGN' % (rf_type,corr_type,calciumversion) + '.pdf'), format = 'pdf')
# fig.savefig(os.path.join(savedir,'deltaRF','1DRF','Corr_deltaRF_V1PM_%s_%s_%s_projs_GRGN' % (rf_type,corr_type,calciumversion) + '.png'), format = 'png')

# fig = plot_mean_frac_corr_projs(bins2d,bin_2d_count,bin_2d_mean,bin_2d_posf,bin_2d_negf,
#                         binsdRF,bin_dist_count,bin_dist_mean,bin_dist_posf,bin_dist_negf,areapairs,layerpairs,projpairs)
# fig.savefig(os.path.join(savedir,'deltaRF','1DRF','CorrFrac_deltaRF_V1PM_%s_%s_%s_projs_GRGN' % (rf_type,corr_type,calciumversion) + '.png'), format = 'png')



#%% ##############################################################################################################
# Correlation vs delta RF per projection pair
# (from 05b_spatial_cov_radial lines 380-428)
# ##############################################################################################################
#%% #########################################################################################
# Contrast: across projections:
areapairs           = ['V1-V1','PM-PM','V1-PM']
# areapairs           = ['V1-PM']
projpairs           = ['unl-unl','unl-lab','lab-unl','lab-lab']
# projpairs           = ['unl-unl']
layerpairs          = ' '
# layerpairs          = ['L2/3-L2/3']
# layerpairs          = ['L2/3-L5']

rf_type             = 'F'  # local override of params['rf_type']
# rf_type             = 'Fsmooth'
corr_type           = 'noise_cov'  # local override of params['corr_type']
# corr_type           = 'noise_corr'
# corr_type           = 'trace_corr'

binresolution       = params['binresolution']
# normalize           = True
normalize           = False
# absolute            = True
absolute            = False
shufflefield        = None

# shufflefield        = 'corrdata'
# shufflefield      = 'labeled'
# shufflefield      = 'RF'

[bins2d,bin_2d_mean_ses,bin_2d_count_ses,bin_dist_mean_ses,bin_dist_count_ses,binsdRF,
bin_angle_cent_mean_ses,bin_angle_cent_count_ses,bin_angle_surr_mean_ses,
bin_angle_surr_count_ses,binsangle] = bin_corr_deltarf_ses(sessions,rf_type=rf_type,
                        areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                        method='mean',filtersign=None,corr_type=corr_type,noise_thr=100,
                        binresolution=binresolution,normalize=normalize,absolute=absolute,
                        shufflefield=shufflefield,r2_thr=0.1)

#%% Plot radial tuning:
min_counts          = params['min_counts']
# fig = plot_corr_radial_tuning_projs(binsdRF,bin_dist_count_ses[idx_ses],bin_dist_mean_ses[idx_ses],areapairs,layerpairs,projpairs,datatype='Correlation')

# fig = plot_corr_radial_tuning_areas_sessions(binsdRF,bin_dist_count_ses[idx_ses],bin_dist_mean_ses[idx_ses],areapairs,layerpairs,projpairs)

fig = plot_corr_radial_tuning_projs(binsdRF,bin_dist_count_ses,bin_dist_mean_ses,areapairs,
                                    layerpairs,projpairs,datatype='Correlation',min_counts=min_counts)
# fig = plot_corr_radial_tuning_projs(binsdRF,bin_dist_count,bin_dist_mean,areapairs,layerpairs,projpairs,datatype='Correlation')

my_savefig(fig,os.path.join(savedir,'RadialTuning'),'RadialTuning_projs_%s_mean' % corr_type)
# fig.savefig(os.path.join(savedir,'RadialTuning','RadialTuning_projs_%s_mean_shuf' % (corr_type) + '.png'), format = 'png')
# fig.savefig(os.path.join(savedir,'RadialTuning_projs_%s_mean_GRGN_shuf' % (corr_type) + '.pdf'), format = 'pdf')



#%% ##############################################################################################################
# Spatial structure per covariance dimension, per projection pair
# (from 05b_spatial_cov_radial lines 607-682)
# ##############################################################################################################
#%% 
areapairs           = ['V1-V1','PM-PM','V1-PM']
# areapairs           = ['V1-PM']
projpairs           = ['unl-unl','unl-lab','lab-unl','lab-lab']
layerpairs          = ' '
n_components        = 20

bins_RF,spatial_cov_rf,bins_XYZ,spatial_cov_xyz = regress_cov_dim(sessions,areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs,
                    corr_type='noise_cov',rf_type='F',minpairs=50,
                    # corr_type='noise_corr',rf_type='F',min_pairs=50,
                    r2_thr=0.1,noise_thr=100,n_components=n_components)

#%% 
ilp = 0
# clrs = sns.color_palette('Spectral',len(bindims))
clrs_projpairs = get_clr_labelpairs(projpairs)

fig,axes = plt.subplots(len(bindims),nareapairs,figsize=panel_figsize(nareapairs,len(bindims)),sharex=True,sharey=True)
for iap in range(nareapairs):
    for ibdim,bdim in enumerate(bindims):
        ax = axes[ibdim,iap]
        for ipp,projpair in enumerate(projpairs):
            data = spatial_cov_rf[np.ix_(range(nSessions),bdim,range(len(bins_RF)),[iap],[ilp],[ipp])]
        
            ax.plot(bins_RF,np.nanmean(data,axis=(0,1,3,4,5)),
                    color=clrs_projpairs[ipp],label=projpair)
    
        # for ises in range(nSessions):
        # ax.plot(range(n_components),spatial_cov_rf[ises,:,iap,ilp,ipp],axis=(1,2,3)),alpha=0.5)
        ax.axhline(0,ls=':',color='k',alpha=0.5)
        if ibdim == 0:
            ax.set_title('%s' % (areapairs[iap]),c=clrs_areapairs[iap])
        if ibdim == len(bindims)-1:
            ax.set_xlabel('Delta RF (deg)')
        ax_nticks(ax,3)
        if iap == 0:
            ax.set_ylabel('Cov (%s)' % (bindimlabels[ibdim]))
        if iap==nareapairs-1:
            ax.legend(projpairs,frameon=False,bbox_to_anchor=(1,0.9))
ax.set_xlim([0,45])
ax.set_ylim([-0.05,0.15])
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,savedir,'CrossArea_Spatial_Cov_RF_%dsessions_projpairs' % (nSessions),formats=['png'])

#%% 
ilp = 0
# clrs = sns.color_palette('Spectral',len(bindims))
clrs_projpairs = get_clr_labelpairs(projpairs)

fig,axes = plt.subplots(len(bindims),nareapairs,figsize=panel_figsize(nareapairs,len(bindims)),sharex=True,sharey=True)
for iap in range(nareapairs):
    for ibdim,bdim in enumerate(bindims):
        ax = axes[ibdim,iap]
        for ipp,projpair in enumerate(projpairs):
            data = spatial_cov_xyz[np.ix_(range(nSessions),bdim,range(len(bins_XYZ)),[iap],[ilp],[ipp])]
        
            ax.plot(bins_XYZ,np.nanmean(data,axis=(0,1,3,4,5)),
                    color=clrs_projpairs[ipp],label=projpair)
    
        ax_nticks(ax,3)
        ax.axhline(0,ls=':',color='k',alpha=0.5)
        if ibdim == 0:
            ax.set_title('%s' % (areapairs[iap]),c=clrs_areapairs[iap])
        if ibdim == len(bindims)-1:
            ax.set_xlabel('Delta XYZ (um)')
        if iap == 0:
            ax.set_ylabel('Cov (%s)' % (bindimlabels[ibdim]))
        if iap==nareapairs-1:
            ax.legend(projpairs,frameon=False,bbox_to_anchor=(1,0.9))
ax.set_xlim([0,750])
ax.set_ylim([-0.05,0.1])
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,savedir,'CrossArea_Spatial_Cov_XYZ_%dsessions_projpairs' % (nSessions))



#%% ##############################################################################################################
# Distributions of correlation values per delta RF bin, per projection pair
# (from 05a_GRGN_spatial_corr lines 512-716)
# ##############################################################################################################




# #%% #########################################################################################
# # Contrast: across areas, layers and projection pairs:
# areapairs           = ['V1-V1','PM-PM','V1-PM']
# layerpairs          = ['L2/3-L2/3','L2/3-L5','L5-L2/3','L5-L5']
# projpairs           = ['unl-unl','unl-lab','lab-unl','lab-lab']
# #If you override any of these with input to the deltarf bin function as ' ', then these pairs will be ignored

# #%%
# sessions = compute_signal_noise_correlation(sessions,uppertriangular=False)
# # sessions = compute_signal_noise_correlation(sessions,uppertriangular=False,remove_method='PCA',remove_rank=1)

# #%% Make the 2D, 1D and center surround averages for each protocol and areapair and projpair (not layerpair)
# binres              = 5
# # rf_type             = 'Fneugauss'
# rf_type             = 'Fsmooth'
# filtersign          = None
# filternear          = True
# corr_type           = 'sig_corr'
# # corr_type           = 'noise_corr'
# # corr_type           = 'trace_corr'

# # for prot in ['GN','GR','IM','SP','RF']:
# for prot in [['GN','GR']]:
# # for prot in ['RF']:
# # for prot in ['IM']:
# # for prot in ['GR']:
#     sessiondata         = pd.concat([ses.sessiondata for ses in sessions]).reset_index(drop=True)
#     # sessions_in_list    = np.where(sessiondata['protocol'].isin([prot]))[0]
#     sessions_in_list    = np.where(sessiondata['protocol'].isin(prot))[0]
#     sessions_subset     = [sessions[i] for i in sessions_in_list]

#     [binmean,bincounts,bincenters] = bin_2d_corr_deltarf(sessions_subset,areapairs=areapairs,layerpairs=' ',projpairs=projpairs,
#                                 corr_type=corr_type,binresolution=binres,rf_type=rf_type,normalize=False,
#                                 sig_thr = 0.001,filternear=filternear)
    
#     # filestring = '%s_%s_%s_PCA1_proj' % (corr_type,rf_type,prot[0]+prot[1])
#     filestring = '%s_%s_%s_proj' % (corr_type,rf_type,prot)

#     if np.any(bincounts):
#         fig = plot_2D_corr_map(binmean,bincounts,bincenters,min_counts = 1,gaussian_sigma=1,
#                                 areapairs=areapairs,layerpairs=' ',projpairs=projpairs)
#         fig.suptitle(filestring)
#         plt.tight_layout()
#         # fig.savefig(os.path.join(savedir,'deltaRF','DeltaRF_2D_%s' % filestring + '.png'), format = 'png')
#         # fig.savefig(os.path.join(savedir,'deltaRF','DeltaRF_2D_%s' % filestring + '.pdf'), format = 'pdf')
    
#         fig = plot_1D_corr_areas_projs(binmean,bincounts,bincenters,min_counts = 1,
#                                 areapairs=areapairs,layerpairs=' ',projpairs=projpairs)
#         fig.suptitle(filestring)
#         plt.tight_layout()
#         # fig.savefig(os.path.join(savedir,'deltaRF','DeltaRF_1D_%s' % filestring + '.png'), format = 'png')
#         # fig.savefig(os.path.join(savedir,'deltaRF','DeltaRF_1D_%s' % filestring + '.pdf'), format = 'pdf')

#         fig = plot_center_surround_corr_areas_projs(binmean,bincenters,centerthr=15,layerpairs=' ',areapairs=areapairs,projpairs=projpairs)
#         fig.suptitle(filestring)
#         plt.tight_layout()
#         # fig.savefig(os.path.join(savedir,'deltaRF','DeltaRF_CS_%s' % filestring + '.png'), format = 'png')
#         # fig.savefig(os.path.join(savedir,'deltaRF','DeltaRF_CS_%s' % filestring + '.pdf'), format = 'pdf')

#%% Make a 2D histogram with the distribution of correlation values for each delta RF bin
binres_rf           = 5
binres_corr         = 0.1
rf_type             = params['rf_type']
filternear          = False
# corr_type           = 'noise_corr'
corr_type           = 'trace_corr'  # local override of params['corr_type']
# corr_type           = 'trace_corr'
# corr_type           = 'sig_corr'

#%% #########################################################################################
# Contrast: across areas, layers and projection pairs:
areapairs           = ['V1-V1','PM-PM','V1-PM']
layerpairs          = ['L2/3-L2/3','L2/3-L5','L5-L2/3','L5-L5']
projpairs           = ['unl-unl','unl-lab','lab-unl','lab-lab']
#If you override any of these with input to the deltarf bin function as ' ', then these pairs will be ignored

for prot in [['GN','GR']]:
    sessiondata         = pd.concat([ses.sessiondata for ses in sessions]).reset_index(drop=True)
    # sessions_in_list    = np.where(sessiondata['protocol'].isin([prot]))[0]
    sessions_in_list    = np.where(sessiondata['protocol'].isin(prot))[0]
    sessions_subset     = [sessions[i] for i in sessions_in_list]

    # [bincounts,bincenters_rf,bincenters_corr] = bin_2d_rangecorr_deltarf(sessions_subset,areapairs=areapairs,layerpairs=['L2/3-L2/3'],projpairs=projpairs,
    #                             corr_type=corr_type,binres_rf=binres_rf,binres_corr=binres_corr,rf_type=rf_type,
    #                             r2_thr=0.2,filternear=filternear,noise_thr=20)

    [bincounts,bincenters_rf,bincenters_corr] = bin_2d_rangecorr_deltarf(sessions_subset,
                    areapairs=areapairs,layerpairs=' ',projpairs=projpairs,corr_type=corr_type,
                    binres_rf=binres_rf,binres_corr=binres_corr,rf_type=rf_type,r2_thr=0.2,filternear=filternear,noise_thr=20)
    
    # filestring = '%s_%s_%s_PCA1_proj' % (corr_type,rf_type,prot[0]+prot[1])
    filestring = '%s_%s_%s_proj' % (corr_type,rf_type,calciumversion)
    # filestring = '%s_%s_%s_GMsub_proj' % (corr_type,rf_type,calciumversion)

    if np.any(bincounts):
        fig = plot_2D_rangecorr_map(bincounts,bincenters_rf,bincenters_corr,gaussian_sigma=1.5,
                                areapairs=areapairs,layerpairs=' ',projpairs=projpairs)
        fig.suptitle(filestring)
        my_savefig(fig,os.path.join(savedir,'deltaRF'),'DeltaRF_2D_rangecorr_norm0_%s' % filestring)
        # fig.savefig(os.path.join(savedir,'deltaRF','DeltaXY_2D_%s' % filestring + '.png'), format = 'png')

# %% 
sessions = compute_signal_noise_correlation(sessions,uppertriangular=False,remove_method='PCA',remove_rank=1)
sessions = compute_signal_noise_correlation(sessions,uppertriangular=False,remove_method='GM')
sessions = compute_signal_noise_correlation(sessions,uppertriangular=False)

#%% Make a 2D histogram with the distribution of correlation values for each delta RF bin
binres_rf           = 5
rf_type             = params['rf_type']
filternear          = False
# corr_type           = 'noise_corr'
corr_type           = 'trace_corr'  # local override of params['corr_type']
# corr_type           = 'sig_corr'

# RF based on interpolation of Fneu of good cells, so Fsmooth
# NOT yet noise corr without GM substraction
# trace_corr!! 
# noise thr = 20
# corr thr = 0.025 or 0.05
# r2_thr = 0.2
# Filter near is false
# min_counts = 100
# filestring = '%s_%s_%s_GMsub_proj' % (corr_type,rf_type,calciumversion)
filestring = '%s_%s_%s_proj' % (corr_type,rf_type,calciumversion)

for prot in [['GN','GR']]:
    filestring          = '%s_%s_%s_proj' % (corr_type,rf_type,calciumversion)
    [bincounts,binpos,binneg,bincenters_rf] = bin_1d_fraccorr_deltarf(sessions,areapairs=areapairs,layerpairs=' ',projpairs=projpairs,corr_type=corr_type,binres_rf=binres_rf,rf_type=rf_type,
                                r2_thr = 0.2,filternear=filternear,noise_thr=20,corr_thr=0.025)

    fig = plot_1D_fraccorr(bincounts,binpos,binneg,bincenters_rf,areapairs=areapairs,layerpairs=' ',
                           projpairs=projpairs,mincounts=100)
    # fig = plot_1D_fraccorr(bincounts,binpos,binneg,bincenters_rf,areapairs=areapairs,
                        #    layerpairs=' ',projpairs=projpairs,mincounts=100,normalize_rf=False)
    my_savefig(fig,os.path.join(savedir,'deltaRF','1DRF'),'Frac_PosNeg_DeltaRF_GNGR_%s' % filestring)

#%% Make a 2D histogram with the distribution of correlation values for each delta XY bin
binres_rf           = 5
binres_corr         = 0.1
rf_type             = params['rf_type']
filternear          = False
corr_type           = params['corr_type']
# corr_type           = 'sig_corr'
# corr_type           = 'trace_corr'

# for prot in ['GN','GR','IM','SP','RF']:
for prot in [['GN','GR']]:
    sessiondata         = pd.concat([ses.sessiondata for ses in sessions]).reset_index(drop=True)
    # sessions_in_list    = np.where(sessiondata['protocol'].isin([prot]))[0]
    sessions_in_list    = np.where(sessiondata['protocol'].isin(prot))[0]
    sessions_subset     = [sessions[i] for i in sessions_in_list]

    [bincounts,bincenters_rf,bincenters_corr] = bin_2d_rangecorr_deltarf(sessions_subset,areapairs=areapairs,layerpairs=' ',projpairs=projpairs,
                                corr_type=corr_type,binres_rf=binres_rf,binres_corr=binres_corr,rf_type=rf_type,
                                r2_thr=0.2,filternear=filternear,noise_thr=20)
    
    # [binmean,bincounts,bincenters] = bin_2d_corr_deltarf(sessions_subset,areapairs=areapairs,layerpairs=' ',projpairs=projpairs,
    #                             corr_type=corr_type,binresolution=binres,rf_type=rf_type,normalize=False,
    #                             sig_thr = 0.001,filternear=filternear,filtersign=filtersign)
    
    filestring = '%s_%s_%s_PCA1_proj' % (corr_type,rf_type,prot[0]+prot[1])
    # filestring = '%s_%s_%s_proj' % (corr_type,rf_type,prot)

    if np.any(bincounts):
        fig = plot_2D_rangecorr_map(bincounts,bincenters_rf,bincenters_corr,gaussian_sigma=1.5,
                                areapairs=areapairs,layerpairs=' ',projpairs=projpairs)
        fig.suptitle(filestring)
        my_savefig(fig,os.path.join(savedir,'deltaRF'),'DeltaRF_2D_%s' % filestring)
        my_savefig(fig,os.path.join(savedir,'deltaRF'),'DeltaXY_2D_%s' % filestring)


#%% 

#%% Control figure of counts per bin:

# Make the figure of the counts per bin:
fig,axes = plt.subplots(len(projpairs),len(areapairs),figsize=panel_figsize(len(areapairs),len(projpairs)))
if len(projpairs)==1 and len(areapairs)==1:
    axes = np.array([axes])
axes = axes.reshape(len(projpairs),len(areapairs))

for iap,areapair in enumerate(areapairs):
    for ilp,layerpair in enumerate(layerpairs):
        for ipp,projpair in enumerate(projpairs):
            ax                                              = axes[ipp,iap]
            data                                            = np.log10(bincounts[:,:,iap,ilp,ipp])
            ax.pcolor(delta_az,delta_el,data,vmin=1.5,
                                vmax=np.nanpercentile(np.log10(bincounts),99.9),cmap="hot")
            ax.set_title('%s\n%s' % (areapair, projpair),c=clrs_areapairs[iap])
            ax.set_xlim([-50,50])
            ax.set_ylim([-50,50])
            ax.set_xlabel(u'Δ Azimuth')
            ax.set_ylabel(u'Δ Elevation')
plt.tight_layout()


# binmean = np.nanmean(binmean_ses,axis=5)
# bincounts = np.nansum(bincounts_ses,axis=5)

# binmean_ses[bincounts_ses<10]     = np.nan
