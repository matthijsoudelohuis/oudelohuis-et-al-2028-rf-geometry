# -*- coding: utf-8 -*-
"""
Reduced-rank regression (RRR) between V1 and PM populations with matched vs mismatched receptive fields.
For each retinotopic location (az/el bin) a target population is predicted from a source population in the
other area whose RFs are at the same location (match, < radius_match) or elsewhere (mismatch). Compares
cross-validated R2 and the optimal rank (dimensionality of the communication) for match vs mismatch, per
area/label pair (unl/lab: feedforward V1->PM and feedback PM->V1 projection neurons).
Split from the former 07a_CCA_maps_interarea (the CCA map part is now 07c).
Matthijs Oude Lohuis, 2023-2026, Champalimaud Center
"""

#%% ###################################################
import os
from rfgeometry.loaddata.get_data_folder import get_local_drive

import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from statannotations.Annotator import Annotator

from sklearn.cross_decomposition import CCA
from sklearn.model_selection import KFold
from scipy.stats import zscore
from scipy.stats import binned_statistic,binned_statistic_2d

from rfgeometry.loaddata.session_info import filter_sessions,load_sessions
from rfgeometry.utils.plot_lib import * #get all the fixed color schemes
from rfgeometry.utils.corr_lib import *
from rfgeometry.utils.rf_lib import smooth_rf,exclude_outlier_rf,filter_nearlabeled
from rfgeometry.utils.tuning import compute_tuning, compute_prefori
from rfgeometry.utils.RRRlib import *


#%% 
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir = pipeline_dir('07a_RRR_match_mismatch_RF','out')

#%% #############################################################################
session_list        = np.array([['LPE12013_2024_05_02']])
#Sessions with good receptive field mapping in both V1 and PM:
session_list        = np.array([['LPE11998_2024_05_02'], #GN
                                ['LPE12013_2024_05_02']]) #GN
sessions,nSessions   = filter_sessions(protocols = 'GN',only_session_id=session_list)
# sessions,nSessions   = load_sessions(protocol = 'SP',session_list=session_list)


#%% Load all sessions from certain protocols: 
# sessions,nSessions   = filter_sessions(protocols = ['SP','GR','IM','GN','RF'],filter_areas=['V1','PM']) 
sessions,nSessions   = filter_sessions(protocols = ['GN','GR'],filter_areas=['V1','PM'],session_rf=True) 

#%% Remove sessions with too much drift in them:
sessiondata         = pd.concat([ses.sessiondata for ses in sessions]).reset_index(drop=True)
sessions_in_list    = np.where(~sessiondata['session_id'].isin(params['exclude_sessions_drift']))[0]
sessions            = [sessions[i] for i in sessions_in_list]
nSessions           = len(sessions)

#%%  Load data properly:  
calciumversion = 'deconv'  # local override of params['calciumversion']
for ises in range(nSessions):
    # sessions[ises].load_data(load_behaviordata=False, load_calciumdata=True,calciumversion='dF')
    sessions[ises].load_respmat(load_behaviordata=True, load_calciumdata=True,load_videodata=True,
                                calciumversion=calciumversion,keepraw=False)


#%% ########################## Compute signal and noise correlations: ###################################
# sessions = compute_signal_noise_correlation(sessions,uppertriangular=False)

#%% ##################### Compute pairwise neuronal distances: ##############################
sessions = compute_pairwise_anatomical_distance(sessions)

#%% ##################### Compute pairwise receptive field distances: ##############################
sessions = smooth_rf(sessions,rf_type='Fneu')
sessions = exclude_outlier_rf(sessions)
sessions = compute_pairwise_delta_rf(sessions,rf_type='Fsmooth')

#%% ########################################################################################################
# ##################### Noise correlations within and across areas: ########################################
# ##########################################################################################################

# #Define the areapairs:
# areapairs       = ['V1-V1','PM-PM']
# clrs_areapairs  = get_clr_area_pairs(areapairs)


# dfses = mean_corr_areas_labeling([sessions[0]],corr_type='trace_corr',absolute=True,minNcells=100)
# clrs_area_labelpairs = get_clr_area_labelpairs(list(dfses.columns))

# pairs = [('V1unl-V1unl','V1lab-V1lab'),
#          ('V1unl-V1unl','V1unl-V1lab'),
#          ('V1unl-V1lab','V1lab-V1lab'),
#          ('PMunl-PMunl','PMunl-PMlab'),
#          ('PMunl-PMunl','PMlab-PMlab'),
#          ('PMunl-PMlab','PMlab-PMlab'),
#          ('V1unl-PMlab','V1lab-PMlab'),
#          ('V1lab-PMunl','V1lab-PMlab'),
#          ('V1unl-PMunl','V1lab-PMlab'),
#          ] #for statistics


# delta_rfbinedges    = np.arange(-75,75,deltabinres)
# delta_rfbincenters  = delta_rfbinedges[:-1] + deltabinres/2

# target_area         = 'V1'
# source_area         = 'PM'
# 

# min_target_neurons  = 10

# binmean             = np.zeros((len(delta_rfbincenters),len(delta_rfbincenters)))
# bincounts           = np.zeros((len(delta_rfbincenters),len(delta_rfbincenters)))

# method              = 'CCA'
# method              = 'RRR'

# n_components        = 5
# lambda_reg          = 1

#%%
for ses in sessions:
    if 'rf_az_Fsmooth' in ses.celldata.columns:
        # print(np.sum(~np.isnan( ses.celldata['rf_az_Fsmooth'])) / len(ses.celldata))
        print(np.sum(~np.isnan( ses.celldata['rf_az_Fneu'])) / len(ses.celldata))
        # print(np.sum(ses.celldata['rf_r2_Fneu']>0.2) / len(ses.celldata))

#%% Matched and mismatched receptive fields across areas: 

binres              = 10 #deg steps in azimuth and elevation to select target neurons

vec_elevation       = [-16.7,50.2] #bottom and top of screen displays
vec_azimuth         = [-135,135] #left and right of screen displays

binedges_az         = np.arange(vec_azimuth[0],vec_azimuth[1]+binres,binres)
binedges_el         = np.arange(vec_elevation[0],vec_elevation[1]+binres,binres)
nbins_az            = len(binedges_az)
nbins_el            = len(binedges_el)

radius_match        = 15 #deg, radius of receptive field to match
radius_mismatch     = 15 #deg, radius of receptive field to mismatch, if within this radius then excluded

# arealabelpairs      = ['PMunl-V1unl']
arealabelpairs      = ['V1unl-PMunl','PMunl-V1unl']
# arealabelpairs      = ['PMunl-V1unl','PMunl-V1lab']
# arealabelpairs      = ['PMunl-V1unl','PMlab-V1unl']
# arealabelpairs      = ['V1unl-PMunl','V1lab-PMunl']

arealabelpairs  = ['V1unl-PMunl',
                    'V1lab-PMunl',
                    'V1unl-PMlab',
                    'V1lab-PMlab',
                    'PMunl-V1unl',
                    'PMunl-V1lab',
                    'PMlab-V1unl',
                    'PMlab-V1lab']

clrs_arealabelpairs = get_clr_area_labelpairs(arealabelpairs)
narealabelpairs     = len(arealabelpairs)

nsampleneurons       = 20

lam                 = 0
nranks              = 20
nmodelfits          = 10 #number of times new neurons are resampled 
kfold               = 5
maxnoiselevel       = params['noise_thr']

R2_cv               = np.full((nbins_az,nbins_el,narealabelpairs,2,nSessions),np.nan)
optim_rank          = np.full((nbins_az,nbins_el,narealabelpairs,2,nSessions),np.nan)
R2_ranks            = np.full((nbins_az,nbins_el,narealabelpairs,2,nSessions,nranks,nmodelfits,kfold),np.nan)

for ises,ses in tqdm(enumerate(sessions),total=nSessions,desc='Fitting RRR model for match/mismatch RF:'):
    if 'rf_az_Fsmooth' not in ses.celldata.columns:
        continue
    # sesaz = ses.celldata['rf_az_Fsmooth'].to_numpy()
    # sesel = ses.celldata['rf_el_Fsmooth'].to_numpy()
    sesaz = ses.celldata['rf_az_Fneu'].to_numpy()
    sesel = ses.celldata['rf_el_Fneu'].to_numpy()

    idx_T               = np.ones(len(ses.trialdata['Orientation']),dtype=bool)
    for iapl, arealabelpair in enumerate(arealabelpairs):
        
        alx,aly = arealabelpair.split('-')

        for iaz,az in enumerate(binedges_az):
            for iel,el in enumerate(binedges_el):
                idx_match = np.all((sesaz>=az-radius_match,
                                    sesaz<az+radius_match,
                                    sesel>=el-radius_match,
                                    sesel<el+radius_match),axis=0)
                
                idx_mismatch = ~np.all((sesaz>=az-radius_mismatch,
                                    sesaz<az+radius_mismatch,
                                    sesel>=el-radius_mismatch,
                                    sesel<el+radius_mismatch),axis=0)
                
                idx_x       = np.where(np.all((ses.celldata['arealabel']==alx,
                                idx_match,
                                ses.celldata['rf_r2_Fneu']>0.2,
                                ses.celldata['noise_level']<maxnoiselevel),axis=0))[0]
            
                idx_y_match  = np.where(np.all((ses.celldata['arealabel']==aly,
                                idx_match,
                                ses.celldata['rf_r2_Fneu']>0.2,
                                ses.celldata['noise_level']<maxnoiselevel),axis=0))[0]
            
                idx_y_mismatch  = np.where(np.all((ses.celldata['arealabel']==aly,
                                idx_mismatch,
                                ses.celldata['rf_r2_Fneu']>0.2,
                                ses.celldata['noise_level']<maxnoiselevel),axis=0))[0]

                if len(idx_x)<nsampleneurons or len(idx_y_match)<nsampleneurons or len(idx_y_mismatch)<nsampleneurons: #skip exec if not enough neurons in one of the populations
                    continue
                
                X                   = sessions[ises].respmat[np.ix_(idx_x,idx_T)].T #Get activity and transpose to samples x features
                Y                   = sessions[ises].respmat[np.ix_(idx_y_match,idx_T)].T
                Z                   = sessions[ises].respmat[np.ix_(idx_y_mismatch,idx_T)].T

                # R2_cv[iaz,iel,iapl,0,ises] = 1
                # R2_cv[iaz,iel,iapl,1,ises] = 1
                
                R2_cv[iaz,iel,iapl,0,ises],optim_rank[iaz,iel,iapl,0,ises],R2_ranks[iaz,iel,iapl,0,ises,:,:,:]  = \
                    RRR_wrapper(Y, X, nN=nsampleneurons,nK=None,lam=lam,nranks=nranks,kfold=kfold,nmodelfits=nmodelfits)

                R2_cv[iaz,iel,iapl,1,ises],optim_rank[iaz,iel,iapl,1,ises],R2_ranks[iaz,iel,iapl,1,ises,:,:,:]  = \
                    RRR_wrapper(Z, X, nN=nsampleneurons,nK=None,lam=lam,nranks=nranks,kfold=kfold,nmodelfits=nmodelfits)

#%%
print('Fraction of array filled with data: %.2f' % (np.sum(~np.isnan(R2_cv)) / R2_cv.size))

#%% Plot the results: 
fig,axes = plt.subplots(1,narealabelpairs,figsize=panel_figsize(narealabelpairs,1),sharey=True,sharex=True)
if narealabelpairs == 1:
    axes = np.array([axes])

for iapl, arealabelpair in enumerate(arealabelpairs):
    ax = axes[iapl]

    datatoplot = np.column_stack((R2_cv[:,:,iapl,0,:].flatten(),R2_cv[:,:,iapl,1,:].flatten())) 
    datatoplot = datatoplot[~np.isnan(datatoplot).any(axis=1)]

    ax.scatter(np.zeros(len(datatoplot))+np.random.randn(len(datatoplot))*0.05,datatoplot[:,0],color='k',marker='o',s=10)
    ax.errorbar(0.2,np.nanmean(datatoplot[:,0]),np.nanstd(datatoplot[:,0])/np.sqrt(nSessions),color='g',marker='o',zorder=10)

    ax.scatter(np.ones(len(datatoplot))+np.random.randn(len(datatoplot))*0.05,datatoplot[:,1],color='k',marker='o',s=10)
    ax.errorbar(1.2,np.nanmean(datatoplot[:,1]),np.nanstd(datatoplot[:,1])/np.sqrt(nSessions),color='r',marker='o',zorder=10)

    ax.set_xticks([0,1],['Match','Mismatch'])
    ax.set_ylabel('R2')
    ax.set_title('%s' % arealabelpair,fontsize=8)
ax.set_ylim([0,0.25])
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
# my_savefig(fig,savedir,'RRR_R2_MatchMismatch_RF_%dsessions' % (nSessions),formats = ['png'])

#%% Plot the results: 
fig,axes = plt.subplots(1,narealabelpairs,figsize=panel_figsize(narealabelpairs,1),sharey=True,sharex=True)
if narealabelpairs == 1:
    axes = np.array([axes])

for iapl, arealabelpair in enumerate(arealabelpairs):
    ax = axes[iapl]

    datatoplot = np.column_stack((optim_rank[:,:,iapl,0,:].flatten(),optim_rank[:,:,iapl,1,:].flatten())) 
    datatoplot = np.column_stack((np.nanmean(optim_rank[:,:,iapl,0,:],axis=(0,1)).flatten(),np.nanmean(optim_rank[:,:,iapl,1,:],axis=(0,1)).flatten())) 
    datatoplot = datatoplot[~np.isnan(datatoplot).any(axis=1)]

    ax.scatter(np.zeros(len(datatoplot))+np.random.randn(len(datatoplot))*0.05,datatoplot[:,0],color='k',marker='o',s=10)
    ax.errorbar(0.2,np.nanmean(datatoplot[:,0]),np.nanstd(datatoplot[:,0])/np.sqrt(nSessions),color='g',marker='o',zorder=10)

    ax.scatter(np.ones(len(datatoplot))+np.random.randn(len(datatoplot))*0.05,datatoplot[:,1],color='k',marker='o',s=10)
    ax.errorbar(1.2,np.nanmean(datatoplot[:,1]),np.nanstd(datatoplot[:,1])/np.sqrt(nSessions),color='r',marker='o',zorder=10)

    ax.set_xticks([0,1],['Match','Mismatch'])
    ax.set_title('%s' % arealabelpair,fontsize=8)
# ax.set_ylim([0,0.25])
axes[0].set_ylabel('Rank')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,savedir,'RRR_Rank_MatchMismatch_RF_%dsessions' % (nSessions),formats = ['png'])


#%%  Show percentage difference between match and mismatch:

fig,axes = plt.subplots(1,1,figsize=panel_figsize(),sharey=True,sharex=True)

datatoplot = np.column_stack([R2_cv[:,:,iapl,0,:].flatten() / R2_cv[:,:,iapl,1,:].flatten() for iapl in range(narealabelpairs)]) 
ax = axes

for iapl, arealabelpair in enumerate(arealabelpairs):
    # ax.errorbar(iapl+0.5,np.nanmean(datatoplot[iapl,:]),np.nanstd(datatoplot[iapl,:])/np.sqrt(nSessions),color=clrs_arealabelpairs[iapl],marker='o',zorder=10)
    ax.errorbar(iapl,np.nanmean(datatoplot[:,iapl]),np.nanstd(datatoplot[:,iapl])/np.sqrt(nSessions),color=clrs_arealabelpairs[iapl],marker='o',zorder=10)
ax.axhline(1, color='k', linewidth=0.5, linestyle='--')
ax.set_ylabel('Ratio R2 (match/mismatch)')
ax_nticks(ax,4)
sns.despine(fig=fig,top=True,right=True,offset=3)	
ax.set_xticks(range(narealabelpairs))
ax.set_xticklabels(arealabelpairs,rotation=45,ha='right',fontsize=8)
my_savefig(fig,savedir,'R2_Ratio_MatchMismatch_RF_%dsessions' % (nSessions),formats = ['png'])


#%% 


