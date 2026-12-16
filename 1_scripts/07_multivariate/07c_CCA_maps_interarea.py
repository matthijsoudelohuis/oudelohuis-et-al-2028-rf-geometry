# -*- coding: utf-8 -*-
"""
2D CCA (or RRR) weight maps across areas: for small populations of target neurons at one retinotopic
location, fit CCA with the full source population in the other area and bin the source weights by the
source-target delta RF. A multivariate counterpart of the pairwise delta RF maps of 06_rf_geometry.
Split from the former 07a_CCA_maps_interarea (the RRR match/mismatch part is now 07a).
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
savedir = pipeline_dir('07c_CCA_maps_interarea','out')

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

#%% ##########################################################################################################
#   2D     DELTA RECEPTIVE FIELD                 2D
# ##########################################################################################################

#%% 2D CCA maps:

binres              = 5 #deg steps in azimuth and elevation to select target neurons

vec_elevation       = [-16.7,50.2] #bottom and top of screen displays
vec_azimuth         = [-135,135] #left and right of screen displays

binedges_az         = np.arange(vec_azimuth[0],vec_azimuth[1]+binres,binres)
binedges_el         = np.arange(vec_elevation[0],vec_elevation[1]+binres,binres)

deltabinres         = 5 #deg steps in azimuth and elevation to bin weights of source neurons

delta_rfbinedges    = np.arange(-75,75,deltabinres)
delta_rfbincenters  = delta_rfbinedges[:-1] + deltabinres/2

# target_area         = 'V1'
# source_area         = 'PM'
# 
target_area         = 'PM'
source_area         = 'V1'

min_target_neurons  = 10

binmean             = np.zeros((len(delta_rfbincenters),len(delta_rfbincenters)))
bincounts           = np.zeros((len(delta_rfbincenters),len(delta_rfbincenters)))

method              = 'CCA'
# method              = 'RRR'

n_components        = 5
lambda_reg          = 1

absolute            = False

for ises,ses in tqdm(enumerate(sessions),desc='Computing CCA maps',total=nSessions):
    for iaz,az in enumerate(binedges_az[:-1]):
        for iel,el in enumerate(binedges_el[:-1]):
            idx_in_bin = np.where((ses.celldata['roi_name']==target_area) & 
                                (ses.celldata['rf_az_Fsmooth']>=binedges_az[iaz]) & 
                                (ses.celldata['rf_az_Fsmooth']<binedges_az[iaz+1]) & 
                                (ses.celldata['rf_el_Fsmooth']>=binedges_el[iel]) & 
                                (ses.celldata['rf_el_Fsmooth']<binedges_el[iel+1]))[0]
            
            if len(idx_in_bin)>min_target_neurons:
                X       = ses.respmat[idx_in_bin,:].T
                Y       = ses.respmat[ses.celldata['roi_name']==source_area,:].T
                
                if method=='CCA':
                    cca     = CCA(n_components=n_components,copy=False)
                    cca.fit(X,Y)
                    # weights = np.mean(cca.x_weights_,axis=1)
                    if absolute:
                        cca.y_weights_     = np.abs(cca.y_weights_)
                    weights     = np.mean(cca.y_weights_,axis=1)
                elif method=='RRR':
                    ## LM model run
                    B_hat = LM(Y, X, lam=lambda_reg)

                    B_hat_rr = RRR(Y, X, B_hat, r=n_components, mode='left')
                    if absolute:
                        B_hat_rr     = np.abs(B_hat_rr)
                    weights     = np.mean(B_hat_rr,axis=0)

                xdata       = ses.celldata['rf_az_Fsmooth'][ses.celldata['roi_name']==source_area] - np.mean(binedges_az[iaz:iaz+2])
                ydata       = ses.celldata['rf_el_Fsmooth'][ses.celldata['roi_name']==source_area] - np.mean(binedges_el[iel:iel+2])

                #Take the sum of the weights in each bin:
                binmean[:,:]   += binned_statistic_2d(x=xdata, y=ydata, values=weights,
                                                                    bins=delta_rfbinedges, statistic='sum')[0]
                bincounts[:,:] += np.histogram2d(x=xdata, y=ydata, bins=delta_rfbinedges)[0]

#Get the mean by dividing by the number of paired neurons in each bin:
binmean = binmean/bincounts

#%% 
deglim = 75
delta_az,delta_el = np.meshgrid(delta_rfbincenters,delta_rfbincenters)

fig,ax = plt.subplots(figsize=panel_figsize())
data = binmean
s = ax.pcolor(delta_az,delta_el,data,vmin=np.nanpercentile(data,5),vmax=np.nanpercentile(data,95),cmap="hot")
# ax.set_title('%s\n%s' % (areapair, projpair),c=clrs_areapairs[iap])
ax.set_xlim([-deglim,deglim])
ax.set_ylim([-deglim,deglim])
ax.set_xlabel(u'Δ Azimuth')
ax.set_ylabel(u'Δ Elevation')
cbar = fig.colorbar(s)


#%% 
# fig,axes    = plt.subplots(len(projpairs),len(areapairs),figsize=(len(areapairs)*3,len(projpairs)*3))
# if len(projpairs)==1 and len(areapairs)==1:
#     axes = np.array([axes])
# axes = axes.reshape(len(projpairs),len(areapairs))

for iap,areapair in enumerate(areapairs):
    for ilp,layerpair in enumerate(layerpairs):
        for ipp,projpair in enumerate(projpairs):
            ax                                              = axes[ipp,iap]
            data                                            = copy.deepcopy(binmean[:,:,iap,ilp,ipp])
            data[np.isnan(data)]                            = np.nanmean(data)
            data                                            = gaussian_filter(data,sigma=[gaussian_sigma,gaussian_sigma])
            data[bincounts[:,:,iap,ilp,ipp]<min_counts]     = np.nan

            ax.pcolor(delta_az,delta_el,data,vmin=np.nanpercentile(data,5),vmax=np.nanpercentile(data,95),cmap="hot")
            ax.set_title('%s\n%s' % (areapair, projpair),c=clrs_areapairs[iap])
            ax.set_xlim([-deglim,deglim])
            ax.set_ylim([-deglim,deglim])
            ax.set_xlabel(u'Δ deg Collinear')
            ax.set_ylabel(u'Δ deg Orthogonal')
            circle=plt.Circle((0,0),centerthr[iap], color='g', fill=False,linestyle='--',linewidth=1)
            ax.add_patch(circle)

