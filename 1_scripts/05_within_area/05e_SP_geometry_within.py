# -*- coding: utf-8 -*-
"""
Tuning-dependent structure of within-area correlations during spontaneous activity (SP; V1-V1 and PM-PM), using
the orientation tuning of the same-day GR session: correlation vs delta preferred orientation for weakly and
strongly tuned neurons, vs anatomical distance per delta ori, and rotated 2D delta RF maps, radial and angular
profiles and CSI per delta ori.
Data: the SP dataset (01a: tuning copied from the same-day GR session, layers, RFs) with the trace correlations and
the pair geometry precomputed by 01b (load_pairwise). SP sessions whose tuning comes from a GN session are left out
(3 orientations only, no gOSI).
"""

#%% ###################################################
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.formula.api import ols

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.loaddata.session_info import report_sessions
from rfgeometry.utils.plot_lib import * #get all the fixed color schemes
from rfgeometry.utils.corr_lib import *

from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir = pipeline_dir('05e_SP_geometry_within','out')

colors = [(0, 0, 0), (1, 0, 0), (1, 1, 1)] # first color is black, last is red
cm_red = LinearSegmentedColormap.from_list("Custom", colors, N=20)
colors = [(0, 0, 0), (0, 0, 1), (1, 1, 1)] # first color is black, last is red
cm_blue = LinearSegmentedColormap.from_list("Custom", colors, N=20)

#%% Load the SP dataset (01a: drift sessions excluded, tuning and layers assigned), keep sessions with GR tuning,
# and load the trace correlations and pair geometry (01b). bin_corr_deltarf_ses takes the RFs from celldata and
# needs distmat_xy and delta_pref. The full traces are dropped: the correlations are precomputed.
sessions, nSessions = load_dataset('dataset_SP_%s_2_all' % params['calciumversion'])
sessions            = [ses for ses in sessions if ses.sessiondata['tuning_protocol'][0] == 'GR']
nSessions           = len(sessions)
for ses in sessions:
    del ses.calciumdata
sessions            = load_pairwise(sessions, protocol='SP', corr_fields=[params['corr_type_SP']],
                                    pair_fields=['delta_pref', 'distmat_xy'])
report_sessions(sessions)


#%% ##############################################################################################################
# Rotated delta RF maps per delta preferred orientation
# ##############################################################################################################
# Loop over all delta preferred orientations and store mean correlations as well as distribution of pos and neg correlations:
areapairs           = ['V1-V1', 'PM-PM']
# areapairs           = ['V1-V1']
layerpairs          = ' '
# layerpairs          = ['L2/3-L2/3','L2/3-L5']
projpairs           = ' '

# # deltaoris           = np.array([0,22.5,45,67.5,90])
# for ises in range(len(sessions)):
#     dpref = np.subtract.outer(sessions[ises].celldata['pref_ori'].to_numpy(),sessions[ises].celldata['pref_ori'].to_numpy())
#     # sessions[ises].delta_pref = np.abs(np.mod(dpref,180))
#     # sessions[ises].delta_pref[dpref == 180] = 180
#     sessions[ises].delta_pref = np.min(np.array([np.abs(dpref+360),np.abs(dpref+180),np.abs(dpref-0),np.abs(dpref-180),np.abs(dpref-360)]),axis=0)

#     sessions[ises].delta_pref = np.min(np.array([np.abs(dpref+360),np.abs(dpref-0),np.abs(dpref-360)]),axis=0)

deltaoris           = np.unique(sessions[0].delta_pref[~np.isnan(sessions[0].delta_pref)])
# deltaoris           = np.array([0,22.5])
# deltaoris           = np.array([[0,30],[60,90]])
# deltaoris           = np.array([[0],[90]])

# One call per statistic (mean correlation, fraction of significantly positive / negative pairs), binning all delta
# oris in one pass: arrays (deltaoris, sessions, bins..., areapairs, layerpairs, projpairs).
binkwargs   = dict(areapairs=areapairs, layerpairs=layerpairs, projpairs=projpairs, corr_type=params['corr_type_SP'],
                   binresolution=params['binresolution'], rotate_prefori=params['rotate_prefori'], r2_thr=params['r2_thr'],
                   rf_type=params['rf_type'], noise_thr=params['noise_thr'], tuned_thr=params['tuned_thr'])
statistics  = {'mean': dict(method='mean', filtersign=None),
               'posf': dict(method='frac', filtersign='pos'),
               'negf': dict(method='frac', filtersign='neg')}
res         = {stat: bin_corr_deltarf_ses(sessions, deltaoris=deltaoris, **binkwargs, **kw)
               for stat, kw in statistics.items()}

# Output order of bin_corr_deltarf_ses: bincenters_2d, bin_2d, bin_2d_count, bin_dist, bin_dist_count, bincenters_dist,
# bin_angle_cent, bin_angle_cent_count, bin_angle_surr, bin_angle_surr_count, bincenters_angle
stack = lambda stat, i: res[stat][i]
bincenters_2d, bincenters_dist, bincenters_angle = [res['mean'][i] for i in (0, 5, 10)]

bin_2d_mean_oris_ses,         bin_2d_count_oris_ses         = stack('mean', 1), stack('mean', 2)
bin_dist_mean_oris_ses,       bin_dist_count_oris_ses       = stack('mean', 3), stack('mean', 4)
bin_angle_cent_mean_oris_ses, bin_angle_cent_count_oris_ses = stack('mean', 6), stack('mean', 7)
bin_angle_surr_mean_oris_ses, bin_angle_surr_count_oris_ses = stack('mean', 8), stack('mean', 9)

bin_2d_posf_oris_ses,  bin_dist_posf_oris_ses  = stack('posf', 1), stack('posf', 3)
bin_angle_cent_posf_oris_ses, bin_angle_surr_posf_oris_ses = stack('posf', 6), stack('posf', 8)
bin_2d_negf_oris_ses,  bin_dist_negf_oris_ses  = stack('negf', 1), stack('negf', 3)
bin_angle_cent_negf_oris_ses, bin_angle_surr_negf_oris_ses = stack('negf', 6), stack('negf', 8)

#%%
# deltaoris           = np.array([0,90])

# %% Compute mean over sessions for each orientation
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

#%% Show radial tuning for each delta ori:
ilp = 0

fig = plot_corr_radial_tuning_dori(bincenters_dist,bin_dist_count_oris[:,:,:,[ilp],:],bin_dist_mean_oris,deltaoris,	
                           areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)

axes = fig.get_axes()
#report stats: 
for iap,areapair in enumerate(areapairs):
    ax = axes[iap]
    datatotest = bin_dist_mean_oris_ses[:,:,:,iap,[ilp],:].squeeze()
    datatotest = np.transpose(datatotest,(1,0,2))
    #Now datatotest is an array of shape (nSessions,len(deltaoris),len(bincenters_dist))
    #put it in a dataframe with the right indices for the ANOVA
    df = pd.DataFrame({'correlation':   datatotest.flatten(),
                        'session_id':   np.tile(np.arange(nSessions),len(deltaoris)*len(bincenters_dist)),
                        'dpref':        np.tile(np.repeat(deltaoris,len(bincenters_dist)),nSessions),
                        'distance':     np.repeat(bincenters_dist,nSessions*len(deltaoris))
                        })
    model = ols('correlation ~ C(distance) + C(dpref) + C(distance):C(dpref)', data=df).fit()
    result = sm.stats.anova_lm(model, type=2)
    print(result)

    for itest,test in enumerate(result.index[:-1]):
        pval = result.loc[test,'PR(>F)']
        print('%s (F=%2.2f,p=%1.3f)' % (test,result.loc[test,'F'],pval))
        ax.text(0.4,0.2-0.05*itest,'%s (F=%2.2f,p=%1.3f)' % (test,result.loc[test,'F'],pval),ha='center',va='center',
                transform=ax.transAxes)

# my_savefig(fig,savedir,'Collinear_Radial_Tuning_areas_%s_mean_SP' % (params['corr_type_SP']), formats = ['png'])
# 
#%% Show radial tuning for each delta ori:
fig = plot_corr_radial_tuning_dori(bincenters_dist,bin_dist_count_oris,bin_dist_posf_oris,deltaoris,	
                           areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)

fig = plot_corr_radial_tuning_dori(bincenters_dist,bin_dist_count_oris,bin_dist_negf_oris,deltaoris,	
                           areapairs=areapairs,layerpairs=layerpairs,projpairs=projpairs)

#%% 
# min_counts          = 250  # local override of params['min_counts']

#%% Show spatial maps per delta ori for the mean correlation
ilp = 0
fig = plot_2D_mean_corr_dori(bin_2d_mean_oris[:,:,:,:,[ilp],:],bin_2d_count_oris[:,:,:,:,[ilp],:],bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=params['centerthr'],min_counts=params['min_counts'],gaussian_sigma=params['gaussian_sigma'],cmap='magma')
my_savefig(fig,savedir,'Collinear_DeltaRF_2D_areas_%s_mean_SP' % (params['corr_type_SP']), formats = ['png'])

#%% Show spatial maps per delta ori for the mean correlation
fig = plot_2D_mean_corr_dori(bin_2d_posf_oris,bin_2d_count_oris,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=params['centerthr'],min_counts=min_counts,gaussian_sigma=params['gaussian_sigma'],cmap=cm_red)
my_savefig(fig,savedir,'Collinear_DeltaRF_2D_areas_%s_posf_SP' % (params['corr_type_SP']), formats = ['png'])

#%% Show spatial maps per delta ori for the mean correlation
fig = plot_2D_mean_corr_dori(bin_2d_negf_oris,bin_2d_count_oris,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=params['centerthr'],min_counts=min_counts,gaussian_sigma=params['gaussian_sigma'],cmap=cm_blue)
my_savefig(fig,savedir,'Collinear_DeltaRF_2D_areas_%s_negf_SP' % (params['corr_type_SP']), formats = ['png'])

#%% Compute collinear selectivity index:
# csi_cent_mean_oris =  collinear_selectivity_index(bin_angle_cent_mean_oris_ses,bincenters_angle)
ilp = 0
csi_surr_mean_oris =  collinear_selectivity_index(bin_angle_surr_mean_oris_ses[:,:,:,:,[ilp],:],
                                                  bincenters_angle,bin_angle_surr_count_oris_ses[:,:,:,:,[ilp],:],min_counts=1000)    

# csi_cent_posf_oris =  collinear_selectivity_index(bin_angle_cent_posf_oris_ses,bincenters_angle)
csi_surr_posf_oris =  collinear_selectivity_index(bin_angle_surr_posf_oris_ses,bincenters_angle,bin_angle_surr_count_oris_ses,min_counts=0)   

# csi_cent_negf_oris =  collinear_selectivity_index(bin_angle_cent_negf_oris_ses,bincenters_angle)
csi_surr_negf_oris =  collinear_selectivity_index(bin_angle_surr_negf_oris_ses,bincenters_angle,bin_angle_surr_count_oris_ses,min_counts=0)   

# Plot the CSI values as function of delta ori for the three different areapairs
fig = plot_csi_deltaori_areas_ses(csi_surr_mean_oris,csi_surr_posf_oris,csi_surr_negf_oris,deltaoris,areapairs)
my_savefig(fig,savedir,'Collinear_CSI_Surr_areas_%s_SP' % (params['corr_type_SP']), formats = ['png'])

#%%
ilp = 0
rai_mean_oris_ses  = retinotopic_alignment_index(bin_dist_mean_oris_ses[:,:,:,:,[ilp],:],bincenters_dist,bin_dist_count_oris_ses[:,:,:,:,[ilp],:],
                                                min_counts=min_counts,centerthr=params['centerthr'])
rai_posf_oris_ses  = retinotopic_alignment_index(bin_dist_posf_oris_ses[:,:,:,:,[ilp],:],bincenters_dist,bin_dist_count_oris_ses[:,:,:,:,[ilp],:],
                                                min_counts=min_counts,centerthr=params['centerthr'])
rai_negf_oris_ses  = retinotopic_alignment_index(bin_dist_negf_oris_ses[:,:,:,:,[ilp],:],bincenters_dist,bin_dist_count_oris_ses[:,:,:,:,[ilp],:],
                                                min_counts=min_counts,centerthr=params['centerthr'])
fig = plot_csi_deltaori_areas_ses(rai_mean_oris_ses,rai_posf_oris_ses,rai_negf_oris_ses,deltaoris,areapairs)
my_savefig(fig,savedir,'RAI_areapairs_%s_SP' % (params['corr_type_SP']), formats = ['png'])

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
# fig.savefig(os.path.join(savedir,'Radial_RAI_areas_%s_SP' % (params['corr_type_SP']) + '.png'), format = 'png')

#%%
idx_areapair = 3
data = bin_angle_surr_mean_oris[0,:,idx_areapair,:,:] #same PO, V1-PM
plt.plot(bincenters_angle,np.squeeze(data),color='green')
data = bin_angle_surr_mean_oris[1,:,idx_areapair,:,:]
plt.plot(bincenters_angle,np.squeeze(data),color='red')

#%% 
data = np.squeeze(bin_2d_mean_oris[0,:,:,idx_areapair,:,:])
plt.imshow(data)
data = np.squeeze(bin_2d_mean_oris[1,:,:,idx_areapair,:,:])
plt.imshow(data)

#%%
for ises in range(nSessions):
    sesidx = np.arange(nSessions)
    idx_ses = np.isin(sesidx,ises)

    bin_angle_cent_mean_oris = nanweightedaverage(bin_angle_cent_mean_oris_ses[:,idx_ses,:,:,:,:],weights=bin_angle_cent_count_oris_ses[:,idx_ses,:,:,:,:],axis=1)
    data                      = bin_angle_cent_mean_oris[4,:,3,:,:]
    plt.plot(bincenters_angle,np.squeeze(data))


     #    ####### ######  ###    ######  ######  #######       #  #####  
     #    #     # #     #  #     #     # #     # #     #       # #     # 
     #    #     # #     #  #     #     # #     # #     #       # #       
######    #     # ######   #     ######  ######  #     #       #  #####  
#    #    #     # #   #    #     #       #   #   #     # #     #       # 
#    #    #     # #    #   #     #       #    #  #     # #     # #     # 
######    ####### #     # ###    #       #     # #######  #####   #####  
