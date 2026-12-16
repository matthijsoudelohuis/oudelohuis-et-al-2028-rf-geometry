# -*- coding: utf-8 -*-
"""
Remainder of the old 03c_GR_noisecorr_cellprops (cells 308-795) that did not move to 04b, 06c or 03a:
noise correlations vs distance and delta RF per label pair and 2D noise-correlation maps. Most of it calls
functions that no longer exist (noisecorr_rfmap*, bin_corr_deltarf) or variables that are never defined
(df_allpairs, legendlabels_upper_tri). Kept for reference only: not maintained, not run.
"""

#%% ###################################################################
####### Noise correlations as a function of anatomical distance ####
areapairs = ['V1-V1','PM-PM']
clrs_areapairs = get_clr_area_pairs(areapairs)

[binmean,binedges] = bin_corr_distance(sessions,areapairs,corr_type='noise_corr',normalize=False)

#%% Make the figure per protocol:
fig = plot_bin_corr_distance(sessions,binmean,binedges,areapairs,corr_type='noise_corr')
my_savefig(fig,os.path.join(savedir,'NoiseCorrelations'),'NoiseCorr_anatomdistance_perArea_%dsessions' % nSessions)
# plt.savefig(os.path.join(savedir,'NoiseCorr_anatomdistance_perArea_regressout' + sessions[sesidx].sessiondata['session_id'][0] + '.png'), format = 'png')

#%% ###################################################################
# Show distribution of delta receptive fields across sessions:
# fig,ax = plt.subplots(1,2,figsize=(5,4))
fig,ax = plt.subplots(figsize=panel_figsize())
for ses in tqdm(sessions,total=len(sessions),desc= 'Histogram of delta RF for each session: '):
    if 'rf_p_Fneu' in ses.celldata:
        sns.histplot(ses.distmat_rf.flatten(),bins=np.arange(-5,250,step=5),ax=ax,
                     fill=False,element="step",stat="percent",alpha=0.8,label=ses.sessiondata['session_id'][0])
ax.set(xlabel='delta RF')
ax.legend(loc='upper right',frameon=False)
sns.despine(fig=fig,top=True,right=True,offset=3)
my_savefig(fig,savedir,'Distribution_deltaRF_%dsessions' % nSessions)

#%% ###################################################################
# areapairs = ['V1-V1','V1-PM','PM-PM']
areapairs = ['V1-V1','PM-PM','V1-PM']
clrs_areapairs = get_clr_area_pairs(areapairs)

[binmean,binedges] = bin_corr_distance(sessions,areapairs,corr_type='noise_corr',normalize=False)

#%% Make the figure per protocol:

fig = plot_bin_corr_distance(sessions,binmean,binedges,areapairs,corr_type='noise_corr')


#%% ################ Pairwise trace correlations as a function of pairwise delta RF: #####################
areapairs = ['V1-V1','PM-PM','V1-PM']
clrs_areapairs = get_clr_area_pairs(areapairs)

[binmean,binedges] =  bin_corr_deltarf(sessions,areapairs,corr_type='noise_corr',normalize=True)

#%% Make the figure:
fig = plot_bin_corr_deltarf(sessions,binmean,binedges,areapairs,corr_type='noise_corr')

my_savefig(fig,savedir,'TraceCorr_distRF_Protocols_%dsessions_' % nSessions + areapair)


#%% #########################################################################################
# Plot 2D noise correlations as a function of the difference in preferred orientation
# for different percentiles of how strongly tuned neurons are

# from rfgeometry.utils.RRRlib import *

# X = np.column_stack((sessions[ises].respmat_runspeed,sessions[ises].respmat_videome))
# Y = sessions[ises].respmat.T

# sessions[ises].respmat = regress_out_behavior_modulation(sessions[ises],X,Y,nvideoPCs = 30,rank=2).T

# Recompute noise correlations without setting half triangle to nan
sessions =  compute_signal_noise_correlation(sessions,uppertriangular=False)

rotate_prefori  = False  # local override of params['rotate_prefori']
min_counts      = 500 # minimum pairwise observation to include bin (local override of params['min_counts'])

[noiseRFmat_mean,countsRFmat,binrange] = noisecorr_rfmap(sessions,binresolution=5,
                                                         rotate_prefori=rotate_prefori,
                                                         rotate_deltaprefori=False)
noiseRFmat_mean[countsRFmat<min_counts] = np.nan

## Show the counts of pairs:
fig,ax = plt.subplots(1,1,figsize=panel_figsize())
IM = ax.imshow(countsRFmat,vmin=np.percentile(countsRFmat,5),vmax=np.percentile(countsRFmat,99),
               interpolation='none',extent=np.flipud(binrange).flatten())
plt.colorbar(IM,fraction=0.026, pad=0.04,label='counts')
if not rotate_prefori:
    plt.xlabel('delta Azimuth')
    plt.ylabel('delta Elevation')
    # fig.savefig(os.path.join(savedir,'NoiseCorrelations','2D_NoiseCorrMap_Counts_%dsessions' %nSessions  + '.png'), format = 'png')
else:
    plt.xlabel('Collinear')
    plt.ylabel('Orthogonal')
    # fig.savefig(os.path.join(savedir,'NoiseCorrelations','2D_NoiseCorrMap_Counts_Rotated_%dsessions' %nSessions  + '.png'), format = 'png')

## Show the noise correlation map:
fig,ax = plt.subplots(1,1,figsize=panel_figsize())
IM = ax.imshow(noiseRFmat_mean,vmin=np.nanpercentile(noiseRFmat_mean,5),vmax=np.nanpercentile(noiseRFmat_mean,95),
               cmap="hot",interpolation="none",extent=np.flipud(binrange).flatten())
plt.colorbar(IM,fraction=0.026, pad=0.04,label='noise correlation')
if not rotate_prefori:
    plt.xlabel('delta Azimuth')
    plt.ylabel('delta Elevation')
    # fig.savefig(os.path.join(savedir,'NoiseCorrelations','2D_NoiseCorrMap_%dsessions' %nSessions  + '.png'), format = 'png')
else:
    plt.xlabel('Collinear')
    plt.ylabel('Orthogonal')
    # fig.savefig(os.path.join(savedir,'NoiseCorrelations','2D_NoiseCorrMap_Rotated_%dsessions' %nSessions  + '.png'), format = 'png')

# sns.histplot(celldata['pref_ori'],bins=oris)

[noiseRFmat_mean,countsRFmat,binrange] = noisecorr_rfmap_perori(sessions,binresolution=5,
                                                                rotate_prefori=True)

## Show the noise correlation map:
fig,axes = plt.subplots(4,4,figsize=panel_figsize(4,4))
for i in range(4):
    for j in range(4):
        axes[i,j].imshow(noiseRFmat_mean[i*4+j,:,:],vmin=0.02,vmax=0.07,cmap="hot",
                         interpolation="none",extent=np.flipud(binrange).flatten())

noiseRFmat_mean = np.nanmean(noiseRFmat_mean,axis=0)

min_counts = 500  # local override of params['min_counts']
countsRFmat = np.sum(countsRFmat,axis=0)
noiseRFmat_mean[countsRFmat<min_counts] = np.nan

## Show the noise correlation map:
fig,ax = plt.subplots(1,1,figsize=panel_figsize())
IM = ax.imshow(noiseRFmat_mean,vmin=0.034,vmax=0.082,cmap="hot",interpolation="none",extent=np.flipud(binrange).flatten())
plt.colorbar(IM,fraction=0.026, pad=0.04,label='noise correlation')

#%% #########################################################################################
# Contrast: across areas

areas   = ['V1','PM']

[noiseRFmat_mean,countsRFmat,binrange] = noisecorr_rfmap_areas(sessions,binresolution=5,
                                                                 rotate_prefori=False,thr_tuned=0.0,
                                                                 thr_rf_p=0.01)

min_counts = 250  # local override of params['min_counts']
noiseRFmat_mean[countsRFmat<min_counts] = np.nan

fig,axes = plt.subplots(2,2,figsize=panel_figsize(2,2))
for i in range(2):
    for j in range(2):
        axes[i,j].imshow(noiseRFmat_mean[i,j,:,:],vmin=np.nanpercentile(noiseRFmat_mean,10),
                         vmax=np.nanpercentile(noiseRFmat_mean,99),cmap="hot",interpolation="none",extent=np.flipud(binrange).flatten())
        axes[i,j].set_title(areas[i] + '-' + areas[j])
plt.tight_layout()
# plt.savefig(os.path.join(savedir,'NoiseCorrelations','2D_NC_Map_Interarea_%dsessions' %nSessions  + '.png'), format = 'png')
my_savefig(plt.gcf(),os.path.join(savedir,'NoiseCorrelations'),'2D_NC_Map_Interarea_smooth_%dsessions' % nSessions)

#%% Plot Circular tuning:

# binYaxis = np.arange(start=binrange[0,0],stop=binrange[0,1],step=5)
# binXaxis = np.arange(start=binrange[1,0],stop=binrange[1,1],step=5)
# X,Y = np.meshgrid(binXaxis,binYaxis)

# polar_r         = np.mod(np.arctan2(X,Y)+np.pi/2,np.pi*2)
# polar_theta     = np.sqrt(X**2 + Y**2)

# # plt.imshow(polar_r)
# # plt.imshow(polar_theta)
# polardata = polar_r.flatten()
# noisedata = noiseRFmat_mean[1,1,:,:].flatten()

# [NC_circbin,bin_edges,y] = binned_statistic(x=polardata[~np.isnan(noisedata)],
#                         values = noisedata[~np.isnan(noisedata)],
#                         statistic='mean',bins=np.deg2rad(np.arange(0,360,step=10)))
# plt.plot(bin_edges[:-1]+5/2,NC_circbin)

#%% #########################################################################################
# Contrasts: across areas and projection identity      

[noiseRFmat_mean,countsRFmat,binrange,legendlabels] = noisecorr_rfmap_areas_projections(sessions,binresolution=7.5,
                                                                 rotate_prefori=False,thr_tuned=0.00,
                                                                 thr_rf_p=0.05)

min_counts = 250  # local override of params['min_counts']
noiseRFmat_mean[countsRFmat<min_counts] = np.nan

fig,axes = plt.subplots(4,4,figsize=panel_figsize(4,4))
for i in range(4):
    for j in range(4):
        axes[i,j].imshow(noiseRFmat_mean[i,j,:,:],vmin=np.nanpercentile(noiseRFmat_mean[i,j,:,:],10),
                         vmax=np.nanpercentile(noiseRFmat_mean[i,j,:,:],96),cmap="hot",interpolation="none",extent=np.flipud(binrange).flatten())
        # axes[i,j].imshow(noiseRFmat_mean[i,j,:,:],vmin=np.nanpercentile(noiseRFmat_mean,10),
                        #  vmax=np.nanpercentile(noiseRFmat_mean,98),cmap="hot",interpolation="none",extent=np.flipud(binrange).flatten())
        axes[i,j].set_title(legendlabels[i,j])
        axes[i,j].set_xlim([-75,75])
        axes[i,j].set_ylim([-75,75])
plt.tight_layout()
# plt.savefig(os.path.join(savedir,'NoiseCorrelations','2D_NC_Map_Area_Proj_%dsessions' %nSessions  + '.png'), format = 'png')
my_savefig(plt.gcf(),os.path.join(savedir,'NoiseCorrelations'),'2D_NC_Map_rotate_smooth_Area_Proj_%dsessions' % nSessions)

fig,axes = plt.subplots(4,4,figsize=panel_figsize(4,4))
for i in range(4):
    for j in range(4):
        axes[i,j].imshow(np.log10(countsRFmat[i,j,:,:]),vmax=np.nanpercentile(np.log10(countsRFmat),99.9),cmap="hot",interpolation="none",extent=np.flipud(binrange).flatten())
        axes[i,j].set_title(legendlabels[i,j])
plt.tight_layout()
# plt.savefig(os.path.join(savedir,'NoiseCorrelations','2D_NC_Map_Area_Proj_Counts_%dsessions' %nSessions  + '.png'), format = 'png')
my_savefig(plt.gcf(),os.path.join(savedir,'NoiseCorrelations'),'2D_NC_Map_Area_rotate_Proj_Counts_%dsessions' % nSessions)

####################################### ####################################### #######################
#################################### LABELED AND UNLABELED ############################################

#%% Plot the tuning parameters for labeled and unlabeled cells

recombinases = celldata['recombinase'].unique()[::-1]
clr_labeled = get_clr_recombinase(recombinases)
pairs = [('non','flp'),('non','cre')] #for statistics

tuning_metric = 'tuning_var'
fig,ax = plt.subplots(figsize=panel_figsize())

handles = sns.barplot(data=celldata,x='recombinase',y=tuning_metric,order=recombinases,
                      hue_order=recombinases,palette=clr_labeled)
annotator = Annotator(ax, pairs, data=celldata, x="recombinase", y=tuning_metric, order=recombinases)
annotator.configure(test='Mann-Whitney', text_format='star', loc='inside')
annotator.apply_and_annotate()

plt.ylabel('Orientation Selectivity')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(plt.gcf(),savedir,'Labeling_tuning_%dsessions' % nSessions)

#%% Plot the tuning parameters for labeled and unlabeled cells, per area

labs = np.array(['unl','lab'])
celldata['area_labeled'] = celldata['roi_name'] + labs[celldata['redcell'].to_numpy().astype(int)]
celldata['area_recombinase'] = celldata['roi_name'] + celldata['recombinase']

area_labeled = celldata['area_labeled'].unique()[::-1]
clr_labeled = get_clr_area_labeled(area_labeled)
pairs = [('V1unl','V1lab'),('PMunl','PMlab')] #for statistics

tuning_metric = 'OSI'
fig,ax = plt.subplots(figsize=panel_figsize())

handles = sns.barplot(data=celldata,x='area_labeled',y=tuning_metric,order=area_labeled,
                      hue_order=area_labeled,palette=clr_labeled)
annotator = Annotator(ax, pairs, data=celldata, x="area_labeled", y=tuning_metric, order=area_labeled)
annotator.configure(test='Mann-Whitney', text_format='star', loc='inside')
annotator.apply_and_annotate()

plt.ylabel('Orientation Selectivity')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(plt.gcf(),savedir,'Area_Labeling_TuningVar_%dsessions' % nSessions)


#%% Same but for recombinase with area:
labs = np.array(['unl','lab'])
celldata['area_labeled'] = celldata['roi_name'] + labs[celldata['redcell'].to_numpy().astype(int)]
celldata['area_recombinase'] = celldata['roi_name'] + celldata['recombinase']

area_recombinase = np.sort(celldata['area_recombinase'].unique()[::-1])
recombinases = celldata['recombinase'].unique()[::-1]
clr_labeled = get_clr_recombinase(recombinases)
pairs = [('V1cre','V1non'),('PMcre','PMnon'),('PMflp','PMnon'),('V1flp','V1non')] #for statistics

tuning_metric = 'OSI'
fig,ax = plt.subplots(figsize=panel_figsize())

handles = sns.barplot(data=celldata,x='area_recombinase',y=tuning_metric,order=area_recombinase,
                      hue_order=area_recombinase,palette=clr_labeled)
annotator = Annotator(ax, pairs, data=celldata, x="area_recombinase", y=tuning_metric, order=area_recombinase)
annotator.configure(test='Mann-Whitney', text_format='star', loc='inside')
annotator.apply_and_annotate()

plt.ylabel('Orientation Selectivity')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(plt.gcf(),savedir,'Area_Recombinase_TuningVar_%dsessions' % nSessions)

#%% ##################### Noise correlations within and across areas: #########################


#%% Make a barplot with error bars of the mean NC across sessions conditioned on area pairs:

fig,ax = plt.subplots(figsize=panel_figsize())
sns.barplot(data=df,estimator="mean",errorbar='se')#,labels=legendlabels_upper_tri)
plt.plot(df.T,c='k',alpha=0.5)	
sns.stripplot(data=df,palette='dark:k',ax=ax,size=3,alpha=0.5,jitter=0.1)
ax.set_xticklabels(labels=legendlabels_upper_tri,rotation=90)
ax.set_ylim([0,0.15])
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,savedir,'TraceCorr_labeling_areas_Indiv%dsessions' % nSessions)

#%% With stats:
fig,ax = plt.subplots(figsize=panel_figsize())
sns.barplot(data=df,estimator="mean",errorbar='se')#,labels=legendlabels_upper_tri)
ax.set_xticklabels(labels=legendlabels_upper_tri,rotation=90)
pairs = [('V1unl-V1unl','V1lab-V1lab'),
         ('V1unl-V1unl','V1unl-V1lab'),
         ('V1unl-V1lab','V1lab-V1lab'),
         ('PMunl-PMunl','PMunl-PMlab'),
         ('PMunl-PMunl','PMlab-PMlab'),
         ('PMunl-PMlab','PMlab-PMlab'),
         ('V1unl-PMlab','V1lab-PMlab'),
         ('V1lab-PMunl','V1lab-PMlab'),
         ('V1unl-PMunl','V1lab-PMlab'),
         ] #for statistics

annotator = Annotator(ax, pairs, data=df,order=list(legendlabels_upper_tri))
# annotator.configure(test='Mann-Whitney', text_format='star', loc='inside')
annotator.configure(test='t-test_paired', text_format='star', loc='inside')
annotator.apply_and_annotate()
ax.set_ylim([0,0.13])
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,savedir,'TraceCorr_labeling_areas_%dsessions' % nSessions)

#%% ############################################################################################
################### Noise correlations as a function of pairwise distance: ####################
############################# Labeled vs unlabeled neurons #######################################

areapairs = ['V1-V1','PM-PM']
clrs_areapairs = get_clr_area_pairs(areapairs)

labelpairs = df_allpairs['LabelPair'].unique()
clrs_labelpairs = get_clr_labelpairs(labelpairs)

binedges = np.arange(0,1000,50) 
nbins= len(binedges)-1      
# binmean = np.empty((nSessions,len(areapairs),len(labelpairs),nbins))
binmean = np.full((nSessions,len(areapairs),len(labelpairs),nbins),np.nan)

handles = []
tuningthr = 0
for iap,areapair in enumerate(areapairs):
    for ilp,labelpair in enumerate(labelpairs):
        for ises in range(nSessions):
            areafilter = sessions[ises].areamat==areapair
            labelfilter = sessions[ises].labelmat==labelpair
            # filter = sessions[ises].celldata['tuning_var']>0
            signalfilter = np.meshgrid(sessions[ises].celldata['tuning_var']>tuningthr,sessions[ises].celldata['tuning_var']>tuningthr)
            signalfilter = np.logical_and(signalfilter[0],signalfilter[1])
            # filter = np.logical_and(areafilter,labelfilter)
            filter = np.all((signalfilter,areafilter,labelfilter),axis=0)
            if filter.any():
                binmean[ises,iap,ilp,:] = binned_statistic(x=sessions[ises].distmat_xy[filter].flatten(),
                                                values=sessions[ises].noise_corr[filter].flatten(),
                            statistic='mean', bins=binedges)[0]

plt.figure(figsize=panel_figsize(len(areapairs),1))
for iap,areapair in enumerate(areapairs):
    ax = plt.subplot(1,len(areapairs),iap+1)
    for ilp,labelpair in enumerate(labelpairs):
        # handles.append(shaded_error(ax=ax,x=binedges[:-1],y=binmean[:,iap,ilp,:].squeeze(),error='sem',color=clrs_areapairs[iap]))
        handles.append(shaded_error(ax=ax,x=binedges[:-1],y=binmean[:,iap,ilp,:].squeeze(),error='sem',color=clrs_labelpairs[ilp]))
        # handles.append(shaded_error(ax=ax,x=binedges[:-1],y=binmean[:,iap,ilp,:].squeeze(),
                                    # yerror=binmean[:,iap,ilp,:].squeeze()/5,color=clrs_labelpairs[ilp]))
    ax.set(xlabel=r'Anatomical distance ($\mu$m)',ylabel='Noise Correlation',
           yticks=np.arange(0, 1, step=0.01),xticks=np.arange(0, 600, step=100))
    ax.set(xlim=[10,500],ylim=[0,0.075])
    ax.legend(handles,labelpairs,frameon=False,loc='upper right')
    plt.tight_layout()
    ax.set_title(areapair)
# plt.savefig(os.path.join(savedir,'NoiseCorr_anatomdistance_perArea' + sessions[sesidx].sessiondata['session_id'][0] + '.png'), format = 'png')
sns.despine(fig=plt.gcf(),top=True,right=True,offset=3)
my_savefig(plt.gcf(),os.path.join(savedir,'NoiseCorrelations'),'NoiseCorr_anatomdistance_perArea_Labeled_%dsessions' % nSessions)
# plt.savefig(os.path.join(savedir,'NoiseCorr_anatomdistance_perArea_regressout' + sessions[sesidx].sessiondata['session_id'][0] + '.png'), format = 'png')


#%% ############################################################################################
################### Noise correlations as a function of pairwise delta RF : ####################
############################# Labeled vs unlabeled neurons #######################################

areapairs = ['V1-V1','V1-PM','PM-PM']
clrs_areapairs = get_clr_area_pairs(areapairs)

labelpairs = np.unique(sessions[ises].labelmat[sessions[ises].labelmat != ''])
clrs_labelpairs = get_clr_labelpairs(labelpairs)

binedges = np.arange(0,120,10) 
nbins= len(binedges)-1      
# binmean = np.zeros((nSessions,len(areapairs),len(labelpairs),nbins))
binmean = np.full((nSessions,len(areapairs),len(labelpairs),nbins),np.nan)

handles = []
for iap,areapair in enumerate(areapairs):
    for ilp,labelpair in enumerate(labelpairs):
        for ises in range(nSessions):
            areafilter = sessions[ises].areamat==areapair
            labelfilter = sessions[ises].labelmat==labelpair
            cellfilter = np.logical_and(areafilter,labelfilter)

            # signalfilter = np.meshgrid(sessions[ises].celldata['tuning_var']>0.05,sessions[ises].celldata['tuning_var']>0.05)
            # signalfilter = np.logical_and(signalfilter[0],signalfilter[1])
            # filter = np.logical_and(np.logical_and(signalfilter,areafilter),labelfilter)
            if np.any(cellfilter):
                binmean[ises,iap,ilp,:] = binned_statistic(x=sessions[ises].distmat_rf[cellfilter].flatten(),
                                                values=sessions[ises].noise_corr[cellfilter].flatten(),
                            statistic='mean', bins=binedges)[0]


#%% Make the figure:
plt.figure(figsize=panel_figsize(3,1))
for iap,areapair in enumerate(areapairs):
    ax = plt.subplot(1,3,iap+1)
    for ilp,labelpair in enumerate(labelpairs):
        # handles.append(shaded_error(ax=ax,x=binedges[:-1],y=binmean[:,iap,ilp,:].squeeze(),error='sem',color=clrs_areapairs[iap]))
        # handles.append(shaded_error(ax=ax,x=binedges[:-1],y=binmean[:,iap,ilp,:].squeeze(),
                                    # yerror=binmean[:,iap,ilp,:].squeeze()/5,color=clrs_labelpairs[ilp]))
        handles.append(shaded_error(ax=ax,x=binedges[:-1],y=binmean[:,iap,ilp,:].squeeze(),error='sem',color=clrs_labelpairs[ilp]))
    ax.set(xlabel='Delta RF',ylabel='Noise Correlation',
           yticks=np.arange(0, 1, step=0.01),xticks=np.arange(0, 120, step=10))
    ax.set(xlim=[0,60],ylim=[0,0.11])
    ax.legend(handles,labelpairs,frameon=False,loc='upper right')
    plt.tight_layout()
    ax.set_title(areapair)
# plt.savefig(os.path.join(savedir,'NoiseCorr_anatomdistance_perArea' + sessions[sesidx].sessiondata['session_id'][0] + '.png'), format = 'png')
sns.despine(fig=plt.gcf(),top=True,right=True,offset=3)
my_savefig(plt.gcf(),os.path.join(savedir,'NoiseCorrelations'),'NoiseCorr_deltaRF_Labeled_%dsessions' % nSessions)
# plt.savefig(os.path.join(savedir,'NoiseCorr_anatomdistance_perArea_regressout' + sessions[sesidx].sessiondata['session_id'][0] + '.png'), format = 'png')



sessions[0].celldata['rf_azimuth']
sessions[0].celldata['rf_p']

# %% @#















### Legacy plots: 


#%% Cell showing negative noise correlations with increasing fluo in Chan 2 if not curated session
sesidx = 0
filter_area = sessions[sesidx].celldata['roi_name']=='V1'
fig,(ax1,ax2) = plt.subplots(1,2,figsize=panel_figsize(2,1))
ax1.scatter(sessions[sesidx].celldata['meanF_chan2'][filter_area],
            np.nanmean(sessions[sesidx].noise_corr[filter_area,:],axis=1),alpha = 0.7,c=clrs_areapairs[0],s=5)
ax1.set_xlabel('F Chan2')
ax1.set_ylabel('Noise Correlations')
filter_area = sessions[sesidx].celldata['roi_name']=='PM'
ax2.scatter(sessions[sesidx].celldata['meanF_chan2'][filter_area],
            np.nanmean(sessions[sesidx].noise_corr[filter_area,:],axis=1),alpha = 0.7,c=clrs_areapairs[1],s=5)
ax2.set_xlabel('F Chan2')
# ax2.set_ylabel('Noise Correlations')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(plt.gcf(),savedir,'NoiseCorr_FChan2_curated_%s' % sessions[sesidx].sessiondata['session_id'][0])
