# -*- coding: utf-8 -*-
"""
Validation of the rotated delta RF maps on example GR sessions: maps of correlations as a function of the RF
offset rotated to the source neuron's preferred orientation, per center orientation and delta ori, to check the
rotation and plotting conventions. Also schematics of delta RF, RF angle, delta azimuth/elevation, and the
distribution of delta azimuth and elevation per area pair.
"""

#%% ###################################################

import copy
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binned_statistic_2d

from rfgeometry.loaddata.session_info import filter_sessions
from rfgeometry.utils.corr_lib import *
from rfgeometry.utils.tuning import compute_tuning_wrapper,ori_remapping
from rfgeometry.utils.layer_lib import assign_layer2
from rfgeometry.utils.geom_lib import harmonic_map, fit_harmonic

from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir = pipeline_dir('06c_validation_collinear','out')

#%% #############################################################################
session_list        = np.array([['LPE09665_2023_03_21',
                                 'LPE10919_2023_11_06']])

sessions,nSessions   = filter_sessions(protocols = ['GR'],only_session_id=session_list)

#%%  Load data properly:      
# calciumversion = 'deconv'
for ises in range(nSessions):
    # sessions[ises].load_data(load_behaviordata=False, load_calciumdata=True,calciumversion='dF')
    sessions[ises].load_respmat(load_behaviordata=True, load_calciumdata=True,load_videodata=True,
                                calciumversion=params['calciumversion'],keepraw=False)

#%%
sessions = ori_remapping(sessions)

#%% ########################### Compute tuning metrics: ###################################
sessions = compute_tuning_wrapper(sessions)

#%% 
for ises in range(len(sessions)):
    dpref = np.subtract.outer(sessions[ises].celldata['pref_ori'].to_numpy(),sessions[ises].celldata['pref_ori'].to_numpy())
    sessions[ises].delta_pref = np.min(np.array([np.abs(dpref+360),np.abs(dpref-0),np.abs(dpref-360)]),axis=0)

#%% ##################### Compute pairwise neuronal distances: ##############################
sessions = compute_pairwise_anatomical_distance(sessions)

#%%  #assign arealayerlabel
for ises in range(nSessions):   
    sessions[ises].celldata = assign_layer2(sessions[ises].celldata,splitdepth=params['layer_splitdepth'])
    sessions[ises].celldata['arealayerlabel'] = sessions[ises].celldata['arealabel'] + sessions[ises].celldata['layer'] 
    sessions[ises].celldata['arealayer'] = sessions[ises].celldata['roi_name'] + sessions[ises].celldata['layer'] 

#%%
from sklearn.decomposition import FactorAnalysis as FA
from rfgeometry.utils.plot_lib import *

areas = ['V1','PM']
n_components = 20
fa = FA(n_components=n_components)

# comps = np.array([0,1,2,3,4,5,6,7,8,9])
comps = np.arange(1,n_components)

for ises,ses in tqdm(enumerate(sessions),total=nSessions,desc='Computing noise correlations'):
    
    [N,K]                           = np.shape(sessions[ises].respmat) #get dimensions of response matrix
    if sessions[ises].sessiondata['protocol'][0]=='GR':
        resp_meanori,respmat_res        = mean_resp_gr(sessions[ises])
    elif sessions[ises].sessiondata['protocol'][0]=='GN':
        resp_meanori,respmat_res        = mean_resp_gn(sessions[ises])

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

#%% #########################################################################################

#%% Loop over all delta preferred orientations and store mean correlations as well as distribution of pos and neg correlations:
# areapairs           = ['V1-PM','PM-V1']
# layerpairs          = ' '
# layerpairs          = ['L2/3-L2/3', 'L2/3-L5']'
# projpairs           = 'unl-unl'

areapair           ='V1-PM'
# areapair           ='V1-V1'
layerpair         = ' '
# projpair          = 'unl-unl'
projpair          = ' '

ises                = 1
centerori           = 0
deltaori            = 0
rotate_prefori      = params['rotate_prefori']

# corr_type           = 'noise_cov'

binresolution       = 5  # local override of params['binresolution']
binlim              = 60

#Binning parameters 2D:
binedges_2d     = np.arange(-binlim,binlim,binresolution)+binresolution/2 
bincenters_2d   = binedges_2d[:-1]+binresolution/2 
nBins           = len(bincenters_2d)

celldata        = copy.deepcopy(sessions[ises].celldata)
corrdata        = getattr(sessions[ises],params['corr_type']).copy()

el              = celldata['rf_el_' + params['rf_type']].to_numpy()
az              = celldata['rf_az_' + params['rf_type']].to_numpy()

delta_el        = el[None,:] - el[:,None]
delta_az        = az[None,:] - az[:,None]

delta_rf        = np.sqrt(delta_az**2 + delta_el**2)

# plt.hist(el.flatten(),bins=np.linspace(-100,100,100))
# plt.hist(az.flatten(),bins=np.linspace(-100,100,100))

# Careful definitions:
# delta_az is target neurons azimuth minus source neurons azimuth position (row = source, column = target):
# plt.imshow(delta_az[:10,:10],vmin=-20,vmax=20,cmap='bwr')
# entry delta_az[0,1] being positive means target neuron RF is to the right of source neuron
# entry delta_el[0,1] being positive means target neuron RF is above source neuron
# To rotate azimuth and elevation to relative to the preferred orientation of the source neuron
# means that for a neuron with preferred orientation 45 deg all delta az and delta el of paired neruons
# will rotate 45 deg, such that now delta azimuth and delta elevation is relative to the angle 
# of pref ori of the source neuron

# Rotate delta azimuth and delta elevation to the pref ori of the source neuron
# delta_az is source neurons
if rotate_prefori: 
    for iN in range(len(celldata)):
        ori_rots            = 360 - np.tile(celldata['pref_ori'][iN],len(celldata))
        angle_vec           = np.vstack((delta_el[iN,:], delta_az[iN,:]))
        angle_vec_rot       = apply_ori_rot(angle_vec,ori_rots) 
        delta_el[iN,:]      = angle_vec_rot[0,:]
        delta_az[iN,:]      = angle_vec_rot[1,:]

    delta_rf         = np.sqrt(delta_az**2 + delta_el**2)
    # angle_rf         = np.mod(np.arctan2(delta_az,delta_el)+np.pi/2,np.pi*2)
    # angle_rf         = np.mod(angle_rf+np.deg2rad(polarbinres/2),np.pi*2) - np.deg2rad(polarbinres/2)
    # plt.hist(angle_rf.flatten())

# plt.scatter(angle_rf_b[celldata['pref_ori']==90,:].flatten(),angle_rf[celldata['pref_ori']==90,:].flatten())

rffilter        = np.meshgrid(celldata['rf_r2_' + params['rf_type']]> params['r2_thr'],celldata['rf_r2_'  + params['rf_type']] > params['r2_thr'])
rffilter        = np.logical_and(rffilter[0],rffilter[1])


if params['tuned_thr']:
    if params['tuned_thr']<1:
        tuningfilter    = np.meshgrid(celldata['tuning_var']>params['tuned_thr'],celldata['tuning_var']>params['tuned_thr'])
    elif params['tuned_thr']>1:
        tuningfilter    = np.meshgrid(celldata['gOSI']>np.percentile(celldata['gOSI'],100-params['tuned_thr']),
                                        celldata['gOSI']>np.percentile(celldata['gOSI'],100-params['tuned_thr']))
    tuningfilter    = np.logical_and(tuningfilter[0],tuningfilter[1])
else: 
    tuningfilter    = np.ones(np.shape(rffilter))

centerorifilter = np.tile(celldata['pref_ori']== centerori,(len(celldata),1)).T

nanfilter       = np.all((~np.isnan(corrdata),~np.isnan(delta_rf)),axis=0)

proxfilter      = ~(sessions[ises].distmat_xy<params['min_dist'])

if deltaori is not None:
    if isinstance(deltaori,(float,int)):
        deltaori = np.array([deltaori,deltaori])
    if np.shape(deltaori) == (1,):
        deltaori = np.tile(deltaori,2)
    assert np.shape(deltaori) == (2,),'deltaori must be a 2x1 array'
    delta_pref = sessions[ises].delta_pref.copy()
    # delta_pref = np.mod(sessions[ises].delta_pref,90) #convert to 0-90, direction tuning is ignored
    # delta_pref[sessions[ises].delta_pref == 90] = 90 #after modulo operation, restore 90 as 90
    deltaorifilter = np.all((delta_pref >= deltaori[0], #find all entries with delta_pref between deltaori[0] and deltaori[1]
                            delta_pref <= deltaori[1]),axis=0)
else:
    deltaorifilter = np.ones(np.shape(rffilter)).astype(bool)

areafilter      = filter_2d_areapair(sessions[ises],areapair)

layerfilter     = filter_2d_layerpair(sessions[ises],layerpair)

projfilter      = filter_2d_projpair(sessions[ises],projpair)
#Combine all filters into a single filter:
cellfilter      = np.all((rffilter,tuningfilter,areafilter,
                    layerfilter,projfilter,proxfilter,nanfilter,centerorifilter,
                    deltaorifilter),axis=0)
# valuedata are the correlation values, these are going to be binned
vdata               = corrdata[cellfilter].flatten()
#First 2D binning: x is elevation, y is azimuth, 
xdata               = delta_el[cellfilter].flatten()
ydata               = delta_az[cellfilter].flatten()

bin_2d   = binned_statistic_2d(x=xdata, y=ydata, values=vdata,bins=binedges_2d, statistic='sum')[0]

# Count how many correlation observations are in each bin:
bin_2d_count  = np.histogram2d(x=xdata,y=ydata,bins=binedges_2d)[0]

bin_2d = bin_2d / bin_2d_count


fig,axes = plt.subplots(2,1,figsize=panel_figsize(1,2))
ax=axes[0]
ax.scatter(ydata,xdata,s=5,c=vdata,cmap='magma',vmin=-0.1,vmax=0.25)
# ax.scatter(xdata,ydata,s=5,c=vdata,cmap='magma',vmin=-0.1,vmax=0.25)
ax.set_xlim(-binlim,binlim)
ax.set_ylim(-binlim,binlim)
ax.set_xlabel('Azimuth')
ax.set_ylabel('Elevation')
ax.set_title('%s - %d deg' % (areapair,centerori))

ax=axes[1]
delta_az,delta_el   = np.meshgrid(bincenters_2d,bincenters_2d)

ax.pcolor(delta_az,delta_el,bin_2d,vmin=np.nanpercentile(bin_2d,5),
          vmax=np.nanpercentile(bin_2d,95),cmap='magma')
ax.set_facecolor('grey')

filename = '%s_%ddeg_%s_rotated%d_%s' % (areapair,centerori,params['corr_type'],rotate_prefori,
                                         sessions[ises].session_id)
my_savefig(fig,savedir,filename)




#%% ##############################################################################################################
# Schematics of delta RF and RF angle, and delta azimuth/elevation distributions
# (from 06c_GR_collinear lines 180-301)
# ##############################################################################################################
#%% Show delta RF and angle RF in simple schematic plots:

#Binning parameters 2D:
binresolution   = 5  # local override of params['binresolution']
binlim          = 75
binedges_2d     = np.arange(-binlim,binlim,binresolution)+binresolution/2 
bincenters_2d   = binedges_2d[:-1]+binresolution/2 
nBins           = len(bincenters_2d)

delta_az,delta_el = np.meshgrid(bincenters_2d,-bincenters_2d)
delta_rf         = np.sqrt(delta_az**2 + delta_el**2)
# angle_rf         = np.mod(np.arctan2(delta_el,delta_az)-np.pi,np.pi*2)
angle_rf         = np.mod(np.arctan2(delta_az,delta_el)+np.pi/2,np.pi*2)
# angle_rf         = np.mod(np.arctan2(delta_el,delta_az)+np.pi,np.pi*2)
# polarbinres     = 90
# angle_rf         = np.mod(angle_rf+np.deg2rad(polarbinres/2),np.pi*2) - np.deg2rad(polarbinres/2)

cmap = 'cool'
cmap = 'bone_r'
# cmap = 'copper_r'

fig,axes = plt.subplots(1,2,figsize=panel_figsize(2,1))
im = axes[0].imshow(delta_rf,extent=[-binlim,binlim,-binlim,binlim],cmap=cmap,vmin=0,vmax=80)
axes[0].set_title('Δ RF')
axes[0].set_xlabel(u'Δ Azimuth (\N{DEGREE SIGN})')
axes[0].set_ylabel(u'Δ Elevation (\N{DEGREE SIGN})')
axes[0].set_xticks([-50,0,50])
axes[0].set_yticks([-50,0,50])
cbar = fig.colorbar(im,ax=axes[0],shrink=0.35,aspect=5,pad=0.2)
cbar.ax.set_title(u'ΔRF (\N{DEGREE SIGN})')
# cbar.set_ticks([0,50,100])
cbar.set_ticks([0,50,80])

cmap = 'twilight'
# cmap = 'cool'
im = axes[1].imshow(np.rad2deg(angle_rf),extent=[-binlim,binlim,-binlim,binlim],cmap=cmap)
# im = axes[1].pcolor(delta_az,delta_el,np.rad2deg(angle_rf),cmap=cmap,vmin=0,vmax=360)
axes[1].set_title('RF Angle')
axes[1].set_xlabel(u'Δ Azimuth (\N{DEGREE SIGN})')
axes[1].set_xticks([-50,0,50])
axes[1].set_yticks([-50,0,50])
cbar = fig.colorbar(im,ax=axes[1],shrink=0.35,aspect=5,pad=0.2)
cbar.set_ticks([0,180,360])
cbar.ax.set_title(u'Angle (\N{DEGREE SIGN})')

plt.tight_layout()
# fig.savefig(os.path.join(savedir,'DeltaRF_AngleRF_2D' + '.png'), format = 'png')

#%% Show definition of delta azimuth and elevation:

cmap = 'twilight_r'
cmap = 'coolwarm'

fig,axes = plt.subplots(1,2,figsize=panel_figsize(2,1))
im = axes[0].imshow(delta_az,extent=[-binlim,binlim,-binlim,binlim],cmap=cmap)
axes[0].set_title('Azimuth')
axes[0].set_xlabel(u'Δ Azimuth (\N{DEGREE SIGN})')
axes[0].set_ylabel(u'Δ Elevation (\N{DEGREE SIGN})')
axes[0].set_xticks([-50,0,50])
axes[0].set_yticks([-50,0,50])
cbar = fig.colorbar(im,ax=axes[0],shrink=0.35,aspect=5,pad=0.2)
cbar.set_ticks([-70,0,70])
cbar.set_ticklabels([u'-70\N{DEGREE SIGN}',u'0\N{DEGREE SIGN}',u'+70\N{DEGREE SIGN}'])

# cmap = 'cool'
im = axes[1].imshow(delta_el,extent=[-binlim,binlim,-binlim,binlim],cmap=cmap)
axes[1].set_title('Elevation')
axes[1].set_xlabel(u'Δ Azimuth (\N{DEGREE SIGN})')
axes[1].set_xticks([-50,0,50])
axes[1].set_yticks([-50,0,50])
cbar = fig.colorbar(im,ax=axes[1],shrink=0.35,aspect=5,pad=0.2)
cbar.set_ticks([-70,0,70])
cbar.set_ticklabels([u'-70\N{DEGREE SIGN}',u'0\N{DEGREE SIGN}',u'+70\N{DEGREE SIGN}'])

plt.tight_layout()
# fig.savefig(os.path.join(savedir,'DeltaAz_DeltaEl_2D' + '.png'), format = 'png')

#%% 
# rf_type             = 'Fsmooth'
areapairs            = ['V1-V1','PM-PM','V1-PM']
histedges           = np.arange(-100,100,10)
data_out            = np.empty((len(sessions),len(histedges)-1,2,len(areapairs)))

for ises in range(len(sessions)):
    for iap,areapair in enumerate(areapairs):
        source_el       = sessions[ises].celldata['rf_el_' + params['rf_type']].to_numpy()
        target_el       = sessions[ises].celldata['rf_el_' + params['rf_type']].to_numpy()
        delta_el        = target_el[None,:] - source_el[:,None]

        source_az       = sessions[ises].celldata['rf_az_' + params['rf_type']].to_numpy()
        target_az       = sessions[ises].celldata['rf_az_' + params['rf_type']].to_numpy()
        delta_az        = target_az[None,:] - source_az[:,None]

        areafilter      = filter_2d_areapair(sessions[ises],areapair)

        delta_rf        = np.sqrt(delta_az**2 + delta_el**2)
        # angle_rf        = np.mod(np.arctan2(delta_el,delta_az)-np.pi,np.pi*2)
        # angle_rf        = np.mod(angle_rf+np.deg2rad(polarbinres/2),np.pi*2) - np.deg2rad(polarbinres/2)
        data_out[ises,:,0,iap] = np.histogram(delta_el[areafilter].flatten(),bins=histedges)[0]
        data_out[ises,:,1,iap] = np.histogram(delta_az[areafilter].flatten(),bins=histedges)[0]

#%%
fig,axes = plt.subplots(len(areapairs),2,figsize=panel_figsize(2,len(areapairs)))
for iap,areapair in enumerate(areapairs):
    ax = axes[iap,0]
    for ises in range(len(sessions)):
        ax.plot(histedges[:-1],data_out[ises,:,0,iap])
    ax.set_title('Δ El -  %s' % areapair)
    ax.set_xticks([-100,-50,0,50,100])
    ax.set_xlim([-100,100])

    ax = axes[iap,1]
    for ises in range(len(sessions)):
        ax.plot(histedges[:-1],data_out[ises,:,1,iap])
    ax.set_xlim([-100,100])
    ax.set_xticks([-100,-50,0,50,100])
    ax.set_title('Δ Az -  %s' % areapair)
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig,savedir,'Hist_Delta_Az_El_areapairs')

#%% ##############################################################################################################
# Harmonic (polar) decomposition of the rotated delta RF map (B1): model maps
# corr(r, theta) = ring(r) + A2(r) cos(2 theta) + B2(r) sin(2 theta) + A1(r) sin(theta)
# r = |delta RF|, theta = angle of the rotated delta RF from the collinear axis (x = delta az rotated, along the
# source's preferred orientation; y = motion axis, + = ahead of the source along its preferred direction).
# ring: isotropic radial profile (decay, Mexican hat); A2 > 0: collinear > perpendicular at that r (A2 < 0:
# perpendicular); B2: oblique (diagonal) structure, expected 0 for orientation geometry (a built-in control);
# A1 > 0: ahead > behind along the motion axis (direction maps only). Each coefficient is a function of r, so the
# center and the surround can carry different geometry. The sector CSI (collinear - perpendicular, |theta| <= 45
# vs > 45 deg) of a pure A2 term equals 4/pi * the mean of A2(r) over the surround.

def rp_decay(a, lam, b=0):           # exponential decay with |delta RF|
    return lambda r: a * np.exp(-r / lam) + b
def rp_gauss(a, s):                  # center gaussian
    return lambda r: a * np.exp(-r**2 / (2 * s**2))
def rp_annulus(a, r0, w):            # surround ring at r0, width w
    return lambda r: a * np.exp(-(r - r0)**2 / (2 * w**2))
def rp_center(a, rc):                # anisotropy in the center: 0 at r = 0 (angle undefined), peak a at rc
    return lambda r: a * (r / rc) * np.exp(1 - r / rc)
def rp_sum(*fs):
    return lambda r: sum(f(r) for f in fs)
rp_zero = lambda r: 0 * r

decay = rp_decay(0.04, 10, 0.005)
hm_configs = {
    'Isotropic decay':                      dict(ring=decay),
    'Mexican hat':                          dict(ring=rp_sum(rp_gauss(0.05, 8), rp_annulus(-0.01, 28, 10))),
    'Co-axial center':                      dict(ring=decay, A2=rp_center(0.02, 8)),
    'Collinear surround':                   dict(ring=decay, A2=rp_annulus(0.01, 32, 8)),
    'Perpendicular surround':               dict(ring=decay, A2=rp_annulus(-0.01, 32, 8)),
    'Co-axial center,\nperpendicular surround': dict(ring=decay, A2=rp_sum(rp_center(0.02, 8), rp_annulus(-0.01, 32, 8))),
    'Oblique surround (B2, control)':       dict(ring=decay, B2=rp_annulus(0.01, 32, 8)),
    'Ahead surround (A1, direction)':       dict(ring=decay, A1=rp_annulus(0.01, 32, 8)),
    'Center suppression, perpendicular\n+ ahead surround': dict(ring=rp_sum(rp_gauss(-0.015, 8), rp_annulus(0.006, 30, 10)),
                                                         A2=rp_annulus(-0.008, 32, 8), A1=rp_annulus(0.006, 32, 8)),
}

lim         = 50
xg          = np.arange(-lim, lim + 1, 1.0)
X, Y        = np.meshgrid(xg, xg)
R           = np.hypot(X, Y)
TH          = np.arctan2(Y, X)
surr        = (R >= params['deltarf_surround'][0]) & (R <= params['deltarf_surround'][1])
colsector   = np.abs(np.cos(TH)) >= np.cos(np.pi / 4)
circ        = np.linspace(0, 2 * np.pi, 200)

rr          = np.linspace(0, lim, 200)
hm_legend   = {'ring': ('k',        'ring(r): isotropic, same at all angles (decay, Mexican hat)'),
               'A2':   ('tab:red',  'A2(r)·cos 2θ: > 0 collinear > perpendicular, < 0 perpendicular > collinear'),
               'B2':   ('tab:grey', 'B2(r)·sin 2θ: oblique (diagonal) structure, expected 0 (control)'),
               'A1':   ('tab:blue', 'A1(r)·sin θ: > 0 ahead > behind along the motion axis (direction maps only)')}

# One map + coefficient pair per configuration, two configurations per row
npercol     = 2
nrows       = int(np.ceil(len(hm_configs) / npercol))
fig, axes   = plt.subplots(nrows, 2 * npercol, figsize=panel_figsize(2 * npercol, nrows))
for icfg, (name, cfg) in enumerate(hm_configs.items()):
    axm, axp = axes[icfg // npercol, 2 * (icfg % npercol)], axes[icfg // npercol, 2 * (icfg % npercol) + 1]
    Z       = harmonic_map(X, Y, **cfg)
    Z[R > lim] = np.nan
    vmax    = np.nanmax(np.abs(Z))
    im      = axm.pcolormesh(xg, xg, Z, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='nearest', rasterized=True)
    for rad in params['deltarf_surround']:
        axm.plot(rad * np.cos(circ), rad * np.sin(circ), color='k', linestyle=':', linewidth=0.5)
    axm.plot([-lim, lim], [0, 0], color='grey', linewidth=0.3)
    axm.plot([0, 0], [-lim, lim], color='grey', linewidth=0.3)
    csi     = np.nanmean(Z[surr & colsector]) - np.nanmean(Z[surr & ~colsector])
    axm.set_title('%s\nsector CSI %.4f' % (name, csi))
    axm.set_aspect('equal')
    axm.set_xticks([-50, 0, 50]); axm.set_yticks([-50, 0, 50])
    axm.set_xlabel('Collinear Δ RF (deg)')
    axm.set_ylabel('Motion axis Δ RF (deg)\n(+ = ahead)')
    fig.colorbar(im, ax=axm, shrink=0.6, ticks=[-vmax, 0, vmax], format='%.3f')

    for term, (clr, _) in hm_legend.items():
        axp.plot(rr, cfg[term](rr) if term in cfg else 0 * rr, color=clr, label=term)
    axp.axhline(0, color='grey', linewidth=0.3)
    axp.axvspan(*params['deltarf_surround'], color='grey', alpha=0.1, linewidth=0)
    axp.set_title('coefficients')
    axp.set_xlabel('|Δ RF| (deg)')
    axp.set_ylabel('Coefficient (corr)')
    sns.despine(ax=axp, top=True, right=True, offset=3)
for ax in axes.flat[2 * len(hm_configs):]:
    ax.axis('off')
handles     = [plt.Line2D([], [], color=clr) for clr, _ in hm_legend.values()]
fig.legend(handles, [lab for _, lab in hm_legend.values()], loc='lower right', bbox_to_anchor=(0.98, 0.03),
           frameon=False, title='corr(r, θ) = ring + A2 cos 2θ + B2 sin 2θ + A1 sin θ\nθ from the collinear axis, '
           'grey band = surround', title_fontsize=6)
plt.tight_layout()
my_savefig(fig, savedir, 'Harmonic_model_maps_profiles')

#%% Recovery under uneven delta RF sampling: harmonic fit vs sector CSI
# Pairs are sampled from an anisotropic delta RF distribution (more spread along the motion axis than along the
# collinear axis), so within the surround the perpendicular sector holds pairs at larger |delta RF|. With a purely
# isotropic decay the sector CSI is then > 0, while the harmonic fit (ring terms per |delta RF| bin + cos/sin
# terms per bin, fitted jointly) recovers A2 = 0. The ring uses a slow (PM-like) decay that is still steep in the
# surround, where the bias is largest. fit_harmonic and harmonic_map are in rfgeometry/utils/geom_lib.py.

rng         = np.random.default_rng(0)
npairs      = 40000
noise_sd    = 0.05
redges      = np.arange(0, 55, 5)
rcent       = (redges[:-1] + redges[1:]) / 2
fig, axes   = plt.subplots(1, 3, figsize=panel_figsize(3, 1))
for ax, name in zip(axes, ['Isotropic decay', 'Collinear surround', 'Perpendicular surround']):
    cfg     = dict(hm_configs[name], ring=rp_decay(0.06, 20, 0.005))    # slow decay: steep in the surround
    dx, dy  = rng.normal(0, 12, npairs), rng.normal(0, 30, npairs)      # anisotropic sampling
    r, th   = np.hypot(dx, dy), np.arctan2(dy, dx)
    y       = harmonic_map(dx, dy, **cfg) + rng.normal(0, noise_sd, npairs)
    insurr  = (r >= params['deltarf_surround'][0]) & (r <= params['deltarf_surround'][1])
    iscol   = np.abs(np.cos(th)) >= np.cos(np.pi / 4)
    csi_sector = y[insurr & iscol].mean() - y[insurr & ~iscol].mean()
    fit     = fit_harmonic(r, th, y, redges)
    insurrb = (rcent >= params['deltarf_surround'][0]) & (rcent <= params['deltarf_surround'][1])
    csi_fit = 4 / np.pi * fit['A2'][insurrb].mean()
    ax.plot(rr, cfg.get('A2', rp_zero)(rr), color='tab:red', label='A2 true')
    ax.plot(rcent, fit['A2'], 'o', color='tab:red', markersize=2, label='A2 fit')
    ax.plot(rcent, fit['B2'], 'o', color='tab:grey', markersize=2, label='B2 fit')
    ax.axhline(0, color='grey', linewidth=0.3)
    ax.axvspan(*params['deltarf_surround'], color='grey', alpha=0.1, linewidth=0)
    ax.set_title('%s\nsector CSI %.4f, fit 4/π·A2 %.4f' % (name, csi_sector, csi_fit))
    ax.set_xlabel('|Δ RF| (deg)')
    ax.set_ylim([-0.02, 0.02])
axes[0].set_ylabel('A2 (corr)')
axes[0].legend(frameon=False)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Harmonic_fit_recovery_uneven_sampling')
