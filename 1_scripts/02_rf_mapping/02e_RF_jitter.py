"""
RF jitter: how far is each neuron's RF (soma fit, F) from the RF of its surrounding neuropil (Fneu)?
The deviation |RF_F - RF_Fneu| (azimuth, elevation, euclidean) is shown against the RF fit quality (r2 of the F fit),
per area. Moved from 02a_quantification_RF; the original used RF fit p-values (rf_p_F), which no longer exist in
celldata, so fit quality is now the r2 of the 2D gaussian fit.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from rfgeometry.loaddata.session_info import filter_sessions
from rfgeometry.loaddata.datasets import exclude_sessions
from rfgeometry.utils.params import params
from rfgeometry.utils.plot_lib import *  # shared colors and styling
from rfgeometry.paths import pipeline_dir

savedir = pipeline_dir('02e_RF_jitter', 'out')

#%% Load celldata of all GR and GN sessions with RF mapping (same selection as the datasets, 01a; as in 02c):
sessions = []
for protocol in ['GR', 'GN']:
    ses_p, _    = filter_sessions(protocols=protocol, filter_areas=params['areas'], session_rf=True)
    ses_p, _    = exclude_sessions(ses_p, params['exclude_sessions_drift'])
    sessions   += [s for s in ses_p if s.session_id not in [t.session_id for t in sessions]]  # GR first if both
nSessions = len(sessions)

clrs_areas  = get_clr_areas(params['areas'])

#%% Distribution of the neuropil RF fit quality:
celldata    = pd.concat([ses.celldata for ses in sessions]).reset_index(drop=True)

fig, ax = plt.subplots(1, 1, figsize=panel_figsize())
ax.hist(celldata['rf_r2_Fneu'], color='gray', bins=np.arange(0, 1, step=0.025))
ax.set_xlabel('RF fit r$^2$ (Fneu)')
ax.set_ylabel('Neurons')
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'RF_r2_Fneu_hist')

#%% ## remove any double cells (for example recorded in both GR and RF)
celldata    = celldata.drop_duplicates(subset='cell_id', keep="first")
celldata    = celldata[~np.isnan(celldata['rf_az_Fneu'])]

r2data      = celldata['rf_r2_F']
dev_az      = np.abs(celldata['rf_az_F'] - celldata['rf_az_Fneu'])
dev_el      = np.abs(celldata['rf_el_F'] - celldata['rf_el_Fneu'])
dev_rf      = np.sqrt(dev_az**2 + dev_el**2)

#%% RF scatter (deviation from neuropil RF) vs RF fit quality:
alphaval    = 0.2
spat_dims   = ['az', 'el', 'rf']
devs        = {'az': dev_az, 'el': dev_el, 'rf': dev_rf}
thrs        = [25, 50]
fig, axes   = plt.subplots(2, 3, figsize=panel_figsize(3, 2))
for iarea, area in enumerate(params['areas']):
    idx = celldata['roi_name'] == area
    for ispat_dim, spat_dim in enumerate(spat_dims):
        ax = axes[iarea, ispat_dim]
        ax.scatter(r2data[idx], devs[spat_dim][idx], s=3, alpha=alphaval, color=clrs_areas[iarea])
        if spat_dim == 'rf':
            ax.axhline(y=thrs[iarea], color='black', linestyle='--')
            ax.text(y=thrs[iarea] + 5, x=0.5, s='Scatter thr')
        ax.axvline(params['r2_thr'], color='k', linestyle=':')
        ax.set_ylim([0, 100])
        ax.set_xlim([0, 1])
        ax.set_title(area + ' ' + spat_dim)
        ax.set_xlabel('RF fit r$^2$ (F)')
        ax.set_ylabel('RF Scatter (deg)')
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'RF_scatter_vs_r2')

#%% ##################### How far are individual cells from neuropil #####################
fig, axes = plt.subplots(1, 4, figsize=panel_figsize(4, 1))
bins = np.arange(-200, 200, step=5)
for iarea, area in enumerate(params['areas']):
    idx = celldata['roi_name'] == area
    for idim, (dim, label) in enumerate([('az', 'Azimuth'), ('el', 'Elevation')]):
        ax = axes[2 * iarea + idim]
        ax.hist(celldata['rf_%s_F' % dim][idx] - celldata['rf_%s_Fneu' % dim][idx], bins=bins, density=True,
                color=clrs_areas[iarea])
        ax.set_title('%s - %s' % (area, label))
plt.suptitle('RF Scatter vs Neuropil')
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'RF_jitter_hist')

#%% Median RF jitter as a function of the RF fit quality threshold:
r2_thrs     = np.arange(0, 0.8, 0.05)
jitterdata  = np.full((2, len(params['areas']), len(r2_thrs)), np.nan)    # azimuth/elevation x params['areas'] x thresholds
for ithr, thr in enumerate(r2_thrs):
    for iarea, area in enumerate(params['areas']):
        idx = np.logical_and(celldata['roi_name'] == area, celldata['rf_r2_F'] > thr)
        jitterdata[0, iarea, ithr] = np.nanmedian(dev_az[idx])
        jitterdata[1, iarea, ithr] = np.nanmedian(dev_el[idx])

fig, axes = plt.subplots(1, 2, figsize=panel_figsize(2, 1))
for idim, label in enumerate(['Azimuth', 'Elevation']):
    ax = axes[idim]
    for iarea, area in enumerate(params['areas']):
        ax.plot(r2_thrs, jitterdata[idim, iarea, :], linestyle='-', color=clrs_areas[iarea], label=area)
    ax.axvline(params['r2_thr'], color='k', linestyle='--')
    ax.text(params['r2_thr'] + 0.02, 40, 'r$^2$ = %.1f' % params['r2_thr'])
    ax.set_xlabel('RF fit r$^2$ threshold (F)')
    ax.set_ylabel('Median RF jitter (deg)')
    ax.set_ylim([0, 50])
    ax.set_title(label)
axes[0].legend(frameon=False)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'RF_jitter_vs_r2thr')

# %%
