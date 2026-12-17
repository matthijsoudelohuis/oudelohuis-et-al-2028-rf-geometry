# -*- coding: utf-8 -*-
"""
Temporal dynamics of the sparse-noise response in deconvolved activity (suite2p spks), to choose the response
window for RF estimation (00e). For every neuron with a good existing RF (celldata rf_r2_F, sparse noise on F),
the spks around each stimulus frame onset are averaged separately for frames in which the block at the neuron's
RF center was ON (white), OFF (black) or gray; the evoked response (kernel) is ON - gray and OFF - gray. The
stimulus frames follow each other without a gap and are independent, so the kernel isolates the response to one
frame even though the next frame's response overlaps with it. Imaging frames (~5.3 Hz) fall at different phases
relative to the stimulus onsets, which gives a finer time resolution than the imaging frame period.

Needs the raw data (suite2p spks, RF behavior logs) and the preprocessing packages (like 00e). Exploratory:
loads and plots in one go.
"""

#%% Imports
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from natsort import natsorted

from rfgeometry.loaddata.get_data_folder import get_rawdata_drive, get_data_folder
from rfgeometry.preprocessing.locate_rf import proc_RF, vec_azimuth, vec_elevation
from rfgeometry.preprocessing.preprocesslib import align_timestamps
from rfgeometry.utils.plot_lib import *
from rfgeometry.paths import pipeline_dir

savedir = pipeline_dir('00g_rf_spks_kernel', 'out')

#%% Settings
session_list    = [('LPE10885', '2023_10_19'),
                   ('LPE11086', '2024_01_10'),
                   ('LPE12223', '2024_06_10')]
rf_r2_min       = 0.3           # neurons with an existing RF fit (rf_r2_F) above this
t_win           = (-1.0, 2.5)   # s around stimulus frame onset
t_binsize       = 0.05          # s
t_norm          = (0, 1.5)      # s, window in which each neuron's kernel is normalized to its peak
windows         = {'F (current)': (0.0, 0.3), 'spks (00e)': (0.1, 0.2)}   # response windows: start, ISI + stop

binedges        = np.arange(t_win[0], t_win[1] + t_binsize / 2, t_binsize)
bincenters      = binedges[:-1] + t_binsize / 2

#%% Kernels per session
kernels = []        # one DataFrame row per neuron: session, area, isi, kernel_on, kernel_off
for animal_id, sessiondate in session_list:
    session_id  = animal_id + '_' + sessiondate
    rawdir      = get_rawdata_drive([animal_id], protocols=['RF'])
    sesfolder   = os.path.join(rawdir, animal_id, sessiondate)
    rf_folder   = os.path.join(sesfolder, 'RF', 'Behavior')
    sessiondata = pd.DataFrame({'protocol': ['RF'], 'animal_id': [animal_id], 'sessiondate': [sessiondate],
                                'fs': [5.317], 'session_id': [session_id]})
    triggerdata = pd.read_csv(os.path.join(rf_folder, [f for f in os.listdir(rf_folder) if 'triggerdata' in f][0]),
                              skiprows=1).to_numpy()
    grid_array, RF_timestamps = proc_RF(rawdir, sessiondata)
    nrows, ncols, nstim = grid_array.shape
    isi         = np.diff(RF_timestamps).mean()

    # Existing RFs (sparse noise on F) of the cells of this session:
    celldata    = pd.read_csv(os.path.join(get_data_folder(), 'RF', animal_id, sessiondate, 'celldata.csv'))
    celldata['roi'] = celldata['cell_id'].str.split('_').str[-1].astype(int)
    celldata    = celldata[celldata['rf_r2_F'] > rf_r2_min]
    # RF center -> grid block (inverse of the conversion in locate_rf):
    celldata['col'] = np.round((celldata['rf_az_F'] - vec_azimuth[0]) / np.diff(vec_azimuth)[0] * ncols).astype(int)
    celldata['row'] = np.round((celldata['rf_el_F'] - vec_elevation[0]) / np.diff(vec_elevation)[0] * nrows).astype(int)
    celldata    = celldata[celldata['col'].between(0, ncols - 1) & celldata['row'].between(0, nrows - 1)]

    plane_folders = natsorted([f.path for f in os.scandir(os.path.join(sesfolder, 'suite2p'))
                               if f.is_dir() and f.name[:5] == 'plane'])
    for iplane, plane_folder in enumerate(plane_folders):
        cells   = celldata[celldata['plane_idx'] == iplane]
        if len(cells) == 0:
            continue
        ops     = np.load(os.path.join(plane_folder, 'ops.npy'), allow_pickle=True).item()
        ts, frame_idx = align_timestamps(sessiondata, ops, triggerdata)
        ts      = np.squeeze(ts)
        spks    = np.load(os.path.join(plane_folder, 'spks.npy'))[cells['roi'].to_numpy()][:, frame_idx == 1].T

        # All (stimulus frame, imaging frame) pairs within t_win of the stimulus onset:
        i0      = np.searchsorted(ts, RF_timestamps + t_win[0])
        i1      = np.searchsorted(ts, RF_timestamps + t_win[1])
        kpair   = np.repeat(np.arange(nstim), i1 - i0)
        fpair   = np.concatenate([np.arange(a, b) for a, b in zip(i0, i1)])
        bpair   = np.digitize(ts[fpair] - RF_timestamps[kpair], binedges) - 1
        ok      = (bpair >= 0) & (bpair < len(bincenters))
        kpair, fpair, bpair = kpair[ok], fpair[ok], bpair[ok]
        B       = np.zeros((len(bincenters), len(bpair)))
        B[bpair, np.arange(len(bpair))] = 1

        S       = spks[fpair]                                                       # pairs x neurons
        state   = grid_array[cells['row'].to_numpy(), cells['col'].to_numpy()].T    # stim frames x neurons
        state   = state[kpair]                                                      # pairs x neurons: -1, 0, 1
        mean_by = {}
        for name, val in [('on', 1), ('off', -1), ('gray', 0)]:
            C           = (state == val).astype(float)
            with np.errstate(invalid='ignore', divide='ignore'):
                mean_by[name] = (B @ (S * C)) / (B @ C)                             # bins x neurons
        for n, (_, cell) in enumerate(cells.iterrows()):
            kernels.append(dict(session_id=session_id, area=cell['roi_name'], plane=iplane, roi=cell['roi'],
                                isi=isi, blockdeg=5 if nrows == 13 else 9, rf_r2=cell['rf_r2_F'],
                                kernel_on=mean_by['on'][:, n] - mean_by['gray'][:, n],
                                kernel_off=mean_by['off'][:, n] - mean_by['gray'][:, n],
                                mean_spks=spks[:, n].mean()))
    print('%s: grid %d x %d, ISI %.2f s, %d neurons with rf_r2_F > %.1f' % (session_id, nrows, ncols, isi,
          np.sum([k['session_id'] == session_id for k in kernels]), rf_r2_min))

kernels = pd.DataFrame(kernels)

#%% Normalize: each neuron's kernel (mean of ON and OFF) divided by its peak in t_norm
innorm  = (bincenters >= t_norm[0]) & (bincenters <= t_norm[1])
for name in ['on', 'off']:
    kernels['norm_' + name] = None
peaks   = []
for i, k in kernels.iterrows():
    avg     = (k['kernel_on'] + k['kernel_off']) / 2
    peak    = np.nanmax(avg[innorm])
    peaks.append(peak)
    kernels.at[i, 'norm_on']  = k['kernel_on'] / peak
    kernels.at[i, 'norm_off'] = k['kernel_off'] / peak
    kernels.at[i, 't_peak']   = bincenters[innorm][np.nanargmax(avg[innorm])]
kernels['peak'] = peaks
kernels = kernels[kernels['peak'] > 0]

def mean_sem(arrs):
    a = np.stack(arrs)
    return np.nanmean(a, 0), np.nanstd(a, 0) / np.sqrt(np.sum(np.isfinite(a), 0))

#%% Plot: mean normalized kernel per session (ON, OFF) and per area, with the response windows
sessions    = kernels['session_id'].unique()
clrs_onoff  = {'on': '#E69F00', 'off': '#0072B2'}
clrs_win    = {'F (current)': 'grey', 'spks (00e)': 'k'}
fig, axes   = plt.subplots(2, len(sessions), figsize=panel_figsize(len(sessions), 2), sharex=True, sharey='row')
for ises, ses in enumerate(sessions):
    k       = kernels[kernels['session_id'] == ses]
    isi     = k['isi'].iloc[0]
    ax      = axes[0, ises]
    for name in ['on', 'off']:
        m, s = mean_sem(k['norm_' + name].to_list())
        ax.plot(bincenters, m, color=clrs_onoff[name], label=name.upper())
        ax.fill_between(bincenters, m - s, m + s, color=clrs_onoff[name], alpha=0.3, lw=0)
    ax.set_title('%s\n%d deg, ISI %.2f s, n=%d' % (ses, k['blockdeg'].iloc[0], isi, len(k)))
    ax = axes[1, ises]
    for area in ['V1', 'PM']:
        ka = k[k['area'] == area]
        if len(ka) == 0:
            continue
        m, s = mean_sem([(a + b) / 2 for a, b in zip(ka['norm_on'], ka['norm_off'])])
        ax.plot(bincenters, m, color=get_clr_areas([area]), label='%s (n=%d)' % (area, len(ka)))
        ax.fill_between(bincenters, m - s, m + s, color=get_clr_areas([area]), alpha=0.3, lw=0)
    for ax in axes[:, ises]:
        ax.axhline(0, color='k', lw=0.5)
        ax.axvline(0, color='k', lw=0.5, ls=':')
        ax.axvline(isi, color='k', lw=0.5, ls='--')
        for iw, (wname, (start, stop)) in enumerate(windows.items()):
            ax.plot([start, isi + stop], [1.15 + 0.1 * iw] * 2, color=clrs_win[wname], lw=1.5,
                    label=wname if ises == 0 and ax is axes[0, 0] else None)
        ax.legend(frameon=False, fontsize=5)
axes[0, 0].set_ylabel('Evoked spks vs gray\n(norm. to peak)')
axes[1, 0].set_ylabel('Mean of ON and OFF\n(norm. to peak)')
for ax in axes[1]:
    ax.set_xlabel('Time from stimulus onset (s)')
plt.tight_layout()
my_savefig(fig, savedir, 'spks_kernel_sparse_noise')

#%% Peak time and summary per session and area
print(kernels.groupby(['session_id', 'area'])['t_peak'].describe(percentiles=[.25, .5, .75]).round(2))

# %%
