"""
RF size in V1 vs PM from the 2D Gaussian fits to the sparse-noise RF maps (celldata rf_sx_F, rf_sy_F: sigma in
azimuth and elevation, degrees). Neurons with an RF fit R2 above r2_thr are included. Per-neuron distributions are
shown pooled over sessions; statistics are done on per-session medians (paired V1 vs PM).
Note: the RF maps are smoothed by 1 grid block before fitting, so the fitted sigma includes that smoothing.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wilcoxon

from rfgeometry.loaddata.session_info import filter_sessions
from rfgeometry.loaddata.datasets import exclude_sessions
from rfgeometry.utils.params import params
from rfgeometry.utils.plot_lib import *  # shared colors and styling
from rfgeometry.paths import pipeline_dir

savedir = pipeline_dir('02c_rf_size', 'out')

#%% Load celldata of all GR and GN sessions with RF mapping (same selection as the datasets, 01a):
sessions = []
for protocol in ['GR', 'GN']:
    ses_p, _    = filter_sessions(protocols=protocol, filter_areas=params['areas'], session_rf=True)
    ses_p, _    = exclude_sessions(ses_p, params['exclude_sessions_drift'])
    sessions   += [s for s in ses_p if s.session_id not in [t.session_id for t in sessions]]  # GR first if both
nSessions = len(sessions)

# RF_blockdeg: size of the sparse-noise blocks (deg) of the session's RF mapping: 5 (13 x 52 grid, before May 2024)
# or 9 (7 x 26 grid). The RF maps are smoothed by 1 block before fitting, so sigma is larger for 9 deg blocks.
celldata = pd.concat([ses.celldata.assign(protocol=ses.sessiondata['protocol'][0],
                                          RF_blockdeg=ses.sessiondata['RF_blockdeg'][0]) for ses in sessions])
celldata = celldata.drop_duplicates(subset='cell_id', keep='first').reset_index(drop=True)

#%% RF fit version: celldata.csv holds v1 in rf_*_F and v2 (locate_rf_v2: robust fit with bounded sigma, 0.5 block
# to ncols/4 (az) and nrows/2 (el)) in rf_*_F_v2. Use v2 under the standard names, as 01a's apply_rf_v2 does.
RF_VERSION = 'v2'   # 'v1' or 'v2'
tag = '_v2' if RF_VERSION == 'v2' else ''   # v2 outputs get a suffix, v1 keep the old names
if RF_VERSION == 'v2':
    v2cols = [c for c in celldata.columns if c.startswith('rf_') and c.endswith('_v2')]
    assert 'rf_sx_F_v2' in v2cols, 'celldata has no v2 RF fit: run 00b with locate_rf_v2'
    nmiss  = celldata.groupby('session_id')['rf_r2_F_v2'].apply(lambda x: x.notna().sum() == 0)
    assert not nmiss.any(), 'sessions without a v2 RF fit: %s' % list(nmiss.index[nmiss])
    celldata = celldata.drop(columns=[c[:-3] for c in v2cols if c[:-3] in celldata]).rename(
        columns={c: c[:-3] for c in v2cols})

#%% RF size measures:
r2_thr      = 0.2   # local override of params['r2_thr'] (0.1): only well-fitted RFs for size estimates
clrs_areas  = get_clr_areas(params['areas'])

celldata['rf_sigma_F'] = np.sqrt(celldata['rf_sx_F'] * celldata['rf_sy_F'])   # geometric mean sigma (deg)
celldata['rf_area_F']  = celldata['rf_sx_F'] * celldata['rf_sy_F']            # sigma_x * sigma_y (deg^2)
celldata['rf_aspect_F'] = celldata['rf_sx_F'] / celldata['rf_sy_F']           # >1: elongated in azimuth
good = celldata[celldata['rf_r2_F'] > r2_thr]

print('Neurons with RF fit R2 > %.1f:' % r2_thr)
for area in params['areas']:
    n_all, n_good = np.sum(celldata['roi_name'] == area), np.sum(good['roi_name'] == area)
    print('  %s: %d of %d (%.0f%%)' % (area, n_good, n_all, 100 * n_good / n_all))

#%% Per-neuron distributions of sigma azimuth, sigma elevation and geometric mean sigma (pooled over sessions):
measures = [('rf_sx_F', 'RF $\\sigma$ azimuth (deg)'), ('rf_sy_F', 'RF $\\sigma$ elevation (deg)'),
            ('rf_sigma_F', 'RF $\\sigma$ (deg)\n(geometric mean)')]
fig, axes = plt.subplots(1, len(measures), figsize=panel_figsize(len(measures), 1))
for ax, (col, label) in zip(axes, measures):
    sns.boxplot(data=good, x='roi_name', y=col, hue='roi_name', palette=clrs_areas, order=params['areas'], hue_order=params['areas'],
                ax=ax, showfliers=False, legend=False)
    ax.set_xlabel('')
    ax.set_ylabel(label)
    ax.set_ylim(bottom=0)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'V1_PM_rf_size_neurons' + tag)

print('\nMedian over neurons (R2 > %.1f), deg:' % r2_thr)
for area in params['areas']:
    g = good[good['roi_name'] == area]
    print('  %s: sigma az %.1f, sigma el %.1f, geometric mean %.1f, aspect az/el %.2f (n = %d)'
          % (area, g['rf_sx_F'].median(), g['rf_sy_F'].median(), g['rf_sigma_F'].median(),
             g['rf_aspect_F'].median(), len(g)))

#%% Per-session medians, paired V1 vs PM (statistics across sessions):
min_neurons = 10    # min. neurons with a good RF fit in an area for its session median to be used
ses_med = (good.groupby(['session_id', 'RF_blockdeg', 'roi_name'])
               .agg(sx=('rf_sx_F', 'median'), sy=('rf_sy_F', 'median'), sigma=('rf_sigma_F', 'median'),
                    n=('rf_sigma_F', 'size'))
               .reset_index())
ses_med = ses_med[ses_med['n'] >= min_neurons]
ses_med.to_csv(os.path.join(savedir, 'rf_size_session_medians%s.csv' % tag), index=False)

blockdeg_markers = {5: 'o', 9: '^'}   # marker per sparse-noise block size (deg)
fig, axes = plt.subplots(1, 3, figsize=panel_figsize(3, 1))
print('\nPer-session medians (sessions with >= %d good RFs per area), mean +- SEM over sessions:' % min_neurons)
for ax, (col, label) in zip(axes, [('sx', 'RF $\\sigma$ azimuth (deg)'), ('sy', 'RF $\\sigma$ elevation (deg)'),
                                   ('sigma', 'RF $\\sigma$ (deg)')]):
    wide = ses_med.pivot(index=['session_id', 'RF_blockdeg'], columns='roi_name', values=col).reset_index('RF_blockdeg')
    pair = wide.dropna()
    for sid, row in pair.iterrows():
        ax.plot([0, 1], row[params['areas']].to_numpy(dtype=float), color='grey', linewidth=0.5, zorder=1)
    for iarea, area in enumerate(params['areas']):
        for bd, marker in blockdeg_markers.items():
            v = wide.loc[wide['RF_blockdeg'] == bd, area].dropna()
            ax.scatter(np.full(len(v), iarea), v, s=10, marker=marker, color=clrs_areas[iarea], zorder=2,
                       label='%d$\\degree$ blocks' % bd if iarea == 0 else None)
        v = wide[area].dropna()
        ax.errorbar(iarea + 0.2, v.mean(), yerr=v.sem(), fmt='o', color='k', markersize=3)
    _, p = wilcoxon(pair['V1'], pair['PM'])
    ax.set_xticks([0, 1], labels=['%s\n(n=%d)' % (a, wide[a].notna().sum()) for a in params['areas']])
    ax.set_xlim([-0.5, 1.5])
    ax.set_ylim(bottom=0)
    ax.set_ylabel(label)
    ax.set_title('paired %s (n = %d)' % (format_pval(p), len(pair)))
    print('  %-5s V1 %.1f +- %.1f, PM %.1f +- %.1f, PM/V1 %.2f +- %.2f, Wilcoxon %s (%d paired sessions)'
          % (col, wide['V1'].mean(), wide['V1'].sem(), wide['PM'].mean(), wide['PM'].sem(),
             (pair['PM'] / pair['V1']).mean(), (pair['PM'] / pair['V1']).sem(), format_pval(p), len(pair)))
    for bd in blockdeg_markers:
        w = pair[pair['RF_blockdeg'] == bd]
        print('        %d deg blocks: V1 %.1f +- %.1f, PM %.1f +- %.1f, PM/V1 %.2f (%d sessions)'
              % (bd, w['V1'].mean(), w['V1'].sem(), w['PM'].mean(), w['PM'].sem(), (w['PM'] / w['V1']).mean(), len(w)))
axes[0].legend(frameon=False, loc='lower left')
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'V1_PM_rf_size_sessions' + tag)

#%% Robustness: does the V1-PM difference depend on the fit-quality threshold?
print('\nGeometric mean sigma per R2 threshold (median over neurons; mean of session medians):')
for thr in [0.1, 0.2, 0.3, 0.5]:
    g   = celldata[celldata['rf_r2_F'] > thr]
    med = g.groupby(['session_id', 'roi_name'])['rf_sigma_F'].agg(['median', 'size']).reset_index()
    med = med[med['size'] >= min_neurons].pivot(index='session_id', columns='roi_name', values='median').dropna()
    print('  R2 > %.1f: neurons V1 %.1f / PM %.1f | sessions V1 %.1f / PM %.1f, PM/V1 %.2f (%d sessions)'
          % (thr, g.loc[g['roi_name'] == 'V1', 'rf_sigma_F'].median(), g.loc[g['roi_name'] == 'PM', 'rf_sigma_F'].median(),
             med['V1'].mean(), med['PM'].mean(), (med['PM'] / med['V1']).mean(), len(med)))

#%% RF size vs fit quality (is size confounded with R2?):
fig, ax = plt.subplots(figsize=panel_figsize(1, 1))
bins = np.arange(0, 1.01, 0.1)
for iarea, area in enumerate(params['areas']):
    g   = celldata[(celldata['roi_name'] == area) & celldata['rf_r2_F'].notna()]
    idx = np.digitize(g['rf_r2_F'], bins) - 1
    med = [g['rf_sigma_F'][idx == b].median() if np.sum(idx == b) >= 20 else np.nan for b in range(len(bins) - 1)]
    ax.plot(bins[:-1] + 0.05, med, color=clrs_areas[iarea], marker='o', markersize=2, label=area)
ax.axvline(r2_thr, color='grey', linestyle=':', linewidth=0.5)
ax.set_xlabel('RF fit $R^2$')
ax.set_ylabel('RF $\\sigma$ (deg), median')
ax.set_ylim(bottom=0)
ax.legend(frameon=False)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'rf_size_vs_r2' + tag)

# %%
