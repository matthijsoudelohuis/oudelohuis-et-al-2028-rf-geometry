# -*- coding: utf-8 -*-
"""
Which single-cell properties have an overall influence on pairwise correlations? For every neuron in GR and GN
sessions the mean noise correlation (and mean absolute trace correlation) with the other neurons of its own area is
related to its properties (skew, depth, tuning, noise level, event rate, fluorescence, red-channel signal, RF fit,
response size). Per session and area: Spearman correlation of each property with the mean correlation, and a
multiple regression on all z-scored properties (partial effects); summarized as mean +- SEM across sessions. Also
2D maps of pairwise correlation vs the property of both neurons, the correlations among the properties, and the
distribution of noise correlations per session. Merges the old 03c_GR_noisecorr_cellprops and
03d_GR_tracecorr_cellprops (their remaining legacy cells are in deprecated/03c_GR_noisecorr_legacy.py).
"""

#%% ###################################################
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, skew, ttest_1samp, binned_statistic_2d

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.utils.plot_lib import *  # colors, panel_figsize, my_savefig, format_pval
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir = pipeline_dir('04b_corr_cellprops', 'out')

calciumversion  = params['calciumversion']
areas           = ['V1', 'PM']
min_cells       = 20        # minimum neurons per session and area for the per-session statistics

props = ['skew', 'depth', 'tuning_var', 'noise_level', 'event_rate', 'meanF', 'meanF_chan2', 'chan2_prob',
         'frac_red_in_ROI', 'npix', 'rf_r2_F', 'mean_resp', 'skew_resp']

#%% Load GR and GN datasets and the stored noise and trace correlations (01b):
sessions = []
for protocol in ['GR', 'GN']:
    ses_prot, _ = load_dataset('dataset_%s_%s_2_all' % (protocol, calciumversion))
    sessions   += load_pairwise(ses_prot, protocol=protocol, corr_fields=['noise_corr', 'trace_corr'], pair_fields=[])
nSessions = len(sessions)

#%% Per-neuron mean correlation with the other neurons of the same area, and response properties:
for ses in sessions:
    area = ses.celldata['roi_name'].to_numpy()
    for field, absolute in [('noise_corr', False), ('trace_corr', True)]:
        C = np.abs(getattr(ses, field)) if absolute else getattr(ses, field).copy()
        np.fill_diagonal(C, np.nan)
        same = area[:, None] == area[None, :]
        ses.celldata[field + '_avg'] = np.nanmean(np.where(same, C, np.nan), axis=1)
    ses.celldata['mean_resp']   = np.nanmean(ses.respmat, axis=1)
    ses.celldata['skew_resp']   = skew(ses.respmat, axis=1)
    ses.celldata['protocol']    = ses.sessiondata['protocol'][0]
celldata = pd.concat([ses.celldata for ses in sessions]).reset_index(drop=True)

#%% Per session and area: Spearman correlation and partial regression weight of each property:
rows = []
for ses in sessions:
    for area in areas:
        cd = ses.celldata[ses.celldata['roi_name'] == area]
        for target in ['noise_corr_avg', 'trace_corr_avg']:
            ok = cd[props + [target]].dropna(axis=1, how='all').dropna()
            if len(ok) < min_cells:
                continue
            avail = [p for p in props if p in ok and ok[p].std() > 0]
            X = (ok[avail] - ok[avail].mean()) / ok[avail].std()
            y = (ok[target] - ok[target].mean()) / ok[target].std()
            beta = np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), y, rcond=None)[0][1:]
            for ip, p in enumerate(avail):
                rows.append(dict(session_id=ses.session_id, protocol=ses.celldata['protocol'].iloc[0], area=area,
                                 target=target, prop=p, rho=spearmanr(ok[p], ok[target])[0], beta=beta[ip],
                                 n=len(ok)))
df = pd.DataFrame(rows)

summary = (df.groupby(['target', 'area', 'prop'])
             .agg(nses=('rho', 'size'), rho_mean=('rho', 'mean'), rho_sem=('rho', 'sem'),
                  beta_mean=('beta', 'mean'), beta_sem=('beta', 'sem'))
             .reset_index())
summary['p_rho']  = [ttest_1samp(df.loc[(df['target'] == r.target) & (df['area'] == r.area) & (df['prop'] == r.prop), 'rho'], 0)[1]
                     for r in summary.itertuples()]
summary['p_beta'] = [ttest_1samp(df.loc[(df['target'] == r.target) & (df['area'] == r.area) & (df['prop'] == r.prop), 'beta'], 0)[1]
                     for r in summary.itertuples()]
summary.to_csv('%s/cellprops_summary.csv' % savedir, index=False)
print(summary[summary['target'] == 'noise_corr_avg'].sort_values(['area', 'p_beta']).to_string(index=False))

#%% Summary figure: per property, Spearman rho and partial beta (mean +- SEM across sessions), per area:
for target, label in [('noise_corr_avg', 'mean noise corr.'), ('trace_corr_avg', 'mean |trace corr.|')]:
    fig, axes = plt.subplots(1, 2, figsize=panel_figsize(2, 2), sharey=True)
    for imeas, (meas, measlabel) in enumerate([('rho', 'Spearman rho'), ('beta', 'Partial beta (z)')]):
        ax = axes[imeas]
        for iarea, area in enumerate(areas):
            s = summary[(summary['target'] == target) & (summary['area'] == area)].set_index('prop').reindex(props)
            y = np.arange(len(props)) + (iarea - 0.5) * 0.3
            ax.errorbar(s[meas + '_mean'], y, xerr=s[meas + '_sem'], fmt='o', markersize=2.5, capsize=0,
                        color=get_clr_areas([area]), label=area)
            for yy, p in zip(y, s['p_' + meas]):
                if p < 0.05:
                    ax.text(1.02, yy, get_sig_asterisks(p), transform=ax.get_yaxis_transform(),
                            va='center', fontsize=5, color=get_clr_areas([area]))
        ax.axvline(0, color='k', ls=':')
        ax.set_yticks(range(len(props)), props)
        ax.invert_yaxis()
        ax.set_xlabel(measlabel)
    axes[1].legend(frameon=False, loc='lower right')
    fig.suptitle('Cell properties vs %s (GR+GN, %d sessions)' % (label, nSessions))
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout()
    my_savefig(fig, savedir, 'CellProps_vs_%s' % target)

#%% Scatter per property: mean noise correlation of each neuron vs the property (all sessions, per area):
def plot_corr_var(celldata, prop, target='noise_corr_avg'):
    fig, axes = plt.subplots(1, 2, figsize=panel_figsize(2, 1), sharey=True)
    for iarea, area in enumerate(areas):
        ax = axes[iarea]
        cd = celldata[celldata['roi_name'] == area]
        ax.scatter(cd[prop], cd[target], s=1, marker='.', alpha=0.2, color=get_clr_areas([area]), rasterized=True)
        ax.set_xlim(np.nanpercentile(cd[prop], [0.5, 99.5]))
        ax.set_ylim(np.nanpercentile(celldata[target], [0.5, 99.5]))
        ax.set_xlabel(prop)
        ax.set_title(area)
    axes[0].set_ylabel(target)
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout()
    my_savefig(fig, savedir + '/Scatter', '%s_vs_%s' % (target, prop), formats=['png'])
    plt.close(fig)

for prop in props:
    plot_corr_var(celldata, prop)

#%% 2D map: mean pairwise correlation as a function of the property of both neurons (within area, mean over sessions):
def plot_corr_var_2d(sessions, prop, field='noise_corr', nbins=8):
    edges = np.nanpercentile(celldata[prop], np.linspace(2, 98, nbins + 1))
    cdata = np.full((len(sessions), nbins, nbins), np.nan)
    for ises, ses in enumerate(sessions):
        x       = ses.celldata[prop].to_numpy()
        area    = ses.celldata['roi_name'].to_numpy()
        C       = getattr(ses, field).copy()
        np.fill_diagonal(C, np.nan)
        ok      = (area[:, None] == area[None, :]) & ~np.isnan(C) & ~np.isnan(x)[:, None] & ~np.isnan(x)[None, :]
        xx, yy  = np.meshgrid(x, x, indexing='ij')
        cdata[ises] = binned_statistic_2d(xx[ok], yy[ok], C[ok], bins=edges, statistic='mean')[0]
    data = np.nanmean(cdata, axis=0)
    fig, ax = plt.subplots(figsize=panel_figsize())
    im = ax.imshow(data, origin='lower', extent=[0, nbins, 0, nbins], cmap='magma',
                   vmin=np.nanpercentile(data, 2), vmax=np.nanpercentile(data, 98))
    ticks = np.arange(0, nbins + 1, 2)
    ax.set_xticks(ticks, ['%.2g' % e for e in edges[ticks]], rotation=45)
    ax.set_yticks(ticks, ['%.2g' % e for e in edges[ticks]])
    ax.set_xlabel(prop + ' (neuron 1)')
    ax.set_ylabel(prop + ' (neuron 2)')
    fig.colorbar(im, ax=ax, shrink=0.5, label='Mean %s' % field)
    plt.tight_layout()
    my_savefig(fig, savedir + '/Pairwise2D', '2D_%s_vs_%s' % (field, prop), formats=['png'])
    plt.close(fig)

for prop in ['skew', 'depth', 'tuning_var', 'noise_level', 'event_rate', 'meanF', 'meanF_chan2', 'rf_r2_F']:
    plot_corr_var_2d(sessions, prop, 'noise_corr')

#%% Correlations among the cell properties (all neurons):
fig, ax = plt.subplots(figsize=panel_figsize(2, 2))
cmat = celldata[props + ['noise_corr_avg', 'trace_corr_avg']].corr(method='spearman')
sns.heatmap(cmat, vmin=-1, vmax=1, cmap='bwr', ax=ax, square=True, cbar_kws={'shrink': 0.5, 'label': 'Spearman rho'})
plt.tight_layout()
my_savefig(fig, savedir, 'CellProps_intercorrelation')

#%% Distribution of noise correlations per session:
fig, ax = plt.subplots(figsize=panel_figsize())
for ses in sessions:
    C = ses.noise_corr[np.triu_indices(len(ses.celldata), k=1)]
    sns.kdeplot(C[~np.isnan(C)], ax=ax, linewidth=0.5)
ax.set_xlim([-0.15, 0.4])
ax.set_xlabel('Noise correlation')
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'NoiseCorr_distribution_allSessions')

#%% Example signal and noise correlation matrix (first GR session):
ses = sessions[0]
fig, axes = plt.subplots(1, 2, figsize=panel_figsize(2, 1))
for ax, field, q in [(axes[0], 'trace_corr', 95), (axes[1], 'noise_corr', 95)]:
    C = getattr(ses, field)
    lim = np.nanpercentile(np.abs(C), q)
    ax.imshow(C, cmap='coolwarm', vmin=-lim, vmax=lim)
    ax.set_title('%s\n%s' % (field, ses.session_id))
    ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout()
my_savefig(fig, savedir, 'CorrMat_example_%s' % ses.session_id)

# %%
