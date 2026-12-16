# -*- coding: utf-8 -*-
"""
Orientation tuning of V1 and PM neurons in GR and GN sessions, from the tuning metrics computed in 01a: preferred
orientation per area and label, distributions of OSI, gOSI, DSI and tuning variance per area, layer and label,
fraction of tuned neurons, and the preferred speed in GN. Statistics are per session (mean +- SEM across
sessions); labeled vs unlabeled is a paired test across sessions.
"""

#%% ###################################################
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wilcoxon

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.utils.plot_lib import *  # colors, panel_figsize, my_savefig, format_pval
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir = pipeline_dir('03a_tuning_overview', 'out')

calciumversion  = params['calciumversion']
tuned_var_thr   = 0.025     # tuning variance above which a neuron counts as tuned (as in the pipeline grid)
arealayers      = ['V1L2/3', 'PML2/3', 'PML5']
labels          = ['unl', 'lab']

#%% Load GR and GN datasets (tuning metrics computed in 01a):
celldata = {}
for protocol in ['GR', 'GN']:
    sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (protocol, calciumversion))
    celldata[protocol]  = pd.concat([ses.celldata for ses in sessions]).reset_index(drop=True)
    print('%s: %d sessions, %d neurons' % (protocol, nSessions, len(celldata[protocol])))

#%% Preferred orientation per area and label:
for protocol in ['GR', 'GN']:
    cd      = celldata[protocol]
    step    = 22.5 if protocol == 'GR' else np.min(np.diff(np.unique(cd['pref_ori'])))
    edges   = np.arange(0, 360 + step, step) - step / 2
    fig, axes = plt.subplots(1, 2, figsize=panel_figsize(2, 1), sharex=True, sharey=True)
    for iarea, area in enumerate(['V1', 'PM']):
        ax = axes[iarea]
        for lab in labels:
            idx = (cd['roi_name'] == area) & (cd['labeled'] == lab)
            ax.hist(cd.loc[idx, 'pref_ori'], bins=edges, histtype='step', density=True,
                    color=get_clr_area_labeled([area + lab]), label='%s (n=%d)' % (lab, idx.sum()))
        ax.set_xticks(np.arange(0, 360, 90))
        ax.set_xlabel('Pref. ori (deg)')
        ax.set_title(area)
        ax.legend(frameon=False, loc='upper right')
    axes[0].set_ylabel('Density')
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout()
    my_savefig(fig, savedir, 'PreferredOri_area_label_%s' % protocol)

#%% Per-session means of the tuning metrics per area-layer and label:
def session_means(cd, metric):
    """Mean of metric per session x arealayer x label (NaN when fewer than 5 neurons)."""
    df = cd.groupby(['session_id', 'arealayer', 'labeled'])[metric].agg(['mean', 'count']).reset_index()
    df.loc[df['count'] < 5, 'mean'] = np.nan
    return df

GRmetrics = ['OSI', 'gOSI', 'DSI', 'tuning_var']
for protocol, metrics in [('GR', GRmetrics), ('GN', ['tuning_var'])]:
    cd = celldata[protocol]
    cd['tuned'] = (cd['tuning_var'] > tuned_var_thr).astype(float)
    metrics = metrics + ['tuned']
    fig, axes = plt.subplots(1, len(metrics), figsize=panel_figsize(len(metrics), 1))
    rows = []
    for imetric, metric in enumerate(metrics):
        ax  = axes[imetric]
        df  = session_means(cd, metric)
        for ial, al in enumerate(arealayers):
            for ilab, lab in enumerate(labels):
                vals = df.loc[(df['arealayer'] == al) & (df['labeled'] == lab), 'mean'].to_numpy()
                vals = vals[~np.isnan(vals)]
                x    = ial + (ilab - 0.5) * 0.35
                clr  = get_clr_area_labeled([al[:2] + lab])
                ax.scatter(np.full(len(vals), x), vals, s=3, color=clr, alpha=0.5)
                if len(vals):
                    ax.errorbar(x, np.mean(vals), np.std(vals) / np.sqrt(len(vals)), color=clr, marker='o',
                                markersize=3, capsize=0)
                rows.append(dict(protocol=protocol, metric=metric, arealayer=al, labeled=lab, nses=len(vals),
                                 mean=np.mean(vals) if len(vals) else np.nan,
                                 sem=np.std(vals) / np.sqrt(len(vals)) if len(vals) else np.nan))
            # labeled vs unlabeled, paired across sessions:
            piv = df[df['arealayer'] == al].pivot(index='session_id', columns='labeled', values='mean').dropna()
            if len(piv) >= 5 and set(labels) <= set(piv.columns):
                p = wilcoxon(piv['unl'], piv['lab'])[1]
                ax.text(ial, 1.0, format_pval(p), ha='center', va='bottom', fontsize=5,
                        transform=ax.get_xaxis_transform())     # lab vs unl, top of the axes
        ax.set_xticks(range(len(arealayers)), arealayers, rotation=45)
        ax.set_title('Frac. tuned' if metric == 'tuned' else metric, pad=10)
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout()
    my_savefig(fig, savedir, 'TuningMetrics_arealayer_label_%s' % protocol)
    pd.DataFrame(rows).to_csv('%s/tuning_metrics_%s.csv' % (savedir, protocol), index=False)

#%% Cumulative distributions of tuning metrics per area-layer (all neurons):
cd      = celldata['GR']
clrs    = {'V1L2/3': get_clr_areas(['V1']), 'PML2/3': get_clr_areas(['PM']), 'PML5': get_clr_areas(['PM'])}
lss     = {'V1L2/3': '-', 'PML2/3': '-', 'PML5': '--'}
fig, axes = plt.subplots(1, len(GRmetrics), figsize=panel_figsize(len(GRmetrics), 1))
for imetric, metric in enumerate(GRmetrics):
    ax = axes[imetric]
    for al in arealayers:
        vals = np.sort(cd.loc[cd['arealayer'] == al, metric].dropna().to_numpy())
        ax.plot(vals, np.arange(1, len(vals) + 1) / len(vals), color=clrs[al], ls=lss[al], label=al)
    ax.set_xlabel(metric)
    ax.set_xlim(np.nanpercentile(cd[metric], [0, 99]))
axes[0].set_ylabel('Cum. fraction')
axes[-1].legend(frameon=False, loc='lower right')
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'TuningMetrics_cumdist_GR')

#%% Tuning vs cortical depth:
fig, axes = plt.subplots(1, 2, figsize=panel_figsize(2, 1), sharey=True)
for iarea, area in enumerate(['V1', 'PM']):
    ax      = axes[iarea]
    sub     = cd[cd['roi_name'] == area]
    edges   = np.arange(0, 600, 50)
    centers = edges[:-1] + 25
    means   = np.full((sub['session_id'].nunique(), len(centers)), np.nan)
    for ises, (sid, ses_cd) in enumerate(sub.groupby('session_id')):
        bins = np.digitize(ses_cd['depth'], edges) - 1
        for ib in range(len(centers)):
            if np.sum(bins == ib) >= 5:
                means[ises, ib] = ses_cd['tuning_var'].to_numpy()[bins == ib].mean()
    shaded_error(centers, means, error='sem', ax=ax, color=get_clr_areas([area]))
    ax.axvline(params['layer_splitdepth'], color='k', ls=':')
    ax.set_xlabel('Depth (um)')
    ax.set_title(area)
axes[0].set_ylabel('Tuning variance')
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'TuningVar_depth_GR')

#%% GN: preferred speed per area:
cd      = celldata['GN']
speeds  = np.unique(cd['pref_speed'].dropna())
fig, ax = plt.subplots(figsize=panel_figsize())
for iarea, area in enumerate(['V1', 'PM']):
    frac = [np.mean(cd.loc[cd['roi_name'] == area, 'pref_speed'] == s) for s in speeds]
    ax.bar(np.arange(len(speeds)) + (iarea - 0.5) * 0.35, frac, width=0.35, color=get_clr_areas([area]), label=area)
ax.set_xticks(range(len(speeds)), ['%g' % s for s in speeds])
ax.set_xlabel('Pref. speed')
ax.set_ylabel('Fraction of neurons')
ax.legend(frameon=False)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'PreferredSpeed_area_GN')

# %%
