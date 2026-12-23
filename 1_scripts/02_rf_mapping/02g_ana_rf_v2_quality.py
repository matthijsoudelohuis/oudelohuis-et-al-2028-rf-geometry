# -*- coding: utf-8 -*-
"""
Analysis of 02f_run_rf_v2_quality: do the v2 RFs improve the results, and which RF quality metric and threshold to
use? Per neuron selection (RF version x quality metric x threshold), across GR sessions (mean +- SEM, t = mean/SEM):
local RF jitter (to the own neuropil RF and to the neighbours' median RF; lower = better), the decay of noise
correlations with delta RF (near - far; V1-V1, PM-PM, V1-PM; higher = better) and the co-tuned surround CSI within
area (06e: collinear - perpendicular for delta ori <= 22.5; more negative = the established effect). Paired tests
against the current default (v1 r2 > 0.1). Ranked selections (top fraction per session and area by a metric) compare
metrics at equal numbers of neurons.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from rfgeometry.utils.plot_lib import *
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir = pipeline_dir('02g_ana_rf_v2_quality', 'out')

fn = os.path.join(pipeline_dir('02f_run_rf_v2_quality', 'store'), 'rf_v2_quality.csv')
if not os.path.exists(fn):
    raise FileNotFoundError('%s not found: run 02f_run_rf_v2_quality.py first' % fn)
results = pd.read_csv(fn)
BASE    = 'v1 r2>0.1'       # current default selection

#%% Summary table: per selection, measure and pair type, mean +- SEM across sessions, t, and paired test vs BASE
def summarize(results):
    rows = []
    wide = results.pivot_table(index=['measure', 'pairs', 'session_id'], columns='selection', values='value')
    for (measure, pairs), d in wide.groupby(level=[0, 1]):
        for sel in d.columns:
            x   = d[sel].to_numpy(float)
            b   = d[BASE].to_numpy(float) if BASE in d else np.full_like(x, np.nan)
            ok  = np.isfinite(x)
            okp = ok & np.isfinite(b)
            rows.append(dict(measure=measure, pairs=pairs, selection=sel, n=ok.sum(), mean=np.nanmean(x),
                             sem=stats.sem(x[ok]) if ok.sum() > 1 else np.nan,
                             t=np.nanmean(x) / stats.sem(x[ok]) if ok.sum() > 1 else np.nan,
                             diff_vs_base=np.mean(x[okp] - b[okp]) if okp.sum() else np.nan,
                             p_vs_base=stats.ttest_rel(x[okp], b[okp]).pvalue if okp.sum() > 1 and sel != BASE else np.nan))
    return pd.DataFrame(rows)

summary = summarize(results)
summary.to_csv(os.path.join(savedir, 'summary_rf_v2_quality.csv'), index=False)

def show(measure, pairs, sort_by='t', ascending=False):
    d = summary[(summary.measure == measure) & (summary.pairs == pairs)].sort_values(sort_by, ascending=ascending)
    print('\n== %s, %s' % (measure, pairs))
    print(d[['selection', 'n', 'mean', 'sem', 't', 'diff_vs_base', 'p_vs_base']].round(4).to_string(index=False))

for area in params['areas']:
    show('nneurons', area, sort_by='mean')
    show('jitter_local', area, sort_by='mean', ascending=True)
    show('jitter_neuropil', area, sort_by='mean', ascending=True)
for ap in ['V1-V1', 'PM-PM', 'V1-PM']:
    show('near_minus_far', ap)
for ap in ['V1-V1', 'PM-PM']:
    show('csi_cotuned', ap, ascending=True)

#%% Ranked selections: each measure vs fraction of neurons kept, one line per quality metric
ranked_metrics  = ['r2_v1', 'r2_v2', 'r2z_v2', 'split_v2']
clrs_metrics    = dict(zip(ranked_metrics, sns.color_palette('colorblind', len(ranked_metrics))))
panels = [('jitter_local', 'V1', 'mean', 'Local RF jitter V1 (deg)'),
          ('jitter_local', 'PM', 'mean', 'Local RF jitter PM (deg)'),
          ('near_minus_far', 'V1-V1', 't', 'Near - far V1-V1 (t)'),
          ('near_minus_far', 'PM-PM', 't', 'Near - far PM-PM (t)'),
          ('near_minus_far', 'V1-PM', 't', 'Near - far V1-PM (t)'),
          ('csi_cotuned', 'V1-V1', 't', 'Co-tuned CSI V1-V1 (t)'),
          ('csi_cotuned', 'PM-PM', 't', 'Co-tuned CSI PM-PM (t)')]
fig, axes = plt.subplots(1, len(panels), figsize=panel_figsize(len(panels), 1))
for ax, (measure, pairs, col, ylabel) in zip(axes, panels):
    for m in ranked_metrics:
        d = summary[(summary.measure == measure) & (summary.pairs == pairs) &
                    summary.selection.str.match(r'top \d+%% %s$' % m)].copy()
        d['frac'] = d.selection.str.extract(r'top (\d+)%')[0].astype(float)
        d = d.sort_values('frac')
        ax.plot(d['frac'], d[col], marker='o', ms=2, color=clrs_metrics[m], label=m)
    b = summary[(summary.measure == measure) & (summary.pairs == pairs) & (summary.selection == BASE)][col]
    if len(b):
        ax.axhline(b.iloc[0], linestyle='--', color='k', label=BASE)
    ax.set_xlabel('Top % neurons kept')
    ax.set_ylabel(ylabel)
axes[0].legend(frameon=False, fontsize=5)
plt.tight_layout()
sns.despine(fig=fig, top=True, right=True, offset=3)
my_savefig(fig, savedir, 'RF_quality_ranked_metrics')

#%% Absolute selections: effect (t across sessions) vs number of neurons per session, one point per selection
abs_sel = [s for s in summary.selection.unique() if not s.startswith('top ')]
nn      = results[(results.measure == 'nneurons')].groupby(['selection', 'session_id'])['value'].sum().groupby('selection').mean()
fig, axes = plt.subplots(1, len(panels), figsize=panel_figsize(len(panels), 1))
for ax, (measure, pairs, col, ylabel) in zip(axes, panels):
    d = summary[(summary.measure == measure) & (summary.pairs == pairs) & summary.selection.isin(abs_sel)]
    for _, row in d.iterrows():
        clr = 'k' if row.selection == BASE else ('tab:blue' if row.selection.startswith('v2') else 'grey')
        ax.scatter(nn[row.selection], row[col], s=6, color=clr)
        ax.text(nn[row.selection], row[col], row.selection, fontsize=4, color=clr)
    ax.set_xlabel('Neurons per session')
    ax.set_ylabel(ylabel)
plt.tight_layout()
sns.despine(fig=fig, top=True, right=True, offset=3)
my_savefig(fig, savedir, 'RF_quality_absolute_selections')

#%% Decay of noise correlations with |delta RF|: v1 vs v2 (curves from the last cell of 02f)
fn = os.path.join(pipeline_dir('02f_run_rf_v2_quality', 'store'), 'decay_curves.npz')
if not os.path.exists(fn):
    raise FileNotFoundError('%s not found: run the decay-curve cell of 02f_run_rf_v2_quality.py' % fn)
dc          = np.load(fn)
cur_sel     = list(dc['selections'])
cur_ap      = list(dc['areapairs'])
cur_x       = dc['bincenters']
cur_mean    = np.where(dc['count'] >= params['min_counts'], dc['mean'], np.nan)   # (selections, sessions, bins, areapairs)
xmax        = 60
xsel        = cur_x <= xmax

def plot_curves(ax, sels, clrs, iap, subtract_far=False):
    for sel, clr in zip(sels, clrs):
        y = cur_mean[cur_sel.index(sel), :, :, iap]
        if subtract_far:   # per session, relative to the far range (params['deltarf_surround'])
            far = np.nanmean(y[:, (cur_x >= params['deltarf_surround'][0]) & (cur_x <= params['deltarf_surround'][1])], axis=1)
            y   = y - far[:, None]
        n   = np.sum(np.isfinite(y), axis=0)
        m   = np.nanmean(y, axis=0)
        se  = np.nanstd(y, axis=0) / np.sqrt(np.maximum(n, 1))
        ok  = xsel & (n >= 3)
        ax.plot(cur_x[ok], m[ok], color=clr, label=sel)
        ax.fill_between(cur_x[ok], (m - se)[ok], (m + se)[ok], color=clr, alpha=0.25, linewidth=0)

groups = [('Default threshold', ['v1 r2>0.1', 'v2 r2>0.1'], ['grey', 'tab:blue']),
          ('Stricter v2',       ['v1 r2>0.1', 'v2 r2>0.2', 'v2 sig'], ['grey', 'tab:purple', 'tab:orange']),
          ('Equal N (top 60%)', ['top 60% r2_v1', 'top 60% r2_v2'], ['grey', 'tab:blue'])]
for subtract_far, tag in [(False, ''), (True, '_minusfar')]:
    fig, axes = plt.subplots(len(groups), len(cur_ap), figsize=panel_figsize(len(cur_ap), len(groups)), sharex=True)
    for ig, (title, sels, clrs) in enumerate(groups):
        for iap, ap in enumerate(cur_ap):
            ax = axes[ig, iap]
            plot_curves(ax, sels, clrs, iap, subtract_far)
            ax.axhline(0, color='k', linestyle=':', linewidth=0.5) if subtract_far else None
            ax.set_title('%s\n%s' % (ap, title))
            if iap == 0:
                ax.set_ylabel('Noise corr.' + (' - far' if subtract_far else ''))
                ax.legend(frameon=False, fontsize=5)
            if ig == len(groups) - 1:
                ax.set_xlabel('|ΔRF| (deg)')
    sns.despine(fig=fig, top=True, right=True, offset=3)
    fig.tight_layout()
    my_savefig(fig, savedir, 'RF_v1_v2_decay_curves%s' % tag)

#%% Paired difference v2 - v1 per session (r2 > 0.1 and equal N), relative to the far range
fig, axes = plt.subplots(1, len(cur_ap), figsize=panel_figsize(len(cur_ap), 1), sharex=True)
for iap, ap in enumerate(cur_ap):
    ax = axes[iap]
    for (s1, s2), clr in zip([('v1 r2>0.1', 'v2 r2>0.1'), ('top 60% r2_v1', 'top 60% r2_v2')], ['tab:blue', 'tab:orange']):
        ys  = []
        for s in (s1, s2):
            y   = cur_mean[cur_sel.index(s), :, :, iap]
            far = np.nanmean(y[:, (cur_x >= params['deltarf_surround'][0]) & (cur_x <= params['deltarf_surround'][1])], axis=1)
            ys.append(y - far[:, None])
        d   = ys[1] - ys[0]
        n   = np.sum(np.isfinite(d), axis=0)
        m   = np.nanmean(d, axis=0)
        se  = np.nanstd(d, axis=0) / np.sqrt(np.maximum(n, 1))
        ok  = xsel & (n >= 3)
        ax.plot(cur_x[ok], m[ok], color=clr, label='%s - %s' % (s2, s1))
        ax.fill_between(cur_x[ok], (m - se)[ok], (m + se)[ok], color=clr, alpha=0.25, linewidth=0)
    ax.axhline(0, color='k', linestyle=':', linewidth=0.5)
    ax.set_title(ap)
    ax.set_xlabel('|ΔRF| (deg)')
    if iap == 0:
        ax.set_ylabel('Δ (noise corr. - far)\nv2 - v1')
        ax.legend(frameon=False, fontsize=5)
sns.despine(fig=fig, top=True, right=True, offset=3)
fig.tight_layout()
my_savefig(fig, savedir, 'RF_v1_v2_decay_difference')
