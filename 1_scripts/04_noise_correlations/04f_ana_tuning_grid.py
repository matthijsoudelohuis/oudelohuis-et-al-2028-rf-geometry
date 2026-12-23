# -*- coding: utf-8 -*-
"""
Analysis of 04e_run_tuning_grid: how the estimate of the preferred direction (argmax vs double von Mises, separately
for the rotation and for delta ori) and the tuned-neuron filter change the within-area surround CSI of co-tuned pairs
in GR (collinear - perpendicular, the 06e measure). Per configuration: mean, SEM and t (= mean / SEM) of the CSI
across sessions, per area (V1-V1, PM-PM) and calcium version, plus the co-tuned - orthogonal difference; figures of
all configurations, marginal main effects of each factor, and a ranking table (markdown report).
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
from rfgeometry.utils.plot_lib import *  # shared colors, styling, panel_figsize, my_savefig

RUNDIR  = pipeline_dir('04e_run_tuning_grid', 'store', create=False)
savedir = pipeline_dir('04f_ana_tuning_grid', 'out')

calciumversions = ['dF', 'deconv']
areapairs       = ['V1-V1', 'PM-PM']

#%% Load the per-session CSI of 04e
files = [os.path.join(RUNDIR, 'tuning_grid_GR_%s.csv' % cv) for cv in calciumversions]
missing = [f for f in files if not os.path.exists(f)]
if missing:
    raise FileNotFoundError('%s not found: run 1_scripts/04_noise_correlations/04e_run_tuning_grid.py' % missing)
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df['filter_name'] = np.where(df['filter'] == 'none', 'none', df['filter'] + ' top ' + (100 * df['keep']).round().astype(int).astype(str) + '%')
df['source']      = 'rot ' + df['rotation'] + ' | dori ' + df['delta_ori']
CFG = ['calciumversion', 'rotation', 'delta_ori', 'filter', 'keep', 'filter_name', 'source', 'areapair']

#%% Per configuration across sessions: co-tuned CSI and co-tuned - orthogonal
wide = df.pivot_table(index=CFG + ['session_id'], columns='group', values='csi').reset_index()
wide['diff'] = wide['co-tuned'] - wide['orthogonal']
npairs = df[df['group'] == 'co-tuned'].groupby(CFG)['n_surround_pairs'].mean().rename('n_pairs_ses')

def summarize(x):
    x = x.dropna()
    n = len(x)
    m, se = (x.mean(), x.std(ddof=1) / np.sqrt(n)) if n > 1 else (np.nan, np.nan)
    return pd.Series(dict(n_ses=n, mean=m, sem=se, t=m / se if se > 0 else np.nan,
                          p=stats.ttest_1samp(x, 0).pvalue if n > 1 else np.nan, frac_pos=(x > 0).mean()))

summ = {meas: wide.groupby(CFG)[meas].apply(summarize).unstack().join(npairs).reset_index()
        for meas in ['co-tuned', 'diff']}
for meas, s in summ.items():
    s.to_csv(os.path.join(savedir, 'tuning_grid_summary_%s.csv' % meas.replace('-', '')), index=False)

#%% Figure: t of the co-tuned CSI for every configuration (rows: filter, columns: preferred-direction sources)
filters_order = ['none'] + [f for f in df['filter_name'].unique() if f != 'none']
sources_order = ['rot argmax | dori argmax', 'rot argmax | dori vonmises', 'rot vonmises | dori argmax',
                 'rot vonmises | dori vonmises']
for meas in ['co-tuned', 'diff']:
    s = summ[meas]
    vmax = np.nanmax(np.abs(s['t']))
    fig, axes = plt.subplots(1, len(calciumversions) * len(areapairs),
                             figsize=panel_figsize(len(calciumversions) * len(areapairs), 3), sharey=True)
    for i, (cv, ap) in enumerate([(cv, ap) for cv in calciumversions for ap in areapairs]):
        ax  = axes[i]
        sub = s[(s['calciumversion'] == cv) & (s['areapair'] == ap)]
        T   = sub.pivot(index='filter_name', columns='source', values='t').reindex(index=filters_order, columns=sources_order)
        im  = ax.imshow(T.to_numpy(), cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
        for (r, c), v in np.ndenumerate(T.to_numpy()):
            if np.isfinite(v):
                ax.text(c, r, '%.1f' % v, ha='center', va='center', fontsize=4)
        ax.set_xticks(range(len(sources_order)), [x.replace(' | ', '\n') for x in sources_order], rotation=90)
        ax.set_yticks(range(len(filters_order)), filters_order)
        ax.set_title('%s %s' % (ap, cv))
    fig.tight_layout(rect=(0, 0, 0.92, 1))
    cax = fig.add_axes([0.94, 0.35, 0.012, 0.3])
    fig.colorbar(im, cax=cax, label='t across sessions (CSI %s)' % meas)
    my_savefig(fig, savedir, 'tuning_grid_t_%s' % meas.replace('-', ''))

#%% Marginal main effects: per session, average the co-tuned CSI over all other factors, then across sessions
def main_effect(meas, factor, cv, ap):
    sub = wide[(wide['calciumversion'] == cv) & (wide['areapair'] == ap)]
    per = sub.groupby(['session_id', factor])[meas].mean().unstack()
    return per

factors = {'rotation': ['argmax', 'vonmises'], 'delta_ori': ['argmax', 'vonmises'], 'filter': ['none'] + list(df['filter'].unique()[df['filter'].unique() != 'none'])}
for meas in ['co-tuned', 'diff']:
    fig, axes = plt.subplots(len(calciumversions) * len(areapairs), len(factors),
                             figsize=panel_figsize(len(factors), len(calciumversions) * len(areapairs)), sharey='row')
    for r, (cv, ap) in enumerate([(cv, ap) for cv in calciumversions for ap in areapairs]):
        for c, (factor, levels) in enumerate(factors.items()):
            ax  = axes[r, c]
            per = main_effect(meas, factor, cv, ap)[levels]
            ax.plot(range(len(levels)), per.T.to_numpy(), color='grey', alpha=0.4)
            m, se = per.mean(), per.std(ddof=1) / np.sqrt(per.notna().sum())
            ax.errorbar(range(len(levels)), m, se, color='k', marker='o', markersize=2)
            ax.axhline(0, color='k', linestyle=':')
            ax.set_xticks(range(len(levels)))
            ax.set_xticklabels(levels, rotation=45 if len(levels) > 2 else 0, ha='right' if len(levels) > 2 else 'center')
            if len(levels) == 2:
                p = stats.ttest_rel(per[levels[0]], per[levels[1]], nan_policy='omit').pvalue
                ax.set_title('%s %s: %s\np=%.3f (paired)' % (ap, cv, factor, p))
            else:
                ax.set_title('%s %s: %s' % (ap, cv, factor))
            if c == 0:
                ax.set_ylabel('CSI %s' % meas)
    sns.despine(fig=fig, top=True, right=True, offset=3)
    for ax in axes[:, -1]:                              # many filter levels: rotate (after despine, which resets them)
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    plt.tight_layout()
    my_savefig(fig, savedir, 'tuning_grid_main_effects_%s' % meas.replace('-', ''))

def df_to_md(t):
    """Markdown table of a DataFrame (index included), without the tabulate package."""
    t   = t.reset_index()
    fmt = lambda v: ('%.4g' % v) if isinstance(v, (float, np.floating)) else str(v)
    out = ['| ' + ' | '.join(map(str, t.columns)) + ' |', '|' + '---|' * len(t.columns)]
    out += ['| ' + ' | '.join(fmt(v) for v in row) + ' |' for row in t.itertuples(index=False)]
    return '\n'.join(out)

#%% Ranking table (markdown report): configurations ranked by the mean t of the co-tuned CSI over V1-V1 and PM-PM
lines = ['# Tuning grid: co-tuned surround CSI in GR (04e/04f)', '',
         'CSI = collinear - perpendicular mean noise correlation in the surround (%s deg), co-tuned pairs '
         '(delta ori %s), per session; t = mean / SEM across sessions. Positive = stronger along the preferred '
         'orientation.' % (params['deltarf_surround'], '0-22.5'), '']
for cv in calciumversions:
    s   = summ['co-tuned'][summ['co-tuned']['calciumversion'] == cv]
    tw  = s.pivot_table(index=['source', 'filter_name'], columns='areapair', values=['mean', 't', 'n_pairs_ses'])
    tw.columns = ['%s %s' % (a, b) for a, b in tw.columns]
    tw['t mean'] = tw[['t V1-V1', 't PM-PM']].mean(axis=1)
    tw  = tw.sort_values('t mean', ascending=False)
    lines += ['## %s: top and bottom 10 configurations' % cv, '',
              df_to_md(pd.concat([tw.head(10), tw.tail(10)])), '']
with open(os.path.join(savedir, 'report_tuning_grid.md'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines))
print('\n'.join(lines))

# %%
