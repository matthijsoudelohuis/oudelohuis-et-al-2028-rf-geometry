# -*- coding: utf-8 -*-
"""
Compares the sparse-noise RF estimation variants computed by 00e_run_rf_methods.py (signal F vs spks; ON/OFF
pooled vs separate maps, 'best' = best of pooled/on/off; current vs robust fit initialization):
- check: the recomputed current pipeline ('F_orig') reproduces RF_Fgauss.npy ('existing'),
- yield: fraction of neurons with an RF at a matched false-positive rate (r2 above the (1 - alpha) quantile of
  the shuffle null of the same variant and map), and at the current criterion r2 > params['r2_thr'] together with
  that criterion's false-positive rate,
- reliability: distance between RF centers fit on the two halves of the session,
- agreement of the RF centers with the existing ones.
Neurons are restricted to those in celldata (iscell, as in the datasets), split by area.
"""

#%% Imports
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rfgeometry.loaddata.get_data_folder import get_data_folder
from rfgeometry.utils.params import params
from rfgeometry.utils.plot_lib import *
from rfgeometry.paths import pipeline_dir

resultdir   = pipeline_dir('00e_run_rf_methods', 'store', create=False)
savedir     = pipeline_dir('00f_ana_rf_methods', 'out')

alpha       = 0.01          # false-positive rate for the null-matched threshold
r2_thr      = params['r2_thr']    # r2 criterion under test; set other values here to compare
areas       = ['V1', 'PM']

#%% Load the results
files = sorted(glob.glob(os.path.join(resultdir, 'rfmethods_*.pkl')))
if not files:
    raise FileNotFoundError('No results in %s: run 00e_run_rf_methods.py first (needs the raw data)' % resultdir)

res, null = [], []
for f in files:
    d = pd.read_pickle(f)
    res.append(d['results'])
    null.append(d['null'])
res     = pd.concat(res, ignore_index=True)
null    = pd.concat(null, ignore_index=True)
print('%d sessions: %s' % (res['session_id'].nunique(), ', '.join(res['session_id'].unique())))

#%% Area per neuron, from celldata of any protocol of the same session (only neurons kept in celldata)
def load_celldata(session_id):
    animal_id, sessiondate = session_id[:8], session_id[9:]
    for protocol in ['GR', 'GN', 'SP', 'IM', 'RF']:
        fn = os.path.join(get_data_folder(), protocol, animal_id, sessiondate, 'celldata.csv')
        if os.path.exists(fn):
            return pd.read_csv(fn, usecols=['cell_id', 'roi_name', 'xloc', 'yloc'])
    print('no celldata found for %s' % session_id)
    return pd.DataFrame(columns=['cell_id', 'roi_name', 'xloc', 'yloc'])

celldata    = pd.concat([load_celldata(s) for s in res['session_id'].unique()], ignore_index=True)
res         = res.merge(celldata, on='cell_id', how='inner')
res         = res[res['roi_name'].isin(areas)]
null        = null[null['iscell'] == 1]

res['vm']   = res['variant'] + '_' + res['map']
null['vm']  = null['variant'] + '_' + null['map']
vms         = [vm for vm in res['vm'].unique()]       # order: existing, F_orig, F_*, spks_*
print(res.groupby(['session_id', 'roi_name'])['cell_id'].nunique())

#%% Check: recomputed current pipeline vs RF_Fgauss.npy on disk
ex  = res[res['vm'] == 'existing_pooled'].set_index('cell_id')
fo  = res[res['vm'] == 'F_orig_pooled'].set_index('cell_id')
if len(ex) and len(fo):
    common  = ex.index.intersection(fo.index)
    d_r2    = (fo.loc[common, 'rf_r2'] - ex.loc[common, 'rf_r2']).abs()
    d_pos   = np.hypot(fo.loc[common, 'rf_az'] - ex.loc[common, 'rf_az'], fo.loc[common, 'rf_el'] - ex.loc[common, 'rf_el'])
    print('F_orig vs existing (%d neurons): median |dr2| = %.4f, median dpos = %.2f deg, %.1f%% with dpos > 1 deg'
          % (len(common), d_r2.median(), d_pos.median(), 100 * np.mean(d_pos > 1)))

#%% Thresholds per session and variant/map: null quantile, and false-positive rate of r2 > r2_thr
thr = (null.groupby(['session_id', 'vm'])['rf_r2']
           .agg(thr_null=lambda x: np.nanquantile(x, 1 - alpha),
                fpr_r2thr=lambda x: np.mean(np.nan_to_num(x.to_numpy(), nan=-np.inf) > r2_thr),
                n_null='size')
           .reset_index())
# 'existing' has no null of its own: it is the same pipeline as F_orig
thr = pd.concat([thr, thr[thr['vm'] == 'F_orig_pooled'].assign(vm='existing_pooled')], ignore_index=True)
res = res.merge(thr, on=['session_id', 'vm'], how='left')
res['sig_null'] = res['rf_r2'] > res['thr_null']
res['sig_r2']   = res['rf_r2'] > r2_thr
print(thr.pivot(index='vm', columns='session_id', values='thr_null').round(3))
print(thr.pivot(index='vm', columns='session_id', values='fpr_r2thr').round(3))

#%% Summary per session x area x variant/map
def summarize(g):
    sel = g[g['sig_null']]
    return pd.Series({'n':              len(g),
                      'frac_sig_null':  g['sig_null'].mean(),
                      'frac_sig_r2':    g['sig_r2'].mean(),
                      'fpr_r2thr':      g['fpr_r2thr'].iloc[0],
                      'thr_null':       g['thr_null'].iloc[0],
                      'split_dist_med': sel['split_dist'].median() if 'split_dist' in sel else np.nan,
                      'frac_split_lt10':(sel['split_dist'] < 10).mean() if 'split_dist' in sel and len(sel) else np.nan})

summary = res.groupby(['session_id', 'roi_name', 'vm']).apply(summarize).reset_index()
summary.to_csv(os.path.join(savedir, 'rf_methods_summary.csv'), index=False)
print(summary.groupby(['roi_name', 'vm'])[['frac_sig_null', 'frac_sig_r2', 'fpr_r2thr', 'split_dist_med']]
             .mean().round(3))

#%% Plot: yield, false-positive rate at r2_thr, split-half reliability per variant/map
clrs_areas  = get_clr_areas(areas)
metrics     = [('frac_sig_null', 'Frac. with RF\n(null, p<%.2f)' % alpha),
               ('frac_sig_r2',   'Frac. with RF\n(r$^2$ > %.2f)' % r2_thr),
               ('fpr_r2thr',     'False-pos. rate\nof r$^2$ > %.2f' % r2_thr),
               ('split_dist_med','Split-half RF dist.\n(deg, median)')]
x           = np.arange(len(vms))
fig, axes   = plt.subplots(1, len(metrics), figsize=panel_figsize(len(metrics), 1))
for ax, (metric, label) in zip(axes, metrics):
    for ia, area in enumerate(areas):
        s   = summary[summary['roi_name'] == area].pivot(index='session_id', columns='vm', values=metric)
        s   = s.reindex(columns=vms)
        xo  = x + (ia - 0.5) * 0.25
        ax.plot(np.tile(xo, (len(s), 1)).T, s.to_numpy().T, '.', color=clrs_areas[ia], ms=2, alpha=0.5)
        ax.errorbar(xo, s.mean(), yerr=s.sem(), fmt='o', color=clrs_areas[ia], ms=3, label=area)
    ax.set_xticks(x, vms, rotation=60, ha='right')
    ax.set_ylabel(label)
axes[0].legend(frameon=False)
plt.tight_layout()
my_savefig(fig, savedir, 'rf_methods_yield')

#%% Plot: r2 of each variant/map vs existing, per neuron, with the null-matched thresholds (all sessions)
plot_vms    = [vm for vm in vms if vm != 'existing_pooled']
exr2        = res[res['vm'] == 'existing_pooled'].set_index('cell_id')['rf_r2']
fig, axes   = plt.subplots(1, len(plot_vms), figsize=panel_figsize(len(plot_vms), 1), sharey=True)
for ax, vm in zip(np.atleast_1d(axes), plot_vms):
    r   = res[res['vm'] == vm].set_index('cell_id')
    c   = r.index.intersection(exr2.index)
    ax.scatter(r.loc[c, 'rf_r2'], exr2.loc[c], s=0.5, c='k', alpha=0.2, rasterized=True)
    ax.axhline(r2_thr, color='grey', ls='--', lw=0.5)
    for t in r['thr_null'].unique():
        ax.axvline(t, color='grey', ls=':', lw=0.5)
    ax.set_xlabel('r$^2$ %s' % vm)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
np.atleast_1d(axes)[0].set_ylabel('r$^2$ existing (F)')
plt.tight_layout()
my_savefig(fig, savedir, 'rf_methods_r2_vs_existing')

#%% Plot: r2 distribution vs shuffle null, per variant/map (all sessions)
bins        = np.linspace(-0.1, 1, 45)
fig, axes   = plt.subplots(1, len(plot_vms), figsize=panel_figsize(len(plot_vms), 1), sharey=True)
for ax, vm in zip(np.atleast_1d(axes), plot_vms):
    ax.hist(res.loc[res['vm'] == vm, 'rf_r2'].dropna(), bins=bins, density=True, histtype='step', color='k',
            label='data')
    ax.hist(null.loc[null['vm'] == vm, 'rf_r2'].dropna(), bins=bins, density=True, histtype='step',
            color='grey', label='shuffle')
    ax.set_yscale('log')
    ax.set_xlabel('r$^2$')
    ax.set_title(vm)
np.atleast_1d(axes)[0].legend(frameon=False)
np.atleast_1d(axes)[0].set_ylabel('Density')
plt.tight_layout()
my_savefig(fig, savedir, 'rf_methods_r2_null')

#%% Agreement of RF centers with the existing ones, for neurons with an RF in both (null-matched)
ex      = res[res['vm'] == 'existing_pooled'].set_index('cell_id')
rows    = []
for vm in plot_vms:
    r   = res[res['vm'] == vm].set_index('cell_id')
    c   = r.index[r['sig_null']].intersection(ex.index[ex['sig_null']])
    d   = np.hypot(r.loc[c, 'rf_az'] - ex.loc[c, 'rf_az'], r.loc[c, 'rf_el'] - ex.loc[c, 'rf_el'])
    for (ses, area), dd in d.groupby([r.loc[c, 'session_id'], r.loc[c, 'roi_name']]):
        rows.append({'vm': vm, 'session_id': ses, 'roi_name': area, 'n_both': len(dd), 'dist_med': dd.median()})
agree = pd.DataFrame(rows)
agree.to_csv(os.path.join(savedir, 'rf_methods_agreement_existing.csv'), index=False)
print(agree.groupby(['roi_name', 'vm'])[['n_both', 'dist_med']].mean().round(2))

#%% Which map wins in the 'best' variants (fraction of neurons with an RF, null-matched)
best = res[(res['map'] == 'best') & res['sig_null']]
print(best.groupby(['variant', 'roi_name'])['best_map'].value_counts(normalize=True).round(2))

# %%

#%% Retinotopic maps in the imaging plane (as plot_rf_plane): RF azimuth and elevation per neuron at its location in
# the field of view, for the RFs on disk ('existing') vs each variant/map. Neurons with an RF at the null-matched
# threshold (sig_null; 'existing' uses the F_orig null). One figure per session: rows variant/map, columns V1/PM x az/el.
rfvars  = [('rf_az', (-135, 135)), ('rf_el', (-16.7, 50.2))]
for ses in res['session_id'].unique():
    fig, axes = plt.subplots(len(vms), 2 * len(areas), figsize=panel_figsize(2 * len(areas), len(vms)))
    for i, vm in enumerate(vms):
        r = res[(res['session_id'] == ses) & (res['vm'] == vm) & res['sig_null']]
        for j, area in enumerate(areas):
            ra = r[r['roi_name'] == area]
            for k, (var, lim) in enumerate(rfvars):
                ax = axes[i, 2 * j + k]
                sc = ax.scatter(ra['yloc'], ra['xloc'], c=ra[var], cmap='gist_rainbow', vmin=lim[0], vmax=lim[1],
                                s=2, edgecolor='none')
                ax.set_xlim([0, 512])
                ax.set_ylim([512, 0])
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_facecolor('black')
                ax.set_title('%s %s %s (n=%d)' % (vm, area, var[3:], len(ra)), fontsize=5)
                if i == 0:
                    fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.05)
    fig.suptitle(ses)
    fig.tight_layout()
    my_savefig(fig, os.path.join(savedir, 'rf_planes'), 'rf_plane_variants_%s' % ses)
