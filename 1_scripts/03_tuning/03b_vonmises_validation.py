# -*- coding: utf-8 -*-
"""
Validation of the double von Mises fit of direction tuning made in 01a (GR, vm_* columns): example tuning curves of
GR neurons across the range of fit quality and direction selectivity with the fitted curve, the fit vs argmax
preferred direction, the amplitude-based DSI vs the classic DSI, cross-validated r2 vs gOSI, and the bootstrap
uncertainty of the preferred orientation and direction (the orientation SD must not grow for neurons without
direction selectivity, whose preferred direction flips by 180 deg between bootstraps).
"""

#%% ###################################################
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.utils.tuning import double_vonmises
from rfgeometry.utils.plot_lib import *
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir = pipeline_dir('03b_vonmises_validation', 'out')

#%% Load the GR dataset (with the von Mises fit from 01a)
sessions, nSessions = load_dataset('dataset_GR_%s_2_all' % params['calciumversion'])
assert 'vm_pref_dir' in sessions[0].celldata, 'no von Mises fit in the dataset: rerun 01a (GR)'
celldata = pd.concat([s.celldata for s in sessions], ignore_index=True)
print('%d neurons, %d sessions' % (len(celldata), nSessions))

def vm_params(cd):
    """double_vonmises parameters [a1, a2, mu, s, b] from the stored columns (a1 = preferred peak at vm_pref_dir)."""
    return [cd['vm_amp_pref'], cd['vm_amp_null'], np.radians(cd['vm_pref_dir']), cd['vm_scale'], cd['vm_offset']]

#%% Example tuning curves: one session, neurons drawn across vm_r2_cv quantiles and low / high vm_DSI
ses     = sessions[0]
cd      = ses.celldata
dirs    = ses.trialdata['Orientation'].to_numpy()
udirs   = np.unique(dirs)
rng     = np.random.default_rng(0)
qs      = np.nanquantile(cd['vm_r2_cv'], [0, 0.25, 0.5, 0.75, 1])
examples = []
for iq in range(4):
    inq = (cd['vm_r2_cv'] >= qs[iq]) & (cd['vm_r2_cv'] <= qs[iq + 1])
    for dsi_sel in [cd['vm_DSI'] < 0.3, cd['vm_DSI'] > 0.6]:
        cand = np.where(inq & dsi_sel)[0]
        if len(cand):
            examples += list(rng.choice(cand, min(3, len(cand)), replace=False))
ncols   = 6
nrows   = int(np.ceil(len(examples) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=panel_figsize(ncols, nrows), sharex=True)
xfit    = np.linspace(0, 360, 361)
for ax, n in zip(axes.flat, examples):
    resp    = np.array([ses.respmat[n, dirs == d] for d in udirs], dtype=object)
    m       = np.array([r.mean() for r in resp])
    se      = np.array([r.std() / np.sqrt(len(r)) for r in resp])
    ax.errorbar(udirs, m, se, color='k', marker='o', markersize=1.5, linestyle='none')
    p       = [v[n] for v in vm_params(cd)]
    ax.plot(xfit, double_vonmises(np.radians(xfit), *p), color='tab:blue')
    ax.axvline(cd['vm_pref_dir'][n], color='tab:blue', linestyle=':')
    ax.axvline(cd['pref_ori'][n], color='tab:orange', linestyle='--')
    ax.set_title('r2cv %.2f DSI %.2f\nori sd %.1f dir sd %.1f' % (cd['vm_r2_cv'][n], cd['vm_DSI'][n],
                                                                   cd['vm_pref_ori_sd'][n], cd['vm_pref_dir_sd'][n]))
    ax.set_xticks([0, 90, 180, 270, 360])
for ax in axes.flat[len(examples):]:
    ax.axis('off')
axes.flat[0].set_ylabel('Response')
fig.suptitle('%s: double von Mises fits (blue; dotted = fitted pref dir, orange dashed = argmax)' % ses.session_id)
sns.despine(fig=fig, top=True, right=True, offset=3)
my_savefig(fig, savedir, 'vm_example_fits_%s_%s' % (ses.session_id, params['calciumversion']))

#%% Fit vs argmax, DSI, r2 vs gOSI, bootstrap uncertainty (all neurons, all sessions)
fig, axes = plt.subplots(2, 3, figsize=panel_figsize(3, 2))
d_dir   = np.abs((celldata['vm_pref_dir'] - celldata['pref_ori'] + 180) % 360 - 180)
d_ori   = np.abs((celldata['vm_pref_ori'] - celldata['pref_ori'] % 180 + 90) % 180 - 90)
ax = axes[0, 0]
ax.hist(d_ori, bins=np.arange(0, 91, 2.5), color='grey')
ax.set_xlabel('|pref ori fit - argmax| (deg)')
ax.set_ylabel('Neurons')
ax.set_title('within 11.25 deg: %.0f%%' % (100 * np.mean(d_ori <= 11.25)))

ax = axes[0, 1]
ax.scatter(celldata['DSI'], celldata['vm_DSI'], s=1, alpha=0.1, color='k', rasterized=True)
ax.set_xlabel('DSI (argmax, opposite)')
ax.set_ylabel('DSI from amplitudes')
ax.set_title('r=%.2f' % celldata[['DSI', 'vm_DSI']].corr().iloc[0, 1])

ax = axes[0, 2]
ax.scatter(celldata['gOSI'], celldata['vm_r2_cv'].clip(-1, 1), s=1, alpha=0.1, color='k', rasterized=True)
ax.set_xlabel('gOSI')
ax.set_ylabel('cross-validated r2 (clipped at -1)')

ax = axes[1, 0]
ax.hist(celldata['vm_pref_ori_sd'].clip(0, 45), bins=np.arange(0, 46, 1), color='tab:blue', alpha=0.6, label='ori SD')
ax.hist(celldata['vm_pref_dir_sd'].clip(0, 90), bins=np.arange(0, 91, 2), color='tab:orange', alpha=0.6, label='dir SD')
ax.set_xlabel('Bootstrap SD (deg, clipped)')
ax.set_ylabel('Neurons')
ax.legend(frameon=False)

ax = axes[1, 1]   # orientation SD must not depend on DSI via 180-deg flips; direction SD should
bins    = np.linspace(0, 1, 6)
idx     = np.digitize(celldata['vm_DSI'], bins) - 1
for col, clr in [('vm_pref_ori_sd', 'tab:blue'), ('vm_pref_dir_sd', 'tab:orange')]:
    med = [np.nanmedian(celldata[col][idx == i]) for i in range(len(bins) - 1)]
    ax.plot((bins[:-1] + bins[1:]) / 2, med, color=clr, marker='o', markersize=2, label=col.replace('vm_pref_', ''))
ax.set_xlabel('DSI from amplitudes')
ax.set_ylabel('Median bootstrap SD (deg)')
ax.legend(frameon=False)

ax = axes[1, 2]
ax.scatter(celldata['vm_r2_cv'].clip(-1, 1), celldata['vm_pref_ori_sd'].clip(0, 45), s=1, alpha=0.1, color='k', rasterized=True)
ax.set_xlabel('cross-validated r2 (clipped)')
ax.set_ylabel('Pref ori bootstrap SD (deg)')
sns.despine(fig=fig, top=True, right=True, offset=3)
my_savefig(fig, savedir, 'vm_fit_summary_%s' % params['calciumversion'])

#%% Width at the lower bound (tuning sharper than the 22.5 deg sampling): fraction per area
lowest = celldata['vm_scale'] <= 2 * np.pi / 48 * 1.001
print('Width at the lower bound (7.5 deg scale, HWHM 12.5 deg): %.1f%% of neurons' % (100 * lowest.mean()))
print(celldata.groupby('roi_name')[['vm_r2', 'vm_r2_cv', 'vm_DSI', 'vm_pref_ori_sd', 'vm_pref_dir_sd', 'vm_width']].median().round(3))

# %%
