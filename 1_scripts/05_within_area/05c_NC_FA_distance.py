# -*- coding: utf-8 -*-
"""
Within-area noise correlations vs anatomical distance, with and without the first FA mode.
Noise correlations per stimulus condition, averaged over conditions (GR: direction, GN: orientation x speed), before
and after removing per area and per condition the first factor of a one-factor FA on the residuals
(noise_corr_cond vs noise_corr_condFA). SP: trace correlations with and without the first FA mode per area
(trace_corr vs trace_corr_FA). Reads the binned sums of 04c_run_pipeline_grid (all neurons, all planes and depths);
curves are means over sessions +- SEM, per area (V1-V1, PM-PM).
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from glob import glob
from scipy.stats import wilcoxon

from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
from rfgeometry.utils.plot_lib import *  # shared colors, styling, panel_figsize, my_savefig, format_pval

RUNDIR      = pipeline_dir('04c_run_pipeline_grid', 'store', create=False)
savedir     = pipeline_dir('05c_NC_FA_distance', 'out')

calciumversion = params['calciumversion']
protocols   = ['GR', 'GN', 'SP']
VARIANTS    = {'GR': ('noise_corr_cond', 'noise_corr_condFA'), 'GN': ('noise_corr_cond', 'noise_corr_condFA'),
               'SP': ('trace_corr', 'trace_corr_FA')}
LABELS      = {'noise_corr_cond': 'noise corr', 'noise_corr_condFA': 'noise corr - FA mode 1',
               'trace_corr': 'trace corr', 'trace_corr_FA': 'trace corr - FA mode 1'}
areapairs   = ['V1-V1', 'PM-PM']
clrs_areapairs = get_clr_area_pairs(areapairs)
rebin       = 5                                 # 5 um bins of 04c -> 25 um bins
near, far   = (15, 50), (300, 500)              # um, as in 04d (effect E1)
min_counts  = params['min_counts']

#%% Load binned sums per session: mean correlation per distance bin, per area pair and variant
def load_curves(protocol):
    """Returns distance bin centers and a dict (areapair, variant) -> sessions x bins mean correlation,
    plus near and far means per session."""
    files   = sorted(glob(os.path.join(RUNDIR, '%s_%s' % (protocol, calciumversion), '*.npz')))
    assert len(files), 'no 04c results for %s %s: run 04c_run_pipeline_grid.py' % (protocol, calciumversion)
    curves, nearfar = {}, []
    for f in files:
        r       = np.load(f)
        V, G    = list(r['variants']), list(r['groups'])
        ifl, ir = list(r['filters']).index('none'), 0      # no neuron filter; RF type irrelevant without RF filter
        edges   = r['dist_edges']
        nb      = ((len(edges) - 1) // rebin) * rebin
        c       = edges[:nb + 1:rebin][:-1] + np.diff(edges[:2]) * rebin / 2
        for ap in areapairs:
            gsel = [k for k, g in enumerate(G) if g.startswith(ap + '|')]
            for v in VARIANTS[protocol]:
                A   = r['dist'][:, V.index(v), ifl, ir][:, gsel].sum(1)          # 3 x bins (sum, ssq, n)
                Ab  = A[:, :nb].reshape(3, -1, rebin).sum(-1)
                with np.errstate(invalid='ignore', divide='ignore'):
                    m = np.where(Ab[2] >= min_counts, Ab[0] / Ab[2], np.nan)
                curves.setdefault((ap, v), []).append(m)
                ec  = (edges[:-1] + edges[1:]) / 2
                sel = lambda lohi: (ec >= lohi[0]) & (ec < lohi[1])
                with np.errstate(invalid='ignore', divide='ignore'):
                    nearfar.append(dict(session_id=os.path.basename(f)[:-4], areapair=ap, variant=v,
                                        near=A[0, sel(near)].sum() / A[2, sel(near)].sum(),
                                        far=A[0, sel(far)].sum() / A[2, sel(far)].sum()))
    return c, {k: np.array(v) for k, v in curves.items()}, pd.DataFrame(nearfar)

data = {p: load_curves(p) for p in protocols}

#%% Figure: mean correlation vs distance, both variants, per area (rows: protocols)
fig, axes = plt.subplots(len(protocols), 3, figsize=panel_figsize(3, len(protocols)))
for ip, protocol in enumerate(protocols):
    c, curves, _ = data[protocol]
    v_raw, v_fa  = VARIANTS[protocol]
    for iap, ap in enumerate(areapairs):
        ax = axes[ip, iap]
        for v, ls in [(v_raw, '-'), (v_fa, '--')]:
            Y = curves[(ap, v)]
            shaded_error(c, Y, error='sem', ax=ax, color=clrs_areapairs[iap], linestyle=ls)
            ax.plot([], [], color=clrs_areapairs[iap], linestyle=ls, label=LABELS[v])
        ax.axhline(0, color='k', lw=0.5, ls=':')
        ax.set_title('%s %s' % (protocol, ap), color=clrs_areapairs[iap])
        ax.set_xlabel('Anatomical distance ($\\mu$m)')
        ax.set_ylabel('Mean correlation')
        ax.legend(frameon=False, fontsize=5)
    # Difference raw - FA: what the first FA mode contributes at each distance
    ax = axes[ip, 2]
    for iap, ap in enumerate(areapairs):
        D = curves[(ap, v_raw)] - curves[(ap, v_fa)]
        shaded_error(c, D, error='sem', ax=ax, color=clrs_areapairs[iap])
        ax.plot([], [], color=clrs_areapairs[iap], label=ap)
    ax.axhline(0, color='k', lw=0.5, ls=':')
    ax.set_title('%s: removed by FA mode 1' % protocol)
    ax.set_xlabel('Anatomical distance ($\\mu$m)')
    ax.set_ylabel('$\\Delta$ correlation (raw - FA)')
    ax.legend(frameon=False, fontsize=5)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'NC_vs_NC_FA_distance_%s' % calciumversion)

#%% Same curves relative to the far plateau (mean of 300-500 um), to compare the decay amplitude of both variants
fig, axes = plt.subplots(1, len(protocols), figsize=panel_figsize(len(protocols), 1))
for ip, protocol in enumerate(protocols):
    c, curves, _ = data[protocol]
    ax = axes[ip]
    farsel = (c >= far[0]) & (c < far[1])
    for iap, ap in enumerate(areapairs):
        for v, ls in zip(VARIANTS[protocol], ['-', '--']):
            Y = curves[(ap, v)]
            Y = Y - np.nanmean(Y[:, farsel], axis=1, keepdims=True)
            shaded_error(c, Y, error='sem', ax=ax, color=clrs_areapairs[iap], linestyle=ls)
            ax.plot([], [], color=clrs_areapairs[iap], linestyle=ls, label='%s, %s' % (ap, LABELS[v]))
    ax.axhline(0, color='k', lw=0.5, ls=':')
    ax.set_title(protocol)
    ax.set_xlabel('Anatomical distance ($\\mu$m)')
    ax.set_ylabel('Correlation - far (300-500 $\\mu$m)')
axes[0].legend(frameon=False, fontsize=4)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'NC_vs_NC_FA_distance_relfar_%s' % calciumversion)

#%% Statistics: near, far and decay amplitude (near - far) of both variants, paired over sessions
rows = []
print('Mean correlation near (%d-%d um) and far (%d-%d um), mean +- SEM over sessions (%s):'
      % (near + far + (calciumversion,)))
for protocol in protocols:
    nf = data[protocol][2]
    v_raw, v_fa = VARIANTS[protocol]
    for ap in areapairs:
        w = nf[nf['areapair'] == ap].pivot(index='session_id', columns='variant', values=['near', 'far'])
        amp_raw = w[('near', v_raw)] - w[('far', v_raw)]
        amp_fa  = w[('near', v_fa)] - w[('far', v_fa)]
        p_amp   = wilcoxon(amp_raw, amp_fa)[1]
        print('  %s %s (n=%d): %-12s near %.4f +- %.4f, far %.4f +- %.4f, near-far %.4f +- %.4f'
              % (protocol, ap, len(w), LABELS[v_raw], w[('near', v_raw)].mean(), w[('near', v_raw)].sem(),
                 w[('far', v_raw)].mean(), w[('far', v_raw)].sem(), amp_raw.mean(), amp_raw.sem()))
        print('  %s %s        %-12s near %.4f +- %.4f, far %.4f +- %.4f, near-far %.4f +- %.4f | amplitude raw vs FA %s'
              % (protocol, ap, LABELS[v_fa], w[('near', v_fa)].mean(), w[('near', v_fa)].sem(),
                 w[('far', v_fa)].mean(), w[('far', v_fa)].sem(), amp_fa.mean(), amp_fa.sem(), format_pval(p_amp)))
        rows.append(dict(protocol=protocol, areapair=ap, n_ses=len(w),
                         near_raw=w[('near', v_raw)].mean(), far_raw=w[('far', v_raw)].mean(), amp_raw=amp_raw.mean(),
                         near_fa=w[('near', v_fa)].mean(), far_fa=w[('far', v_fa)].mean(), amp_fa=amp_fa.mean(),
                         p_amp=p_amp))
pd.DataFrame(rows).to_csv(os.path.join(savedir, 'NC_vs_NC_FA_nearfar_%s.csv' % calciumversion), index=False)

# %%
