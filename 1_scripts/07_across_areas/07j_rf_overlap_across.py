# -*- coding: utf-8 -*-
"""
RF overlap, RF size and RF reliability vs pairwise correlations across areas (V1-PM, undirected). The across-area
version of 06y (same measures, rfgeometry.utils.rfoverlap_lib); across areas there is no cortical distance, so the
partial correlations are on top of |ΔRF| (or d_N) only.
Questions: does RF overlap / the size-normalized distance d_N predict the V1-PM correlation on top of |ΔRF|, and
|ΔRF| on top of d_N? Is the profile cleaner in d_N (eta^2 of 10-quantile profiles, consistency across sessions)?
Do RF size, fit quality, split-half reliability or the size difference of the pair matter at matched |ΔRF|?
Data: SP trace correlations, GR noise correlations (01b), k=0 and k=1; v2 F RFs, shuffle-significant and not outliers
(corrsign_lib.rf_ok 'sig'); |ΔRF| < 55 deg.
"""

#%% ###################################################
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.corrsign_lib import rf_ok
from rfgeometry.utils.rfoverlap_lib import session_stats, PARTIALS, DRF_EDGES, DN_EDGES
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

savedir     = pipeline_dir('07j_rf_overlap_across', 'out')
resultdir   = pipeline_dir('07j_rf_overlap_across', 'store')

AP          = 'V1-PM'
PROTOCOLS   = ['SP', 'GR']
FIELDS      = {'SP': {'k0': 'trace_corr', 'k1': 'trace_corr_FA'}, 'GR': {'k0': 'noise_corr', 'k1': 'noise_corr_FA'}}
SIZECORR    = [False, True]
SHOW        = [n for n, (pred, strata) in PARTIALS.items() if 'dxy' not in strata and pred != 'dxy']
clr         = get_clr_area_pairs([AP])


def neuron_ok(cd):
    sx, sy  = cd['rf_sx_' + params['rf_type']].to_numpy(float), cd['rf_sy_' + params['rf_type']].to_numpy(float)
    return rf_ok(cd, 'sig') & np.isfinite(sx) & np.isfinite(sy) & (sx > 0) & (sy > 0)


#%% Per session statistics
res = {}
for protocol in PROTOCOLS:
    sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
    for ses in sessions:
        if hasattr(ses, 'calciumdata'):
            del ses.calciumdata
    sessions    = load_pairwise(sessions, protocol=protocol, corr_fields=list(FIELDS[protocol].values()),
                                pair_fields=['distmat_xy'], delta_pref=False, sign=False)
    for ses in sessions:
        ok      = neuron_ok(ses.celldata)
        for sc in SIZECORR:
            for kname, field in FIELDS[protocol].items():
                res.setdefault((protocol, kname, sc), []).append(session_stats(ses, field, AP, ok, size_correction=sc))
    del sessions
with open(os.path.join(resultdir, 'rf_overlap_across.pkl'), 'wb') as fh:
    pickle.dump(res, fh)


#%% Or load the stored results
with open(os.path.join(resultdir, 'rf_overlap_across.pkl'), 'rb') as fh:
    res = pickle.load(fh)


#%% Partial correlations (mean +- SEM across sessions, t-test vs 0) and profile cleanness
rows, qrows = [], []
for (protocol, kname, sc), L in res.items():
    for name in SHOW:
        r   = np.array([s['partial'][name][0] for s in L], dtype=float)
        ok  = np.isfinite(r)
        rows.append(dict(protocol=protocol, k=kname, sizecorr=sc, test=name, nses=ok.sum(),
                         median_pairs=np.median([s['partial'][name][1] for s in L]),
                         r_mean=np.mean(r[ok]), r_sem=stats.sem(r[ok]),
                         p=stats.ttest_1samp(r[ok], 0)[1] if ok.sum() >= 3 else np.nan))
    E   = {var: np.array([s['quant'][var][2] for s in L]) for var in ['drf', 'dN', 'overlap']}
    for var in E:
        ok  = np.isfinite(E[var]) & np.isfinite(E['drf'])
        qrows.append(dict(protocol=protocol, k=kname, sizecorr=sc, distance=var, eta2_median=np.nanmedian(E[var]),
                          eta2_ratio_vs_dRF=np.nanmedian(E[var][ok] / E['drf'][ok]),
                          p_vs_dRF=stats.wilcoxon(E[var][ok], E['drf'][ok]).pvalue
                          if var != 'drf' and ok.sum() > 5 else np.nan))
ptable, qtable = pd.DataFrame(rows), pd.DataFrame(qrows)
ptable.to_csv(os.path.join(savedir, 'Partial_correlations_across.csv'), index=False)
qtable.to_csv(os.path.join(savedir, 'Profile_cleanness_across.csv'), index=False)
pd.set_option('display.width', 250)
print(ptable.round(4).to_string(index=False))
print(qtable.round(4).to_string(index=False))


#%% Figure: partial correlations (k0, k1) and profiles vs |ΔRF| and d_N (fitted and corrected sizes)
fig, axes   = plt.subplots(len(PROTOCOLS), 4, figsize=panel_figsize(4, len(PROTOCOLS)), squeeze=False)
for ip, protocol in enumerate(PROTOCOLS):
    ax  = axes[ip, 0]
    for ik, kname in enumerate(['k0', 'k1']):
        L   = res[(protocol, kname, False)]
        for it, name in enumerate(SHOW):
            r   = np.array([s['partial'][name][0] for s in L], dtype=float)
            r   = r[np.isfinite(r)]
            x   = it + (ik - 0.5) * 0.35
            ax.scatter(np.full(len(r), x), r, s=1.5, color='grey' if ik else 'k', alpha=0.4, linewidths=0)
            if len(r) > 1:
                ax.errorbar(x, r.mean(), yerr=stats.sem(r), fmt='o', color='grey' if ik else 'k', markersize=2.5,
                            capsize=1, label=kname if it == 0 else None)
    ax.axhline(0, color='grey', linestyle=':')
    ax.set_xticks(range(len(SHOW)))
    ax.set_xticklabels(SHOW, rotation=45, ha='right')
    ax.set_ylabel('Within-stratum rank corr.')
    ax.set_title('%s %s' % (protocol, AP))
    ax.legend(frameon=False, fontsize=5)
    for icol, (var, edges, sc, xl) in enumerate([('drf', DRF_EDGES, False, u'|ΔRF| (deg)'),
                                                 ('dN', DN_EDGES, False, 'd_N (fitted sizes)'),
                                                 ('dN', DN_EDGES, True, 'd_N (corrected sizes)')]):
        ax  = axes[ip, icol + 1]
        for kname, c in [('k0', 'k'), ('k1', 'grey')]:
            L   = res[(protocol, kname, sc)]
            P   = np.array([s['prof'][var][0] for s in L])
            C   = np.array([s['prof'][var][1] for s in L])
            P[C < params['min_counts']] = np.nan
            shaded_error(edges[:-1] + np.diff(edges) / 2, P, error='sem', ax=ax, color=c, label=kname)
        ax.set_xlabel(xl)
        ax.set_ylabel(FIELDS[protocol]['k0'])
fig.tight_layout()
my_savefig(fig, savedir, 'RF_overlap_across')

# %%
