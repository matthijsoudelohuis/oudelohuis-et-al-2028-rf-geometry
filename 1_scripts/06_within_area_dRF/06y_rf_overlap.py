# -*- coding: utf-8 -*-
"""
RF overlap, RF size and RF reliability vs pairwise correlations within area (V1-V1, PM-PM). Across areas: 07j.
Questions:
1. Does RF overlap (or the ΔRF normalized by the pair's RF size, d_N) predict the correlation on top of |ΔRF|, on
   top of cortical distance ΔXY, or on top of both? And does |ΔRF| still predict on top of d_N?
2. Are the correlation profiles cleaner in normalized RF distance d_N than in |ΔRF| (variance explained by the
   profile, consistency across sessions, V1 and PM on one scale)?
3. Other RF size / position concerns: RF size itself, RF fit quality and split-half reliability of the pair as
   predictors at matched ΔRF and ΔXY; the size bias of the map smoothing and the block size (sizes corrected for it,
   rfoverlap_lib size_correction); regression dilution of the ΔRF profile by RF center errors (reliable vs unreliable
   RFs); RF size and shape (sx / sy) per area, block size, screen position.
Measures (rfgeometry.utils.rfoverlap_lib): d_N = sqrt(daz^2 / (sx_i^2 + sx_j^2) + del^2 / (sy_i^2 + sy_j^2));
overlap = normalized overlap integral of the two Gaussians (0-1); pair RF size = geometric mean sigma.
"On top of" = within-stratum rank correlation: correlation and predictor ranked, the mean of each stratum (bins of
|ΔRF| 2.5 deg, ΔXY 25 um, d_N 0.1, or their joint bins; >= 20 pairs per stratum) removed from both, then their
correlation over pairs, per session; mean +- SEM across sessions, t-test vs 0.
Data: SP trace correlations, GR noise correlations (01b), raw (k=0, the default) and with the first FA factor
removed per area (k=1); v2 F RFs, shuffle-significant and not outliers (corrsign_lib.rf_ok 'sig', as 06w); |ΔRF|
< 55 deg (06w); ΔXY >= params['min_dist'].
"""

#%% ###################################################
import os
import pickle
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.corrsign_lib import rf_ok
from rfgeometry.utils.rfoverlap_lib import (session_stats, PARTIALS, DRF_EDGES, DN_EDGES, DXY_EDGES, rf_params,
                                            block_size)
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

savedir     = pipeline_dir('06y_rf_overlap', 'out')
resultdir   = pipeline_dir('06y_rf_overlap', 'store')

AREAPAIRS   = ['V1-V1', 'PM-PM']
PROTOCOLS   = ['SP', 'GR']
FIELDS      = {'SP': {'k0': 'trace_corr', 'k1': 'trace_corr_FA'}, 'GR': {'k0': 'noise_corr', 'k1': 'noise_corr_FA'}}
SIZECORR    = [False, True]             # RF sigmas as fitted / corrected for the map smoothing and block size
clrs_ap     = dict(zip(AREAPAIRS, get_clr_area_pairs(AREAPAIRS)))


def neuron_ok(cd):
    sx, sy  = cd['rf_sx_' + params['rf_type']].to_numpy(float), cd['rf_sy_' + params['rf_type']].to_numpy(float)
    return rf_ok(cd, 'sig') & np.isfinite(sx) & np.isfinite(sy) & (sx > 0) & (sy > 0)


#%% Per session: partial correlations, profiles, reliability split; and RF descriptives per neuron
res, desc = {}, []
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
                for ap in AREAPAIRS:
                    res.setdefault((protocol, kname, ap, sc), []).append(
                        session_stats(ses, field, ap, ok, size_correction=sc))
        cd      = ses.celldata
        az, el, sx, sy = rf_params(ses)
        _, _, sxc, syc = rf_params(ses, size_correction=True)
        desc.append(pd.DataFrame(dict(protocol=protocol, session_id=ses.session_id,
                                      blockdeg=float(ses.sessiondata['RF_blockdeg'].iloc[0]),
                                      area=cd['roi_name'].to_numpy(), layer=cd['layer'].to_numpy()
                                      if 'layer' in cd else np.nan, ok=ok, az=az, el=el, sx=sx, sy=sy, sxc=sxc,
                                      syc=syc, r2=cd['rf_r2_F'].to_numpy(float), split=cd['rf_split_F'].to_numpy(float),
                                      depth=cd['depth'].to_numpy(float))))
    del sessions
desc        = pd.concat(desc, ignore_index=True)
with open(os.path.join(resultdir, 'rf_overlap_within.pkl'), 'wb') as fh:
    pickle.dump(dict(res=res, desc=desc), fh)


#%% Or load the stored results
with open(os.path.join(resultdir, 'rf_overlap_within.pkl'), 'rb') as fh:
    d = pickle.load(fh)
res, desc = d['res'], d['desc']


#%% 1. Partial correlations: table (mean +- SEM across sessions, t-test vs 0)
rows = []
for (protocol, kname, ap, sc), L in res.items():
    for name in PARTIALS:
        r   = np.array([s['partial'][name][0] for s in L], dtype=float)
        n   = np.array([s['partial'][name][1] for s in L], dtype=float)
        ok  = np.isfinite(r)
        t, p = stats.ttest_1samp(r[ok], 0) if ok.sum() >= 3 else (np.nan, np.nan)
        rows.append(dict(protocol=protocol, k=kname, areapair=ap, sizecorr=sc, test=name, nses=ok.sum(),
                         median_pairs=np.median(n[ok]) if ok.any() else 0, r_mean=np.mean(r[ok]) if ok.any() else np.nan,
                         r_sem=stats.sem(r[ok]) if ok.sum() > 1 else np.nan, t=t, p=p,
                         frac_ses_same_sign=np.mean(np.sign(r[ok]) == np.sign(np.mean(r[ok]))) if ok.any() else np.nan))
ptable      = pd.DataFrame(rows)
ptable.to_csv(os.path.join(savedir, 'Partial_correlations_within.csv'), index=False)
pd.set_option('display.width', 250)
print(ptable[~ptable.sizecorr].pivot_table(index=['protocol', 'k', 'test'], columns='areapair',
                                            values=['r_mean', 'p']).round(4).to_string())

#%% Figure: within-stratum rank correlations of the correlation with each predictor, per area pair and k
SHOW        = ['overlap | dRF', 'overlap | dXY', 'overlap | dRF, dXY', 'dN | dRF, dXY', 'dRF | dN', 'dRF | dN, dXY',
               'dRF | dXY', 'dXY | dRF', 'RF size | dRF, dXY', 'size ratio | dRF, dXY', 'RF r2 | dRF, dXY',
               'RF split | dRF, dXY']
for sc in SIZECORR:
    fig, axes = plt.subplots(len(PROTOCOLS), 2, figsize=panel_figsize(4, 2 * len(PROTOCOLS)), squeeze=False)
    for ip, protocol in enumerate(PROTOCOLS):
        for ik, kname in enumerate(['k0', 'k1']):
            ax  = axes[ip, ik]
            for ia, ap in enumerate(AREAPAIRS):
                L   = res[(protocol, kname, ap, sc)]
                for it, name in enumerate(SHOW):
                    r   = np.array([s['partial'][name][0] for s in L], dtype=float)
                    r   = r[np.isfinite(r)]
                    x   = it + (ia - 0.5) * 0.35
                    ax.scatter(np.full(len(r), x), r, s=1.5, color=clrs_ap[ap], alpha=0.4, linewidths=0)
                    if len(r) > 1:
                        ax.errorbar(x, r.mean(), yerr=stats.sem(r), fmt='o', color=clrs_ap[ap], markersize=2.5,
                                    capsize=1, label=ap if it == 0 else None)
                        p = stats.ttest_1samp(r, 0)[1]
                        if p < 0.05:
                            ax.text(x, ax.get_ylim()[1], '*' if p >= 0.001 else '**', ha='center', va='top',
                                    fontsize=6, color=clrs_ap[ap])
            ax.axhline(0, color='grey', linestyle=':')
            ax.set_xticks(range(len(SHOW)))
            ax.set_xticklabels(SHOW, rotation=45, ha='right')
            ax.set_ylabel('Within-stratum rank corr.\nwith %s' % FIELDS[protocol][kname])
            ax.set_title('%s, %s' % (protocol, kname))
    axes[0, 0].legend(frameon=False, fontsize=5)
    fig.suptitle('RF predictors of the correlation at matched |ΔRF| / ΔXY / d_N (sig RFs, |ΔRF| < 55 deg)%s'
                 % (', sizes corrected' if sc else ''))
    fig.tight_layout()
    my_savefig(fig, savedir, 'Partial_correlations_within%s' % ('_sizecorr' if sc else ''))


#%% 2. Profiles vs |ΔRF| and vs d_N, V1-V1 and PM-PM on one axis (mean +- SEM over sessions, bins with
# >= params['min_counts'] pairs), and vs ΔXY for reference
def ses_prof(L, var, min_counts=None):
    min_counts = params['min_counts'] if min_counts is None else min_counts
    P       = np.array([s['prof'][var][0] for s in L])
    C       = np.array([s['prof'][var][1] for s in L])
    P[C < min_counts] = np.nan
    return P

for kname in ['k0', 'k1']:
    fig, axes = plt.subplots(len(PROTOCOLS), 4, figsize=panel_figsize(4, len(PROTOCOLS)), squeeze=False)
    for ip, protocol in enumerate(PROTOCOLS):
        for ia, ap in enumerate(AREAPAIRS):
            for icol, (var, edges, sc, xl) in enumerate([('drf', DRF_EDGES, False, u'|ΔRF| (deg)'),
                                                         ('dN', DN_EDGES, False, 'd_N (fitted sizes)'),
                                                         ('dN', DN_EDGES, True, 'd_N (corrected sizes)'),
                                                         ('dxy', DXY_EDGES, False, u'ΔXY (µm)')]):
                ax  = axes[ip, icol]
                P   = ses_prof(res[(protocol, kname, ap, sc)], var)
                shaded_error(edges[:-1] + np.diff(edges) / 2, P, error='sem', ax=ax, color=clrs_ap[ap], label=ap)
                ax.set_xlabel(xl)
        axes[ip, 0].set_ylabel('%s (%s)' % (FIELDS[protocol][kname], protocol))
    axes[0, 0].legend(frameon=False, fontsize=5)
    fig.suptitle('Correlation vs raw and normalized RF distance, %s' % kname)
    fig.tight_layout()
    my_savefig(fig, savedir, 'Profiles_dRF_vs_dN_%s' % kname)


#%% 3. Which RF distance gives the cleaner profile? Per session: variance explained by a 10-quantile-bin profile
# (eta^2) of |ΔRF|, d_N (fitted, corrected sizes) and overlap; consistency of the quantile profiles across sessions
# (mean pairwise correlation of the session profiles); paired Wilcoxon tests vs |ΔRF|
qrows = []
for protocol in PROTOCOLS:
    for kname in ['k0', 'k1']:
        for ap in AREAPAIRS:
            E, Q = {}, {}
            for lab, var, sc in [('dRF', 'drf', False), ('dN', 'dN', False), ('dN corr', 'dN', True),
                                 ('overlap', 'overlap', False), ('overlap corr', 'overlap', True)]:
                L       = res[(protocol, kname, ap, sc)]
                E[lab]  = np.array([s['quant'][var][2] for s in L])
                Q[lab]  = np.array([s['quant'][var][1] for s in L])
            for lab in E:
                ok      = np.isfinite(E[lab]) & np.isfinite(E['dRF'])
                Qm      = Q[lab][np.all(np.isfinite(Q[lab]), axis=1)]
                cons    = np.nanmean(np.corrcoef(Qm)[np.triu_indices(len(Qm), 1)]) if len(Qm) > 2 else np.nan
                p       = stats.wilcoxon(E[lab][ok], E['dRF'][ok]).pvalue if lab != 'dRF' and ok.sum() > 5 else np.nan
                qrows.append(dict(protocol=protocol, k=kname, areapair=ap, distance=lab, nses=ok.sum(),
                                  eta2_median=np.nanmedian(E[lab]), eta2_ratio_vs_dRF=np.nanmedian(E[lab][ok] / E['dRF'][ok]),
                                  p_vs_dRF=p, profile_consistency=cons))
qtable      = pd.DataFrame(qrows)
qtable.to_csv(os.path.join(savedir, 'Profile_cleanness_within.csv'), index=False)
print(qtable.round(4).to_string(index=False))

fig, axes   = plt.subplots(len(PROTOCOLS), 2, figsize=panel_figsize(2, len(PROTOCOLS)), squeeze=False)
labs        = ['dRF', 'dN', 'dN corr', 'overlap', 'overlap corr']
for ip, protocol in enumerate(PROTOCOLS):
    for ia, ap in enumerate(AREAPAIRS):
        ax  = axes[ip, ia]
        for kname, mk in [('k0', 'o'), ('k1', 's')]:
            E   = []
            for lab, var, sc in [('dRF', 'drf', False), ('dN', 'dN', False), ('dN corr', 'dN', True),
                                 ('overlap', 'overlap', False), ('overlap corr', 'overlap', True)]:
                E.append([s['quant'][var][2] for s in res[(protocol, kname, ap, sc)]])
            E   = np.array(E, dtype=float) / np.array(E[0], dtype=float)[None]     # relative to |ΔRF|
            off = -0.15 if kname == 'k0' else 0.15
            for il in range(len(labs)):
                ax.scatter(np.full(E.shape[1], il + off), E[il], s=2, color=clrs_ap[ap], alpha=0.4, marker=mk,
                           linewidths=0)
                ax.errorbar(il + off, np.nanmedian(E[il]), fmt=mk, color='k', markersize=3,
                            label=kname if il == 0 else None)
        ax.axhline(1, color='grey', linestyle=':')
        ax.set_xticks(range(len(labs)))
        ax.set_xticklabels(labs, rotation=30, ha='right')
        ax.set_ylabel(u'η² relative to |ΔRF|')
        ax.set_title('%s %s' % (protocol, ap))
axes[0, 0].legend(frameon=False, fontsize=5)
fig.suptitle(u'Variance of the correlation explained by 10-quantile profiles (median = black)')
fig.tight_layout()
my_savefig(fig, savedir, 'Profile_cleanness_within')


#%% 4. Regression dilution: |ΔRF| profiles of pairs with reliable (split-half RF distance below the session median,
# both neurons) vs unreliable RFs (both above); matched - distant per session
fig, axes   = plt.subplots(len(PROTOCOLS), len(AREAPAIRS), figsize=panel_figsize(len(AREAPAIRS), len(PROTOCOLS)),
                           squeeze=False)
rrows       = []
cent        = DRF_EDGES[:-1] + np.diff(DRF_EDGES) / 2
for ip, protocol in enumerate(PROTOCOLS):
    for ia, ap in enumerate(AREAPAIRS):
        ax  = axes[ip, ia]
        L   = res[(protocol, 'k0', ap, False)]
        nd  = {}
        for grp, clr in [('low', 'k'), ('high', 'grey')]:
            P   = np.array([s['reliab'][grp][0] for s in L])
            C   = np.array([s['reliab'][grp][1] for s in L])
            P[C < 20] = np.nan
            shaded_error(cent, P, error='sem', ax=ax, color=clr,
                         label='split-half %s median' % ('<' if grp == 'low' else '>='))
            near    = (cent >= params['deltarf_center'][0]) & (cent <= params['deltarf_center'][1])
            far     = (cent >= params['deltarf_surround'][0]) & (cent <= params['deltarf_surround'][1])
            nd[grp] = np.nanmean(P[:, near], axis=1) - np.nanmean(P[:, far], axis=1)
        ok  = np.isfinite(nd['low']) & np.isfinite(nd['high'])
        p   = stats.wilcoxon(nd['low'][ok], nd['high'][ok]).pvalue if ok.sum() > 5 else np.nan
        rrows.append(dict(protocol=protocol, areapair=ap, nses=ok.sum(), near_far_reliable=np.mean(nd['low'][ok]),
                          near_far_unreliable=np.mean(nd['high'][ok]), p=p))
        ax.set_title('%s %s: matched-distant %s' % (protocol, ap, format_pval(p)))
        ax.set_xlabel(u'|ΔRF| (deg)')
        ax.set_ylabel(FIELDS[protocol]['k0'])
axes[0, 0].legend(frameon=False, fontsize=5)
fig.tight_layout()
my_savefig(fig, savedir, 'Reliability_split_profiles_within')
rtable      = pd.DataFrame(rrows)
rtable.to_csv(os.path.join(savedir, 'Reliability_split_within.csv'), index=False)
print(rtable.round(4).to_string(index=False))


#%% 5. RF descriptives (sig RFs, one row per neuron and dataset; SP and GR share neurons, so GR only here): size per
# area and block size, fitted vs corrected, shape (sx / sy), size vs screen position and depth
D           = desc[(desc.protocol == 'GR') & desc.ok].copy()
D['size']   = np.sqrt(D.sx * D.sy)
D['sizec']  = np.sqrt(D.sxc * D.syc)
D['aspect'] = D.sx / D.sy
drows       = []
for (bd, area), g in D.groupby(['blockdeg', 'area']):
    drows.append(dict(blockdeg=bd, area=area, n=len(g), nses=g.session_id.nunique(), size_median=g['size'].median(),
                      sizec_median=g['sizec'].median(), sx_median=g.sx.median(), sy_median=g.sy.median(),
                      aspect_median=g.aspect.median(), r_size_absaz=stats.spearmanr(g['size'], np.abs(g.az))[0],
                      r_size_el=stats.spearmanr(g['size'], g.el)[0], r_size_depth=stats.spearmanr(g['size'], g.depth)[0],
                      r_size_r2=stats.spearmanr(g['size'], g.r2)[0], r_size_split=stats.spearmanr(g['size'], g.split)[0],
                      frac_center_within_1sigma_of_edge=np.mean((g.el - g.sy < -16.7) | (g.el + g.sy > 50.2) |
                                                                (np.abs(g.az) + g.sx > 135))))
dtable      = pd.DataFrame(drows)
dtable.to_csv(os.path.join(savedir, 'RF_descriptives.csv'), index=False)
print(dtable.round(3).to_string(index=False))

fig, axes   = plt.subplots(1, 4, figsize=panel_figsize(4, 1))
clrs_area   = dict(zip(['V1', 'PM'], get_clr_areas(['V1', 'PM'])))
for area in ['V1', 'PM']:
    for bd, ls in [(5, '-'), (9, '--')]:
        g   = D[(D.area == area) & (D.blockdeg == bd)]
        if len(g) == 0:
            continue
        for ax, var in [(axes[0], 'size'), (axes[1], 'sizec')]:
            ax.hist(g[var], bins=np.linspace(0, 30, 31), histtype='step', density=True, color=clrs_area[area],
                    linestyle=ls, label='%s, %g deg blocks' % (area, bd))
        axes[2].hist(np.log2(g.aspect), bins=np.linspace(-2, 2, 33), histtype='step', density=True,
                     color=clrs_area[area], linestyle=ls)
    g   = D[(D.area == area) & (D.blockdeg == 5)]
    axes[3].scatter(g.el, g['size'], s=0.5, alpha=0.2, color=clrs_area[area], linewidths=0)
axes[0].set_xlabel('RF sigma, fitted (deg)')
axes[1].set_xlabel('RF sigma, corrected (deg)')
axes[2].set_xlabel('log2 sx / sy')
axes[3].set_xlabel('RF elevation (deg)')
axes[3].set_ylabel('RF sigma (deg), 5 deg blocks')
axes[0].legend(frameon=False, fontsize=4)
fig.tight_layout()
my_savefig(fig, savedir, 'RF_descriptives')

# %%


#%% 6. Screen-edge control: RF centers fitted at or near the screen border (V1: a column pinned at the bottom edge,
# el = -16.7; PM: ~1/3 of the centers within 1 sigma of an edge) have biased centers and sizes. Matched - distant
# correlation and |ΔRF| | ΔXY with all sig RFs vs only RFs whose center is >= 1 sigma (fitted) from every edge.
EDGE_EL, EDGE_AZ = (-16.7, 50.2), 135.0


def off_edge(ses):
    az, el, sx, sy = rf_params(ses)
    return (el - sy > EDGE_EL[0]) & (el + sy < EDGE_EL[1]) & (np.abs(az) + sx < EDGE_AZ)


erows       = []
cent        = DRF_EDGES[:-1] + np.diff(DRF_EDGES) / 2
near        = (cent >= params['deltarf_center'][0]) & (cent <= params['deltarf_center'][1])
far         = (cent >= params['deltarf_surround'][0]) & (cent <= params['deltarf_surround'][1])
for protocol in PROTOCOLS:
    sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
    for ses in sessions:
        if hasattr(ses, 'calciumdata'):
            del ses.calciumdata
    sessions    = load_pairwise(sessions, protocol=protocol, corr_fields=list(FIELDS[protocol].values()),
                                pair_fields=['distmat_xy'], delta_pref=False, sign=False)
    for ses in sessions:
        ok_all  = neuron_ok(ses.celldata)
        for sel, ok in [('all sig', ok_all), ('off edge', ok_all & off_edge(ses))]:
            for kname, field in FIELDS[protocol].items():
                for ap in AREAPAIRS:
                    s       = session_stats(ses, field, ap, ok)
                    P, C    = s['prof']['drf']
                    P       = np.where(C >= params['min_counts'], P, np.nan)
                    erows.append(dict(protocol=protocol, k=kname, areapair=ap, sel=sel, session_id=ses.session_id,
                                      nneu=int(ok[ses.celldata['roi_name'] == ap[:2]].sum()), pairs=s['pairs'],
                                      near_far=np.nanmean(P[near]) - np.nanmean(P[far]),
                                      r_drf_dxy=s['partial']['dRF | dXY'][0],
                                      r_overlap_both=s['partial']['overlap | dRF, dXY'][0]))
    del sessions
edge        = pd.DataFrame(erows)
edge.to_csv(os.path.join(resultdir, 'edge_control_sessions.csv'), index=False)

trows       = []
for (protocol, kname, ap), g in edge.groupby(['protocol', 'k', 'areapair'], sort=False):
    w       = g.pivot(index='session_id', columns='sel')
    row     = dict(protocol=protocol, k=kname, areapair=ap, nses=len(w),
                   frac_neurons_kept=np.nanmedian((w['nneu']['off edge'] / w['nneu']['all sig']).replace(np.inf, np.nan)))
    for var in ['near_far', 'r_drf_dxy', 'r_overlap_both']:
        a, b    = w[var]['all sig'], w[var]['off edge']
        ok      = np.isfinite(a) & np.isfinite(b)
        row[var + '_all'], row[var + '_offedge'] = a[ok].mean(), b[ok].mean()
        row[var + '_nses'] = ok.sum()
        row[var + '_p'] = stats.wilcoxon(a[ok], b[ok]).pvalue if ok.sum() > 3 else np.nan
    trows.append(row)
etable      = pd.DataFrame(trows)
etable.to_csv(os.path.join(savedir, 'Edge_control_within.csv'), index=False)
print(etable.round(4).to_string(index=False))
# Result (December 2026): removing edge RFs keeps ~95% of V1 and ~60% of PM sig neurons; V1 matched - distant rises
# slightly (SP k0 +7%, p = 0.02; k1 n.s.), PM rises ~30% (n.s., 5-10 sessions with PM pairs in both selections).
# Edge RFs dilute the ΔRF effect a little, mostly in PM; the conclusions about overlap and d_N do not change.

# %%
