# -*- coding: utf-8 -*-
"""
Labeled vs unlabeled source neurons with the offset model (geom_lib.fit_offset_model, validated in 08d), GR noise
correlations. First comparison: feedback, AREAPAIR = 'PM-V1': PM source neurons labeled as V1-projecting (PMlab, 'lab')
vs PM neurons without label ('unl', not determined), partners unlabeled V1 neurons (projection pairs 'lab-unl' vs
'unl-unl'). Feedforward (V1lab vs V1unl -> PM) is in 08f_GR_offset_model_labeled_FF; other comparisons with AREAPAIR
'V1-V1', 'PM-PM' (outputs in out/<AREAPAIR>/).
1. Rotated ΔRF maps per Δori (the source's preferred direction rotates ΔRF; Δori from 01b delta_pref) for the mean
   correlation and the fractions of significantly positive / negative pairs (01b per-pair test, two-sided alpha
   params['corr_thr']): labeled, unlabeled and the per-session difference lab - unl (mean over sessions).
2. Offset model per session and Δori group (all pairs, iso 0-22.5, ortho 67.5-90, each Δori value): harmonic baseline
   per 5 deg |ΔRF| bin shared by labeled and unlabeled pairs (+ a shared center term), plus five labeled offsets:
   level, center (Gaussian, σ 10 deg), surround a2 (> 0 collinear, < 0 perpendicular), a1 (> 0 ahead, < 0 behind),
   b2 (oblique, control). For the fractions the same linear model is fitted to the 0/1 significance indicators (a
   linear probability model: offsets in fraction units). Offsets per session, then mean +- SEM, t-test across sessions
   (sessions with >= MIN_LAB_PAIRS labeled pairs in the group).
Correlation variants: CORR_VARIANTS (noise_corr = 01b noise correlations, noise_corr_FA = first FA mode removed per
area and condition), outputs per variant in the file names. Relaxed inclusion as 08c (local overrides).
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.loaddata.session_info import report_sessions
from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.corr_lib import bin_corr_deltarf_ses, session_mean_map, corr_sign_masks
from rfgeometry.utils.geom_lib import extract_pairs, fit_offset_model, OFFSET_TERMS
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

AREAPAIR    = 'PM-V1'                   # directed: source area - target area
SRCLABEL    = {'PM-V1': 'PMlab vs PMunl -> V1 (FB)', 'V1-PM': 'V1lab vs V1unl -> PM (FF)',
               'V1-V1': 'V1lab vs V1unl -> V1', 'PM-PM': 'PMlab vs PMunl -> PM'}[AREAPAIR]
savedir     = pipeline_dir('08e_GR_offset_model_labeled', 'out', AREAPAIR)
CORR_VARIANTS = ['noise_corr', 'noise_corr_FA']
projpairs   = ['lab-unl', 'unl-unl']
R2_THR      = 0.05      # local override of params['r2_thr'] (relaxed, as 08c)
TUNED_THR   = 0.01      # local override of params['tuned_thr'] (tuning_var, relaxed, as 08c)
MIN_COUNTS  = 20        # local override of params['min_counts'] (pairs per bin and session, as 08c)
MIN_NCELLS  = 5         # min source and target neurons per category and session (as 08c)
MIN_LAB_PAIRS = 200     # min labeled-source pairs per session and Δori group for an offset fit
redges      = np.arange(0, 55, 5)
GROUPS      = {'all': None, 'iso (0-22.5)': (0, 22.5), 'ortho (67.5-90)': (67.5, 90)}
TERMLABEL   = {'level': 'level', 'center': 'center', 'A2s': 'a2 (>0 coll.,\n<0 perp.)', 'A1s': 'a1 (>0 ahead,\n<0 behind)',
               'B2s': 'b2 (oblique)'}
statistics  = {'mean': dict(method='mean', filtersign=None),
               'posf': dict(method='frac', filtersign='pos'),
               'negf': dict(method='frac', filtersign='neg')}
STATLABEL   = {'mean': 'mean corr.', 'posf': 'frac. sig. positive', 'negf': 'frac. sig. negative'}
cmaps       = {'mean': 'magma', 'posf': cm_red, 'negf': cm_blue}


#%% Load GR, the correlations (and their per-pair significance) and the pair geometry (01b)
sessions, nSessions = load_dataset('dataset_GR_%s_2_all' % params['calciumversion'])
sessions            = load_pairwise(sessions, protocol='GR', corr_fields=CORR_VARIANTS, pair_fields=['delta_pref', 'distmat_xy'])
report_sessions(sessions)
src_area, tgt_area  = AREAPAIR.split('-')
counts = pd.DataFrame([dict(session_id=ses.session_id, label=l,
                            n=int(((cd['roi_name'] == src_area) & (cd['labeled'] == l) & (cd['rf_r2_' + params['rf_type']] > R2_THR)
                                   & (cd['tuning_var'] > TUNED_THR)).sum()))
                       for ses in sessions for cd in [ses.celldata] for l in ['lab', 'unl']])
print('%s source neurons per session (RF r2 > %g, tuning_var > %g):' % (src_area, R2_THR, TUNED_THR))
print(counts.pivot(index='session_id', columns='label', values='n'))
deltaoris   = np.unique(sessions[0].delta_pref[~np.isnan(sessions[0].delta_pref)])


#%% 1. Rotated ΔRF maps per Δori: labeled, unlabeled, lab - unl (per session, then mean), for mean / posf / negf
binkwargs   = dict(areapairs=[AREAPAIR], layerpairs=' ', projpairs=projpairs, binresolution=params['binresolution'],
                   rotate_prefori=True, r2_thr=R2_THR, rf_type=params['rf_type'], tuned_thr=TUNED_THR,
                   min_ncells=MIN_NCELLS)
maps        = {(cv, st): bin_corr_deltarf_ses(sessions, deltaoris=deltaoris, corr_type=cv, **binkwargs, **kw)
               for cv in CORR_VARIANTS for st, kw in statistics.items()}

def plot_lab_unl_maps(cv, st):
    res     = maps[cv, st]
    bc      = res[0]
    X, Y    = np.meshgrid(bc, bc)
    cnt     = maps[cv, 'mean'][2]                               # pair counts (not the significant counts)
    fig, axes = plt.subplots(3, len(deltaoris), figsize=panel_figsize(len(deltaoris), 3), squeeze=False)
    for io, dori in enumerate(deltaoris):
        lab, _  = session_mean_map(res[1][io, :, :, :, 0, 0, 0], cnt[io, :, :, :, 0, 0, 0], min_counts=MIN_COUNTS,
                                   gaussian_sigma=params['gaussian_sigma'])
        unl, _  = session_mean_map(res[1][io, :, :, :, 0, 0, 1], cnt[io, :, :, :, 0, 0, 1], min_counts=MIN_COUNTS,
                                   gaussian_sigma=params['gaussian_sigma'])
        okc     = (cnt[io, ..., 0, 0, 0] >= MIN_COUNTS) & (cnt[io, ..., 0, 0, 1] >= MIN_COUNTS)
        dif, _  = session_mean_map(np.where(okc, res[1][io, ..., 0, 0, 0] - res[1][io, ..., 0, 0, 1], np.nan),
                                   np.where(okc, MIN_COUNTS, 0), min_counts=MIN_COUNTS, gaussian_sigma=params['gaussian_sigma'])
        both    = np.concatenate([lab[np.isfinite(lab)], unl[np.isfinite(unl)]])
        vmin, vmax = np.percentile(both, [2, 98]) if len(both) else (0, 1)
        dlim    = np.nanpercentile(np.abs(dif), 98) if np.isfinite(dif).any() else 1
        for row, (data, title, kw) in enumerate([(lab, 'lab', dict(vmin=vmin, vmax=vmax, cmap=cmaps[st])),
                                                 (unl, 'unl', dict(vmin=vmin, vmax=vmax, cmap=cmaps[st])),
                                                 (dif, 'lab - unl', dict(vmin=-dlim, vmax=dlim, cmap='RdBu_r'))]):
            ax  = axes[row, io]
            pc  = ax.pcolor(X, Y, data, **kw)
            ax.set_facecolor('grey')
            ax.set_xlim(-50, 50)
            ax.set_ylim(-50, 50)
            ax.set_aspect('equal')
            for rr in params['deltarf_surround']:
                ax.add_patch(plt.Circle((0, 0), rr, color='white', fill=False, linestyle='--', linewidth=0.4))
            ax.set_title('%s, Δori %g' % (title, dori), fontsize=6)
            if io == len(deltaoris) - 1:
                fig.colorbar(pc, ax=ax, fraction=0.046)
            if io == 0:
                ax.set_ylabel(u'Δ deg motion axis')
            if row == 2:
                ax.set_xlabel(u'Δ deg collinear')
    fig.suptitle('%s, GR %s, %s (n=%d sessions)' % (SRCLABEL, cv, STATLABEL[st], len(sessions)), fontsize=7)
    fig.tight_layout()
    my_savefig(fig, savedir, 'Maps_lab_unl_deltaori_%s_%s' % (st, cv))

for cv in CORR_VARIANTS:
    for st in statistics:
        plot_lab_unl_maps(cv, st)


#%% 2. Offset model fits per session, Δori group and statistic
def session_pairs(ses, cv):
    """Labeled- and unlabeled-source pairs of AREAPAIR with corr, significance indicators, Δori and the label."""
    P   = {}
    sigpos, signeg = corr_sign_masks(ses, cv)
    for pp, isl in (('lab-unl', True), ('unl-unl', False)):
        d   = extract_pairs(ses, AREAPAIR, projpair=pp, corr_type=cv, rf_type=params['rf_type'], r2_thr=R2_THR,
                            tuned_thr=TUNED_THR, rmax=redges[-1])
        d['posf'], d['negf'] = sigpos[d['src'], d['tgt']].astype(float), signeg[d['src'], d['tgt']].astype(float)
        d['lab'] = np.full(len(d['r']), isl)
        P[pp]   = d
    return {k: np.concatenate([P['lab-unl'][k], P['unl-unl'][k]]) for k in P['lab-unl']}

groups      = {**GROUPS, **{'Δori %g' % d: (d, d) for d in deltaoris}}
rows        = []
for cv in CORR_VARIANTS:
    for ses in sessions:
        P   = session_pairs(ses, cv)
        for g, rng_ in groups.items():
            sel     = np.ones(len(P['r']), bool) if rng_ is None else (P['dori'] >= rng_[0]) & (P['dori'] <= rng_[1])
            nlab    = int(np.sum(sel & P['lab']))
            nlabn   = len(np.unique(P['src'][sel & P['lab']]))
            if nlab < MIN_LAB_PAIRS or nlabn < MIN_NCELLS:
                continue
            for st in statistics:
                y   = P['corr'] if st == 'mean' else P[st]
                fit = fit_offset_model(P['r'][sel], P['theta'][sel], y[sel], P['lab'][sel], redges, weights=P['w'][sel],
                                       min_counts=MIN_COUNTS)
                rows += [dict(corr=cv, session_id=ses.session_id, group=g, stat=st, term=k, value=v, n_lab_pairs=nlab,
                              n_lab_neurons=nlabn, unl_level=np.nanmean(y[sel & ~P['lab']]))
                         for k, v in fit['offsets'].items()]
    print(cv, 'done')
off         = pd.DataFrame(rows)
off.to_csv(os.path.join(savedir, 'Offsets_per_session.csv'), index=False)

tests       = []
for (cv, g, st, k), d in off.groupby(['corr', 'group', 'stat', 'term'], sort=False):
    x       = d['value'].dropna()
    t, p    = stats.ttest_1samp(x, 0) if len(x) > 2 else (np.nan, np.nan)
    tests.append(dict(corr=cv, group=g, stat=st, term=k, nses=len(x), mean=x.mean(), sem=x.sem(), t=t, p=p,
                      unl_level=d['unl_level'].mean(), median_lab_neurons=d['n_lab_neurons'].median()))
tests       = pd.DataFrame(tests)
tests.to_csv(os.path.join(savedir, 'Offsets_tests.csv'), index=False)
pd.set_option('display.width', 250)
print(tests[tests['group'].isin(GROUPS)].round(5).to_string(index=False))


#%% Figure: offsets (mean +- SEM over sessions, sessions as dots; * p < 0.05 uncorrected), rows = statistic, columns =
# Δori group; one figure per correlation variant
for cv in CORR_VARIANTS:
    fig, axes = plt.subplots(len(statistics), len(GROUPS), figsize=panel_figsize(len(GROUPS), len(statistics)),
                             squeeze=False, sharey='row')
    xs  = np.arange(len(OFFSET_TERMS))
    for i_s, st in enumerate(statistics):
        for ig, g in enumerate(GROUPS):
            ax  = axes[i_s, ig]
            for ik, k in enumerate(OFFSET_TERMS):
                d   = off[(off['corr'] == cv) & (off['group'] == g) & (off['stat'] == st) & (off['term'] == k)]['value']
                ax.scatter(np.full(len(d), ik) + np.random.default_rng(ik).uniform(-0.15, 0.15, len(d)), d, s=3,
                           color='grey', alpha=0.6, linewidths=0)
                tr  = tests[(tests['corr'] == cv) & (tests['group'] == g) & (tests['stat'] == st) & (tests['term'] == k)]
                if len(tr):
                    tr = tr.iloc[0]
                    ax.errorbar(ik, tr['mean'], yerr=tr['sem'], fmt='o', color='k', markersize=3, capsize=2)
                    if tr['p'] < 0.05:
                        ax.text(ik, tr['mean'] + tr['sem'], '*' if tr['p'] >= 0.01 else '**', ha='center', va='bottom')
            ax.axhline(0, color='k', linewidth=0.4)
            ax.set_xticks(xs, [TERMLABEL[k] for k in OFFSET_TERMS], rotation=45, ha='right', fontsize=5)
            n   = tests[(tests['corr'] == cv) & (tests['group'] == g) & (tests['stat'] == st)]['nses'].max()
            ax.set_title('%s, %s (n=%s)' % (STATLABEL[st], g, n), fontsize=6)
            if ig == 0:
                ax.set_ylabel('lab - unl offset\n(%s)' % ('corr.' if st == 'mean' else 'fraction'))
    fig.suptitle('Offset model, %s, GR %s' % (SRCLABEL, cv), fontsize=7)
    fig.tight_layout()
    my_savefig(fig, savedir, 'Offsets_%s' % cv)


#%% Figure: the offsets of the mean correlation per Δori value (the harmonic terms are expected to vary with Δori)
for cv in CORR_VARIANTS:
    fig, axes = plt.subplots(1, len(OFFSET_TERMS), figsize=panel_figsize(len(OFFSET_TERMS), 1), squeeze=False)
    for ik, k in enumerate(OFFSET_TERMS):
        ax  = axes[0, ik]
        tr  = tests[(tests['corr'] == cv) & (tests['stat'] == 'mean') & (tests['term'] == k)
                    & tests['group'].str.startswith('Δori')]
        xd  = tr['group'].str.replace('Δori ', '').astype(float).to_numpy()
        ax.errorbar(xd, tr['mean'], yerr=tr['sem'], color='k', marker='o', markersize=3, capsize=2)
        for x, m, s_, p in zip(xd, tr['mean'], tr['sem'], tr['p']):
            if p < 0.05:
                ax.text(x, m + s_, '*', ha='center', va='bottom')
        ax.axhline(0, color='k', linewidth=0.4, linestyle=':')
        ax.set_xticks(deltaoris)
        ax.set_xlabel('Δ pref. ori (deg)')
        ax.set_title(TERMLABEL[k].replace('\n', ' '), fontsize=6)
        if ik == 0:
            ax.set_ylabel('lab - unl offset (corr.)')
    fig.suptitle('%s, GR %s, mean correlation' % (SRCLABEL, cv), fontsize=7)
    fig.tight_layout()
    my_savefig(fig, savedir, 'Offsets_mean_per_deltaori_%s' % cv)

# %%
