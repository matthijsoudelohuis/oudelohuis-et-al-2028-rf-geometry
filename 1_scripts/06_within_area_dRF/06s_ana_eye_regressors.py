# -*- coding: utf-8 -*-
"""
Do eye movements during the gratings explain (1) the larger shared fluctuation during horizontal motion (the level
difference behind the k0 'perpendicular enhancement' composition confound, 06p/06q), (2) the per-direction tuning of
the matched - distant RF noise correlation (PM peak for horizontal motion, 06b), or (3) the harmonic anisotropy of the
iso-tuned maps (06e/06q)? Correlations from 06r_run_eye_regressors: per-trial eye regressors (pre-stimulus position,
net displacement, saccades; 06m's mean position for comparison) regressed out per direction, a within-direction
shuffle control, and trials without saccades vs a random subset of the same size; k0 and k1 (first FA mode removed).
9 GR sessions with saccade detection. Statistics across sessions (paired t-tests on per-session values).
Sections:
  A. Diagnostics: residual variance explained by each regressor set, per area (vs the shuffled regressors).
  B. Shared fluctuation of the driven V1 population, horizontal (90/270) vs vertical (0/180) motion, per variant.
  C. Matched - distant RF noise correlation per direction (06b), per variant, V1 and PM; horizontal - vertical contrast.
  D. Perpendicular enhancement of iso-tuned pairs (harmonic fit, -4/pi A2 in the surround), naive and within preferred
     orientations (strata='pref'), per variant, V1-V1 and PM-PM.
"""

#%% ###################################################
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.anova import AnovaRM

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.geom_lib import fit_harmonic_sessions
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

savedir     = pipeline_dir('06s_ana_eye_regressors', 'out')
rundir      = pipeline_dir('06r_run_eye_regressors', 'store', create=False)

AREAS       = ['V1', 'PM']
VARIANTS    = ['base', 'mean', 'pos', 'disp', 'sacc', 'full', 'fullshuf', 'nosacc', 'nosaccctrl']
VLABEL      = {'base': 'no regression', 'mean': 'mean position (06m)', 'pos': 'pre-stim position',
               'disp': 'net displacement', 'sacc': 'saccades', 'full': 'position + displ. + sacc.',
               'fullshuf': 'shuffled (full)', 'nosacc': 'trials w/o saccade', 'nosaccctrl': 'random trial subset'}
COMPARE     = [('mean', 'base'), ('pos', 'base'), ('disp', 'base'), ('sacc', 'base'), ('full', 'base'),
               ('fullshuf', 'base'), ('full', 'fullshuf'), ('nosacc', 'nosaccctrl')]
HORIZ, VERT = [90, 270], [0, 180]           # stimulus directions: horizontal motion (vertical bars), vertical motion
TUNED_THR   = 0.025                         # local override of params['tuned_thr'] (tuning_var, as 06e/06n)
redges      = np.arange(0, 55, 5)
clrs_v      = dict(zip(VARIANTS, ['#000000', '#bbbbbb', '#9ecae1', '#4292c6', '#08519c', '#6a3d9a', '#cab2d6',
                                  '#e6550d', '#fdae6b']))


def paired(a, b):
    """Paired t-test across sessions on a - b (NaN pairs dropped)."""
    d   = (np.asarray(a, float) - np.asarray(b, float))
    d   = d[np.isfinite(d)]
    t, p = stats.ttest_1samp(d, 0) if len(d) > 2 else (np.nan, np.nan)
    return dict(n=len(d), mean=d.mean() if len(d) else np.nan, sem=stats.sem(d) if len(d) > 1 else np.nan, t=t, p=p)


#%% Load the per-direction summaries and regressors of 06r
files   = sorted(glob.glob(os.path.join(rundir, '*_%s_perdir.pkl' % params['calciumversion'])))
if not files:
    raise FileNotFoundError('No 06r results in %s: run 06r_run_eye_regressors.py first' % rundir)
PD      = pd.concat([pd.read_pickle(f) for f in files], ignore_index=True)
REG     = pd.concat([pd.read_pickle(f).assign(session_id=os.path.basename(f)[:19])
                     for f in sorted(glob.glob(os.path.join(rundir, '*_regressors.pkl')))], ignore_index=True)
session_ids = sorted(PD['session_id'].unique())
REG     = REG[REG['session_id'].isin(session_ids)]
print('%d GR sessions with eye regressors' % len(session_ids))
pd.set_option('display.width', 250)


#%% A. Diagnostics: eye movements per direction and residual variance explained by each regressor set
dirs    = np.sort(REG['direction'].unique())
fig, axes = plt.subplots(1, 3, figsize=panel_figsize(3, 1))
for ax, (col, lab) in zip(axes[:2], [('dx', 'Net displacement x (px)'), ('ns', 'Saccades per trial')]):
    W   = REG.groupby(['session_id', 'direction'])[col].mean().unstack()
    ax.plot(dirs, W.to_numpy().T, color='grey', lw=0.4, alpha=0.5)
    shaded_error(dirs, W.to_numpy(), error='sem', ax=ax, color='k')
    ax.set_xticks(dirs[::4])
    ax.set_xlabel('Grating direction (deg)')
    ax.set_ylabel(lab)
ax      = axes[2]
r2      = PD[PD['variant'].isin(['mean', 'pos', 'disp', 'sacc', 'full', 'fullshuf'])]
r2      = r2.groupby(['session_id', 'variant'])[['r2_V1', 'r2_PM']].mean().reset_index()
for ia, a in enumerate(AREAS):
    W   = r2.pivot(index='session_id', columns='variant', values='r2_' + a)[['mean', 'pos', 'disp', 'sacc', 'full', 'fullshuf']]
    x   = np.arange(W.shape[1]) + (ia - 0.5) * 0.3
    ax.errorbar(x, W.mean(), yerr=W.sem(), color=get_clr_area_pairs(['V1-V1', 'PM-PM'])[ia], marker='o', ms=2.5,
                lw=0, elinewidth=0.8, capsize=1.5, label=a)
ax.set_xticks(np.arange(6), [VLABEL[v] for v in W.columns], rotation=45, ha='right', fontsize=5)
ax.set_ylabel('Residual var. explained (R²)')
ax.legend(frameon=False, fontsize=5)
sns.despine(fig=fig, top=True, right=True, offset=3)
fig.tight_layout()
my_savefig(fig, savedir, 'Eye_regressors_diagnostics')
print(r2.groupby('variant')[['r2_V1', 'r2_PM']].agg(['mean', 'sem']).round(4))
print('Trials without saccade: %.0f%% (per session %s)' % (100 * (REG['ns'] == 0).mean(),
      ', '.join('%.0f' % (100 * x) for x in REG.groupby('session_id')['ns'].apply(lambda s: (s == 0).mean()))))


#%% B. Shared fluctuation of the driven V1 population: horizontal vs vertical motion, per variant (k0)
hv      = PD.assign(hv=np.where(PD['direction'].isin(HORIZ), 'horizontal', np.where(PD['direction'].isin(VERT), 'vertical', '')))
hv      = hv[hv['hv'] != ''].groupby(['session_id', 'variant', 'hv'])['var_drv'].mean().unstack()
rows    = []
for v in VARIANTS:
    h, vv = hv.xs(v, level='variant')['horizontal'], hv.xs(v, level='variant')['vertical']
    rows.append(dict(variant=v, horizontal=h.mean(), vertical=vv.mean(), ratio=h.mean() / vv.mean(),
                     **{k + '_hv': val for k, val in paired(np.log(h), np.log(vv)).items()}))
tabB    = pd.DataFrame(rows)
tabB.to_csv(os.path.join(savedir, 'Driven_variance_horizontal_vertical.csv'), index=False)
print('Variance of the driven V1 population mean, horizontal vs vertical motion (paired t on log ratio):')
print(tabB.round(4).to_string(index=False))

fig, ax = plt.subplots(1, 1, figsize=panel_figsize(1, 1))
for iv, v in enumerate(VARIANTS):
    R   = hv.xs(v, level='variant')
    r   = R['horizontal'] / R['vertical']
    ax.scatter(np.full(len(r), iv) + np.random.default_rng(iv).uniform(-0.15, 0.15, len(r)), r, s=3, color=clrs_v[v], alpha=0.6)
    ax.errorbar(iv, r.mean(), yerr=r.sem(), color='k', marker='o', ms=2.5, capsize=1.5)
ax.axhline(1, color='k', ls=':', lw=0.5)
ax.set_xticks(np.arange(len(VARIANTS)), [VLABEL[v] for v in VARIANTS], rotation=45, ha='right', fontsize=5)
ax.set_ylabel('Driven V1 shared variance\nhorizontal / vertical motion')
sns.despine(fig=fig, top=True, right=True, offset=3)
fig.tight_layout()
my_savefig(fig, savedir, 'Driven_variance_horizontal_vertical')


#%% C. Matched - distant RF noise correlation per direction, per variant and area (06b), k0 and k1
rowsC, rowsA = [], []
for k in (0, 1):
    for a in AREAS:
        PD['md'] = PD['k%d_%s_matched' % (k, a)] - PD['k%d_%s_distant' % (k, a)]
        for v in VARIANTS:
            W   = PD[PD['variant'] == v].pivot(index='session_id', columns='direction', values='md')
            Wc  = W.dropna()
            if len(Wc) > 2:
                long = Wc.reset_index().melt(id_vars='session_id', var_name='direction', value_name='y')
                res = AnovaRM(long, depvar='y', subject='session_id', within=['direction']).fit().anova_table
                F, p = res['F Value'].iloc[0], res['Pr > F'].iloc[0]
            else:
                F, p = np.nan, np.nan
            contrast = W[HORIZ].mean(axis=1) - W[VERT].mean(axis=1)
            rowsA.append(dict(k=k, area=a, variant=v, n_ses=len(Wc), F=F, p_anova=p,
                              **{c + '_hv': val for c, val in paired(contrast, 0 * contrast).items()}))
            for sid, rr in W.iterrows():
                for d, y in rr.items():
                    rowsC.append(dict(k=k, area=a, variant=v, session_id=sid, direction=d, matched_minus_distant=y))
tabC    = pd.DataFrame(rowsC)
tabA    = pd.DataFrame(rowsA)
tabC.to_csv(os.path.join(savedir, 'Matched_distant_per_direction.csv'), index=False)
tabA.to_csv(os.path.join(savedir, 'Matched_distant_per_direction_tests.csv'), index=False)
print('Matched - distant RF per direction: ANOVA over directions and horizontal - vertical contrast')
print(tabA.round(4).to_string(index=False))

SHOW    = ['base', 'full', 'fullshuf', 'nosacc', 'nosaccctrl']
fig, axes = plt.subplots(2, len(AREAS), figsize=panel_figsize(len(AREAS), 2), sharex=True)
for k in (0, 1):
    for ia, a in enumerate(AREAS):
        ax  = axes[k, ia]
        for v in SHOW:
            W   = tabC[(tabC['k'] == k) & (tabC['area'] == a) & (tabC['variant'] == v)].pivot(
                index='session_id', columns='direction', values='matched_minus_distant')
            shaded_error(W.columns.to_numpy(float), W.to_numpy(), error='sem', ax=ax, color=clrs_v[v], label=VLABEL[v])
        ax.axhline(0, color='k', lw=0.5, ls=':')
        ax.set_title('%s, k%d' % (a, k))
        ax.set_xticks(dirs[::4])
        if k == 1:
            ax.set_xlabel('Grating direction (deg)')
        if ia == 0:
            ax.set_ylabel('Matched - distant RF\nnoise corr.')
axes[0, -1].legend(frameon=False, fontsize=5)
sns.despine(fig=fig, top=True, right=True, offset=3)
fig.tight_layout()
my_savefig(fig, savedir, 'Matched_distant_per_direction_eye_variants')


#%% D. Perpendicular enhancement of iso-tuned pairs per variant: load the averaged matrices of 06r
sessions, nSessions = load_dataset('dataset_GR_%s_2_all' % params['calciumversion'])
sessions    = [s for s in sessions if s.session_id in session_ids]
sessions    = load_pairwise(sessions, protocol='GR', corr_fields=[], pair_fields=['delta_pref', 'distmat_xy'],
                            sign=False)
for ses in sessions:
    d       = np.load(os.path.join(rundir, '%s_%s.npz' % (ses.session_id, params['calciumversion'])))
    pos     = pd.Index(ses.celldata['cell_id'].astype(str)).get_indexer(d['cell_id'])
    assert (pos >= 0).all(), ses.session_id
    for attr in ['distmat_xy', 'delta_pref', 'delta_pref_ori', 'delta_pref_dir', 'distmat_xyz', 'distmat_rf']:
        if hasattr(ses, attr):
            setattr(ses, attr, np.asarray(getattr(ses, attr))[np.ix_(pos, pos)])
    ses.celldata = ses.celldata.iloc[pos].reset_index(drop=True)
    for attr in ['respmat', 'calciumdata']:
        if hasattr(ses, attr):
            delattr(ses, attr)
    for v in VARIANTS:
        for k in (0, 1):
            setattr(ses, 'nc_%s_k%d' % (v, k), d['%s_k%d' % (v, k)].astype(np.float32))

#%% Harmonic fits (iso-tuned, Δori = 0): naive and stratified by the source's preferred orientation
areapairs   = ['V1-V1', 'PM-PM']
rowsD       = []
for v in VARIANTS:
    for k in (0, 1):
        for strata in [None, 'pref']:
            h   = fit_harmonic_sessions(sessions, areapairs, [0], redges, corr_type='nc_%s_k%d' % (v, k),
                                        rf_type=params['rf_type'], r2_thr=params['r2_thr'], tuned_thr=TUNED_THR,
                                        strata=strata)
            for iap, ap in enumerate(areapairs):
                for ises, ses in enumerate(sessions):
                    rowsD.append(dict(variant=v, k=k, fit='stratified' if strata else 'naive', areapair=ap,
                                      session_id=ses.session_id, perp_enh=-h['csi'][0, ises, iap]))
D       = pd.DataFrame(rowsD)
D.to_csv(os.path.join(savedir, 'Perp_enhancement_iso_sessions.csv'), index=False)

rows    = []
for (k, fit, ap), g in D.groupby(['k', 'fit', 'areapair']):
    P   = g.pivot(index='session_id', columns='variant', values='perp_enh')
    for v in VARIANTS:
        rows.append(dict(k=k, fit=fit, areapair=ap, comparison=v, **paired(P[v], 0 * P[v])))
    for a, b in COMPARE:
        rows.append(dict(k=k, fit=fit, areapair=ap, comparison='%s - %s' % (a, b), **paired(P[a], P[b])))
tabD    = pd.DataFrame(rows)
tabD.to_csv(os.path.join(savedir, 'Perp_enhancement_iso_tests.csv'), index=False)
print(tabD.round(5).to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=panel_figsize(2, 2), sharey='row')
for ik, k in enumerate((0, 1)):
    for iap, ap in enumerate(areapairs):
        ax  = axes[ik, iap]
        for ifit, (fit, mk) in enumerate([('naive', 'o'), ('stratified', 's')]):
            P   = D[(D['k'] == k) & (D['areapair'] == ap) & (D['fit'] == fit)].pivot(index='session_id', columns='variant',
                                                                                  values='perp_enh')[VARIANTS]
            x   = np.arange(len(VARIANTS)) + (ifit - 0.5) * 0.3
            ax.errorbar(x, P.mean(), yerr=P.sem(), color=['k', 'grey'][ifit], marker=mk, ms=2.5, lw=0,
                        elinewidth=0.8, capsize=1.5, label=fit)
        ax.axhline(0, color='k', ls=':', lw=0.5)
        ax.set_title('%s iso-tuned, k%d' % (ap, k))
        ax.set_xticks(np.arange(len(VARIANTS)), [VLABEL[v] for v in VARIANTS] if ik == 1 else [], rotation=45,
                      ha='right', fontsize=5)
        if iap == 0:
            ax.set_ylabel('Perpendicular - collinear\n(-4/π A2, surround)')
axes[0, 0].legend(frameon=False, fontsize=5)
sns.despine(fig=fig, top=True, right=True, offset=3)
fig.tight_layout()
my_savefig(fig, savedir, 'Perp_enhancement_iso_eye_variants')

# %%
