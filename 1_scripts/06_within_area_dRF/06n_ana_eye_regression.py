# -*- coding: utf-8 -*-
"""
Eye-movement control for the GR within-V1 geometry: do the rotated ΔRF maps of V1-V1 noise correlations (06e) change
when the pupil x, y position is regressed out of the trial responses? Correlations from 06m_run_eye_regression
(variants k0, k0_eye, k1, k1_eye, k1_eyeshuf on the same trials; see there). Same pair selection and rotation as 06e
(RF fit r2 > params['r2_thr'], tuning_var > TUNED_THR, rotation by the source's preferred direction).
Reasoning: for drifting gratings eye movements shift the stimulus relative to the RFs mainly along the motion axis
(the grating is invariant along the bar axis), so an eye-driven artefact would appear as perpendicular (motion-axis)
structure; the collinear axis is the clean reference.
Sections: diagnostics (variance of the residuals explained by the pupil), maps per variant for co-tuned (Δori <=
22.5) and orthogonal (>= 67.5) pairs, sector CSI per variant (paired vs k1), harmonic surround terms per Δori
(perpendicular enhancement = -4/π A2, ahead/behind A1) with paired eye - no-eye differences across sessions.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.corr_lib import bin_corr_deltarf_ses, collinear_selectivity_index, session_mean_map
from rfgeometry.utils.geom_lib import fit_harmonic_sessions
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

savedir     = pipeline_dir('06n_ana_eye_regression', 'out')
rundir      = pipeline_dir('06m_run_eye_regression', 'store', create=False)

AREA        = 'V1'
areapairs   = ['V1-V1']
VARIANTS    = ['k0', 'k0_eye', 'k1', 'k1_eye', 'k1_eyeshuf']
VLABEL      = {'k0': 'raw', 'k0_eye': 'pupil x,y regressed', 'k1': 'FA mode 1 removed',
               'k1_eye': 'pupil x,y regressed + FA 1', 'k1_eyeshuf': 'shuffled pupil + FA 1'}
COMPARE     = [('k0_eye', 'k0'), ('k1_eye', 'k1'), ('k1_eyeshuf', 'k1'), ('k1_eye', 'k1_eyeshuf')]
TUNED_THR   = 0.025                         # local override of params['tuned_thr'] (tuning_var, as 06e)
dori_groups = {'co-tuned': [0, 22.5], 'orthogonal': [67.5, 90]}
redges      = np.arange(0, 55, 5)
rcent       = (redges[:-1] + redges[1:]) / 2


#%% Load GR (RFs, tuning, pair geometry), keep V1 neurons, attach the 06m correlations
sessions, nSessions = load_dataset('dataset_GR_%s_2_all' % params['calciumversion'])
sessions            = load_pairwise(sessions, protocol='GR', corr_fields=[], pair_fields=['delta_pref', 'distmat_xy'],
                                    sign=False)
keep, r2rows = [], []
for ses in sessions:
    fn  = os.path.join(rundir, '%s_%s.npz' % (ses.session_id, params['calciumversion']))
    if not os.path.exists(fn):
        print('%s: no 06m result (no pupil data, or run 06m_run_eye_regression.py)' % ses.session_id)
        continue
    d   = np.load(fn)
    iv1 = np.where(ses.celldata['roi_name'] == AREA)[0]
    assert np.array_equal(d['cell_id'], ses.celldata['cell_id'].to_numpy()[iv1].astype(str)), ses.session_id
    for attr in ['distmat_xy', 'delta_pref', 'delta_pref_ori', 'delta_pref_dir', 'distmat_xyz', 'distmat_rf']:
        if hasattr(ses, attr):
            setattr(ses, attr, np.asarray(getattr(ses, attr))[np.ix_(iv1, iv1)])
    ses.celldata = ses.celldata.iloc[iv1].reset_index(drop=True)
    for attr in ['respmat', 'calciumdata']:
        if hasattr(ses, attr):
            delattr(ses, attr)
    for v in VARIANTS:
        setattr(ses, 'nc_' + v, d[v].astype(np.float32))
    r2rows.append(pd.DataFrame({'session_id': ses.session_id, 'pupil_r2': d['pupil_r2']}))
    keep.append(ses)
sessions    = keep
session_ids = [ses.session_id for ses in sessions]
print('%d GR sessions with pupil data' % len(sessions))
deltaoris   = np.unique(sessions[0].delta_pref[~np.isnan(sessions[0].delta_pref)])


#%% Diagnostics: residual variance explained by pupil x, y per neuron (within direction), per session
r2      = pd.concat(r2rows)
fig, ax = plt.subplots(1, 1, figsize=panel_figsize(1, 1))
med     = r2.groupby('session_id')['pupil_r2'].median()
p90     = r2.groupby('session_id')['pupil_r2'].quantile(0.9)
ax.scatter(np.arange(len(med)), med, s=6, color='k', label='median')
ax.scatter(np.arange(len(p90)), p90, s=6, color='grey', label='90th perc.')
ax.axhline(2 / 200, color='k', linestyle=':', linewidth=0.5)     # expected R² of 2 random regressors, ~200 trials
ax.set_xlabel('Session')
ax.set_ylabel('Residual var. explained\nby pupil x, y (R²)')
ax.legend(frameon=False, fontsize=5)
fig.tight_layout()
my_savefig(fig, savedir, 'Pupil_r2_neurons')
print(r2.groupby('session_id')['pupil_r2'].describe().round(4))


#%% Bin the rotated ΔRF maps and the surround sector CSI per variant (co-tuned / orthogonal, and per Δori)
binkwargs   = dict(areapairs=areapairs, layerpairs=' ', projpairs=' ', binresolution=params['binresolution'],
                   rotate_prefori=True, r2_thr=params['r2_thr'], rf_type=params['rf_type'], tuned_thr=TUNED_THR)
grp, dori, hres = {}, {}, {}
for v in VARIANTS:
    grp[v]  = bin_corr_deltarf_ses(sessions, deltaoris=list(dori_groups.values()), method='mean', corr_type='nc_' + v,
                                   **binkwargs)
    dori[v] = bin_corr_deltarf_ses(sessions, deltaoris=deltaoris, method='mean', corr_type='nc_' + v, **binkwargs)
    hres[v] = fit_harmonic_sessions(sessions, areapairs, deltaoris, redges, corr_type='nc_' + v,
                                    rf_type=params['rf_type'], r2_thr=params['r2_thr'], tuned_thr=TUNED_THR)
bincenters_2d, bincenters_angle = grp['k1'][0], grp['k1'][10]


#%% Maps: rows = variants, columns = co-tuned / orthogonal; color scale per map (the levels differ between k0 and k1)
X, Y = np.meshgrid(bincenters_2d, bincenters_2d)
fig, axes = plt.subplots(len(VARIANTS), len(dori_groups), figsize=panel_figsize(len(dori_groups), len(VARIANTS)),
                         squeeze=False)
for iv, v in enumerate(VARIANTS):
    for ig, g in enumerate(dori_groups):
        data, _ = session_mean_map(grp[v][1][ig, :, :, :, 0, 0, 0], grp[v][2][ig, :, :, :, 0, 0, 0],
                                   min_counts=params['min_counts'], gaussian_sigma=params['gaussian_sigma'])
        ax  = axes[iv, ig]
        vmin, vmax = np.nanpercentile(data, [2, 98])
        pc  = ax.pcolor(X, Y, data, vmin=vmin, vmax=vmax, cmap='magma')
        ax.set_facecolor('grey')
        ax.set_xlim(-50, 50)
        ax.set_ylim(-50, 50)
        ax.set_aspect('equal')
        for rr in params['deltarf_surround']:
            ax.add_patch(plt.Circle((0, 0), rr, color='white', fill=False, linestyle='--', linewidth=0.5))
        ax.set_title('%s, %s' % (VLABEL[v], g), fontsize=6)
        ax.set_xlabel(u'Δ deg collinear')
        ax.set_ylabel(u'Δ deg motion axis')
        fig.colorbar(pc, ax=ax, fraction=0.046)
fig.suptitle('GR V1-V1 noise correlations, eye regression (n=%d sessions)' % len(sessions), fontsize=7)
fig.tight_layout()
my_savefig(fig, savedir, 'Eye_regression_maps_V1')


#%% Surround sector CSI (collinear - perpendicular) per variant, co-tuned and orthogonal; paired comparisons
csi = {v: collinear_selectivity_index(grp[v][8], bincenters_angle, grp[v][9], axis=2)[:, :, 0, 0, 0] for v in VARIANTS}
rows = []
for ig, g in enumerate(dori_groups):
    for v in VARIANTS:
        c   = csi[v][ig]
        ok  = np.isfinite(c)
        t, p = stats.ttest_1samp(c[ok], 0)
        rows.append(dict(group=g, variant=v, comparison='vs 0', nses=ok.sum(), mean=c[ok].mean(), sem=stats.sem(c[ok]),
                         t=t, p=p))
    for a, b in COMPARE:
        d   = csi[a][ig] - csi[b][ig]
        ok  = np.isfinite(d)
        t, p = stats.ttest_1samp(d[ok], 0)
        rows.append(dict(group=g, variant=a, comparison='minus %s' % b, nses=ok.sum(), mean=d[ok].mean(),
                         sem=stats.sem(d[ok]), t=t, p=p))
csi_table = pd.DataFrame(rows)
csi_table.to_csv(os.path.join(savedir, 'Eye_regression_sector_CSI.csv'), index=False)
pd.set_option('display.width', 250)
print(csi_table.round(5).to_string(index=False))

fig, axes = plt.subplots(1, len(dori_groups), figsize=panel_figsize(len(dori_groups), 1), squeeze=False)
for ig, g in enumerate(dori_groups):
    ax  = axes[0, ig]
    M   = np.stack([csi[v][ig] for v in VARIANTS], axis=1)
    ax.plot(np.arange(len(VARIANTS)), M.T, color='grey', linewidth=0.3, alpha=0.5)
    ax.errorbar(np.arange(len(VARIANTS)), np.nanmean(M, 0), yerr=stats.sem(M, 0, nan_policy='omit'), color='k',
                marker='o', markersize=3, capsize=2)
    ax.axhline(0, color='k', linestyle=':', linewidth=0.5)
    ax.set_xticks(np.arange(len(VARIANTS)), [VLABEL[v] for v in VARIANTS], rotation=45, ha='right', fontsize=5)
    ax.set_ylabel('Collinear - perpendicular\n(surround, corr.)')
    ax.set_title('V1-V1 %s' % g)
fig.tight_layout()
my_savefig(fig, savedir, 'Eye_regression_sector_CSI')


#%% Harmonic surround terms per Δori and variant: perpendicular enhancement (-4/π A2) and ahead/behind (A1),
# eye - no-eye differences per session (k0_eye - k0, k1_eye - k1) and the shuffle control
TERMS   = {'perp_enh': (lambda h: -h['csi'], 'Perpendicular - collinear\n(-4/π A2, surround)'),
           'a1':       (lambda h: h['a1'], 'Ahead - behind (A1, surround)')}
hrows   = []
fig, axes = plt.subplots(1, len(TERMS), figsize=panel_figsize(len(TERMS), 1), squeeze=False)
clrs_v  = dict(zip(VARIANTS, ['#bbbbbb', '#666666', '#9ecae1', '#08519c', '#fd8d3c']))
for it, (term, (fn, lab)) in enumerate(TERMS.items()):
    ax  = axes[0, it]
    for v in VARIANTS:
        val = fn(hres[v])[:, :, 0]                             # (deltaoris, sessions)
        ax.errorbar(deltaoris + (VARIANTS.index(v) - 2) * 1.2, np.nanmean(val, 1), yerr=stats.sem(val, 1, nan_policy='omit'),
                    color=clrs_v[v], marker='o', markersize=2.5, capsize=1.5, linewidth=0.7, label=VLABEL[v])
        for io, d in enumerate(deltaoris):
            for ises, sid in enumerate(session_ids):
                hrows.append(dict(term=term, variant=v, dori=d, session_id=sid, value=val[io, ises]))
    ax.axhline(0, color='k', linestyle=':', linewidth=0.5)
    ax.set_xticks(deltaoris)
    ax.set_xlabel('Δ pref. ori (deg)')
    ax.set_ylabel(lab)
axes[0, 0].legend(frameon=False, fontsize=5)
fig.tight_layout()
my_savefig(fig, savedir, 'Eye_regression_harmonic_deltaori')

H       = pd.DataFrame(hrows)
H.to_csv(os.path.join(savedir, 'Eye_regression_harmonic_sessions.csv'), index=False)
rows    = []
for (term, d), g in H.groupby(['term', 'dori']):
    P   = g.pivot(index='session_id', columns='variant', values='value')
    for v in VARIANTS:
        x   = P[v].dropna()
        t, p = stats.ttest_1samp(x, 0) if len(x) > 2 else (np.nan, np.nan)
        rows.append(dict(term=term, dori=d, comparison=v, nses=len(x), mean=x.mean(), sem=x.sem(), t=t, p=p))
    for a, b in COMPARE:
        x   = (P[a] - P[b]).dropna()
        t, p = stats.ttest_1samp(x, 0) if len(x) > 2 else (np.nan, np.nan)
        rows.append(dict(term=term, dori=d, comparison='%s - %s' % (a, b), nses=len(x), mean=x.mean(), sem=x.sem(),
                         t=t, p=p, ratio=(P[a].mean() / P[b].mean())))
htable  = pd.DataFrame(rows)
htable.to_csv(os.path.join(savedir, 'Eye_regression_harmonic_tests.csv'), index=False)
print(htable.round(5).to_string(index=False))

# %%
