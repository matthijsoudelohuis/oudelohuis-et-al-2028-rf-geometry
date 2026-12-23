# -*- coding: utf-8 -*-
"""
How does the removal of shared variability change the GR within-area geometry (06e: the iso-tuned perpendicular /
motion-axis enhancement of the k = 0 maps disappears at k = 1, and the k0 - k1 maps show that FA mode 1 carries it)?
Variants of the GR noise correlations (per direction, then averaged; corr_lib.compute_noise_corr_fa), per area:
  k0         no removal (= 01b noise_corr)
  k1_cond    first FA mode per area fitted and removed per direction (= 01b noise_corr_FA): loadings may differ
             between stimulus directions (e.g. follow each neuron's response to that direction)
  k1_pooled  one FA per area on the residuals of all directions together: one stimulus-independent set of loadings
             (= 01b noise_corr_FApool)
  popmean    the area's population-mean activity regressed out per direction (one regressor, a gain proxy with no
             fitted loading pattern; coefficients per neuron and direction)
  k3_cond    first three FA modes per direction
If k1_pooled keeps the stripe, the removed structure is stimulus-direction specific (loadings that change with the
stimulus); if popmean removes it too, a simple shared gain produces it (no fitted spatial loading pattern needed).
k0, k1_cond and k1_pooled are loaded from 01b (within-area blocks; the FA is per area, so identical to fitting each
area separately); popmean and k3_cond are computed here per session and area (V1, PM separately) and cached in
store/ (with the cell_ids, checked on load). Then rotated ΔRF maps per Δori and harmonic surround terms per variant
(same pair filters as 06e).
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
from rfgeometry.utils.corr_lib import bin_corr_deltarf_ses, compute_noise_corr_fa, session_mean_map
from rfgeometry.utils.geom_lib import fit_harmonic_sessions
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

savedir     = pipeline_dir('06o_fa_scope', 'out')
resultdir   = pipeline_dir('06o_fa_scope', 'store')
AREAS       = ['V1', 'PM']
VARIANTS    = ['k0', 'k1_cond', 'k1_pooled', 'popmean', 'k3_cond']
VLABEL      = {'k0': 'k0', 'k1_cond': 'k1 per direction', 'k1_pooled': 'k1 pooled', 'popmean': 'pop. mean regressed',
               'k3_cond': 'k3 per direction'}
TUNED_THR   = 0.025                     # local override of params['tuned_thr'] (tuning_var, as 06e)
redges      = np.arange(0, 55, 5)


FIELDS_01B  = {'k0': 'noise_corr', 'k1_cond': 'noise_corr_FA', 'k1_pooled': 'noise_corr_FApool'}  # loaded from 01b
COMPUTED    = [v for v in VARIANTS if v not in FIELDS_01B]                                         # computed here


def compute_variants(ses, area):
    iA      = np.where(ses.celldata['roi_name'] == area)[0]
    sub     = type('S', (), {})()
    sub.trialdata, sub.respmat = ses.trialdata, np.asarray(ses.respmat, dtype=float)[iA]
    sub.celldata = ses.celldata.iloc[iA].reset_index(drop=True)
    Xz      = (sub.respmat - sub.respmat.mean(1, keepdims=True)) / (sub.respmat.std(1, keepdims=True) + 1e-12)
    popm    = Xz.mean(axis=0)[:, None]                                  # population-mean activity per trial
    out     = {'popmean': compute_noise_corr_fa(sub, 'GR', n_components=0, regressors=popm),
               'k3_cond': compute_noise_corr_fa(sub, 'GR', n_components=3)}
    return iA, {k: v.astype(np.float16) for k, v in out.items()}


#%% Load GR with k0, k1_cond and k1_pooled from 01b, compute (or load cached) the other variants per session and
# area, attach all as full N x N matrices (within-area blocks only)
sessions, nSessions = load_dataset('dataset_GR_%s_2_all' % params['calciumversion'])
sessions            = load_pairwise(sessions, protocol='GR', corr_fields=list(FIELDS_01B.values()),
                                    pair_fields=['delta_pref', 'distmat_xy'], sign=False)
for ses in sessions:
    N       = len(ses.celldata)
    cell_id = ses.celldata['cell_id'].to_numpy().astype(str)
    full    = {v: np.full((N, N), np.nan, dtype=np.float32) for v in VARIANTS}
    for area in AREAS:
        fn  = os.path.join(resultdir, '%s_%s_%s.npz' % (ses.session_id, area, params['calciumversion']))
        if os.path.exists(fn):
            d   = np.load(fn)
            iA  = d['idx']
            if 'cell_id' not in d.files or not np.array_equal(d['cell_id'], cell_id[iA]) \
                    or not all(v in d.files for v in COMPUTED):
                d = None        # cache from an older dataset or version of this script: recompute
        if not os.path.exists(fn) or d is None:
            iA, d = compute_variants(ses, area)
            np.savez(fn, idx=iA, cell_id=cell_id[iA], **d)
        blk = np.ix_(iA, iA)
        for v in COMPUTED:
            full[v][blk] = d[v]
        for v, f in FIELDS_01B.items():
            full[v][blk] = getattr(ses, f)[blk]
    for f in FIELDS_01B.values():
        delattr(ses, f)
    for v in VARIANTS:
        setattr(ses, 'nc_' + v, full[v])
    del ses.respmat
    print(ses.session_id, ' '.join('%s %.4f' % (v, np.nanmean(full[v])) for v in VARIANTS))
deltaoris   = np.unique(sessions[0].delta_pref[~np.isnan(sessions[0].delta_pref)])
areapairs   = ['V1-V1', 'PM-PM']


#%% Maps per Δori and harmonic fits per variant
binkwargs   = dict(areapairs=areapairs, layerpairs=' ', projpairs=' ', binresolution=params['binresolution'],
                   rotate_prefori=True, r2_thr=params['r2_thr'], rf_type=params['rf_type'], tuned_thr=TUNED_THR)
res, hres   = {}, {}
for v in VARIANTS:
    res[v]  = bin_corr_deltarf_ses(sessions, deltaoris=deltaoris, method='mean', corr_type='nc_' + v, **binkwargs)
    hres[v] = fit_harmonic_sessions(sessions, areapairs, deltaoris, redges, corr_type='nc_' + v,
                                    rf_type=params['rf_type'], r2_thr=params['r2_thr'], tuned_thr=TUNED_THR)


#%% Figure: maps per area pair, rows = variants, columns = Δori
# scale 'row': one color scale per variant (row); 'map': each map its own scale (shows the shape, not the level)
bc          = res['k0'][0]
X, Y        = np.meshgrid(bc, bc)
for scale in ['row', 'map']:
    for iap, areapair in enumerate(areapairs):
        fig, axes = plt.subplots(len(VARIANTS), len(deltaoris), figsize=panel_figsize(len(deltaoris), len(VARIANTS)),
                                 squeeze=False)
        for iv, v in enumerate(VARIANTS):
            data    = [session_mean_map(res[v][1][io, :, :, :, iap, 0, 0], res[v][2][io, :, :, :, iap, 0, 0],
                                        min_counts=params['min_counts'], gaussian_sigma=params['gaussian_sigma'])[0]
                       for io in range(len(deltaoris))]
            allv    = np.concatenate([m[np.isfinite(m)] for m in data])
            vmin, vmax = np.percentile(allv, [2, 98])
            for io, dori in enumerate(deltaoris):
                ax  = axes[iv, io]
                if scale == 'map':
                    vmin, vmax = np.nanpercentile(data[io], [2, 98])
                pc  = ax.pcolor(X, Y, data[io], vmin=vmin, vmax=vmax, cmap='magma')
                ax.set_facecolor('grey')
                ax.set_xlim(-50, 50)
                ax.set_ylim(-50, 50)
                ax.set_aspect('equal')
                for rr in params['deltarf_surround']:
                    ax.add_patch(plt.Circle((0, 0), rr, color='white', fill=False, linestyle='--', linewidth=0.4))
                ax.set_title('%s, Δori %g' % (VLABEL[v], dori), fontsize=6)
                if io == 0:
                    ax.set_ylabel(u'Δ deg motion axis')
                if iv == len(VARIANTS) - 1:
                    ax.set_xlabel(u'Δ deg collinear')
                if scale == 'map':
                    cb = fig.colorbar(pc, ax=ax, fraction=0.046)
                    cb.ax.tick_params(labelsize=5)
            if scale == 'row':
                fig.colorbar(pc, ax=axes[iv, -1], fraction=0.046)
        fig.suptitle('%s GR noise correlations, removal of shared variability (n=%d sessions, color scale per %s)'
                     % (areapair, len(sessions), scale), fontsize=7)
        fig.tight_layout()
        my_savefig(fig, savedir, 'Maps_deltaori_variants_%s%s' % (areapair, '' if scale == 'row' else '_permap'))


#%% Figure and table: harmonic surround terms vs Δori per variant (mean +- SEM over sessions)
rc          = (redges[:-1] + redges[1:]) / 2
surr        = (rc >= params['deltarf_surround'][0]) & (rc <= params['deltarf_surround'][1])
HT          = {'perp - coll (-4/π A2, surround)': lambda h: -h['csi'],
               'ahead - behind (A1, surround)':    lambda h: h['a1'],
               'ring 0-5 deg':                     lambda h: h['fit']['ring'][:, :, 0, :],
               'ring surround':                    lambda h: np.nanmean(h['fit']['ring'][:, :, surr, :], axis=2)}
clr_v       = dict(zip(VARIANTS, ['#bbbbbb', 'k', '#2171b5', '#fd8d3c', '#6a51a3']))
rows        = []
fig, axes   = plt.subplots(len(areapairs), len(HT), figsize=panel_figsize(len(HT), len(areapairs)), squeeze=False)
for iap, areapair in enumerate(areapairs):
    for it, (lab, fn) in enumerate(HT.items()):
        ax  = axes[iap, it]
        for iv, v in enumerate(VARIANTS):
            val = fn(hres[v])[:, :, iap]
            m, se = np.nanmean(val, 1), stats.sem(val, 1, nan_policy='omit')
            p   = stats.ttest_1samp(val, 0, axis=1, nan_policy='omit')[1]
            ax.errorbar(deltaoris + (iv - 2) * 1.5, m, yerr=se, color=clr_v[v], marker='o', markersize=2.5, capsize=1.5,
                        linewidth=0.7, label=VLABEL[v])
            rows += [dict(areapair=areapair, term=lab, variant=v, dori=d, mean=m[i], sem=se[i], p=p[i])
                     for i, d in enumerate(deltaoris)]
        ax.axhline(0, color='k', linewidth=0.4, linestyle=':')
        ax.set_xticks(deltaoris)
        ax.set_xlabel('Δ pref. ori (deg)')
        ax.set_title('%s: %s' % (areapair, lab), fontsize=6, color=get_clr_area_pairs([areapair]))
axes[0, 0].legend(frameon=False, fontsize=5)
fig.tight_layout()
my_savefig(fig, savedir, 'Harmonic_terms_variants')
table       = pd.DataFrame(rows)
table.to_csv(os.path.join(savedir, 'Harmonic_terms_variants.csv'), index=False)
pd.set_option('display.width', 250)
print(table[table['term'].str.startswith('perp')].round(5).to_string(index=False))

# %%
