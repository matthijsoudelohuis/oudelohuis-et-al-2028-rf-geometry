# -*- coding: utf-8 -*-
"""
Statistics and figures of 06u_run_screenref_maps: screen-referenced, preference-group-averaged collinear selectivity
(the construction of Marques et al. 2018, geom_lib.screenref_sessions) within area, V1-V1 and PM-PM, SP (trace
correlations) and GR (noise correlations), k = 0 and k = 1.
    1. synthetic validation of the variants (no data needed): level by preference (composition confound),
       anisotropy fixed to the screen, true collinear structure
    2. CSI per variant: session mean +- SEM, Wilcoxon signed-rank vs 0, screenref vs the preference-permutation null
    3. figures: CSI per variant (sector and harmonic, surround and 15-30 deg), session-mean maps per variant
Variants: 'pooled' (all tuned-source pairs in one rotated map, as 06d/06e), 'pooled_ref' (minus the untuned reference in
the same screen bin), 'groupavg' (CSI per preference group, fixed group weights), 'screenref' (both: Marques et al.).
"""

#%% ###################################################
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, ttest_1samp

from rfgeometry.utils.geom_lib import (screenref_pairs, group_weighted_csi, fit_harmonic, harmonic_csi, rotate_pairs,
                                       SCREENREF_VARIANTS)
from rfgeometry.utils.plot_lib import *
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir     = pipeline_dir('06v_ana_screenref_maps', 'out')
storefile   = os.path.join(pipeline_dir('06u_run_screenref_maps', 'store'), 'screenref_%s.pkl' % params['calciumversion'])

MEASURES    = ['sector', 'harmonic']
VARCOLORS   = dict(zip(SCREENREF_VARIANTS, ['#888888', '#5a9bd4', '#e3a33b', '#7b3294']))

#%% 1. Synthetic validation: which variant removes which confound?
# RF sampling elongated in azimuth as in V1 (~94% of surround pairs separated mainly in azimuth), preference groups of
# unequal size; tuned sources half of the neurons, the other half is the reference. Scenarios (added to noise):
#   A  correlation level depends on the source's preference (cos 2 pref), no angular structure  -> CSI should be 0
#   B  anisotropy fixed to the screen (cos 2 phi), the same for tuned and untuned sources      -> CSI should be 0
#   C  true collinear enhancement 0.01 cos 2(angle to the bar axis), tuned sources only        -> CSI ~ 4/pi 0.01
rng         = np.random.default_rng(1)
N           = 1200
az, el      = rng.uniform(-50, 50, N), rng.uniform(-12, 12, N)
pref        = rng.choice(np.arange(8) * 22.5, N, p=np.array([1, 1, 1, 1.5, 2, 1.5, 1, 1]) / 10)
tuned       = rng.random(N) < 0.5
src, tgt    = np.nonzero(~np.eye(N, dtype=bool))
d_az, d_el  = az[tgt] - az[src], el[tgt] - el[src]
keep        = np.hypot(d_az, d_el) < 75
src, tgt, d_az, d_el = src[keep], tgt[keep], d_az[keep], d_el[keep]
w           = np.full(len(src), 0.5)
phi         = np.arctan2(d_el, d_az)
ps          = np.deg2rad(pref[src])
noise       = rng.normal(0, 0.02, len(src))
scen        = {'A level by pref': 0.01 * np.cos(2 * ps) * tuned[src],
               'B screen anisotropy': 0.01 * np.cos(2 * phi),
               'C true collinear': 0.01 * np.cos(2 * (phi + ps)) * tuned[src]}    # bar axis at -pref on the screen
rows        = []
for name, c in scen.items():
    out     = screenref_pairs(d_az, d_el, c + noise, w, pref[src], src, tuned[src], ~tuned[src], maps=False)
    for v in SCREENREF_VARIANTS:
        rows.append(dict(scenario=name, variant=v, sector=out[v][0][0, 0], harmonic=out[v][0][1, 0]))
synth       = pd.DataFrame(rows)
print('expected: A 0, B 0, C %.4f (4/pi * 0.01)' % (4 / np.pi * 0.01))
print(synth.pivot(index='variant', columns='scenario', values=['sector', 'harmonic']).round(4))
synth.to_csv(os.path.join(savedir, 'synthetic_validation.csv'), index=False)

fig, axes   = plt.subplots(1, 3, figsize=panel_figsize(3, 1), sharey=True)
for ax, name in zip(axes, scen):
    d       = synth[synth['scenario'] == name]
    for iv, v in enumerate(SCREENREF_VARIANTS):
        ax.bar(iv - 0.2, d.loc[d['variant'] == v, 'sector'].iloc[0], 0.4, color=VARCOLORS[v], alpha=0.5)
        ax.bar(iv + 0.2, d.loc[d['variant'] == v, 'harmonic'].iloc[0], 0.4, color=VARCOLORS[v])
    ax.axhline(0, color='k', lw=0.5)
    if name.startswith('C'):
        ax.axhline(4 / np.pi * 0.01, color='k', ls=':', lw=0.6)
    ax.set_xticks(range(len(SCREENREF_VARIANTS)), SCREENREF_VARIANTS, rotation=45, ha='right')
    ax.set_title(name)
axes[0].set_ylabel('CSI (light: sector, dark: harmonic)')
plt.tight_layout()
my_savefig(fig, savedir, 'synthetic_validation')

#%% 2. Load 06u and tabulate the CSI per variant
if not os.path.exists(storefile):
    raise FileNotFoundError('%s missing: run 06u_run_screenref_maps first' % storefile)
with open(storefile, 'rb') as f:
    store   = pickle.load(f)
results, areapairs, ranges = store['results'], store['areapairs'], store['ranges']
rangelabels = ['%d-%d' % tuple(r) for r in ranges]

def kname(cf):
    return 'k1' if cf.endswith('_FA') else 'k0'

rows        = []
for (protocol, cf), res in results.items():
    for iap, ap in enumerate(areapairs):
        for im, meas in enumerate(MEASURES):
            for ir, rl in enumerate(rangelabels):
                for v in SCREENREF_VARIANTS:
                    x       = res['csi'][v][:, iap, im, ir]
                    x       = x[np.isfinite(x)]
                    row     = dict(protocol=protocol, k=kname(cf), areapair=ap, measure=meas, range=rl, variant=v,
                                   n=len(x), mean=np.mean(x) if len(x) else np.nan,
                                   sem=np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan,
                                   p_w=wilcoxon(x).pvalue if len(x) > 4 else np.nan,
                                   p_t=ttest_1samp(x, 0).pvalue if len(x) > 2 else np.nan, p_perm=np.nan)
                    if v == 'screenref' and res['null'].shape[0]:
                        ok      = np.isfinite(res['csi'][v][:, iap, im, ir])
                        nullm   = np.nanmean(res['null'][:, ok, iap, im, ir], axis=1)    # session mean per shuffle
                        row['null_mean'] = np.nanmean(nullm)
                        row['p_perm'] = (1 + np.sum(np.abs(nullm - np.nanmean(nullm)) >=
                                                    np.abs(row['mean'] - np.nanmean(nullm)))) / (1 + len(nullm))
                    rows.append(row)
stats       = pd.DataFrame(rows)
stats.to_csv(os.path.join(savedir, 'CSI_screenref_stats_%s.csv' % params['calciumversion']), index=False)
with pd.option_context('display.width', 200, 'display.max_rows', 500):
    print(stats[stats['range'] == rangelabels[0]].drop(columns='range').round(5).to_string(index=False))

#%% 3. CSI per variant: rows protocol x k, columns area pair x measure; surround range and the 15-30 range
for ir, rl in enumerate(rangelabels):
    keys    = list(results.keys())
    fig, axes = plt.subplots(len(keys), len(areapairs) * 2, figsize=panel_figsize(len(areapairs) * 2, len(keys)),
                             squeeze=False)
    for ik, key in enumerate(keys):
        res = results[key]
        for iap, ap in enumerate(areapairs):
            for im, meas in enumerate(MEASURES):
                ax  = axes[ik, iap * 2 + im]
                for iv, v in enumerate(SCREENREF_VARIANTS):
                    x   = res['csi'][v][:, iap, im, ir]
                    x   = x[np.isfinite(x)]
                    if not len(x):
                        continue
                    ax.scatter(iv + rng.uniform(-0.15, 0.15, len(x)), x, s=3, color=VARCOLORS[v], alpha=0.5, lw=0)
                    ax.errorbar(iv, x.mean(), x.std(ddof=1) / np.sqrt(len(x)), color='k', marker='o', ms=2.5,
                                capsize=0)
                    p   = stats.loc[(stats['protocol'] == key[0]) & (stats['k'] == kname(key[1]))
                                    & (stats['areapair'] == ap) & (stats['measure'] == meas)
                                    & (stats['range'] == rl) & (stats['variant'] == v), 'p_w'].iloc[0]
                    ax.text(iv, 1.0, '*' if p < 0.05 else 'ns', transform=ax.get_xaxis_transform(), ha='center',
                            va='top', fontsize=5)
                if res['null'].shape[0]:
                    ok      = np.isfinite(res['csi']['screenref'][:, iap, im, ir])
                    nullm   = np.nanmean(res['null'][:, ok, iap, im, ir], axis=1)
                    ax.fill_between([2.6, 3.4], *np.nanpercentile(nullm, [2.5, 97.5]), color='k', alpha=0.15, lw=0)
                ax.axhline(0, color='k', lw=0.5)
                ax.set_xticks(range(len(SCREENREF_VARIANTS)), SCREENREF_VARIANTS if ik == len(keys) - 1 else [],
                              rotation=45, ha='right')
                ax.set_title('%s %s %s | %s' % (key[0], kname(key[1]), ap, meas))
                if iap == 0 and im == 0:
                    ax.set_ylabel('CSI %s deg (corr)' % rl)
    plt.tight_layout()
    my_savefig(fig, savedir, 'CSI_screenref_variants_%s_%s' % (rl, params['calciumversion']))

#%% 4. Session-mean rotated maps per variant (V1-V1 and PM-PM). 'pooled_ref' and 'screenref' are residuals from the
# untuned reference in the same screen bin (0 = reference level). How to read them:
#   pooled, pooled_ref   composition-confounded at every |delta RF|: a bin's mean mixes preference groups in proportions
#                        that depend on the angle (far collinear bins: mainly horizontal-bar sources, far motion-axis
#                        bins: mainly vertical-bar sources, because the RF sampling is elongated in azimuth)
#   groupavg, screenref  fixed group weights, shown only where the groups present carry >= 80% of the total weight
#                        (geom_lib.group_weighted_csi, min_cover); beyond that the composition confound comes back
# The CSI (section 2-3) averages within-group CSIs and is not affected by either.
from scipy.ndimage import gaussian_filter

def smooth_mask(M, X, Y, deglim=60):
    fin     = np.isfinite(M)
    if not fin.any():
        return M
    M       = np.where(fin, gaussian_filter(np.where(fin, M, np.nanmean(M)), params['gaussian_sigma']), np.nan)
    M[np.hypot(X, Y) > deglim] = np.nan
    return M

def draw_map(ax, bc, M, ctr, title):
    lim     = np.nanpercentile(np.abs(M - ctr), 98) if np.isfinite(M).any() else 1
    pc      = ax.pcolormesh(bc, bc, M, cmap='RdBu_r', vmin=ctr - lim, vmax=ctr + lim, shading='nearest')
    for rr in params['deltarf_surround']:
        ax.add_patch(plt.Circle((0, 0), rr, fill=False, ls='--', lw=0.5, color='k'))
    ax.set_aspect('equal')
    ax.set_xlim(-60, 60)
    ax.set_ylim(-60, 60)
    ax.set_title(title)
    plt.colorbar(pc, ax=ax, fraction=0.046)

MAPTITLES   = {'pooled': 'pooled (confounded)', 'pooled_ref': 'pooled_ref (confounded)',
               'groupavg': 'groupavg (cover >= 80%)', 'screenref': 'screenref (cover >= 80%)'}
for key, res in results.items():
    bc      = res['bincenters']
    X, Y    = np.meshgrid(bc, bc)
    fig, axes = plt.subplots(len(areapairs), len(SCREENREF_VARIANTS),
                             figsize=panel_figsize(len(SCREENREF_VARIANTS), len(areapairs)), squeeze=False)
    for iap, ap in enumerate(areapairs):
        for iv, v in enumerate(SCREENREF_VARIANTS):
            M   = smooth_mask(np.nanmean(res['map'][v][:, :, :, iap], axis=0), X, Y)
            ax  = axes[iap, iv]
            draw_map(ax, bc, M, 0 if 'ref' in v else np.nanmedian(M), '%s %s' % (ap, MAPTITLES[v]))
            if iap == len(areapairs) - 1:
                ax.set_xlabel('collinear (deg)')
            if iv == 0:
                ax.set_ylabel('motion axis (deg)')
    plt.tight_layout()
    my_savefig(fig, savedir, 'Maps_screenref_%s_%s_%s' % (key[0], kname(key[1]), params['calciumversion']))

#%% 5. Per preference group: the screenref map of each group alone (session mean, rotated by the group's orientation;
# each group samples mainly one axis, so its map is sparse along the other), with the group's share of the weight.
# This is the within-group angular profile that the CSI averages.
for key, res in results.items():
    bc      = res['bincenters']
    X, Y    = np.meshgrid(bc, bc)
    mg      = res['map_g']['screenref']                                   # sessions, groups, ny, nx, areapairs
    ngr     = mg.shape[1]
    fig, axes = plt.subplots(len(areapairs), ngr, figsize=panel_figsize(ngr, len(areapairs)), squeeze=False)
    for iap, ap in enumerate(areapairs):
        share   = np.nanmean(res['group_w'][:, :, iap] / res['group_w'][:, :, iap].sum(1, keepdims=True), axis=0)
        for g in range(ngr):
            M   = smooth_mask(np.nanmean(mg[:, g, :, :, iap], axis=0), X, Y)
            ax  = axes[iap, g]
            draw_map(ax, bc, M, 0, '%s pref %.1f (w %.2f)' % (ap, g * 180 / ngr, share[g]))
            if iap == len(areapairs) - 1:
                ax.set_xlabel('collinear (deg)')
            if g == 0:
                ax.set_ylabel('motion axis (deg)')
    plt.tight_layout()
    my_savefig(fig, savedir, 'Maps_screenref_pergroup_%s_%s_%s' % (key[0], kname(key[1]), params['calciumversion']))

# %%
