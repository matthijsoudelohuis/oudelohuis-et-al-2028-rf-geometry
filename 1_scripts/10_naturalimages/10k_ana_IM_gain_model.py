# -*- coding: utf-8 -*-
"""
Natural images (IM, 5 sessions with repeats): why do pairs with similar RF filters have higher k = 1 noise correlations
also when their RFs are far apart (10i, section 5)? From 10j (gain model, spatial scale of the filter similarity) and
10h (cross-fitted RFs, filter similarity, envelope overlap, split-half RF centers).
0. Reliability of the IM RF centers (split-half center distance) and how often 'distant' pairs are near in the other
   cross-fit direction: is |ΔRF| off?
1. Gain model: noise correlation vs filter similarity per |ΔRF| band for the repeat-trial variants of 10j: k1reg
   (additive shared mode), gain (+ the mode scaled by each neuron's image response), shuf (gain term with permuted
   images); per-session standardized slope of the noise correlation on filter similarity at matched |ΔRF| (bin
   dummies), and how much of it the gain term removes.
2. Spatial scale: is the similarity of distant-RF pairs in the coarse (low-pass) or fine part of the filters? Per
   session regression of the k1 noise correlation (10h, all trials) on the low-pass and fine parts of the cross-fitted
   cosine (10j), with |ΔRF| bin dummies, within the distant band.
Inclusion as 10i (q, r_test, explainable variance; both neurons), pairs >= params['min_dist'] um apart.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

savedir     = pipeline_dir('10k_ana_IM_gain_model', 'out')
h_dir       = pipeline_dir('10h_run_IM_rf_noisecorr', 'store')
j_dir       = pipeline_dir('10j_run_IM_gain_model', 'store')
SESSIONS    = ['LPE11495_2024_02_29', 'LPE11622_2024_03_27', 'LPE11998_2024_05_08', 'LPE12223_2024_06_11',
               'LPE13959_2025_02_24']
Q_THR, R_THR, EV_THR = 0.3, 0.15, 0.1   # as 10i
AREAPAIRS   = ['V1-V1', 'PM-PM', 'V1-PM']
BANDS       = {'0-10': (0, 10), '10-20': (10, 20), '20-50': (20, 50)}
VARIANTS    = ['k0rep', 'k1reg', 'gain', 'shuf']
VLABELS     = {'k0rep': 'k0', 'k1reg': 'k1 (additive mode)', 'gain': 'k1 + gain term', 'shuf': 'k1 + shuffled gain term'}
redges      = np.arange(0, 55, 5)
cedges      = np.arange(-0.25, 0.51, 0.125)
ccent       = (cedges[:-1] + cedges[1:]) / 2
missing     = [s for s in SESSIONS if not os.path.exists(os.path.join(j_dir, 'IM_gain_%s.npz' % s))]
if missing:
    raise FileNotFoundError('run 10j_run_IM_gain_model first: %s' % missing)


def msp(v):
    v   = pd.Series(v).dropna()
    return v.mean(), v.sem(), (stats.ttest_1samp(v, 0).pvalue if len(v) > 2 else np.nan), len(v)


def session_pairs(sid):
    d       = np.load(os.path.join(h_dir, 'IM_%s.npz' % sid))
    dx      = np.load(os.path.join(h_dir, 'IM_xfit_%s.npz' % sid))
    dg      = np.load(os.path.join(j_dir, 'IM_gain_%s.npz' % sid))
    rf      = pd.read_csv(os.path.join(h_dir, 'IM_rf_%s.csv' % sid))
    good    = ((rf['q'] > Q_THR) & (rf['r_test'] > R_THR) & (rf['ev'] > EV_THR)).to_numpy()
    az1, el1, az2, el2 = [rf[c].to_numpy() for c in ['rf_az_IM_h1', 'rf_el_IM_h1', 'rf_az_IM_h2', 'rf_el_IM_h2']]
    out     = []
    for ap in AREAPAIRS:
        a1, a2  = ap.split('-')
        S, T    = [a.ravel() for a in np.meshgrid(np.where(good & (rf['roi_name'] == a1).to_numpy())[0],
                                                  np.where(good & (rf['roi_name'] == a2).to_numpy())[0], indexing='ij')]
        keep    = (S != T) & (d['distmat_xy'][S, T] >= params['min_dist'])
        if a1 == a2:
            keep &= S < T                                           # unordered pairs once
        S, T    = S[keep], T[keep]
        P       = pd.DataFrame(dict(session_id=sid, ap=ap,
                                    r=np.hypot(az2[T] - az1[S], el2[T] - el1[S]),        # as 10i (cross-fitted)
                                    r_other=np.hypot(az1[T] - az2[S], el1[T] - el2[S]),  # the other direction
                                    cos=dx['rf_cos_x'][S, T].astype(float), env=dx['rf_env_x'][S, T].astype(float),
                                    cos_lp=dg['cos_lp'][S, T].astype(float), cos_hp=dg['cos_hp'][S, T].astype(float),
                                    k1=d['nc_k1'][S, T].astype(float),
                                    **{v: dg['nc_%s' % v][S, T].astype(float) for v in VARIANTS}))
        out.append(P)
    return pd.concat(out), rf, good, dg


pairs, rel, gains = [], [], []
for sid in SESSIONS:
    P, rf, good, dg = session_pairs(sid)
    pairs.append(P)
    sh      = np.hypot(rf['rf_az_IM_h1'] - rf['rf_az_IM_h2'], rf['rf_el_IM_h1'] - rf['rf_el_IM_h2'])
    for area in ['V1', 'PM']:
        m   = good & (rf['roi_name'] == area).to_numpy()
        rel.append(dict(session_id=sid, area=area, n=m.sum(), split_median=np.median(sh[m]), frac_gt10=np.mean(sh[m] > 10)))
        gains.append(pd.DataFrame(dict(session_id=sid, area=area, add=dg['beta_gain'][m, 0], gain=dg['beta_gain'][m, 1])))
pairs   = pd.concat(pairs, ignore_index=True)
pairs['band'] = pd.cut(pairs['r'], [0, 10, 20, 50], labels=list(BANDS), right=False)
rel     = pd.DataFrame(rel)
gains   = pd.concat(gains, ignore_index=True)


#%% 0. Is |ΔRF| off? Split-half reliability of the IM RF centers
print(rel.round(2).to_string())
hi      = pairs['cos'] > 0.25
tab     = pairs.dropna(subset=['band']).assign(hicos=hi).groupby(['ap', 'band', 'hicos'], observed=True).agg(
    npairs=('k1', 'size'), k1=('k1', 'mean'), env=('env', 'mean'),
    frac_other_near=('r_other', lambda v: (v < params['deltarf_center'][1]).mean()))
tab.round(3).to_csv(os.path.join(savedir, 'IM_far_pairs_reliability.csv'))
print(tab.round(3).to_string())
fig, axes = plt.subplots(1, 2, figsize=panel_figsize(2, 1))
for area, clr in zip(['V1', 'PM'], get_clr_areas(['V1', 'PM'])):
    G   = rel[rel['area'] == area]
    axes[0].scatter(np.full(len(G), ['V1', 'PM'].index(area)), G['split_median'], color=clr, s=8)
axes[0].set_xticks([0, 1], ['V1', 'PM'])
axes[0].set_xlim(-0.5, 1.5)
axes[0].set_ylabel('split-half RF center distance\n(median per session, deg)')
for ap, clr in zip(AREAPAIRS, ['k', 'grey', 'tab:blue']):
    T   = tab.reset_index()
    T   = T[(T['ap'] == ap) & T['hicos']]
    axes[1].plot(range(len(T)), T['frac_other_near'], 'o-', color=clr, ms=3, label=ap)
axes[1].set_xticks(range(len(BANDS)), list(BANDS))
axes[1].set_xlabel('|ΔRF| band (deg, cross-fit 1 -> 2)')
axes[1].set_ylabel('similar-filter pairs (cos > 0.25):\nfrac. |ΔRF| < %d deg in fit 2 -> 1' % params['deltarf_center'][1])
axes[1].legend(frameon=False, fontsize=5)
fig.tight_layout()
my_savefig(fig, savedir, 'IM_deltaRF_reliability')


#%% 1. Gain model: noise correlation vs filter similarity per variant, and the similarity slope at matched |ΔRF|
rows    = []
for (sid, ap, band), G in pairs.dropna(subset=['band']).groupby(['session_id', 'ap', 'band'], observed=True):
    ib  = np.digitize(G['cos'], cedges) - 1
    for b in range(len(ccent)):
        m   = ib == b
        if m.sum() >= params['min_counts']:
            rows.append(dict(session_id=sid, ap=ap, band=band, cos=ccent[b], **{v: G.loc[m, v].mean() for v in VARIANTS}))
prof    = pd.DataFrame(rows)
fig, axes = plt.subplots(len(VARIANTS), len(AREAPAIRS), figsize=panel_figsize(len(AREAPAIRS), len(VARIANTS)),
                         squeeze=False)
for iv, v in enumerate(VARIANTS):
    for iap, ap in enumerate(AREAPAIRS):
        ax  = axes[iv, iap]
        for band, clr in zip(BANDS, ['k', 'tab:blue', 'tab:orange']):
            g   = prof[(prof['ap'] == ap) & (prof['band'] == band)].groupby('cos')[v].agg(['mean', 'sem', 'count'])
            g   = g[g['count'] >= 3]
            ax.errorbar(g.index, g['mean'], g['sem'], color=clr, marker='o', ms=2, label='|ΔRF| %s°' % band)
        ax.axhline(0, color='grey', lw=0.5, ls=':')
        ax.set_title('%s, %s' % (ap, VLABELS[v]), fontsize=6)
        if iv == len(VARIANTS) - 1:
            ax.set_xlabel('RF filter similarity (cross-fitted cosine)')
    axes[iv, 0].set_ylabel('noise corr. (repeat trials)')
axes[0, 0].legend(frameon=False, fontsize=5)
fig.tight_layout()
my_savefig(fig, savedir, 'IM_noisecorr_vs_similarity_gain_model')

srows   = []
for (sid, ap), G in pairs.groupby(['session_id', 'ap']):
    G   = G[G['r'] < redges[-1]]
    for bandsel, H in [('all', G), ('20-50', G[G['r'] >= 20])]:
        D   = pd.get_dummies(np.digitize(H['r'], redges), drop_first=True).astype(float).to_numpy()
        z   = ((H['cos'] - H['cos'].mean()) / H['cos'].std()).to_numpy()
        X   = np.column_stack([np.ones(len(H)), D, z])
        for v in VARIANTS:
            srows.append(dict(session_id=sid, ap=ap, band=bandsel, variant=v,
                              beta=np.linalg.lstsq(X, H[v].to_numpy(), rcond=None)[0][-1]))
slopes  = pd.DataFrame(srows)
stab    = []
for (ap, band, v), G in slopes.groupby(['ap', 'band', 'variant']):
    m, s, p, n = msp(G['beta'])
    ref = slopes[(slopes['ap'] == ap) & (slopes['band'] == band) & (slopes['variant'] == 'k1reg')].set_index('session_id')['beta']
    dif = G.set_index('session_id')['beta'] - ref
    md, sd, pd_, _ = msp(dif)
    stab.append(dict(ap=ap, band=band, variant=v, beta=m, sem=s, p=p, nses=n, minus_k1reg=md, minus_k1reg_sem=sd,
                     minus_k1reg_p=pd_, frac_of_k1reg=m / ref.mean()))
stab    = pd.DataFrame(stab)
stab.to_csv(os.path.join(savedir, 'IM_similarity_slope_gain_model.csv'), index=False)
print(stab.round(4).to_string())
fig, axes = plt.subplots(1, len(AREAPAIRS), figsize=panel_figsize(len(AREAPAIRS), 1), sharey=True, squeeze=False)
for iap, ap in enumerate(AREAPAIRS):
    ax  = axes[0, iap]
    for ib, (band, clr) in enumerate([('all', 'k'), ('20-50', 'tab:orange')]):
        for iv, v in enumerate(VARIANTS):
            G   = slopes[(slopes['ap'] == ap) & (slopes['band'] == band) & (slopes['variant'] == v)]
            m, s, p, n = msp(G['beta'])
            x   = iv + (ib - 0.5) * 0.3
            ax.scatter(np.full(len(G), x), G['beta'], s=2, color=clr, alpha=0.4, lw=0)
            ax.errorbar(x, m, s, color=clr, marker='o', ms=3, label=('all |ΔRF|' if band == 'all' else '|ΔRF| 20-50°')
                        if iv == 0 else None)
    ax.axhline(0, color='grey', lw=0.5, ls=':')
    ax.set_xticks(range(len(VARIANTS)), [VLABELS[v] for v in VARIANTS], rotation=40, ha='right')
    ax.set_title('%s: similarity slope at matched |ΔRF|' % ap, fontsize=6)
axes[0, 0].set_ylabel('noise corr. per SD of filter similarity')
axes[0, 0].legend(frameon=False, fontsize=5)
fig.tight_layout()
my_savefig(fig, savedir, 'IM_similarity_slope_gain_model')

fig, ax = plt.subplots(figsize=panel_figsize(1, 1))
for area, clr in zip(['V1', 'PM'], get_clr_areas(['V1', 'PM'])):
    v   = gains.loc[gains['area'] == area, 'gain']
    ax.hist(v.clip(*np.percentile(gains['gain'], [1, 99])), bins=40, histtype='step', color=clr, density=True,
            label='%s: median %.2f' % (area, v.median()))
ax.axvline(0, color='grey', lw=0.5, ls=':')
ax.set_xlabel('gain loading (residual per unit\nfactor x image response)')
ax.legend(frameon=False, fontsize=5)
fig.tight_layout()
my_savefig(fig, savedir, 'IM_gain_loadings')


#%% 2. Spatial scale of the filter similarity: coarse (low-pass) vs fine part, distant-RF pairs
rows    = []
for (sid, ap), G in pairs.groupby(['session_id', 'ap']):
    H   = G[(G['r'] >= 20) & (G['r'] < redges[-1])]
    D   = pd.get_dummies(np.digitize(H['r'], redges), drop_first=True).astype(float).to_numpy()
    Z   = ((H[['cos_lp', 'cos_hp']] - H[['cos_lp', 'cos_hp']].mean()) / H[['cos_lp', 'cos_hp']].std()).to_numpy()
    b   = np.linalg.lstsq(np.column_stack([np.ones(len(H)), D, Z]), H['k1'].to_numpy(), rcond=None)[0][-2:]
    sim = H['cos'] > 0.25
    rows.append(dict(session_id=sid, ap=ap, beta_lp=b[0], beta_hp=b[1],
                     lp_share_sim=(H.loc[sim, 'cos_lp'] / H.loc[sim, 'cos']).median() if sim.sum() > 10 else np.nan))
scale   = pd.DataFrame(rows)
scale.to_csv(os.path.join(savedir, 'IM_similarity_scale_far.csv'), index=False)
for ap, G in scale.groupby('ap'):
    print(ap, 'far pairs: k1 per SD of coarse part %+.4f±%.4f (p=%.3f), fine part %+.4f±%.4f (p=%.3f); '
          'coarse share of the similarity of similar pairs %.2f' % (*msp(G['beta_lp'])[:3], *msp(G['beta_hp'])[:3],
                                                                    G['lp_share_sim'].mean()))
fig, ax = plt.subplots(figsize=panel_figsize(1, 1))
for iap, ap in enumerate(AREAPAIRS):
    G   = scale[scale['ap'] == ap]
    for ic, (c, clr) in enumerate([('beta_lp', 'tab:blue'), ('beta_hp', 'k')]):
        x   = iap + (ic - 0.5) * 0.3
        m, s, p, n = msp(G[c])
        ax.scatter(np.full(len(G), x), G[c], s=2, color=clr, alpha=0.4, lw=0)
        ax.errorbar(x, m, s, color=clr, marker='o', ms=3, label={'beta_lp': 'coarse (low-pass)', 'beta_hp': 'fine'}[c]
                    if iap == 0 else None)
ax.axhline(0, color='grey', lw=0.5, ls=':')
ax.set_xticks(range(len(AREAPAIRS)), AREAPAIRS)
ax.set_ylabel('k1 noise corr. per SD\n(|ΔRF| 20-50°)')
ax.legend(frameon=False, fontsize=5)
fig.tight_layout()
my_savefig(fig, savedir, 'IM_similarity_scale_far')
