# -*- coding: utf-8 -*-
"""
Natural images (IM): V1-PM noise correlations vs |ΔRF| by PM layer, and labeled vs unlabeled projection neurons, the IM
counterpart of 07a (V1 L2/3 - PM L2/3 vs L5) and 08a (lab vs unl source). All 14 IM sessions of 10h (5 with repeats,
9 with 2800 images x 2), noise correlations from the image residuals (k0, and k1 = first FA mode per area removed),
|ΔRF| from the cross-fitted IM RFs (V1 neuron: presentation-1 filter, PM neuron: presentation-2 filter, as 10i).

Groups (source -> target; V1 neurons L2/3 only, as 07a, because V1 L5 is missing in most sessions):
- layers:  V1 L2/3 -> PM L2/3 vs V1 L2/3 -> PM L5 (all labels)
- FF:      V1lab vs V1unl -> PMunl, all PM and per PM layer
- FB:      PMlab vs PMunl -> V1unl, all PM and per PM (source) layer
Per session: mean noise correlation per |ΔRF| bin (>= MIN_COUNTS pairs), near (params['deltarf_center']) and far
(params['deltarf_surround']); per-session differences (L5 - L2/3, lab - unl), mean ± SEM and paired t across sessions.
Inclusion: RF quality as 10i (q, r_test, explainable variance; both neurons), >= MIN_NCELLS included neurons per source
group and session, pairs >= params['min_dist'] um apart. Caveat: IM RF centers of PM neurons are unreliable (median
split-half center distance 12-20 deg vs 2.5-5 in V1, 10h repeat sessions), so V1-PM |ΔRF| is blurred.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.layer_lib import assign_layer2
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

savedir     = pipeline_dir('10l_IM_layers_labeled', 'out')
resultdir   = pipeline_dir('10h_run_IM_rf_noisecorr', 'store')
SESSIONS    = ['LPE11495_2024_02_29', 'LPE11622_2024_03_27', 'LPE11998_2024_05_08', 'LPE12223_2024_06_11',
               'LPE13959_2025_02_24', 'LPE09665_2023_03_15', 'LPE09665_2023_03_20', 'LPE10883_2023_10_23',
               'LPE10883_2023_10_31', 'LPE10884_2023_10_12', 'LPE10885_2023_10_20', 'LPE10919_2023_11_09',
               'LPE11086_2023_12_16', 'LPE11086_2024_01_09']
Q_THR, R_THR, EV_THR = 0.3, 0.15, 0.1   # RF inclusion, as 10i
MIN_COUNTS  = 20        # pairs per |ΔRF| bin and session, local override of params['min_counts'] (relaxed, as 08a)
MIN_NCELLS  = 5         # included neurons per source group and session (as 08a)
redges      = np.arange(0, 55, 5)
rcent       = (redges[:-1] + redges[1:]) / 2
KS          = ['k0', 'k1']
missing     = [s for s in SESSIONS if not os.path.exists(os.path.join(resultdir, 'IM_xfit_%s.npz' % s))]
if missing:
    raise FileNotFoundError('run 10h_run_IM_rf_noisecorr first: %s' % missing)

GROUPS = {  # name: (comparison, label, source filter, target filter); filters on (area, labeled, layer)
    'V1-PML2/3':        ('layer', 'PM L2/3', ('V1', None, 'L2/3'), ('PM', None, 'L2/3')),
    'V1-PML5':          ('layer', 'PM L5',   ('V1', None, 'L2/3'), ('PM', None, 'L5')),
}
for lay, lname in [(None, 'all'), ('L2/3', 'L2/3'), ('L5', 'L5')]:
    for lab in ['lab', 'unl']:
        GROUPS['FF_%s_%s' % (lname, lab)] = ('FF PM %s' % lname, lab, ('V1', lab, 'L2/3'), ('PM', 'unl', lay))
        GROUPS['FB_%s_%s' % (lname, lab)] = ('FB PM %s' % lname, lab, ('PM', lab, lay), ('V1', 'unl', 'L2/3'))


def select(rf, good, flt):
    area, lab, lay = flt
    m   = good & (rf['roi_name'] == area).to_numpy()
    if lab is not None:
        m &= (rf['labeled'] == lab).to_numpy()
    if lay is not None:
        m &= (rf['layer'] == lay).to_numpy()
    return np.where(m)[0]


#%% Per session: binned noise correlation per group
rows    = []
ncells  = []
for sid in SESSIONS:
    d       = np.load(os.path.join(resultdir, 'IM_%s.npz' % sid))
    rf      = assign_layer2(pd.read_csv(os.path.join(resultdir, 'IM_rf_%s.csv' % sid)),
                            splitdepth=params['layer_splitdepth'])
    good    = ((rf['q'] > Q_THR) & (rf['r_test'] > R_THR) & (rf['ev'] > EV_THR)).to_numpy()
    nc      = {k: d['nc_%s' % k] for k in KS}
    for g, (comp, lab, fs, ft) in GROUPS.items():
        S_, T_  = select(rf, good, fs), select(rf, good, ft)
        ncells.append(dict(session_id=sid, group=g, nsource=len(S_), ntarget=len(T_)))
        if len(S_) < MIN_NCELLS or len(T_) < MIN_NCELLS:
            continue
        S, T    = [a.ravel() for a in np.meshgrid(S_, T_, indexing='ij')]
        keep    = d['distmat_xy'][S, T] >= params['min_dist']
        S, T    = S[keep], T[keep]
        v1, pm  = (S, T) if fs[0] == 'V1' else (T, S)               # |ΔRF|: V1 presentation 1, PM presentation 2
        r       = np.hypot(rf['rf_az_IM_h2'].to_numpy()[pm] - rf['rf_az_IM_h1'].to_numpy()[v1],
                           rf['rf_el_IM_h2'].to_numpy()[pm] - rf['rf_el_IM_h1'].to_numpy()[v1])
        ib      = np.digitize(r, redges) - 1
        near    = (r >= params['deltarf_center'][0]) & (r <= params['deltarf_center'][1])
        far     = (r >= params['deltarf_surround'][0]) & (r <= params['deltarf_surround'][1])
        for k in KS:
            c   = nc[k][S, T].astype(float)
            row = dict(session_id=sid, group=g, comp=comp, lab=lab, k=k, npairs=len(c),
                       near=c[near].mean() if near.sum() >= MIN_COUNTS else np.nan,
                       far=c[far].mean() if far.sum() >= MIN_COUNTS else np.nan)
            for b in range(len(rcent)):
                m   = ib == b
                row['r%02d' % rcent[b]] = c[m].mean() if m.sum() >= MIN_COUNTS else np.nan
            rows.append(row)
res     = pd.DataFrame(rows)
res['near_minus_far'] = res['near'] - res['far']
ncells  = pd.DataFrame(ncells)
res.to_csv(os.path.join(savedir, 'IM_V1PM_layers_labeled_per_session.csv'), index=False)
print(ncells.pivot(index='session_id', columns='group', values='nsource')[
    ['FF_all_lab', 'FF_all_unl', 'FB_all_lab', 'FB_all_unl', 'FB_L2/3_lab', 'FB_L5_lab']].to_string())
rcols   = ['r%02d' % c for c in rcent]


def paired(comp, a, b, k):
    """Per-session difference a - b (group labels within a comparison) of near, far and near - far."""
    A   = res[(res['comp'] == comp) & (res['lab'] == a) & (res['k'] == k)].set_index('session_id')
    B   = res[(res['comp'] == comp) & (res['lab'] == b) & (res['k'] == k)].set_index('session_id')
    D   = (A[['near', 'far', 'near_minus_far']] - B[['near', 'far', 'near_minus_far']]).dropna(how='all')
    out = {}
    for c in D.columns:
        v   = D[c].dropna()
        out[c] = (v.mean(), v.sem(), stats.ttest_1samp(v, 0).pvalue if len(v) > 2 else np.nan, len(v))
    return D, out


def plot_profiles(ax, comp, labs, clrs, k, names):
    for lab, clr, nm in zip(labs, clrs, names):
        G   = res[(res['comp'] == comp) & (res['lab'] == lab) & (res['k'] == k)]
        if len(G) == 0:
            continue
        M   = G[rcols]
        n   = M.notna().sum()
        ok  = n >= 3                                                # bins defined in >= 3 sessions
        ax.errorbar(rcent[ok], M.mean()[ok], M.sem()[ok], color=clr, marker='o', ms=2,
                    label='%s (%d ses)' % (nm, G['session_id'].nunique()))
    ax.axhline(0, color='grey', lw=0.5, ls=':')
    ax.set_xlabel('|ΔRF| (deg, IM RFs)')


def stat_text(ax, comp, a, b, k, what):
    _, o = paired(comp, a, b, k)
    txt = '\n'.join('%s %s: %+.4f±%.4f p=%.2f n=%d' % (what, c.replace('near_minus_far', 'near-far'), *o[c])
                    for c in ['near', 'far', 'near_minus_far'] if c in o and o[c][3] > 0)
    ax.text(0.98, 0.98, txt, transform=ax.transAxes, ha='right', va='top', fontsize=4.5)


#%% 1. V1 L2/3 -> PM L2/3 vs PM L5
clr_lay = get_clr_arealayerpairs(['V1L2/3-PML2/3', 'V1L2/3-PML5'])
fig, axes = plt.subplots(1, len(KS), figsize=panel_figsize(len(KS), 1), squeeze=False)
for ik, k in enumerate(KS):
    ax  = axes[0, ik]
    plot_profiles(ax, 'layer', ['PM L2/3', 'PM L5'], clr_lay, k, ['V1 L2/3 - PM L2/3', 'V1 L2/3 - PM L5'])
    stat_text(ax, 'layer', 'PM L5', 'PM L2/3', k, 'L5-L2/3')
    ax.set_title('V1-PM by PM layer, %s' % k, fontsize=6)
    ax.set_ylabel('noise corr.')
axes[0, 0].legend(frameon=False, fontsize=5, loc='lower left')
fig.tight_layout()
my_savefig(fig, savedir, 'IM_V1PM_PMlayers')


#%% 2. Labeled vs unlabeled sources, without and with the PM layer split
clr_lab = get_clr_labeled()[::-1]                                   # lab, unl
comps   = ['FF PM all', 'FF PM L2/3', 'FF PM L5', 'FB PM all', 'FB PM L2/3', 'FB PM L5']
titles  = {'FF PM all': 'FF: V1 -> PM', 'FF PM L2/3': 'FF: V1 -> PM L2/3', 'FF PM L5': 'FF: V1 -> PM L5',
           'FB PM all': 'FB: PM -> V1', 'FB PM L2/3': 'FB: PM L2/3 -> V1', 'FB PM L5': 'FB: PM L5 -> V1'}
for k in KS:
    fig, axes = plt.subplots(1, len(comps), figsize=panel_figsize(len(comps), 1), squeeze=False)
    for ic, comp in enumerate(comps):
        ax  = axes[0, ic]
        src = 'V1' if comp.startswith('FF') else 'PM'
        plot_profiles(ax, comp, ['lab', 'unl'], clr_lab, k, ['%slab' % src, '%sunl' % src])
        stat_text(ax, comp, 'lab', 'unl', k, 'lab-unl')
        ax.set_title(titles[comp], fontsize=6)
        ax.legend(frameon=False, fontsize=4.5, loc='lower left')
    axes[0, 0].set_ylabel('noise corr. (%s)' % k)
    fig.tight_layout()
    my_savefig(fig, savedir, 'IM_V1PM_labeled_%s' % k)


#%% 3. Summary: per-session differences (L5 - L2/3, lab - unl) at matched (near) and distant (far) RFs
summ    = []
for k in KS:
    for comp, a, b in [('layer', 'PM L5', 'PM L2/3')] + [(c, 'lab', 'unl') for c in comps]:
        D, o = paired(comp, a, b, k)
        for c, (m, s, p, n) in o.items():
            summ.append(dict(k=k, comp=comp, diff='%s - %s' % (a, b), measure=c, mean=m, sem=s, p=p, nses=n))
summ    = pd.DataFrame(summ)
summ.to_csv(os.path.join(savedir, 'IM_V1PM_layers_labeled_summary.csv'), index=False)
print(summ.round(4).to_string())

fig, axes = plt.subplots(1, len(KS), figsize=panel_figsize(len(KS), 1), sharey=False, squeeze=False)
xcomps  = ['layer'] + comps
for ik, k in enumerate(KS):
    ax  = axes[0, ik]
    for im, (meas, clr) in enumerate([('near', 'k'), ('far', 'grey')]):
        for ic, comp in enumerate(xcomps):
            a, b = ('PM L5', 'PM L2/3') if comp == 'layer' else ('lab', 'unl')
            D, o = paired(comp, a, b, k)
            if meas not in D or D[meas].notna().sum() == 0:
                continue
            x   = ic + (im - 0.5) * 0.3
            ax.scatter(np.full(D[meas].notna().sum(), x), D[meas].dropna(), s=2, color=clr, alpha=0.4, lw=0)
            ax.errorbar(x, o[meas][0], o[meas][1], color=clr, marker='o', ms=3, label=meas if ic == 0 else None)
            if o[meas][2] < 0.05:
                ax.text(x, o[meas][0] + o[meas][1], '*', ha='center', fontsize=6)
    ax.axhline(0, color='grey', lw=0.5, ls=':')
    ax.set_xticks(range(len(xcomps)), ['PM L5 - L2/3'] + ['lab-unl ' + titles[c] for c in comps], rotation=50,
                  ha='right', fontsize=5)
    ax.set_title(k, fontsize=6)
    ax.set_ylabel('difference in noise corr.')
axes[0, 0].legend(frameon=False, fontsize=5)
fig.tight_layout()
my_savefig(fig, savedir, 'IM_V1PM_layers_labeled_summary')
