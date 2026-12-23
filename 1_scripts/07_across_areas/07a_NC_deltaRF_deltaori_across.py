# -*- coding: utf-8 -*-
"""
Across-area (V1-PM) correlations vs delta RF: first for all pairs, then conditioned on the difference in preferred
orientation (delta ori). The across-area counterpart of 06a (delta RF) and 06b (delta ori); there is no anatomical
distance between areas, so only delta RF.
Grating stimuli: noise correlations (per stimulus condition, then averaged; 01b). Spontaneous: trace correlations (01b).
Pair groups: all V1-PM pairs, and a laminar split of superficial V1 with superficial or deep PM
(V1 L2/3 - PM L2/3, V1 L2/3 - PM L5; depth split params['layer_splitdepth']). Deep V1 has too few neurons.
Part 1 (delta RF, all pairs): GR and GN sessions pooled as grating stimuli, all SP sessions; neurons with RF fit
r2 > params['r2_thr'] on params['rf_type'].
Part 2 (delta ori): GR sessions and SP sessions with GR tuning only (GN has 3 orientations: delta ori 0 or 60 deg);
neurons with RF fit r2 > params['r2_thr'] and tuned (gOSI above its (100 - params['tuned_thr'])th percentile).
Part 1 also fits an exponential decay a * exp(-x / tau) + c per session and pair group (as 06a: native 2.5 deg bins,
weighted by pairs per bin, fits with an undetermined tau discarded); tau compared between PM L2/3 and PM L5 targets
(Wilcoxon signed-rank if >= min_paired_frac of the sessions have both fits, else Mann-Whitney on all valid fits).
Because many single-session fits fail, tau is also fitted on the mean curve over sessions, with a bootstrap over
sessions (the same resampled sessions for both PM layers) for its 95% CI and for the PM L2/3 - PM L5 difference.
Part 2 also tests the layer x tuning interaction: (iso - ortho)_PM L2/3 - (iso - ortho)_PM L5 of the matched - distant
RF effect per session (Wilcoxon). K_FA (top): 1 (default) = first FA mode per area removed (01b's _FA correlations,
outputs with suffix _k1), 0 = correlations as they are.
Delta ori is 0-90 deg (direction ignored): 0, 22.5, 45, 67.5, 90. Matched- vs distant-RF pairs:
params['deltarf_center'] vs params['deltarf_surround']. Per session means per bin, then mean +- SEM over sessions.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from scipy.stats import wilcoxon, median_abs_deviation

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.utils.decay_lib import (expdecay, fit_decay, mean_curve, fit_mean_curve, bootstrap_mean_tau,
                                       boot_ci, boot_diff, compare_session_tau)
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
from rfgeometry.utils.plot_lib import *  # shared colors, styling, panel_figsize, my_savefig, format_pval

savedir     = pipeline_dir('07a_NC_deltaRF_deltaori_across', 'out')

# Parts 1 and 2: K_FA = 0 the correlations as they are, 1 with the first FA mode per area (and stimulus condition)
# removed (01b's noise_corr_FA / trace_corr_FA); outputs of k = 1 get the suffix _k1. Part 3 always uses k = 0.
K_FA        = 1
FATAG, FALABEL = ('_k1', ' (FA k=1)') if K_FA else ('', '')
# stimulus set -> (protocols, correlation)
STIMSETS    = {'Grating Stimuli': (['GR', 'GN'], params['corr_type'] + ('_FA' if K_FA else '')),
               'Spontaneous': (['SP'], params['corr_type_SP'] + ('_FA' if K_FA else ''))}
CORRLABELS  = {'noise_corr': 'Noise correlation', 'trace_corr': 'Trace correlation'}
# pair groups: (V1 depth class, PM depth class); None = all depths
GROUPS      = {'V1-PM': (None, None), 'V1 L2/3-PM L2/3': ('sup', 'sup'), 'V1 L2/3-PM L5': ('sup', 'deep')}
clrs_groups = dict(zip(GROUPS, ['#555555'] + list(sns.color_palette('colorblind', 2))))
deltaoris   = np.arange(0, 90 + 1e-9, 22.5)     # deg
clrs_dori   = sns.color_palette('viridis', len(deltaoris))
drf_edges   = np.arange(0, 50 + 1e-9, 5)        # deg
drf_centers = drf_edges[:-1] + np.diff(drf_edges) / 2
drf_edges_fine = np.arange(0, 50 + 1e-9, 2.5)   # deg, native bins for the exponential fits (2 fine bins = 1 bin)
drf_centers_fine = drf_edges_fine[:-1] + np.diff(drf_edges_fine) / 2
# exponential decay fits (as 06a): weighted by pairs per bin, discarded if tau is undetermined
# exponential decay fits: rfgeometry.utils.decay_lib (tau bounds 0.5-200 deg, per-session fits discarded if
# SE(tau)/tau > 1, >= 4 bins with data)
tau_ymax    = 60                                # deg, y axis of the tau plot is clipped here (outliers as ^)
min_paired_frac = 0.8                           # PM L2/3 vs L5 tau: paired test only if >= this fraction of sessions
                                                # has both fits, else Mann-Whitney on all valid fits
n_boot      = 1000                              # bootstrap over sessions of the tau fit on the mean curve

#%% Per session: sum and count of the correlations per pair group x delta ori x delta RF bin
def bin_session(ses, corr_field, tuning, edges=drf_edges):
    """Returns S, C (groups x delta ori x delta RF bins). tuning=False: no tuning filter, all pairs counted in
    delta ori class 0 (delta ori ignored); tuning=True: tuned neurons only, binned by delta ori."""
    cd      = ses.celldata
    keep    = (cd['rf_r2_' + params['rf_type']] > params['r2_thr']).to_numpy().copy()
    if tuning:
        gosi = cd['gOSI'].to_numpy(dtype=float)
        if params['tuned_thr'] > 1:
            keep &= gosi > np.nanpercentile(gosi, 100 - params['tuned_thr'])
    area    = cd['roi_name'].to_numpy()
    depth   = np.where(cd['depth'].to_numpy(dtype=float) < params['layer_splitdepth'], 'sup', 'deep')
    S       = np.zeros((len(GROUPS), len(deltaoris), len(edges) - 1))
    C       = np.zeros_like(S)
    for ig, (dv1, dpm) in enumerate(GROUPS.values()):
        iv  = np.where(keep & (area == 'V1') & ((depth == dv1) if dv1 else True))[0]
        ip  = np.where(keep & (area == 'PM') & ((depth == dpm) if dpm else True))[0]
        corr = getattr(ses, corr_field)[np.ix_(iv, ip)].ravel()
        drf  = ses.distmat_rf[np.ix_(iv, ip)].ravel()
        sel  = np.isfinite(corr) & np.isfinite(drf) & (drf < edges[-1])
        if tuning:
            dori = ses.delta_pref[np.ix_(iv, ip)].ravel()
            sel &= np.isfinite(dori)
            io   = np.round(dori[sel] / 22.5).astype(int)
        else:
            io   = np.zeros(sel.sum(), int)
        ib  = np.digitize(drf[sel], edges) - 1
        key = io * (len(edges) - 1) + ib
        S[ig] = np.bincount(key, weights=corr[sel], minlength=S[ig].size).reshape(S[ig].shape)
        C[ig] = np.bincount(key, minlength=C[ig].size).reshape(C[ig].shape)
    return S, C

def to_means(S, C):
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(C >= params['min_counts'], S / C, np.nan)

results = {}
for s, (protocols, corr_field) in STIMSETS.items():
    A, B = dict(Sf=[], Cf=[], ids=[]), dict(S=[], C=[], ids=[])
    for protocol in protocols:
        sessions, _ = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
        for ses in tqdm(sessions, desc='%s %s' % (s, protocol)):
            load_pairwise([ses], protocol=protocol, corr_fields=[corr_field],
                          pair_fields=['delta_pref', 'distmat_rf_' + params['rf_type']])
            Sa, Ca = bin_session(ses, corr_field, tuning=False, edges=drf_edges_fine)     # fine bins
            A['Sf'].append(Sa[:, 0]), A['Cf'].append(Ca[:, 0]), A['ids'].append(ses.session_id)
            # delta ori: GR tuning only (GR sessions, SP sessions with tuning copied from GR)
            tp = ses.sessiondata['tuning_protocol'][0] if protocol == 'SP' else protocol
            if tp == 'GR':
                Sb, Cb = bin_session(ses, corr_field, tuning=True)
                B['S'].append(Sb), B['C'].append(Cb), B['ids'].append(ses.session_id)
            for f in [corr_field, 'delta_pref', 'distmat_rf_' + params['rf_type'], 'distmat_rf']:
                delattr(ses, f)     # free memory
        del sessions
    A['Sf'], A['Cf'] = np.array(A['Sf']), np.array(A['Cf'])
    nf      = len(drf_edges_fine) - 1
    A['S']  = A['Sf'].reshape(A['Sf'].shape[:-1] + (nf // 2, 2)).sum(-1)       # fine -> plotted bins
    A['C']  = A['Cf'].reshape(A['Cf'].shape[:-1] + (nf // 2, 2)).sum(-1)
    for d in (A, B):
        d['S'], d['C'] = np.array(d['S']), np.array(d['C'])
        d['M'] = to_means(d['S'], d['C'])
    results[s] = dict(A=A, B=B, corr_field=corr_field)

for s, r in results.items():
    print('%s: %d sessions (delta RF, all pairs), %d sessions (delta ori, GR tuning). Pairs per session (median):'
          % (s, len(r['A']['ids']), len(r['B']['ids'])))
    for ig, g in enumerate(GROUPS):
        print('   %-16s all: %6d | tuned, per delta ori: %s' % (g, np.median(r['A']['C'][:, ig].sum(-1)),
              ', '.join('%g: %d' % (d, n) for d, n in zip(deltaoris, np.median(r['B']['C'][:, ig].sum(-1), axis=0)))))

#%% Matched- and distant-RF means from the binned sums
def matched_distant(S, C):
    """Matched-RF and distant-RF mean correlation over the last axis (delta RF bins), NaN if too few pairs."""
    sel = lambda lohi: (drf_centers >= lohi[0]) & (drf_centers <= lohi[1])   # bounds inclusive (params)
    out = []
    for rng in [params['deltarf_center'], params['deltarf_surround']]:
        n = C[..., sel(rng)].sum(-1)
        with np.errstate(invalid='ignore', divide='ignore'):
            m = S[..., sel(rng)].sum(-1) / n
        m[n < params['min_counts']] = np.nan
        out.append(m)
    return out
rangelabel = 'Matched - distant RF\n(%g-%g vs %g-%g deg)' % (params['deltarf_center'] + params['deltarf_surround'])

#%% ##############################################################################################################
# Part 1: correlation vs delta RF, all pairs (no tuning filter)
# ##############################################################################################################
#%% Figure: correlation vs delta RF per pair group (rows: stimulus sets; columns: all V1-PM, laminar split)
fig, axes = plt.subplots(len(STIMSETS), 2, figsize=panel_figsize(2, len(STIMSETS)))
for i_s, (s, r) in enumerate(results.items()):
    M = r['A']['M']
    for icol, groups in enumerate([['V1-PM'], ['V1 L2/3-PM L2/3', 'V1 L2/3-PM L5']]):
        ax = axes[i_s, icol]
        for g in groups:
            ig = list(GROUPS).index(g)
            shaded_error(drf_centers, M[:, ig], error='sem', ax=ax, color=clrs_groups[g])
            ax.plot([], [], color=clrs_groups[g], label='%s (n=%d)' % (g, np.sum(np.any(np.isfinite(M[:, ig]), 1))))
        ax.set_xlim([0, drf_edges[-1]])
        ax.set_title(s)
        ax.set_xlabel('$\\Delta$RF (deg)')
        ax.set_ylabel(CORRLABELS[r['corr_field'].replace('_FA', '')] + FALABEL)
        ax.legend(frameon=False, fontsize=5)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Corr_deltaRF_V1PM_layers_%s_%s%s' % (params['rf_type'], params['calciumversion'], FATAG))

#%% Exponential decay fit per session and pair group (native 2.5 deg bins, weighted by pairs per bin)
fits = {}       # stimset -> sessions x groups x 4 (a, tau, c, relSE of tau)
for s, r in results.items():
    Mf = to_means(r['A']['Sf'], r['A']['Cf'])
    fits[s] = np.array([[fit_decay(drf_centers_fine, Mf[i, ig], r['A']['Cf'][i, ig], params['min_counts'])
                         for ig in range(len(GROUPS))]
                        for i in range(len(Mf))])

#%% Figure: decay constant per session and pair group, median +- MAD; PM L2/3 vs PM L5 paired over sessions
fig, axes = plt.subplots(1, len(STIMSETS), figsize=panel_figsize(len(STIMSETS), 1), sharey=True)
rows = []
ig_sup, ig_deep = list(GROUPS).index('V1 L2/3-PM L2/3'), list(GROUPS).index('V1 L2/3-PM L5')
for i_s, s in enumerate(STIMSETS):
    ax  = axes[i_s]
    T   = fits[s][:, :, 1]                                                 # sessions x groups
    Tc  = np.minimum(T, tau_ymax)                                          # clipped for display only
    ax.plot([ig_sup, ig_deep], Tc[:, [ig_sup, ig_deep]].T, color='grey', alpha=0.3, lw=0.4)
    for ig, g in enumerate(GROUPS):
        inr = ~(T[:, ig] > tau_ymax)
        ax.scatter(np.full(inr.sum(), ig), T[inr, ig], s=4, color=clrs_groups[g], alpha=0.6, linewidths=0)
        for v in T[~inr, ig]:                   # outliers above the clipped axis: triangle at the top + value
            ax.scatter(ig, tau_ymax, marker='^', s=8, color=clrs_groups[g], clip_on=False, zorder=3)
            ax.text(ig - 0.08, tau_ymax, '%.0f' % v, ha='right', va='center', fontsize=5, color=clrs_groups[g])
        n   = np.sum(np.isfinite(T[:, ig]))
        ax.errorbar(ig + 0.2, np.nanmedian(T[:, ig]), yerr=median_abs_deviation(T[:, ig], nan_policy='omit'),
                    fmt='o', color='k', markersize=2.5)
        rows.append(dict(stimset=s, group=g, n_fit=n, n_ses=len(T), tau_median=np.nanmedian(T[:, ig]),
                         tau_mad=median_abs_deviation(T[:, ig], nan_policy='omit'),
                         tau_mean=np.nanmean(T[:, ig]), tau_sem=np.nanstd(T[:, ig]) / np.sqrt(n)))
    both = np.isfinite(T[:, ig_sup]) & np.isfinite(T[:, ig_deep])
    test, p, nlab = compare_session_tau(T[:, ig_sup], T[:, ig_deep], min_paired_frac)
    for rw in rows[-len(GROUPS):]:
        rw.update(n_paired_layers=both.sum(), test_PMsup_vs_PMdeep=test, p_PMsup_vs_PMdeep=p)
    ax.text((ig_sup + ig_deep) / 2, 1.02, '%s, %s (%s)' % (test, format_pval(p), nlab),
            transform=ax.get_xaxis_transform(), ha='center', fontsize=5)
    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels([g.replace('-', '-\n') for g in GROUPS], fontsize=5)
    ax.set_xlim([-0.5, len(GROUPS) - 0.3])
    ax.set_title(s, pad=12)
axes[0].set_ylim(bottom=0, top=tau_ymax)   # after all panels are drawn (shared y axis)
axes[0].set_ylabel('Decay constant $\\tau$ (deg)')
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Tau_deltaRF_V1PM_layers_%s_%s%s' % (params['rf_type'], params['calciumversion'], FATAG))
tau_df = pd.DataFrame(rows)
tau_df.to_csv(os.path.join(savedir, 'Tau_deltaRF_V1PM_layers_%s_%s%s.csv' % (params['rf_type'], params['calciumversion'], FATAG)),
              index=False)
print('Decay constant tau (deg), median +- MAD (mean +- SEM) over sessions with a valid fit; '
      'PM L2/3 vs PM L5:')
for _, rw in tau_df.iterrows():
    print('  %-16s %-16s: %5.1f +- %4.1f (mean %5.1f +- %4.1f, %d/%d sessions) | PM L2/3 vs L5 %s %s, %d with both'
          % (rw.stimset, rw.group, rw.tau_median, rw.tau_mad, rw.tau_mean, rw.tau_sem, rw.n_fit, rw.n_ses,
             rw.test_PMsup_vs_PMdeep, format_pval(rw.p_PMsup_vs_PMdeep), rw.n_paired_layers))

#%% Tau of the mean curve over sessions, bootstrap over sessions (95% CI, PM L2/3 - PM L5 difference)
boot, rows  = {}, []
for s, r in results.items():
    Mf      = to_means(r['A']['Sf'], r['A']['Cf'])                         # sessions x groups x fine bins
    obs, tb = bootstrap_mean_tau(Mf, drf_centers_fine, n_boot=n_boot)     # same resampled sessions for every group
    boot[s] = dict(obs=obs, tb=tb, Mf=Mf)
    dlo, dhi, p_diff = boot_diff(tb[:, ig_sup], tb[:, ig_deep])
    for ig, g in enumerate(GROUPS):
        lo, hi = boot_ci(tb[:, ig])
        rows.append(dict(stimset=s, group=g, n_ses=len(Mf), tau=obs[ig, 1], ci_lo=lo, ci_hi=hi,
                         frac_boot_failed=np.mean(~np.isfinite(tb[:, ig])),
                         diff_PMsup_minus_PMdeep=obs[ig_sup, 1] - obs[ig_deep, 1], diff_ci_lo=dlo, diff_ci_hi=dhi,
                         p_diff_boot=p_diff))
tauboot_df = pd.DataFrame(rows)
tauboot_df.to_csv(os.path.join(savedir, 'Tau_bootstrap_meancurve_V1PM_layers_%s_%s%s.csv'
                               % (params['rf_type'], params['calciumversion'], FATAG)), index=False)
print('Decay constant tau (deg) of the mean curve over sessions, 95%% bootstrap CI (%d resamples of sessions):' % n_boot)
for _, rw in tauboot_df.iterrows():
    print('  %-16s %-16s: %5.1f [%5.1f, %5.1f] (%.0f%% failed fits) | PM L2/3 - PM L5 %.1f [%.1f, %.1f], %s'
          % (rw.stimset, rw.group, rw.tau, rw.ci_lo, rw.ci_hi, 100 * rw.frac_boot_failed, rw.diff_PMsup_minus_PMdeep,
             rw.diff_ci_lo, rw.diff_ci_hi, format_pval(rw.p_diff_boot)))

#%% Figure: mean curves with the fitted decay (left) and tau of the mean curve with its bootstrap CI (right)
fig, axes = plt.subplots(len(STIMSETS), 2, figsize=panel_figsize(2, len(STIMSETS)))
xx      = np.linspace(0, drf_edges_fine[-1], 200)
for i_s, (s, b) in enumerate(boot.items()):
    ax  = axes[i_s, 0]
    for g in ['V1 L2/3-PM L2/3', 'V1 L2/3-PM L5']:
        ig  = list(GROUPS).index(g)
        ax.plot(drf_centers_fine, mean_curve(b['Mf'][:, ig]), 'o', ms=2, color=clrs_groups[g])
        if np.all(np.isfinite(b['obs'][ig])):
            ax.plot(xx, expdecay(xx, *b['obs'][ig]), color=clrs_groups[g], lw=0.8,
                    label='%s, $\\tau$ = %.1f$\\degree$' % (g, b['obs'][ig, 1]))
    ax.set_xlim([0, drf_edges_fine[-1]])
    ax.set_title(s)
    ax.set_xlabel('$\\Delta$RF (deg)')
    ax.set_ylabel(CORRLABELS[results[s]['corr_field'].replace('_FA', '')] + FALABEL)
    ax.legend(frameon=False, fontsize=5)
    ax  = axes[i_s, 1]
    T   = tauboot_df[tauboot_df['stimset'] == s].reset_index(drop=True)
    for ig, g in enumerate(GROUPS):
        ax.errorbar(ig, T.tau[ig], yerr=[[T.tau[ig] - T.ci_lo[ig]], [T.ci_hi[ig] - T.tau[ig]]], fmt='o',
                    color=clrs_groups[g], ms=3, capsize=2)
    ax.text((ig_sup + ig_deep) / 2, 1.02, 'L2/3 - L5: %.1f$\\degree$ [%.1f, %.1f], %s'
            % (T.diff_PMsup_minus_PMdeep[0], T.diff_ci_lo[0], T.diff_ci_hi[0], format_pval(T.p_diff_boot[0])),
            transform=ax.get_xaxis_transform(), ha='center', fontsize=5)
    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels([g.replace('-', '-\n') for g in GROUPS], fontsize=5)
    ax.set_xlim([-0.5, len(GROUPS) - 0.5])
    ax.set_ylim(bottom=0)
    ax.set_ylabel('$\\tau$ of mean curve (deg)\n95% bootstrap CI')
    ax.set_title(s, pad=8)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Tau_bootstrap_meancurve_V1PM_layers_%s_%s%s' % (params['rf_type'], params['calciumversion'], FATAG))

#%% Statistics: matched - distant RF per group (vs 0), and PM L2/3 vs PM L5 (paired over sessions)
rows = []
for s, r in results.items():
    nr, fr  = matched_distant(r['A']['S'], r['A']['C'])          # sessions x groups
    amp     = nr - fr
    for ig, g in enumerate(GROUPS):
        x, ok = amp[:, ig], np.isfinite(amp[:, ig])
        rows.append(dict(stimset=s, group=g, n_ses=ok.sum(), matched=np.nanmean(nr[:, ig]),
                         distant=np.nanmean(fr[:, ig]), matched_minus_distant=np.nanmean(x),
                         sem=np.nanstd(x) / np.sqrt(ok.sum()), p_vs_0=wilcoxon(x[ok])[1] if ok.sum() > 1 else np.nan))
    a, b = amp[:, list(GROUPS).index('V1 L2/3-PM L2/3')], amp[:, list(GROUPS).index('V1 L2/3-PM L5')]
    ok  = np.isfinite(a) & np.isfinite(b)
    rows.append(dict(stimset=s, group='PM L2/3 vs PM L5 (paired)', n_ses=ok.sum(),
                     matched_minus_distant=np.mean(a[ok] - b[ok]), sem=np.std(a[ok] - b[ok]) / np.sqrt(ok.sum()),
                     p_vs_0=wilcoxon(a[ok], b[ok])[1] if ok.sum() > 1 else np.nan))
stats_A = pd.DataFrame(rows)
stats_A.to_csv(os.path.join(savedir, 'Corr_matched_distant_V1PM_layers_%s_%s%s.csv'
                            % (params['rf_type'], params['calciumversion'], FATAG)), index=False)
print('Matched RF (%g-%g deg) - distant RF (%g-%g deg), all pairs, mean +- SEM over sessions (Wilcoxon):'
      % (params['deltarf_center'] + params['deltarf_surround']))
for _, rw in stats_A.iterrows():
    print('  %-16s %-26s matched %.4f distant %.4f, matched-distant %.4f +- %.4f (n=%d, %s)'
          % (rw.stimset, rw.group, rw.matched, rw.distant, rw.matched_minus_distant, rw['sem'], rw.n_ses,
             format_pval(rw.p_vs_0)))

#%% ##############################################################################################################
# Part 2: correlation vs delta RF per delta ori (tuned neurons, GR tuning)
# ##############################################################################################################
#%% Figure: correlation vs delta RF per delta ori (rows: stimulus sets; columns: pair groups)
fig, axes = plt.subplots(len(STIMSETS), len(GROUPS), figsize=panel_figsize(len(GROUPS), len(STIMSETS)))
for i_s, (s, r) in enumerate(results.items()):
    M = r['B']['M']
    for ig, g in enumerate(GROUPS):
        ax = axes[i_s, ig]
        for io, d in enumerate(deltaoris):
            shaded_error(drf_centers, M[:, ig, io], error='sem', ax=ax, color=clrs_dori[io])
            ax.plot([], [], color=clrs_dori[io], label='%g$\\degree$' % d)
        ax.set_xlim([0, drf_edges[-1]])
        ax.set_title('%s\n%s (n=%d)' % (s, g, len(r['B']['ids'])))
        ax.set_xlabel('$\\Delta$RF (deg)')
        ax.set_ylabel(CORRLABELS[r['corr_field'].replace('_FA', '')] + FALABEL)
    axes[i_s, -1].legend(title='$\\Delta$ori', frameon=False, fontsize=5, title_fontsize=5,
                         loc='upper left', bbox_to_anchor=(1, 1))
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Corr_deltaRF_deltaori_V1PM_layers_%s_%s%s' % (params['rf_type'], params['calciumversion'], FATAG))

#%% Same, as markers (mean over sessions per delta RF bin) with the exponential decay fitted to each mean curve
# (fit_mean_curve: unweighted, no fit drawn when it fails or there is no decay); tau per delta ori in the legend, right
# of each panel (one extra panel width for the legends)
fig, axes = plt.subplots(len(STIMSETS), len(GROUPS), figsize=panel_figsize(len(GROUPS) + 1, len(STIMSETS)))
xx      = np.linspace(0, drf_edges[-1], 200)
rows    = []
for i_s, (s, r) in enumerate(results.items()):
    M = r['B']['M']
    for ig, g in enumerate(GROUPS):
        ax = axes[i_s, ig]
        for io, d in enumerate(deltaoris):
            m   = mean_curve(M[:, ig, io])
            fit = fit_mean_curve(drf_centers, m)
            ax.plot(drf_centers, m, 'o', ms=2, color=clrs_dori[io])
            if np.all(np.isfinite(fit)):
                ax.plot(xx, expdecay(xx, *fit), color=clrs_dori[io], lw=0.8)
            ax.plot([], [], 'o-', ms=2, lw=0.8, color=clrs_dori[io],
                    label='%g$\\degree$: $\\tau$ = %s' % (d, '%.1f$\\degree$' % fit[1] if np.isfinite(fit[1]) else 'n.f.'))
            rows.append(dict(stimset=s, group=g, dori=d, a=fit[0], tau=fit[1], c=fit[2]))
        ax.set_xlim([0, drf_edges[-1]])
        ax.set_title('%s\n%s (n=%d)' % (s, g, len(r['B']['ids'])))
        ax.set_xlabel('$\\Delta$RF (deg)')
        ax.set_ylabel(CORRLABELS[r['corr_field'].replace('_FA', '')] + FALABEL)
        ax.legend(frameon=False, fontsize=4, loc='upper left', bbox_to_anchor=(1, 1), handlelength=1.5)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Corr_deltaRF_deltaori_fit_V1PM_layers_%s_%s%s' % (params['rf_type'], params['calciumversion'], FATAG))
pd.DataFrame(rows).to_csv(os.path.join(savedir, 'Tau_meancurve_deltaori_V1PM_layers_%s_%s%s.csv'
                                       % (params['rf_type'], params['calciumversion'], FATAG)), index=False)

#%% Matched - distant RF per delta ori; iso- (0) vs orthotuned (90) pairs, paired over sessions
fig, axes = plt.subplots(len(STIMSETS), len(GROUPS), figsize=panel_figsize(len(GROUPS), len(STIMSETS)), sharey='row')
rows, isorows = [], []
for i_s, (s, r) in enumerate(results.items()):
    nr, fr  = matched_distant(r['B']['S'], r['B']['C'])          # sessions x groups x delta ori
    amp     = nr - fr
    for ig, g in enumerate(GROUPS):
        ax  = axes[i_s, ig]
        shaded_error(deltaoris, amp[:, ig], error='sem', ax=ax, color=clrs_groups[g])
        for io, d in enumerate(deltaoris):
            x, ok = amp[:, ig, io], np.isfinite(amp[:, ig, io])
            rows.append(dict(stimset=s, group=g, deltaori=d, n_ses=ok.sum(), matched=np.nanmean(nr[:, ig, io]),
                             distant=np.nanmean(fr[:, ig, io]), matched_minus_distant=np.nanmean(x),
                             sem=np.nanstd(x) / np.sqrt(ok.sum()),
                             p_vs_0=wilcoxon(x[ok])[1] if ok.sum() > 1 else np.nan))
        iso, ortho = amp[:, ig, 0], amp[:, ig, -1]
        ok  = np.isfinite(iso) & np.isfinite(ortho)
        p   = wilcoxon(iso[ok], ortho[ok])[1] if ok.sum() > 1 else np.nan
        isorows.append(dict(stimset=s, group=g, n_paired=ok.sum(), iso=np.mean(iso[ok]), ortho=np.mean(ortho[ok]),
                            iso_minus_ortho=np.mean(iso[ok] - ortho[ok]),
                            sem=np.std(iso[ok] - ortho[ok]) / np.sqrt(ok.sum()), p_iso_vs_ortho=p))
        ax.axhline(0, color='k', lw=0.5, ls=':')
        ax.set_xticks(deltaoris[::2])
        ax.set_xlabel('$\\Delta$ori (deg)')
        ax.set_title('%s, %s\niso vs ortho: %s (n=%d)' % (s, g, format_pval(p), ok.sum()), color=clrs_groups[g])
    axes[i_s, 0].set_ylabel(rangelabel)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Corr_matched_distant_deltaori_V1PM_layers_%s_%s%s' % (params['rf_type'], params['calciumversion'], FATAG))

stats_B   = pd.DataFrame(rows)
isostats  = pd.DataFrame(isorows)
stats_B.to_csv(os.path.join(savedir, 'Corr_matched_distant_deltaori_V1PM_layers_%s_%s%s.csv'
                            % (params['rf_type'], params['calciumversion'], FATAG)), index=False)
isostats.to_csv(os.path.join(savedir, 'Corr_matched_distant_iso_vs_ortho_V1PM_layers_%s_%s%s.csv'
                             % (params['rf_type'], params['calciumversion'], FATAG)), index=False)
print('Matched - distant RF per delta ori, tuned neurons, mean +- SEM over sessions (Wilcoxon vs 0):')
for _, rw in stats_B.iterrows():
    print('  %-16s %-16s dori %4.1f: matched %.4f distant %.4f, matched-distant %.4f +- %.4f (n=%d, %s)'
          % (rw.stimset, rw.group, rw.deltaori, rw.matched, rw.distant, rw.matched_minus_distant, rw['sem'],
             rw.n_ses, format_pval(rw.p_vs_0)))
print('Matched - distant RF, iso- (dori 0) vs orthotuned (dori 90) pairs, paired over sessions (Wilcoxon signed-rank):')
for _, rw in isostats.iterrows():
    print('  %-16s %-16s: iso %.4f, ortho %.4f, iso-ortho %.4f +- %.4f (n=%d, %s)'
          % (rw.stimset, rw.group, rw.iso, rw.ortho, rw.iso_minus_ortho, rw['sem'], rw.n_paired,
             format_pval(rw.p_iso_vs_ortho)))

#%% Layer x tuning interaction: is the iso - ortho difference of the matched - distant RF effect larger for PM L2/3
# than for PM L5 targets? Per session (iso - ortho)_L2/3 - (iso - ortho)_L5, Wilcoxon signed-rank over the sessions
# with both; a significant iso - ortho effect for one layer and not the other does not by itself show a layer difference.
fig, axes = plt.subplots(1, len(STIMSETS), figsize=panel_figsize(len(STIMSETS), 1), sharey=True)
introws = []
for i_s, (s, r) in enumerate(results.items()):
    nr, fr  = matched_distant(r['B']['S'], r['B']['C'])
    io_diff = (nr - fr)[:, :, 0] - (nr - fr)[:, :, -1]                     # sessions x groups: iso - ortho
    a, b    = io_diff[:, ig_sup], io_diff[:, ig_deep]
    ok      = np.isfinite(a) & np.isfinite(b)
    d       = a[ok] - b[ok]
    p       = wilcoxon(d)[1] if ok.sum() > 1 else np.nan
    introws.append(dict(stimset=s, n_paired=ok.sum(), iso_ortho_PMsup=a[ok].mean(), iso_ortho_PMdeep=b[ok].mean(),
                        interaction=d.mean(), sem=d.std() / np.sqrt(ok.sum()), n_sup_larger=(d > 0).sum(), p=p))
    ax      = axes[i_s]
    ax.plot([0, 1], np.stack([a[ok], b[ok]]), color='grey', lw=0.4, alpha=0.5)
    for ix, (ig, v) in enumerate([(ig_sup, a[ok]), (ig_deep, b[ok])]):
        ax.scatter(np.full(len(v), ix), v, s=5, color=clrs_groups[list(GROUPS)[ig]], linewidths=0)
        ax.errorbar(ix + 0.15, v.mean(), yerr=v.std() / np.sqrt(len(v)), fmt='o', color='k', ms=2.5)
    ax.axhline(0, color='k', lw=0.5, ls=':')
    ax.set_xticks([0, 1], ['PM L2/3', 'PM L5'])
    ax.set_xlim([-0.5, 1.5])
    ax.set_title('%s\nlayer x tuning: %s (n=%d)' % (s, format_pval(p), ok.sum()))
axes[0].set_ylabel('Iso - ortho\n(matched - distant RF)')
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Corr_iso_ortho_layer_interaction_V1PM_%s_%s%s' % (params['rf_type'], params['calciumversion'], FATAG))
intstats = pd.DataFrame(introws)
intstats.to_csv(os.path.join(savedir, 'Corr_iso_ortho_layer_interaction_V1PM_%s_%s%s.csv'
                             % (params['rf_type'], params['calciumversion'], FATAG)), index=False)
print('Layer x tuning: (iso - ortho)_PM L2/3 - (iso - ortho)_PM L5 of the matched - distant RF effect, V1 L2/3 sources:')
for _, rw in intstats.iterrows():
    print('  %-16s: L2/3 %.4f, L5 %.4f, difference %.4f +- %.4f (%d/%d sessions L2/3 larger, Wilcoxon %s)'
          % (rw.stimset, rw.iso_ortho_PMsup, rw.iso_ortho_PMdeep, rw.interaction, rw['sem'], rw.n_sup_larger,
             rw.n_paired, format_pval(rw.p)))

#%% ##############################################################################################################
# Delta RF effect per grating direction for V1-PM pairs: is the matched - distant RF difference the same for every
# direction? As in 06b: noise correlations per direction (the 01b noise_corr is the average over these 16), GR sessions,
# neurons with RF fit r2 > params['r2_thr'] and tuned, all delta ori pooled. Repeated-measures ANOVA over sessions,
# per pair group.
# ##############################################################################################################
#%% Per session, pair group and direction: mean noise correlation of matched- and distant-RF pairs
from statsmodels.stats.anova import AnovaRM

sessions, nSessions = load_dataset('dataset_GR_%s_2_all' % params['calciumversion'])
directions  = np.sort(sessions[0].trialdata['Orientation'].unique())
in_range    = lambda x, lohi: (x >= lohi[0]) & (x <= lohi[1])         # bounds inclusive (params)
dir_rows    = []
for ses in tqdm(sessions, desc='Noise correlations per direction'):
    load_pairwise([ses], protocol='GR', corr_fields=[], pair_fields=['distmat_rf_' + params['rf_type']])
    cd      = ses.celldata
    gosi    = cd['gOSI'].to_numpy(dtype=float)
    keep    = (cd['rf_r2_' + params['rf_type']] > params['r2_thr']).to_numpy().copy()
    if params['tuned_thr'] > 1:
        keep &= gosi > np.nanpercentile(gosi, 100 - params['tuned_thr'])
    area    = cd['roi_name'].to_numpy()
    depth   = np.where(cd['depth'].to_numpy(dtype=float) < params['layer_splitdepth'], 'sup', 'deep')
    iv_all  = np.where(keep & (area == 'V1'))[0]
    ip_all  = np.where(keep & (area == 'PM'))[0]
    drf     = ses.distmat_rf[np.ix_(iv_all, ip_all)]
    trial_dir = ses.trialdata['Orientation'].to_numpy()
    for d in directions:
        tr  = trial_dir == d
        if tr.sum() < params['noise_min_trials']:
            continue
        X   = ses.respmat[np.concatenate([iv_all, ip_all])][:, tr]
        with np.errstate(invalid='ignore', divide='ignore'):
            corr = np.corrcoef(X)[:len(iv_all), len(iv_all):]       # V1 x PM noise correlation within one direction
        for g, (dv1, dpm) in GROUPS.items():
            rv  = (depth[iv_all] == dv1) if dv1 else np.ones(len(iv_all), bool)
            rp  = (depth[ip_all] == dpm) if dpm else np.ones(len(ip_all), bool)
            c, r = corr[np.ix_(rv, rp)].ravel(), drf[np.ix_(rv, rp)].ravel()
            ok  = np.isfinite(c)
            nm, fm = ok & in_range(r, params['deltarf_center']), ok & in_range(r, params['deltarf_surround'])
            enough = (nm.sum() >= params['min_counts']) & (fm.sum() >= params['min_counts'])
            dir_rows.append(dict(session_id=ses.session_id, group=g, direction=d,
                                 matched=c[nm].mean() if enough else np.nan, distant=c[fm].mean() if enough else np.nan,
                                 n_matched=nm.sum(), n_distant=fm.sum()))
    for f in ['distmat_rf_' + params['rf_type'], 'distmat_rf']:
        delattr(ses, f)
del sessions
dirdf = pd.DataFrame(dir_rows)
dirdf['matched_minus_distant'] = dirdf['matched'] - dirdf['distant']

#%% Repeated-measures ANOVA per pair group: matched - distant RF ~ direction (sessions as subjects, complete sessions only)
anova_rows = []
for g in GROUPS:
    W       = dirdf[dirdf['group'] == g].pivot(index='session_id', columns='direction',
                                                values='matched_minus_distant').dropna()
    long    = W.reset_index().melt(id_vars='session_id', var_name='direction', value_name='y')
    res     = AnovaRM(long, depvar='y', subject='session_id', within=['direction']).fit().anova_table
    anova_rows.append(dict(group=g, n_ses=len(W), F=res['F Value'].iloc[0], df_num=res['Num DF'].iloc[0],
                           df_den=res['Den DF'].iloc[0], p=res['Pr > F'].iloc[0]))
anova_df = pd.DataFrame(anova_rows)
print('V1-PM matched (%g-%g deg) - distant (%g-%g deg) RF noise correlation per grating direction, RM-ANOVA:'
      % (params['deltarf_center'] + params['deltarf_surround']))
for _, rw in anova_df.iterrows():
    print('  %-16s: F(%d, %d) = %.2f, %s (n=%d sessions)' % (rw.group, rw.df_num, rw.df_den, rw.F, format_pval(rw.p),
                                                            rw.n_ses))

#%% Figure: matched - distant RF per direction (mean +- SEM over sessions), per pair group
fig, axes = plt.subplots(1, len(GROUPS), figsize=panel_figsize(len(GROUPS), 1), sharey=True)
for ig, g in enumerate(GROUPS):
    ax  = axes[ig]
    W   = dirdf[dirdf['group'] == g].pivot(index='session_id', columns='direction', values='matched_minus_distant')
    ax.plot(directions, W.to_numpy().T, color=clrs_groups[g], alpha=0.2, lw=0.4)
    shaded_error(directions, W.to_numpy(), error='sem', ax=ax, color=clrs_groups[g])
    ax.axhline(0, color='k', lw=0.5, ls=':')
    rw  = anova_df[anova_df['group'] == g].iloc[0]
    ax.set_title('%s (n=%d)\nF(%d,%d) = %.2f, %s' % (g, rw.n_ses, rw.df_num, rw.df_den, rw.F, format_pval(rw.p)),
                 color=clrs_groups[g])
    ax.set_xticks(directions[::4])
    ax.set_xlabel('Grating direction (deg)')
axes[0].set_ylabel('Matched - distant RF noise corr.\n(%g-%g vs %g-%g deg)' % (params['deltarf_center'] + params['deltarf_surround']))
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'NC_matched_distant_per_direction_V1PM_layers_%s_%s' % (params['rf_type'], params['calciumversion']))
dirdf.to_csv(os.path.join(savedir, 'NC_matched_distant_per_direction_V1PM_layers_%s_%s.csv'
                          % (params['rf_type'], params['calciumversion'])), index=False)
anova_df.to_csv(os.path.join(savedir, 'NC_matched_distant_per_direction_anova_V1PM_layers_%s_%s.csv'
                             % (params['rf_type'], params['calciumversion'])), index=False)

# %%
