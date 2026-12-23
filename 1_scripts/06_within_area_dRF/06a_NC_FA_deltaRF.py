# -*- coding: utf-8 -*-
"""
Within-area correlations vs delta RF, with and without the first FA mode. Same layout as 05a_NC_FA_delta_xy.
Grating stimuli (GR and GN sessions pooled): noise correlations per stimulus condition, averaged over conditions
(GR: direction, GN: orientation x speed), before and after removing per area and per condition the first factor of a
one-factor FA on the residuals (noise_corr_cond vs noise_corr_condFA). Spontaneous (SP): trace correlations with and
without the first FA mode per area (trace_corr vs trace_corr_FA). Loads the datasets (01a) and the correlations
stored by 01b (noise_corr / noise_corr_FA, trace_corr / trace_corr_FA, load_pairwise) and bins them per session by
delta RF (params['rf_type']): neurons with RF fit r2 > params['r2_thr'], all planes, depths and tuning classes;
within-area pairs closer than params['min_dist'] (xyz) are excluded. Curves are means over sessions +- SEM, per area
(V1-V1, PM-PM). (Until December 2026 this script read the binned sums of 04c_run_pipeline_grid.)
Per session, an exponential decay a * exp(-x / tau) + c is fitted to each curve (0-50 deg); tau is the decay
constant (deg).
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wilcoxon, median_abs_deviation
from scipy.optimize import curve_fit

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
from rfgeometry.utils.plot_lib import *  # shared colors, styling, panel_figsize, my_savefig, format_pval

savedir     = pipeline_dir('06a_NC_FA_deltaRF', 'out')

# RF version: the datasets hold the v2 RFs under the standard names (rf_az_F, rf_r2_F, ...; v1 as rf_*_F_v1, see 01a
# apply_rf_v2), and 01b's distmat_rf_F is computed from them, so rf_type 'F' is the v2 soma RF. There is no 'F_v2'.
rf_filter   = 'r2_%s' % params['r2_thr']         # neuron filter (label in the printout)
# stimulus sets: GR and GN are both gratings and pooled (each session counts once)
STIMSETS    = {'Grating Stimuli': ['GR', 'GN'], 'Spontaneous': ['SP']}
VARIANTS    = {'GR': ('noise_corr', 'noise_corr_FA'), 'GN': ('noise_corr', 'noise_corr_FA'),   # 01b fields: raw, FA
               'SP': ('trace_corr', 'trace_corr_FA')}
LABELS      = {'Grating Stimuli': {'raw': 'noise corr', 'FA': 'noise corr - FA mode 1'},
               'Spontaneous':     {'raw': 'trace corr', 'FA': 'trace corr - FA mode 1'}}
areapairs   = ['V1-V1', 'PM-PM']
AREALABELS  = {'V1-V1': 'V1', 'PM-PM': 'PM'}       # within-area pairs, labelled by area
clrs_areapairs = get_clr_area_pairs(areapairs)
edges       = np.arange(0, 75 + 1e-9, 2.5)      # deg, native delta RF bins (fits, near / far)
rebin       = 1                                 # native bins per plotted bin (1: 2.5 deg, 2: 5 deg)
xmax        = 50                                # deg, plotted and fitted range (= upper bound of params['deltarf_surround'])

xlabel      = '$\\Delta$RF (deg)'
xunit       = 'deg'
tau_bounds  = (0.5, 200)                        # deg; fits ending on a bound are discarded
tau_relse_thr = 1.0                             # discard fits with SE(tau) / tau above this: tau undetermined
tau_ymax    = 60                                # deg, y axis of the tau plot is clipped here (outliers as ^)
min_fitbins = 4                                 # min number of bins with data to fit a session's curve
# The decay is fitted on the native bins (not rebinned), each bin weighted by its number of pairs
# (sigma ~ 1/sqrt(n)); rebin is only used for the plotted curves.

#%% Load and bin per session: mean correlation per delta RF bin, per area pair and variant
def binned_sums(x, v, ok):
    """Sum, sum of squares and count of v per bin of x (edges), over the pairs in ok with finite x and v:
    (3, nbins)."""
    ok  = ok & np.isfinite(x) & np.isfinite(v) & (x >= edges[0]) & (x < edges[-1])
    b   = np.floor((x[ok] - edges[0]) / np.diff(edges[:2])).astype(np.int64)
    return np.stack([np.bincount(b, weights=w, minlength=len(edges) - 1) for w in [v[ok], v[ok] ** 2, None]])

def load_curves(protocol):
    """Returns delta RF bin centers and a dict (areapair, 'raw'/'FA') -> sessions x bins mean correlation,
    plus matched-RF (params['deltarf_center']) and distant-RF (params['deltarf_surround']) means per session."""
    sessions, _ = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
    nb      = ((len(edges) - 1) // rebin) * rebin
    c       = edges[:nb + 1:rebin][:-1] + np.diff(edges[:2]) * rebin / 2
    ec      = (edges[:-1] + edges[1:]) / 2
    sel     = lambda lohi: (ec >= lohi[0]) & (ec <= lohi[1])     # bounds inclusive (params)
    curves, native, nearfar = {}, {}, []
    for ses in sessions:
        for attr in ['calciumdata', 'respmat']:     # traces / responses not needed
            if hasattr(ses, attr):
                delattr(ses, attr)
        load_pairwise([ses], protocol=protocol, corr_fields=list(VARIANTS[protocol]),
                      pair_fields=['distmat_xyz', 'distmat_rf_' + params['rf_type']], delta_pref=False, sign=False)
        cd      = ses.celldata
        iu      = np.triu_indices(len(cd), k=1)
        area    = cd['roi_name'].to_numpy()
        good    = (cd['rf_r2_' + params['rf_type']] > params['r2_thr']).to_numpy()
        drf     = ses.distmat_rf[iu]
        pair_ok = good[iu[0]] & good[iu[1]] & (ses.distmat_xyz[iu] >= params['min_dist'])
        for ap in areapairs:
            a = ap.split('-')[0]
            for vk, v in zip(['raw', 'FA'], VARIANTS[protocol]):
                A   = binned_sums(drf, getattr(ses, v)[iu], pair_ok & (area[iu[0]] == a) & (area[iu[1]] == a))
                Ab  = A[:, :nb].reshape(3, -1, rebin).sum(-1)
                with np.errstate(invalid='ignore', divide='ignore'):
                    m = np.where(Ab[2] >= params['min_counts'], Ab[0] / Ab[2], np.nan)
                curves.setdefault((ap, vk), []).append(m)
                with np.errstate(invalid='ignore', divide='ignore'):
                    native.setdefault((ap, vk), []).append((A[0] / A[2], A[2]))   # native bins: mean, n pairs
                with np.errstate(invalid='ignore', divide='ignore'):
                    nearfar.append(dict(session_id='%s_%s' % (protocol, ses.session_id), areapair=ap,
                                        variant=vk,
                                        near=A[0, sel(params['deltarf_center'])].sum() / A[2, sel(params['deltarf_center'])].sum(),
                                        far=A[0, sel(params['deltarf_surround'])].sum() / A[2, sel(params['deltarf_surround'])].sum()))
        for f in list(VARIANTS[protocol]) + ['distmat_xyz', 'distmat_rf', 'distmat_rf_' + params['rf_type']]:
            if hasattr(ses, f):
                delattr(ses, f)
    del sessions
    native = {k: (np.array([m for m, _ in v]), np.array([n for _, n in v])) for k, v in native.items()}
    return c, {k: np.array(v) for k, v in curves.items()}, pd.DataFrame(nearfar), (ec, native)

def load_stimset(protocols):
    """Pool the sessions of several protocols (same bins)."""
    out = [load_curves(p) for p in protocols]
    c   = out[0][0]
    assert all(np.array_equal(o[0], c) for o in out), 'bins differ between protocols'
    curves  = {k: np.concatenate([o[1][k] for o in out], axis=0) for k in out[0][1]}
    nearfar = pd.concat([o[2] for o in out], ignore_index=True)
    ec      = out[0][3][0]
    native  = {k: tuple(np.concatenate([o[3][1][k][i] for o in out], axis=0) for i in range(2))
               for k in out[0][3][1]}
    return c, curves, nearfar, (ec, native)

data = {s: load_stimset(p) for s, p in STIMSETS.items()}
nses = {s: len(data[s][1][(areapairs[0], 'raw')]) for s in STIMSETS}

#%% Exponential decay fit per session
def expdecay(x, a, tau, c):
    return a * np.exp(-x / tau) + c

def fit_decay(x, y, n):
    """Weighted fit (n pairs per bin) of a * exp(-x / tau) + c (a >= 0). Returns (a, tau, c, relSE of tau); NaN if
    the fit fails, tau ends on a bound, there is no decay (a ~ 0), or tau is undetermined (relSE > tau_relse_thr).
    High-tau outliers have a good R2 but a nearly linear decline over the fitted range, so tau trades off against a
    and is not determined; R2 does not flag them, the SE of tau does."""
    ok = np.isfinite(y) & (n >= params['min_counts'])
    if ok.sum() < min_fitbins:
        return np.full(4, np.nan)
    x, y, n = x[ok], y[ok], n[ok]
    p0      = [max(y[0] - y[-1], 1e-4), np.clip((x[-1] - x[0]) / 3, tau_bounds[0] * 1.01, tau_bounds[1] * 0.99), y[-1]]
    try:
        popt, pcov = curve_fit(expdecay, x, y, p0=p0, sigma=1 / np.sqrt(n), maxfev=10000,
                            bounds=([0, tau_bounds[0], -np.inf], [np.inf, tau_bounds[1], np.inf]))
    except (RuntimeError, ValueError):
        return np.full(4, np.nan)
    relse = np.sqrt(pcov[1, 1]) / popt[1]
    if np.isclose(popt[1], tau_bounds[0], rtol=1e-3) or np.isclose(popt[1], tau_bounds[1], rtol=1e-3) \
            or popt[0] < 1e-6 or not np.isfinite(relse) or relse > tau_relse_thr:
        return np.append(np.full(3, np.nan), relse)
    return np.append(popt, relse)

fits = {}       # (stimset, areapair, 'raw') -> sessions x 4 (a, tau, c, relSE of tau)
for s in STIMSETS:
    ec, native = data[s][3]
    sel = ec < xmax
    for k, (Y, Nn) in native.items():
        if k[1] != 'raw':                   # decay constants only for the raw correlations
            continue
        fits[(s,) + k] = np.array([fit_decay(ec[sel], y[sel], n[sel]) for y, n in zip(Y, Nn)])

#%% Figure: mean correlation vs delta RF, both variants, per area (rows: stimulus sets)
fig, axes = plt.subplots(len(STIMSETS), 3, figsize=panel_figsize(3, len(STIMSETS)))
for i_s, s in enumerate(STIMSETS):
    c, curves = data[s][:2]
    for iap, ap in enumerate(areapairs):
        ax = axes[i_s, iap]
        for vk, ls in [('raw', '-'), ('FA', '--')]:
            shaded_error(c, curves[(ap, vk)], error='sem', ax=ax, color=clrs_areapairs[iap], linestyle=ls)
            ax.plot([], [], color=clrs_areapairs[iap], linestyle=ls, label=LABELS[s][vk])
        ax.axhline(0, color='k', lw=0.5, ls=':')
        ax.set_title('%s %s (n=%d)' % (s, ap, nses[s]), color=clrs_areapairs[iap])
        ax.set_xlabel(xlabel)
        ax.set_xlim([0, xmax])
        ax.set_ylabel('Mean correlation')
        ax.legend(frameon=False, fontsize=5)
    # Difference raw - FA: what the first FA mode contributes at each delta RF
    ax = axes[i_s, 2]
    for iap, ap in enumerate(areapairs):
        shaded_error(c, curves[(ap, 'raw')] - curves[(ap, 'FA')], error='sem', ax=ax, color=clrs_areapairs[iap])
        ax.plot([], [], color=clrs_areapairs[iap], label=ap)
    ax.axhline(0, color='k', lw=0.5, ls=':')
    ax.set_title('%s: removed by FA mode 1' % s)
    ax.set_xlabel(xlabel)
    ax.set_xlim([0, xmax])
    ax.set_ylabel('$\\Delta$ correlation (raw - FA)')
    ax.legend(frameon=False, fontsize=5)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'NC_vs_NC_FA_deltaRF_%s_%s' % (params['rf_type'], params['calciumversion']))

#%% Correlation relative to the distant-RF plateau (params['deltarf_surround']), per area (raw correlations only, no FA removal)
fig, axes = plt.subplots(1, len(STIMSETS), figsize=panel_figsize(len(STIMSETS), 1))
for i_s, s in enumerate(STIMSETS):
    c, curves = data[s][:2]
    ax = axes[i_s]
    farsel = (c >= params['deltarf_surround'][0]) & (c <= params['deltarf_surround'][1])
    for iap, ap in enumerate(areapairs):
        Y = curves[(ap, 'raw')]
        Y = Y - np.nanmean(Y[:, farsel], axis=1, keepdims=True)
        shaded_error(c, Y, error='sem', ax=ax, color=clrs_areapairs[iap])
        ax.plot([], [], color=clrs_areapairs[iap], label=AREALABELS[ap])
    ax.axhline(0, color='k', lw=0.5, ls=':')
    ax.set_title(s)
    ax.set_xlabel(xlabel)
    ax.set_xlim([0, xmax])
    ax.set_ylabel('Correlation - distant RF (%g-%g %s)' % (params['deltarf_surround'] + (xunit,)))
    ax.legend(frameon=False, fontsize=5)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Corr_relfar_deltaRF_V1_PM_%s_%s' % (params['rf_type'], params['calciumversion']))

#%% Figure: decay constant per session (raw correlations), V1 vs PM paired over sessions, median +- MAD
fig, axes = plt.subplots(1, len(STIMSETS), figsize=panel_figsize(len(STIMSETS), 1), sharey=True)
rows = []
for i_s, s in enumerate(STIMSETS):
    ax  = axes[i_s]
    T   = np.column_stack([fits[(s, ap, 'raw')][:, 1] for ap in areapairs])        # sessions x (V1, PM)
    Tc  = T if tau_ymax is None else np.minimum(T, tau_ymax)                       # clipped for display only
    ax.plot([0, 1], Tc.T, color='grey', alpha=0.3, lw=0.4)
    for iap, ap in enumerate(areapairs):
        inr = ~(T[:, iap] > Tc[:, iap])
        ax.scatter(np.full(inr.sum(), iap), T[inr, iap], s=4, color=clrs_areapairs[iap], alpha=0.6, linewidths=0)
        for v in T[~inr, iap]:                   # outliers above the clipped axis: triangle at the top + value
            ax.scatter(iap, tau_ymax, marker='^', s=8, color=clrs_areapairs[iap], clip_on=False, zorder=3)
            ax.text(iap - 0.08, tau_ymax, '%.0f' % v, ha='right', va='center', fontsize=5, color=clrs_areapairs[iap])
        n   = np.sum(np.isfinite(T[:, iap]))
        ax.errorbar(iap + 0.2, np.nanmedian(T[:, iap]), yerr=median_abs_deviation(T[:, iap], nan_policy='omit'),
                    fmt='o', color='k', markersize=2.5)     # median +- MAD: robust to the few long-tau sessions
        rows.append(dict(stimset=s, area=AREALABELS[ap], n_fit=n, n_ses=len(T),
                         tau_mean=np.nanmean(T[:, iap]), tau_sem=np.nanstd(T[:, iap]) / np.sqrt(n),
                         tau_median=np.nanmedian(T[:, iap]),
                         tau_mad=median_abs_deviation(T[:, iap], nan_policy='omit')))
    both = np.all(np.isfinite(T), axis=1)           # sessions with a valid fit in both areas
    p    = wilcoxon(T[both, 0], T[both, 1])[1] if both.sum() > 1 else np.nan
    for rw in rows[-len(areapairs):]:
        rw.update(n_paired=both.sum(), p_V1_vs_PM=p)
    ax.text(0.5, 1.02, '%s (n=%d)' % (format_pval(p), both.sum()), transform=ax.get_xaxis_transform(),
            ha='center', fontsize=5)
    ax.set_xticks(range(len(areapairs)))
    ax.set_xticklabels([AREALABELS[ap] for ap in areapairs])
    ax.set_xlim([-0.5, len(areapairs) - 0.3])
    ax.set_title(s, pad=8)
axes[0].set_ylim(bottom=0, top=tau_ymax)   # after all panels are drawn (shared y axis); means include outliers
axes[0].set_ylabel('Decay constant $\\tau$ (%s)' % xunit)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Tau_deltaRF_V1_PM_%s_%s' % (params['rf_type'], params['calciumversion']))
tau_df = pd.DataFrame(rows)
tau_df.to_csv(os.path.join(savedir, 'Tau_deltaRF_V1_PM_%s_%s.csv' % (params['rf_type'], params['calciumversion'])), index=False)
print('Decay constant tau (%s), median +- MAD (mean +- SEM) over sessions with a valid fit; V1 vs PM Wilcoxon signed-rank:'
      % xunit.replace('$\\mu$', 'u'))
for _, rw in tau_df.iterrows():
    print('  %-16s %s: %7.1f +- %5.1f (mean %7.1f +- %5.1f, %d/%d sessions) | V1 vs PM %s, n=%d paired'
          % (rw.stimset, rw.area, rw.tau_median, rw.tau_mad, rw.tau_mean, rw.tau_sem, rw.n_fit, rw.n_ses,
             format_pval(rw.p_V1_vs_PM), rw.n_paired))

#%% Statistics: matched RF, distant RF and decay amplitude (matched - distant) of both variants, paired over sessions
rows = []
print('Mean correlation matched RF (%g-%g deg) and distant RF (%g-%g deg), mean +- SEM over sessions (%s, RF %s, %s):'
      % (params['deltarf_center'] + params['deltarf_surround'] + (params['calciumversion'], params['rf_type'], rf_filter)))
for s in STIMSETS:
    nf = data[s][2]
    for ap in areapairs:
        w = nf[nf['areapair'] == ap].pivot(index='session_id', columns='variant', values=['near', 'far']).dropna()
        amp_raw = w[('near', 'raw')] - w[('far', 'raw')]
        amp_fa  = w[('near', 'FA')] - w[('far', 'FA')]
        p_amp   = wilcoxon(amp_raw, amp_fa)[1] if len(w) > 1 else np.nan
        for vk, amp in [('raw', amp_raw), ('FA', amp_fa)]:
            print('  %-16s %s (n=%d) %-22s matched %.4f +- %.4f, distant %.4f +- %.4f, matched-distant %.4f +- %.4f'
                  % (s, ap, len(w), LABELS[s][vk], w[('near', vk)].mean(), w[('near', vk)].sem(),
                     w[('far', vk)].mean(), w[('far', vk)].sem(), amp.mean(), amp.sem()))
        print('  %-16s %s amplitude raw vs FA %s' % (s, ap, format_pval(p_amp)))
        rows.append(dict(stimset=s, areapair=ap, n_ses=len(w),
                         near_raw=w[('near', 'raw')].mean(), far_raw=w[('far', 'raw')].mean(), amp_raw=amp_raw.mean(),
                         near_fa=w[('near', 'FA')].mean(), far_fa=w[('far', 'FA')].mean(), amp_fa=amp_fa.mean(),
                         p_amp=p_amp))
pd.DataFrame(rows).to_csv(os.path.join(savedir, 'NC_vs_NC_FA_deltaRF_nearfar_%s_%s.csv' % (params['rf_type'], params['calciumversion'])), index=False)

# %%
