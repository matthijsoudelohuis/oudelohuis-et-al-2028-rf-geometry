# -*- coding: utf-8 -*-
"""
State-dependent noise correlations within an area vs delta RF: stationary vs running trials (V1-V1 first; add
'PM-PM' to areapairs). Layout and choices as 06a_NC_FA_deltaRF (gratings only, GR and GN sessions pooled, each session
counts once): noise correlations per stimulus condition, averaged over conditions, without (raw) and with the first FA
mode removed per area and condition (FA), each computed from the stationary trials (mean running speed in the
response window < params['still_thr']) and from the running trials (> params['run_thr']) separately. Trial counts are
matched per condition (the larger state subsampled at random, corr_lib.state_trial_masks), so the two states have the
same number of trials and the FA mode is fitted on as many trials in each; sessions where no condition has
params['noise_min_trials'] trials in both states are left out. Correlations from 01b (STATE_FIELDS, load_pairwise).
Neurons with RF fit r2 > params['r2_thr'] (params['rf_type'], v2), within-area pairs closer than params['min_dist']
excluded. Per session: mean correlation per delta RF bin, matched (params['deltarf_center']) and distant
(params['deltarf_surround']) RF means, and an exponential decay a * exp(-x / tau) + c fitted on 0-50 deg (as 06a).
States compared paired over sessions (Wilcoxon signed-rank).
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
from rfgeometry.loaddata.pairwise import load_pairwise, STATE_FIELDS
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
from rfgeometry.utils.plot_lib import *  # shared colors, styling, panel_figsize, my_savefig, format_pval

savedir     = pipeline_dir('12a_NC_state_deltaRF_within', 'out')

protocols   = ['GR', 'GN']                      # gratings, pooled (each session counts once)
areapairs   = ['V1-V1']                         # within-area pairs; 'PM-PM' can be added
STATES      = ['still', 'run']
STATELABELS = {'still': 'Stationary (<%g cm/s)' % params['still_thr'], 'run': 'Running (>%g cm/s)' % params['run_thr']}
clrs_states = dict(zip(STATES, get_clr_states(STATES)))
VARIANTS    = {'raw': 'noise_corr_%s', 'FA': 'noise_corr_FA_%s'}     # 01b fields per state
VARLABELS   = {'raw': 'Noise corr.', 'FA': 'Noise corr. - FA mode 1'}
edges       = np.arange(0, 75 + 1e-9, 2.5)      # deg, delta RF bins (as 06a)
xmax        = 50                                # deg, plotted and fitted range
xlabel      = '$\\Delta$RF (deg)'
tau_bounds  = (0.5, 200)                        # deg; fits ending on a bound are discarded (as 06a)
tau_relse_thr = 1.0                             # discard fits with SE(tau) / tau above this: tau undetermined
tau_ymax    = 60                                # deg, y axis of the tau plot is clipped here (outliers as ^)
min_fitbins = 4                                 # min number of bins with data to fit a session's curve
tag         = '%s_%s' % (params['rf_type'], params['calciumversion'])

#%% Load and bin per session: mean correlation per delta RF bin, per area pair, state and variant
def binned_sums(x, v, ok):
    """Sum, sum of squares and count of v per bin of x (edges), over the pairs in ok with finite x and v: (3, nbins)."""
    ok  = ok & np.isfinite(x) & np.isfinite(v) & (x >= edges[0]) & (x < edges[-1])
    b   = np.floor((x[ok] - edges[0]) / np.diff(edges[:2])).astype(np.int64)
    return np.stack([np.bincount(b, weights=w, minlength=len(edges) - 1) for w in [v[ok], v[ok] ** 2, None]])

ec      = (edges[:-1] + edges[1:]) / 2
sel     = lambda lohi: (ec >= lohi[0]) & (ec <= lohi[1])     # bounds inclusive (params)
means, counts, nearfar, sesinfo = {}, {}, [], []
for protocol in protocols:
    sessions, _ = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
    for ses in sessions:
        speed   = np.asarray(ses.respmat_runspeed, dtype=float).ravel()
        for attr in ['calciumdata', 'respmat']:
            if hasattr(ses, attr):
                delattr(ses, attr)
        load_pairwise([ses], protocol=protocol, corr_fields=STATE_FIELDS,
                      pair_fields=['distmat_xyz', 'distmat_rf_' + params['rf_type']], delta_pref=False, sign=False)
        sid     = '%s_%s' % (protocol, ses.session_id)
        sesinfo.append(dict(session_id=sid, n_trials=len(speed), frac_still=np.mean(speed < params['still_thr']),
                            frac_run=np.mean(speed > params['run_thr']), n_matched=int(ses.state_ntrials[1])))
        if ses.state_ntrials[0] == 0:
            print('%s: not enough running trials (%.0f%% running), left out' % (sid, 100 * sesinfo[-1]['frac_run']))
            continue
        cd      = ses.celldata
        iu      = np.triu_indices(len(cd), k=1)
        area    = cd['roi_name'].to_numpy()
        good    = (cd['rf_r2_' + params['rf_type']] > params['r2_thr']).to_numpy()
        drf     = ses.distmat_rf[iu]
        pair_ok = good[iu[0]] & good[iu[1]] & (ses.distmat_xyz[iu] >= params['min_dist'])
        for ap in areapairs:
            a, b    = ap.split('-')
            ok      = pair_ok & (area[iu[0]] == a) & (area[iu[1]] == b)
            for st in STATES:
                for vk, field in VARIANTS.items():
                    A   = binned_sums(drf, getattr(ses, field % st)[iu], ok)
                    with np.errstate(invalid='ignore', divide='ignore'):
                        means.setdefault((ap, st, vk), []).append(A[0] / A[2])
                        counts.setdefault((ap, st, vk), []).append(A[2])
                        nearfar.append(dict(session_id=sid, areapair=ap, state=st, variant=vk,
                            near=A[0, sel(params['deltarf_center'])].sum() / A[2, sel(params['deltarf_center'])].sum(),
                            far=A[0, sel(params['deltarf_surround'])].sum() / A[2, sel(params['deltarf_surround'])].sum()))
        for f in STATE_FIELDS + ['distmat_xyz', 'distmat_rf', 'distmat_rf_' + params['rf_type']]:
            if hasattr(ses, f):
                delattr(ses, f)
    del sessions
means   = {k: np.array(v) for k, v in means.items()}             # sessions x bins
counts  = {k: np.array(v) for k, v in counts.items()}
nearfar = pd.DataFrame(nearfar)
nearfar['amp'] = nearfar['near'] - nearfar['far']
sesinfo = pd.DataFrame(sesinfo)
nses    = len(means[(areapairs[0], STATES[0], 'raw')])
print(sesinfo.to_string(index=False, float_format='%.2f'))
print('%d / %d sessions with a state split' % (nses, len(sesinfo)))
# display curves: bins with fewer than params['min_counts'] pairs are NaN
curves  = {k: np.where(counts[k] >= params['min_counts'], means[k], np.nan) for k in means}

#%% Exponential decay fit per session (as 06a), both variants and states
def expdecay(x, a, tau, c):
    return a * np.exp(-x / tau) + c

def fit_decay(x, y, n):
    """Weighted fit (n pairs per bin) of a * exp(-x / tau) + c (a >= 0). Returns (a, tau, c, relSE of tau); NaN if
    the fit fails, tau ends on a bound, there is no decay (a ~ 0), or tau is undetermined (relSE > tau_relse_thr)."""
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

xsel    = ec < xmax
fits    = {k: np.array([fit_decay(ec[xsel], y[xsel], n[xsel]) for y, n in zip(means[k], counts[k])]) for k in means}

#%% Helper: paired state comparison over sessions
def paired_states(ax, X, ylabel, ymax=None, center='mean'):
    """X: sessions x 2 (still, run). Lines per session, mean +- SEM (or median +- MAD), Wilcoxon p over the sessions
    with both values. ymax clips the display (values above as ^ with the value)."""
    Xc  = X if ymax is None else np.minimum(X, ymax)
    ax.plot([0, 1], Xc.T, color='grey', alpha=0.4, lw=0.4)
    for i, st in enumerate(STATES):
        inr = ~(X[:, i] > Xc[:, i])
        ax.scatter(np.full(inr.sum(), i), X[inr, i], s=5, color=clrs_states[st], alpha=0.8, linewidths=0, zorder=3)
        for v in X[~inr, i]:
            ax.scatter(i, ymax, marker='^', s=8, color=clrs_states[st], clip_on=False, zorder=3)
            ax.text(i - 0.08, ymax, '%.0f' % v, ha='right', va='center', fontsize=5, color=clrs_states[st])
        x   = X[:, i][np.isfinite(X[:, i])]
        if center == 'mean':
            ax.errorbar(i + 0.2, x.mean(), yerr=x.std(ddof=1) / np.sqrt(len(x)), fmt='o', color='k', markersize=2.5)
        else:
            ax.errorbar(i + 0.2, np.median(x), yerr=median_abs_deviation(x), fmt='o', color='k', markersize=2.5)
    both = np.all(np.isfinite(X), axis=1)
    p    = wilcoxon(X[both, 0], X[both, 1])[1] if both.sum() > 1 else np.nan
    ax.text(0.5, 1.02, '%s (n=%d)' % (format_pval(p), both.sum()), transform=ax.get_xaxis_transform(),
            ha='center', fontsize=5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Still', 'Run'])
    ax.set_xlim([-0.5, 1.5])
    ax.set_ylabel(ylabel)
    return p, both.sum()

#%% Figure: mean noise correlation vs delta RF, stationary vs running (rows: raw, FA mode 1 removed)
for ap in areapairs:
    fig, axes = plt.subplots(2, 3, figsize=panel_figsize(3, 2))
    farsel = (ec >= params['deltarf_surround'][0]) & (ec <= params['deltarf_surround'][1])
    for iv, vk in enumerate(VARIANTS):
        ax = axes[iv, 0]
        for st in STATES:
            shaded_error(ec, curves[(ap, st, vk)], error='sem', ax=ax, color=clrs_states[st])
            ax.plot([], [], color=clrs_states[st], label=STATELABELS[st])
        ax.set_ylabel('Mean %s' % VARLABELS[vk].lower())
        ax.set_title('%s %s (n=%d sessions)' % (ap, VARLABELS[vk], nses))
        # relative to the distant-RF plateau: the shape of the decay, independent of the overall level
        ax = axes[iv, 1]
        for st in STATES:
            Y = curves[(ap, st, vk)]
            shaded_error(ec, Y - np.nanmean(Y[:, farsel], axis=1, keepdims=True), error='sem', ax=ax,
                         color=clrs_states[st])
        ax.set_ylabel('Corr. - distant RF (%g-%g deg)' % params['deltarf_surround'])
        ax.set_title('Relative to distant RF')
        # paired difference per session
        ax = axes[iv, 2]
        shaded_error(ec, curves[(ap, 'run', vk)] - curves[(ap, 'still', vk)], error='sem', ax=ax, color='k')
        ax.set_ylabel('$\\Delta$ corr. (run - still)')
        ax.set_title('Running - stationary')
        for ax in axes[iv]:
            ax.axhline(0, color='k', lw=0.5, ls=':')
            ax.set_xlim([0, xmax])
            ax.set_xlabel(xlabel)
    axes[0, 0].legend(frameon=False, fontsize=5)
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout()
    my_savefig(fig, savedir, 'NC_state_deltaRF_%s_%s' % (ap, tag))

#%% Figure: decay constant, matched RF, distant RF and matched - distant per session, stationary vs running
rows = []
for ap in areapairs:
    fig, axes = plt.subplots(2, 4, figsize=panel_figsize(4, 2))
    for iv, vk in enumerate(VARIANTS):
        T   = np.column_stack([fits[(ap, st, vk)][:, 1] for st in STATES])
        p, n = paired_states(axes[iv, 0], T, 'Decay constant $\\tau$ (deg)', ymax=tau_ymax, center='median')
        axes[iv, 0].set_ylim([0, tau_ymax])
        axes[iv, 0].set_title(VARLABELS[vk], pad=8)
        rows.append(dict(areapair=ap, variant=vk, measure='tau', n_paired=n, p=p,
                         **{'%s_median' % st: np.nanmedian(T[:, i]) for i, st in enumerate(STATES)},
                         **{'%s_mad' % st: median_abs_deviation(T[:, i], nan_policy='omit') for i, st in enumerate(STATES)}))
        nf  = nearfar[(nearfar['areapair'] == ap) & (nearfar['variant'] == vk)]
        for im, (m, lab) in enumerate([('near', 'Matched RF (%g-%g deg)' % params['deltarf_center']),
                                       ('far', 'Distant RF (%g-%g deg)' % params['deltarf_surround']),
                                       ('amp', 'Matched - distant RF')]):
            X   = nf.pivot(index='session_id', columns='state', values=m)[STATES].to_numpy()
            p, n = paired_states(axes[iv, im + 1], X, lab)
            axes[iv, im + 1].axhline(0, color='k', lw=0.5, ls=':')
            axes[iv, im + 1].set_title(VARLABELS[vk], pad=8)
            rows.append(dict(areapair=ap, variant=vk, measure=m, n_paired=n, p=p,
                             **{'%s_mean' % st: np.nanmean(X[:, i]) for i, st in enumerate(STATES)},
                             **{'%s_sem' % st: np.nanstd(X[:, i], ddof=1) / np.sqrt(np.sum(np.isfinite(X[:, i])))
                                for i, st in enumerate(STATES)}))
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout()
    my_savefig(fig, savedir, 'NC_state_tau_nearfar_%s_%s' % (ap, tag))
stats = pd.DataFrame(rows)
stats.to_csv(os.path.join(savedir, 'NC_state_stats_%s.csv' % tag), index=False)
print('Stationary vs running (%s, RF %s, r2 > %g), Wilcoxon signed-rank over sessions:'
      % (params['calciumversion'], params['rf_type'], params['r2_thr']))
for _, r in stats.iterrows():
    if r.measure == 'tau':
        print('  %s %-4s tau   still %5.1f +- %4.1f, run %5.1f +- %4.1f deg (median +- MAD) %s, n=%d'
              % (r.areapair, r.variant, r.still_median, r.still_mad, r.run_median, r.run_mad, format_pval(r.p), r.n_paired))
    else:
        print('  %s %-4s %-5s still %.4f +- %.4f, run %.4f +- %.4f (mean +- SEM) %s, n=%d'
              % (r.areapair, r.variant, r.measure, r.still_mean, r.still_sem, r.run_mean, r.run_sem, format_pval(r.p),
                 r.n_paired))

# %%
