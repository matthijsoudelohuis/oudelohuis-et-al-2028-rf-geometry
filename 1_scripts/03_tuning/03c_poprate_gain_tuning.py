# -*- coding: utf-8 -*-
"""
Gain modulation of direction tuning by the population rate in GR, per preferred direction of the neurons: average
tuning curves in 5 quantiles of the population rate, for neurons preferring each of the 16 stimulus directions (V1 and
PM separately). Is the modulation stronger for neurons preferring horizontal motion (90, 270 deg: vertical bars), whose
noise correlations are higher (06q)?

Choices that avoid spurious gain:
- Quantiles are made within each stimulus direction (equal trial numbers per direction x quantile), so the population
  rate does not carry the stimulus.
- The neurons of an area are split in random halves: the tuning curves of one half are sorted by the population rate of
  the other half, and vice versa, so a neuron's own noise does not sort its trials.
- Preferred direction (argmax) from one half of the trials, tuning curve from the other half, and vice versa: otherwise
  noisy high-rate trials would determine the preference and inflate their own peak.
Population rate: mean over neurons of the activity, z-scored per neuron over all trials ('z', shown in the figures), or
z-scored within each stimulus direction ('zdir': equal weight for driven and undriven neurons; control in the table).
Responses are divided by each neuron's mean response over all trials (1 = mean). Per quantile the tuning curve is
regressed on the mean curve over quantiles: slope = multiplicative gain, intercept = additive offset.
Group means per session (>= min_neurons), then mean +- SEM and t-tests across sessions (not corrected).
Orientation convention: 0 = horizontal bar moving up, 90 = vertical bar moving right (Marques et al. 2018).
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.utils.plot_lib import *
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir     = pipeline_dir('03c_poprate_gain_tuning', 'out')

#%% Load the GR dataset (01a)
sessions, nSessions = load_dataset('dataset_GR_%s_2_all' % params['calciumversion'])

nquant      = 5
tuned_thr   = 0.025         # local override of params['tuned_thr']: tuning_var threshold, keeps enough neurons per direction
min_neurons = 10            # per preferred direction and session
nsplits     = 5             # random splits of the neurons in halves, averaged
areas       = params['areas']
ratetypes   = ['z', 'zdir']
udirs       = np.arange(0, 360, 22.5)
ndirs       = len(udirs)

#%% Tuning curves per preferred direction and population rate quantile
def rate_quantiles(rate, istim, nquant):
    """Quantile (0..nquant-1) of each trial's population rate among the trials of the same stimulus."""
    q       = np.zeros(len(rate), dtype=int)
    for s in np.unique(istim):
        idx     = np.where(istim == s)[0]
        q[idx]  = (stats.rankdata(rate[idx], method='ordinal').astype(int) - 1) * nquant // len(idx)
    return q


def cond_means(X, cond, ncond):
    """Mean of X (neurons x trials) per condition (neurons x ncond; NaN for empty conditions)."""
    D       = np.zeros((X.shape[1], ncond))
    D[np.arange(X.shape[1]), cond] = 1
    n       = D.sum(axis=0)
    return (X @ D) / np.where(n > 0, n, np.nan)


# curves: (ratetypes, areas, sessions, preferred direction, stimulus direction, quantile); rates: without preferred dir
curves      = np.full((len(ratetypes), len(areas), nSessions, ndirs, ndirs, nquant), np.nan)
rates       = np.full((len(ratetypes), len(areas), nSessions, ndirs, nquant), np.nan)
ncells      = np.zeros((len(areas), nSessions, ndirs))
rng         = np.random.default_rng(0)
for ises, ses in enumerate(sessions):
    istim   = np.searchsorted(udirs, ses.trialdata['Orientation'].to_numpy(float))
    assert np.array_equal(udirs[istim], ses.trialdata['Orientation'].to_numpy(float))
    for iarea, area in enumerate(areas):
        inarea  = np.asarray(ses.celldata['roi_name'] == area)
        if inarea.sum() < 2 * min_neurons:
            continue
        X       = np.asarray(ses.respmat, dtype=float)[inarea]
        tuned   = np.asarray(ses.celldata['tuning_var'] > tuned_thr)[inarea]
        ok      = np.all(np.isfinite(X), axis=1) & (X.std(axis=1) > 0) & (X.mean(axis=1) > 0)
        X, tuned = X[ok], tuned[ok]
        Z       = {'z': stats.zscore(X, axis=1)}
        R       = X - cond_means(X, istim, ndirs)[:, istim]
        sd      = np.sqrt(cond_means(R**2, istim, ndirs))[:, istim]
        Z['zdir'] = np.divide(R, sd, out=np.zeros_like(R), where=sd > 0)
        X       = X / X.mean(axis=1, keepdims=True)
        for it, ratetype in enumerate(ratetypes):
            csum, wsum, rsum = np.zeros((ndirs, ndirs, nquant)), np.zeros(ndirs), np.zeros((ndirs, nquant))
            for isplit in range(nsplits):
                half    = rng.permutation(len(X)) % 2
                for h in [0, 1]:
                    rate    = Z[ratetype][half != h].mean(axis=0)
                    q       = rate_quantiles(rate, istim, nquant)
                    cond    = istim * nquant + q
                    rsum    += cond_means(rate[None], cond, ndirs * nquant).reshape(ndirs, nquant) / (2 * nsplits)
                    fold    = np.zeros(len(rate), dtype=int)          # trial halves, balanced per direction x quantile
                    for c in np.unique(cond):
                        idx         = rng.permutation(np.where(cond == c)[0])
                        fold[idx]   = (np.arange(len(idx)) + rng.integers(2)) % 2
                    Xh      = X[(half == h) & tuned]
                    for f in [0, 1]:
                        ipref   = np.argmax(cond_means(Xh[:, fold != f], istim[fold != f], ndirs), axis=1)
                        M       = cond_means(Xh[:, fold == f], cond[fold == f], ndirs * nquant).reshape(-1, ndirs, nquant)
                        for d in range(ndirs):
                            csum[d] += M[ipref == d].sum(axis=0)
                            wsum[d] += np.sum(ipref == d)
            n       = wsum / (2 * nsplits)                            # mean number of neurons per preferred direction
            good    = n >= min_neurons
            curves[it, iarea, ises, good] = csum[good] / wsum[good][:, None, None]
            rates[it, iarea, ises]        = rsum
            ncells[iarea, ises]           = n
    print('%s: %d trials per direction, neurons V1 %d, PM %d' % (ses.session_id, np.bincount(istim).min(),
                                                               *ncells[:, ises].sum(axis=1)), flush=True)
print('fraction of empty (NaN) curve points in included groups: %.4f'
      % np.mean(np.isnan(curves[np.isfinite(curves).any(axis=(-1, -2))])))

#%% Gain (slope) and offset (intercept) per quantile, and the high - low rate modulation
slope       = np.full(curves.shape[:4] + (nquant,), np.nan)
offset      = np.full(curves.shape[:4] + (nquant,), np.nan)
for idx in np.argwhere(np.isfinite(curves).all(axis=(-1, -2))):
    C       = curves[tuple(idx)]
    for q in range(nquant):
        slope[tuple(idx) + (q,)], offset[tuple(idx) + (q,)] = np.polyfit(C.mean(axis=1), C[:, q], 1)
rate_range  = rates[..., -1] - rates[..., 0]                          # (ratetypes, areas, sessions, stimulus direction)
modulation  = curves[..., -1] - curves[..., 0]                        # (..., preferred, stimulus direction)
idiag       = np.arange(ndirs)
mod_pref    = modulation[..., idiag, idiag]                           # at the preferred direction
mod_unit    = mod_pref / rate_range                                   # per unit of population rate
ratio_pref  = curves[..., idiag, idiag, -1] / curves[..., idiag, idiag, 0]
measures    = {'gain slope Q5 - Q1': slope[..., -1] - slope[..., 0], 'offset Q5 - Q1': offset[..., -1] - offset[..., 0],
               'response at pref. dir Q5 - Q1': mod_pref, 'response at pref. dir Q5 / Q1': ratio_pref,
               'response at pref. dir Q5 - Q1 per unit rate': mod_unit, 'rate range Q5 - Q1 (stimulus dir)': rate_range}

rows, tests = [], []
ihor, iver  = [np.where(np.isin(udirs, d))[0] for d in ([90, 270], [0, 180])]
for it, ratetype in enumerate(ratetypes):
    for iarea, area in enumerate(areas):
        for name, M in measures.items():
            for ises, ses in enumerate(sessions):
                for d in range(ndirs):
                    rows.append(dict(ratetype=ratetype, area=area, measure=name, session_id=ses.session_id, direction=udirs[d],
                                     nneurons=ncells[iarea, ises, d], value=M[it, iarea, ises, d]))
            H, V    = M[it, iarea][:, ihor].mean(axis=1), M[it, iarea][:, iver].mean(axis=1)
            ok      = np.isfinite(H) & np.isfinite(V)
            if ok.sum() > 2:
                tests.append(dict(ratetype=ratetype, area=area, measure=name, nses=ok.sum(), horizontal=H[ok].mean(),
                                  vertical=V[ok].mean(), diff=(H - V)[ok].mean(), diff_sem=stats.sem((H - V)[ok]),
                                  p=stats.ttest_rel(H[ok], V[ok]).pvalue))
pd.DataFrame(rows).to_csv(os.path.join(savedir, 'Poprate_gain_per_session_GR.csv'), index=False)
tests       = pd.DataFrame(tests)
tests.to_csv(os.path.join(savedir, 'Poprate_gain_horizontal_vs_vertical_GR.csv'), index=False)
print(tests.round(4).to_string(index=False))

#%% Figure: tuning curves per population rate quantile, one panel per preferred direction (mean +- SEM over sessions)
def mean_sem(A, axis=0):
    n       = np.sum(np.isfinite(A), axis=axis)
    return np.nanmean(A, axis=axis), np.nanstd(A, axis=axis, ddof=1) / np.sqrt(n)


qcolors     = plt.get_cmap('viridis')(np.linspace(0, 0.9, nquant))
qlabels     = ['Q%d%s' % (q + 1, {0: ' (low rate)', nquant - 1: ' (high rate)'}.get(q, '')) for q in range(nquant)]
wrap        = np.append(idiag, 0)
for iarea, area in enumerate(areas):
    fig, axes = plt.subplots(2, 8, figsize=panel_figsize(8, 2), sharex=True, sharey=True)
    for d, ax in enumerate(axes.flat):
        C       = curves[0, iarea, :, d]
        nses    = np.isfinite(C[:, 0, 0]).sum()
        ax.set_title('pref %g° (n=%d ses.)' % (udirs[d], nses), fontsize=6)
        ax.axvline(udirs[d], color='grey', lw=0.5, ls=':')
        ax.set_xticks([0, 90, 180, 270, 360])
        if nses > 1:
            m, s = mean_sem(C)
            for q in range(nquant):
                ax.errorbar(np.append(udirs, 360), m[wrap, q], s[wrap, q], color=qcolors[q], label=qlabels[q])
    for ax in axes[1]:
        ax.set_xlabel('Stimulus direction (deg)')
    for ax in axes[:, 0]:
        ax.set_ylabel('Response (/ neuron mean)')
    fig.suptitle('%s: tuning per population rate quantile (within stimulus direction)' % area, fontsize=7)
    fig.tight_layout(rect=(0, 0, 0.95, 1))
    fig.legend(*axes[0, 4].get_legend_handles_labels(), frameon=False, fontsize=6, loc='center right')
    my_savefig(fig, savedir, 'Tuning_per_poprate_quantile_prefdirs_%s_GR' % area)

#%% Summary: aligned curves, gain and offset, modulation at the preferred direction, rate range, preferred x stimulus map
fig, axes   = plt.subplots(len(areas), 6, figsize=panel_figsize(6, len(areas)))
for iarea, area in enumerate(areas):
    ax      = axes[iarea, 0]
    A       = np.stack([np.roll(curves[0, iarea, :, d], ndirs // 2 - d, axis=1) for d in range(ndirs)], axis=1)
    m, s    = mean_sem(np.nanmean(A, axis=1))
    for q in range(nquant):
        ax.errorbar(udirs - 180, m[:, q], s[:, q], color=qcolors[q], label=qlabels[q])
    ax.set_xticks([-180, -90, 0, 90])
    ax.set_xlabel('Stimulus - pref. direction (deg)')
    ax.set_ylabel('%s response (/ mean)' % area)
    ax.legend(frameon=False, fontsize=4)
    for ax, M, ylabel in [(axes[iarea, 1], slope, 'Gain (slope)'), (axes[iarea, 2], offset, 'Offset (intercept)')]:
        for q in range(nquant):
            ax.errorbar(udirs, *mean_sem(M[0, iarea, ..., q]), color=qcolors[q])
        ax.set_ylabel(ylabel)
        ax.set_xlabel('Preferred direction (deg)')
    for ax, M, ylabel, xlabel in [(axes[iarea, 3], mod_pref, 'Q5 - Q1 at pref. dir', 'Preferred direction (deg)'),
                                  (axes[iarea, 4], rate_range, 'Pop. rate range Q5 - Q1 (z)', 'Stimulus direction (deg)')]:
        ax.errorbar(udirs, *mean_sem(M[0, iarea]), color='k', marker='o', ms=2)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
    for ax in axes[iarea, 1:5]:
        ax.set_xticks([0, 90, 180, 270])
    ax      = axes[iarea, 5]
    im      = ax.pcolormesh(udirs, udirs, np.nanmean(modulation[0, iarea], axis=0), cmap='magma', shading='nearest')
    ax.set_xticks([0, 90, 180, 270])
    ax.set_yticks([0, 90, 180, 270])
    ax.set_xlabel('Stimulus direction (deg)')
    ax.set_ylabel('Preferred direction (deg)')
    ax.set_title('Q5 - Q1 response', fontsize=6)
    fig.colorbar(im, ax=ax)
fig.tight_layout()
my_savefig(fig, savedir, 'Poprate_gain_summary_GR')
