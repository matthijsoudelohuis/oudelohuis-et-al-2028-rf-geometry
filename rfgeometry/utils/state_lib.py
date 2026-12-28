# -*- coding: utf-8 -*-
"""
State-dependent correlations vs delta RF (12_behavioral_state): stationary vs running, from the state-split
correlations stored by 01b (pairwise.STATE_FIELDS for GR/GN noise correlations, STATE_FIELDS_SP for SP trace
correlations; samples matched in number between the states, see corr_lib.state_trial_masks / state_bin_masks).
Per session and area pair: mean correlation per delta RF bin, matched (params['deltarf_center']) and distant
(params['deltarf_surround']) RF means, and the exponential decay a * exp(-dRF / tau) + c (decay_lib: per session,
and on the mean curve with a bootstrap over sessions, the same resamples for both states, so the difference is
paired). Used by 12a (within area) and 12b (V1-PM).
Area pairs 'A-A': unordered pairs within area A closer than params['min_dist'] (xyz) excluded (as 06a); 'A-B': all
pairs of an A and a B neuron (as 07a).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wilcoxon, median_abs_deviation

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise, STATE_FIELDS, STATE_FIELDS_SP
from rfgeometry.utils import decay_lib
from rfgeometry.utils.params import params
from rfgeometry.utils.plot_lib import (get_clr_states, shaded_error, format_pval, panel_figsize, my_savefig)

STATES      = ['still', 'run']
VARIANTS    = ['raw', 'FA']
# stimulus set -> (protocols, correlation); GR and GN are both gratings and pooled (each session counts once)
STIMSETS    = {'Grating Stimuli': (['GR', 'GN'], 'noise_corr'), 'Spontaneous': (['SP'], 'trace_corr')}
STIMTAGS    = {'Grating Stimuli': 'GRGN', 'Spontaneous': 'SP'}
CORRLABELS  = {'noise_corr': 'Noise corr.', 'trace_corr': 'Trace corr.'}
SAMPLELABEL = {'noise_corr': 'trials', 'trace_corr': 'bins'}


def state_field(base, variant, state):
    """01b field, e.g. ('noise_corr', 'FA', 'run') -> 'noise_corr_FA_run'."""
    return '%s%s_%s' % (base, '_FA' if variant == 'FA' else '', state)


def state_labels():
    return {'still': 'Stationary (<%g cm/s)' % params['still_thr'], 'run': 'Running (>%g cm/s)' % params['run_thr']}


def variant_label(base, variant):
    return CORRLABELS[base] + (' - FA mode 1' if variant == 'FA' else '')


def _binned_sums(x, v, edges):
    """Sum and count of v per bin of x (edges), over the finite pairs: (2, nbins)."""
    ok  = np.isfinite(x) & np.isfinite(v) & (x >= edges[0]) & (x < edges[-1])
    b   = np.floor((x[ok] - edges[0]) / np.diff(edges[:2])).astype(np.int64)
    return np.stack([np.bincount(b, weights=w, minlength=len(edges) - 1) for w in [v[ok], None]])


def _pair_index(ses, areapair):
    """Index arrays (rows, cols) into the N x N matrices for the pairs of areapair (see the module docstring), with
    both neurons passing the RF fit filter (r2 > params['r2_thr'] on params['rf_type'])."""
    cd      = ses.celldata
    area    = cd['roi_name'].to_numpy()
    good    = (cd['rf_r2_' + params['rf_type']] > params['r2_thr']).to_numpy()
    a, b    = areapair.split('-')
    if a == b:
        iu  = np.triu_indices(len(cd), k=1)
        ok  = good[iu[0]] & good[iu[1]] & (area[iu[0]] == a) & (area[iu[1]] == a) \
              & (ses.distmat_xyz[iu] >= params['min_dist'])
        return iu[0][ok], iu[1][ok]
    ia, ib  = np.where(good & (area == a))[0], np.where(good & (area == b))[0]
    r, c    = np.meshgrid(ia, ib, indexing='ij')
    return r.ravel(), c.ravel()


def load_state_curves(stimset, areapairs, edges, min_samples=100):
    """Bin the state-split correlations of every session of a stimulus set (STIMSETS) by delta RF. Sessions with fewer
    than min_samples matched trials (GR/GN) or bins (SP) per state are left out. Returns a dict with
    means / counts: (areapair, state, variant) -> sessions x bins (mean correlation, number of pairs),
    nearfar: DataFrame (session_id, areapair, state, variant, near, far, amp = near - far),
    sesinfo: DataFrame per session (fraction of samples stationary / running, matched samples per state, used)."""
    protocols, base = STIMSETS[stimset]
    fields  = STATE_FIELDS if base == 'noise_corr' else STATE_FIELDS_SP
    ec      = (edges[:-1] + edges[1:]) / 2
    sel     = lambda lohi: (ec >= lohi[0]) & (ec <= lohi[1])     # bounds inclusive (params)
    means, counts, nearfar, sesinfo = {}, {}, [], []
    for protocol in protocols:
        sessions, _ = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
        for ses in sessions:
            speed   = np.asarray(ses.respmat_runspeed if protocol != 'SP' else ses.runspeed_F, dtype=float).ravel()
            for attr in ['calciumdata', 'respmat']:
                if hasattr(ses, attr):
                    delattr(ses, attr)
            load_pairwise([ses], protocol=protocol, corr_fields=fields,
                          pair_fields=['distmat_xyz', 'distmat_rf_' + params['rf_type']], delta_pref=False, sign=False)
            sid     = '%s_%s' % (protocol, ses.session_id)
            used    = ses.state_ntrials[0] >= min_samples
            sesinfo.append(dict(session_id=sid, frac_still=np.mean(speed < params['still_thr']),
                                frac_run=np.mean(speed > params['run_thr']), n_matched=int(ses.state_ntrials[0]),
                                used=used))
            if used:
                for ap in areapairs:
                    r, c    = _pair_index(ses, ap)
                    drf     = ses.distmat_rf[r, c]
                    for st in STATES:
                        for vk in VARIANTS:
                            A   = _binned_sums(drf, getattr(ses, state_field(base, vk, st))[r, c], edges)
                            with np.errstate(invalid='ignore', divide='ignore'):
                                means.setdefault((ap, st, vk), []).append(A[0] / A[1])
                                counts.setdefault((ap, st, vk), []).append(A[1])
                                near = A[0, sel(params['deltarf_center'])].sum() / A[1, sel(params['deltarf_center'])].sum()
                                far  = A[0, sel(params['deltarf_surround'])].sum() / A[1, sel(params['deltarf_surround'])].sum()
                            nearfar.append(dict(session_id=sid, areapair=ap, state=st, variant=vk, near=near, far=far,
                                                amp=near - far))
            for f in fields + ['state_ntrials', 'distmat_xyz', 'distmat_rf', 'distmat_rf_' + params['rf_type']]:
                if hasattr(ses, f):
                    delattr(ses, f)
        del sessions
    sesinfo = pd.DataFrame(sesinfo)
    print('%s: %d / %d sessions with >= %d matched %s per state'
          % (stimset, sesinfo['used'].sum(), len(sesinfo), min_samples, SAMPLELABEL[base]))
    return dict(stimset=stimset, base=base, ec=ec, means={k: np.array(v) for k, v in means.items()},
                counts={k: np.array(v) for k, v in counts.items()}, nearfar=pd.DataFrame(nearfar), sesinfo=sesinfo)


def fit_state_decay(res, xmax, n_boot=1000):
    """Exponential decay fits (decay_lib) on 0-xmax: per session (res['tau']: (areapair, state, variant) -> sessions x
    4 (a, tau, c, relSE)) and on the mean curve over sessions with a bootstrap over sessions, still and run from the
    same resamples (res['tau_mean']: (areapair, variant) -> dict obs (2 states x 3), tb (n_boot x 2), ci per state,
    and the run - still difference: ci_diff, p_diff)."""
    ec, xs  = res['ec'], res['ec'] < xmax
    res['tau'], res['tau_mean'] = {}, {}
    for k in res['means']:
        res['tau'][k] = np.array([decay_lib.fit_decay(ec[xs], y[xs], n[xs], params['min_counts'])
                                  for y, n in zip(res['means'][k], res['counts'][k])])
    for ap in {k[0] for k in res['means']}:
        for vk in VARIANTS:
            M   = np.stack([np.where(res['counts'][(ap, st, vk)] >= params['min_counts'],
                                     res['means'][(ap, st, vk)], np.nan)[:, xs] for st in STATES], axis=1)
            obs, tb = decay_lib.bootstrap_mean_tau(M, ec[xs], n_boot=n_boot)
            lo, hi, p = decay_lib.boot_diff(tb[:, 1], tb[:, 0])
            res['tau_mean'][(ap, vk)] = dict(obs=obs, tb=tb, ci=[decay_lib.boot_ci(tb[:, i]) for i in range(2)],
                                             ci_diff=(lo, hi), p_diff=p)
    return res


def curves(res, ap, st, vk):
    """Sessions x bins mean correlation, NaN in bins with fewer than params['min_counts'] pairs."""
    return np.where(res['counts'][(ap, st, vk)] >= params['min_counts'], res['means'][(ap, st, vk)], np.nan)


def plot_state_curves(res, ap, xmax, savedir=None):
    """Rows: raw, FA mode 1 removed. Columns: mean correlation vs delta RF per state (+ the decay fitted to the mean
    curve, dotted), relative to the distant-RF mean, running - stationary per session."""
    ec, base    = res['ec'], res['base']
    clrs        = dict(zip(STATES, get_clr_states(STATES)))
    labels      = state_labels()
    farsel      = (ec >= params['deltarf_surround'][0]) & (ec <= params['deltarf_surround'][1])
    nses        = len(res['means'][(ap, STATES[0], 'raw')])
    xf          = np.linspace(0, xmax, 200)
    fig, axes   = plt.subplots(2, 3, figsize=panel_figsize(3, 2))
    for iv, vk in enumerate(VARIANTS):
        ax  = axes[iv, 0]
        for ist, st in enumerate(STATES):
            shaded_error(ec, curves(res, ap, st, vk), error='sem', ax=ax, color=clrs[st])
            ax.plot([], [], color=clrs[st], label=labels[st])
            if 'tau_mean' in res and np.all(np.isfinite(res['tau_mean'][(ap, vk)]['obs'][ist])):
                ax.plot(xf, decay_lib.expdecay(xf, *res['tau_mean'][(ap, vk)]['obs'][ist]), color=clrs[st],
                        ls=':', lw=0.8)
        ax.set_ylabel('Mean %s' % variant_label(base, vk).replace('Noise corr.', 'noise corr.')
                      .replace('Trace corr.', 'trace corr.'))
        ax.set_title('%s %s (n=%d)\n%s' % (STIMTAGS[res['stimset']], ap, nses, variant_label(base, vk)))
        ax  = axes[iv, 1]
        for st in STATES:
            Y   = curves(res, ap, st, vk)
            shaded_error(ec, Y - np.nanmean(Y[:, farsel], axis=1, keepdims=True), error='sem', ax=ax, color=clrs[st])
        ax.set_ylabel('Corr. - distant RF (%g-%g deg)' % params['deltarf_surround'])
        ax.set_title('Relative to distant RF')
        ax  = axes[iv, 2]
        shaded_error(ec, curves(res, ap, 'run', vk) - curves(res, ap, 'still', vk), error='sem', ax=ax, color='k')
        ax.set_ylabel('$\\Delta$ corr. (run - still)')
        ax.set_title('Running - stationary')
        for ax in axes[iv]:
            ax.axhline(0, color='k', lw=0.5, ls=':')
            ax.set_xlim([0, xmax])
            ax.set_xlabel('$\\Delta$RF (deg)')
    axes[0, 0].legend(frameon=False, fontsize=5)
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout()
    if savedir is not None:
        my_savefig(fig, savedir, 'Corr_state_deltaRF_%s_%s_%s_%s' % (STIMTAGS[res['stimset']], ap, params['rf_type'],
                                                                      params['calciumversion']))
    return fig


def _paired_states(ax, X, ylabel, ymax=None, center='mean'):
    """X: sessions x 2 (still, run). Lines per session, mean +- SEM (or median +- MAD), Wilcoxon p over the sessions
    with both values. ymax clips the display (values above as ^ with the value). Returns p, n paired."""
    clrs    = dict(zip(STATES, get_clr_states(STATES)))
    Xc      = X if ymax is None else np.minimum(X, ymax)
    ax.plot([0, 1], Xc.T, color='grey', alpha=0.4, lw=0.4)
    for i, st in enumerate(STATES):
        inr = ~(X[:, i] > Xc[:, i])
        ax.scatter(np.full(inr.sum(), i), X[inr, i], s=5, color=clrs[st], alpha=0.8, linewidths=0, zorder=3)
        for v in X[~inr, i]:
            ax.scatter(i, ymax, marker='^', s=8, color=clrs[st], clip_on=False, zorder=3)
            ax.text(i - 0.1, ymax, '%.0f' % v, ha='right', va='top', fontsize=5, color=clrs[st])
        x   = X[:, i][np.isfinite(X[:, i])]
        if not len(x):
            continue
        if center == 'mean':
            ax.errorbar(i + 0.2, x.mean(), yerr=x.std(ddof=1) / np.sqrt(len(x)), fmt='o', color='k', markersize=2.5)
        else:
            ax.errorbar(i + 0.2, np.median(x), yerr=median_abs_deviation(x), fmt='o', color='k', markersize=2.5)
    both    = np.all(np.isfinite(X), axis=1)
    p       = wilcoxon(X[both, 0], X[both, 1])[1] if both.sum() > 1 else np.nan
    ax.text(0.5, 1.02, '%s (n=%d)' % (format_pval(p), both.sum()), transform=ax.get_xaxis_transform(),
            ha='center', fontsize=5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Still', 'Run'])
    ax.set_xlim([-0.5, 1.5])
    ax.set_ylabel(ylabel)
    return p, both.sum()


def plot_state_stats(res, ap, tau_ymax=60, savedir=None):
    """Rows: raw, FA mode 1 removed. Columns: decay constant per session (median +- MAD), matched RF, distant RF,
    matched - distant (mean +- SEM), stationary vs running paired over sessions. Returns the figure and a DataFrame of
    the statistics (incl. tau of the mean curve with its bootstrap CI and the paired bootstrap p of run - still)."""
    base    = res['base']
    nf      = res['nearfar']
    rows    = []
    fig, axes = plt.subplots(2, 4, figsize=panel_figsize(4, 2))
    for iv, vk in enumerate(VARIANTS):
        T       = np.column_stack([res['tau'][(ap, st, vk)][:, 1] for st in STATES])
        p, n    = _paired_states(axes[iv, 0], T, 'Decay constant $\\tau$ (deg)', ymax=tau_ymax, center='median')
        axes[iv, 0].set_ylim([0, tau_ymax])
        axes[iv, 0].set_title(variant_label(base, vk), pad=8)
        tm      = res['tau_mean'][(ap, vk)]
        rows.append(dict(stimset=res['stimset'], areapair=ap, variant=vk, measure='tau', n_paired=n, p=p,
                         **{'%s_median' % st: np.nanmedian(T[:, i]) for i, st in enumerate(STATES)},
                         **{'%s_mad' % st: median_abs_deviation(T[:, i], nan_policy='omit') for i, st in enumerate(STATES)},
                         **{'%s_meancurve' % st: tm['obs'][i, 1] for i, st in enumerate(STATES)},
                         **{'%s_meancurve_ci' % st: '%.1f-%.1f' % tm['ci'][i] for i, st in enumerate(STATES)},
                         meancurve_diff_ci='%.1f-%.1f' % tm['ci_diff'], p_meancurve=tm['p_diff']))
        sub     = nf[(nf['areapair'] == ap) & (nf['variant'] == vk)]
        for im, (m, lab) in enumerate([('near', 'Matched RF (%g-%g deg)' % params['deltarf_center']),
                                       ('far', 'Distant RF (%g-%g deg)' % params['deltarf_surround']),
                                       ('amp', 'Matched - distant RF')]):
            X       = sub.pivot(index='session_id', columns='state', values=m)[STATES].to_numpy()
            p, n    = _paired_states(axes[iv, im + 1], X, lab)
            axes[iv, im + 1].axhline(0, color='k', lw=0.5, ls=':')
            axes[iv, im + 1].set_title(variant_label(base, vk), pad=8)
            rows.append(dict(stimset=res['stimset'], areapair=ap, variant=vk, measure=m, n_paired=n, p=p,
                             **{'%s_mean' % st: np.nanmean(X[:, i]) for i, st in enumerate(STATES)},
                             **{'%s_sem' % st: np.nanstd(X[:, i], ddof=1) / np.sqrt(np.sum(np.isfinite(X[:, i])))
                                for i, st in enumerate(STATES)}))
    fig.suptitle('%s %s' % (res['stimset'], ap), fontsize=7)
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout()
    if savedir is not None:
        my_savefig(fig, savedir, 'Corr_state_tau_nearfar_%s_%s_%s_%s' % (STIMTAGS[res['stimset']], ap,
                                                                          params['rf_type'], params['calciumversion']))
    return fig, pd.DataFrame(rows)


def print_state_stats(stats):
    """Print the table of plot_state_stats."""
    print('Stationary vs running (%s, RF %s, r2 > %g), Wilcoxon signed-rank over sessions; tau of the mean curve with '
          'bootstrap 95%% CI and paired bootstrap p:' % (params['calciumversion'], params['rf_type'], params['r2_thr']))
    for _, r in stats.iterrows():
        if r.measure == 'tau':
            print('  %-15s %s %-3s tau   still %5.1f +- %4.1f, run %5.1f +- %4.1f deg (median +- MAD) %s, n=%d | '
                  'mean curve still %.1f [%s], run %.1f [%s], run - still [%s] %s'
                  % (r.stimset, r.areapair, r.variant, r.still_median, r.still_mad, r.run_median, r.run_mad,
                     format_pval(r.p), r.n_paired, r.still_meancurve, r.still_meancurve_ci, r.run_meancurve,
                     r.run_meancurve_ci, r.meancurve_diff_ci, format_pval(r.p_meancurve)))
        else:
            print('  %-15s %s %-3s %-5s still %.4f +- %.4f, run %.4f +- %.4f (mean +- SEM) %s, n=%d'
                  % (r.stimset, r.areapair, r.variant, r.measure, r.still_mean, r.still_sem, r.run_mean, r.run_sem,
                     format_pval(r.p), r.n_paired))
