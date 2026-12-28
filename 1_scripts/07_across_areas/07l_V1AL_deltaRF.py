# -*- coding: utf-8 -*-
"""
V1-AL correlations vs retinotopic distance |ΔRF|, next to V1-PM in the same sessions (brainstorm item 6d, 2026-12-26):
are the matched-RF peak, its decay, the fractions of significantly positive / negative pairs and the spread shared
between V1-PM and V1-AL, or area-specific?
Data: the datasets with AL cells (01a's last section: sessions with >= 20 AL cells, V1, PM and AL cells,
dataset_<protocol>_deconv_3_V1PMAL) and their pairwise matrices (01b's last section, load_pairwise protocol
'<protocol>_V1PMAL'). Gratings: GR and GN sessions pooled (noise correlations per stimulus condition, then averaged);
spontaneous: SP trace correlations. k = 0 and k = 1 (first FA factor removed per area (and condition)).
Pairs: both neurons with a v2 shuffle-significant, non-outlier RF (rf_ok 'sig', as 07h / 07k), unordered pairs counted
once, |ΔRF| 0-55 deg in 5 deg bins; bins with < params['min_counts'] pairs out per session; mean +- SEM over sessions.
Part 0: RF coverage per session and area (neurons with a significant RF, RF size), and the number of V1-AL / V1-PM pairs
  at matched RFs (params['deltarf_center']).
Part 1: mean, SD against the circular-shift null and excess variance (corrsign_lib.sd_profiles, as 07k), fractions of
  significantly positive / negative pairs (01b test, sign_profiles, as 07h).
Part 2: exponential decay a exp(-|ΔRF| / tau) + c of the mean curve over sessions with a session bootstrap (decay_lib,
  as 07a; the same resampled sessions for both area pairs, so the V1-AL - V1-PM difference of tau is paired), and
  matched - distant RF (params['deltarf_center'] vs params['deltarf_surround']) per session, V1-AL vs V1-PM paired.
Part 3: iso- (Δori 0-22.5) vs ortho-tuned (67.5-90) pairs, tuned neurons (gOSI above the session median,
  params['tuned_thr']), matched - distant RF per session; GR sessions and SP sessions with GR tuning (GN has 3
  orientations).
AL RFs are larger than V1 RFs (brainstorm: use overlap-normalized ΔRF for cross-area comparisons, 06y / 07j); here raw
|ΔRF|, as 07a / 07h, with the RF sizes reported in Part 0.
"""

#%% ###################################################
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel, wilcoxon, ttest_1samp

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.corrsign_lib import (sd_profiles, sign_profiles, plot_sd_figure, ses_profiles, rf_ok,
                                           delta_rf_vectors)
from rfgeometry.utils.decay_lib import bootstrap_mean_tau, boot_ci, boot_diff
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params


AREAPAIRS   = ['V1-AL', 'V1-PM']
KS          = [0, 1]
STIMSETS    = {'Gratings': ['GR', 'GN'], 'Spontaneous': ['SP']}
CORR_FIELDS = {'GR': ['noise_corr', 'noise_corr_FA'], 'GN': ['noise_corr', 'noise_corr_FA'],
               'SP': ['trace_corr', 'trace_corr_FA']}
CORRNAME    = {'Gratings': 'noise corr', 'Spontaneous': 'trace corr'}
RF_FILTER   = 'r2'                      # 'sig' (default, v2 shuffle significance) or 'r2' (r2 > params['r2_thr'])
VARIANT     = '' if RF_FILTER == 'sig' else RF_FILTER   # non-default choices write to out/<variant>/
savedir     = pipeline_dir('07l_V1AL_deltaRF', 'out', VARIANT) if VARIANT else pipeline_dir('07l_V1AL_deltaRF', 'out')
resultdir   = pipeline_dir('07l_V1AL_deltaRF', 'store')
STORE_NAME  = 'profiles_V1AL%s.pkl' % ('_' + VARIANT if VARIANT else '')
N_SHIFT     = 3
N_BOOT      = 1000
ISO, ORTHO  = (0, 22.5), (67.5, 90)
redges      = np.arange(0, 60, 5)       # deg
rcent       = redges[:-1] + 2.5
cbin        = (rcent >= params['deltarf_center'][0]) & (rcent <= params['deltarf_center'][1])
sbin        = (rcent >= params['deltarf_surround'][0]) & (rcent <= params['deltarf_surround'][1])


def load_al(protocol):
    sessions, _ = load_dataset('dataset_%s_%s_3_V1PMAL' % (protocol, params['calciumversion']))
    return load_pairwise(sessions, protocol=protocol + '_V1PMAL', corr_fields=CORR_FIELDS[protocol],
                         pair_fields=['distmat_xy'])


def concat_profiles(prs, axis_ses=2):
    """Concatenate sign_profiles / sd_profiles outputs of several protocols along the session axis."""
    out = {}
    for k in prs[0]:
        ax  = 1 if k == 'count' else axis_ses
        out[k] = np.concatenate([p[k] for p in prs], axis=ax)
    return out


#%% Profiles per stimulus set (Parts 0, 1, 3)
sdprof, sgprof, isoprof, orthoprof, cover, sesinfo = {}, {}, {}, {}, [], {}
for stim, protocols in STIMSETS.items():
    sds, sgs, isos, orths, ids = [], [], [], [], []
    for protocol in protocols:
        sessions = load_al(protocol)
        for ses in sessions:
            cd      = ses.celldata
            ok      = rf_ok(cd, RF_FILTER)
            daz, dele = delta_rf_vectors(cd)
            drf     = np.sqrt(daz ** 2 + dele ** 2)
            area    = cd['roi_name'].to_numpy()
            row     = dict(stim=stim, protocol=protocol, session_id=ses.session_id)
            for a in ['V1', 'PM', 'AL']:
                sel = ok & (area == a)
                row.update({'n_%s' % a: int((area == a).sum()), 'n_rf_%s' % a: int(sel.sum()),
                            'rf_size_%s' % a: np.nanmedian(np.sqrt(cd['rf_sx_F'].to_numpy(float)[sel] *
                                                                   cd['rf_sy_F'].to_numpy(float)[sel]))})
            for ap in AREAPAIRS:
                a1, a2 = ap.split('-')
                m   = np.outer(ok & (area == a1), ok & (area == a2))
                row['n_matched_%s' % ap] = int(np.sum(m & (drf <= params['deltarf_center'][1])))
            cover.append(row)
        ids     += [(protocol, ses.session_id, ses.sessiondata['tuning_protocol'].iloc[0]
                     if 'tuning_protocol' in ses.sessiondata else protocol) for ses in sessions]
        sds.append(sd_profiles(sessions, protocol, AREAPAIRS, redges, ks=KS, nshift=N_SHIFT, rf_filter=RF_FILTER))
        sgs.append(sign_profiles(sessions, CORR_FIELDS[protocol], AREAPAIRS, redges, rf_filter=RF_FILTER))
        if protocol == 'GN':        # 3 orientations, no gOSI: no iso / ortho split (NaN placeholders, same shape)
            nanp = {k_: (v_ if k_ == 'count' else np.full_like(v_, np.nan)) for k_, v_ in sgs[-1].items()}
            isos.append(nanp); orths.append(nanp)
        else:
            tun  = [ses for ses in sessions]
            isos.append(sign_profiles(tun, CORR_FIELDS[protocol], AREAPAIRS, redges, rf_filter=RF_FILTER,
                                      tuned_thr=params['tuned_thr'], dori_range=ISO))
            orths.append(sign_profiles(tun, CORR_FIELDS[protocol], AREAPAIRS, redges, rf_filter=RF_FILTER,
                                       tuned_thr=params['tuned_thr'], dori_range=ORTHO))
        del sessions
    sdprof[stim], sgprof[stim] = concat_profiles(sds), concat_profiles(sgs)
    isoprof[stim], orthoprof[stim] = concat_profiles(isos), concat_profiles(orths)
    sesinfo[stim] = ids
cover       = pd.DataFrame(cover)
cover.to_csv(os.path.join(savedir, 'RF_coverage_V1PMAL.csv'), index=False)
with open(os.path.join(resultdir, STORE_NAME), 'wb') as fh:
    pickle.dump(dict(sdprof=sdprof, sgprof=sgprof, isoprof=isoprof, orthoprof=orthoprof, cover=cover, sesinfo=sesinfo,
                     redges=redges), fh)


#%% Or load the stored profiles
with open(os.path.join(resultdir, STORE_NAME), 'rb') as fh:
    res = pickle.load(fh)
sdprof, sgprof, isoprof, orthoprof, cover, sesinfo = (res['sdprof'], res['sgprof'], res['isoprof'], res['orthoprof'],
                                                      res['cover'], res['sesinfo'])


#%% Part 0: RF coverage
pd.set_option('display.width', 250)
print(cover.round(1).to_string(index=False))


#%% Part 1: figure per stimulus set (mean, SD vs null, excess variance, fractions positive / negative), V1-AL vs V1-PM
for stim in STIMSETS:
    fig     = plot_sd_figure(rcent, sdprof[stim], sgprof[stim], AREAPAIRS, KS, CORRNAME[stim])
    fig.suptitle('%s: V1-AL vs V1-PM, same sessions (RF %s)' % (stim, RF_FILTER))
    my_savefig(fig, savedir, 'V1AL_V1PM_profiles_%s' % stim)


#%% Part 2: decay of the mean curve (session bootstrap, paired V1-AL vs V1-PM) and matched - distant RF per session
rows        = []
fig, axes   = plt.subplots(len(STIMSETS), len(KS), figsize=panel_figsize(len(KS), len(STIMSETS)), squeeze=False)
clrs        = {'V1-AL': '#D55E00', 'V1-PM': '#0072B2'}
for istim, stim in enumerate(STIMSETS):
    for ik, k in enumerate(KS):
        cnt     = sgprof[stim]['count']
        M       = np.stack([ses_profiles(sgprof[stim]['mean'][ia, ik], cnt[ia]) for ia in range(len(AREAPAIRS))], axis=1)
        both    = np.all(np.any(np.isfinite(M), axis=2), axis=1)            # sessions with both area pairs
        M       = M[both]
        obs, tb = bootstrap_mean_tau(M, rcent, n_boot=N_BOOT)
        dlo, dhi, dp = boot_diff(tb[:, 0], tb[:, 1])
        md      = np.nanmean(M[:, :, cbin], axis=2) - np.nanmean(M[:, :, sbin], axis=2)     # sessions x area pairs
        okp     = np.all(np.isfinite(md), axis=1)
        for ia, ap in enumerate(AREAPAIRS):
            lo, hi = boot_ci(tb[:, ia])
            x   = md[okp, ia]
            rows.append(dict(stim=stim, k=k, areapair=ap, nses=int(okp.sum()), tau=obs[ia, 1], tau_ci_lo=lo,
                             tau_ci_hi=hi, amp=obs[ia, 0], baseline=obs[ia, 2],
                             matched_minus_distant=np.mean(x), md_sem=np.std(x, ddof=1) / np.sqrt(len(x)),
                             p_md_vs0=ttest_1samp(x, 0).pvalue if len(x) > 2 else np.nan,
                             p_md_AL_vs_PM=ttest_rel(md[okp, 0], md[okp, 1]).pvalue if okp.sum() > 2 else np.nan,
                             tau_diff_AL_minus_PM_ci=(dlo, dhi), p_tau_AL_vs_PM=dp))
        ax      = axes[istim, ik]
        for ia, ap in enumerate(AREAPAIRS):
            m, e = np.nanmean(M[:, ia], axis=0), np.nanstd(M[:, ia], axis=0, ddof=1) / np.sqrt(np.sum(np.isfinite(M[:, ia]), axis=0))
            ax.errorbar(rcent, m * 1e3, e * 1e3, color=clrs[ap], marker='o', ms=1.5, lw=0.8,
                        label=u'%s, τ=%.0f°' % (ap, obs[ia, 1]))
            if np.isfinite(obs[ia, 1]):
                xg = np.linspace(0, redges[-1], 100)
                ax.plot(xg, (obs[ia, 0] * np.exp(-xg / obs[ia, 1]) + obs[ia, 2]) * 1e3, color=clrs[ap], lw=0.5, ls='--')
        ax.axhline(0, color='grey', ls=':', lw=0.5)
        ax.set_title('%s, k=%d (n=%d)' % (stim, k, len(M)))
        ax.set_xlabel(u'|ΔRF| (deg)'); ax.set_ylabel(r'Mean %s ($\times10^{-3}$)' % CORRNAME[stim])
        ax.legend(fontsize=4)
my_savefig(fig, savedir, 'V1AL_V1PM_decay')
decay       = pd.DataFrame(rows)
decay.to_csv(os.path.join(savedir, 'V1AL_V1PM_decay_matched_distant.csv'), index=False)
print(decay.round(5).to_string(index=False))


#%% Part 3: iso- vs ortho-tuned pairs, matched - distant RF per session (GR sessions and SP with GR tuning)
rows        = []
fig, axes   = plt.subplots(len(STIMSETS), len(KS), figsize=panel_figsize(len(KS), len(STIMSETS)), squeeze=False)
for istim, stim in enumerate(STIMSETS):
    keep    = np.array([(p == 'GR') or (p == 'SP' and tp == 'GR') for p, _, tp in sesinfo[stim]])
    for ik, k in enumerate(KS):
        ax  = axes[istim, ik]
        D   = {}
        for ia, ap in enumerate(AREAPAIRS):
            for lab, pr in (('iso', isoprof[stim]), ('ortho', orthoprof[stim])):
                P   = ses_profiles(pr['mean'][ia, ik], pr['count'][ia])[keep]
                D[(ap, lab)] = np.nanmean(P[:, cbin], axis=1) - np.nanmean(P[:, sbin], axis=1)
            d   = D[(ap, 'iso')] - D[(ap, 'ortho')]
            ok  = np.isfinite(d)
            rows.append(dict(stim=stim, k=k, areapair=ap, nses=int(ok.sum()),
                             md_iso=np.nanmean(D[(ap, 'iso')][ok]), md_ortho=np.nanmean(D[(ap, 'ortho')][ok]),
                             iso_minus_ortho=np.mean(d[ok]) if ok.any() else np.nan,
                             sem=np.std(d[ok], ddof=1) / np.sqrt(ok.sum()) if ok.sum() > 1 else np.nan,
                             p=ttest_1samp(d[ok], 0).pvalue if ok.sum() > 2 else np.nan))
            X   = np.c_[D[(ap, 'iso')], D[(ap, 'ortho')]][ok] * 1e3
            xs  = np.array([0, 1]) + 2.5 * ia
            for r_ in X:
                ax.plot(xs, r_, color='0.75', lw=0.4)
            if len(X):
                ax.errorbar(xs, X.mean(0), X.std(0, ddof=1) / np.sqrt(len(X)) if len(X) > 1 else None,
                            color=clrs[ap], marker='o', ms=2, lw=0.8)
        ax.axhline(0, color='grey', ls=':', lw=0.5)
        ax.set_xticks([0, 1, 2.5, 3.5]); ax.set_xticklabels(['iso', 'ortho', 'iso', 'ortho'])
        ax.set_title('%s, k=%d\nV1-AL (left), V1-PM (right)' % (stim, k), fontsize=6)
        ax.set_ylabel(r'Matched - distant RF ($\times10^{-3}$)')
my_savefig(fig, savedir, 'V1AL_V1PM_iso_ortho')
isoortho    = pd.DataFrame(rows)
isoortho.to_csv(os.path.join(savedir, 'V1AL_V1PM_iso_ortho.csv'), index=False)
print(isoortho.round(5).to_string(index=False))
