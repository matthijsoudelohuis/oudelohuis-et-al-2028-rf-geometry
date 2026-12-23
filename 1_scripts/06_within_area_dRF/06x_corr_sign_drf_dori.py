# -*- coding: utf-8 -*-
"""
Fraction of significantly positive and negative pairwise correlations vs |ΔRF| per tuning similarity (Δori), within
area (V1-V1, PM-PM), SP trace correlations and GR noise correlations with the first FA factor removed per area (and
condition) (k=1). The Δori split of 06w (same pairs, fits and panel layout), as 06b is of 06a. Across areas (V1-PM): 07i.
Is the center (positive, matched RFs) and any surround (negative, distant RFs) specific to co-tuned pairs?
Data: per-pair correlations and their significance (01b <corr>_logp, loaded by load_pairwise), v2 RFs and tuning from
the datasets (01a); Δori = delta_pref (0-90 deg) recomputed by load_pairwise from the dataset's pref_ori.
Pairs: both neurons with a v2 shuffle-significant, non-outlier RF (corrsign_lib.rf_ok 'sig', as 06w) and tuned (gOSI
above its (100 - params['tuned_thr'])th percentile within the session, as 06b / 07a), anatomical distance
>= params['min_dist'], unordered pairs counted once. SP: only sessions with tuning from a same-day GR session (GN
tuning has 3 orientations, Δori 0 or 60 only).
Groups: each Δori (0, 22.5, 45, 67.5, 90; GR has 16 directions, so Δori is a multiple of 22.5) and iso-tuned
(Δori 0-22.5) vs ortho-tuned (67.5-90), as in the rest of the repo.
Fits per group as 06w: exponential decay of the positive fraction (lambda, bootstrap CI over sessions); Gaussian bump of
the negative fraction with the leave-one-session-out peak test (corrsign_lib.peak_stats).
Iso vs ortho per session: pair-weighted fraction at matched (params['deltarf_center']) and distant RFs
(params['deltarf_surround']), iso - ortho, paired t-test across sessions.
"""

#%% ###################################################
import os
import pickle
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.corrsign_lib import (sign_profiles, peak_stats, exp_stats, plot_sign_panel, ses_profiles,
                                           CLR_POS, CLR_NEG)
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

savedir     = pipeline_dir('06x_corr_sign_drf_dori', 'out')
resultdir   = pipeline_dir('06x_corr_sign_drf_dori', 'store')

AREAPAIRS   = ['V1-V1', 'PM-PM']
PROTOCOLS   = ['SP', 'GR']
K           = 1                         # FA factors removed per area
CORR_FIELD  = {'SP': 'trace_corr_FA', 'GR': 'noise_corr_FA'}     # k = 1
RF_FILTER   = 'sig'                     # as 06w
deltaoris   = np.arange(0, 90 + 1e-9, 22.5)
GROUPS      = {**{'%g' % d: (d, d) for d in deltaoris}, 'iso': (0, 22.5), 'ortho': (67.5, 90)}
clrs_dori   = sns.color_palette('viridis', len(deltaoris))
clrs_io     = {'iso': clrs_dori[0], 'ortho': clrs_dori[-1]}
redges      = np.arange(0, 60, 5)       # |ΔRF| bins (deg), 0-55: beyond ~55 deg the fractions are unreliable (few pairs), as 06w
rcent       = redges[:-1] + 2.5
NBOOT       = 200                       # bootstraps of the fits (7 groups per area pair; 1000 is slow)
EXP_KW      = dict(lam0=15, lam_bounds=(1, 500))                 # deg
PEAK_KW     = dict(near=(0, 10), halfwidth=5, far_offset=20, sig_bounds=(4, 30))   # deg
BANDS       = {'matched': params['deltarf_center'], 'distant': params['deltarf_surround']}


def band_mean(prof, count, band):
    """Pair-weighted mean per session over the bins whose center lies in band (bins with < min_counts pairs out)."""
    P       = ses_profiles(prof, count)
    sel     = (rcent >= band[0]) & (rcent <= band[1])
    c       = np.where(np.isfinite(P[:, sel]), count[:, sel], 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.nansum(P[:, sel] * c, axis=1) / c.sum(axis=1)


#%% Profiles vs |ΔRF| per Δori group, fits, and iso vs ortho per session
profiles, expfits, peaks, rows, iorows = {}, {}, {}, [], []
for protocol in PROTOCOLS:
    sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
    if protocol == 'SP':        # tuning from GR only (GN tuning: Δori 0 or 60 only)
        sessions = [ses for ses in sessions if ses.sessiondata['tuning_protocol'][0] == 'GR']
    for ses in sessions:
        if hasattr(ses, 'calciumdata'):
            del ses.calciumdata
    sessions    = load_pairwise(sessions, protocol=protocol, corr_fields=[CORR_FIELD[protocol]], pair_fields=['distmat_xy'])
    for g, rng in GROUPS.items():
        pr      = sign_profiles(sessions, [CORR_FIELD[protocol]], AREAPAIRS, redges, rf_filter=RF_FILTER,
                                tuned_thr=params['tuned_thr'], dori_range=rng)
        profiles[(protocol, g)] = pr
        for ia, ap in enumerate(AREAPAIRS):
            es      = exp_stats(rcent, pr['pos'][ia, 0], pr['count'][ia], nboot=NBOOT, **EXP_KW)
            ps      = peak_stats(rcent, pr['neg'][ia, 0], pr['count'][ia], nboot=NBOOT, **PEAK_KW)
            expfits[(protocol, g, ap)], peaks[(protocol, g, ap)] = es, ps
            m       = ps['group']
            rows.append(dict(protocol=protocol, areapair=ap, group=g, dori_lo=rng[0], dori_hi=rng[1], k=K,
                             nses=ps['nses'], median_pairs=np.median(pr['count'][ia].sum(axis=1)),
                             pos_lambda=es['group']['lam'], pos_lambda_ci_lo=es['lam_ci'][0],
                             pos_lambda_ci_hi=es['lam_ci'][1], pos_baseline=es['group']['b'],
                             pos_amplitude=es['group']['a'],
                             neg_peak=m['mu'], neg_peak_ci_lo=ps['mu_ci'][0], neg_peak_ci_hi=ps['mu_ci'][2],
                             neg_baseline=m['b'], neg_amplitude=m['a'],
                             loo_p_near=ps['loo_peak_minus_near'][2], loo_p_far=ps['loo_peak_minus_far'][2],
                             peak_exists=bool(ps['loo_peak_minus_near'][0] > 0 and ps['loo_peak_minus_near'][2] < 0.05
                                              and ps['loo_peak_minus_far'][0] > 0 and ps['loo_peak_minus_far'][2] < 0.05)))
    for ia, ap in enumerate(AREAPAIRS):
        for stat in ['pos', 'neg']:
            for b, band in BANDS.items():
                v   = {g: band_mean(profiles[(protocol, g)][stat][ia, 0], profiles[(protocol, g)]['count'][ia], band)
                       for g in ['iso', 'ortho']}
                ok  = np.isfinite(v['iso']) & np.isfinite(v['ortho'])
                d   = v['iso'][ok] - v['ortho'][ok]
                p   = stats.ttest_rel(v['iso'][ok], v['ortho'][ok])[1] if ok.sum() >= 3 else np.nan
                iorows.append(dict(protocol=protocol, areapair=ap, stat=stat, band=b, n_ses=ok.sum(),
                                   iso=np.mean(v['iso'][ok]), ortho=np.mean(v['ortho'][ok]), iso_minus_ortho=np.mean(d),
                                   sem=stats.sem(d) if ok.sum() >= 2 else np.nan, p=p))
    del sessions

table       = pd.DataFrame(rows)
iotable     = pd.DataFrame(iorows)
table.to_csv(os.path.join(savedir, 'Frac_sign_drf_dori_fits.csv'), index=False)
iotable.to_csv(os.path.join(savedir, 'Frac_sign_drf_iso_vs_ortho.csv'), index=False)
pd.set_option('display.width', 250)
print(table.round(4).to_string(index=False))
print(iotable.round(4).to_string(index=False))
with open(os.path.join(resultdir, 'frac_sign_drf_dori.pkl'), 'wb') as fh:
    pickle.dump(dict(profiles=profiles, expfits=expfits, peaks=peaks, iotable=iotable), fh)


#%% Or load the stored profiles and fits instead of recomputing (for the figures only)
with open(os.path.join(resultdir, 'frac_sign_drf_dori.pkl'), 'rb') as fh:
    res = pickle.load(fh)
profiles, expfits, peaks, iotable = res['profiles'], res['expfits'], res['peaks'], res['iotable']


#%% Per Δori (layout of 05b/06w): fraction positive (red, left axis, exponential fit) and negative (blue, right axis,
# bump fit, peak +- bootstrap CI); rows = area pairs, columns = Δori
for protocol in PROTOCOLS:
    fig, axes = plt.subplots(len(AREAPAIRS), len(deltaoris), figsize=panel_figsize(len(deltaoris), len(AREAPAIRS)),
                             squeeze=False)
    for ia, ap in enumerate(AREAPAIRS):
        for io, d in enumerate(deltaoris):
            g   = '%g' % d
            es  = expfits[(protocol, g, ap)]
            plot_sign_panel(axes[ia, io], rcent, redges[-1], es, peaks[(protocol, g, ap)], xlabel=u'|ΔRF| (deg)',
                            unit='deg', title=u'%s, Δori %g° (n=%d)' % (ap, d, es['nses']))
    fig.suptitle('%s, k=%d, RF %s, tuned (gOSI > session P%d), alpha=%g'
                 % (protocol, K, RF_FILTER, 100 - params['tuned_thr'], params['corr_thr']))
    fig.tight_layout(w_pad=3)
    my_savefig(fig, savedir, 'Drf_frac_sign_per_dori_%s' % protocol)


#%% Iso- (Δori 0-22.5) vs ortho-tuned (67.5-90): rows = fraction positive, negative; columns = area pairs;
# mean +- SEM across sessions, iso - ortho at matched and distant RFs (paired t-test across sessions)
for protocol in PROTOCOLS:
    fig, axes = plt.subplots(2, len(AREAPAIRS), figsize=panel_figsize(len(AREAPAIRS), 2), sharex=True, squeeze=False)
    for ia, ap in enumerate(AREAPAIRS):
        for irow, (stat, lab) in enumerate([('pos', 'Fraction sig. positive'), ('neg', 'Fraction sig. negative')]):
            ax  = axes[irow, ia]
            for g, rng in [('iso', GROUPS['iso']), ('ortho', GROUPS['ortho'])]:
                pr  = profiles[(protocol, g)]
                shaded_error(rcent, ses_profiles(pr[stat][ia, 0], pr['count'][ia]), error='sem', ax=ax,
                             color=clrs_io[g], label=u'%s (Δori %g-%g°)' % (g, *rng))
            for b, band in BANDS.items():
                ax.axvspan(*band, color='grey', alpha=0.08, linewidth=0)
            t   = iotable[(iotable.protocol == protocol) & (iotable.areapair == ap) & (iotable.stat == stat)]
            txt = '\n'.join(u'%s: iso-ortho %+.4f, %s' % (r.band, r.iso_minus_ortho, format_pval(r.p))
                            for r in t.itertuples())
            ax.text(0.98, 0.98, txt, transform=ax.transAxes, ha='right', va='top', fontsize=5)
            ax.set_ylabel(lab, color=CLR_POS if stat == 'pos' else CLR_NEG)
            if irow == 0:
                ax.set_title(ap)
        axes[-1, ia].set_xlabel(u'|ΔRF| (deg)')
    axes[0, 0].legend(frameon=False, fontsize=5, loc='center right')
    fig.suptitle('%s, k=%d, RF %s, tuned, alpha=%g: iso- vs ortho-tuned pairs'
                 % (protocol, K, RF_FILTER, params['corr_thr']))
    fig.tight_layout()
    my_savefig(fig, savedir, 'Drf_frac_sign_iso_ortho_%s' % protocol)

# %%
