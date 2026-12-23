# -*- coding: utf-8 -*-
"""
Fraction of significantly positive and negative V1-PM pairwise correlations vs |ΔRF|, with the inclusion of the
labeled step: all V1-PM pairs, per PM layer, per Δori, and labeled vs unlabeled projection neurons as the source
(feedforward V1lab vs V1unl -> PM per PM target layer, feedback PMlab vs PMunl -> V1 per PM source layer; partners
unlabeled, as 08a). The labeled counterpart of 07h / 07i (V1-PM) and 06w (layout of 05b).
Correlations with the first FA factor removed per area (and condition) (k=1): GR and GN noise correlations pooled
(gratings, as 08a), SP trace correlations. Significance: 01b <corr>_logp (calibrated per-pair test), two-sided alpha =
params['corr_thr'], loaded by load_pairwise.
Pairs (corrsign_lib.sign_profiles_groups): RF_FILTER 'sig' (default: v2 RF above the session's shuffle threshold and
not an outlier, as 06w / 07h; with r2 mislocalized RFs add pairs at large |ΔRF|, see 06w) or 'r2' (fit r2 > R2_THR,
08a's relaxed inclusion, more labeled neurons; to out/rf_r2/). Relaxed as 08a (labeled populations are small): >=
MIN_COUNTS pairs per bin and session; no minimum number of neurons per group (MIN_NCELLS = 1; 08a uses 5). Unordered pairs
counted once. Layers: depth split at params['layer_splitdepth']; labeled V1 neurons are all L2/3, so FF uses V1 L2/3
sources (as 08a). Δori groups: both neurons tuned (gOSI above the session median, params['tuned_thr'], as 08a part 2),
only GR sessions and SP sessions with GR tuning (GN has 3 orientations).
Fits as 06w (all V1-PM, layers, Δori): exponential decay of the positive fraction (lambda, bootstrap CI over sessions),
Gaussian bump of the negative fraction with the leave-one-session-out peak test (corrsign_lib.peak_stats).
Labeled vs unlabeled: per session lab - unl (same session and bins), mean +- SEM across sessions; at matched
(params['deltarf_center']) and distant RFs (params['deltarf_surround']) paired t-tests across sessions. Iso (Δori 0-22.5)
vs ortho (67.5-90) the same way.
Section 5 (feedback follow-up of 08a: PMlab L2/3 -> V1 higher, PMlab L5 -> V1 lower matched-RF correlations than
unlabeled PM neurons): lab - unl of the mean correlation split exactly into the contributions of significantly
positive, negative and non-significant pairs (corrsign_lib.sign_profiles_groups 'cpos', 'cneg', 'cns'), and of the
fractions positive / negative, per PM source layer and the label x layer interaction. RF_FILTER 'r2' matches 08a.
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
from rfgeometry.utils.corrsign_lib import (sign_profiles_groups, rf_ok, peak_stats, exp_stats, plot_sign_panel,
                                           ses_profiles, CLR_POS, CLR_NEG)
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

K           = 1                         # FA factors removed per area (and condition)
RF_FILTER   = 'sig'                     # 'sig' (default) or 'r2' (fit r2 > R2_THR, to out/rf_r2/)
R2_THR      = 0.05                      # local override of params['r2_thr'] (relaxed, as 08a; RF_FILTER 'r2' only)
MIN_COUNTS  = 20                        # local override of params['min_counts'] (relaxed, as 08a)
MIN_NCELLS  = 1                         # min source and target neurons of a group in a session (no minimum; 08a: 5)
variant     = [] if RF_FILTER == 'sig' else ['rf_' + RF_FILTER]
savedir     = pipeline_dir('08g_corr_sign_drf_labeled', 'out', *variant)
resultdir   = pipeline_dir('08g_corr_sign_drf_labeled', 'store', *variant)

STIMSETS    = {'Gratings': ['GR', 'GN'], 'Spontaneous': ['SP']}
CORR_FIELD  = {'GR': 'noise_corr_FA', 'GN': 'noise_corr_FA', 'SP': 'trace_corr_FA'}       # k = 1
SHORT       = {'Gratings': 'GRGN', 'Spontaneous': 'SP'}
redges      = np.arange(0, 60, 5)       # |ΔRF| bins (deg), 0-55: beyond ~55 deg the fractions are unreliable (few pairs), as 06w
rcent       = redges[:-1] + 2.5
NBOOT       = 1000
NBOOT_DORI  = 200                       # bootstraps of the per-Δori fits (5 groups; 1000 is slow)
EXP_KW      = dict(lam0=15, lam_bounds=(1, 500), min_counts=MIN_COUNTS)                 # deg
PEAK_KW     = dict(near=(0, 10), halfwidth=5, far_offset=20, sig_bounds=(4, 30), min_counts=MIN_COUNTS)
BANDS       = {'matched': params['deltarf_center'], 'distant': params['deltarf_surround']}
deltaoris   = np.arange(0, 90 + 1e-9, 22.5)
clrs_dori   = sns.color_palette('viridis', len(deltaoris))
clrs_io     = {'iso': clrs_dori[0], 'ortho': clrs_dori[-1]}
CLR_LAB, CLR_UNL = get_clr_labelpairs(['lab-unl', 'unl-unl'])

# pair groups: src / tgt = (area, label, layer), None = any; dori = (lo, hi) delta ori (both neurons tuned)
G           = lambda src, tgt, dori=None: dict(src=src, tgt=tgt, dori=dori)
GROUPS      = {'V1-PM': G(('V1', None, None), ('PM', None, None)),
               'V1L2/3-PML2/3': G(('V1', None, 'L2/3'), ('PM', None, 'L2/3')),
               'V1L2/3-PML5': G(('V1', None, 'L2/3'), ('PM', None, 'L5')),
               **{'V1-PM dori %g' % d: G(('V1', None, None), ('PM', None, None), (d, d)) for d in deltaoris},
               'V1-PM iso': G(('V1', None, None), ('PM', None, None), (0, 22.5)),
               'V1-PM ortho': G(('V1', None, None), ('PM', None, None), (67.5, 90)),
               # feedforward per PM target layer, V1 L2/3 sources (labeled V1 neurons are all L2/3)
               'V1lab-PMunlL2/3': G(('V1', 'lab', 'L2/3'), ('PM', 'unl', 'L2/3')),
               'V1unl-PMunlL2/3': G(('V1', 'unl', 'L2/3'), ('PM', 'unl', 'L2/3')),
               'V1lab-PMunlL5': G(('V1', 'lab', 'L2/3'), ('PM', 'unl', 'L5')),
               'V1unl-PMunlL5': G(('V1', 'unl', 'L2/3'), ('PM', 'unl', 'L5')),
               # feedback per PM source layer, all V1 targets
               'PMlabL2/3-V1unl': G(('PM', 'lab', 'L2/3'), ('V1', 'unl', None)),
               'PMunlL2/3-V1unl': G(('PM', 'unl', 'L2/3'), ('V1', 'unl', None)),
               'PMlabL5-V1unl': G(('PM', 'lab', 'L5'), ('V1', 'unl', None)),
               'PMunlL5-V1unl': G(('PM', 'unl', 'L5'), ('V1', 'unl', None))}
gnames      = list(GROUPS)
FIT_GROUPS  = ['V1-PM', 'V1L2/3-PML2/3', 'V1L2/3-PML5'] + ['V1-PM dori %g' % d for d in deltaoris]
# comparisons: name -> (group a, group b); a - b per session
COMPS       = {'FF V1 L2/3 -> PM L2/3': ('V1lab-PMunlL2/3', 'V1unl-PMunlL2/3'),
               'FF V1 L2/3 -> PM L5': ('V1lab-PMunlL5', 'V1unl-PMunlL5'),
               'FB PM L2/3 -> V1': ('PMlabL2/3-V1unl', 'PMunlL2/3-V1unl'),
               'FB PM L5 -> V1': ('PMlabL5-V1unl', 'PMunlL5-V1unl'),
               'iso - ortho': ('V1-PM iso', 'V1-PM ortho'),
               'PM L2/3 - PM L5': ('V1L2/3-PML2/3', 'V1L2/3-PML5')}


def neuron_ok(cd):
    if RF_FILTER == 'sig':
        return rf_ok(cd, 'sig')
    return (cd['rf_r2_' + params['rf_type']] > R2_THR).to_numpy()


def dori_session_ok(ses):
    """Δori only with GR tuning (16 directions): GR sessions, SP sessions with tuning from a same-day GR session."""
    protocol = ses.sessiondata['protocol'][0]
    return protocol == 'GR' or (protocol == 'SP' and ses.sessiondata['tuning_protocol'][0] == 'GR')


def band_mean(P, count, band):
    """Pair-weighted mean per session over the bins whose center lies in band (P: sessions x bins, bins with
    < MIN_COUNTS pairs already NaN)."""
    sel     = (rcent >= band[0]) & (rcent <= band[1])
    c       = np.where(np.isfinite(P[:, sel]), count[:, sel], 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.nansum(P[:, sel] * c, axis=1) / c.sum(axis=1)


#%% Profiles per pair group, fits, and paired comparisons per session
profiles, expfits, peaks, rows, comprows = {}, {}, {}, [], []
for stimset, protocols in STIMSETS.items():
    sessions = []
    for protocol in protocols:
        ses_p, _ = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
        for ses in ses_p:
            if hasattr(ses, 'calciumdata'):
                del ses.calciumdata
        ses_p   = load_pairwise(ses_p, protocol=protocol, corr_fields=[CORR_FIELD[protocol]], pair_fields=['distmat_xy'])
        for ses in ses_p:           # one correlation name for the pooled GR + GN sessions
            ses.corr_k1, ses.corr_k1_logp = getattr(ses, CORR_FIELD[protocol]), getattr(ses, CORR_FIELD[protocol] + '_logp')
            delattr(ses, CORR_FIELD[protocol])
            delattr(ses, CORR_FIELD[protocol] + '_logp')
        sessions += ses_p
    pr      = sign_profiles_groups(sessions, 'corr_k1', GROUPS, redges, neuron_ok, min_ncells=MIN_NCELLS,
                                   tuned_thr=params['tuned_thr'], dori_session_ok=dori_session_ok)
    profiles[stimset] = pr
    for g in FIT_GROUPS:
        ig      = gnames.index(g)
        nboot   = NBOOT_DORI if GROUPS[g]['dori'] is not None else NBOOT
        es      = exp_stats(rcent, pr['pos'][ig], pr['count'][ig], nboot=nboot, **EXP_KW)
        ps      = peak_stats(rcent, pr['neg'][ig], pr['count'][ig], nboot=nboot, **PEAK_KW)
        expfits[(stimset, g)], peaks[(stimset, g)] = es, ps
        m       = ps['group']
        rows.append(dict(stimset=stimset, group=g, k=K, rf_filter=RF_FILTER, nses=ps['nses'],
                         median_pairs=np.median(pr['count'][ig].sum(axis=1)),
                         pos_lambda=es['group']['lam'], pos_lambda_ci_lo=es['lam_ci'][0], pos_lambda_ci_hi=es['lam_ci'][1],
                         neg_peak=m['mu'], neg_peak_ci_lo=ps['mu_ci'][0], neg_peak_ci_hi=ps['mu_ci'][2],
                         loo_p_near=ps['loo_peak_minus_near'][2], loo_p_far=ps['loo_peak_minus_far'][2],
                         peak_exists=bool(ps['loo_peak_minus_near'][0] > 0 and ps['loo_peak_minus_near'][2] < 0.05
                                          and ps['loo_peak_minus_far'][0] > 0 and ps['loo_peak_minus_far'][2] < 0.05)))
    for comp, (ga, gb) in COMPS.items():
        ia, ib  = gnames.index(ga), gnames.index(gb)
        for stat in ['pos', 'neg']:
            Pa  = ses_profiles(pr[stat][ia], pr['count'][ia], MIN_COUNTS)
            Pb  = ses_profiles(pr[stat][ib], pr['count'][ib], MIN_COUNTS)
            for b, band in BANDS.items():
                va, vb = band_mean(Pa, pr['count'][ia], band), band_mean(Pb, pr['count'][ib], band)
                ok  = np.isfinite(va) & np.isfinite(vb)
                d   = va[ok] - vb[ok]
                comprows.append(dict(stimset=stimset, comparison=comp, a=ga, b=gb, stat=stat, band=b, n_ses=ok.sum(),
                                     mean_a=np.mean(va[ok]), mean_b=np.mean(vb[ok]), a_minus_b=np.mean(d),
                                     sem=stats.sem(d) if ok.sum() >= 2 else np.nan,
                                     p=stats.ttest_rel(va[ok], vb[ok])[1] if ok.sum() >= 3 else np.nan,
                                     median_nsrc_a=np.median(pr['nsrc'][ia][pr['nsrc'][ia] > 0])
                                     if np.any(pr['nsrc'][ia] > 0) else 0))
    del sessions

table       = pd.DataFrame(rows)
comptable   = pd.DataFrame(comprows)
table.to_csv(os.path.join(savedir, 'Frac_sign_drf_fits_labeled.csv'), index=False)
comptable.to_csv(os.path.join(savedir, 'Frac_sign_drf_comparisons_labeled.csv'), index=False)
pd.set_option('display.width', 250)
print(table.round(4).to_string(index=False))
print(comptable.round(4).to_string(index=False))
with open(os.path.join(resultdir, 'frac_sign_drf_labeled.pkl'), 'wb') as fh:
    pickle.dump(dict(profiles=profiles, expfits=expfits, peaks=peaks, comptable=comptable), fh)


#%% Or load the stored profiles and fits instead of recomputing (for the figures only)
with open(os.path.join(resultdir, 'frac_sign_drf_labeled.pkl'), 'rb') as fh:
    res = pickle.load(fh)
profiles, expfits, peaks, comptable = res['profiles'], res['expfits'], res['peaks'], res['comptable']
title_tag   = 'k=%d, RF %s, alpha=%g' % (K, RF_FILTER, params['corr_thr'])


def comp_text(stimset, comp, stat):
    t   = comptable[(comptable.stimset == stimset) & (comptable.comparison == comp) & (comptable.stat == stat)]
    return '\n'.join(u'%s: %+.4f, %s (n=%d)' % (r.band, r.a_minus_b, format_pval(r.p), r.n_ses) for r in t.itertuples())


#%% 1. All V1-PM pairs and per PM layer (V1 L2/3 sources): fraction positive (left axis, exponential fit) and negative
# (right axis, bump fit) per panel (layout of 05b / 06w)
for stimset in STIMSETS:
    panels  = ['V1-PM', 'V1L2/3-PML2/3', 'V1L2/3-PML5']
    fig, axes = plt.subplots(1, len(panels), figsize=panel_figsize(len(panels), 1))
    for ax, g in zip(axes, panels):
        es  = expfits[(stimset, g)]
        plot_sign_panel(ax, rcent, redges[-1], es, peaks[(stimset, g)], xlabel=u'|ΔRF| (deg)', unit='deg',
                        title='%s (n=%d sessions)' % (g, es['nses']))
    fig.suptitle('%s, %s' % (stimset, title_tag))
    fig.tight_layout(w_pad=3)
    my_savefig(fig, savedir, 'Drf_frac_sign_V1PM_layers_%s' % SHORT[stimset])


#%% 2. V1-PM per Δori (all layers, tuned neurons): one panel per Δori as above
for stimset in STIMSETS:
    fig, axes = plt.subplots(1, len(deltaoris), figsize=panel_figsize(len(deltaoris), 1))
    for ax, d in zip(axes, deltaoris):
        g   = 'V1-PM dori %g' % d
        es  = expfits[(stimset, g)]
        plot_sign_panel(ax, rcent, redges[-1], es, peaks[(stimset, g)], xlabel=u'|ΔRF| (deg)', unit='deg',
                        title=u'V1-PM, Δori %g° (n=%d)' % (d, es['nses']))
    fig.suptitle('%s, tuned (gOSI > session P%d), GR tuning only, %s'
                 % (stimset, 100 - params['tuned_thr'], title_tag))
    fig.tight_layout(w_pad=3)
    my_savefig(fig, savedir, 'Drf_frac_sign_V1PM_per_dori_%s' % SHORT[stimset])


#%% Profile panels with two groups overlaid (mean +- SEM across sessions) and their per-session difference
def overlay_panel(ax, pr, ga, gb, stat, clra, clrb, laba, labb):
    for g, clr, lab in [(ga, clra, laba), (gb, clrb, labb)]:
        ig  = gnames.index(g)
        shaded_error(rcent, ses_profiles(pr[stat][ig], pr['count'][ig], MIN_COUNTS), error='sem', ax=ax, color=clr,
                     label=lab)
    for band in BANDS.values():
        ax.axvspan(*band, color='grey', alpha=0.08, linewidth=0)


def diff_panel(ax, pr, ga, gb, stat, clr):
    ia, ib  = gnames.index(ga), gnames.index(gb)
    D       = ses_profiles(pr[stat][ia], pr['count'][ia], MIN_COUNTS) - ses_profiles(pr[stat][ib], pr['count'][ib], MIN_COUNTS)
    D[:, np.sum(np.isfinite(D), axis=0) < 3] = np.nan
    shaded_error(rcent, D, error='sem', ax=ax, color=clr)
    ax.axhline(0, color='grey', linestyle=':')
    for band in BANDS.values():
        ax.axvspan(*band, color='grey', alpha=0.08, linewidth=0)


#%% 3. V1-PM iso- (Δori 0-22.5) vs ortho-tuned (67.5-90): rows = fraction positive, negative, iso - ortho of each
for stimset in STIMSETS:
    pr      = profiles[stimset]
    fig, axes = plt.subplots(4, 1, figsize=panel_figsize(1, 4), sharex=True)
    for irow, stat in enumerate(['pos', 'neg']):
        overlay_panel(axes[irow], pr, 'V1-PM iso', 'V1-PM ortho', stat, clrs_io['iso'], clrs_io['ortho'],
                      u'iso (Δori 0-22.5°)', u'ortho (Δori 67.5-90°)')
        axes[irow].text(0.98, 0.98, comp_text(stimset, 'iso - ortho', stat), transform=axes[irow].transAxes,
                        ha='right', va='top', fontsize=5)
        diff_panel(axes[irow + 2], pr, 'V1-PM iso', 'V1-PM ortho', stat, CLR_POS if stat == 'pos' else CLR_NEG)
    for ax, lab in zip(axes, ['Fraction sig. positive', 'Fraction sig. negative', 'Positive: iso - ortho',
                              'Negative: iso - ortho']):
        ax.set_ylabel(lab, color=CLR_POS if 'ositive' in lab else CLR_NEG)
    axes[0].legend(frameon=False, fontsize=5, loc='center right')
    axes[0].set_title('V1-PM, %s' % stimset)
    axes[-1].set_xlabel(u'|ΔRF| (deg)')
    fig.suptitle(title_tag)
    fig.tight_layout()
    my_savefig(fig, savedir, 'Drf_frac_sign_V1PM_iso_ortho_%s' % SHORT[stimset])


#%% 4. Labeled vs unlabeled sources: FF (V1lab vs V1unl L2/3 -> PM unl per PM layer) and FB (PMlab vs PMunl per PM
# layer -> V1 unl); rows = fraction positive, negative (lab and unl overlaid), lab - unl of each; columns = comparisons
LABCOMPS    = ['FF V1 L2/3 -> PM L2/3', 'FF V1 L2/3 -> PM L5', 'FB PM L2/3 -> V1', 'FB PM L5 -> V1']
for stimset in STIMSETS:
    pr      = profiles[stimset]
    fig, axes = plt.subplots(4, len(LABCOMPS), figsize=panel_figsize(len(LABCOMPS), 4), sharex=True)
    for ic, comp in enumerate(LABCOMPS):
        ga, gb  = COMPS[comp]
        for irow, stat in enumerate(['pos', 'neg']):
            overlay_panel(axes[irow, ic], pr, ga, gb, stat, CLR_LAB, CLR_UNL, ga, gb)
            axes[irow, ic].text(0.98, 0.98, comp_text(stimset, comp, stat), transform=axes[irow, ic].transAxes,
                                ha='right', va='top', fontsize=5)
            diff_panel(axes[irow + 2, ic], pr, ga, gb, stat, CLR_POS if stat == 'pos' else CLR_NEG)
        axes[0, ic].set_title(comp)
        axes[0, ic].legend(frameon=False, fontsize=5, loc='center right')
        axes[-1, ic].set_xlabel(u'|ΔRF| (deg)')
    for irow, lab in enumerate(['Fraction sig. positive', 'Fraction sig. negative', 'Positive: lab - unl',
                                'Negative: lab - unl']):
        axes[irow, 0].set_ylabel(lab, color=CLR_POS if 'ositive' in lab else CLR_NEG)
    fig.suptitle('%s, labeled vs unlabeled sources, partners unlabeled, %s' % (stimset, title_tag))
    fig.tight_layout()
    my_savefig(fig, savedir, 'Drf_frac_sign_lab_vs_unl_%s' % SHORT[stimset])

# %%


#%% 5. Feedback follow-up of 08a: labeled PM L2/3 -> V1 have higher, labeled PM L5 -> V1 lower correlations with
# matched-RF V1 neurons than unlabeled PM neurons of the same layer. Is that from more significantly positive or from
# fewer (more) significantly negative pairs? Per session lab - unl at matched RFs (params['deltarf_center']), at
# distant RFs (params['deltarf_surround']) and matched - distant, for the mean correlation, its exact split into the
# contributions of significantly positive, negative and non-significant pairs (mean = cpos + cneg + cns, so
# lab - unl of the mean = the sum of the three lab - unl contributions), and the fractions positive / negative.
# Label x layer interaction: (lab - unl)_L2/3 - (lab - unl)_L5, paired over sessions with both layers (as 08a).
FB_LAYERS   = {'PM L2/3': ('PMlabL2/3-V1unl', 'PMunlL2/3-V1unl'), 'PM L5': ('PMlabL5-V1unl', 'PMunlL5-V1unl')}
FB_STATS    = {'mean': 'Mean corr', 'cpos': 'Contribution sig. pos', 'cneg': 'Contribution sig. neg',
               'cns': 'Contribution n.s.', 'pos': 'Fraction sig. pos', 'neg': 'Fraction sig. neg'}
FB_MEASURES = ['matched', 'distant', 'matched - distant']


def lab_minus_unl(pr, ga, gb, stat):
    """Per session lab - unl at matched RFs, distant RFs, and matched - distant (dict measure -> sessions)."""
    v   = {}
    for g in (ga, gb):
        ig  = gnames.index(g)
        P   = ses_profiles(pr[stat][ig], pr['count'][ig], MIN_COUNTS)
        v[g] = {b: band_mean(P, pr['count'][ig], band) for b, band in BANDS.items()}
    d   = {b: v[ga][b] - v[gb][b] for b in BANDS}
    d['matched - distant'] = d['matched'] - d['distant']
    return d


def paired_stats(x, y=None):
    """Mean, SEM, one-sample (y None) or paired t-test p and n over sessions with finite values."""
    ok  = np.isfinite(x) if y is None else np.isfinite(x) & np.isfinite(y)
    d   = x[ok] if y is None else x[ok] - y[ok]
    if ok.sum() < 3:
        return np.mean(d) if ok.any() else np.nan, np.nan, np.nan, ok.sum()
    return np.mean(d), stats.sem(d), stats.ttest_1samp(d, 0)[1], ok.sum()


fbrows, FB = [], {}
for stimset in STIMSETS:
    pr      = profiles[stimset]
    for stat in FB_STATS:
        D   = {ly: lab_minus_unl(pr, ga, gb, stat) for ly, (ga, gb) in FB_LAYERS.items()}
        FB[(stimset, stat)] = D
        for meas in FB_MEASURES:
            for ly in FB_LAYERS:
                m, se, p, n = paired_stats(D[ly][meas])
                fbrows.append(dict(stimset=stimset, stat=stat, measure=meas, test='lab - unl, ' + ly,
                                   mean=m, sem=se, p=p, n_ses=n))
            m, se, p, n = paired_stats(D['PM L2/3'][meas], D['PM L5'][meas])
            fbrows.append(dict(stimset=stimset, stat=stat, measure=meas, test='interaction L2/3 - L5',
                               mean=m, sem=se, p=p, n_ses=n))
fbtable     = pd.DataFrame(fbrows)
fbtable.to_csv(os.path.join(savedir, 'FB_lab_unl_pos_neg_decomposition.csv'), index=False)
print(fbtable[fbtable.measure == 'matched'].round(5).to_string(index=False))


#%% Figure: lab - unl per PM source layer (mean +- SEM over sessions, dots = sessions), at matched RFs and for
# matched - distant; left: the mean correlation and its three contributions, right: the fractions positive / negative
clrs_layer  = dict(zip(FB_LAYERS, sns.color_palette('colorblind', 2)))
for stimset in STIMSETS:
    fig, axes = plt.subplots(2, 2, figsize=panel_figsize(2, 2), gridspec_kw=dict(width_ratios=[2, 1.2]))
    for irow, meas in enumerate(['matched', 'matched - distant']):
        for icol, stats_ in enumerate([['mean', 'cpos', 'cneg', 'cns'], ['pos', 'neg']]):
            ax  = axes[irow, icol]
            for ist, stat in enumerate(stats_):
                for il, ly in enumerate(FB_LAYERS):
                    x   = ist + (il - 0.5) * 0.35
                    v   = FB[(stimset, stat)][ly][meas]
                    v   = v[np.isfinite(v)]
                    if len(v) == 0:
                        continue
                    ax.scatter(np.full(len(v), x) + np.random.default_rng(ist * 10 + il).uniform(-0.06, 0.06, len(v)),
                               v, s=2, color=clrs_layer[ly], alpha=0.5, linewidths=0)
                    ax.errorbar(x, np.mean(v), yerr=stats.sem(v) if len(v) > 1 else 0, fmt='o', color=clrs_layer[ly],
                                markersize=3, capsize=1.5, label=ly if ist == 0 else None)
                    r   = fbtable[(fbtable.stimset == stimset) & (fbtable.stat == stat) & (fbtable.measure == meas)
                                  & (fbtable.test == 'lab - unl, ' + ly)].iloc[0]
                    ax.text(x, np.max(v), format_pval(r.p).replace('p ', ''),
                            ha='center', va='bottom', fontsize=4, rotation=90, color=clrs_layer[ly])
            ax.axhline(0, color='grey', linestyle=':')
            ax.set_xticks(range(len(stats_)))
            ax.set_xticklabels([FB_STATS[s] for s in stats_], rotation=30, ha='right')
            ax.set_ylabel('lab - unl, %s' % meas)
    axes[0, 0].legend(frameon=False, fontsize=5)
    axes[0, 0].set_title('Mean = pos + neg + n.s. contributions')
    axes[0, 1].set_title('Fractions')
    fig.suptitle('%s, FB: PMlab vs PMunl -> V1unl per PM source layer, %s' % (stimset, title_tag))
    fig.tight_layout()
    my_savefig(fig, savedir, 'FB_lab_unl_pos_neg_decomposition_%s' % SHORT[stimset])

# %%
