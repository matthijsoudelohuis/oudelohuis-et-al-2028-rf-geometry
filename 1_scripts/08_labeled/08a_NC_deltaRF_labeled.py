# -*- coding: utf-8 -*-
"""
Correlations vs delta RF of labeled projection neurons vs unlabeled neurons of the same area: PM-projecting V1 neurons
(V1lab) vs unlabeled V1 neurons (V1unl), and V1-projecting PM neurons (PMlab) vs unlabeled PM neurons (PMunl). The
labeled counterpart of 06b (within area, delta ori) and 07a (across areas).
Every comparison differs only in the label of the source neuron; its partners are unlabeled neurons:
    within V1       V1lab-V1unl vs V1unl-V1unl
    within PM       PMlab-PMunl vs PMunl-PMunl
    V1 -> PM (FF)   V1lab-PMunl vs V1unl-PMunl      (feedforward projection neurons with the target area)
    PM -> V1 (FB)   PMlab-V1unl vs PMunl-V1unl      (feedback projection neurons with the target area)
plus V1lab-PMlab (both labeled) across areas in part 1. Unordered pairs, each counted once (unl-unl within an area:
upper triangle).
Part 1 (delta RF, all pairs, no tuning filter): grating stimuli = GR and GN sessions pooled (noise correlations), and
all SP sessions (trace correlations). Part 2 (delta ori): GR sessions and SP sessions with GR tuning (GN has 3
orientations only); both neurons tuned.
Relaxed inclusion (local overrides below): the labeled populations are small (PM: median ~35 labeled neurons per
session with RF fit r2 > 0.05, ~21 at r2 > 0.1, ~11 with the 06 tuning filter; V1 labeled neurons are all L2/3).
Difference measure: per session lab - unl (same session and bins), then mean +- SEM over sessions; this removes the
session-level variation that labeled and unlabeled neurons share. Compared with the lab values alone at the end.
Delta RF is computed here from the loaded celldata (v2 RFs, as bin_corr_deltarf_ses does), not taken from the stored
01b distmat_rf (computed before the datasets were rebuilt with v2 RFs).
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from scipy import stats
from statsmodels.stats.multitest import multipletests

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
from rfgeometry.utils.plot_lib import *  # shared colors, styling, panel_figsize, my_savefig, format_pval

# 'noise_corr' (01b) or 'noise_corr_FA': noise correlations without the first FA mode (per area and condition, 01b);
# with 'noise_corr_FA' only the grating stimuli are analysed and the outputs go to out/noise_corr_FA/
CORR_VARIANT = 'noise_corr'
# RF estimate (v2 fits in the datasets) and RF filter: 'r2' = RF fit r2 > R2_THR; 'sig' = v2 RF significant vs the
# session's shuffle null (rf_sig_<RF_TYPE>, p < 0.01) and r2 > R2_THR. Fsmooth: r2 is 1 for interpolated RFs and NaN
# without an RF estimate. Non-default choices write to out/<variant>/ subfolders.
RF_TYPE     = params['rf_type']     # 'F', 'Fneu' or 'Fsmooth'; a different value is a local override of params['rf_type']
RF_FILTER   = 'r2'
variant     = ([] if CORR_VARIANT == 'noise_corr' else [CORR_VARIANT]) + \
              ([] if (RF_TYPE, RF_FILTER) == (params['rf_type'], 'r2') else ['%s_%s' % (RF_TYPE, RF_FILTER)])
savedir     = pipeline_dir('08a_NC_deltaRF_labeled', 'out', *variant)

def apply_rf_filter(ses):
    """RF_FILTER 'sig': neurons whose v2 RF is not significant (rf_sig_<RF_TYPE>) get rf_r2 NaN, so every r2 filter
    below (here and in corr_lib / geom_lib) drops them."""
    if RF_FILTER == 'sig':
        cd  = ses.celldata
        cd['rf_r2_' + RF_TYPE] = cd['rf_r2_' + RF_TYPE].where(cd['rf_sig_' + RF_TYPE].fillna(False).astype(bool))
    return ses

R2_THR      = 0.05      # local override of params['r2_thr'] (relaxed: more labeled neurons)
TUNED_THR   = 0.01      # tuning_var threshold, local override of params['tuned_thr'] (relaxed)
MIN_COUNTS  = 20        # pairs per delta RF bin and session, local override of params['min_counts'] (relaxed)
MIN_NCELLS  = 5         # min source neurons of a group in a session to use the group

# stimulus set -> (protocols, correlation)
STIMSETS    = {'Grating Stimuli': (['GR', 'GN'], params['corr_type']), 'Spontaneous': (['SP'], params['corr_type_SP'])}
CORRLABELS  = {'noise_corr': 'Noise correlation', 'trace_corr': 'Trace correlation'}
if CORR_VARIANT == 'noise_corr_FA':
    STIMSETS    = {'Grating Stimuli': STIMSETS['Grating Stimuli']}
    CORRLABELS['noise_corr'] = 'Noise corr. (FA mode 1 removed)'
# pair groups: (source area, source label, target area, target label)
GROUPS      = {'V1lab-V1unl': ('V1', 'lab', 'V1', 'unl'), 'V1unl-V1unl': ('V1', 'unl', 'V1', 'unl'),
               'PMlab-PMunl': ('PM', 'lab', 'PM', 'unl'), 'PMunl-PMunl': ('PM', 'unl', 'PM', 'unl'),
               'V1lab-PMunl': ('V1', 'lab', 'PM', 'unl'), 'V1unl-PMunl': ('V1', 'unl', 'PM', 'unl'),
               'PMlab-V1unl': ('PM', 'lab', 'V1', 'unl'), 'PMunl-V1unl': ('PM', 'unl', 'V1', 'unl'),
               'V1lab-PMlab': ('V1', 'lab', 'PM', 'lab')}
gnames      = list(GROUPS)
# comparisons: (labeled source group, unlabeled source group)
COMPS       = {'Within V1': ('V1lab-V1unl', 'V1unl-V1unl'), 'Within PM': ('PMlab-PMunl', 'PMunl-PMunl'),
               'V1 -> PM (FF)': ('V1lab-PMunl', 'V1unl-PMunl'), 'PM -> V1 (FB)': ('PMlab-V1unl', 'PMunl-V1unl')}
CLR_LAB, CLR_UNL, CLR_LABLAB = get_clr_labelpairs(['lab-unl', 'unl-unl', 'lab-lab'])
deltaoris   = np.arange(0, 90 + 1e-9, 22.5)     # deg
clrs_dori   = sns.color_palette('viridis', len(deltaoris))
drf_edges   = np.arange(0, 50 + 1e-9, 5)        # deg
drf_centers = drf_edges[:-1] + np.diff(drf_edges) / 2

#%% Per session: sum and count of the correlations per pair group x delta ori x delta RF bin
def bin_session(ses, corr_field, tuning):
    """Returns S, C (groups x delta ori x delta RF bins) and the number of source neurons per group. tuning=False:
    no tuning filter, all pairs in delta ori class 0; tuning=True: both neurons tuned, binned by delta ori."""
    cd      = ses.celldata
    keep    = (cd['rf_r2_' + RF_TYPE] > R2_THR).to_numpy()
    if tuning:
        keep = keep & (cd['tuning_var'] > TUNED_THR).to_numpy() & np.isfinite(cd['pref_ori'].to_numpy(dtype=float))
    area    = cd['roi_name'].to_numpy()
    lab     = cd['labeled'].to_numpy()
    az      = cd['rf_az_' + RF_TYPE].to_numpy(dtype=float)
    el      = cd['rf_el_' + RF_TYPE].to_numpy(dtype=float)
    corrmat = getattr(ses, corr_field)
    S       = np.zeros((len(GROUPS), len(deltaoris), len(drf_edges) - 1))
    C       = np.zeros_like(S)
    nsrc    = np.zeros(len(GROUPS), int)
    for ig, (sa, sl, ta, tl) in enumerate(GROUPS.values()):
        isrc    = np.where(keep & (area == sa) & (lab == sl))[0]
        itgt    = np.where(keep & (area == ta) & (lab == tl))[0]
        nsrc[ig] = len(isrc)
        if len(isrc) < MIN_NCELLS or len(itgt) < MIN_NCELLS:
            continue
        ix      = np.ix_(isrc, itgt)
        corr    = corrmat[ix]
        drf     = np.hypot(az[itgt][None, :] - az[isrc][:, None], el[itgt][None, :] - el[isrc][:, None])
        sel     = np.isfinite(corr) & np.isfinite(drf) & (drf < drf_edges[-1])
        if sa == ta:
            sel &= ses.distmat_xyz[ix] >= params['min_dist']
            if sl == tl:                                    # same population: each unordered pair once
                sel &= np.triu(np.ones(sel.shape, bool), k=1)
        if tuning:
            dori = ses.delta_pref[ix]
            sel &= np.isfinite(dori)
            io   = np.round(dori[sel] / 22.5).astype(int)
        else:
            io   = np.zeros(sel.sum(), int)
        ib      = np.digitize(drf[sel], drf_edges) - 1
        key     = io * (len(drf_edges) - 1) + ib
        S[ig]   = np.bincount(key, weights=corr[sel], minlength=S[ig].size).reshape(S[ig].shape)
        C[ig]   = np.bincount(key, minlength=C[ig].size).reshape(C[ig].shape)
    return S, C, nsrc

def to_means(S, C, min_counts=MIN_COUNTS):
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(C >= min_counts, S / C, np.nan)

results = {}
for s, (protocols, corr_field) in STIMSETS.items():
    A, B = dict(S=[], C=[], ns=[], ids=[]), dict(S=[], C=[], ns=[], ids=[])
    for protocol in protocols:
        sessions, _ = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
        for ses in tqdm(sessions, desc='%s %s' % (s, protocol)):
            if protocol == 'SP':
                del ses.calciumdata                         # correlations are precomputed (01b)
            apply_rf_filter(ses)
            load_pairwise([ses], protocol=protocol, corr_fields=[corr_field], pair_fields=['distmat_xyz'])
            if CORR_VARIANT == 'noise_corr_FA' and protocol != 'SP':   # use the FA-removed matrix as noise_corr
                load_pairwise([ses], protocol=protocol, corr_fields=[CORR_VARIANT], pair_fields=[], delta_pref=False)
                setattr(ses, corr_field, ses.noise_corr_FA)
                del ses.noise_corr_FA
            Sa, Ca, na = bin_session(ses, corr_field, tuning=False)
            A['S'].append(Sa[:, 0]), A['C'].append(Ca[:, 0]), A['ns'].append(na), A['ids'].append(ses.session_id)
            # delta ori: GR tuning only (GR sessions, SP sessions with tuning copied from GR)
            tp = ses.sessiondata['tuning_protocol'][0] if protocol == 'SP' else protocol
            if tp == 'GR':
                Sb, Cb, nb = bin_session(ses, corr_field, tuning=True)
                B['S'].append(Sb), B['C'].append(Cb), B['ns'].append(nb), B['ids'].append(ses.session_id)
            for f in [corr_field, 'distmat_xyz']:
                delattr(ses, f)                             # free memory
        del sessions
    for d in (A, B):
        d['S'], d['C'], d['ns'] = np.array(d['S']), np.array(d['C']), np.array(d['ns'])
        d['M'] = to_means(d['S'], d['C'])
    results[s] = dict(A=A, B=B, corr_field=corr_field)

for s, r in results.items():
    print('%s: %d sessions (delta RF, all pairs), %d sessions (delta ori, GR tuning)' % (s, len(r['A']['ids']), len(r['B']['ids'])))
    for ig, g in enumerate(gnames):
        print('   %-12s source neurons per session (median, all / tuned): %4d / %4d | pairs (median, all): %7d'
              % (g, np.median(r['A']['ns'][:, ig]), np.median(r['B']['ns'][:, ig]), np.median(r['A']['C'][:, ig].sum(-1))))

#%% Matched- and distant-RF means from the binned sums
def matched_distant(S, C):
    """Matched-RF and distant-RF mean correlation over the last axis (delta RF bins), NaN if too few pairs."""
    sel = lambda lohi: (drf_centers >= lohi[0]) & (drf_centers <= lohi[1])   # bounds inclusive (params)
    out = []
    for rng in [params['deltarf_center'], params['deltarf_surround']]:
        n = C[..., sel(rng)].sum(-1)
        with np.errstate(invalid='ignore', divide='ignore'):
            m = S[..., sel(rng)].sum(-1) / n
        m[n < MIN_COUNTS] = np.nan
        out.append(m)
    return out
rangelabel  = 'Matched - distant RF\n(%g-%g vs %g-%g deg)' % (params['deltarf_center'] + params['deltarf_surround'])

def paired_test(a, b):
    """Paired t-test and Wilcoxon signed-rank of a vs b over the sessions with both values."""
    ok  = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return ok.sum(), np.nan, np.nan, np.nan
    d   = a[ok] - b[ok]
    return ok.sum(), d.mean(), stats.ttest_1samp(d, 0).pvalue, stats.wilcoxon(d).pvalue


#%% ##############################################################################################################
# Part 1: correlation vs delta RF, all pairs (no tuning filter)
# ##############################################################################################################
#%% Figure: correlation vs delta RF, labeled vs unlabeled source neurons (rows: stimulus sets, columns: comparisons)
fig, axes = plt.subplots(len(STIMSETS), len(COMPS), figsize=panel_figsize(len(COMPS), len(STIMSETS)), squeeze=False)
for i_s, (s, r) in enumerate(results.items()):
    M = r['A']['M']
    for ic, (comp, (glab, gunl)) in enumerate(COMPS.items()):
        ax = axes[i_s, ic]
        curves = [(gunl, CLR_UNL), (glab, CLR_LAB)] + ([('V1lab-PMlab', CLR_LABLAB)] if 'FF' in comp else [])
        for g, clr in curves:
            ig = gnames.index(g)
            shaded_error(drf_centers, M[:, ig], error='sem', ax=ax, color=clr)
            ax.plot([], [], color=clr, label='%s (n=%d)' % (g, np.sum(np.any(np.isfinite(M[:, ig]), 1))))
        ax.set_xlim([0, drf_edges[-1]])
        ax.set_title('%s, %s' % (s, comp))
        ax.set_xlabel('$\\Delta$RF (deg)')
        ax.set_ylabel(CORRLABELS[r['corr_field']])
        ax.legend(frameon=False, fontsize=5)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Corr_deltaRF_lab_unl_%s_%s' % (RF_TYPE, params['calciumversion']))

#%% Figure: per-session difference lab - unl vs delta RF (mean +- SEM over sessions; * bins with p < 0.05 after
# correction over bins, one-sample t-test)
fig, axes = plt.subplots(len(STIMSETS), len(COMPS), figsize=panel_figsize(len(COMPS), len(STIMSETS)), squeeze=False, sharex=True)
for i_s, (s, r) in enumerate(results.items()):
    M = r['A']['M']
    for ic, (comp, (glab, gunl)) in enumerate(COMPS.items()):
        ax  = axes[i_s, ic]
        D   = M[:, gnames.index(glab)] - M[:, gnames.index(gunl)]
        ax.plot(drf_centers, D.T, color=CLR_LAB, alpha=0.2, lw=0.4)
        shaded_error(drf_centers, D, error='sem', ax=ax, color=CLR_LAB)
        p   = np.array([stats.ttest_1samp(D[:, ib], 0, nan_policy='omit').pvalue if np.sum(np.isfinite(D[:, ib])) > 2
                        else np.nan for ib in range(D.shape[1])], dtype=float)
        ok  = np.isfinite(p)
        pc  = np.full_like(p, np.nan)
        if ok.any():
            pc[ok] = multipletests(p[ok], method=params['multcomp_method'])[1]
        m   = np.nanmean(D, 0)
        ylo, yhi = np.nanpercentile(D, [2, 98]) if np.isfinite(D).any() else (-0.01, 0.01)
        ax.set_ylim(ylo, yhi)
        for ib in np.where(pc < 0.05)[0]:
            ax.text(drf_centers[ib], yhi, '*', ha='center', va='top', fontsize=7)
        ax.axhline(0, color='k', lw=0.5, ls=':')
        ax.set_title('%s, %s\n(n=%d sessions)' % (s, comp, np.sum(np.any(np.isfinite(D), 1))))
        ax.set_xlabel('$\\Delta$RF (deg)')
        ax.set_ylabel('lab - unl %s' % CORRLABELS[r['corr_field']].lower())
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Corr_deltaRF_lab_minus_unl_%s_%s' % (RF_TYPE, params['calciumversion']))

#%% Mean correlation level, matched- and distant-RF pairs and matched - distant RF: lab vs unl, paired over sessions
rows = []
fig, axes = plt.subplots(len(STIMSETS), len(COMPS), figsize=panel_figsize(len(COMPS), len(STIMSETS)), squeeze=False)
for i_s, (s, r) in enumerate(results.items()):
    S, C        = r['A']['S'], r['A']['C']
    nr, fr      = matched_distant(S, C)
    with np.errstate(invalid='ignore', divide='ignore'):
        allm    = np.where(C.sum(-1) >= MIN_COUNTS, S.sum(-1) / C.sum(-1), np.nan)   # all pairs with delta RF < 50
    measures    = {'mean (all dRF)': allm, 'matched': nr, 'distant': fr, 'matched - distant': nr - fr}
    for ic, (comp, (glab, gunl)) in enumerate(COMPS.items()):
        il, iu  = gnames.index(glab), gnames.index(gunl)
        for mname, X in measures.items():
            n, d, pt, pw = paired_test(X[:, il], X[:, iu])
            rows.append(dict(stimset=s, comparison=comp, measure=mname, n_ses=n, lab=np.nanmean(X[:, il]),
                             unl=np.nanmean(X[:, iu]), lab_minus_unl=d, p_ttest=pt, p_wilcoxon=pw))
        ax      = axes[i_s, ic]
        for k, mname in enumerate(['mean (all dRF)', 'matched - distant']):
            X   = measures[mname]
            ok  = np.isfinite(X[:, il]) & np.isfinite(X[:, iu])
            xs  = np.array([0, 1]) + 2.5 * k
            ax.plot(xs, np.stack([X[ok, iu], X[ok, il]]), color='grey', lw=0.4, alpha=0.6)
            ax.errorbar(xs, [X[ok, iu].mean(), X[ok, il].mean()], yerr=[stats.sem(X[ok, iu]), stats.sem(X[ok, il])],
                        color='k', marker='o', ms=2, ls='none')
            n, d, pt, pw = paired_test(X[:, il], X[:, iu])
            ax.text(xs.mean(), 1, format_pval(pt) if np.isfinite(pt) else '', transform=ax.get_xaxis_transform(),
                    ha='center', va='top', fontsize=5)
        ax.axhline(0, color='k', lw=0.5, ls=':')
        ax.set_xticks([0, 1, 2.5, 3.5], ['unl', 'lab', 'unl', 'lab'])
        ax.set_xlabel('mean          matched - distant')
        ax.set_title('%s, %s' % (s, comp))
        ax.set_ylabel(CORRLABELS[r['corr_field']])
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Corr_mean_nearfar_lab_vs_unl_%s_%s' % (RF_TYPE, params['calciumversion']))
stats_all = pd.DataFrame(rows)
stats_all.to_csv(os.path.join(savedir, 'Corr_mean_nearfar_lab_vs_unl_%s_%s.csv' % (RF_TYPE, params['calciumversion'])), index=False)
print('Labeled vs unlabeled source neurons, paired over sessions (lab - unl; paired t-test, Wilcoxon):')
for _, rw in stats_all.iterrows():
    print('  %-16s %-14s %-18s lab %.4f unl %.4f, lab-unl %+.4f (n=%d, t: %s, W: %s)'
          % (rw.stimset, rw.comparison, rw.measure, rw.lab, rw.unl, rw.lab_minus_unl, rw.n_ses,
             format_pval(rw.p_ttest) if np.isfinite(rw.p_ttest) else 'nan',
             format_pval(rw.p_wilcoxon) if np.isfinite(rw.p_wilcoxon) else 'nan'))


#%% ##############################################################################################################
# Part 2: delta ori (GR tuning, both neurons tuned)
# ##############################################################################################################
#%% Figure: correlation vs delta RF per delta ori, labeled source neurons (rows: stimulus sets, columns: comparisons)
for lname, gi in [('lab', 0), ('unl', 1)]:
    fig, axes = plt.subplots(len(STIMSETS), len(COMPS), figsize=panel_figsize(len(COMPS), len(STIMSETS)), squeeze=False)
    for i_s, (s, r) in enumerate(results.items()):
        for ic, (comp, gg) in enumerate(COMPS.items()):
            ax  = axes[i_s, ic]
            ig  = gnames.index(gg[gi])
            for io, d in enumerate(deltaoris):
                shaded_error(drf_centers, r['B']['M'][:, ig, io], error='sem', ax=ax, color=clrs_dori[io])
                ax.plot([], [], color=clrs_dori[io], label='%g$\\degree$' % d)
            ax.axhline(0, color='k', lw=0.5, ls=':')
            ax.set_xlim([0, drf_edges[-1]])
            ax.set_title('%s, %s\n%s' % (s, comp, gg[gi]))
            ax.set_xlabel('$\\Delta$RF (deg)')
            ax.set_ylabel(CORRLABELS[r['corr_field']])
        axes[i_s, -1].legend(title='$\\Delta$ori', frameon=False, fontsize=5, title_fontsize=5, loc='upper left',
                             bbox_to_anchor=(1, 1))
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout()
    my_savefig(fig, savedir, 'Corr_deltaRF_deltaori_%s_%s_%s' % (lname, RF_TYPE, params['calciumversion']))

#%% Matched - distant RF per delta ori: lab vs unl (top) and the per-session difference lab - unl (bottom)
rows = []
for i_s, (s, r) in enumerate(results.items()):
    nr, fr  = matched_distant(r['B']['S'], r['B']['C'])
    amp     = nr - fr                                       # sessions x groups x delta ori
    fig, axes = plt.subplots(2, len(COMPS), figsize=panel_figsize(len(COMPS), 2), sharex=True)
    for ic, (comp, (glab, gunl)) in enumerate(COMPS.items()):
        il, iu  = gnames.index(glab), gnames.index(gunl)
        ax      = axes[0, ic]
        for ig, clr, lab_ in [(iu, CLR_UNL, gunl), (il, CLR_LAB, glab)]:
            shaded_error(deltaoris, amp[:, ig], error='sem', ax=ax, color=clr)
            ax.plot([], [], color=clr, label=lab_)
        ax.axhline(0, color='k', lw=0.5, ls=':')
        ax.set_title('%s, %s' % (s, comp))
        ax.legend(frameon=False, fontsize=5)
        ax      = axes[1, ic]
        D       = amp[:, il] - amp[:, iu]
        shaded_error(deltaoris, D, error='sem', ax=ax, color=CLR_LAB)
        ax.axhline(0, color='k', lw=0.5, ls=':')
        for io, d in enumerate(deltaoris):
            n, dm, pt, pw = paired_test(amp[:, il, io], amp[:, iu, io])
            rows.append(dict(stimset=s, comparison=comp, deltaori=d, n_ses=n, lab=np.nanmean(amp[:, il, io]),
                             unl=np.nanmean(amp[:, iu, io]), lab_minus_unl=dm, p_ttest=pt, p_wilcoxon=pw,
                             lab_near=np.nanmean(nr[:, il, io]), lab_far=np.nanmean(fr[:, il, io])))
            if np.isfinite(pt) and pt < 0.05:
                ax.text(d, 1, '*', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=7)
        # iso- (delta ori 0) vs orthotuned (delta ori 90) labeled pairs
        n, dm, pt, pw = paired_test(amp[:, il, 0], amp[:, il, -1])
        axes[0, ic].text(0.98, 0.02, '%s iso vs ortho: %s (n=%d)' % (glab, format_pval(pt) if np.isfinite(pt) else 'nan', n),
                         transform=axes[0, ic].transAxes, ha='right', va='bottom', fontsize=5, color=CLR_LAB)
        ax.set_xticks(deltaoris)
        ax.set_xlabel('$\\Delta$ori (deg)')
    axes[0, 0].set_ylabel(rangelabel)
    axes[1, 0].set_ylabel('lab - unl\n(matched - distant)')
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout()
    my_savefig(fig, savedir, 'Corr_nearfar_deltaori_lab_vs_unl_%s_%s_%s' % (s.split()[0], RF_TYPE, params['calciumversion']))
stats_dori = pd.DataFrame(rows)
stats_dori.to_csv(os.path.join(savedir, 'Corr_nearfar_deltaori_lab_vs_unl_%s_%s.csv' % (RF_TYPE, params['calciumversion'])), index=False)
print('Matched - distant RF per delta ori, lab vs unl source neurons (paired over sessions, uncorrected):')
for _, rw in stats_dori.iterrows():
    print('  %-16s %-14s dori %4.1f: lab %+.4f unl %+.4f, lab-unl %+.4f (n=%d, t: %s)'
          % (rw.stimset, rw.comparison, rw.deltaori, rw.lab, rw.unl, rw.lab_minus_unl, rw.n_ses,
             format_pval(rw.p_ttest) if np.isfinite(rw.p_ttest) else 'nan'))


#%% ##############################################################################################################
# Stability: labeled values alone vs the per-session difference lab - unl
# ##############################################################################################################
# Across-session SD and t (= mean / SEM) of the matched - distant RF effect (part 1, all pairs) and of the mean
# correlation, for lab alone, unl alone and lab - unl. If the session-to-session variation is shared by labeled and
# unlabeled neurons (e.g. overall correlation level), SD(lab - unl) < SD(lab). Split-half: correlation of the
# lab - unl curve vs delta RF between odd and even sessions (and of the lab curve).
rows = []
for s, r in results.items():
    S, C    = r['A']['S'], r['A']['C']
    nr, fr  = matched_distant(S, C)
    with np.errstate(invalid='ignore', divide='ignore'):
        allm = np.where(C.sum(-1) >= MIN_COUNTS, S.sum(-1) / C.sum(-1), np.nan)
    M       = r['A']['M']
    for comp, (glab, gunl) in COMPS.items():
        il, iu  = gnames.index(glab), gnames.index(gunl)
        for mname, X in {'mean (all dRF)': allm, 'matched - distant': nr - fr}.items():
            ok  = np.isfinite(X[:, il]) & np.isfinite(X[:, iu])
            for vname, v in [('lab', X[ok, il]), ('unl', X[ok, iu]), ('lab - unl', X[ok, il] - X[ok, iu])]:
                rows.append(dict(stimset=s, comparison=comp, measure=mname, values=vname, n_ses=ok.sum(),
                                 mean=v.mean(), sd=v.std(ddof=1), t=v.mean() / stats.sem(v)))
        for vname, Y in [('lab', M[:, il]), ('lab - unl', M[:, il] - M[:, iu])]:
            a, b = np.nanmean(Y[0::2], 0), np.nanmean(Y[1::2], 0)
            ok  = np.isfinite(a) & np.isfinite(b)
            rows.append(dict(stimset=s, comparison=comp, measure='split-half r (curve vs dRF)', values=vname,
                             n_ses=np.sum(np.any(np.isfinite(Y), 1)), mean=np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 3 else np.nan))
stab = pd.DataFrame(rows)
stab.to_csv(os.path.join(savedir, 'Stability_lab_vs_difference_%s_%s.csv' % (RF_TYPE, params['calciumversion'])), index=False)
with pd.option_context('display.width', 200, 'display.max_rows', 200):
    print(stab.round(4))

# %%
