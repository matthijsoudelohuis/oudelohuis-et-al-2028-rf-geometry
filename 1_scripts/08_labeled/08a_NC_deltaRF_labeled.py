# -*- coding: utf-8 -*-
"""
Correlations vs delta RF of labeled projection neurons vs unlabeled neurons of the same area: PM-projecting V1 neurons
(V1lab) vs unlabeled V1 neurons (V1unl), and V1-projecting PM neurons (PMlab) vs unlabeled PM neurons (PMunl). The
labeled counterpart of 06b (within area, delta ori) and 07a (across areas).
Every comparison differs only in the label of the source neuron; its partners are unlabeled neurons:
    within V1       V1lab-V1unl vs V1unl-V1unl
    within PM       PMlab-PMunl vs PMunl-PMunl
    within V1, PM   V1lab-V1lab vs V1unl-V1unl, PMlab-PMlab vs PMunl-PMunl (both neurons labeled)
    V1 -> PM (FF)   V1lab-PMunl vs V1unl-PMunl      (feedforward projection neurons with the target area)
    PM -> V1 (FB)   PMlab-V1unl vs PMunl-V1unl      (feedback projection neurons with the target area)
plus V1lab-PMlab (both labeled) across areas in part 1, and the FF comparison per PM target layer (V1 L2/3 sources,
as 07a): V1 L2/3 -> PM L2/3 and V1 L2/3 -> PM L5 (labeled V1 neurons are all L2/3), and the FB comparison per PM
source layer (PM L2/3 -> V1, PM L5 -> V1). Unordered pairs, each counted once (unl-unl within an area:
upper triangle).
Part 1 (delta RF, all pairs, no tuning filter): grating stimuli = GR and GN sessions pooled (noise correlations), and
all SP sessions (trace correlations). Part 2 (delta ori): GR sessions and SP sessions with GR tuning (GN has 3
orientations only); both neurons tuned (gOSI above the session median, params['tuned_thr'], as 07a).
Relaxed inclusion (local overrides below): the labeled populations are small (PM: median ~35 labeled neurons per
session with RF fit r2 > 0.05, ~21 at r2 > 0.1, about half of those with the gOSI tuning filter; V1 labeled neurons are all L2/3).
Difference measure: per session lab - unl (same session and bins), then mean +- SEM over sessions; this removes the
session-level variation that labeled and unlabeled neurons share. Compared with the lab values alone at the end.
As in 07a: exponential decay with delta RF per session and of the mean curve over sessions (session bootstrap;
rfgeometry.utils.decay_lib), tau of labeled vs unlabeled sources, per delta ori, and the label x tuning interaction
((iso - ortho)_lab - (iso - ortho)_unl of the matched - distant RF effect, per session). K_FA (top): 1 (default) = first
FA mode per area removed (01b's _FA correlations, outputs with suffix _k1), 0 = correlations as they are.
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
from rfgeometry.utils.rf_lib import filter_nearlabeled
from rfgeometry.utils.decay_lib import (expdecay, fit_decay, mean_curve, bootstrap_mean_tau,
                                       boot_ci, boot_diff, compare_session_tau)
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
from rfgeometry.utils.plot_lib import *  # shared colors, styling, panel_figsize, my_savefig, format_pval

# K_FA = 1 (default, as 07a): correlations without the first FA mode per area (and stimulus condition), 01b's
# noise_corr_FA / trace_corr_FA, outputs with suffix _k1; 0 = the correlations as they are (no suffix)
K_FA        = 1
FATAG, FALABEL = ('_k1', ' (FA k=1)') if K_FA else ('', '')
# RF estimate (v2 fits in the datasets) and RF filter: 'r2' = RF fit r2 > R2_THR; 'sig' = v2 RF significant vs the
# session's shuffle null (rf_sig_<RF_TYPE>, p < 0.01) and r2 > R2_THR. Fsmooth: r2 is 1 for interpolated RFs and NaN
# without an RF estimate. 'sig_impute' (RF_TYPE 'F' only): the soma (F) RF where it is significant and not an outlier,
# otherwise the neuropil (Fneu) RF of the same neuron if that is significant (same shuffle threshold, p < 0.01): more
# neurons with an RF (PM labeled: median 4 -> ~10 per session), but an imputed RF is the RF of the neuron's location,
# not its own (celldata['rf_imputed']). Non-default choices write to out/<variant>/ subfolders.
RF_TYPE     = params['rf_type']     # 'F', 'Fneu' or 'Fsmooth'; a different value is a local override of params['rf_type']
RF_FILTER   = 'r2'
# NEAR_LAB: unlabeled neurons only within NEAR_LAB um (3D, distmat_xyz) of a labeled neuron of the session
# (rf_lib.filter_nearlabeled), so that labeled and unlabeled neurons come from the same part of the field of view
# (local controls: same retinotopic and anatomical neighbourhood, same imaging depth). None = all unlabeled neurons
# (outputs in out/); otherwise out/nearlab<NEAR_LAB>/. Labeled neurons are always kept.
NEAR_LAB    = None
variant     = [] if (RF_TYPE, RF_FILTER) == (params['rf_type'], 'r2') else ['%s_%s' % (RF_TYPE, RF_FILTER)]
variant     = variant + ([] if NEAR_LAB is None else ['nearlab%d' % NEAR_LAB])
variant     = ['_'.join(variant)] if variant else []
savedir     = pipeline_dir('08a_NC_deltaRF_labeled', 'out', *variant)

def sig_mask(cd, rf_type):
    """v2 RF above the session's shuffle threshold (rf_sig_<rf_type>) and not an outlier (rf_outlier_<rf_type>, if
    stored; as corrsign_lib.rf_ok 'sig')."""
    ok  = cd['rf_sig_' + rf_type].fillna(False).astype(bool).to_numpy()
    if 'rf_outlier_' + rf_type in cd:
        ok = ok & (cd['rf_outlier_' + rf_type] != True).to_numpy()
    return ok

def apply_rf_filter(ses):
    """RF_FILTER 'sig': neurons without a significant v2 RF get rf_r2 NaN, so every r2 filter below drops them.
    'sig_impute': neurons without a significant F RF but with a significant Fneu RF get the Fneu RF (az, el, r2) in
    the F columns (rf_imputed True); neurons with neither get rf_r2 NaN."""
    cd  = ses.celldata
    cd['rf_imputed'] = False
    if RF_FILTER == 'sig':
        cd['rf_r2_' + RF_TYPE] = cd['rf_r2_' + RF_TYPE].where(sig_mask(cd, RF_TYPE))
    elif RF_FILTER == 'sig_impute':
        assert RF_TYPE == 'F', "sig_impute imputes F RFs with Fneu RFs"
        okF     = sig_mask(cd, 'F')
        imp     = ~okF & sig_mask(cd, 'Fneu')
        for v in ['az', 'el', 'r2']:
            cd.loc[imp, 'rf_%s_F' % v] = cd.loc[imp, 'rf_%s_Fneu' % v]
        cd['rf_r2_F'] = cd['rf_r2_F'].where(okF | imp)
        cd['rf_imputed'] = imp
    return ses

R2_THR      = 0.05      # local override of params['r2_thr'] (relaxed: more labeled neurons)
# tuning filter (part 2): gOSI above its (100 - params['tuned_thr'])th percentile over all neurons of the session, as
# 07a. Not relaxed: tuning_var > 0.01 keeps weakly tuned neurons with noisy pref_ori and removes the V1-PM iso - ortho
# effect of 07a (checked December 2026); the r2 relaxation costs little.
MIN_COUNTS  = 20        # pairs per delta RF bin and session, local override of params['min_counts'] (relaxed)
MIN_NCELLS  = 5         # min source neurons of a group in a session to use the group

# stimulus set -> (protocols, correlation)
STIMSETS    = {'Grating Stimuli': (['GR', 'GN'], params['corr_type'] + ('_FA' if K_FA else '')),
               'Spontaneous': (['SP'], params['corr_type_SP'] + ('_FA' if K_FA else ''))}
CORRLABELS  = {'noise_corr': 'Noise correlation', 'trace_corr': 'Trace correlation'}
corrlabel   = lambda f: CORRLABELS[f.replace('_FA', '')] + FALABEL
MIN_PAIRED_FRAC = 0.8   # lab vs unl tau: paired test only if >= this fraction of sessions has both fits (decay_lib)
N_BOOT      = 1000      # bootstrap over sessions of the tau fit on the mean curve
# pair groups: (source area, source label, target area, target label[, source depth, target depth]); depth 'sup' =
# L2/3, 'deep' = L5 (params['layer_splitdepth']), None or left out = all depths
GROUPS      = {'V1lab-V1unl': ('V1', 'lab', 'V1', 'unl'), 'V1unl-V1unl': ('V1', 'unl', 'V1', 'unl'),
               'PMlab-PMunl': ('PM', 'lab', 'PM', 'unl'), 'PMunl-PMunl': ('PM', 'unl', 'PM', 'unl'),
               'V1lab-PMunl': ('V1', 'lab', 'PM', 'unl'), 'V1unl-PMunl': ('V1', 'unl', 'PM', 'unl'),
               'PMlab-V1unl': ('PM', 'lab', 'V1', 'unl'), 'PMunl-V1unl': ('PM', 'unl', 'V1', 'unl'),
               'V1lab-PMlab': ('V1', 'lab', 'PM', 'lab'),
               # both neurons labeled, within area
               'V1lab-V1lab': ('V1', 'lab', 'V1', 'lab'), 'PMlab-PMlab': ('PM', 'lab', 'PM', 'lab'),
               # FF per PM target layer, V1 L2/3 sources (labeled V1 neurons are all L2/3; as 07a)
               'V1lab-PMunlL2/3': ('V1', 'lab', 'PM', 'unl', 'sup', 'sup'),
               'V1unl-PMunlL2/3': ('V1', 'unl', 'PM', 'unl', 'sup', 'sup'),
               'V1lab-PMunlL5': ('V1', 'lab', 'PM', 'unl', 'sup', 'deep'),
               'V1unl-PMunlL5': ('V1', 'unl', 'PM', 'unl', 'sup', 'deep'),
               # FB per PM source layer, all V1 targets
               'PMlabL2/3-V1unl': ('PM', 'lab', 'V1', 'unl', 'sup', None),
               'PMunlL2/3-V1unl': ('PM', 'unl', 'V1', 'unl', 'sup', None),
               'PMlabL5-V1unl': ('PM', 'lab', 'V1', 'unl', 'deep', None),
               'PMunlL5-V1unl': ('PM', 'unl', 'V1', 'unl', 'deep', None)}
GROUPS      = {g: v + (None,) * (6 - len(v)) for g, v in GROUPS.items()}
gnames      = list(GROUPS)
# comparisons: (labeled source group, unlabeled source group)
COMPS       = {'Within V1': ('V1lab-V1unl', 'V1unl-V1unl'), 'Within PM': ('PMlab-PMunl', 'PMunl-PMunl'),
               'Within V1 lab-lab': ('V1lab-V1lab', 'V1unl-V1unl'), 'Within PM lab-lab': ('PMlab-PMlab', 'PMunl-PMunl'),
               'V1 -> PM (FF)': ('V1lab-PMunl', 'V1unl-PMunl'), 'PM -> V1 (FB)': ('PMlab-V1unl', 'PMunl-V1unl'),
               'V1 L2/3 -> PM L2/3': ('V1lab-PMunlL2/3', 'V1unl-PMunlL2/3'),
               'V1 L2/3 -> PM L5': ('V1lab-PMunlL5', 'V1unl-PMunlL5'),
               'PM L2/3 -> V1': ('PMlabL2/3-V1unl', 'PMunlL2/3-V1unl'),
               'PM L5 -> V1': ('PMlabL5-V1unl', 'PMunlL5-V1unl')}
# V1-PM comparisons per PM layer (figure of part 1)
COMPS_PMLAYERS = ['V1 L2/3 -> PM L2/3', 'V1 L2/3 -> PM L5', 'PM L2/3 -> V1', 'PM L5 -> V1']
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
    if NEAR_LAB is not None:
        keep = keep & np.asarray(filter_nearlabeled(ses, radius=NEAR_LAB))
    if tuning:
        gosi = cd['gOSI'].to_numpy(dtype=float)
        keep = keep & (gosi > np.nanpercentile(gosi, 100 - params['tuned_thr'])) \
               & np.isfinite(cd['pref_ori'].to_numpy(dtype=float))
    area    = cd['roi_name'].to_numpy()
    lab     = cd['labeled'].to_numpy()
    depth   = np.where(cd['depth'].to_numpy(dtype=float) < params['layer_splitdepth'], 'sup', 'deep')
    az      = cd['rf_az_' + RF_TYPE].to_numpy(dtype=float)
    el      = cd['rf_el_' + RF_TYPE].to_numpy(dtype=float)
    corrmat = getattr(ses, corr_field)
    S       = np.zeros((len(GROUPS), len(deltaoris), len(drf_edges) - 1))
    C       = np.zeros_like(S)
    nsrc    = np.zeros(len(GROUPS), int)
    for ig, (sa, sl, ta, tl, sd, td) in enumerate(GROUPS.values()):
        isrc    = np.where(keep & (area == sa) & (lab == sl) & ((depth == sd) if sd else True))[0]
        itgt    = np.where(keep & (area == ta) & (lab == tl) & ((depth == td) if td else True))[0]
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

results, rfcounts = {}, []
for s, (protocols, corr_field) in STIMSETS.items():
    A, B = dict(S=[], C=[], ns=[], ids=[]), dict(S=[], C=[], ns=[], ids=[])
    for protocol in protocols:
        sessions, _ = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
        for ses in tqdm(sessions, desc='%s %s' % (s, protocol)):
            if protocol == 'SP':
                del ses.calciumdata                         # correlations are precomputed (01b)
            apply_rf_filter(ses)
            cd = ses.celldata
            for (area, lab), g in cd[cd['roi_name'].isin(['V1', 'PM'])].groupby(['roi_name', 'labeled']):
                rfcounts.append(dict(stimset=s, protocol=protocol, session_id=ses.session_id, area=area, label=lab,
                                     n=len(g), n_rf=int((g['rf_r2_' + RF_TYPE] > R2_THR).sum()),
                                     n_imputed=int((g['rf_imputed'] & (g['rf_r2_' + RF_TYPE] > R2_THR)).sum())))
            load_pairwise([ses], protocol=protocol, corr_fields=[corr_field], pair_fields=['distmat_xyz'])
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

rfcounts = pd.DataFrame(rfcounts)
rfcounts.to_csv(os.path.join(savedir, 'RF_counts_%s_%s.csv' % (RF_TYPE, RF_FILTER)), index=False)
print('Neurons with an RF per session (median; %s, %s), of which imputed:' % (RF_TYPE, RF_FILTER))
print(rfcounts.groupby(['stimset', 'area', 'label'])[['n', 'n_rf', 'n_imputed']].median())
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
#%% Figure: correlation vs delta RF, labeled vs unlabeled source neurons (rows: stimulus sets, columns: comparisons);
# all comparisons, and the V1-PM comparisons per PM layer (FF: PM target layer, FB: PM source layer)
def plot_lab_unl_deltarf(comps, name):
    fig, axes = plt.subplots(len(STIMSETS), len(comps), figsize=panel_figsize(len(comps), len(STIMSETS)), squeeze=False,
                             sharey='row')
    for i_s, (s, r) in enumerate(results.items()):
        M = r['A']['M']
        for ic, comp in enumerate(comps):
            glab, gunl = COMPS[comp]
            ax = axes[i_s, ic]
            curves = [(gunl, CLR_UNL), (glab, CLR_LAB)] + ([('V1lab-PMlab', CLR_LABLAB)] if 'FF' in comp else [])
            for g, clr in curves:
                ig = gnames.index(g)
                shaded_error(drf_centers, M[:, ig], error='sem', ax=ax, color=clr)
                ax.plot([], [], color=clr, label='%s (n=%d)' % (g, np.sum(np.any(np.isfinite(M[:, ig]), 1))))
            ax.set_xlim([0, drf_edges[-1]])
            ax.set_title('%s, %s' % (s, comp))
            ax.set_xlabel('$\\Delta$RF (deg)')
            ax.set_ylabel(corrlabel(r['corr_field']))
            ax.axhline(0, color='k', lw=0.5, ls=':')
            ax.tick_params(labelleft=True)
            ax.legend(frameon=False, fontsize=5)
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout()
    my_savefig(fig, savedir, '%s_%s_%s' % (name, RF_TYPE, params['calciumversion'] + FATAG))

plot_lab_unl_deltarf(list(COMPS), 'Corr_deltaRF_lab_unl')
plot_lab_unl_deltarf(COMPS_PMLAYERS, 'Corr_deltaRF_lab_unl_V1PM_PMlayers')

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
        ax.set_ylabel('lab - unl %s' % corrlabel(r['corr_field']).lower())
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Corr_deltaRF_lab_minus_unl_%s_%s' % (RF_TYPE, params['calciumversion'] + FATAG))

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
        ax.set_ylabel(corrlabel(r['corr_field']))
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Corr_mean_nearfar_lab_vs_unl_%s_%s' % (RF_TYPE, params['calciumversion'] + FATAG))
stats_all = pd.DataFrame(rows)
stats_all.to_csv(os.path.join(savedir, 'Corr_mean_nearfar_lab_vs_unl_%s_%s.csv' % (RF_TYPE, params['calciumversion'] + FATAG)), index=False)
print('Labeled vs unlabeled source neurons, paired over sessions (lab - unl; paired t-test, Wilcoxon):')
for _, rw in stats_all.iterrows():
    print('  %-16s %-14s %-18s lab %.4f unl %.4f, lab-unl %+.4f (n=%d, t: %s, W: %s)'
          % (rw.stimset, rw.comparison, rw.measure, rw.lab, rw.unl, rw.lab_minus_unl, rw.n_ses,
             format_pval(rw.p_ttest) if np.isfinite(rw.p_ttest) else 'nan',
             format_pval(rw.p_wilcoxon) if np.isfinite(rw.p_wilcoxon) else 'nan'))

#%% Label x PM layer interaction (FB): do labeled PM L2/3 neurons correlate more with matched-RF V1 neurons than
# unlabeled PM L2/3 neurons, and labeled PM L5 neurons less than unlabeled PM L5 neurons? Per session
# (lab - unl)_L2/3 - (lab - unl)_L5, paired over the sessions with both layers (all pairs, no tuning filter), for the
# matched-RF correlation and for matched - distant RF. Hypothesis: lab - unl > 0 for L2/3, < 0 for L5, so the
# interaction is > 0 (p two-sided).
LAYERCOMP   = {'L2/3': ('PMlabL2/3-V1unl', 'PMunlL2/3-V1unl'), 'L5': ('PMlabL5-V1unl', 'PMunlL5-V1unl')}
layrows     = []
fig, axes = plt.subplots(len(STIMSETS), 2, figsize=panel_figsize(2, len(STIMSETS)), squeeze=False)
for i_s, (s, r) in enumerate(results.items()):
    nr, fr  = matched_distant(r['A']['S'], r['A']['C'])
    for im, (mname, X) in enumerate({'matched RF': nr, 'matched - distant': nr - fr}.items()):
        D   = {ly: X[:, gnames.index(gl)] - X[:, gnames.index(gu)] for ly, (gl, gu) in LAYERCOMP.items()}
        p_ly = {ly: stats.wilcoxon(d[np.isfinite(d)]).pvalue if np.isfinite(d).sum() > 2 else np.nan for ly, d in D.items()}
        n, d, pt, pw = paired_test(D['L2/3'], D['L5'])
        ok  = np.isfinite(D['L2/3']) & np.isfinite(D['L5'])
        layrows.append(dict(stimset=s, measure=mname, n_paired=n, lab_minus_unl_L23=np.nanmean(D['L2/3']),
                            p_L23_vs_0=p_ly['L2/3'], lab_minus_unl_L5=np.nanmean(D['L5']), p_L5_vs_0=p_ly['L5'],
                            interaction=d, sem=np.std(D['L2/3'][ok] - D['L5'][ok]) / np.sqrt(ok.sum()) if ok.sum() else np.nan,
                            n_L23_larger=np.sum(D['L2/3'][ok] > D['L5'][ok]), p_ttest=pt, p_wilcoxon=pw))
        ax  = axes[i_s, im]
        ax.plot([0, 1], np.stack([D['L2/3'][ok], D['L5'][ok]]), color='grey', lw=0.4, alpha=0.5)
        for ix, ly in enumerate(LAYERCOMP):
            v = D[ly][ok]
            ax.scatter(np.full(len(v), ix), v, s=5, color=CLR_LAB, linewidths=0)
            if len(v):
                ax.errorbar(ix + 0.15, v.mean(), yerr=stats.sem(v) if len(v) > 1 else 0, fmt='o', color='k', ms=2.5)
        ax.axhline(0, color='k', lw=0.5, ls=':')
        ax.set_xticks([0, 1], ['PM L2/3', 'PM L5'])
        ax.set_xlim([-0.5, 1.5])
        ax.set_title('%s, PM -> V1, %s\nlabel x layer: %s (n=%d)'
                     % (s, mname, format_pval(pw) if np.isfinite(pw) else 'nan', n), fontsize=6)
        ax.set_ylabel('Lab - unl source\n(%s)' % mname)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Corr_label_PMlayer_interaction_FB_%s_%s' % (RF_TYPE, params['calciumversion'] + FATAG))
laystats = pd.DataFrame(layrows)
laystats.to_csv(os.path.join(savedir, 'Corr_label_PMlayer_interaction_FB_%s_%s.csv'
                             % (RF_TYPE, params['calciumversion'] + FATAG)), index=False)
print('Label x PM layer (PM -> V1): (lab - unl)_L2/3 - (lab - unl)_L5, paired over sessions:')
for _, rw in laystats.iterrows():
    print('  %-16s %-18s: L2/3 %+.4f (vs 0 %s), L5 %+.4f (vs 0 %s), interaction %+.4f +- %.4f (%d/%d L2/3 larger, '
          't %s, W %s)' % (rw.stimset, rw.measure, rw.lab_minus_unl_L23, format_pval(rw.p_L23_vs_0), rw.lab_minus_unl_L5,
                           format_pval(rw.p_L5_vs_0), rw.interaction, rw['sem'], rw.n_L23_larger, rw.n_paired,
                           format_pval(rw.p_ttest), format_pval(rw.p_wilcoxon)))

#%% Exponential decay with delta RF (decay_lib), labeled vs unlabeled sources: per-session fits (5 deg bins, weighted
# by pairs per bin; paired Wilcoxon if >= MIN_PAIRED_FRAC of the sessions have both fits, else Mann-Whitney) and the fit
# of the mean curve over sessions with a bootstrap over sessions (lab - unl on the same resampled sessions)
taurows, decay = [], {}
for s, r in results.items():
    M, C    = r['A']['M'], r['A']['C']
    fits    = np.array([[fit_decay(drf_centers, M[i, ig], C[i, ig], MIN_COUNTS) for ig in range(len(gnames))]
                        for i in range(len(M))])                         # sessions x groups x (a, tau, c, relSE)
    obs, tb = bootstrap_mean_tau(M, drf_centers, n_boot=N_BOOT)          # groups x (a, tau, c); n_boot x groups
    decay[s] = dict(fits=fits, obs=obs, tb=tb)
    for comp, (glab, gunl) in COMPS.items():
        il, iu  = gnames.index(glab), gnames.index(gunl)
        test, p, nlab = compare_session_tau(fits[:, il, 1], fits[:, iu, 1], MIN_PAIRED_FRAC)
        dlo, dhi, pb = boot_diff(tb[:, il], tb[:, iu])
        for g, ig in [(gunl, iu), (glab, il)]:
            T       = fits[:, ig, 1]
            lo, hi  = boot_ci(tb[:, ig])
            taurows.append(dict(stimset=s, comparison=comp, group=g, n_fit=np.isfinite(T).sum(), n_ses=len(T),
                                tau_median=np.nanmedian(T), tau_mean=np.nanmean(T), test_lab_vs_unl=test,
                                n_label=nlab, p_lab_vs_unl=p, tau_meancurve=obs[ig, 1], ci_lo=lo, ci_hi=hi,
                                frac_boot_failed=np.mean(~np.isfinite(tb[:, ig])),
                                diff_lab_minus_unl=obs[il, 1] - obs[iu, 1], diff_ci_lo=dlo, diff_ci_hi=dhi,
                                p_diff_boot=pb))
tau_df  = pd.DataFrame(taurows)
tau_df.to_csv(os.path.join(savedir, 'Tau_lab_vs_unl_%s_%s.csv' % (RF_TYPE, params['calciumversion'] + FATAG)), index=False)
print('Decay constant tau (deg): per session (median, n valid fits; lab vs unl test) and of the mean curve [95% bootstrap CI]:')
for _, rw in tau_df.iterrows():
    print('  %-16s %-14s %-12s: per session %5.1f (%2d/%2d, %s %s) | mean curve %5.1f [%5.1f, %5.1f], lab - unl %+.1f '
          '[%.1f, %.1f] %s' % (rw.stimset, rw.comparison, rw.group, rw.tau_median, rw.n_fit, rw.n_ses, rw.test_lab_vs_unl,
                               format_pval(rw.p_lab_vs_unl), rw.tau_meancurve, rw.ci_lo, rw.ci_hi, rw.diff_lab_minus_unl,
                               rw.diff_ci_lo, rw.diff_ci_hi, format_pval(rw.p_diff_boot)))

#%% Figure: per-session tau, unl vs lab source (lines: sessions with both fits; black: median +- MAD)
TAU_YMAX = 60       # deg, display only: larger values drawn as ^ at the top
fig, axes = plt.subplots(len(STIMSETS), len(COMPS), figsize=panel_figsize(len(COMPS), len(STIMSETS)), squeeze=False)
for i_s, s in enumerate(results):
    for ic, (comp, (glab, gunl)) in enumerate(COMPS.items()):
        ax  = axes[i_s, ic]
        T   = decay[s]['fits'][:, [gnames.index(gunl), gnames.index(glab)], 1]          # sessions x (unl, lab)
        Tc  = np.minimum(T, TAU_YMAX)
        ax.plot([0, 1], Tc.T, color='grey', lw=0.4, alpha=0.4)
        for ix, clr in enumerate([CLR_UNL, CLR_LAB]):
            v   = T[np.isfinite(T[:, ix]), ix]
            ax.scatter(np.full(len(v), ix), np.minimum(v, TAU_YMAX), s=5, color=clr, linewidths=0,
                       marker='o', clip_on=False)
            if len(v):
                ax.errorbar(ix + 0.2, np.median(v), yerr=stats.median_abs_deviation(v), fmt='o', color='k', ms=2.5)
        rw  = tau_df[(tau_df.stimset == s) & (tau_df.comparison == comp)].iloc[0]
        ax.set_title('%s, %s\n%s, %s (%s)' % (s, comp, rw.test_lab_vs_unl, format_pval(rw.p_lab_vs_unl), rw.n_label),
                     fontsize=6)
        ax.set_xticks([0, 1], [gunl, glab], fontsize=5)
        ax.set_xlim([-0.5, 1.5])
        ax.set_ylim([0, TAU_YMAX])
        ax.set_ylabel('Decay constant $\\tau$ (deg)')
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Tau_lab_vs_unl_sessions_%s_%s' % (RF_TYPE, params['calciumversion'] + FATAG))

#%% Figure: mean curves over sessions with the fitted decay, tau [95% bootstrap CI] per source group
xx  = np.linspace(0, drf_edges[-1], 200)
fig, axes = plt.subplots(len(STIMSETS), len(COMPS), figsize=panel_figsize(len(COMPS), len(STIMSETS)), squeeze=False)
for i_s, (s, r) in enumerate(results.items()):
    for ic, (comp, (glab, gunl)) in enumerate(COMPS.items()):
        ax  = axes[i_s, ic]
        for g, clr in [(gunl, CLR_UNL), (glab, CLR_LAB)]:
            ig  = gnames.index(g)
            ax.plot(drf_centers, mean_curve(r['A']['M'][:, ig]), 'o', ms=2, color=clr)
            fit = decay[s]['obs'][ig]
            if np.all(np.isfinite(fit)):
                ax.plot(xx, expdecay(xx, *fit), color=clr, lw=0.8)
            lo, hi = boot_ci(decay[s]['tb'][:, ig])
            ax.plot([], [], 'o-', ms=2, lw=0.8, color=clr,
                    label='%s: $\\tau$ %s' % (g, '%.1f [%.1f, %.1f]' % (fit[1], lo, hi) if np.isfinite(fit[1]) else 'n.f.'))
        rw  = tau_df[(tau_df.stimset == s) & (tau_df.comparison == comp)].iloc[0]
        ax.set_title('%s, %s\nlab - unl $\\tau$: %s' % (s, comp, format_pval(rw.p_diff_boot)), fontsize=6)
        ax.set_xlim([0, drf_edges[-1]])
        ax.set_xlabel('$\\Delta$RF (deg)')
        ax.set_ylabel(corrlabel(r['corr_field']))
        ax.legend(frameon=False, fontsize=4, loc='upper right', handlelength=1.5)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Tau_lab_vs_unl_meancurve_%s_%s' % (RF_TYPE, params['calciumversion'] + FATAG))


#%% ##############################################################################################################
# Part 2: delta ori (GR tuning, both neurons tuned)
# ##############################################################################################################
#%% Figures: correlation vs delta RF per delta ori, one figure per area pair (within V1, within PM, V1-PM), columns
# = source populations (unlabeled first, then labeled), rows = stimulus sets; y axis shared per row
FIGSETS = {'WithinV1': ['V1unl-V1unl', 'V1lab-V1unl', 'V1lab-V1lab'], 'WithinPM': ['PMunl-PMunl', 'PMlab-PMunl', 'PMlab-PMlab'],
           'V1PM': ['V1unl-PMunl', 'V1lab-PMunl', 'PMlab-V1unl', 'V1lab-PMlab'],
           'V1PMlayers': ['V1unl-PMunlL2/3', 'V1lab-PMunlL2/3', 'V1unl-PMunlL5', 'V1lab-PMunlL5'],
           'PMV1layers': ['PMunlL2/3-V1unl', 'PMlabL2/3-V1unl', 'PMunlL5-V1unl', 'PMlabL5-V1unl']}
for fname, groups in FIGSETS.items():
    fig, axes = plt.subplots(len(STIMSETS), len(groups), figsize=panel_figsize(len(groups), len(STIMSETS)),
                             squeeze=False, sharey='row')
    for i_s, (s, r) in enumerate(results.items()):
        for ic, g in enumerate(groups):
            ax  = axes[i_s, ic]
            ig  = gnames.index(g)
            for io, d in enumerate(deltaoris):
                shaded_error(drf_centers, r['B']['M'][:, ig, io], error='sem', ax=ax, color=clrs_dori[io])
                ax.plot([], [], color=clrs_dori[io], label='%g$\\degree$' % d)
            ax.axhline(0, color='k', lw=0.5, ls=':')
            ax.set_xlim([0, drf_edges[-1]])
            ax.set_title('%s\n%s (n=%d)' % (s, g, np.sum(np.any(np.isfinite(r['B']['M'][:, ig]), axis=(1, 2)))))
            ax.set_xlabel('$\\Delta$RF (deg)')
            ax.tick_params(labelleft=True)
        axes[i_s, 0].set_ylabel(corrlabel(r['corr_field']))
        axes[i_s, -1].legend(title='$\\Delta$ori', frameon=False, fontsize=5, title_fontsize=5, loc='upper left',
                             bbox_to_anchor=(1, 1))
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout()
    my_savefig(fig, savedir, 'Corr_deltaRF_deltaori_%s_%s_%s' % (fname, RF_TYPE, params['calciumversion'] + FATAG))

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
    my_savefig(fig, savedir, 'Corr_nearfar_deltaori_lab_vs_unl_%s_%s_%s' % (s.split()[0], RF_TYPE, params['calciumversion'] + FATAG))
stats_dori = pd.DataFrame(rows)
stats_dori.to_csv(os.path.join(savedir, 'Corr_nearfar_deltaori_lab_vs_unl_%s_%s.csv' % (RF_TYPE, params['calciumversion'] + FATAG)), index=False)
print('Matched - distant RF per delta ori, lab vs unl source neurons (paired over sessions, uncorrected):')
for _, rw in stats_dori.iterrows():
    print('  %-16s %-14s dori %4.1f: lab %+.4f unl %+.4f, lab-unl %+.4f (n=%d, t: %s)'
          % (rw.stimset, rw.comparison, rw.deltaori, rw.lab, rw.unl, rw.lab_minus_unl, rw.n_ses,
             format_pval(rw.p_ttest) if np.isfinite(rw.p_ttest) else 'nan'))

#%% Label x tuning interaction: is the iso - ortho difference of the matched - distant RF effect different for labeled
# and unlabeled sources (same partners)? Per session (iso - ortho)_lab - (iso - ortho)_unl, paired over sessions
# (as the layer x tuning test of 07a); a significant iso - ortho effect for one group alone does not show a difference.
def label_tuning_interaction(iso_ortho_fun, name, desc):
    """iso_ortho_fun(s, r) -> sessions x groups (iso - ortho of the matched - distant RF effect); figure and table
    of (iso - ortho)_lab - (iso - ortho)_unl per comparison, paired over sessions."""
    introws = []
    fig, axes = plt.subplots(len(STIMSETS), len(COMPS), figsize=panel_figsize(len(COMPS), len(STIMSETS)), squeeze=False)
    for i_s, (s, r) in enumerate(results.items()):
        iso_ortho = iso_ortho_fun(s, r)                                     # sessions x groups
        for ic, (comp, (glab, gunl)) in enumerate(COMPS.items()):
            il, iu  = gnames.index(glab), gnames.index(gunl)
            a, b    = iso_ortho[:, il], iso_ortho[:, iu]
            ok      = np.isfinite(a) & np.isfinite(b)
            n, d, pt, pw = paired_test(a, b)
            p_lab   = stats.wilcoxon(a[np.isfinite(a)]).pvalue if np.isfinite(a).sum() > 2 else np.nan
            p_unl   = stats.wilcoxon(b[np.isfinite(b)]).pvalue if np.isfinite(b).sum() > 2 else np.nan
            introws.append(dict(stimset=s, comparison=comp, n_paired=n, iso_ortho_lab=np.nanmean(a), p_lab_vs_0=p_lab,
                                iso_ortho_unl=np.nanmean(b), p_unl_vs_0=p_unl, interaction=d,
                                sem=np.std(a[ok] - b[ok]) / np.sqrt(ok.sum()) if ok.sum() else np.nan,
                                n_lab_larger=np.sum(a[ok] > b[ok]), p_ttest=pt, p_wilcoxon=pw))
            ax      = axes[i_s, ic]
            ax.plot([0, 1], np.stack([b[ok], a[ok]]), color='grey', lw=0.4, alpha=0.5)
            for ix, (v, clr) in enumerate([(b[ok], CLR_UNL), (a[ok], CLR_LAB)]):
                ax.scatter(np.full(len(v), ix), v, s=5, color=clr, linewidths=0)
                if len(v):
                    ax.errorbar(ix + 0.15, v.mean(), yerr=stats.sem(v) if len(v) > 1 else 0, fmt='o', color='k', ms=2.5)
            ax.axhline(0, color='k', lw=0.5, ls=':')
            ax.set_xticks([0, 1], [gunl, glab], fontsize=5)
            ax.set_xlim([-0.5, 1.5])
            ax.set_title('%s, %s\nlabel x tuning: %s (n=%d)' % (s, comp, format_pval(pw) if np.isfinite(pw) else 'nan', n),
                         fontsize=6)
            ax.set_ylabel('Iso - ortho\n(matched - distant RF)')
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout()
    my_savefig(fig, savedir, 'Corr_%s_label_interaction_%s_%s' % (name, RF_TYPE, params['calciumversion'] + FATAG))
    intstats = pd.DataFrame(introws)
    intstats.to_csv(os.path.join(savedir, 'Corr_%s_label_interaction_%s_%s.csv'
                                 % (name, RF_TYPE, params['calciumversion'] + FATAG)), index=False)
    print('Label x tuning (%s): (iso - ortho)_lab' % desc + ' - (iso - ortho)_unl of the matched - distant RF effect, paired over sessions:')
    for _, rw in intstats.iterrows():
        print('  %-16s %-14s: lab %+.4f (vs 0 %s), unl %+.4f (vs 0 %s), lab - unl %+.4f +- %.4f (%d/%d lab larger, W %s)'
              % (rw.stimset, rw.comparison, rw.iso_ortho_lab, format_pval(rw.p_lab_vs_0), rw.iso_ortho_unl,
                 format_pval(rw.p_unl_vs_0), rw.interaction, rw['sem'], rw.n_lab_larger, rw.n_paired,
                 format_pval(rw.p_wilcoxon) if np.isfinite(rw.p_wilcoxon) else 'nan'))
    return intstats

def iso_ortho_0_90(s, r):
    nr, fr  = matched_distant(r['B']['S'], r['B']['C'])
    return (nr - fr)[:, :, 0] - (nr - fr)[:, :, -1]

intstats = label_tuning_interaction(iso_ortho_0_90, 'iso_ortho', 'delta ori 0 vs 90')


#%% Iso- vs ortho-tuned pairs pooled over neighbouring delta ori classes (iso 0-22.5, ortho 67.5-90 deg, as 06x / 07i):
# more pairs per session and bin than delta ori 0 vs 90 alone. Correlation vs delta RF, iso vs ortho, per source group
# (figure sets as above), and the label x tuning interaction with the pooled classes.
ISO, ORTHO  = [0, 1], [3, 4]                    # delta ori classes (indices into deltaoris)
CLR_IO      = {'iso': clrs_dori[0], 'ortho': clrs_dori[-1]}
pooled      = {}
for s, r in results.items():
    S, C    = r['B']['S'], r['B']['C']          # sessions x groups x delta ori x delta RF
    Sio     = np.stack([S[:, :, ISO].sum(2), S[:, :, ORTHO].sum(2)], axis=2)
    Cio     = np.stack([C[:, :, ISO].sum(2), C[:, :, ORTHO].sum(2)], axis=2)
    pooled[s] = dict(S=Sio, C=Cio, M=to_means(Sio, Cio))   # sessions x groups x (iso, ortho) x delta RF

for fname, groups in FIGSETS.items():
    fig, axes = plt.subplots(len(STIMSETS), len(groups), figsize=panel_figsize(len(groups), len(STIMSETS)),
                             squeeze=False, sharey='row')
    for i_s, (s, r) in enumerate(results.items()):
        M   = pooled[s]['M']
        for ic, g in enumerate(groups):
            ax  = axes[i_s, ic]
            ig  = gnames.index(g)
            for k, io in enumerate(['iso', 'ortho']):
                shaded_error(drf_centers, M[:, ig, k], error='sem', ax=ax, color=CLR_IO[io])
                ax.plot([], [], color=CLR_IO[io], label='%s (n=%d)' % (io, np.sum(np.any(np.isfinite(M[:, ig, k]), 1))))
            ax.axhline(0, color='k', lw=0.5, ls=':')
            ax.set_xlim([0, drf_edges[-1]])
            ax.set_title('%s\n%s' % (s, g))
            ax.set_xlabel('$\\Delta$RF (deg)')
            ax.tick_params(labelleft=True)
            ax.legend(frameon=False, fontsize=5)
        axes[i_s, 0].set_ylabel(corrlabel(r['corr_field']))
    fig.suptitle('Iso (0-22.5$\\degree$) vs ortho (67.5-90$\\degree$) tuned pairs', fontsize=7)
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout()
    my_savefig(fig, savedir, 'Corr_deltaRF_iso_ortho_%s_%s_%s' % (fname, RF_TYPE, params['calciumversion'] + FATAG))

def iso_ortho_pooled(s, r):
    nr, fr  = matched_distant(pooled[s]['S'], pooled[s]['C'])
    return (nr - fr)[:, :, 0] - (nr - fr)[:, :, 1]

intstats_pooled = label_tuning_interaction(iso_ortho_pooled, 'iso_ortho_pooled', 'iso 0-22.5 vs ortho 67.5-90')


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
stab.to_csv(os.path.join(savedir, 'Stability_lab_vs_difference_%s_%s.csv' % (RF_TYPE, params['calciumversion'] + FATAG)), index=False)
with pd.option_context('display.width', 200, 'display.max_rows', 200):
    print(stab.round(4))

# %%
