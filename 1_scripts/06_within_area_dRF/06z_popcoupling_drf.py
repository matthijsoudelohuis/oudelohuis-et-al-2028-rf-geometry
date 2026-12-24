# -*- coding: utf-8 -*-
"""
Gain mode vs local structure: V1-V1 correlations vs delta RF for soloists and choristers (Okun et al. 2015).
Population coupling of a neuron = correlation of its activity with the mean z-scored activity of other V1 neurons of the
session (leave-one-out), on the same kind of data the correlations are computed from:
    GR: trial residuals (respmat minus the mean per direction), so stimulus drive does not enter the coupling;
    SP: traces binned in params['trace_corr_binwidth'] s (as 01b's trace_corr).
Soloists: coupling below the 25th percentile, choristers: above the 75th, percentiles over the V1 neurons that enter the
delta RF analysis (RF fit r2 > params['r2_thr'] on params['rf_type']). Pair groups: soloist-soloist and
chorister-chorister (both neurons in the group); all pairs as reference.
Correlations at k = 0 and with the first FA mode per area removed (k = 1). The grouping is always from k = 0 data: the
coupling is the neuron's loading on the shared mode.
(1) all pairs (RF filter only); (2) iso- (delta ori 0-22.5) vs orthotuned (67.5-90) pairs, both neurons tuned (gOSI above
the (100 - params['tuned_thr'])th percentile of the session's V1 neurons); SP only for sessions with GR tuning.
Per session, mean correlation per delta RF bin; curves mean +- SEM over sessions. The baseline-subtracted curves subtract
each session's distant-RF level (params['deltarf_surround']) per group.

Coupling variants (controls for the two caveats of the first version):
    full        coupling on all data, against all other V1 neurons; correlations from 01b (noise_corr / trace_corr, _FA).
    distantref  coupling against only the V1 neurons whose RF is > DISTREF deg away (RF filter passed), so a neuron's local
                partners (the matched-RF correlations under study) do not enter its coupling; 01b correlations.
    heldout     coupling on one half of the data, correlations (k0 and k1, FA per area on that half) on the other half,
                both folds, binned sums added. GR: alternate trials within each direction; SP: alternate blocks of
                SP_BLOCK s. No sample enters both the grouping and the correlations.
    quality     coupling (full) residualized on signal quality within the session (ranks of event_rate, noise_level,
                skew, meanF and the RF fit r2, linear regression of the coupling rank), quartiles of the residual: are
                choristers different only because they have a better signal (less noise dilution of every correlation)?
Choristers are by construction more correlated with everyone (the gain mode); the question is whether the delta RF
dependence (local structure) differs as well, and whether that survives these controls.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from scipy.stats import wilcoxon, rankdata

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
from rfgeometry.utils.corrsign_lib import binned_traces, standardize_rows, noise_matrix, trace_matrix, corr_from_Z
from rfgeometry.utils.plot_lib import *  # shared colors, styling, panel_figsize, my_savefig, format_pval, shaded_error

savedir     = pipeline_dir('06z_popcoupling_drf', 'out')

# stimulus set -> (protocol, correlation at k = 0, correlation at k = 1)
STIMSETS    = {'Grating Stimuli': ('GR', params['corr_type'], params['corr_type'] + '_FA'),
               'Spontaneous': ('SP', params['corr_type_SP'], params['corr_type_SP'] + '_FA')}
CORRLABELS  = {'noise_corr': 'Noise correlation', 'trace_corr': 'Trace correlation'}
KS          = ['k0', 'k1']
AREA        = 'V1'
QLO, QHI    = 25, 75                                # percentiles of population coupling: soloists < QLO, choristers > QHI
VARIANTS    = ['full', 'distantref', 'heldout', 'quality']
VARLABELS   = {'full': 'Coupling: all data', 'distantref': 'Coupling vs distant-RF neurons',
               'heldout': 'Coupling and correlations on separate halves', 'quality': 'Coupling | signal quality'}
DISTREF     = 30                                    # deg, distantref: reference neurons with delta RF > DISTREF
SP_BLOCK    = 60                                    # s, heldout SP: alternate blocks of this length
QUALITY     = ['event_rate', 'noise_level', 'skew', 'meanF', 'rf_r2_' + params['rf_type']]
GROUPS      = ['All', 'Soloists', 'Choristers']
clrs_group  = {'All': 'grey', 'Soloists': sns.color_palette('colorblind')[0], 'Choristers': sns.color_palette('colorblind')[1]}
DORICLASSES = {'all': None, 'iso': (0, 22.5), 'ortho': (67.5, 90)}     # deg, bounds inclusive
ls_dori     = {'iso': '-', 'ortho': '--'}
drf_edges   = np.arange(0, 50 + 1e-9, 5)            # deg
drf_centers = drf_edges[:-1] + np.diff(drf_edges) / 2
tag         = '%s_%s_%s' % (AREA, params['rf_type'], params['calciumversion'])
vtag        = lambda v: tag if v == 'full' else '%s_%s' % (tag, v)

#%% Population coupling
def rowcorr(Z, ref):
    """Correlation of each row of Z (standardized) with the same row of ref (any scale)."""
    return np.nanmean(Z * standardize_rows(ref), axis=1)

def pop_coupling(X, W=None):
    """X: neurons x samples (one area). Correlation of each row with the mean of the other z-scored rows. W (neurons x
    neurons, bool): reference neurons per neuron (default all others)."""
    Z       = standardize_rows(np.asarray(X, dtype=float))
    valid   = np.isfinite(Z).all(axis=1)
    Zf      = np.where(valid[:, None], Z, 0.0)
    if W is None:
        ref = (Zf.sum(axis=0)[None, :] - Zf) / (valid.sum() - valid[:, None])
    else:
        W   = W & valid[None, :] & ~np.eye(len(Z), dtype=bool)
        with np.errstate(invalid='ignore', divide='ignore'):
            ref = (W.astype(float) @ Zf) / W.sum(axis=1, keepdims=True)
    pc      = rowcorr(Zf, ref)
    pc[~valid] = np.nan
    return pc

def coupling_given_quality(pc, cd, sel):
    """Rank of the coupling minus its linear prediction from the ranks of the signal-quality measures (neurons in sel)."""
    cols    = [c for c in QUALITY if c in cd and np.isfinite(cd[c].to_numpy(dtype=float)[sel]).sum() > 10]
    X       = cd[cols].to_numpy(dtype=float)
    ok      = sel & np.isfinite(pc) & np.all(np.isfinite(X), axis=1)
    R       = np.column_stack([rankdata(X[ok, i]) for i in range(len(cols))] + [np.ones(ok.sum())])
    y       = rankdata(pc[ok])
    beta    = np.linalg.lstsq(R, y, rcond=None)[0]
    out     = np.full(len(pc), np.nan)
    out[ok] = y - R @ beta
    return out

def residuals_GR(ses):
    """Neurons x trials residuals per direction."""
    R       = ses.respmat.astype(float).copy()
    cond    = ses.trialdata['Orientation'].to_numpy()
    for c in np.unique(cond):
        R[:, cond == c] -= R[:, cond == c].mean(axis=1, keepdims=True)
    return R

def half_masks(ses, protocol, nsamples):
    """Two complementary boolean masks over trials (GR: alternate trials within each direction) or bins (SP: alternate
    blocks of SP_BLOCK s)."""
    if protocol == 'GR':
        cond    = ses.trialdata['Orientation'].to_numpy()
        A       = np.zeros(len(cond), bool)
        for c in np.unique(cond):
            idx = np.where(cond == c)[0]
            A[idx[::2]] = True
    else:
        nb      = max(int(round(SP_BLOCK / params['trace_corr_binwidth'])), 1)
        A       = (np.arange(nsamples) // nb) % 2 == 0
    return [A, ~A]

#%% Per session: binned sums for one grouping and one set of correlation matrices (over neurons idx)
def bin_pairs(ses, idx, corrs, groups, tuned, has_dori):
    """corrs: list (k) of len(idx) x len(idx) matrices; groups: dict group -> boolean over idx."""
    n       = len(idx)
    i, j    = np.triu_indices(n, k=1)
    sub     = lambda M: M[np.ix_(idx, idx)][i, j]
    drf     = sub(ses.distmat_rf)
    dori    = sub(ses.delta_pref)
    pairok  = (sub(ses.distmat_xyz) >= params['min_dist']) & np.isfinite(drf) & (drf < drf_edges[-1])
    ib      = np.digitize(drf, drf_edges) - 1
    nb      = len(drf_edges) - 1
    tu      = tuned[idx]
    S       = np.full((len(KS), len(DORICLASSES), len(GROUPS), nb), np.nan)
    C       = np.zeros_like(S)
    for ik, Cm in enumerate(corrs):
        corr = Cm[i, j]
        for idc, (dc, lohi) in enumerate(DORICLASSES.items()):
            if lohi is not None and not has_dori:
                continue
            dsel = np.ones_like(pairok) if lohi is None else (tu[i] & tu[j] & (dori >= lohi[0]) & (dori <= lohi[1]))
            for ig, g in enumerate(GROUPS):
                sel = pairok & dsel & groups[g][i] & groups[g][j] & np.isfinite(corr)
                S[ik, idc, ig] = np.bincount(ib[sel], weights=corr[sel], minlength=nb)
                C[ik, idc, ig] = np.bincount(ib[sel], minlength=nb)
    return S, C

def quartile_groups(x):
    ok      = np.isfinite(x)
    lo, hi  = np.nanpercentile(x, [QLO, QHI])
    return {'All': np.ones(len(x), bool), 'Soloists': ok & (x < lo), 'Choristers': ok & (x > hi)}

def bin_session(ses, protocol, corr_fields):
    cd      = ses.celldata
    area    = cd['roi_name'].to_numpy()
    v1      = np.where(area == AREA)[0]
    rfok    = (cd['rf_r2_' + params['rf_type']] > params['r2_thr']).to_numpy()
    gosi    = cd['gOSI'].to_numpy(dtype=float)
    thr     = np.nanpercentile(gosi[v1], 100 - params['tuned_thr']) if params['tuned_thr'] > 1 else -np.inf
    tuned   = gosi > thr
    has_dori = protocol == 'GR' or ses.sessiondata['tuning_protocol'][0] == 'GR'
    selv    = rfok[v1]                              # V1 neurons that enter the delta RF analysis (mask over v1)
    idx     = v1[selv]
    out     = {}
    qual    = []

    # activity on which coupling is computed (V1 neurons x samples)
    if protocol == 'GR':
        act = residuals_GR(ses)[v1]
    else:
        Bfull, _ = binned_traces(ses.calciumdata, ses.sessiondata['fs'][0])
        act = Bfull[v1]

    corr01b = [getattr(ses, f)[np.ix_(idx, idx)] for f in corr_fields]
    pc_full = pop_coupling(act)
    W       = (ses.distmat_rf[np.ix_(v1, v1)] > DISTREF) & selv[None, :]
    pc_dist = pop_coupling(act, W=W)
    pc_qual = coupling_given_quality(pc_full, cd.iloc[v1].reset_index(drop=True), selv)
    for v, pc in [('full', pc_full), ('distantref', pc_dist), ('quality', pc_qual)]:
        g   = quartile_groups(pc[selv])
        out[v] = bin_pairs(ses, idx, corr01b, g, tuned, has_dori)
        for c in QUALITY + ['pop_coupling']:
            if c != 'pop_coupling' and c not in cd:
                continue
            vals = pc_full[selv] if c == 'pop_coupling' else cd[c].to_numpy(dtype=float)[idx]
            qual.append(dict(session_id=ses.session_id, variant=v, measure=c,
                             soloists=np.nanmedian(vals[g['Soloists']]), choristers=np.nanmedian(vals[g['Choristers']])))
    del corr01b

    # held out: coupling on one half, correlations (k0, k1) on the other half, both folds
    halves  = half_masks(ses, protocol, act.shape[1])
    S_h, C_h = 0, 0
    for a, b in [(0, 1), (1, 0)]:
        g   = quartile_groups(pop_coupling(act[:, halves[a]])[selv])
        corrs = []
        for k in [0, 1]:
            if protocol == 'GR':
                Z, _ = noise_matrix(ses.respmat[v1][:, halves[b]], ses.trialdata['Orientation'].to_numpy()[halves[b]],
                                    k_fa=k)
            else:
                Z = trace_matrix(Bfull[v1][:, halves[b]], k_fa=k)
            corrs.append(corr_from_Z(Z[selv]))
        Ss, Cs  = bin_pairs(ses, idx, corrs, g, tuned, has_dori)
        S_h     = S_h + np.nan_to_num(Ss)
        C_h     = C_h + Cs
    S_h[C_h == 0] = np.nan
    out['heldout'] = (S_h, C_h)
    return out, pc_full[selv], qual

results     = {}
qualrows    = []
for s, (protocol, f0, f1) in STIMSETS.items():
    sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
    acc     = {v: ([], []) for v in VARIANTS}
    ids, pcs = [], []
    for ses in tqdm(sessions, desc='Binning %s' % s):
        if (ses.celldata['roi_name'] == AREA).sum() < 10:
            continue
        load_pairwise([ses], protocol=protocol, corr_fields=[f0, f1], sign=False,
                      pair_fields=['delta_pref', 'distmat_xyz', 'distmat_rf_' + params['rf_type']])
        out, pc, qual = bin_session(ses, protocol, [f0, f1])
        for f in [f0, f1, 'delta_pref', 'delta_pref_ori', 'delta_pref_dir', 'distmat_xyz',
                  'distmat_rf_' + params['rf_type'], 'distmat_rf']:
            if hasattr(ses, f):
                delattr(ses, f)     # free memory
        for v in VARIANTS:
            acc[v][0].append(out[v][0]), acc[v][1].append(out[v][1])
        ids.append(ses.session_id), pcs.append(pc)
        qualrows += [dict(stimset=s, **q) for q in qual]
    results[s] = {}
    for v in VARIANTS:
        S, C = np.array(acc[v][0]), np.array(acc[v][1])
        with np.errstate(invalid='ignore', divide='ignore'):
            M = np.where(C >= params['min_counts'], S / C, np.nan)  # sessions x k x dori class x group x delta RF bins
        results[s][v] = dict(S=S, C=C, M=M, session_id=ids, pc=pcs, corr_field=f0)
    del sessions

for s, rv in results.items():
    r = rv['full']
    print('%s: %d sessions; V1 neurons per session (median) %d; population coupling median %.3f (IQR %.3f-%.3f)'
          % (s, len(r['session_id']), np.median([len(p) for p in r['pc']]),
             np.median(np.concatenate(r['pc'])), *np.percentile(np.concatenate(r['pc']), [25, 75])))
    for v in VARIANTS:
        for idc, dc in enumerate(DORICLASSES):
            print('   %-10s %-5s pairs per session (median): %s' % (v, dc, ', '.join('%s %d' % (g, n) for g, n in
                  zip(GROUPS, np.median(rv[v]['C'][:, 0, idc].sum(-1), axis=0)))))

#%% Signal quality of soloists and choristers per coupling variant (median per session, then mean over sessions)
qualdf  = pd.DataFrame(qualrows)
qualdf['chor_minus_solo'] = qualdf['choristers'] - qualdf['soloists']
qsum    = qualdf.groupby(['stimset', 'variant', 'measure']).agg(
            soloists=('soloists', 'mean'), choristers=('choristers', 'mean'), diff=('chor_minus_solo', 'mean'),
            p=('chor_minus_solo', lambda d: wilcoxon(d.dropna())[1] if d.notna().sum() > 1 else np.nan),
            n_ses=('chor_minus_solo', lambda d: d.notna().sum())).reset_index()
qsum.to_csv(os.path.join(savedir, 'Quality_soloists_choristers_%s.csv' % tag), index=False)
print('Signal quality, median per session (mean over sessions), choristers vs soloists (Wilcoxon):')
for _, rw in qsum.iterrows():
    print('  %-16s %-10s %-14s soloists %8.4f choristers %8.4f (%s)' % (rw.stimset, rw.variant, rw.measure,
          rw.soloists, rw.choristers, format_pval(rw.p)))

#%% Matched and distant RF level per session (from the binned sums)
in_band = lambda lohi: (drf_centers >= lohi[0]) & (drf_centers <= lohi[1])   # bounds inclusive (params)
def band_mean(r, lohi):
    b = in_band(lohi)
    with np.errstate(invalid='ignore', divide='ignore'):
        m = np.nansum(r['S'][..., b], -1) / r['C'][..., b].sum(-1)
    m[r['C'][..., b].sum(-1) < params['min_counts']] = np.nan
    return m                                                      # sessions x k x dori class x group

for rv in results.values():
    for r in rv.values():
        r['near'] = band_mean(r, params['deltarf_center'])
        r['far']  = band_mean(r, params['deltarf_surround'])

#%% Distribution of population coupling (V1, per stimulus set)
fig, axes = plt.subplots(1, len(STIMSETS), figsize=panel_figsize(len(STIMSETS), 1))
for i_s, (s, rv) in enumerate(results.items()):
    r  = rv['full']
    ax = axes[i_s]
    for pc in r['pc']:
        ax.hist(pc, bins=np.linspace(-0.1, 0.6, 36), histtype='step', density=True, color='grey', alpha=0.4, lw=0.5)
    ax.hist(np.concatenate(r['pc']), bins=np.linspace(-0.1, 0.6, 36), histtype='step', density=True, color='k', lw=1)
    ax.set_xlabel('Population coupling')
    ax.set_ylabel('Density')
    ax.set_title('%s, %s (n=%d)' % (s, AREA, len(r['session_id'])))
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'PopCoupling_distribution_%s' % tag)

#%% Figures 1-2 per variant: correlation vs delta RF, soloists vs choristers (all pairs; iso vs ortho)
# Rows: k0, k1. Columns per stimulus set: raw, and minus the session's distant-RF level of the group.
def plot_curves(v, groups_dc, figname):
    fig, axes = plt.subplots(len(KS), 2 * len(STIMSETS), figsize=panel_figsize(2 * len(STIMSETS), len(KS)))
    for i_s, (s, rv) in enumerate(results.items()):
        r = rv[v]
        for ik, k in enumerate(KS):
            for isub, sub in enumerate([False, True]):
                ax = axes[ik, 2 * i_s + isub]
                for g, dc in groups_dc:
                    idc, ig = list(DORICLASSES).index(dc), GROUPS.index(g)
                    y = r['M'][:, ik, idc, ig]
                    if sub:
                        y = y - r['far'][:, ik, idc, ig][:, None]
                    if np.all(np.isnan(y)):
                        continue
                    shaded_error(drf_centers, y, error='sem', ax=ax, color=clrs_group[g], linestyle=ls_dori.get(dc, '-'),
                                 label=g if dc == 'all' else '%s %s' % (g, dc))
                ax.axhline(0, color='k', lw=0.5, ls=':')
                ax.set_xlim([0, drf_edges[-1]])
                ax.set_xlabel('$\\Delta$RF (deg)')
                lab = CORRLABELS[r['corr_field']] + (' (k = 1)' if k == 'k1' else '')
                ax.set_ylabel(lab + ('\nminus distant-RF level' if sub else ''))
                ax.set_title('%s, %s-%s (n=%d)' % (s, AREA, AREA, len(r['session_id'])))
    axes[0, -1].legend(frameon=False, fontsize=5, loc='upper left', bbox_to_anchor=(1, 1))
    fig.suptitle(VARLABELS[v], fontsize=7)
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout()
    my_savefig(fig, savedir, figname)

for v in VARIANTS:
    plot_curves(v, [(g, 'all') for g in GROUPS], 'Corr_deltaRF_soloists_choristers_%s' % vtag(v))
    plot_curves(v, [(g, dc) for g in ['Soloists', 'Choristers'] for dc in ['iso', 'ortho']],
                'Corr_deltaRF_soloists_choristers_iso_ortho_%s' % vtag(v))

#%% Statistics: matched, distant, matched - distant per group; choristers vs soloists paired over sessions
rows = []
for s, rv in results.items():
    for v, r in rv.items():
        for ik, k in enumerate(KS):
            for idc, dc in enumerate(DORICLASSES):
                amp = r['near'][:, ik, idc] - r['far'][:, ik, idc]                     # sessions x groups
                for ig, g in enumerate(GROUPS):
                    x   = amp[:, ig]
                    ok  = np.isfinite(x)
                    rows.append(dict(stimset=s, variant=v, k=k, dori=dc, group=g, n_ses=ok.sum(),
                                     matched=np.nanmean(r['near'][:, ik, idc, ig]),
                                     distant=np.nanmean(r['far'][:, ik, idc, ig]),
                                     matched_minus_distant=np.nanmean(x), sem=np.nanstd(x) / np.sqrt(max(ok.sum(), 1)),
                                     p_vs_0=wilcoxon(x[ok])[1] if ok.sum() > 1 else np.nan))
                for measure, X in [('distant', r['far'][:, ik, idc]), ('matched - distant', amp)]:
                    d   = X[:, GROUPS.index('Choristers')] - X[:, GROUPS.index('Soloists')]
                    ok  = np.isfinite(d)
                    rows.append(dict(stimset=s, variant=v, k=k, dori=dc, group='Choristers - Soloists (%s)' % measure,
                                     n_ses=ok.sum(), distant=np.nanmean(d) if measure == 'distant' else np.nan,
                                     matched_minus_distant=np.nanmean(d) if measure != 'distant' else np.nan,
                                     sem=np.nanstd(d) / np.sqrt(max(ok.sum(), 1)),
                                     p_vs_0=wilcoxon(d[ok])[1] if ok.sum() > 1 else np.nan))
stats = pd.DataFrame(rows)
stats.to_csv(os.path.join(savedir, 'Corr_nearfar_soloists_choristers_%s.csv' % tag), index=False)
print('Matched (%g-%g deg) - distant (%g-%g deg) RF, %s-%s, mean +- SEM over sessions (Wilcoxon):'
      % (*params['deltarf_center'], *params['deltarf_surround'], AREA, AREA))
for _, rw in stats.iterrows():
    if rw.group.startswith('Choristers -'):
        val = rw.distant if rw.group.endswith('(distant)') else rw.matched_minus_distant
        print('  %-16s %-10s %s %-5s %-40s %+.4f +- %.4f (n=%d, %s)' % (rw.stimset, rw.variant, rw.k, rw.dori, rw.group,
              val, rw['sem'], rw.n_ses, format_pval(rw.p_vs_0)))
    else:
        print('  %-16s %-10s %s %-5s %-40s matched %.4f distant %.4f, m-d %+.4f +- %.4f (n=%d, %s)'
              % (rw.stimset, rw.variant, rw.k, rw.dori, rw.group, rw.matched, rw.distant, rw.matched_minus_distant,
                 rw['sem'], rw.n_ses, format_pval(rw.p_vs_0)))

#%% Figure 3 per variant: matched - distant per group (bars: mean +- SEM over sessions, lines: sessions)
cols = [('Soloists', 'all'), ('Choristers', 'all'), ('Soloists', 'iso'), ('Soloists', 'ortho'),
        ('Choristers', 'iso'), ('Choristers', 'ortho')]
def ampmat(r, ik):
    return np.stack([r['near'][:, ik, list(DORICLASSES).index(dc), GROUPS.index(g)]
                     - r['far'][:, ik, list(DORICLASSES).index(dc), GROUPS.index(g)] for g, dc in cols], axis=1)

for v in VARIANTS:
    fig, axes = plt.subplots(len(KS), len(STIMSETS), figsize=panel_figsize(len(STIMSETS), len(KS)))
    for i_s, (s, rv) in enumerate(results.items()):
        r = rv[v]
        for ik, k in enumerate(KS):
            ax  = axes[ik, i_s]
            Y   = ampmat(r, ik)
            for x, (g, dc) in enumerate(cols):
                ax.bar(x, np.nanmean(Y[:, x]), yerr=np.nanstd(Y[:, x]) / np.sqrt(np.isfinite(Y[:, x]).sum()),
                       color=clrs_group[g], alpha=1 if dc != 'ortho' else 0.5, width=0.7, error_kw=dict(lw=0.6))
            for pair in [(0, 1), (2, 4), (3, 5)]:                     # sessions, soloists -> choristers
                ax.plot(pair, Y[:, list(pair)].T, color='k', alpha=0.2, lw=0.3)
            for (a, b), yy in zip([(0, 1), (2, 4), (3, 5)], [0.98, 0.90, 0.82]):     # choristers vs soloists
                d = Y[:, b] - Y[:, a]
                ok = np.isfinite(d)
                if ok.sum() > 1:
                    ax.text(0.02, yy, '%s: C vs S %s (n=%d)' % (cols[a][1], format_pval(wilcoxon(d[ok])[1]), ok.sum()),
                            transform=ax.transAxes, fontsize=5, va='top')
            ax.axhline(0, color='k', lw=0.5, ls=':')
            ax.set_xticks(range(len(cols)))
            ax.set_xticklabels(['%s%s' % (g[0], '' if dc == 'all' else '\n' + dc) for g, dc in cols])
            ax.set_ylabel('Matched - distant RF\n%s%s' % (CORRLABELS[r['corr_field']], ' (k = 1)' if k == 'k1' else ''))
            ax.set_title('%s, %s-%s' % (s, AREA, AREA))
    fig.suptitle(VARLABELS[v], fontsize=7)
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout()
    my_savefig(fig, savedir, 'Corr_nearfar_soloists_choristers_%s' % vtag(v))

#%% Figure 4: the controls side by side. Choristers - soloists per variant (mean +- SEM over sessions):
# distant-RF level (the gain mode) and matched - distant (the local structure), all pairs, k0 and k1.
fig, axes = plt.subplots(2, len(STIMSETS), figsize=panel_figsize(len(STIMSETS), 2))
clrs_k = {'k0': 'k', 'k1': sns.color_palette('colorblind')[2]}
for i_s, (s, rv) in enumerate(results.items()):
    for im, (measure, label) in enumerate([('distant', 'Distant-RF level'), ('matched - distant', 'Matched - distant RF')]):
        ax = axes[im, i_s]
        for ik, k in enumerate(KS):
            for iv, v in enumerate(VARIANTS):
                rw  = stats[(stats.stimset == s) & (stats.variant == v) & (stats.k == k) & (stats.dori == 'all')
                            & (stats.group == 'Choristers - Soloists (%s)' % measure)].iloc[0]
                val = rw.distant if measure == 'distant' else rw.matched_minus_distant
                x   = iv + (ik - 0.5) * 0.3
                ax.errorbar(x, val, yerr=rw['sem'], fmt='o', ms=3, color=clrs_k[k], lw=0.8,
                            label=k if iv == 0 else None)
                ax.text(x, val + rw['sem'], '*' if rw.p_vs_0 < 0.05 else '', ha='center', va='bottom', fontsize=6)
        ax.axhline(0, color='k', lw=0.5, ls=':')
        ax.set_xticks(range(len(VARIANTS)))
        ax.set_xticklabels(VARIANTS, rotation=30, ha='right')
        ax.set_ylabel('Choristers - soloists\n%s' % label)
        ax.set_title(s)
axes[0, -1].legend(frameon=False, fontsize=5)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Controls_choristers_minus_soloists_%s' % tag)

# %%
