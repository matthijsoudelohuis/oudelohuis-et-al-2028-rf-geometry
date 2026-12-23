# -*- coding: utf-8 -*-
"""
Within-area correlations vs delta RF, conditioned on the difference in preferred orientation (delta ori) of the pair.
Grating stimuli: noise correlations of the GR sessions (per direction, then averaged; 01b). Spontaneous: trace
correlations of the SP sessions (01b). V1-V1 and PM-PM pairs separately.
Delta ori is 0-90 deg (direction ignored) and takes the values 0, 22.5, 45, 67.5, 90 with GR tuning (16 directions).
GN sessions, and SP sessions whose tuning comes from a GN session, are left out: GN has 3 orientations only, so
delta ori is 0 or 60 deg.
Neuron filters: RF fit r2 > params['r2_thr'] on params['rf_type'], tuned (gOSI above its (100 - params['tuned_thr'])th
percentile within the session, params['tuned_thr']); pairs closer than params['min_dist'] are excluded.
Per session, mean correlation per delta RF bin and delta ori; curves are mean +- SEM over sessions.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from scipy.stats import wilcoxon

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
from rfgeometry.utils.plot_lib import *  # shared colors, styling, panel_figsize, my_savefig, format_pval

savedir     = pipeline_dir('06b_NC_deltaRF_deltaori', 'out')

# stimulus set -> (protocol, correlation)
STIMSETS    = {'Grating Stimuli': ('GR', params['corr_type']), 'Spontaneous': ('SP', params['corr_type_SP'])}
CORRLABELS  = {'noise_corr': 'Noise correlation', 'trace_corr': 'Trace correlation'}
areas       = ['V1', 'PM']
deltaoris   = np.arange(0, 90 + 1e-9, 22.5)     # deg
clrs_dori   = sns.color_palette('viridis', len(deltaoris))
drf_edges   = np.arange(0, 50 + 1e-9, 5)        # deg
drf_centers = drf_edges[:-1] + np.diff(drf_edges) / 2

#%% Per session: sum and count of the correlations per area x delta ori x delta RF bin
def bin_session(ses, corr_field):
    cd      = ses.celldata
    N       = len(cd)
    i, j    = np.triu_indices(N, k=1)
    gosi    = cd['gOSI'].to_numpy(dtype=float)
    tuned   = gosi > np.nanpercentile(gosi, 100 - params['tuned_thr']) if params['tuned_thr'] > 1 else np.ones(N, bool)
    rfok    = (cd['rf_r2_' + params['rf_type']] > params['r2_thr']).to_numpy()
    keep    = tuned & rfok
    area    = cd['roi_name'].to_numpy()
    corr    = getattr(ses, corr_field)[i, j]
    drf     = ses.distmat_rf[i, j]
    dori    = ses.delta_pref[i, j]
    dist    = ses.distmat_xyz[i, j]
    S       = np.zeros((len(areas), len(deltaoris), len(drf_edges) - 1))
    C       = np.zeros_like(S)
    for ia, a in enumerate(areas):
        sel = keep[i] & keep[j] & (area[i] == a) & (area[j] == a) & (dist >= params['min_dist']) & np.isfinite(corr) \
              & np.isfinite(drf) & np.isfinite(dori) & (drf < drf_edges[-1])
        io  = np.round(dori[sel] / 22.5).astype(int)
        ib  = np.digitize(drf[sel], drf_edges) - 1
        key = io * (len(drf_edges) - 1) + ib
        S[ia] = np.bincount(key, weights=corr[sel], minlength=S[ia].size).reshape(S[ia].shape)
        C[ia] = np.bincount(key, minlength=C[ia].size).reshape(C[ia].shape)
    return S, C, keep.sum(), N

results = {}
for s, (protocol, corr_field) in STIMSETS.items():
    sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
    if protocol == 'SP':        # keep SP sessions with GR tuning only (GN tuning: delta ori 0 or 60 only)
        sessions = [ses for ses in sessions if ses.sessiondata['tuning_protocol'][0] == 'GR']
    S, C, ids, nkeep = [], [], [], []
    for ses in tqdm(sessions, desc='Binning %s' % s):
        load_pairwise([ses], protocol=protocol, corr_fields=[corr_field],
                      pair_fields=['delta_pref', 'distmat_xyz', 'distmat_rf_' + params['rf_type']])
        Ss, Cs, nk, N = bin_session(ses, corr_field)
        for f in [corr_field, 'delta_pref', 'distmat_xyz', 'distmat_rf_' + params['rf_type'], 'distmat_rf']:
            delattr(ses, f)     # free memory
        S.append(Ss), C.append(Cs), ids.append(ses.session_id), nkeep.append((nk, N))
    S, C = np.array(S), np.array(C)
    with np.errstate(invalid='ignore', divide='ignore'):
        M = np.where(C >= params['min_counts'], S / C, np.nan)            # sessions x areas x delta ori x delta RF bins
    results[s] = dict(S=S, C=C, M=M, session_id=ids, nkeep=np.array(nkeep), corr_field=corr_field)
    del sessions

for s, r in results.items():
    print('%s: %d sessions, %d-%d%% of neurons pass the RF + tuning filter, pairs per session (median) per delta ori:'
          % (s, len(r['session_id']), 100 * np.min(r['nkeep'][:, 0] / r['nkeep'][:, 1]),
             100 * np.max(r['nkeep'][:, 0] / r['nkeep'][:, 1])))
    for ia, a in enumerate(areas):
        print('   %s: %s' % (a, ', '.join('%g deg %d' % (d, n) for d, n in
                                         zip(deltaoris, np.median(r['C'][:, ia].sum(-1), axis=0)))))

#%% Figure: correlation vs delta RF per delta ori (rows: stimulus sets, columns: areas)
fig, axes = plt.subplots(len(STIMSETS), len(areas), figsize=panel_figsize(len(areas), len(STIMSETS)))
for i_s, (s, r) in enumerate(results.items()):
    for ia, a in enumerate(areas):
        ax = axes[i_s, ia]
        for io, d in enumerate(deltaoris):
            shaded_error(drf_centers, r['M'][:, ia, io], error='sem', ax=ax, color=clrs_dori[io])
            ax.plot([], [], color=clrs_dori[io], label='%g$\\degree$' % d)
        ax.axhline(0, color='k', lw=0.5, ls=':')
        ax.set_xlim([0, drf_edges[-1]])
        ax.set_title('%s, %s (n=%d)' % (s, a, len(r['session_id'])))
        ax.set_xlabel('$\\Delta$RF (deg)')
        ax.set_ylabel(CORRLABELS[r['corr_field']])
    axes[i_s, -1].legend(title='$\\Delta$ori', frameon=False, fontsize=5, title_fontsize=5, loc='upper left', bbox_to_anchor=(1, 1))
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Corr_deltaRF_deltaori_V1_PM_%s_%s' % (params['rf_type'], params['calciumversion']))

#%% Mean correlation per delta ori (all delta RF < drf_edges[-1]), iso- (delta ori 0) vs orthotuned (90) pairs
# Per session: pooled mean over all pairs of a delta ori (sum / count over the delta RF bins). Control: the mean of the
# delta RF bin means over the bins defined for both iso and ortho in that session (same delta RF weighting, so a
# difference in delta RF sampling between delta oris cannot cause the effect). Paired Wilcoxon over sessions.
fig, axes = plt.subplots(1, len(STIMSETS), figsize=panel_figsize(len(STIMSETS), 1))
dorirows = []
for i_s, (s, r) in enumerate(results.items()):
    with np.errstate(invalid='ignore', divide='ignore'):
        P = np.where(r['C'].sum(-1) >= params['min_counts'], r['S'].sum(-1) / r['C'].sum(-1), np.nan)  # ses x areas x dori
    ax  = axes[i_s]
    for ia, a in enumerate(areas):
        clr = get_clr_area_pairs(['V1-V1', 'PM-PM'])[ia]
        shaded_error(deltaoris, P[:, ia], error='sem', ax=ax, color=clr)
        ax.plot([], [], color=clr, label=a)
        iso, ortho = P[:, ia, 0], P[:, ia, -1]
        ok  = np.isfinite(iso) & np.isfinite(ortho)
        p   = wilcoxon(iso[ok], ortho[ok])[1] if ok.sum() > 1 else np.nan
        Mi, Mo  = r['M'][:, ia, 0], r['M'][:, ia, -1]                       # sessions x delta RF bins
        both    = np.isfinite(Mi) & np.isfinite(Mo)
        with np.errstate(invalid='ignore'):
            iso_m   = np.nanmean(np.where(both, Mi, np.nan), axis=1)
            ortho_m = np.nanmean(np.where(both, Mo, np.nan), axis=1)
        okm = np.isfinite(iso_m) & np.isfinite(ortho_m)
        pm  = wilcoxon(iso_m[okm], ortho_m[okm])[1] if okm.sum() > 1 else np.nan
        dorirows.append(dict(stimset=s, area=a, n_paired=ok.sum(), iso=np.mean(iso[ok]), ortho=np.mean(ortho[ok]),
                             iso_minus_ortho=np.mean(iso[ok] - ortho[ok]),
                             iso_minus_ortho_sem=np.std(iso[ok] - ortho[ok]) / np.sqrt(ok.sum()), p_iso_vs_ortho=p,
                             n_paired_drfmatched=okm.sum(), iso_minus_ortho_drfmatched=np.mean(iso_m[okm] - ortho_m[okm]),
                             p_iso_vs_ortho_drfmatched=pm))
        ax.text(0.98, 0.98 - 0.08 * ia, '%s iso vs ortho: %s (n=%d)' % (a, format_pval(p), ok.sum()), color=clr,
                transform=ax.transAxes, ha='right', va='top', fontsize=5)
    ax.set_xticks(deltaoris)
    ax.set_xlabel('$\\Delta$ori (deg)')
    ax.set_ylabel('%s\n($\\Delta$RF < %g deg)' % (CORRLABELS[r['corr_field']], drf_edges[-1]))
    ax.set_title(s)
    ax.legend(frameon=False, fontsize=5, loc='lower left')
    ylo, yhi = ax.get_ylim()
    ax.set_ylim(ylo, yhi + 0.3 * (yhi - ylo))         # headroom for the iso vs ortho statistics
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Corr_deltaori_iso_vs_ortho_V1_PM_%s_%s' % (params['rf_type'], params['calciumversion']))

doristats = pd.DataFrame(dorirows)
doristats.to_csv(os.path.join(savedir, 'Corr_deltaori_iso_vs_ortho_V1_PM_%s_%s.csv'
                              % (params['rf_type'], params['calciumversion'])), index=False)
print('Mean correlation of iso- (delta ori 0) vs orthotuned (90) pairs, delta RF < %g deg, mean over sessions '
      '(paired Wilcoxon; drf-matched: mean of delta RF bin means over bins defined for both):' % drf_edges[-1])
for _, rw in doristats.iterrows():
    print('  %-16s %s: iso %.4f, ortho %.4f, iso-ortho %.4f +- %.4f (n=%d, %s) | drf-matched iso-ortho %.4f (n=%d, %s)'
          % (rw.stimset, rw.area, rw.iso, rw.ortho, rw.iso_minus_ortho, rw.iso_minus_ortho_sem, rw.n_paired, format_pval(rw.p_iso_vs_ortho),
             rw.iso_minus_ortho_drfmatched, rw.n_paired_drfmatched, format_pval(rw.p_iso_vs_ortho_drfmatched)))

#%% Matched RF - distant RF (delta RF effect) per delta ori, mean +- SEM over sessions
def nearfar(r):
    """Sessions x areas x delta ori: mean correlation of matched-RF and distant-RF pairs, from the binned sums."""
    sel     = lambda lohi: (drf_centers >= lohi[0]) & (drf_centers <= lohi[1])   # bounds inclusive (params)
    with np.errstate(invalid='ignore', divide='ignore'):
        nr  = r['S'][..., sel(params['deltarf_center'])].sum(-1) / r['C'][..., sel(params['deltarf_center'])].sum(-1)
        fr  = r['S'][..., sel(params['deltarf_surround'])].sum(-1) / r['C'][..., sel(params['deltarf_surround'])].sum(-1)
    nr[r['C'][..., sel(params['deltarf_center'])].sum(-1) < params['min_counts']] = np.nan
    fr[r['C'][..., sel(params['deltarf_surround'])].sum(-1) < params['min_counts']] = np.nan
    return nr, fr

fig, axes = plt.subplots(1, len(STIMSETS), figsize=panel_figsize(len(STIMSETS), 1))
rows, isorows = [], []
for i_s, (s, r) in enumerate(results.items()):
    nr, fr  = nearfar(r)
    amp     = nr - fr
    ax      = axes[i_s]
    for ia, a in enumerate(areas):
        clr = get_clr_area_pairs(['V1-V1', 'PM-PM'])[ia]
        shaded_error(deltaoris, amp[:, ia], error='sem', ax=ax, color=clr)
        ax.plot([], [], color=clr, label=a)
        for io, d in enumerate(deltaoris):
            x   = amp[:, ia, io]
            ok  = np.isfinite(x)
            p   = wilcoxon(x[ok])[1] if ok.sum() > 1 else np.nan
            rows.append(dict(stimset=s, area=a, deltaori=d, n_ses=ok.sum(),
                             near=np.nanmean(nr[:, ia, io]), far=np.nanmean(fr[:, ia, io]),
                             near_minus_far=np.nanmean(x), nearfar_sem=np.nanstd(x) / np.sqrt(ok.sum()), p_vs_0=p))
        # iso- (delta ori 0) vs orthotuned (delta ori 90) pairs: matched - distant RF, paired over sessions
        iso, ortho = amp[:, ia, 0], amp[:, ia, -1]
        ok  = np.isfinite(iso) & np.isfinite(ortho)
        p   = wilcoxon(iso[ok], ortho[ok])[1] if ok.sum() > 1 else np.nan
        isorows.append(dict(stimset=s, area=a, n_paired=ok.sum(), iso=np.mean(iso[ok]), ortho=np.mean(ortho[ok]),
                            iso_minus_ortho=np.mean(iso[ok] - ortho[ok]),
                            sem=np.std(iso[ok] - ortho[ok]) / np.sqrt(ok.sum()), p_iso_vs_ortho=p))
        ax.text(0.98, 0.98 - 0.08 * ia, '%s iso vs ortho: %s (n=%d)' % (a, format_pval(p), ok.sum()), color=clr,
                transform=ax.transAxes, ha='right', va='top', fontsize=5)
    ax.axhline(0, color='k', lw=0.5, ls=':')
    ax.set_xticks(deltaoris)
    ax.set_xlabel('$\\Delta$ori (deg)')
    ax.set_ylabel('Matched - distant RF\n(%g-%g vs %g-%g deg)' % (params['deltarf_center'] + params['deltarf_surround']))
    ax.set_title(s)
    ax.legend(frameon=False, fontsize=5, loc='lower left')
    ylo, yhi = ax.get_ylim()
    ax.set_ylim(ylo, yhi + 0.3 * (yhi - ylo))         # headroom for the iso vs ortho statistics
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Corr_nearfar_deltaori_V1_PM_%s_%s' % (params['rf_type'], params['calciumversion']))

stats = pd.DataFrame(rows)
stats.to_csv(os.path.join(savedir, 'Corr_nearfar_deltaori_V1_PM_%s_%s.csv' % (params['rf_type'], params['calciumversion'])), index=False)
print('Matched RF (%g-%g deg) - distant RF (%g-%g deg) per delta ori, mean +- SEM over sessions (Wilcoxon vs 0):' % (params['deltarf_center'] + params['deltarf_surround']))
for _, rw in stats.iterrows():
    print('  %-16s %s dori %4.1f: matched %.4f distant %.4f, matched-distant %.4f +- %.4f (n=%d, %s)'
          % (rw.stimset, rw.area, rw.deltaori, rw.near, rw.far, rw.near_minus_far, rw.nearfar_sem, rw.n_ses,
             format_pval(rw.p_vs_0)))

isostats = pd.DataFrame(isorows)
isostats.to_csv(os.path.join(savedir, 'Corr_nearfar_iso_vs_ortho_V1_PM_%s_%s.csv'
                             % (params['rf_type'], params['calciumversion'])), index=False)
print('Matched - distant RF, iso- (dori 0) vs orthotuned (dori 90) pairs, paired over sessions (Wilcoxon signed-rank):')
for _, rw in isostats.iterrows():
    print('  %-16s %s: iso %.4f, ortho %.4f, iso-ortho %.4f +- %.4f (n=%d, %s)'
          % (rw.stimset, rw.area, rw.iso, rw.ortho, rw.iso_minus_ortho, rw['sem'], rw.n_paired,
             format_pval(rw.p_iso_vs_ortho)))

#%% ##############################################################################################################
# Delta RF effect per grating direction: is the matched - distant RF difference the same for every direction?
# Noise correlations per direction (the 01b noise_corr is the average over these 16), GR sessions, same neuron and pair
# filters as above (RF fit r2, tuned, min_dist), all delta ori pooled. Repeated-measures ANOVA over sessions.
# ##############################################################################################################
#%% Per session, area and direction: mean noise correlation of matched- and distant-RF pairs
from statsmodels.stats.anova import AnovaRM

sessions, nSessions = load_dataset('dataset_GR_%s_2_all' % params['calciumversion'])
directions  = np.sort(sessions[0].trialdata['Orientation'].unique())
in_range    = lambda x, lohi: (x >= lohi[0]) & (x <= lohi[1])         # bounds inclusive (params)
dir_rows    = []
for ses in tqdm(sessions, desc='Noise correlations per direction'):
    load_pairwise([ses], protocol='GR', corr_fields=[], pair_fields=['distmat_xyz', 'distmat_rf_' + params['rf_type']])
    cd      = ses.celldata
    gosi    = cd['gOSI'].to_numpy(dtype=float)
    keep    = (cd['rf_r2_' + params['rf_type']] > params['r2_thr']).to_numpy().copy()
    if params['tuned_thr'] > 1:
        keep &= gosi > np.nanpercentile(gosi, 100 - params['tuned_thr'])
    idx     = np.where(keep)[0]
    area    = cd['roi_name'].to_numpy()[idx]
    i, j    = np.triu_indices(len(idx), k=1)
    drf     = ses.distmat_rf[np.ix_(idx, idx)][i, j]
    dist    = ses.distmat_xyz[np.ix_(idx, idx)][i, j]
    trial_dir = ses.trialdata['Orientation'].to_numpy()
    for d in directions:
        tr  = trial_dir == d
        if tr.sum() < params['noise_min_trials']:
            continue
        with np.errstate(invalid='ignore', divide='ignore'):
            corr = np.corrcoef(ses.respmat[idx][:, tr])[i, j]      # noise correlation within one direction
        for a in areas:
            pa  = (area[i] == a) & (area[j] == a) & (dist >= params['min_dist']) & np.isfinite(corr)
            nm  = pa & in_range(drf, params['deltarf_center'])
            fm  = pa & in_range(drf, params['deltarf_surround'])
            ok  = (nm.sum() >= params['min_counts']) & (fm.sum() >= params['min_counts'])
            dir_rows.append(dict(session_id=ses.session_id, area=a, direction=d,
                                 matched=corr[nm].mean() if ok else np.nan, distant=corr[fm].mean() if ok else np.nan,
                                 n_matched=nm.sum(), n_distant=fm.sum()))
    for f in ['distmat_xyz', 'distmat_rf_' + params['rf_type'], 'distmat_rf']:
        delattr(ses, f)
del sessions
dirdf = pd.DataFrame(dir_rows)
dirdf['matched_minus_distant'] = dirdf['matched'] - dirdf['distant']

#%% Repeated-measures ANOVA per area: matched - distant RF ~ direction (sessions as subjects, complete sessions only)
anova_rows = []
for a in areas:
    da      = dirdf[dirdf['area'] == a]
    W       = da.pivot(index='session_id', columns='direction', values='matched_minus_distant').dropna()
    long    = W.reset_index().melt(id_vars='session_id', var_name='direction', value_name='y')
    res     = AnovaRM(long, depvar='y', subject='session_id', within=['direction']).fit().anova_table
    anova_rows.append(dict(area=a, n_ses=len(W), F=res['F Value'].iloc[0], df_num=res['Num DF'].iloc[0],
                           df_den=res['Den DF'].iloc[0], p=res['Pr > F'].iloc[0]))
anova_df = pd.DataFrame(anova_rows)
print('Matched (%g-%g deg) - distant (%g-%g deg) RF noise correlation per grating direction, repeated-measures ANOVA:'
      % (params['deltarf_center'] + params['deltarf_surround']))
for _, rw in anova_df.iterrows():
    print('  %s: F(%d, %d) = %.2f, %s (n=%d sessions)' % (rw.area, rw.df_num, rw.df_den, rw.F, format_pval(rw.p), rw.n_ses))

#%% Figure: matched - distant RF per direction (mean +- SEM over sessions), per area
fig, axes = plt.subplots(1, len(areas), figsize=panel_figsize(len(areas), 1), sharey=True)
for ia, a in enumerate(areas):
    ax  = axes[ia]
    clr = get_clr_area_pairs(['V1-V1', 'PM-PM'])[ia]
    W   = dirdf[dirdf['area'] == a].pivot(index='session_id', columns='direction', values='matched_minus_distant')
    ax.plot(directions, W.to_numpy().T, color=clr, alpha=0.2, lw=0.4)
    shaded_error(directions, W.to_numpy(), error='sem', ax=ax, color=clr)
    ax.axhline(0, color='k', lw=0.5, ls=':')
    rw  = anova_df[anova_df['area'] == a].iloc[0]
    ax.set_title('%s (n=%d)\nF(%d,%d) = %.2f, %s' % (a, rw.n_ses, rw.df_num, rw.df_den, rw.F, format_pval(rw.p)),
                 color=clr)
    ax.set_xticks(directions[::4])
    ax.set_xlabel('Grating direction (deg)')
axes[0].set_ylabel('Matched - distant RF noise corr.\n(%g-%g vs %g-%g deg)' % (params['deltarf_center'] + params['deltarf_surround']))
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'NC_matched_distant_per_direction_V1_PM_%s_%s' % (params['rf_type'], params['calciumversion']))
dirdf.to_csv(os.path.join(savedir, 'NC_matched_distant_per_direction_V1_PM_%s_%s.csv'
                          % (params['rf_type'], params['calciumversion'])), index=False)
anova_df.to_csv(os.path.join(savedir, 'NC_matched_distant_per_direction_anova_%s_%s.csv'
                             % (params['rf_type'], params['calciumversion'])), index=False)

# %%
