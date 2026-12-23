# -*- coding: utf-8 -*-
"""
Tuning-dependent RF geometry of correlations of labeled projection neurons vs unlabeled neurons during spontaneous
activity (SP), using the orientation tuning of the same-day GR session; the labeled counterpart of 06d (within area)
and 07b (across areas). 08c is the same analysis on gratings (GR).
Labeled source neurons: PM-projecting V1 neurons (V1lab) and V1-projecting PM neurons (PMlab). Each comparison differs
only in the label of the source neuron (the neuron whose preferred orientation rotates the delta RF); the targets are
unlabeled neurons: projection pair 'lab-unl' (labeled source) vs 'unl-unl' (unlabeled source), for the directed area
pairs V1-V1, PM-PM, V1-PM (V1 source: V1lab = feedforward projection neurons) and PM-V1 (PM source: PMlab = feedback
projection neurons).
Sections: rotated 2D maps for all pairs (source tuned only), per delta ori (lab, unl, lab - unl and its t map), surround
CSI (collinear - perpendicular) per delta ori, harmonic decomposition (A2: collinear, B2: oblique control, A1: ahead
vs behind) per delta ori, co-tuned vs orthogonal pairs, layers (PM L2/3 vs L5), and the stability of lab alone vs the
per-session difference lab - unl.
Difference measure: per session lab - unl (same session, same bins), then mean +- SEM / t over sessions.
Relaxed inclusion (local overrides; labeled populations are small, PM median ~35 labeled neurons per session at
r2 > 0.05): RF fit r2 > 0.05, tuning_var > 0.01, >= 20 pairs per bin, >= 5 source neurons per category and session.
Data: the SP dataset (01a) with the trace correlations and pair geometry from 01b (load_pairwise); delta RF from the
celldata RFs (v2). SP sessions whose tuning comes from a GN session are left out.
delta RF = target - source: in the rotated maps a target RF ahead of the source along its preferred direction is at +y.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.loaddata.session_info import report_sessions
from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.corr_lib import *
from rfgeometry.utils.geom_lib import (fit_harmonic_sessions, harmonic_surround_tests, plot_harmonic_maps,
                                       plot_harmonic_vs_sector, plot_csi_difference, mean_sem_t)
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

protocol    = 'SP'
corr_type   = params['corr_type_SP']
# 'trace_corr' (01b) or 'trace_corr_FA': trace correlations without the first FA mode per area (01b), outputs then
# in out/trace_corr_FA/ (same file names)
CORR_VARIANT = 'trace_corr'
# RF estimate (v2 fits in the datasets) and RF filter: 'r2' = RF fit r2 > R2_THR; 'sig' = v2 RF significant vs the
# session's shuffle null (rf_sig_<RF_TYPE>, p < 0.01) and r2 > R2_THR. Fsmooth: r2 is 1 for interpolated RFs and NaN
# without an RF estimate. Non-default choices write to out/<variant>/ subfolders.
RF_TYPE     = params['rf_type']     # 'F', 'Fneu' or 'Fsmooth'; a different value is a local override of params['rf_type']
RF_FILTER   = 'r2'
variant     = ([] if CORR_VARIANT == 'trace_corr' else [CORR_VARIANT]) + \
              ([] if (RF_TYPE, RF_FILTER) == (params['rf_type'], 'r2') else ['%s_%s' % (RF_TYPE, RF_FILTER)])
savedir     = pipeline_dir('08b_SP_geometry_labeled', 'out', *variant)

def apply_rf_filter(ses):
    """RF_FILTER 'sig': neurons whose v2 RF is not significant (rf_sig_<RF_TYPE>) get rf_r2 NaN, so every r2 filter
    below (here and in corr_lib / geom_lib) drops them."""
    if RF_FILTER == 'sig':
        cd  = ses.celldata
        cd['rf_r2_' + RF_TYPE] = cd['rf_r2_' + RF_TYPE].where(cd['rf_sig_' + RF_TYPE].fillna(False).astype(bool))
    return ses

R2_THR      = 0.05      # local override of params['r2_thr'] (relaxed: more labeled neurons)
TUNED_THR   = 0.01      # tuning_var threshold, local override of params['tuned_thr'] (relaxed)
MIN_COUNTS  = 20        # pairs per bin and session, local override of params['min_counts'] (relaxed)
MIN_NCELLS  = 5         # min source and target neurons per category and session (bin_corr_deltarf_ses)
MIN_PAIRS_H = 10 * MIN_COUNTS   # min pairs per harmonic fit (session, area pair, delta ori)

#%% Load the SP dataset, keep sessions with GR tuning, load the trace correlations and pair geometry (01b).
sessions, nSessions = load_dataset('dataset_SP_%s_2_all' % params['calciumversion'])
sessions            = [ses for ses in sessions if ses.sessiondata['tuning_protocol'][0] == 'GR']
nSessions           = len(sessions)
for ses in sessions:
    del ses.calciumdata
sessions            = load_pairwise(sessions, protocol=protocol, corr_fields=[corr_type],
                                    pair_fields=['delta_pref', 'distmat_xy'])
if CORR_VARIANT == 'trace_corr_FA':
    sessions = load_pairwise(sessions, protocol=protocol, corr_fields=[CORR_VARIANT], pair_fields=[], delta_pref=False)
    for ses in sessions:                                        # use the FA-removed matrix as trace_corr
        setattr(ses, corr_type, getattr(ses, CORR_VARIANT))
        delattr(ses, CORR_VARIANT)
sessions = [apply_rf_filter(ses) for ses in sessions]
report_sessions(sessions)

#%% Pair categories and filters shared by the sections below
areapairs   = ['V1-V1', 'PM-PM', 'V1-PM', 'PM-V1']
layerpairs  = ' '
projpairs   = ['lab-unl', 'unl-unl']                    # source label - target label
ilab, iunl  = 0, 1
srclabel    = {'V1-V1': 'V1lab vs V1unl (within V1)', 'PM-PM': 'PMlab vs PMunl (within PM)',
               'V1-PM': 'V1lab vs V1unl -> PM (FF)', 'PM-V1': 'PMlab vs PMunl -> V1 (FB)'}
deltaoris   = np.unique(sessions[0].delta_pref[~np.isnan(sessions[0].delta_pref)])
binkwargs   = dict(areapairs=areapairs, layerpairs=layerpairs, projpairs=projpairs, corr_type=corr_type,
                   binresolution=params['binresolution'], rotate_prefori=params['rotate_prefori'], r2_thr=R2_THR,
                   rf_type=RF_TYPE, tuned_thr=TUNED_THR, min_ncells=MIN_NCELLS)
statistics  = {'mean': dict(method='mean', filtersign=None),
               'posf': dict(method='frac', filtersign='pos'),
               'negf': dict(method='frac', filtersign='neg')}
cmaps       = {'mean': 'magma', 'posf': cm_red, 'negf': cm_blue}
dori_groups = {'co-tuned': [0, 22.5], 'orthogonal': [67.5, 90]}

# Neurons per session that pass the filters (RF fit and tuning), per area and label
counts = pd.DataFrame([dict(session_id=ses.session_id, area=a, label=l,
                            n_rf=int(((cd['roi_name'] == a) & (cd['labeled'] == l) & (cd['rf_r2_' + RF_TYPE] > R2_THR)).sum()),
                            n_rf_tuned=int(((cd['roi_name'] == a) & (cd['labeled'] == l) & (cd['rf_r2_' + RF_TYPE] > R2_THR)
                                            & (cd['tuning_var'] > TUNED_THR)).sum()))
                       for ses in sessions for cd in [ses.celldata] for a in ['V1', 'PM'] for l in ['lab', 'unl']])
print(counts.groupby(['area', 'label'])[['n_rf', 'n_rf_tuned']].describe().loc[:, (slice(None), ['min', '50%', 'max'])])
counts.to_csv(os.path.join(savedir, 'Neuron_counts_%s.csv' % protocol), index=False)


#%% Lab / unl / difference maps: helper
def split_half_r(maps, cnt, rmax=50):
    """Correlation between the mean map of the even and of the odd sessions (bins within rmax, >= MIN_COUNTS)."""
    m       = np.where(cnt >= MIN_COUNTS, maps, np.nan)
    a, b    = np.nanmean(m[0::2], 0), np.nanmean(m[1::2], 0)
    inr     = np.hypot(*np.meshgrid(bincenters_2d, bincenters_2d)) <= rmax
    ok      = inr & np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 3 else np.nan

def lab_unl_diff(maps, cnts):
    """Per-session difference lab - unl and the smaller count. maps, cnts: (..., projpairs) -> (...)."""
    cl, cu  = cnts[..., ilab], cnts[..., iunl]
    d       = np.where((cl >= MIN_COUNTS) & (cu >= MIN_COUNTS), maps[..., ilab] - maps[..., iunl], np.nan)
    return d, np.minimum(cl, cu)

def plot_lab_unl_maps(maps, cnts, dvals, title, deglim=50):
    """Rows: lab source, unl source (session means), lab - unl (session mean of the per-session differences) and the
    t statistic of lab - unl over sessions (unsmoothed); columns: delta ori values. maps, cnts: (dvals, sessions, ny,
    nx, projpairs). Bins with < MIN_COUNTS pairs in a session are left out; split-half r (odd vs even sessions) in the
    titles. Dashed: surround ring (params['deltarf_surround']) and the 45 deg sector borders of the CSI."""
    nD          = len(dvals)
    fig, axes   = plt.subplots(4, nD, figsize=panel_figsize(nD, 4), squeeze=False)
    X, Y        = np.meshgrid(bincenters_2d, bincenters_2d)
    outside     = np.hypot(X, Y) > deglim
    for i, dv in enumerate(dvals):
        d, dc   = lab_unl_diff(maps[i], cnts[i])
        ml, _   = session_mean_map(maps[i, ..., ilab], cnts[i, ..., ilab], min_counts=MIN_COUNTS, gaussian_sigma=params['gaussian_sigma'])
        mu, _   = session_mean_map(maps[i, ..., iunl], cnts[i, ..., iunl], min_counts=MIN_COUNTS, gaussian_sigma=params['gaussian_sigma'])
        md, _   = session_mean_map(d, dc, min_counts=MIN_COUNTS, gaussian_sigma=params['gaussian_sigma'])
        with np.errstate(invalid='ignore', divide='ignore'):
            n   = np.sum(np.isfinite(d), axis=0)
            tm  = np.nanmean(d, axis=0) / (np.nanstd(d, axis=0, ddof=1) / np.sqrt(n))
        tm[n < 3] = np.nan
        vals    = np.concatenate([m[~outside & np.isfinite(m)] for m in (ml, mu)])
        vmin, vmax = np.nanpercentile(vals, [2, 98]) if len(vals) else (0, 1)
        dlim    = np.nanpercentile(np.abs(md[~outside]), 98) if np.isfinite(md[~outside]).any() else 1
        rsh     = [split_half_r(maps[i, ..., ilab], cnts[i, ..., ilab]), split_half_r(maps[i, ..., iunl], cnts[i, ..., iunl]),
                   split_half_r(d, dc), np.nan]
        for irow, (M, cmap, lims, lab) in enumerate([(ml, 'magma', (vmin, vmax), 'lab'), (mu, 'magma', (vmin, vmax), 'unl'),
                                                     (md, 'RdBu_r', (-dlim, dlim), 'lab - unl'),
                                                     (tm, 'RdBu_r', (-4, 4), 't (lab - unl)')]):
            ax  = axes[irow, i]
            im  = ax.pcolormesh(bincenters_2d, bincenters_2d, np.where(outside, np.nan, M), cmap=cmap,
                                vmin=lims[0], vmax=lims[1], shading='nearest')
            ax.set_facecolor('grey')
            ax.set_aspect('equal')
            ax.set_xlim([-deglim, deglim]); ax.set_ylim([-deglim, deglim])
            ax.set_xticks([-deglim, 0, deglim]); ax.set_yticks([-deglim, 0, deglim])
            for rad in params['deltarf_surround']:
                ax.add_patch(plt.Circle((0, 0), rad, color='white', fill=False, linestyle='--', linewidth=0.4))
            for sx, sy in ((1, 1), (-1, -1), (-1, 1), (1, -1)):
                ax.plot([0, sx * deglim], [0, sy * deglim], color='white', linestyle=':', linewidth=0.4)
            ax.set_title('%s, %s%s' % ('all' if dv is None else dv if isinstance(dv, str) else 'Δori %g' % dv, lab,
                                       '' if np.isnan(rsh[irow]) else '\nsplit-half r %.2f' % rsh[irow]), fontsize=5)
            if i == nD - 1:
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    axes[-1, 0].set_xlabel('Collinear Δ RF (deg)')
    axes[-1, 0].set_ylabel('Motion axis Δ RF (deg)')
    fig.suptitle(title)
    plt.tight_layout()
    return fig


#%% ##############################################################################################################
# Rotated delta RF maps, all pairs: rotation by the source neuron only (no delta ori split, targets not filtered on
# tuning). Output order of bin_corr_deltarf_ses: bincenters_2d, bin_2d, bin_2d_count, bin_dist, bin_dist_count,
# bincenters_dist, bin_angle_cent, bin_angle_cent_count, bin_angle_surr, bin_angle_surr_count, bincenters_angle
# ##############################################################################################################
res_all     = bin_corr_deltarf_ses(sessions, deltaori=None, method='mean', tuned_filter='source', **binkwargs)
bincenters_2d, bincenters_angle = res_all[0], res_all[10]
# surround CSI per session: (sessions, areapairs, 1, projpairs)
csi_all     = collinear_selectivity_index(res_all[8], bincenters_angle, res_all[9], axis=1, min_counts=MIN_COUNTS)
for iap, areapair in enumerate(areapairs):
    fig = plot_lab_unl_maps(res_all[1][None, ..., iap, 0, :], res_all[2][None, ..., iap, 0, :], [None],
                            '%s, %s, all pairs' % (srclabel[areapair], protocol))
    my_savefig(fig, savedir, 'Rotated_DeltaRF_2D_allpairs_lab_unl_%s_%s_%s' % (areapair, corr_type, protocol))
fig, csi_all_df = plot_csi_difference(csi_all[None, :, :, 0, ilab], csi_all[None, :, :, 0, iunl], [None], areapairs,
                                      ['lab', 'unl'])
csi_all_df.to_csv(os.path.join(savedir, 'CSI_allpairs_lab_vs_unl_%s_%s.csv' % (corr_type, protocol)), index=False)
my_savefig(fig, savedir, 'Collinear_CSI_allpairs_lab_vs_unl_%s_%s' % (corr_type, protocol))
print(csi_all_df.round(4))


#%% ##############################################################################################################
# Rotated delta RF maps per delta preferred orientation (both neurons tuned)
# ##############################################################################################################
# arrays (deltaoris, sessions, bins..., areapairs, layerpairs, projpairs)
res         = {stat: bin_corr_deltarf_ses(sessions, deltaoris=deltaoris, **binkwargs, **kw)
               for stat, kw in statistics.items()}
for iap, areapair in enumerate(areapairs):
    fig = plot_lab_unl_maps(res['mean'][1][..., iap, 0, :], res['mean'][2][..., iap, 0, :], deltaoris,
                            '%s, %s, mean %s' % (srclabel[areapair], protocol, corr_type))
    my_savefig(fig, savedir, 'Collinear_DeltaRF_2D_lab_unl_diff_%s_%s_%s' % (areapair, corr_type, protocol))

#%% Labeled source neurons: maps of the mean and of the fraction of positive / negative correlations (rows: area pairs)
for stat in statistics:
    fig = plot_2D_mean_corr_dori(res[stat][1], res['mean'][2], bincenters_2d, deltaoris, areapairs=areapairs,
                                 layerpairs=layerpairs, projpairs=projpairs, ipp=ilab, centerthr=params['centerthr'],
                                 min_counts=MIN_COUNTS, gaussian_sigma=params['gaussian_sigma'], cmap=cmaps[stat])
    fig.suptitle('labeled source neurons (lab-unl), %s' % stat)
    my_savefig(fig, savedir, 'Collinear_DeltaRF_2D_lab_%s_%s_%s' % (corr_type, stat, protocol))

#%% Surround CSI (collinear - perpendicular) per delta ori: lab vs unl and the paired difference
csi_oris    = {stat: collinear_selectivity_index(res[stat][8], bincenters_angle, res[stat][9], axis=2, min_counts=MIN_COUNTS)
               for stat in statistics}                  # (deltaoris, sessions, areapairs, 1, projpairs)
csi_dfs     = []
for stat in statistics:
    fig, df = plot_csi_difference(csi_oris[stat][:, :, :, 0, ilab], csi_oris[stat][:, :, :, 0, iunl], deltaoris,
                                  areapairs, ['lab', 'unl'], ylabel='Surround CSI (%s)' % stat)
    my_savefig(fig, savedir, 'Collinear_CSI_lab_vs_unl_deltaori_%s_%s_%s' % (corr_type, stat, protocol))
    csi_dfs.append(df.assign(statistic=stat))
csi_dfs     = pd.concat(csi_dfs)
csi_dfs.to_csv(os.path.join(savedir, 'CSI_lab_vs_unl_deltaori_%s_%s.csv' % (corr_type, protocol)), index=False)
print(csi_dfs[csi_dfs['statistic'] == 'mean'].round(4))


#%% ##############################################################################################################
# Harmonic decomposition of the rotated delta RF maps per delta ori (geom_lib; validated in 06c), for labeled and
# unlabeled source neurons separately: corr = ring(r) + A2(r) cos 2theta + B2(r) sin 2theta + A1(r) sin theta per 5 deg
# |delta RF| bin. Surround summaries per session: 4/pi A2 (harmonic CSI at matched |delta RF|), 4/pi B2 (oblique,
# control), A1 (> 0: ahead of the source along its preferred direction). lab - unl paired over sessions.
# ##############################################################################################################
redges      = np.arange(0, 55, 5)
hres        = {pp: fit_harmonic_sessions(sessions, areapairs, deltaoris, redges, bincenters_2d=bincenters_2d,
                                         corr_type=corr_type, rf_type=RF_TYPE, r2_thr=R2_THR,
                                         tuned_thr=TUNED_THR, projpair=pp, min_pairs=MIN_PAIRS_H)
               for pp in projpairs}
print('Labeled source neurons:')
pcorr_lab   = harmonic_surround_tests(hres['lab-unl'], areapairs, deltaoris)
print('Unlabeled source neurons:')
pcorr_unl   = harmonic_surround_tests(hres['unl-unl'], areapairs, deltaoris)

#%% Harmonic vs sector CSI per delta ori, labeled source neurons
fig = plot_harmonic_vs_sector(csi_oris['mean'][:, :, :, 0, ilab], hres['lab-unl'], deltaoris, areapairs, dlabel='Δ pref ori (deg)')
fig.suptitle('labeled source neurons')
my_savefig(fig, savedir, 'Harmonic_CSI_vs_sector_deltaori_lab_%s_%s' % (corr_type, protocol))

#%% Observed vs harmonic-fitted maps per delta ori, labeled source neurons (asterisks: surround tests)
for iap, areapair in enumerate(areapairs):
    fig = plot_harmonic_maps(hres['lab-unl'], res['mean'][1][..., 0, ilab], res['mean'][2][..., 0, ilab], bincenters_2d,
                             redges, deltaoris, iap, '%s, labeled source' % areapair, pcorr=pcorr_lab, dlabel='Δori')
    my_savefig(fig, savedir, 'Harmonic_maps_deltaori_lab_%s_%s_%s' % (areapair, corr_type, protocol))

#%% Surround harmonic terms: lab vs unl and the paired difference, per term
harm_dfs    = []
for key, lab in [('csi', '4/π·A2 (collinear)'), ('a1', 'A1 (ahead)'), ('b2', '4/π·B2 (oblique)')]:
    fig, df = plot_csi_difference(hres['lab-unl'][key], hres['unl-unl'][key], deltaoris, areapairs, ['lab', 'unl'],
                                  ylabel='Surround %s' % lab)
    my_savefig(fig, savedir, 'Harmonic_%s_lab_vs_unl_deltaori_%s_%s' % (key, corr_type, protocol))
    harm_dfs.append(df.assign(term=key))
harm_dfs    = pd.concat(harm_dfs)
harm_dfs.to_csv(os.path.join(savedir, 'Harmonic_lab_vs_unl_deltaori_%s_%s.csv' % (corr_type, protocol)), index=False)
print(harm_dfs.round(4))


#%% ##############################################################################################################
# Co-tuned (delta ori <= 22.5) vs orthogonal (>= 67.5) pairs, pairs pooled within each range
# ##############################################################################################################
res_grp     = bin_corr_deltarf_ses(sessions, deltaoris=list(dori_groups.values()), method='mean', **binkwargs)
csi_grp     = collinear_selectivity_index(res_grp[8], bincenters_angle, res_grp[9], axis=2, min_counts=MIN_COUNTS)
panels      = [(iap, ipp) for iap in range(len(areapairs)) for ipp in (ilab, iunl)]
labels      = ['%s %s' % (areapairs[iap], projpairs[ipp]) for iap, ipp in panels]
fig, csi_cotuned = plot_csi_cotuned_orthogonal(np.stack([csi_grp[:, :, iap, 0, ipp] for iap, ipp in panels], axis=2),
                                               sessions, labels, [get_clr_labelpairs([projpairs[ipp]]) for _, ipp in panels],
                                               dori_groups)
csi_cotuned.to_csv(os.path.join(savedir, 'CSI_cotuned_orthogonal_lab_unl_%s_%s.csv' % (corr_type, protocol)), index=False)
my_savefig(fig, savedir, 'Collinear_CSI_cotuned_orthogonal_lab_unl_%s_%s' % (corr_type, protocol))

fig, df = plot_csi_difference(csi_grp[:, :, :, 0, ilab], csi_grp[:, :, :, 0, iunl], list(dori_groups.values()),
                              areapairs, ['lab', 'unl'])
df.to_csv(os.path.join(savedir, 'CSI_cotuned_orthogonal_lab_minus_unl_%s_%s.csv' % (corr_type, protocol)), index=False)
my_savefig(fig, savedir, 'Collinear_CSI_cotuned_orthogonal_lab_minus_unl_%s_%s' % (corr_type, protocol))
for iap, areapair in enumerate(areapairs):
    fig = plot_lab_unl_maps(res_grp[1][..., iap, 0, :], res_grp[2][..., iap, 0, :],
                            ['%s (Δori %g-%g)' % (g, *r) for g, r in dori_groups.items()],
                            '%s, %s, co-tuned vs orthogonal' % (srclabel[areapair], protocol))
    my_savefig(fig, savedir, 'Collinear_DeltaRF_2D_cotuned_orthogonal_lab_unl_%s_%s_%s' % (areapair, corr_type, protocol))


#%% ##############################################################################################################
# Layers: labeled PM neurons are in L2/3 and L5 (labeled V1 neurons all in L2/3). Across areas, co-tuned vs
# orthogonal surround CSI per layer combination (source layer first), lab - unl paired over sessions.
# ##############################################################################################################
layercombis   = [('V1-PM', 'L2/3-L2/3'), ('V1-PM', 'L2/3-L5'), ('PM-V1', 'L2/3-L2/3'), ('PM-V1', 'L5-L2/3')]
layerpairs_ac = ['L2/3-L2/3', 'L2/3-L5', 'L5-L2/3']
binkwargs_lay = {**binkwargs, 'areapairs': ['V1-PM', 'PM-V1'], 'layerpairs': layerpairs_ac}

def combi_label(areapair, layerpair):
    """e.g. ('V1-PM', 'L2/3-L5') -> 'V1L2/3-PML5'."""
    return '-'.join(a + l for a, l in zip(areapair.split('-'), layerpair.split('-')))

res_grp_lay = bin_corr_deltarf_ses(sessions, deltaoris=list(dori_groups.values()), method='mean', **binkwargs_lay)
csi_grp_lay = collinear_selectivity_index(res_grp_lay[8], bincenters_angle, res_grp_lay[9], axis=2, min_counts=MIN_COUNTS)
csi_grp_lay = np.stack([csi_grp_lay[:, :, ['V1-PM', 'PM-V1'].index(a), layerpairs_ac.index(l)] for a, l in layercombis],
                       axis=2)                          # (groups, sessions, combis, projpairs)
fig, df = plot_csi_difference(csi_grp_lay[..., ilab], csi_grp_lay[..., iunl], list(dori_groups.values()),
                              [combi_label(a, l) for a, l in layercombis], ['lab', 'unl'])
df.to_csv(os.path.join(savedir, 'CSI_cotuned_orthogonal_layers_lab_vs_unl_%s_%s.csv' % (corr_type, protocol)), index=False)
my_savefig(fig, savedir, 'Collinear_CSI_cotuned_orthogonal_layers_lab_vs_unl_%s_%s' % (corr_type, protocol))
print(df.round(4))


#%% ##############################################################################################################
# Stability: labeled values alone vs the per-session difference lab - unl
# ##############################################################################################################
# Per area pair and delta ori: across-session SD and t (= mean / SEM) of the sector CSI and the harmonic CSI (4/pi A2)
# for lab alone and for lab - unl; split-half r (odd vs even sessions) of the lab map and of the lab - unl map. A smaller
# SD of lab - unl than of lab means the session-to-session variation is shared by labeled and unlabeled neurons, and
# the difference isolates what is specific to the labeled neurons.
rows = []
for iap, areapair in enumerate(areapairs):
    for io, dv in enumerate(deltaoris):
        for mname, lab_, unl_ in [('sector CSI', csi_oris['mean'][io, :, iap, 0, ilab], csi_oris['mean'][io, :, iap, 0, iunl]),
                                  ('harmonic CSI', hres['lab-unl']['csi'][io, :, iap], hres['unl-unl']['csi'][io, :, iap])]:
            ok = np.isfinite(lab_) & np.isfinite(unl_)
            for vname, v in [('lab', lab_[ok]), ('unl', unl_[ok]), ('lab - unl', lab_[ok] - unl_[ok])]:
                rows.append(dict(areapair=areapair, deltaori=dv, measure=mname, values=vname, n_ses=ok.sum(),
                                 mean=v.mean() if ok.any() else np.nan, sd=v.std(ddof=1) if ok.sum() > 1 else np.nan,
                                 t=v.mean() / stats.sem(v) if ok.sum() > 2 else np.nan))
        d, dc = lab_unl_diff(res['mean'][1][io, ..., iap, 0, :], res['mean'][2][io, ..., iap, 0, :])
        for vname, m, c in [('lab', res['mean'][1][io, ..., iap, 0, ilab], res['mean'][2][io, ..., iap, 0, ilab]),
                            ('lab - unl', d, dc)]:
            rows.append(dict(areapair=areapair, deltaori=dv, measure='map split-half r', values=vname,
                             n_ses=np.nan, mean=split_half_r(m, c)))
stab = pd.DataFrame(rows)
stab.to_csv(os.path.join(savedir, 'Stability_lab_vs_difference_%s_%s.csv' % (corr_type, protocol)), index=False)

fig, axes = plt.subplots(1, 3, figsize=panel_figsize(3, 1))
for ax, (mname, col, ylab) in zip(axes, [('sector CSI', 'sd', 'SD over sessions'), ('harmonic CSI', 'sd', 'SD over sessions'),
                                         ('map split-half r', 'mean', 'split-half r')]):
    for iv, (vname, clr) in enumerate([('lab', get_clr_labelpairs(['lab-unl'])), ('lab - unl', 'k')]):
        y = stab[(stab['measure'] == mname) & (stab['values'] == vname)].pivot(index='deltaori', columns='areapair', values=col)[areapairs]
        ax.plot(np.arange(len(areapairs)) + 0.15 * (2 * iv - 1), y.to_numpy().T, '.', color=clr, ms=2)
        ax.plot([], [], '.', color=clr, label=vname)
    ax.set_xticks(np.arange(len(areapairs)), areapairs, rotation=45)
    ax.set_title(mname)
    ax.set_ylabel(ylab)
axes[0].legend(frameon=False, fontsize=5)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Stability_lab_vs_difference_%s_%s' % (corr_type, protocol))
with pd.option_context('display.width', 200, 'display.max_rows', 300):
    print(stab.groupby(['measure', 'areapair', 'values'])[['sd', 't', 'mean']].mean().round(4))

# %%
