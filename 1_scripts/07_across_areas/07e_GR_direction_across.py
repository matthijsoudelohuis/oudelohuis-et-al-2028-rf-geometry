# -*- coding: utf-8 -*-
"""
Direction-dependent RF geometry of across-area noise correlations in GR sessions (V1-PM and PM-V1): the delta RF is
rotated by the source neuron's preferred DIRECTION (GR, 16 directions), and pairs are split by the difference in
preferred direction (delta_pref_dir, 0-180 deg: 0 = same direction, 180 = opposite), not by delta orientation (07c).
Area pairs are directed: in V1-PM the V1 neuron is the source, PM the target; PM-V1 the reverse.

Map convention (delta RF = target - source, verified with planted pairs, see CLAUDE.md): x = collinear (the source's
bar axis; +x is to the right of its motion direction), y = the source's motion axis: a target RF AHEAD of the source
along its preferred direction is in the upper half (+y), one BEHIND it in the lower half (-y).
Angular bins (bin_corr_deltarf_ses): 0 and 180 deg = collinear, 90 deg = ahead (+y), 270 deg = behind (-y).

Sections: rotated 2D maps for all pairs (only the source neuron direction selective), maps per delta_pref_dir
(0-180 in steps of 22.5; mean, fraction positive / negative), and per delta_pref_dir the ahead - behind difference
(center and surround) and the surround CSI (collinear - perpendicular). Last sections: composition control, the surround
terms estimated within source preferred directions (stratified) vs naive and composition-only, k0 and k1.
Then the origin of the V1-PM ahead / behind composition term: RF offset, sampling and correlation level per direction.
Preferred direction is only meaningful for direction-selective neurons: neurons are filtered on DSI > dsi_thr
(both neurons for the delta_pref_dir split, the source only for the all-pairs map), plus the tuning threshold.
Data: the GR dataset (01a) with the noise correlations and pair geometry (01b, load_pairwise; delta_pref_dir is
computed on load from celldata['pref_ori']).
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.loaddata.session_info import report_sessions
from rfgeometry.utils.plot_lib import * #get all the fixed color schemes
from rfgeometry.utils.corr_lib import *
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir = pipeline_dir('07e_GR_direction_across','out')

#%% Load the GR dataset (01a: drift sessions excluded, tuning and layers assigned) and the noise correlations and
# pair geometry (01b). load_pairwise sets delta_pref_dir (0-180 deg) from the preferred directions.
sessions, nSessions = load_dataset('dataset_GR_%s_2_all' % params['calciumversion'])
sessions            = load_pairwise(sessions, protocol='GR', corr_fields=[params['corr_type']],
                                    pair_fields=['distmat_xy'])
report_sessions(sessions)

#%% Pair selection shared by the sections below: directed across-area pairs, RF fit r2, tuning and direction
# selectivity (DSI) filters.
areapairs           = ['V1-PM', 'PM-V1']
layerpairs          = ' '
projpairs           = ' '

deltadirs           = np.arange(0, 180 + 1, 22.5)        # delta preferred direction, 0 = same, 180 = opposite
params['tuned_thr'] = 0.01
dsi_thr             = 0       # DSI of included neurons (median DSI in GR is about 0.3)
binkwargs   = dict(areapairs=areapairs, layerpairs=layerpairs, projpairs=projpairs, corr_type=params['corr_type'],
                   binresolution=params['binresolution'], rotate_prefori=params['rotate_prefori'], r2_thr=params['r2_thr'],
                   rf_type=params['rf_type'], tuned_thr=params['tuned_thr'], dsi_thr=dsi_thr)
# One call per statistic: mean correlation, fraction of significantly positive / negative pairs.
statistics  = {'mean': dict(method='mean', filtersign=None),
               'posf': dict(method='frac', filtersign='pos'),
               'negf': dict(method='frac', filtersign='neg')}
cmaps       = {'mean': 'magma', 'posf': cm_red, 'negf': cm_blue}

def ahead_behind(data, counts, bincenters_angle, axis, min_counts=None):
    """Ahead - behind along the source's motion axis from the angular bins of bin_corr_deltarf_ses: the 90 deg bin
    (+y, target RF ahead of the source) minus the 270 deg bin (-y, behind). Bins with fewer than min_counts pairs
    (default params['min_counts']) are NaN."""
    min_counts  = params['min_counts'] if min_counts is None else min_counts
    data        = np.array(data, dtype=float)
    data[~(np.asarray(counts) >= min_counts)] = np.nan
    iahead      = np.argmin(np.abs(bincenters_angle - np.pi/2))
    ibehind     = np.argmin(np.abs(bincenters_angle - 3*np.pi/2))
    return np.take(data, iahead, axis=axis) - np.take(data, ibehind, axis=axis)


#%% ##############################################################################################################
# Rotated delta RF maps, all pairs: rotation by the source neuron's preferred direction (no delta dir split)
# ##############################################################################################################
# Only the source neuron has to be tuned and direction selective (it sets the axes); targets are not filtered on
# tuning or DSI. Are correlations with targets ahead of the source along its preferred direction higher than behind?
# Output order of bin_corr_deltarf_ses: bincenters_2d, bin_2d, bin_2d_count, bin_dist, bin_dist_count, bincenters_dist,
# bin_angle_cent, bin_angle_cent_count, bin_angle_surr, bin_angle_surr_count, bincenters_angle
res_all     = bin_corr_deltarf_ses(sessions, deltaori=None, method='mean', tuned_filter='source', dsi_filter='source',
                                   **binkwargs)
bincenters_2d, bincenters_angle = res_all[0], res_all[10]
# per session: (sessions, areapairs, 1, 1)
ab_cent_all = ahead_behind(res_all[6], res_all[7], bincenters_angle, axis=1)
ab_surr_all = ahead_behind(res_all[8], res_all[9], bincenters_angle, axis=1)

fig = plot_2D_mean_corr_dori(res_all[1][None], res_all[2][None], bincenters_2d, [None], areapairs=areapairs,
                             layerpairs=layerpairs, projpairs=projpairs, centerthr=params['centerthr'],
                             min_counts=params['min_counts'], gaussian_sigma=params['gaussian_sigma'], cmap='magma')
for iap, areapair in enumerate(areapairs):
    txt = []
    for name, ab in [('center', ab_cent_all), ('surround', ab_surr_all)]:
        c       = ab[:, iap, 0, 0]
        c       = c[~np.isnan(c)]
        _, p    = stats.ttest_1samp(c, 0)
        txt.append('%s %.4f, p=%.3f' % (name, c.mean(), p))
        print('%s all pairs (n=%d sessions): ahead - behind, %s %.4f +- %.4f, p=%.3f (two-sided)'
              % (areapair, len(c), name, c.mean(), stats.sem(c), p))
    fig.axes[iap].set_title('%s (n=%d)\nahead-behind: %s' % (areapair, len(c), '\n'.join(txt)),
                            fontsize=6, color=fig.axes[iap].title.get_color())
    fig.axes[iap].set_ylabel(u'Δ deg motion axis (+ = ahead)')
my_savefig(fig, savedir, 'Rotated_DeltaRF_2D_allpairs_areas_%s_mean_GR' % params['corr_type'])


#%% ##############################################################################################################
# Rotated delta RF maps per delta preferred direction (0 = same direction, 180 = opposite)
# ##############################################################################################################
# All delta dirs binned in one pass (dpref_field='delta_pref_dir'): arrays (deltadirs, sessions, bins..., areapairs,
# layerpairs, projpairs). Both neurons tuned and direction selective.
res         = {stat: bin_corr_deltarf_ses(sessions, deltaoris=deltadirs, dpref_field='delta_pref_dir',
                                          dsi_filter='both', **binkwargs, **kw)
               for stat, kw in statistics.items()}
for stat in statistics:
    fig = plot_2D_mean_corr_dori(res[stat][1], res['mean'][2], bincenters_2d, deltadirs, areapairs=areapairs,
                                 layerpairs=layerpairs, projpairs=projpairs, centerthr=params['centerthr'],
                                 min_counts=params['min_counts'], gaussian_sigma=params['gaussian_sigma'], cmap=cmaps[stat])
    for ax in fig.axes:
        ax.set_ylabel(u'Δ deg motion axis (+ = ahead)')
    my_savefig(fig, savedir, 'Direction_DeltaRF_2D_areas_%s_%s_GR' % (params['corr_type'], stat))

#%% Number of pairs per delta dir (summed over sessions)
npairs = np.nansum(res['mean'][2], axis=(1, 2, 3))[..., 0, 0]       # (deltadirs, areapairs)
print(pd.DataFrame(npairs.round().astype(int), index=['%g' % d for d in deltadirs], columns=areapairs))

#%% Ahead - behind (center and surround) and surround CSI per delta dir: mean +- SEM over sessions
ab_cent     = ahead_behind(res['mean'][6], res['mean'][7], bincenters_angle, axis=2)   # (deltadirs, sessions, ...)
ab_surr     = ahead_behind(res['mean'][8], res['mean'][9], bincenters_angle, axis=2)
csi_dirs    = collinear_selectivity_index(res['mean'][8], bincenters_angle, res['mean'][9], axis=2)

fig = plot_csi_mean_deltaori_areas_ses(ab_cent, deltadirs, areapairs, ylabel='Ahead - behind, center\n(mean corr.)',
                                       xlabel='Delta pref. dir (deg)')
my_savefig(fig, savedir, 'AheadBehind_Cent_deltadir_areas_%s_GR' % params['corr_type'])

fig = plot_csi_mean_deltaori_areas_ses(ab_surr, deltadirs, areapairs, ylabel='Ahead - behind, surround\n(mean corr.)',
                                       xlabel='Delta pref. dir (deg)')
my_savefig(fig, savedir, 'AheadBehind_Surr_deltadir_areas_%s_GR' % params['corr_type'])

fig = plot_csi_mean_deltaori_areas_ses(csi_dirs, deltadirs, areapairs, xlabel='Delta pref. dir (deg)')
my_savefig(fig, savedir, 'Collinear_CSI_mean_Surr_deltadir_areas_%s_GR' % params['corr_type'])

#%% ##############################################################################################################
# Harmonic decomposition of the rotated delta RF maps per Δdir (rfgeometry.utils.geom_lib; validated on model maps
# in 06c): per session, area pair and Δdir, corr = ring(r) + A2(r) cos 2theta + B2(r) sin 2theta + A1(r) sin theta
# fitted on the individual pairs per 5 deg |delta RF| bin (same pair filters and rotation as the maps above), so the
# angular terms are estimated at matched |delta RF| and not biased by uneven delta RF sampling. A2 > 0: collinear >
# perpendicular (4/pi * surround A2 = the sector CSI at matched |delta RF|); B2: oblique, a control (~0); A1 > 0: ahead >
# behind along the source's motion axis. Surround terms tested against 0 across sessions (one-sample t-tests, corrected
# over Δdir x terms with params['multcomp_method']).
# Across areas (directed V1-PM / PM-V1) each pair enters once, with a defined source: no damping with delta ori.
# Rotation by the preferred direction, pairs split by delta preferred direction (delta_pref_dir), DSI filter on both
# neurons as in the maps above. A1 is the main term here: compared with the sector ahead - behind (90 deg sectors), which
# for a pure A1 sin(theta) term equals 4*sqrt(2)/pi * A1.
# ##############################################################################################################
from rfgeometry.utils.geom_lib import (fit_harmonic_sessions, harmonic_surround_tests, plot_harmonic_maps,
                                       plot_harmonic_vs_sector, plot_harmonic_profile)

redges      = np.arange(0, 55, 5)
hres        = fit_harmonic_sessions(sessions, areapairs, deltadirs, redges, bincenters_2d=bincenters_2d,
                                    corr_type=params['corr_type'], rf_type=params['rf_type'], r2_thr=params['r2_thr'],
                                    tuned_thr=params['tuned_thr'],
                                    dsi_thr=dsi_thr, dsi_filter='both', dpref_field='delta_pref_dir')
pcorr       = harmonic_surround_tests(hres, areapairs, deltadirs)

#%% Harmonic (matched |delta RF|) vs sector CSI per Δdir, and the other surround terms
fig = plot_harmonic_vs_sector(csi_dirs[:, :, :, 0, 0], hres, deltadirs, areapairs, dlabel='Δ pref dir (deg)')
my_savefig(fig, savedir, 'Harmonic_CSI_vs_sector_deltadir_%s_GR' % params['corr_type'])

#%% Harmonic (matched |delta RF|) vs sector ahead - behind in the surround per delta dir
fig = plot_harmonic_vs_sector(ab_surr[:, :, :, 0, 0], hres, deltadirs, areapairs, dlabel='Δ pref dir (deg)',
                              sector_label='sector ahead - behind', harm_key='a1', harm_scale=4 * np.sqrt(2) / np.pi,
                              harm_label='harmonic 4√2/π·A1', ylabel='Ahead - behind, surround (corr)')
my_savefig(fig, savedir, 'Harmonic_AheadBehind_vs_sector_deltadir_%s_GR' % params['corr_type'])

#%% A1(r) per delta dir: where in |delta RF| the ahead / behind asymmetry lies
fig = plot_harmonic_profile(hres, redges, deltadirs, areapairs, term='A1', dlabel='Δdir', ylabel='A1 (corr; >0 ahead)')
my_savefig(fig, savedir, 'Harmonic_A1_profile_deltadir_%s_GR' % params['corr_type'])

#%% A2(r) per Δdir: where in |delta RF| the collinear / perpendicular structure lies
fig = plot_harmonic_profile(hres, redges, deltadirs, areapairs, term='A2', dlabel='Δdir')
my_savefig(fig, savedir, 'Harmonic_A2_profile_deltadir_%s_GR' % params['corr_type'])

#%% Observed vs harmonic-fitted maps per Δdir, ring and angular coefficients vs |delta RF| (asterisks: surround tests)
for iap, areapair in enumerate(areapairs):
    fig = plot_harmonic_maps(hres, res['mean'][1][..., 0, 0], res['mean'][2][..., 0, 0], bincenters_2d, redges, deltadirs, iap, areapair,
                             pcorr=pcorr, dlabel='Δdir')
    my_savefig(fig, savedir, 'Harmonic_maps_deltadir_%s_%s_GR' % (areapair, params['corr_type']))

#%% ##############################################################################################################
# Composition control (as 06p/06q, here for the direction terms): is the ahead / behind (A1) or perpendicular (A2)
# structure present within preferred directions? The RF sampling differs between sources of different preferred
# direction after rotation, so differences in correlation level between preferred directions give spurious A1 / A2.
# Per session, area pair and Δdir group, surround terms from three fits on the same pairs:
#   naive       = as above, all pairs together
#   composition = each pair's correlation replaced by the mean of its source preferred direction x |ΔRF| bin (no angular
#                 dependence left): what sampling and level differences produce on their own
#   stratified  = ring per source preferred direction, angular terms estimated within preferred directions
# Strata are preferred DIRECTIONS (0-360), not orientations: opposite directions have opposite 'ahead'.
# k0 = noise_corr, k1 = noise_corr_FA (first FA mode removed per area and direction, 01b); k1 is skipped if not stored.
# p values: t-tests across sessions, not corrected.
# ##############################################################################################################
from rfgeometry.utils.geom_lib import extract_pairs, fit_harmonic, harmonic_csi, harmonic_surround

if not all(hasattr(ses, 'noise_corr_FA') for ses in sessions):
    load_pairwise(sessions, protocol='GR', corr_fields=['noise_corr_FA'], pair_fields=[], sign=False)
corr_ks     = {'k0': 'noise_corr', 'k1': 'noise_corr_FA'}
if not all(hasattr(ses, 'noise_corr_FA') for ses in sessions):
    print('noise_corr_FA not stored for all sessions: k0 only (rerun 01b_run_pairwise for k1)')
    del corr_ks['k1']
dirgroups   = {'all': (0, 180), 'same (0-22.5)': (0, 22.5), 'mid (45-135)': (45, 135), 'opposite (157.5-180)': (157.5, 180)}
fits        = ['naive', 'composition', 'stratified']
terms       = {'a1': 'Ahead - behind\n(A1, surround)', 'perp': 'Perpendicular - collinear\n(-4/π·A2, surround)'}

rows        = []
for ses in sessions:
    pref_dir = np.mod(ses.celldata['pref_ori'].to_numpy(float), 360)
    for areapair in areapairs:
        if not np.isin(areapair.split('-'), ses.celldata['roi_name'].unique()).all():
            continue
        for k, corr_type in corr_ks.items():
            P       = pd.DataFrame(extract_pairs(ses, areapair, corr_type=corr_type, tuned_thr=params['tuned_thr'],
                                                 dsi_thr=dsi_thr, dpref_field='delta_pref_dir', rmax=redges[-1]))
            P['pref_dir'] = pref_dir[P['src']]
            P['rbin']     = np.digitize(P['r'], redges)
            for group, (dmin, dmax) in dirgroups.items():
                Q   = P[(P['dori'] >= dmin) & (P['dori'] <= dmax)]
                if len(Q) < 10 * params['min_counts']:
                    continue
                pred = Q.groupby(['pref_dir', 'rbin'])['corr'].transform('mean')
                for name, y, strata in [('naive', Q['corr'], None), ('composition', pred, None),
                                        ('stratified', Q['corr'], Q['pref_dir'])]:
                    f = fit_harmonic(Q['r'], Q['theta'], y, redges, weights=Q['w'], strata=strata)
                    rows.append(dict(areapair=areapair, k=k, group=group, fit=name, session_id=ses.session_id,
                                     npairs=len(Q), a1=harmonic_surround(f, redges, 'A1'), perp=-harmonic_csi(f, redges)))
stratdf     = pd.DataFrame(rows)
stratdf.to_csv(os.path.join(savedir, 'Direction_stratified_per_session_GR.csv'), index=False)

#%% Statistics across sessions: each fit against 0, and naive - stratified (paired)
rows        = []
for (areapair, k, group), G in stratdf.groupby(['areapair', 'k', 'group'], sort=False):
    for term in terms:
        W       = G.pivot(index='session_id', columns='fit', values=term)
        W['naive - stratified'] = W['naive'] - W['stratified']
        for name in fits + ['naive - stratified']:
            v   = W[name].dropna()
            rows.append(dict(areapair=areapair, k=k, group=group, term=term, fit=name, nses=len(v), mean=v.mean(),
                             sem=v.sem(), p=stats.ttest_1samp(v, 0).pvalue))
stratstats  = pd.DataFrame(rows)
stratstats.to_csv(os.path.join(savedir, 'Direction_stratified_tests_GR.csv'), index=False)
print(stratstats.round(4).to_string(index=False))

#%% Figure: naive, composition and stratified surround terms per Δdir group (mean +- SEM over sessions; * p < 0.05)
fitcolors   = {'naive': 'k', 'composition': 'tab:orange', 'stratified': 'tab:blue'}
panels      = [(areapair, k) for k in corr_ks for areapair in areapairs]
fig, axes   = plt.subplots(len(terms), len(panels), figsize=panel_figsize(len(panels), len(terms)), sharey='row',
                           squeeze=False)
for it, (term, ylabel) in enumerate(terms.items()):
    for ip, (areapair, k) in enumerate(panels):
        ax  = axes[it, ip]
        for ifit, name in enumerate(fits):
            T   = stratstats[(stratstats['areapair'] == areapair) & (stratstats['k'] == k) &
                             (stratstats['term'] == term) & (stratstats['fit'] == name)].set_index('group')
            T   = T.reindex(list(dirgroups))
            x   = np.arange(len(dirgroups)) + (ifit - 1) * 0.22
            ax.errorbar(x, T['mean'], T['sem'], color=fitcolors[name], marker='o', ms=3, ls='none', label=name)
            for xi, m, s, p in zip(x, T['mean'], T['sem'], T['p']):
                if p < 0.05:
                    ax.text(xi, m + s, '*', ha='center', va='bottom', color=fitcolors[name])
        ax.axhline(0, color='grey', lw=0.5, ls='--')
        ax.set_xticks(range(len(dirgroups)), [g.replace(' (', '\n(') for g in dirgroups], fontsize=5)
        ax.set_title('%s %s (n=%d)' % (areapair, k, T['nses'].max()), fontsize=6)
        if ip == 0:
            ax.set_ylabel(ylabel)
        if it == len(terms) - 1:
            ax.set_xlabel('Δ pref. dir (deg)')
axes[0, 0].legend(frameon=False, fontsize=5)
fig.tight_layout()
my_savefig(fig, savedir, 'Direction_stratified_surround_terms_GR')

#%% ##############################################################################################################
# Where does the ahead / behind composition term come from (V1-PM, k0)? Candidate: a systematic V1-PM RF offset in
# azimuth plus higher correlations for neurons preferring horizontal motion. An offset puts targets ahead of sources
# preferring one horizontal direction and behind those preferring the opposite one, so this cancels unless the two
# directions differ in number of pairs, offset or correlation level.
# Composition term (A1, surround) with the correlation of each pair replaced by the mean of its |ΔRF| bin and source
#   orientation = preferred orientation (mod 180): level differences between orientations only (the candidate above)
#   direction   = preferred direction (mod 360): also level differences between opposite directions
# Also per session: mean ΔRF on the screen (target PM - source V1, + azimuth = right, + elevation = up), and per source
# preferred direction the fraction of surround pairs, their mean sin(theta) (> 0: ahead) and correlation level.
# p values: t-tests across sessions, not corrected.
# ##############################################################################################################
offgroups   = {'all': (0, 180), 'same (0-22.5)': (0, 22.5), 'opposite (157.5-180)': (157.5, 180)}
rows_a, rows_d = [], []
for ses in sessions:
    if not np.isin(['V1', 'PM'], ses.celldata['roi_name'].unique()).all():
        continue
    az, el      = (ses.celldata['rf_%s_%s' % (c, params['rf_type'])].to_numpy(float) for c in ('az', 'el'))
    P           = pd.DataFrame(extract_pairs(ses, 'V1-PM', corr_type='noise_corr', tuned_thr=params['tuned_thr'],
                                             dsi_thr=dsi_thr, dpref_field='delta_pref_dir', rmax=redges[-1]))
    P['pref_dir'] = np.mod(ses.celldata['pref_ori'].to_numpy(float), 360)[P['src']]
    P['pref_ax']  = np.mod(P['pref_dir'], 180)
    P['rbin']     = np.digitize(P['r'], redges)
    P['daz'], P['del'] = az[P['tgt']] - az[P['src']], el[P['tgt']] - el[P['src']]
    for group, (dmin, dmax) in offgroups.items():
        Q       = P[(P['dori'] >= dmin) & (P['dori'] <= dmax)]
        if len(Q) < 10 * params['min_counts']:
            continue
        U       = Q[(Q['r'] >= params['deltarf_surround'][0]) & (Q['r'] <= params['deltarf_surround'][1])]
        row     = dict(session_id=ses.session_id, group=group, npairs=len(Q), daz=U['daz'].mean(), delev=U['del'].mean(),
                       frac_azimuth=np.mean(U['daz'].abs() > U['del'].abs()))
        for name, y in [('observed', Q['corr']),
                        ('orientation', Q.groupby(['pref_ax', 'rbin'])['corr'].transform('mean')),
                        ('direction', Q.groupby(['pref_dir', 'rbin'])['corr'].transform('mean'))]:
            row['a1_' + name] = harmonic_surround(fit_harmonic(Q['r'], Q['theta'], y, redges, weights=Q['w']), redges, 'A1')
        rows_a.append(row)
        for d, G in U.groupby('pref_dir'):
            rows_d.append(dict(session_id=ses.session_id, group=group, pref_dir=d, npairs=len(G), frac_pairs=len(G) / len(U),
                               sin_theta=np.sin(G['theta']).mean(), corr=G['corr'].mean()))
offdf, dirdf = pd.DataFrame(rows_a), pd.DataFrame(rows_d)
offdf.to_csv(os.path.join(savedir, 'AheadBehind_origin_per_session_V1-PM_GR.csv'), index=False)
dirdf.to_csv(os.path.join(savedir, 'AheadBehind_origin_per_direction_V1-PM_GR.csv'), index=False)

#%% Statistics: offset, A1 predictions, and horizontal (90, 270) vs vertical (0, 180) and 90 vs 270 sources
rows        = []
for group in offgroups:
    O       = offdf[offdf['group'] == group].set_index('session_id')
    tests   = {c: O[c] for c in ['daz', 'delev', 'a1_observed', 'a1_orientation', 'a1_direction']}
    for col in ['frac_pairs', 'corr']:
        W   = dirdf[dirdf['group'] == group].pivot(index='session_id', columns='pref_dir', values=col)
        tests[col + ' horizontal - vertical'] = (W[90] + W[270] - W[0] - W[180]) / 2
        tests[col + ' 90 - 270']              = W[90] - W[270]
    for name, v in tests.items():
        v   = v.dropna()
        rows.append(dict(group=group, measure=name, nses=len(v), mean=v.mean(), sem=v.sem(), p=stats.ttest_1samp(v, 0).pvalue))
offstats    = pd.DataFrame(rows)
offstats.to_csv(os.path.join(savedir, 'AheadBehind_origin_tests_V1-PM_GR.csv'), index=False)
print(offstats.round(4).to_string(index=False))
print('surround pairs separated mainly in azimuth: %.2f' % offdf.loc[offdf['group'] == 'all', 'frac_azimuth'].mean())

#%% Figure: RF offset per session, sampling and correlation level per source preferred direction, A1 predictions
groupcolors = {'all': 'k', 'same (0-22.5)': 'tab:blue', 'opposite (157.5-180)': 'tab:orange'}
fig, axes   = plt.subplots(1, 4, figsize=panel_figsize(4, 1))
O           = offdf[offdf['group'] == 'all']
axes[0].scatter(O['daz'], O['delev'], s=8, color='grey')
axes[0].errorbar(O['daz'].mean(), O['delev'].mean(), xerr=O['daz'].sem(), yerr=O['delev'].sem(), color='k', marker='o', ms=4)
axes[0].axhline(0, color='grey', lw=0.5, ls='--')
axes[0].axvline(0, color='grey', lw=0.5, ls='--')
axes[0].set_xlabel('Mean Δ azimuth, PM - V1 (deg)')
axes[0].set_ylabel('Mean Δ elevation, PM - V1 (deg)')
axes[0].set_title('RF offset per session\n(surround pairs)', fontsize=6)
for ax, col, ylabel in [(axes[1], 'sin_theta', 'Mean sin θ (>0 ahead)'), (axes[2], 'corr', 'Noise corr. (surround)')]:
    for group, color in groupcolors.items():
        g   = dirdf[dirdf['group'] == group].groupby('pref_dir')[col]
        ax.errorbar(g.mean().index, g.mean(), g.sem(), color=color, marker='o', ms=2, label=group)
    ax.set_xticks([0, 90, 180, 270])
    ax.set_xlabel('V1 pref. direction (deg)\n(90 = right, 270 = left)')
    ax.set_ylabel(ylabel)
axes[1].axhline(0, color='grey', lw=0.5, ls='--')
axes[2].legend(frameon=False, fontsize=5, title='Δ pref. dir', title_fontsize=5, loc='lower center',
               bbox_to_anchor=(0.5, 1))
for ig, group in enumerate(offgroups):
    for ifit, (name, color) in enumerate([('observed', 'k'), ('orientation', 'tab:purple'), ('direction', 'tab:orange')]):
        T   = offstats[(offstats['group'] == group) & (offstats['measure'] == 'a1_' + name)].iloc[0]
        axes[3].errorbar(ig + (ifit - 1) * 0.22, T['mean'], T['sem'], color=color, marker='o', ms=3, ls='none',
                         label=name if ig == 0 else None)
axes[3].axhline(0, color='grey', lw=0.5, ls='--')
axes[3].set_xticks(range(len(offgroups)), [g.replace(' (', '\n(') for g in offgroups], fontsize=5)
axes[3].set_ylabel('Ahead - behind (A1, surround)')
axes[3].legend(frameon=False, fontsize=5, title='A1 observed / predicted from level per', title_fontsize=5,
               loc='lower center', bbox_to_anchor=(0.5, 1))
fig.tight_layout()
my_savefig(fig, savedir, 'AheadBehind_origin_V1-PM_GR')
