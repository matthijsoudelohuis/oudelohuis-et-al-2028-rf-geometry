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
(center and surround) and the surround CSI (collinear - perpendicular).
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

