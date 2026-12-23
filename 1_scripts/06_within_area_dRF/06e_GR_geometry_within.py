# -*- coding: utf-8 -*-
"""
Tuning-dependent RF geometry of within-area noise correlations in GR sessions (V1-V1 and PM-PM); the same analysis
as 06d (SP) on gratings. Delta RF rotated by the source neuron's preferred orientation (collinear vs perpendicular
axis): 2D maps and surround CSI (collinear - perpendicular, params['deltarf_surround']) for all pairs (no delta ori
split), per delta ori (mean, fraction positive / negative), co-tuned (delta ori <= 22.5) vs orthogonal (>= 67.5)
pairs with two-sided tests, and the same for PM L2/3 vs PM L5 pairs.
Data: the GR dataset (01a: tuning, layers, RFs) with the noise correlations (per direction, then averaged) and the
pair geometry precomputed by 01b (load_pairwise). The previous version of this script (incl. the temporal binning and
tuning threshold sections) is in deprecated/05f_GR_geometry_within_old.py.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.formula.api import ols
from scipy import stats

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.loaddata.session_info import report_sessions
from rfgeometry.utils.plot_lib import * #get all the fixed color schemes
from rfgeometry.utils.corr_lib import *
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir = pipeline_dir('06e_GR_geometry_within','out')

#%% Load the GR dataset (01a: drift sessions excluded, tuning and layers assigned) and the noise correlations and
# pair geometry (01b). bin_corr_deltarf_ses takes the RFs from celldata and needs distmat_xy and delta_pref.
sessions, nSessions = load_dataset('dataset_GR_%s_2_all' % params['calciumversion'])
sessions            = load_pairwise(sessions, protocol='GR', corr_fields=[params['corr_type']],
                                    pair_fields=['delta_pref', 'distmat_xy'])
report_sessions(sessions)


#%% Pair selection shared by the sections below: within-area pairs, RF fit r2, noise level and tuning filters.
areapairs           = ['V1-V1', 'PM-PM']
layerpairs          = ' '
projpairs           = ' '

deltaoris           = np.unique(sessions[0].delta_pref[~np.isnan(sessions[0].delta_pref)])
params['tuned_thr'] = 0.025
# params['tuned_thr'] = 50
binkwargs   = dict(areapairs=areapairs, layerpairs=layerpairs, projpairs=projpairs, corr_type=params['corr_type'],
                   binresolution=params['binresolution'], rotate_prefori=params['rotate_prefori'], r2_thr=params['r2_thr'],
                   rf_type=params['rf_type'], tuned_thr=params['tuned_thr'])
# One call per statistic: mean correlation, fraction of significantly positive / negative pairs.
statistics  = {'mean': dict(method='mean', filtersign=None),
               'posf': dict(method='frac', filtersign='pos'),
               'negf': dict(method='frac', filtersign='neg')}


#%% ##############################################################################################################
# Rotated delta RF maps, all pairs (no delta ori split)
# ##############################################################################################################
# delta RF rotated by the preferred orientation of the source neuron, all target neurons whatever their tuning: is the
# correlation of a neuron with its surround higher along its own preferred orientation (collinear) than
# perpendicular to it, regardless of the tuning of the other neuron? (From the old all-pairs section of 05f, now deprecated/05f_GR_geometry_within_old.py.)
# Output order of bin_corr_deltarf_ses: bincenters_2d, bin_2d, bin_2d_count, bin_dist, bin_dist_count, bincenters_dist,
# bin_angle_cent, bin_angle_cent_count, bin_angle_surr, bin_angle_surr_count, bincenters_angle
res_all     = bin_corr_deltarf_ses(sessions, deltaori=None, method='mean', **binkwargs)
bincenters_2d, bincenters_angle = res_all[0], res_all[10]
# surround CSI per session (collinear - perpendicular, mean correlation): (sessions, areapairs, 1, 1)
csi_all     = collinear_selectivity_index(res_all[8], bincenters_angle, res_all[9], axis=1)

fig = plot_2D_mean_corr_dori(res_all[1][None], res_all[2][None], bincenters_2d, [None], areapairs=areapairs,
                             layerpairs=layerpairs, projpairs=projpairs, centerthr=params['centerthr'],
                             min_counts=params['min_counts'], gaussian_sigma=params['gaussian_sigma'], cmap='magma')
for iap, areapair in enumerate(areapairs):
    c       = csi_all[:, iap, 0, 0]
    c       = c[~np.isnan(c)]
    _, p    = stats.ttest_1samp(c, 0)
    fig.axes[iap].set_title('%s (n=%d)\nCSI %.4f +- %.4f, p=%.3f' % (areapair, len(c), c.mean(), stats.sem(c), p),
                            fontsize=6, color=fig.axes[iap].title.get_color())
    print('%s all pairs (n=%d sessions): surround CSI %.4f +- %.4f, p=%.3f (two-sided)'
          % (areapair, len(c), c.mean(), stats.sem(c), p))
my_savefig(fig, savedir, 'Rotated_DeltaRF_2D_allpairs_areas_%s_mean_GR' % params['corr_type'])


#%% ##############################################################################################################
# Rotated delta RF maps per delta preferred orientation
# ##############################################################################################################
# All delta oris binned in one pass: arrays (deltaoris, sessions, bins..., areapairs, layerpairs, projpairs).
res         = {stat: bin_corr_deltarf_ses(sessions, deltaoris=deltaoris, **binkwargs, **kw)
               for stat, kw in statistics.items()}

# Output order of bin_corr_deltarf_ses: bincenters_2d, bin_2d, bin_2d_count, bin_dist, bin_dist_count, bincenters_dist,
# bin_angle_cent, bin_angle_cent_count, bin_angle_surr, bin_angle_surr_count, bincenters_angle
stack = lambda stat, i: res[stat][i]
bincenters_2d, bincenters_dist, bincenters_angle = [res['mean'][i] for i in (0, 5, 10)]

bin_2d_mean_oris_ses,         bin_2d_count_oris_ses         = stack('mean', 1), stack('mean', 2)
bin_dist_mean_oris_ses,       bin_dist_count_oris_ses       = stack('mean', 3), stack('mean', 4)
bin_angle_cent_mean_oris_ses, bin_angle_cent_count_oris_ses = stack('mean', 6), stack('mean', 7)
bin_angle_surr_mean_oris_ses, bin_angle_surr_count_oris_ses = stack('mean', 8), stack('mean', 9)

bin_2d_posf_oris_ses,  bin_dist_posf_oris_ses  = stack('posf', 1), stack('posf', 3)
bin_angle_cent_posf_oris_ses, bin_angle_surr_posf_oris_ses = stack('posf', 6), stack('posf', 8)
bin_2d_negf_oris_ses,  bin_dist_negf_oris_ses  = stack('negf', 1), stack('negf', 3)
bin_angle_cent_negf_oris_ses, bin_angle_surr_negf_oris_ses = stack('negf', 6), stack('negf', 8)

#%% Show spatial maps per delta ori for the mean correlation
fig = plot_2D_mean_corr_dori(bin_2d_mean_oris_ses,bin_2d_count_oris_ses,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=params['centerthr'],min_counts=params['min_counts'],gaussian_sigma=params['gaussian_sigma'],cmap='magma')
my_savefig(fig,savedir,'Collinear_DeltaRF_2D_areas_%s_mean_GR' % (params['corr_type']))

#%% Show spatial maps per delta ori for the mean correlation
fig = plot_2D_mean_corr_dori(bin_2d_posf_oris_ses,bin_2d_count_oris_ses,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=params['centerthr'],min_counts=params['min_counts'],gaussian_sigma=params['gaussian_sigma'],cmap=cm_red)
my_savefig(fig,savedir,'Collinear_DeltaRF_2D_areas_%s_posf_GR' % (params['corr_type']))

#%% Show spatial maps per delta ori for the mean correlation
fig = plot_2D_mean_corr_dori(bin_2d_negf_oris_ses,bin_2d_count_oris_ses,bincenters_2d,deltaoris,areapairs=areapairs,layerpairs=layerpairs,
                        projpairs=projpairs,centerthr=params['centerthr'],gaussian_sigma=params['gaussian_sigma'],cmap=cm_blue)
my_savefig(fig,savedir,'Collinear_DeltaRF_2D_areas_%s_negf_GR' % (params['corr_type']))

#%% Compute collinear selectivity index:
csi_surr_mean_oris =  collinear_selectivity_index(bin_angle_surr_mean_oris_ses,bincenters_angle,bin_angle_surr_count_oris_ses,axis=2)
csi_surr_posf_oris =  collinear_selectivity_index(bin_angle_surr_posf_oris_ses,bincenters_angle,bin_angle_surr_count_oris_ses,axis=2)
csi_surr_negf_oris =  collinear_selectivity_index(bin_angle_surr_negf_oris_ses,bincenters_angle,bin_angle_surr_count_oris_ses,axis=2)

# Plot the CSI values as function of delta ori for the three different areapairs
fig = plot_csi_mean_deltaori_areas_ses(csi_surr_mean_oris,deltaoris,areapairs)
my_savefig(fig,savedir,'Collinear_CSI_mean_Surr_areas_%s_GR' % (params['corr_type']))
# fig = plot_csi_frac_deltaori_areas_ses(csi_surr_posf_oris,csi_surr_negf_oris,deltaoris,areapairs)
# my_savefig(fig,savedir,'Collinear_CSI_frac_Surr_areas_%s_GR' % (params['corr_type']))

#%% ##############################################################################################################
# Harmonic decomposition of the rotated delta RF maps per Δori (rfgeometry.utils.geom_lib; validated on model maps
# in 06c): per session, area pair and Δori, corr = ring(r) + A2(r) cos 2theta + B2(r) sin 2theta + A1(r) sin theta
# fitted on the individual pairs per 5 deg |delta RF| bin (same pair filters and rotation as the maps above), so the
# angular terms are estimated at matched |delta RF| and not biased by uneven delta RF sampling. A2 > 0: collinear >
# perpendicular (4/pi * surround A2 = the sector CSI at matched |delta RF|); B2: oblique, a control (~0); A1 > 0: ahead >
# behind along the source's motion axis. Surround terms tested against 0 across sessions (one-sample t-tests, corrected
# over Δori x terms with params['multcomp_method']).
# Within area each pair enters twice (both neurons as source, weight 1/2): A2 and B2 are damped by cos(delta ori) and are
# 0 by construction at delta ori 90.
# ##############################################################################################################
from rfgeometry.utils.geom_lib import (fit_harmonic_sessions, harmonic_surround_tests, plot_harmonic_maps,
                                       plot_harmonic_vs_sector, plot_harmonic_profile)

redges      = np.arange(0, 55, 5)
hres        = fit_harmonic_sessions(sessions, areapairs, deltaoris, redges, bincenters_2d=bincenters_2d,
                                    corr_type=params['corr_type'], rf_type=params['rf_type'], r2_thr=params['r2_thr'],
                                    tuned_thr=params['tuned_thr'])
pcorr       = harmonic_surround_tests(hres, areapairs, deltaoris)

#%% Harmonic (matched |delta RF|) vs sector CSI per Δori, and the other surround terms
fig = plot_harmonic_vs_sector(csi_surr_mean_oris[:, :, :, 0, 0], hres, deltaoris, areapairs, dlabel='Δ pref ori (deg)')
my_savefig(fig, savedir, 'Harmonic_CSI_vs_sector_deltaori_%s_GR' % params['corr_type'])

#%% A2(r) per Δori: where in |delta RF| the collinear / perpendicular structure lies
fig = plot_harmonic_profile(hres, redges, deltaoris, areapairs, term='A2', dlabel='Δori')
my_savefig(fig, savedir, 'Harmonic_A2_profile_deltaori_%s_GR' % params['corr_type'])

#%% Observed vs harmonic-fitted maps per Δori, ring and angular coefficients vs |delta RF| (asterisks: surround tests)
for iap, areapair in enumerate(areapairs):
    fig = plot_harmonic_maps(hres, bin_2d_mean_oris_ses[..., 0, 0], bin_2d_count_oris_ses[..., 0, 0], bincenters_2d, redges, deltaoris, iap, areapair,
                             pcorr=pcorr, dlabel='Δori')
    my_savefig(fig, savedir, 'Harmonic_maps_deltaori_%s_%s_GR' % (areapair, params['corr_type']))

#%% Co-tuned vs orthogonally tuned pairs: surround CSI (collinear - perpendicular, mean correlation) per session for
# pairs with delta ori <= 22.5 (co-tuned) and >= 67.5 deg (orthogonal), pairs pooled within each range. Hypothesis
# (association field): co-tuned pairs are more correlated along the collinear axis. Two-sided tests across sessions
# (GR shows the opposite, orthogonal > collinear): co-tuned CSI != 0 (one-sample t-test), co-tuned vs orthogonal
# CSI (paired t-test).
dori_groups = {'co-tuned': [0, 22.5], 'orthogonal': [67.5, 90]}

res_grp     = bin_corr_deltarf_ses(sessions, deltaoris=list(dori_groups.values()), method='mean', **binkwargs)
csi_grp     = collinear_selectivity_index(res_grp[8], bincenters_angle, res_grp[9], axis=2)  # (groups, sessions, areapairs, 1, 1)
fig, csi_cotuned = plot_csi_cotuned_orthogonal(csi_grp[:, :, :, 0, 0], sessions, areapairs, get_clr_area_pairs(areapairs), dori_groups)
csi_cotuned.to_csv(os.path.join(savedir, 'CSI_cotuned_orthogonal_%s_GR.csv' % params['corr_type']), index=False)
my_savefig(fig, savedir, 'Collinear_CSI_cotuned_orthogonal_%s_GR' % params['corr_type'])


#%% ##############################################################################################################
# PM L2/3 vs PM L5: rotated delta RF maps and surround CSI per delta ori, within-layer PM pairs
# ##############################################################################################################
layerpairs_PM   = ['L2/3-L2/3', 'L5-L5']
binkwargs_PM    = {**binkwargs, 'areapairs': ['PM-PM'], 'layerpairs': layerpairs_PM}
res_PM          = {stat: bin_corr_deltarf_ses(sessions, deltaoris=deltaoris, **binkwargs_PM, **kw)
                   for stat, kw in statistics.items()}
cmaps           = {'mean': 'magma', 'posf': cm_red, 'negf': cm_blue}
for ilp, layerpair in enumerate(layerpairs_PM):
    lname = 'PM%s' % layerpair.split('-')[0].replace('/', '')
    for stat in statistics:
        fig = plot_2D_mean_corr_dori(res_PM[stat][1], res_PM['mean'][2], bincenters_2d, deltaoris, areapairs=['PM-PM'],
                                     layerpairs=layerpairs_PM, projpairs=projpairs, ilp=ilp, centerthr=params['centerthr'],
                                     min_counts=params['min_counts'], gaussian_sigma=params['gaussian_sigma'], cmap=cmaps[stat])
        fig.suptitle('PM %s pairs' % layerpair)
        my_savefig(fig, savedir, 'Collinear_DeltaRF_2D_%s_%s_%s_GR' % (lname, params['corr_type'], stat))

    csi_PM = collinear_selectivity_index(res_PM['mean'][8], bincenters_angle, res_PM['mean'][9], axis=2)
    fig = plot_csi_mean_deltaori_areas_ses(csi_PM, deltaoris, ['PM-PM'], ilp=ilp)
    fig.suptitle('PM %s pairs' % layerpair)
    my_savefig(fig, savedir, 'Collinear_CSI_mean_Surr_%s_%s_GR' % (lname, params['corr_type']))

#%% PM L2/3 vs PM L5: co-tuned vs orthogonal surround CSI (two-sided tests as above)
res_grp_PM  = bin_corr_deltarf_ses(sessions, deltaoris=list(dori_groups.values()), method='mean', **binkwargs_PM)
csi_grp_PM  = collinear_selectivity_index(res_grp_PM[8], bincenters_angle, res_grp_PM[9], axis=2)  # (groups, sessions, 1, layerpairs, 1)
fig, csi_cotuned_PM = plot_csi_cotuned_orthogonal(csi_grp_PM[:, :, 0, :, 0], sessions,
                                                  ['PM %s' % lp for lp in layerpairs_PM], [get_clr_area_pairs(['PM-PM'])] * 2, dori_groups)
csi_cotuned_PM.to_csv(os.path.join(savedir, 'CSI_cotuned_orthogonal_PMlayers_%s_GR.csv' % params['corr_type']), index=False)
my_savefig(fig, savedir, 'Collinear_CSI_cotuned_orthogonal_PMlayers_%s_GR' % params['corr_type'])


#%% ##############################################################################################################
# FA mode 1 removed (k = 1) vs not (k = 0): rotated ΔRF maps per Δori and the harmonic surround terms
# ##############################################################################################################
# noise_corr (k = 0) vs noise_corr_FA (k = 1: first FA factor removed per area and stimulus direction, 01b), same pairs
# and filters as above. Rows per area: k = 0, k = 1 (color scale shared within a row, across Δori) and k0 - k1 (the
# part of the map carried by the first FA mode). The eye-movement control (06n) suggested that the iso-tuned
# perpendicular enhancement of the k = 0 maps disappears at k = 1.
from rfgeometry.utils.geom_lib import fit_harmonic_sessions

sessions    = load_pairwise(sessions, protocol='GR', corr_fields=['noise_corr_FA'], pair_fields=[], delta_pref=False)
KVARS       = {'k0': params['corr_type'], 'k1': 'noise_corr_FA'}
res_k       = {k: bin_corr_deltarf_ses(sessions, deltaoris=deltaoris, method='mean', **{**binkwargs, 'corr_type': cv})
               for k, cv in KVARS.items()}
hres_k      = {k: fit_harmonic_sessions(sessions, areapairs, deltaoris, np.arange(0, 55, 5), corr_type=cv,
                                        rf_type=params['rf_type'], r2_thr=params['r2_thr'], tuned_thr=params['tuned_thr'])
               for k, cv in KVARS.items()}

#%% Maps: per area pair, rows = k0, k1, k0 - k1; columns = Δori
bc          = res_k['k0'][0]
X, Y        = np.meshgrid(bc, bc)
for iap, areapair in enumerate(areapairs):
    fig, axes = plt.subplots(3, len(deltaoris), figsize=panel_figsize(len(deltaoris), 3), squeeze=False)
    data    = {}
    for k in KVARS:
        data[k] = [session_mean_map(res_k[k][1][io, :, :, :, iap, 0, 0], res_k[k][2][io, :, :, :, iap, 0, 0],
                                    min_counts=params['min_counts'], gaussian_sigma=params['gaussian_sigma'])[0]
                   for io in range(len(deltaoris))]
    data['k0 - k1'] = [a - b for a, b in zip(data['k0'], data['k1'])]
    for row, (k, cmap) in enumerate([('k0', 'magma'), ('k1', 'magma'), ('k0 - k1', 'magma')]):
        allv    = np.concatenate([m[np.isfinite(m)] for m in data[k]])
        vmin, vmax = np.percentile(allv, [2, 98])
        for io, dori in enumerate(deltaoris):
            ax  = axes[row, io]
            pc  = ax.pcolor(X, Y, data[k][io], vmin=vmin, vmax=vmax, cmap=cmap)
            ax.set_facecolor('grey')
            ax.set_xlim(-50, 50)
            ax.set_ylim(-50, 50)
            ax.set_aspect('equal')
            for rr in params['deltarf_surround']:
                ax.add_patch(plt.Circle((0, 0), rr, color='white', fill=False, linestyle='--', linewidth=0.4))
            ax.set_title('%s, Δori %g' % (k, dori), fontsize=6)
            if io == 0:
                ax.set_ylabel(u'Δ deg motion axis')
            if row == 2:
                ax.set_xlabel(u'Δ deg collinear')
        fig.colorbar(pc, ax=axes[row, -1], fraction=0.046)
    fig.suptitle('%s GR noise correlations: k = 0 vs k = 1 FA mode removed (n=%d sessions)' % (areapair, len(sessions)),
                 fontsize=7)
    fig.tight_layout()
    my_savefig(fig, savedir, 'Rotated_DeltaRF_2D_deltaori_k0_vs_k1_%s_GR' % areapair)

#%% Harmonic surround terms vs Δori for k0 and k1 (mean +- SEM over sessions): perpendicular enhancement (-4/π A2),
# ahead/behind (A1), and the ring at the center (0-5 deg) and in the surround, the latter to compare with the size of
# the angular terms
rc          = np.arange(2.5, 50, 5)
surr        = (rc >= params['deltarf_surround'][0]) & (rc <= params['deltarf_surround'][1])
HT          = {'perp. - coll.\n(-4/π A2, surround)': lambda h: -h['csi'],
               'ahead - behind\n(A1, surround)':     lambda h: h['a1'],
               'ring, 0-5 deg':                     lambda h: h['fit']['ring'][:, :, 0, :],
               'ring, surround':                    lambda h: np.nanmean(h['fit']['ring'][:, :, surr, :], axis=2)}
fig, axes   = plt.subplots(len(areapairs), len(HT), figsize=panel_figsize(len(HT), len(areapairs)), squeeze=False)
for iap, areapair in enumerate(areapairs):
    for it, (lab, fn) in enumerate(HT.items()):
        ax  = axes[iap, it]
        for k, clr in (('k0', 'grey'), ('k1', 'k')):
            v   = fn(hres_k[k])[:, :, iap]                      # (deltaoris, sessions)
            ax.errorbar(deltaoris, np.nanmean(v, 1), yerr=stats.sem(v, 1, nan_policy='omit'), color=clr, marker='o',
                        markersize=3, capsize=2, label=k)
            p   = stats.ttest_1samp(v, 0, axis=1, nan_policy='omit')[1]
            for x, m, pp in zip(deltaoris, np.nanmean(v, 1), p):
                if pp < 0.05 and it < 2:
                    ax.text(x, m, '*', color=clr, ha='center', va='bottom')
        ax.axhline(0, color='k', linewidth=0.4, linestyle=':')
        ax.set_xticks(deltaoris)
        ax.set_xlabel('Δ pref. ori (deg)')
        ax.set_title('%s: %s' % (areapair, lab.split('\n')[0]), fontsize=6, color=get_clr_area_pairs([areapair]))
        ax.set_ylabel(lab)
axes[0, 0].legend(frameon=False, fontsize=5)
fig.tight_layout()
my_savefig(fig, savedir, 'Harmonic_terms_k0_vs_k1_GR')
