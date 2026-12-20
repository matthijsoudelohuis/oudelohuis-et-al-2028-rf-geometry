# -*- coding: utf-8 -*-
"""
Tuning-dependent anatomical geometry of within-area correlations (V1-V1, PM-PM): the ΔXY counterpart of the rotated
ΔRF maps of 06d (SP) and 06e (GR). The anatomical offset between two neurons in the imaging plane (ΔXY, um, target
minus source) is rotated by the source neuron's preferred orientation, exactly as ΔRF is in 06d/06e
(bin_corr_deltarf_ses(space='xy')), so the map's x axis is 'collinear' and its y axis 'perpendicular' to the
source's preferred orientation, here in cortical coordinates. Surround CSI = collinear - perpendicular in the surround
annulus (SURROUND, um; 90 deg angular bins), per session, then mean +- SEM / t-test across sessions.
Correlations with the first FA factor removed per area, k = 1, pooled (one FA over the whole session, one set of
loadings): SP trace correlations (trace_corr_FA from 01b: FA on the binned traces, already pooled); GR noise
correlations with k1 pooled over directions (06o's 'k1_pooled': residuals per direction, one FA per area on all
directions together, then standardized per direction and correlated over the pooled trials; computed here with the
same per-pair significance test as 01b, corrsign_lib.signed_logp_matrix, and cached in store/). 01b's noise_corr_FA
fits the FA per direction instead (December 2026: changed to pooled here). Fractions of significantly positive /
negative pairs from the per-pair test of the same correlations (two-sided alpha params['corr_thr']).
Spatial binning as in the ΔXY profiles of 05b: 25 um bins, pairs closer than params['min_dist'] left out, center
0-100 um; surround 100-300 um (covers the peak of the fraction of negative pairs, 150-400 um in 05b). All neurons (no RF filter: ΔXY needs no RF), tuned neurons
only (tuning_var above TUNED_THR, as in 06d/06e), because the rotation needs a preferred orientation.

Caveat: unlike ΔRF, the cortical axes have no fixed relation to the visual axes (the retinotopic map is rotated
relative to the imaging field and mirror-reversed between V1 and PM; xloc is the image row and yloc the column, see
bin_corr_deltarf_ses). A collinear/perpendicular difference in ΔXY therefore means "correlations depend on the cortical
direction relative to the preferred orientation", not a visual association field. The preferred-orientation shuffle
(pref_ori permuted across neurons within an area, NSHUF times) is the null for anisotropy that does not depend on
the neuron's tuning (e.g. a cortical axis along which all correlations are higher, combined with an uneven
distribution of preferred orientations).
"""

#%% ###################################################
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.loaddata.session_info import report_sessions
from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.corr_lib import *
from rfgeometry.utils.corrsign_lib import standardize_rows, signed_logp_matrix
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

savedir     = pipeline_dir('05c_geometry_dxy', 'out')
resultdir   = pipeline_dir('05c_geometry_dxy', 'store')

PROTOCOLS   = ['SP', 'GR']
CORR_FIELD  = {'SP': 'trace_corr_FA', 'GR': 'noise_corr_k1pooled'}   # k = 1 FA factor removed per area, pooled
TUNED_THR   = {'SP': 0.05, 'GR': 0.025}     # local override of params['tuned_thr'] (tuning_var, as 06d / 06e)
areapairs   = ['V1-V1', 'PM-PM']
layerpairs  = ' '
projpairs   = ' '
XY_RES      = 25                # um, bin size of the maps (the 05b ΔXY bins)
XY_LIM      = 300               # um, extent of the maps (+-)
CENTER      = (0, 100)          # um, angular center bins
SURROUND    = (100, 300)        # um, angular surround bins (CSI)
NSHUF       = 20                # preferred-orientation shuffles for the null of the all-pairs CSI
dori_groups = {'co-tuned': [0, 22.5], 'orthogonal': [67.5, 90]}
statistics  = {'mean': dict(method='mean', filtersign=None),
               'posf': dict(method='frac', filtersign='pos'),
               'negf': dict(method='frac', filtersign='neg')}
cmaps       = {'mean': 'magma', 'posf': cm_red, 'negf': cm_blue}
statlabels  = {'mean': 'mean corr.', 'posf': 'frac. sig. pos.', 'negf': 'frac. sig. neg.'}
mapkw       = dict(areapairs=areapairs, layerpairs=layerpairs, projpairs=projpairs, centerthr=SURROUND[0],
                   min_counts=params['min_counts'], gaussian_sigma=params['gaussian_sigma'], lim=XY_LIM, unit='um')
# bin_corr_deltarf_ses output: bincenters_2d, bin_2d, bin_2d_count, bin_dist, bin_dist_count, bincenters_dist,
# bin_angle_cent, bin_angle_cent_count, bin_angle_surr, bin_angle_surr_count, bincenters_angle


def noise_corr_k1pooled(ses):
    """GR noise correlations with the first FA factor removed per area from the residuals of all directions together
    (one set of loadings; as corr_lib.compute_noise_corr_fa(fa_scope='pooled')), standardized per direction and
    correlated over the pooled trials (= the mean of the per-direction correlations for equal trials per direction),
    plus the signed -log10 p of each pair (corrsign_lib.signed_logp_matrix, dof = trials - directions, as 01b).
    Directions with < params['noise_min_trials'] trials are dropped. Returns (corr float32, logp float16), N x N."""
    X       = np.asarray(ses.respmat, dtype=float)
    cond    = ses.trialdata['Orientation'].to_numpy()
    areas   = ses.celldata['roi_name'].to_numpy()
    conds   = [c for c in np.unique(cond) if (cond == c).sum() >= params['noise_min_trials']]
    idx     = [np.where(cond == c)[0] for c in conds]
    R       = np.concatenate([X[:, i] - X[:, i].mean(axis=1, keepdims=True) for i in idx], axis=1)
    R       = remove_fa_mode(R, areas, n_components=1)
    bounds  = np.cumsum([0] + [len(i) for i in idx])
    Z       = np.concatenate([standardize_rows(R[:, a:b]) for a, b in zip(bounds[:-1], bounds[1:])], axis=1)
    logp, r = signed_logp_matrix(Z, Z.shape[1] - len(conds))
    np.fill_diagonal(r, np.nan)
    return r.astype(np.float32), logp


def load_sessions(protocol):
    """Dataset with the k = 1 correlations (and their significance), delta pref and anatomical distance (01b; GR:
    the pooled k = 1 noise correlations computed here, cached in store/)."""
    sessions, _ = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
    if protocol == 'SP':        # tuning from the same-day GR session only (GN: 3 orientations)
        sessions = [ses for ses in sessions if ses.sessiondata['tuning_protocol'][0] == 'GR']
    for ses in sessions:
        if hasattr(ses, 'calciumdata'):
            del ses.calciumdata
    corr_fields = [CORR_FIELD[protocol]] if protocol == 'SP' else []
    sessions = load_pairwise(sessions, protocol=protocol, corr_fields=corr_fields,
                             pair_fields=['delta_pref', 'distmat_xy'], sign=protocol == 'SP')
    if protocol == 'GR':
        for ses in sessions:
            fn  = os.path.join(resultdir, '%s_noise_corr_k1pooled_%s.npz' % (ses.session_id, params['calciumversion']))
            if not os.path.exists(fn):
                r, logp = noise_corr_k1pooled(ses)
                np.savez(fn, corr=r, logp=logp)
            d   = np.load(fn)
            ses.noise_corr_k1pooled, ses.noise_corr_k1pooled_logp = d['corr'], d['logp']
            del ses.respmat
            print(ses.session_id, 'k1 pooled mean corr %.4f' % np.nanmean(ses.noise_corr_k1pooled))
    report_sessions(sessions)
    return sessions


#%% Bin per protocol: all pairs (observed and preferred-orientation shuffles), per delta ori, co-tuned vs orthogonal
results = {}
for protocol in PROTOCOLS:
    sessions    = load_sessions(protocol)
    binkwargs   = dict(areapairs=areapairs, layerpairs=layerpairs, projpairs=projpairs, corr_type=CORR_FIELD[protocol],
                       space='xy', binresolution=XY_RES, binlim=XY_LIM, center=CENTER, surround=SURROUND,
                       rotate_prefori=True, tuned_thr=TUNED_THR[protocol])
    deltaoris   = np.unique(sessions[0].delta_pref[~np.isnan(sessions[0].delta_pref)])
    r           = dict(session_ids=[ses.session_id for ses in sessions], deltaoris=deltaoris)
    for stat, kw in statistics.items():
        r['all', stat]  = bin_corr_deltarf_ses(sessions, deltaori=None, **binkwargs, **kw)
        r['dori', stat] = bin_corr_deltarf_ses(sessions, deltaoris=deltaoris, **binkwargs, **kw)
    r['grp']    = bin_corr_deltarf_ses(sessions, deltaoris=list(dori_groups.values()), method='mean', **binkwargs)
    np.random.seed(0)
    r['shuf']   = [bin_corr_deltarf_ses(sessions, deltaori=None, method='mean', shufflefield='pref_ori', **binkwargs)[8:10]
                   for _ in range(NSHUF)]
    results[protocol] = r
    del sessions

with open(os.path.join(resultdir, 'geometry_dxy.pkl'), 'wb') as fh:
    pickle.dump(results, fh)


#%% Or load the stored binned maps instead of recomputing
with open(os.path.join(resultdir, 'geometry_dxy.pkl'), 'rb') as fh:
    results = pickle.load(fh)


#%% All pairs: rotated ΔXY maps of the mean correlation and the fractions of significantly positive / negative pairs,
# with the surround CSI (collinear - perpendicular) per session in the titles (one-sample t-test against 0)
csi_rows = []
for protocol, r in results.items():
    bincenters_2d, bincenters_angle = r['all', 'mean'][0], r['all', 'mean'][10]
    for stat in statistics:
        res     = r['all', stat]
        csi     = collinear_selectivity_index(res[8], bincenters_angle, r['all', 'mean'][9], axis=1)   # (ses, ap, 1, 1)
        fig     = plot_2D_mean_corr_dori(res[1][None], r['all', 'mean'][2][None], bincenters_2d, [None], cmap=cmaps[stat],
                                         **mapkw)
        for iap, areapair in enumerate(areapairs):
            c       = csi[:, iap, 0, 0]
            ok      = ~np.isnan(c)
            _, p    = stats.ttest_1samp(c[ok], 0)
            fig.axes[iap].set_title('%s (n=%d)\nCSI %.4f +- %.4f, p=%.3f' % (areapair, ok.sum(), np.nanmean(c),
                                    stats.sem(c[ok]), p), fontsize=6, color=fig.axes[iap].title.get_color())
            csi_rows += [dict(protocol=protocol, statistic=stat, areapair=areapair, session_id=sid, csi=c[i])
                         for i, sid in enumerate(r['session_ids'])]
        fig.suptitle('%s %s, %s' % (protocol, CORR_FIELD[protocol], statlabels[stat]), fontsize=7)
        fig.tight_layout()
        my_savefig(fig, savedir, 'Rotated_DeltaXY_2D_allpairs_%s_%s_%s' % (stat, CORR_FIELD[protocol], protocol))
csi_all = pd.DataFrame(csi_rows)
csi_all.to_csv(os.path.join(savedir, 'CSI_dxy_allpairs.csv'), index=False)
print(csi_all.groupby(['protocol', 'statistic', 'areapair'])['csi'].agg(['mean', 'sem', 'count']).round(5))


#%% All pairs, mean correlation: observed surround CSI vs the preferred-orientation shuffle null (per session the
# mean CSI over NSHUF shuffles); paired t-test across sessions
fig, axes = plt.subplots(len(PROTOCOLS), len(areapairs), figsize=panel_figsize(len(areapairs), len(PROTOCOLS)),
                         squeeze=False, sharey='row')
null_rows = []
for ip, (protocol, r) in enumerate(results.items()):
    bincenters_angle = r['all', 'mean'][10]
    obs     = collinear_selectivity_index(r['all', 'mean'][8], bincenters_angle, r['all', 'mean'][9], axis=1)[..., 0, 0]
    null    = np.stack([collinear_selectivity_index(s[0], bincenters_angle, s[1], axis=1)[..., 0, 0] for s in r['shuf']])
    nullm   = np.nanmean(null, axis=0)
    for iap, areapair in enumerate(areapairs):
        ax      = axes[ip, iap]
        o, n    = obs[:, iap], nullm[:, iap]
        ok      = np.isfinite(o) & np.isfinite(n)
        t, p    = stats.ttest_rel(o[ok], n[ok])
        ax.plot(np.tile([0, 1], (ok.sum(), 1)).T, np.vstack((n[ok], o[ok])), color='grey', linewidth=0.4, alpha=0.6)
        ax.errorbar([0, 1], [n[ok].mean(), o[ok].mean()], yerr=[stats.sem(n[ok]), stats.sem(o[ok])], color='k',
                    marker='o', markersize=3, capsize=2)
        ax.axhline(0, color='k', linestyle=':', linewidth=0.5)
        ax.set_xticks([0, 1], ['shuffle', 'observed'])
        ax.set_xlim(-0.4, 1.4)
        ax.set_title('%s %s (n=%d)\nobs - shuf %.4f, p=%.3f' % (protocol, areapair, ok.sum(), np.mean(o[ok] - n[ok]), p),
                     fontsize=6, color=get_clr_area_pairs([areapair]))
        if iap == 0:
            ax.set_ylabel('Collinear - perpendicular\n(mean corr., surround)')
        null_rows.append(dict(protocol=protocol, areapair=areapair, nses=ok.sum(), csi_obs=o[ok].mean(),
                              csi_shuf=n[ok].mean(), obs_minus_shuf=np.mean(o[ok] - n[ok]), t=t, p=p))
fig.tight_layout()
my_savefig(fig, savedir, 'CSI_dxy_allpairs_vs_prefori_shuffle')
null_table = pd.DataFrame(null_rows)
null_table.to_csv(os.path.join(savedir, 'CSI_dxy_allpairs_vs_prefori_shuffle.csv'), index=False)
print(null_table.round(5).to_string(index=False))


#%% Per delta ori: rotated ΔXY maps (mean, fraction positive, fraction negative) and the surround CSI vs delta ori
for protocol, r in results.items():
    bincenters_2d, bincenters_angle, deltaoris = r['dori', 'mean'][0], r['dori', 'mean'][10], r['deltaoris']
    count_2d, count_surr = r['dori', 'mean'][2], r['dori', 'mean'][9]
    for stat in statistics:
        fig = plot_2D_mean_corr_dori(r['dori', stat][1], count_2d, bincenters_2d, deltaoris, cmap=cmaps[stat], **mapkw)
        fig.suptitle('%s %s, %s' % (protocol, CORR_FIELD[protocol], statlabels[stat]), fontsize=7)
        my_savefig(fig, savedir, 'Rotated_DeltaXY_2D_deltaori_%s_%s_%s' % (stat, CORR_FIELD[protocol], protocol))

    csi     = {stat: collinear_selectivity_index(r['dori', stat][8], bincenters_angle, count_surr, axis=2)
               for stat in statistics}
    fig     = plot_csi_mean_deltaori_areas_ses(csi['mean'], deltaoris, areapairs)
    fig.suptitle('%s %s, surround %d-%d um' % (protocol, CORR_FIELD[protocol], *SURROUND), fontsize=7)
    my_savefig(fig, savedir, 'CSI_dxy_mean_deltaori_%s_%s' % (CORR_FIELD[protocol], protocol))
    fig     = plot_csi_frac_deltaori_areas_ses(csi['posf'], csi['negf'], deltaoris, areapairs)
    fig.suptitle('%s %s, surround %d-%d um' % (protocol, CORR_FIELD[protocol], *SURROUND), fontsize=7)
    my_savefig(fig, savedir, 'CSI_dxy_frac_deltaori_%s_%s' % (CORR_FIELD[protocol], protocol))


#%% Co-tuned (delta ori <= 22.5) vs orthogonal (>= 67.5) pairs: surround CSI of the mean correlation, two-sided tests
# (each group != 0, co-tuned vs orthogonal paired)
for protocol, r in results.items():
    class _Ses:     # plot_csi_cotuned_orthogonal only needs session_id
        def __init__(self, sid): self.session_id = sid
    res_grp = r['grp']
    csi_grp = collinear_selectivity_index(res_grp[8], res_grp[10], res_grp[9], axis=2)   # (groups, ses, ap, 1, 1)
    fig, tab = plot_csi_cotuned_orthogonal(csi_grp[:, :, :, 0, 0], [_Ses(s) for s in r['session_ids']], areapairs,
                                           get_clr_area_pairs(areapairs), dori_groups)
    fig.suptitle('%s %s, surround %d-%d um' % (protocol, CORR_FIELD[protocol], *SURROUND), fontsize=7)
    tab.to_csv(os.path.join(savedir, 'CSI_dxy_cotuned_orthogonal_%s_%s.csv' % (CORR_FIELD[protocol], protocol)), index=False)
    my_savefig(fig, savedir, 'CSI_dxy_cotuned_orthogonal_%s_%s' % (CORR_FIELD[protocol], protocol))

# %%
