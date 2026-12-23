# -*- coding: utf-8 -*-
"""
Fraction of significantly positive and negative V1-V1 correlations as a function of delta RF: is there center-surround
structure (positive pairs at matched RFs, an excess of negative pairs at intermediate delta RF, as Rosenbaum et al.
2017 found for noise correlations in monkey V1 after removing the first FA mode)?
Data: the per-pair correlations and signed one-sided p-values of 06i_run_corr_sign (SP trace correlations, GR noise
correlations; raw and with the first k = 1, 3 FA factors removed per area (and condition)), RFs and tuning from the
datasets (01a), anatomical distance from 01b. Switch PROTOCOL at the top ('SP' or 'GR'); outputs carry the protocol.

Significance (06i, rfgeometry.utils.corrsign_lib): one-sided p per tail from a circular-shift null stratified by the
pair's tail shape; calibrated on held-out surrogates (section 1). Pairs: both neurons V1 with a reliable RF (RF_FILTER:
'sig' = v2 shuffle-significant and not an outlier, default here; 'r2' = fit r2 > params['r2_thr'], to out/rf_r2/),
anatomical distance >= params['min_dist']; every unordered pair counts once; statistics per session,
then mean +- SEM over sessions (bins with < params['min_counts'] pairs left out per session).
Sections: 1 calibration of the tests; 2 radial profiles (mean r, fraction positive / negative per alpha, FDR, and the
old criterion of 06d/06e); 3 distribution of r per delta RF bin (quantiles) and a shift-only model of the fractions;
4 near / intermediate / far tests per session; 5 anatomical distance vs delta RF; 6 2D maps (unrotated and rotated
by the source's preferred orientation, all tuned, co-tuned and orthogonal pairs).
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from tqdm import tqdm

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.corr_lib import session_mean_map
from rfgeometry.utils.corrsign_lib import (from_triu, old_rcrit, zcrit, bh_reject, delta_rf_vectors, bin_pairs_1d,
                                           bin_pairs_2d)
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

PROTOCOL    = 'SP'                      # 'SP' (trace correlations) or 'GR' (noise correlations)
RF_FILTER   = 'sig'                     # neurons entering pairs: 'r2' (RF fit r2 > params['r2_thr'], the default elsewhere)
                                        # or 'sig' (v2 RF above the shuffle threshold, rf_sig_F, and not an outlier,
                                        # rf_outlier_F; the RF significance of 07). 'sig' is used here because with 'r2'
                                        # pairs with mislocalized RFs widen the correlation distribution beyond 40 deg
                                        # (both tails, mostly anatomically nearby pairs; see the report).
savedir     = pipeline_dir('06j_ana_corr_sign', 'out')
if RF_FILTER != 'sig':
    savedir = os.path.join(savedir, 'rf_' + RF_FILTER)
storedir    = pipeline_dir('06i_run_corr_sign', 'store')
corrname    = {'SP': 'trace corr', 'GR': 'noise corr'}[PROTOCOL]

KS          = [0, 1, 3]                 # FA factors removed (as stored by 06i)
ALPHAS      = [0.05, 0.01, 0.001]       # two-sided significance levels
ALPHA       = 0.01                      # level for maps and tests
OLD_P_THR   = 0.01                      # threshold of the old filter_corr_p criterion (pdf, not a p-value), for comparison
FDR_Q       = 0.05
redges      = np.arange(0, 65, 5)       # delta RF bins (deg) for the radial profiles
rcent       = redges[:-1] + 2.5
xyedges     = np.arange(0, 700, 50)     # anatomical distance bins (um)
xycent      = xyedges[:-1] + 25
XY_BANDS    = [(15, 100), (100, 200), (200, 350), (350, 700)]
res2d       = params['binresolution']
edges2d     = np.arange(-75, 75, res2d) + res2d / 2      # as bin_corr_deltarf_ses
cent2d      = edges2d[:-1] + res2d / 2
TUNED_THR   = {'SP': 0.05, 'GR': 0.025}[PROTOCOL]        # local override of params['tuned_thr'] (tuning_var, as 06d / 06e)
DORI_GROUPS = {'all tuned': None, 'co-tuned': [0, 22.5], 'orthogonal': [67.5, 90]}
# delta RF bands for the per-session tests (section 4): near = params['deltarf_center']; intermediate and far chosen
# from the shape of the FA-removed profiles (negative fraction peaks around 20-35 deg and declines beyond 40 deg)
BANDS       = {'near': params['deltarf_center'], 'intermediate': (20, 35), 'far': (40, 60)}

clr_pos, clr_neg = '#c0392b', '#2c5aa0'
clrs_alpha  = {0.05: 0.35, 0.01: 0.65, 0.001: 1.0}       # line darkness per alpha
clrs_k      = {0: 'k', 1: '#8e44ad', 3: '#e67e22'}


#%% Load the dataset (RFs, tuning), anatomical distance (01b) and the 06i correlations and p-values
sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (PROTOCOL, params['calciumversion']))
for ses in sessions:
    if hasattr(ses, 'calciumdata'):
        del ses.calciumdata
sessions    = load_pairwise(sessions, protocol=PROTOCOL, corr_fields=[], pair_fields=['distmat_xy'])
missing     = [ses.session_id for ses in sessions
               if not os.path.exists(os.path.join(storedir, PROTOCOL, ses.session_id + '.npz'))]
assert not missing, 'No 06i_run_corr_sign results for %s: run 06i first' % missing
calib       = pd.read_csv(os.path.join(storedir, 'calibration_%s.csv' % PROTOCOL))


#%% ##############################################################################################################
# 1. Calibration: false positive rate per tail (relative to alpha / 2) on held-out circular-shift surrogates
# ##############################################################################################################
tests       = ['old', 'naive', 'bartlett', 'stratified']
fig, axes   = plt.subplots(2, len(ALPHAS), figsize=panel_figsize(len(ALPHAS), 2), sharey='row')
for irow, (tail, clr) in enumerate([('fpr_pos', clr_pos), ('fpr_neg', clr_neg)]):
    for ia, a in enumerate(ALPHAS):
        ax  = axes[irow, ia]
        for ik, k in enumerate(KS):
            d   = calib[(calib.alpha == a) & (calib.group == 'all') & (calib.k == k)]
            for it, test in enumerate(tests):
                v   = d[d.test == test][tail].to_numpy()
                x   = it + (ik - 1) * 0.25
                ax.bar(x, np.mean(v), width=0.22, color=clrs_k[k], alpha=0.6, label='k=%d' % k if it == 0 else None)
                ax.scatter(np.full(len(v), x), v, s=1.5, color='k', zorder=3)
        ax.axhline(1, color='grey', linestyle='--')
        ax.set_yscale('log')
        ax.set_xticks(range(len(tests)))
        ax.set_xticklabels(tests, rotation=30)
        ax.set_title('%s tail, alpha=%g' % ('positive' if irow == 0 else 'negative', a), color=clr)
        if ia == 0:
            ax.set_ylabel('False positive rate / nominal')
axes[0, 0].legend(frameon=False, title='FA factors removed')
fig.suptitle('%s V1: calibration on held-out shifted surrogates (%d sessions)' % (corrname, calib.session_id.nunique()))
fig.tight_layout()
my_savefig(fig, savedir, 'Calibration_tests_%s' % PROTOCOL)

# By tail-shape quintile (pairs of sparser neurons in higher quintiles), alpha = ALPHA:
fig, axes   = plt.subplots(1, 2, figsize=panel_figsize(2, 1), sharey=True)
for ax, (tail, clr) in zip(axes, [('fpr_pos', clr_pos), ('fpr_neg', clr_neg)]):
    for test, ls in zip(['bartlett', 'stratified'], ['--', '-']):
        d   = calib[(calib.alpha == ALPHA) & calib.group.isin(['0', '1', '2', '3', '4']) & (calib.k == 0) & (calib.test == test)]
        v   = d.pivot_table(index='session_id', columns='group', values=tail).to_numpy()
        shaded_error(np.arange(5), v, error='sem', ax=ax, color=clr, linestyle=ls, label=test)
    ax.axhline(1, color='grey', linestyle=':')
    ax.set_yscale('log')
    ax.set_xlabel('Tail-shape quintile (log m4 product)')
    ax.set_title('%s tail, alpha=%g, k=0' % ('positive' if tail == 'fpr_pos' else 'negative', ALPHA), color=clr)
axes[0].set_ylabel('False positive rate / nominal')
axes[0].legend(frameon=False)
fig.tight_layout()
my_savefig(fig, savedir, 'Calibration_quintiles_%s' % PROTOCOL)

print(calib[calib.group == 'all'].groupby(['k', 'test', 'alpha'])[['fpr_pos', 'fpr_neg']].mean().round(2))


#%% ##############################################################################################################
# Per-session binning (all statistics in one pass per session)
# ##############################################################################################################
def stat_names():
    names   = ['mean'] + ['%s_%g' % (s, a) for a in ALPHAS for s in ('pos', 'neg')]
    return names + ['pos_fdr', 'neg_fdr', 'pos_old', 'neg_old']


def pair_values(r, sp, mask, n_old):
    """Per-pair statistics: r, indicators of significantly positive / negative pairs per alpha, BH-FDR (within the
    analysed pairs of the session) and the old criterion (OLD_P_THR, as 06d/06e before December 2026)."""
    vals    = {'mean': r}
    nanm    = ~np.isfinite(sp)
    for a in ALPHAS:
        lp  = -np.log10(a / 2)
        vals['pos_%g' % a] = np.where(nanm, np.nan, sp > lp)
        vals['neg_%g' % a] = np.where(nanm, np.nan, sp < -lp)
    iu      = np.triu_indices(len(r), k=1)
    sel     = mask[iu]
    p2      = np.minimum(1, 2 * 10 ** (-np.abs(sp[iu][sel].astype(float))))
    rej     = np.zeros(len(r) * (len(r) - 1) // 2, dtype=bool)
    rej[sel] = bh_reject(p2, FDR_Q)
    R       = np.zeros(r.shape, dtype=bool)
    R[iu]   = rej
    R       = R | R.T
    vals['pos_fdr'] = np.where(nanm, np.nan, R & (sp > 0))
    vals['neg_fdr'] = np.where(nanm, np.nan, R & (sp < 0))
    rc      = old_rcrit(n_old, OLD_P_THR)
    vals['pos_old'] = np.where(np.isfinite(r), r > rc, np.nan)
    vals['neg_old'] = np.where(np.isfinite(r), r < -rc, np.nan)
    return vals


def gauss_z(sp):
    """Signed -log10 one-sided p -> equivalent normal deviate (calibrated z: N(0,1) under the null)."""
    p       = np.clip(10 ** (-np.abs(sp.astype(float))), 1e-15, 0.5)
    return np.sign(sp) * stats.norm.isf(p)


def binned_2d_xy_rf(dxy, drf, mask, values):
    """Means per (anatomical distance, delta RF) bin, unordered pairs (upper triangle of the symmetric mask)."""
    iu      = np.triu_indices(len(dxy), k=1)
    m       = mask[iu]
    x, y    = dxy[iu][m], drf[iu][m]
    cnt     = np.histogram2d(x, y, bins=[xyedges, redges])[0]
    out     = {}
    for name, v in values.items():
        vv  = v[iu][m]
        ok  = np.isfinite(vv)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[name] = np.histogram2d(x[ok], y[ok], bins=[xyedges, redges], weights=vv[ok])[0] / \
                        np.histogram2d(x[ok], y[ok], bins=[xyedges, redges])[0]
    return out, cnt


QUANTS      = [1, 5, 25, 50, 75, 95, 99]
names       = stat_names()
main        = ['mean', 'pos_%g' % ALPHA, 'neg_%g' % ALPHA]
nK, nR      = len(KS), len(rcent)
R1          = {n: np.full((nK, nSessions, nR), np.nan) for n in names}           # radial profiles
R1n         = np.full((nSessions, nR), np.nan)                                   # pairs per bin
Q1          = np.full((nK, nSessions, nR, len(QUANTS)), np.nan)                  # quantiles of r per bin
SH          = {n: np.full((nK, nSessions, nR), np.nan) for n in ['obs_pos', 'obs_neg', 'pred_pos', 'pred_neg']}
XY1         = {n: np.full((nK, nSessions, len(xycent)), np.nan) for n in main}  # vs anatomical distance
XY1n        = np.full((nSessions, len(xycent)), np.nan)
XYRF        = {n: np.full((nK, nSessions, len(xycent), nR), np.nan) for n in main}
XYRFn       = np.full((nSessions, len(xycent), nR), np.nan)
nB          = len(cent2d)
M2          = {n: np.full((nK, nSessions, nB, nB), np.nan) for n in main}       # unrotated 2D maps
M2n         = np.full((nSessions, nB, nB), np.nan)
M2r         = {n: np.full((nK, len(DORI_GROUPS), nSessions, nB, nB), np.nan) for n in main}   # rotated 2D maps
M2rn        = np.full((len(DORI_GROUPS), nSessions, nB, nB), np.nan)
npairs      = np.zeros(nSessions)

for ises, ses in enumerate(tqdm(sessions, desc='Binning %s sessions' % PROTOCOL)):
    d       = np.load(os.path.join(storedir, PROTOCOL, ses.session_id + '.npz'), allow_pickle=True)
    v1      = (ses.celldata['roi_name'] == 'V1').to_numpy()
    cd      = ses.celldata[v1].reset_index(drop=True)
    iv1     = d['roi_name'] == 'V1'                 # 06i stores V1 and PM neurons; select V1
    assert np.array_equal(d['cell_id'][iv1], cd['cell_id'].to_numpy()), 'cell order differs from 06i: %s' % ses.session_id
    N       = len(cd)
    Nst     = len(d['cell_id'])
    dxy     = ses.distmat_xy[np.ix_(v1, v1)]
    daz, dele = delta_rf_vectors(cd)
    drf     = np.sqrt(daz ** 2 + dele ** 2)
    if RF_FILTER == 'r2':
        rfok    = (cd['rf_r2_' + params['rf_type']] > params['r2_thr']).to_numpy()
    elif RF_FILTER == 'sig':
        rfok    = ((cd['rf_sig_' + params['rf_type']] == True) & (cd['rf_outlier_' + params['rf_type']] != True)).to_numpy()
    mask    = np.outer(rfok, rfok) & (dxy >= params['min_dist']) & np.isfinite(drf)
    np.fill_diagonal(mask, False)
    npairs[ises] = mask.sum() / 2

    # rotated delta RF (sessions with direction tuning from GR), tuned neurons, delta ori groups
    has_tuning = ses.sessiondata['tuning_protocol'][0] == 'GR' if 'tuning_protocol' in ses.sessiondata else True
    if has_tuning:
        raz, rel    = delta_rf_vectors(cd, rotate=True)
        tuned       = (cd['tuning_var'] > TUNED_THR).to_numpy() & np.isfinite(cd['pref_ori'].to_numpy(dtype=float))
        dpref       = ses.delta_pref[np.ix_(v1, v1)]
        gmasks      = [mask & np.outer(tuned, tuned) & (np.ones_like(mask) if g is None else
                                                         ((dpref >= g[0]) & (dpref <= g[1])))
                       for g in DORI_GROUPS.values()]

    for ik, k in enumerate(KS):
        r       = from_triu(d['r_k%d' % k], Nst)[np.ix_(iv1, iv1)].astype(float)
        sp      = from_triu(d['sp_k%d' % k].astype(np.float32), Nst)[np.ix_(iv1, iv1)]
        vals    = pair_values(r, sp, mask, int(d['n_old']))

        # radial profiles
        out, cnt = bin_pairs_1d(drf, mask, vals, redges)
        for n in names:
            R1[n][ik, ises] = out[n]
        R1n[ises] = cnt

        # quantiles of r and the shift-only model per delta RF bin (unordered pairs)
        iu      = np.triu_indices(N, k=1)
        m       = mask[iu]
        rr, dd, zz = r[iu][m], drf[iu][m], gauss_z(sp[iu][m])
        ib      = np.digitize(dd, redges) - 1
        far     = (dd >= BANDS['far'][0]) & (dd < BANDS['far'][1])
        zc      = zcrit(ALPHA)
        for b in range(nR):
            sel = ib == b
            if sel.sum() < params['min_counts']:
                continue
            Q1[ik, ises, b] = np.percentile(rr[sel], QUANTS)
            if far.sum() >= params['min_counts']:
                # shift-only model: the far-pair distribution of calibrated z shifted to this bin's median
                shift   = np.median(zz[sel]) - np.median(zz[far])
                SH['obs_pos'][ik, ises, b]  = np.mean(zz[sel] > zc)
                SH['obs_neg'][ik, ises, b]  = np.mean(zz[sel] < -zc)
                SH['pred_pos'][ik, ises, b] = np.mean(zz[far] + shift > zc)
                SH['pred_neg'][ik, ises, b] = np.mean(zz[far] + shift < -zc)

        # anatomical distance, and anatomical distance x delta RF
        vmain   = {n: vals[n] for n in main}
        out, cnt = bin_pairs_1d(dxy, mask, vmain, xyedges)
        for n in main:
            XY1[n][ik, ises] = out[n]
        XY1n[ises] = cnt
        out, cnt = binned_2d_xy_rf(dxy, drf, mask, vmain)
        for n in main:
            XYRF[n][ik, ises] = out[n]
        XYRFn[ises] = cnt

        # 2D maps, unrotated and rotated
        out, cnt = bin_pairs_2d(daz, dele, mask, vmain, edges2d)
        for n in main:
            M2[n][ik, ises] = out[n]
        M2n[ises] = cnt
        if has_tuning:
            for ig, gm in enumerate(gmasks):
                out, cnt = bin_pairs_2d(raz, rel, gm, vmain, edges2d)
                for n in main:
                    M2r[n][ik, ig, ises] = out[n]
                M2rn[ig, ises] = cnt

print('%s: %d sessions, median %d analysed V1 pairs per session' % (PROTOCOL, nSessions, np.median(npairs)))


#%% Helpers for plotting
def ses_profile(data, count, min_counts=None):
    """Sessions x bins, bins with < min_counts pairs (default params['min_counts']) set to NaN."""
    min_counts = params['min_counts'] if min_counts is None else min_counts
    data    = np.array(data, dtype=float)
    data[~(count >= min_counts)] = np.nan
    return data


def band_mean(prof, count, band, cent):
    """Pair-weighted mean over the bins whose center lies in band = (lo, hi), per session (sessions x bins)."""
    sel     = (cent >= band[0]) & (cent <= band[1])
    p, c    = prof[:, sel], np.where(np.isfinite(prof[:, sel]), count[:, sel], 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.nansum(p * c, axis=1) / c.sum(axis=1)


def map_panel(ax, data_ses, count_ses, cmap, title, center_zero=False):
    """Session-mean 2D map (session_mean_map: bins with < min_counts pairs out per session, smoothed with
    params['gaussian_sigma']) with colorbar; x = delta az, y = delta el."""
    data, nses = session_mean_map(data_ses, count_ses, min_counts=params['min_counts'], min_sessions=3,
                                  gaussian_sigma=params['gaussian_sigma'])
    if center_zero:
        lim     = np.nanpercentile(np.abs(data), 98)
        vmin, vmax = -lim, lim
    else:
        vmin, vmax = np.nanpercentile(data, 2), np.nanpercentile(data, 98)
    im  = ax.pcolor(cent2d, cent2d, data, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_facecolor('grey')
    ax.add_patch(plt.Circle((0, 0), params['centerthr'], color='white', fill=False, linestyle='--', linewidth=0.5))
    ax.set_xlim([-60, 60])
    ax.set_ylim([-60, 60])
    ax.set_aspect('equal')
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return ax


#%% ##############################################################################################################
# 2. Radial profiles: mean r, fraction significantly positive / negative per alpha (and FDR, old criterion)
# ##############################################################################################################
fig, axes   = plt.subplots(3, nK, figsize=panel_figsize(nK, 3), sharex=True)
for ik, k in enumerate(KS):
    ax  = axes[0, ik]
    shaded_error(rcent, ses_profile(R1['mean'][ik], R1n), error='sem', ax=ax, color='k')
    ax.axhline(0, color='grey', linestyle=':')
    ax.set_title('%s, %d FA factors removed' % (corrname, k))
    for irow, (sign, clr) in enumerate([('pos', clr_pos), ('neg', clr_neg)], start=1):
        ax  = axes[irow, ik]
        for a in ALPHAS:
            shaded_error(rcent, ses_profile(R1['%s_%g' % (sign, a)][ik], R1n), error='sem', ax=ax,
                         color=clr, alpha=0.15, label='alpha %g' % a)
            ax.lines[-1].set_alpha(clrs_alpha[a])
        shaded_error(rcent, ses_profile(R1['%s_fdr' % sign][ik], R1n), error='sem', ax=ax, color=clr,
                     linestyle='--', alpha=0.1, label='FDR %g' % FDR_Q)
        shaded_error(rcent, ses_profile(R1['%s_old' % sign][ik], R1n), error='sem', ax=ax, color='grey',
                     linestyle=':', alpha=0.1, label='old criterion')
        ax.set_ylim(bottom=0)
        ax.set_ylabel('Fraction sig. %s' % ('positive' if sign == 'pos' else 'negative'))
axes[0, 0].set_ylabel('Mean %s' % corrname)
for ax in axes[-1]:
    ax.set_xlabel(u'|ΔRF| (deg)')
axes[1, 0].legend(frameon=False, fontsize=5)
axes[2, 0].legend(frameon=False, fontsize=5)
fig.suptitle('V1-V1, %s (n=%d sessions, median %d pairs)' % (PROTOCOL, nSessions, np.median(npairs)))
fig.tight_layout()
my_savefig(fig, savedir, 'Radial_frac_sign_%s' % PROTOCOL)

#%% Same, the significant fractions without the old criterion and on a common axis per row, all k together
fig, axes   = plt.subplots(1, 3, figsize=panel_figsize(3, 1), sharex=True)
for ik, k in enumerate(KS):
    for ax, n in zip(axes, main):
        shaded_error(rcent, ses_profile(R1[n][ik], R1n), error='sem', ax=ax, color=clrs_k[k], label='k=%d' % k)
for ax, n, lab in zip(axes, main, ['Mean %s' % corrname, 'Fraction sig. positive', 'Fraction sig. negative']):
    ax.set_xlabel(u'|ΔRF| (deg)')
    ax.set_ylabel(lab)
axes[0].axhline(0, color='grey', linestyle=':')
axes[2].axhline(ALPHA / 2, color='grey', linestyle=':')     # expected under the null
axes[1].axhline(ALPHA / 2, color='grey', linestyle=':')
axes[0].legend(frameon=False, title='FA factors removed')
fig.suptitle('V1-V1 %s, alpha=%g (dotted: alpha/2 expected by chance)' % (PROTOCOL, ALPHA))
fig.tight_layout()
my_savefig(fig, savedir, 'Radial_frac_sign_k_%s' % PROTOCOL)


#%% ##############################################################################################################
# 3. Distribution of r per delta RF bin, and the shift-only model
# ##############################################################################################################
# A rise of the negative fraction with delta RF is expected from the decay of the mean alone (the whole distribution
# shifts down). Two checks: (a) the quantiles of r per bin: does the lower tail dip at intermediate delta RF while the
# median does not? (b) shift-only model: per session and bin, the calibrated z of the far pairs (BANDS['far']) shifted to
# the bin's median z predicts the fractions positive and negative; observed - predicted is the excess not explained
# by a shift of the distribution (e.g. a wider distribution at matched RFs).
fig, axes   = plt.subplots(1, nK, figsize=panel_figsize(nK, 1), sharex=True)
qclrs       = plt.cm.coolwarm(np.linspace(0, 1, len(QUANTS)))[::-1]
for ik, k in enumerate(KS):
    ax  = axes[ik]
    for iq, q in enumerate(QUANTS):
        prof = Q1[ik, :, :, iq]
        shaded_error(rcent, prof - np.nanmean(prof[:, (rcent >= BANDS['far'][0])], axis=1, keepdims=True),
                     error='sem', ax=ax, color=qclrs[iq], label='%d%%' % q)
    ax.axhline(0, color='grey', linestyle=':')
    ax.set_xlabel(u'|ΔRF| (deg)')
    ax.set_title('k=%d' % k)
axes[0].set_ylabel('Quantile of r - its far value')
axes[-1].legend(frameon=False, fontsize=5, title='quantile')
fig.suptitle('V1-V1 %s: quantiles of the %s distribution per |ΔRF| bin, relative to far pairs' % (PROTOCOL, corrname))
fig.tight_layout()
my_savefig(fig, savedir, 'Radial_quantiles_%s' % PROTOCOL)

fig, axes   = plt.subplots(2, nK, figsize=panel_figsize(nK, 2), sharex=True)
for ik, k in enumerate(KS):
    for irow, (sign, clr) in enumerate([('pos', clr_pos), ('neg', clr_neg)]):
        ax  = axes[irow, ik]
        shaded_error(rcent, SH['obs_%s' % sign][ik], error='sem', ax=ax, color=clr, label='observed')
        shaded_error(rcent, SH['pred_%s' % sign][ik], error='sem', ax=ax, color='grey', linestyle='--',
                     label='shift-only model')
        ax.set_title('k=%d' % k)
        ax.set_ylabel('Fraction sig. %s' % ('positive' if sign == 'pos' else 'negative'))
for ax in axes[-1]:
    ax.set_xlabel(u'|ΔRF| (deg)')
axes[0, 0].legend(frameon=False)
fig.suptitle('V1-V1 %s, alpha=%g: observed vs far distribution shifted to the bin median' % (PROTOCOL, ALPHA))
fig.tight_layout()
my_savefig(fig, savedir, 'Radial_shift_model_%s' % PROTOCOL)


#%% ##############################################################################################################
# 4. Per-session tests: near vs intermediate vs far (BANDS), for the mean and the fractions at ALPHA
# ##############################################################################################################
rows        = []
for ik, k in enumerate(KS):
    for n in main + ['excess_neg', 'excess_pos']:
        if n.startswith('excess'):
            s       = n.split('_')[1]
            prof    = SH['obs_' + s][ik] - SH['pred_' + s][ik]
            cnt     = np.where(np.isfinite(prof), R1n, 0)
        else:
            prof, cnt = ses_profile(R1[n][ik], R1n), R1n
        bv      = {b: band_mean(prof, cnt, rng, rcent) for b, rng in BANDS.items()}
        for b1, b2 in [('intermediate', 'far'), ('near', 'intermediate'), ('near', 'far')]:
            ok      = np.isfinite(bv[b1]) & np.isfinite(bv[b2])
            t, p    = stats.ttest_rel(bv[b1][ok], bv[b2][ok])
            rows.append(dict(protocol=PROTOCOL, k=k, stat=n, comparison='%s - %s' % (b1, b2), nses=ok.sum(),
                             **{b1: np.mean(bv[b1][ok]), b2: np.mean(bv[b2][ok])},
                             diff=np.mean(bv[b1][ok] - bv[b2][ok]), sem=stats.sem(bv[b1][ok] - bv[b2][ok]), t=t, p=p))
tests_df    = pd.DataFrame(rows)
tests_df.to_csv(os.path.join(savedir, 'Band_tests_%s.csv' % PROTOCOL), index=False)
pd.set_option('display.width', 220)
print(tests_df[['k', 'stat', 'comparison', 'nses', 'diff', 'sem', 't', 'p']].round(4).to_string())

# Per-session band values: intermediate vs far for the negative fraction and the mean
fig, axes   = plt.subplots(1, 2 * nK, figsize=panel_figsize(2 * nK, 1))
for ik, k in enumerate(KS):
    for j, (n, clr) in enumerate([('mean', 'k'), ('neg_%g' % ALPHA, clr_neg)]):
        ax  = axes[2 * ik + j]
        prof = ses_profile(R1[n][ik], R1n)
        bv  = np.stack([band_mean(prof, R1n, BANDS[b], rcent) for b in BANDS], axis=1)
        ax.plot(range(3), bv.T, color=clr, alpha=0.3, linewidth=0.4)
        ax.errorbar(range(3), np.nanmean(bv, 0), stats.sem(bv, 0, nan_policy='omit'), color=clr, linewidth=1)
        ax.set_xticks(range(3))
        ax.set_xticklabels(['%s\n%d-%d' % (b, *BANDS[b]) for b in BANDS], fontsize=5)
        ax.set_title('k=%d %s' % (k, 'mean r' if n == 'mean' else 'frac neg'))
        if n == 'mean':
            ax.axhline(0, color='grey', linestyle=':')
fig.tight_layout()
my_savefig(fig, savedir, 'Band_sessions_%s' % PROTOCOL)


#%% ##############################################################################################################
# 5. Anatomical distance: profiles vs distance, and delta RF profiles within anatomical distance bands
# ##############################################################################################################
# delta RF and cortical distance are correlated (retinotopy); nearby pairs also share neuropil. Is the delta RF
# dependence of the negative fraction there at fixed anatomical distance?
fig, axes   = plt.subplots(3, nK, figsize=panel_figsize(nK, 3), sharex=True)
for ik, k in enumerate(KS):
    for irow, (n, clr) in enumerate(zip(main, ['k', clr_pos, clr_neg])):
        shaded_error(xycent, ses_profile(XY1[n][ik], XY1n), error='sem', ax=axes[irow, ik], color=clr)
    axes[0, ik].set_title('k=%d' % k)
    axes[0, ik].axhline(0, color='grey', linestyle=':')
for irow, lab in enumerate(['Mean %s' % corrname, 'Fraction sig. positive', 'Fraction sig. negative']):
    axes[irow, 0].set_ylabel(lab)
for ax in axes[-1]:
    ax.set_xlabel(u'Anatomical distance (µm)')
fig.suptitle('V1-V1 %s, alpha=%g' % (PROTOCOL, ALPHA))
fig.tight_layout()
my_savefig(fig, savedir, 'Distance_frac_sign_%s' % PROTOCOL)

fig, axes   = plt.subplots(3, nK, figsize=panel_figsize(nK, 3), sharex=True)
bclrs       = plt.cm.viridis(np.linspace(0, 0.85, len(XY_BANDS)))
for ik, k in enumerate(KS):
    for irow, n in enumerate(main):
        ax  = axes[irow, ik]
        for ib, band in enumerate(XY_BANDS):
            sel     = (xycent >= band[0]) & (xycent < band[1])
            c       = XYRFn[:, sel]
            v       = XYRF[n][ik][:, sel]
            with np.errstate(invalid='ignore', divide='ignore'):
                prof    = np.nansum(v * np.where(np.isfinite(v), c, 0), axis=1) / np.sum(np.where(np.isfinite(v), c, 0), axis=1)
            shaded_error(rcent, ses_profile(prof, c.sum(axis=1)), error='sem', ax=ax, color=bclrs[ib],
                         alpha=0.15, label='%d-%d µm' % band)
        if n == 'mean':
            ax.axhline(0, color='grey', linestyle=':')
    axes[0, ik].set_title('k=%d' % k)
for irow, lab in enumerate(['Mean %s' % corrname, 'Fraction sig. positive', 'Fraction sig. negative']):
    axes[irow, 0].set_ylabel(lab)
for ax in axes[-1]:
    ax.set_xlabel(u'|ΔRF| (deg)')
axes[0, 0].legend(frameon=False, fontsize=5, title='anatomical distance')
fig.suptitle('V1-V1 %s, alpha=%g: |ΔRF| profiles within anatomical distance bands' % (PROTOCOL, ALPHA))
fig.tight_layout()
my_savefig(fig, savedir, 'DeltaRF_by_distance_band_%s' % PROTOCOL)


#%% ##############################################################################################################
# 6. 2D maps: unrotated delta RF (az, el), and rotated by the source's preferred orientation
# ##############################################################################################################
cmaps       = {'mean': 'magma', 'pos_%g' % ALPHA: cm_red, 'neg_%g' % ALPHA: cm_blue}
titles      = {'mean': 'mean r', 'pos_%g' % ALPHA: 'frac pos', 'neg_%g' % ALPHA: 'frac neg'}
fig, axes   = plt.subplots(3, nK, figsize=panel_figsize(nK, 3))
for ik, k in enumerate(KS):
    for irow, n in enumerate(main):
        map_panel(axes[irow, ik], M2[n][ik], M2n, cmaps[n], 'k=%d, %s' % (k, titles[n]))
for ax in axes[-1]:
    ax.set_xlabel(u'Δ azimuth (deg)')
for ax in axes[:, 0]:
    ax.set_ylabel(u'Δ elevation (deg)')
fig.suptitle('V1-V1 %s, alpha=%g, unrotated (n=%d sessions)' % (PROTOCOL, ALPHA, nSessions))
fig.tight_layout()
my_savefig(fig, savedir, 'Map2D_unrotated_%s' % PROTOCOL)

nrot        = int(np.sum(np.any(M2rn[0] > 0, axis=(1, 2))))
for ik, k in enumerate(KS):
    fig, axes   = plt.subplots(3, len(DORI_GROUPS), figsize=panel_figsize(len(DORI_GROUPS), 3))
    for ig, g in enumerate(DORI_GROUPS):
        for irow, n in enumerate(main):
            map_panel(axes[irow, ig], M2r[n][ik, ig], M2rn[ig], cmaps[n], '%s, %s' % (g, titles[n]))
    for ax in axes[-1]:
        ax.set_xlabel(u'Δ deg collinear')
    for ax in axes[:, 0]:
        ax.set_ylabel(u'Δ deg orthogonal (+ = ahead)')
    fig.suptitle('V1-V1 %s, alpha=%g, rotated by source pref. ori, k=%d (n=%d sessions)' % (PROTOCOL, ALPHA, k, nrot))
    fig.tight_layout()
    my_savefig(fig, savedir, 'Map2D_rotated_k%d_%s' % (k, PROTOCOL))

# %%
