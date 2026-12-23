# -*- coding: utf-8 -*-
"""
Rotated ΔRF geometry of within-area noise correlations (V1-V1, PM-PM) per spatiotemporal-frequency condition of the
GN protocol. GN: 3 orientations x 3 SF/TF conditions (centerSpeed 6, 25, 120 deg/s = SF 0.167, 0.1, 0.033 cpd and TF
1, 2.5, 4 Hz, so grating periods of 6, 10 and 30 deg), with trial-by-trial jitter of orientation and SF/TF (SF, TF and
speed covary and cannot be separated). Per speed condition: noise correlations per orientation (residuals to the
condition mean, first FA factor removed per area, k = 1, as 01b's noise_corr_FA), averaged over the three
orientations of that speed (corr_lib.compute_noise_corr_fa(trial_filter=...)); 'all' = 01b's noise_corr_FA over the
nine conditions, for reference. K_FA switches between k = 1 (default, outputs in out/) and k = 0 (no FA removal,
01b's noise_corr for 'all', outputs in out/k0/); the last cell compares the two.
Pairs: iso-tuned (Δori 0: same preferred orientation) and cross-tuned (Δori 60: the GN orientations differ by 60 or
120 deg, both 60 deg as orientation difference). ΔRF rotated by the source neuron's preferred direction (as 06f).
Harmonic model per session, area, Δori and condition (geom_lib.fit_harmonic_sessions: corr = ring(r) + A2(r) cos2θ +
B2(r) sin2θ + A1(r) sinθ per 5 deg |ΔRF| bin, weighted least squares on the pairs):
- perpendicular enhancement = -4/π * A2 in the surround (params['deltarf_surround']) = perpendicular - collinear, in
  correlation units (the negative of the harmonic CSI);
- ΔRF spread of the maps: (1) decay length λ of the ring, ring(r) = c + a exp(-r / λ) (weights = pairs per bin);
  (2) the radius of the perpendicular enhancement, the centroid of max(-A2(r), 0) over 0-50 deg.
Prediction: if the extent scales with the grating period (6 -> 30 deg) the structure is stimulus (or eye) driven; if it
stays at fixed ΔRF it points to wiring. Trend test: per session the slope of each measure vs log2(period), t-test of
the slopes against 0 across sessions (monotonic trend rather than pairwise tests).
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import curve_fit

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.loaddata.session_info import report_sessions
from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.corr_lib import bin_corr_deltarf_ses, compute_noise_corr_fa, session_mean_map
from rfgeometry.utils.geom_lib import fit_harmonic_sessions
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

K_FA        = 1                                     # FA factors removed per area and condition: 1 (default) or 0
FA_TAG      = {0: 'noise_corr', 1: 'noise_corr_FA'}[K_FA]
savedir     = pipeline_dir('06l_GN_geometry_sftf', 'out') if K_FA == 1 else pipeline_dir('06l_GN_geometry_sftf', 'out', 'k0')
resultdir   = pipeline_dir('06l_GN_geometry_sftf', 'store')

areapairs   = ['V1-V1', 'PM-PM']
SPEEDS      = [6, 25, 120]                          # centerSpeed, deg/s
PERIOD      = {6: 6.0, 25: 10.0, 120: 30.0}         # grating period 1 / centerSF, deg
CONDS       = ['all'] + SPEEDS
FIELD       = {'all': FA_TAG, **{s: '%s_spd%d' % (FA_TAG, s) for s in SPEEDS}}
CONDLABEL   = {'all': 'all (9 cond.)', **{s: '%d deg/s (%.0f deg period)' % (s, PERIOD[s]) for s in SPEEDS}}
DORIS       = [0, 60]
DORILABEL   = {0: 'iso-tuned (Δori 0)', 60: 'cross-tuned (Δori 60)'}
TUNED_THR   = 0.05                                  # local override of params['tuned_thr'] (tuning_var, as 06f)
redges      = np.arange(0, 55, 5)                   # |ΔRF| bins of the harmonic fit (deg), as 06d-06f
rcent       = (redges[:-1] + redges[1:]) / 2
SPREAD_R    = (0, 50)                               # deg, range of the A2 centroid


#%% Load GN with the k = K_FA noise correlations of 01b and compute them per speed condition (cached per session)
sessions, nSessions = load_dataset('dataset_GN_%s_2_all' % params['calciumversion'])
sessions            = load_pairwise(sessions, protocol='GN', corr_fields=[FA_TAG],
                                    pair_fields=['delta_pref', 'distmat_xy'], sign=False)
report_sessions(sessions)

for ses in sessions:
    fn      = os.path.join(resultdir, '%s_speed_%s_%s.npz' % (FA_TAG, ses.session_id, params['calciumversion']))
    if os.path.exists(fn):
        d   = np.load(fn)
        assert np.array_equal(d['cell_id'], ses.celldata['cell_id'].to_numpy().astype(str)), ses.session_id
    else:
        spd = ses.trialdata['centerSpeed'].to_numpy()
        assert set(np.unique(spd)) == set(SPEEDS), (ses.session_id, np.unique(spd))
        d   = {FIELD[s]: compute_noise_corr_fa(ses, 'GN', n_components=K_FA, trial_filter=spd == s) for s in SPEEDS}
        np.savez(fn, cell_id=ses.celldata['cell_id'].to_numpy().astype(str), **d)
    for s in SPEEDS:
        setattr(ses, FIELD[s], d[FIELD[s]])
    print(ses.session_id, 'trials per speed:', ses.trialdata['centerSpeed'].value_counts().sort_index().to_dict())


#%% Bin the rotated ΔRF maps (iso / cross) and fit the harmonic model per condition
binkwargs   = dict(areapairs=areapairs, layerpairs=' ', projpairs=' ', binresolution=params['binresolution'],
                   rotate_prefori=True, r2_thr=params['r2_thr'], rf_type=params['rf_type'], tuned_thr=TUNED_THR)
maps, hres  = {}, {}
for c in CONDS:
    maps[c] = bin_corr_deltarf_ses(sessions, deltaoris=DORIS, method='mean', corr_type=FIELD[c], **binkwargs)
    hres[c] = fit_harmonic_sessions(sessions, areapairs, DORIS, redges, bincenters_2d=maps[c][0], corr_type=FIELD[c],
                                    rf_type=params['rf_type'], r2_thr=params['r2_thr'], tuned_thr=TUNED_THR)
bincenters_2d = maps['all'][0]
session_ids   = [ses.session_id for ses in sessions]


#%% Maps: per area pair, rows = iso / cross-tuned, columns = conditions; shared color scale per row.
# x = collinear (along the source's preferred orientation), y = motion axis (+ = ahead of the source)
X, Y = np.meshgrid(bincenters_2d, bincenters_2d)
for iap, areapair in enumerate(areapairs):
    fig, axes = plt.subplots(len(DORIS), len(CONDS), figsize=panel_figsize(len(CONDS), len(DORIS)), squeeze=False)
    for io, dori in enumerate(DORIS):
        data = {c: session_mean_map(maps[c][1][io, :, :, :, iap, 0, 0], maps[c][2][io, :, :, :, iap, 0, 0],
                                    min_counts=params['min_counts'], gaussian_sigma=params['gaussian_sigma'])[0]
                for c in CONDS}
        allv = np.concatenate([v[np.isfinite(v)] for v in data.values()])
        vmin, vmax = (np.percentile(allv, [2, 98]) if len(allv) else (0, 1))
        for ic, c in enumerate(CONDS):
            ax  = axes[io, ic]
            pc  = ax.pcolor(X, Y, data[c], vmin=vmin, vmax=vmax, cmap='magma')
            ax.set_facecolor('grey')
            ax.set_xlim(-50, 50)
            ax.set_ylim(-50, 50)
            ax.set_aspect('equal')
            for rr in params['deltarf_surround']:
                ax.add_patch(plt.Circle((0, 0), rr, color='white', fill=False, linestyle='--', linewidth=0.5))
            ax.set_title('%s\n%s' % (CONDLABEL[c], DORILABEL[dori]), fontsize=6)
            if ic == 0:
                ax.set_ylabel(u'Δ deg motion axis')
            if io == len(DORIS) - 1:
                ax.set_xlabel(u'Δ deg collinear')
        fig.colorbar(pc, ax=axes[io, -1], fraction=0.05)
    fig.suptitle('%s, noise corr. (k=%d FA removed), session means' % (areapair, K_FA), fontsize=7)
    fig.tight_layout()
    my_savefig(fig, savedir, 'GN_sftf_maps_%s' % areapair)


#%% Harmonic-fitted maps (same layout): the smooth version of the maps above
for iap, areapair in enumerate(areapairs):
    fig, axes = plt.subplots(len(DORIS), len(CONDS), figsize=panel_figsize(len(CONDS), len(DORIS)), squeeze=False)
    for io, dori in enumerate(DORIS):
        data = {c: np.nanmean(hres[c]['map'][io, :, :, :, iap], axis=0) for c in CONDS}
        allv = np.concatenate([v[np.isfinite(v)] for v in data.values()])
        vmin, vmax = (np.percentile(allv, [2, 98]) if len(allv) else (0, 1))
        for ic, c in enumerate(CONDS):
            ax  = axes[io, ic]
            pc  = ax.pcolor(X, Y, data[c], vmin=vmin, vmax=vmax, cmap='magma')
            ax.set_facecolor('grey')
            ax.set_xlim(-50, 50)
            ax.set_ylim(-50, 50)
            ax.set_aspect('equal')
            ax.set_title('%s\n%s' % (CONDLABEL[c], DORILABEL[dori]), fontsize=6)
            if ic == 0:
                ax.set_ylabel(u'Δ deg motion axis')
            if io == len(DORIS) - 1:
                ax.set_xlabel(u'Δ deg collinear')
        fig.colorbar(pc, ax=axes[io, -1], fraction=0.05)
    fig.suptitle('%s, harmonic fit (ring + A2 + B2 + A1), session means' % areapair, fontsize=7)
    fig.tight_layout()
    my_savefig(fig, savedir, 'GN_sftf_harmonic_maps_%s' % areapair)


#%% Per session measures: perpendicular enhancement, ring decay length, A2 centroid
def _expdecay(x, c, a, lam):
    return c + a * np.exp(-x / lam)

def ring_lambda(ring, n):
    ok = np.isfinite(ring) & (n > 0)
    if ok.sum() < 4:
        return np.nan
    try:
        p, _ = curve_fit(_expdecay, rcent[ok], ring[ok], p0=[ring[ok][-1], max(ring[ok][0] - ring[ok][-1], 1e-4), 10],
                         sigma=1 / np.sqrt(n[ok]), bounds=([-1, 0, 1], [1, 1, 200]), maxfev=10000)
    except (RuntimeError, ValueError):
        return np.nan
    return np.nan if np.isclose(p[2], 1) or np.isclose(p[2], 200) else p[2]     # on a bound: undetermined

def a2_centroid(a2):
    sel = (rcent >= SPREAD_R[0]) & (rcent <= SPREAD_R[1]) & np.isfinite(a2)
    w   = np.clip(-a2[sel], 0, None)
    return np.sum(w * rcent[sel]) / np.sum(w) if np.sum(w) > 0 else np.nan

rows = []
for c in CONDS:
    h = hres[c]
    for io, dori in enumerate(DORIS):
        for ises, sid in enumerate(session_ids):
            for iap, areapair in enumerate(areapairs):
                ring, n = h['fit']['ring'][io, ises, :, iap], h['fit']['n'][io, ises, :, iap]
                rows.append(dict(cond=str(c), period=PERIOD.get(c, np.nan), dori=dori, session_id=sid, areapair=areapair,
                                 npairs=np.nansum(n), perp_enh=-h['csi'][io, ises, iap], b2=h['b2'][io, ises, iap],
                                 a1=h['a1'][io, ises, iap], ring_center=ring[0], ring_lambda=ring_lambda(ring, n),
                                 a2_centroid=a2_centroid(h['fit']['A2'][io, ises, :, iap])))
meas = pd.DataFrame(rows)
meas.to_csv(os.path.join(savedir, 'GN_sftf_harmonic_measures.csv'), index=False)

# trend across the three speeds: per session slope vs log2(period), t-test across sessions
MEASURES    = {'perp_enh': 'Perpendicular - collinear\n(4/π A2, surround, corr.)', 'ring_lambda': 'Ring decay length λ (deg)',
               'a2_centroid': 'Radius of perp. enhancement\n(centroid of -A2, deg)', 'ring_center': 'Ring, 0-5 deg (corr.)'}
trend = []
sub   = meas[meas['cond'] != 'all']
for (dori, areapair), g in sub.groupby(['dori', 'areapair']):
    for m in MEASURES:
        slopes = []
        for sid, gs in g.groupby('session_id'):
            ok = np.isfinite(gs[m]) & np.isfinite(gs['period'])
            if ok.sum() == 3:
                slopes.append(np.polyfit(np.log2(gs['period'][ok]), gs[m][ok], 1)[0])
        slopes  = np.array(slopes)
        t, p    = stats.ttest_1samp(slopes, 0) if len(slopes) > 2 else (np.nan, np.nan)
        means   = g.groupby('period')[m].mean()
        trend.append(dict(dori=dori, areapair=areapair, measure=m, nses=len(slopes),
                          **{'mean_%gdeg' % k: v for k, v in means.items()},
                          slope_per_octave=np.mean(slopes) if len(slopes) else np.nan, t=t, p=p))
trend = pd.DataFrame(trend)
trend.to_csv(os.path.join(savedir, 'GN_sftf_trend.csv'), index=False)
pd.set_option('display.width', 250)
print(trend.round(4).to_string(index=False))


#%% Figure: the measures vs grating period (mean +- SEM over sessions, sessions as thin lines), iso and cross-tuned;
# dashed: expected if the measure scaled with the period (from the 6 deg value), for the spread measures only
clrs_dori = {0: 'k', 60: 'tab:orange'}
fig, axes = plt.subplots(len(areapairs), len(MEASURES), figsize=panel_figsize(len(MEASURES), len(areapairs)), squeeze=False)
periods   = np.array([PERIOD[s] for s in SPEEDS])
for iap, areapair in enumerate(areapairs):
    for im, (m, lab) in enumerate(MEASURES.items()):
        ax  = axes[iap, im]
        for dori in DORIS:
            g   = sub[(sub['areapair'] == areapair) & (sub['dori'] == dori)]
            P   = g.pivot(index='session_id', columns='period', values=m)[periods]
            ax.plot(periods, P.T.to_numpy(), color=clrs_dori[dori], linewidth=0.3, alpha=0.3)
            mu, se = P.mean(), P.sem()
            ax.errorbar(periods, mu, yerr=se, color=clrs_dori[dori], marker='o', markersize=3, capsize=2,
                        label=DORILABEL[dori])
            tr  = trend[(trend['dori'] == dori) & (trend['areapair'] == areapair) & (trend['measure'] == m)].iloc[0]
            ax.text(0.02, 0.98 - 0.1 * DORIS.index(dori), 'slope/oct %.3g, p=%.3f' % (tr['slope_per_octave'], tr['p']),
                    transform=ax.transAxes, fontsize=5, va='top', color=clrs_dori[dori])
            if m in ('ring_lambda', 'a2_centroid') and np.isfinite(mu.iloc[0]):
                ax.plot(periods, mu.iloc[0] * periods / periods[0], color=clrs_dori[dori], linestyle='--', linewidth=0.5)
        if m in ('ring_lambda', 'a2_centroid'):
            ax.set_ylim(bottom=0)
        else:
            ax.axhline(0, color='grey', linestyle=':', linewidth=0.5)
        ax.set_xscale('log', base=2)
        ax.set_xticks(periods, ['%g' % p for p in periods])
        ax.set_xlabel('Grating period (deg)')
        ax.set_ylabel(lab)
        ax.set_title(areapair, color=get_clr_area_pairs([areapair]))
axes[0, 0].legend(frameon=False, fontsize=5, loc='lower left')
fig.tight_layout()
my_savefig(fig, savedir, 'GN_sftf_harmonic_measures_vs_period')


#%% A2(r) and ring(r) profiles per condition (mean +- SEM over sessions): where in |ΔRF| the perpendicular
# enhancement and the radial decay lie, and whether they shift with the grating period
clrs_cond = dict(zip(CONDS, ['grey', '#1b9e77', '#7570b3', '#d95f02']))
for term in ['A2', 'ring']:
    fig, axes = plt.subplots(len(areapairs), len(DORIS), figsize=panel_figsize(len(DORIS), len(areapairs)), squeeze=False,
                             sharex=True)
    for iap, areapair in enumerate(areapairs):
        for io, dori in enumerate(DORIS):
            ax = axes[iap, io]
            for c in CONDS:
                v   = hres[c]['fit'][term][io, :, :, iap]
                ax.errorbar(rcent, np.nanmean(v, 0), yerr=stats.sem(v, axis=0, nan_policy='omit'), color=clrs_cond[c],
                            marker='o', markersize=2, capsize=1, linewidth=0.6, label=CONDLABEL[c])
            ax.axhline(0, color='grey', linestyle=':', linewidth=0.5)
            ax.axvspan(*params['deltarf_surround'], color='grey', alpha=0.1, linewidth=0)
            ax.set_title('%s, %s' % (areapair, DORILABEL[dori]), fontsize=6)
            ax.set_xlabel(u'|ΔRF| (deg)')
            ax.set_ylabel({'A2': 'A2 (<0: perpendicular)', 'ring': 'ring (corr.)'}[term])
    axes[0, 0].legend(frameon=False, fontsize=5)
    fig.tight_layout()
    my_savefig(fig, savedir, 'GN_sftf_%s_profiles' % term)

# %%


#%% k0 vs k1: perpendicular enhancement and ring center vs grating period (mean +- SEM over sessions), from the
# measures tables of both runs (run the script with K_FA = 1 and K_FA = 0 first)
fns     = {k: os.path.join(pipeline_dir('06l_GN_geometry_sftf', 'out', *([] if k == 1 else ['k0'])),
                           'GN_sftf_harmonic_measures.csv') for k in [0, 1]}
if all(os.path.exists(f) for f in fns.values()):
    mk      = pd.concat([pd.read_csv(f).assign(k=k) for k, f in fns.items()])
    mk      = mk[mk['cond'] != 'all']
    mk['period'] = mk['period'].astype(float)
    cmp_measures = ['perp_enh', 'ring_center']
    fig, axes = plt.subplots(len(cmp_measures), len(areapairs) * len(DORIS),
                             figsize=panel_figsize(len(areapairs) * len(DORIS), len(cmp_measures)), squeeze=False)
    rows    = []
    for im, mname in enumerate(cmp_measures):
        for iap, areapair in enumerate(areapairs):
            for io, dori in enumerate(DORIS):
                ax  = axes[im, iap * len(DORIS) + io]
                for k, col in zip([0, 1], ['grey', 'black']):
                    g   = mk[(mk['k'] == k) & (mk['areapair'] == areapair) & (mk['dori'] == dori)]
                    agg = g.groupby('period')[mname].agg(['mean', 'sem'])
                    ax.errorbar(agg.index, agg['mean'], agg['sem'], color=col, marker='o', ms=3, label='k%d' % k)
                    for per, x in g.groupby('period')[mname]:
                        x   = x.dropna()
                        rows.append(dict(k=k, areapair=areapair, dori=dori, measure=mname, period=per, nses=len(x),
                                         mean=x.mean(), sem=x.sem(), p=stats.ttest_1samp(x, 0).pvalue))
                ax.axhline(0, color='k', lw=0.5, ls=':')
                ax.set_xscale('log', base=2)
                ax.set_xticks(sorted(PERIOD.values()), ['%g' % v for v in sorted(PERIOD.values())])
                ax.set_title('%s, %s' % (areapair, DORILABEL[dori]), fontsize=6)
                ax.set_xlabel('grating period (deg)')
                if iap == 0 and io == 0:
                    ax.set_ylabel(mname)
                    ax.legend(frameon=False, fontsize=5)
    fig.tight_layout()
    my_savefig(fig, pipeline_dir('06l_GN_geometry_sftf', 'out'), 'GN_sftf_k0_vs_k1')
    cmp_tab = pd.DataFrame(rows)
    cmp_tab.to_csv(os.path.join(pipeline_dir('06l_GN_geometry_sftf', 'out'), 'GN_sftf_k0_vs_k1.csv'), index=False)
    print(cmp_tab.round(5).to_string())
