# -*- coding: utf-8 -*-
"""
Analysis of 06p: the GR iso-tuned perpendicular enhancement at k = 0 (06e) is a composition (Simpson) confound.
1. RF sampling on the screen: fraction of surround pairs (20-50 deg) separated mainly in elevation, per protocol and
   area pair, and per source preferred orientation the fraction of rotated surround pairs on the motion axis.
2. Correlation level of iso-tuned pairs per source preferred orientation (surround), k0 vs k1.
3. Perpendicular enhancement (-4/pi * surround A2) per protocol, area pair and Δori group (iso, ortho, all), k0 / k1:
   naive harmonic fit (as 06d-06f, 07b-07d) vs predicted from the composition alone (each pair's correlation replaced
   by the mean of its source-preferred-orientation x |ΔRF| bin: no angular dependence) vs stratified harmonic fit
   (geom_lib.fit_harmonic(strata=source preferred orientation): angular terms within preferred orientations).
4. Maps (GR V1-V1 iso, k0 and k1): observed, composition-only, and observed - composition.
5. Shared fluctuation of the stimulus-driven V1 population per stimulus direction (horizontal vs vertical motion),
   before and after regressing out running and eye movements.
6. Stimulus frame (ΔRF rotated by the stimulus direction): observed vs composition (direction x |ΔRF|) vs residual.
"""

#%% ###################################################
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.corr_lib import session_mean_map
from rfgeometry.utils.geom_lib import fit_harmonic, harmonic_csi, bin_pairs_2d, map_bins
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

savedir     = pipeline_dir('06q_ana_shared_mode_anisotropy', 'out')
resultdir   = pipeline_dir('06p_run_shared_mode_anisotropy', 'store')
PROTOCOLS   = ['GR', 'GN', 'SP']
AREAPAIRS   = ['V1-V1', 'PM-PM', 'V1-PM', 'PM-V1']
KS          = {'k0': 'corr', 'k1': 'corr1'}
redges      = np.arange(0, 55, 5)
SURR        = params['deltarf_surround']
if not os.path.exists(os.path.join(resultdir, 'stimulus_frame_GR.pkl')):
    raise FileNotFoundError('run 06p_run_shared_mode_anisotropy first')


def perp(r, theta, y, w, strata=None):
    """Perpendicular enhancement = -harmonic CSI (perpendicular - collinear, surround, correlation units)."""
    return -harmonic_csi(fit_harmonic(r, theta, y, redges, weights=w, direction=False, strata=strata), redges)


def load_pairs(protocol, ap):
    out = []
    for fn in sorted(glob.glob(os.path.join(resultdir, 'pairs_%s_*_%s.pkl' % (protocol, ap)))):
        P = pd.read_pickle(fn)
        P['ax_src'] = np.mod(P['pref_src'], 180)             # source preferred orientation (stratum)
        P['rb']     = np.digitize(P['r'], redges)
        out.append(P)
    return out


def mean_sem_p(v, popmean=0):
    v   = pd.Series(v).dropna()
    return v.mean(), v.sem(), (stats.ttest_1samp(v, popmean).pvalue if len(v) > 2 else np.nan), len(v)


#%% 1 + 2. Sampling and iso correlation level per source preferred orientation
rows_s, rows_l = [], []
for protocol in PROTOCOLS:
    for ap in AREAPAIRS:
        for P in load_pairs(protocol, ap):
            S   = P[(P['r'] >= SURR[0]) & (P['r'] <= SURR[1])]
            rows_s.append(dict(protocol=protocol, ap=ap, session_id=P['session_id'].iloc[0],
                               frac_elev=np.mean(np.abs(np.sin(S['theta_scr'])) > np.abs(np.cos(S['theta_scr'])))))
            if protocol == 'GR' and ap in ('V1-V1', 'PM-PM'):
                Si  = S[S['dori'] == 0]
                for ax, G in Si.groupby('ax_src'):
                    rows_l.append(dict(ap=ap, session_id=P['session_id'].iloc[0], ax=ax, n=len(G),
                                       frac_motion=np.mean(np.abs(np.sin(G['theta'])) > np.abs(np.cos(G['theta']))),
                                       k0=np.average(G['corr'], weights=G['w']), k1=np.average(G['corr1'], weights=G['w'])))
samp    = pd.DataFrame(rows_s)
lvl     = pd.DataFrame(rows_l)
samp.to_csv(os.path.join(savedir, 'sampling_frac_elevation.csv'), index=False)
lvl.to_csv(os.path.join(savedir, 'iso_level_per_pref_GR.csv'), index=False)
print(samp.groupby(['protocol', 'ap'])['frac_elev'].agg(['mean', 'sem', 'count']).round(3))

fig, axes = plt.subplots(2, 3, figsize=panel_figsize(3, 2))
for iap, ap in enumerate(['V1-V1', 'PM-PM']):
    L       = lvl[(lvl['ap'] == ap) & (lvl['n'] >= 50)]
    axs     = np.sort(L['ax'].unique())
    for ic, (col, ylab) in enumerate([('frac_motion', 'frac. surround pairs\non motion axis'),
                                      ('k0', 'iso corr. k0 (surround)'), ('k1', 'iso corr. k1 (surround)')]):
        ax  = axes[iap, ic]
        g   = L.groupby('ax')[col]
        ax.errorbar(axs, g.mean()[axs], g.sem()[axs], color='k', marker='o', ms=3)
        if col == 'frac_motion':
            ax.axhline(0.5, color='grey', ls=':', lw=0.5)
        ax.set_xticks([0, 45, 90, 135])
        ax.set_xlabel('source pref. orientation (deg)\n0 = horizontal bar, 90 = vertical bar')
        ax.set_ylabel(ylab)
        ax.set_title('GR %s iso (Δori 0)' % ap, fontsize=6)
    for k in ['k0', 'k1']:
        w   = L.pivot_table(index='session_id', columns='ax', values=k)
        if 0 in w and 90 in w:
            p = stats.ttest_rel(w[90], w[0], nan_policy='omit').pvalue
            axes[iap, 1 if k == 'k0' else 2].text(0.05, 0.92, '90 vs 0: p=%.3g' % p, transform=axes[iap, 1 if k == 'k0' else 2].transAxes, fontsize=5)
fig.tight_layout()
my_savefig(fig, savedir, 'Sampling_and_iso_level_per_pref_GR')


#%% 3. Naive vs composition-only vs stratified perpendicular enhancement, all protocols and area pairs
rows    = []
for protocol in PROTOCOLS:
    for ap in AREAPAIRS:
        for P in load_pairs(protocol, ap):
            dmax    = np.nanmax(P['dori'])
            for sel, m in [('iso', P['dori'] == 0), ('ortho', P['dori'] == dmax), ('all', P['dori'].notna())]:
                Q   = P[m]
                if len(Q) < 1000:
                    continue
                row = dict(protocol=protocol, ap=ap, session_id=Q['session_id'].iloc[0], sel=sel, npairs=len(Q))
                for k, col in KS.items():
                    pred    = Q.groupby(['ax_src', 'rb'])[col].transform('mean')
                    row['naive_' + k]       = perp(Q['r'], Q['theta'], Q[col], Q['w'])
                    row['composition_' + k] = perp(Q['r'], Q['theta'], pred, Q['w'])
                    row['stratified_' + k]  = perp(Q['r'], Q['theta'], Q[col], Q['w'], strata=Q['ax_src'])
                rows.append(row)
    print(protocol, flush=True)
perpdf  = pd.DataFrame(rows)
perpdf.to_csv(os.path.join(savedir, 'perp_enhancement_naive_composition_stratified.csv'), index=False)
summ    = []
for (protocol, ap, sel), G in perpdf.groupby(['protocol', 'ap', 'sel'], sort=False):
    for c in [c for c in G.columns if c.startswith(('naive', 'composition', 'stratified'))]:
        m, s, p, n = mean_sem_p(G[c])
        summ.append(dict(protocol=protocol, ap=ap, sel=sel, measure=c, mean=m, sem=s, p=p, nses=n))
summ    = pd.DataFrame(summ)
summ.to_csv(os.path.join(savedir, 'perp_enhancement_summary.csv'), index=False)
print(summ[summ['sel'] == 'iso'].pivot_table(index=['protocol', 'ap'], columns='measure', values='mean').round(4))

# figure: iso pairs, naive vs stratified (k0, k1) per protocol and within-area pair, composition as open marker
fig, axes = plt.subplots(1, 3, figsize=panel_figsize(3, 1), sharey=True)
for ip, protocol in enumerate(PROTOCOLS):
    ax  = axes[ip]
    for iap, ap in enumerate(['V1-V1', 'PM-PM', 'V1-PM']):
        for ik, k in enumerate(KS):
            for im, (meas, mk, fc) in enumerate([('naive', 'o', 'k'), ('composition', 'o', 'none'), ('stratified', 's', 'tab:blue')]):
                r_ = summ[(summ['protocol'] == protocol) & (summ['ap'] == ap) & (summ['sel'] == 'iso') &
                          (summ['measure'] == '%s_%s' % (meas, k))]
                if len(r_) == 0:
                    continue
                xpos = iap * 3 + ik * 1.2 + (im - 1) * 0.3
                ax.errorbar(xpos, r_['mean'], r_['sem'], marker=mk, mfc=fc, mec='k' if fc != 'tab:blue' else fc,
                            color='k' if fc != 'tab:blue' else fc, ms=3, ls='none',
                            label=meas if (iap == 0 and ik == 0) else None)
                if r_['p'].iloc[0] < 0.05:
                    ax.text(xpos, r_['mean'].iloc[0] + r_['sem'].iloc[0], '*', ha='center', fontsize=6)
    ax.axhline(0, color='grey', lw=0.5, ls=':')
    ax.set_xticks([0, 1.2, 3, 4.2, 6, 7.2], ['V1 k0', 'V1 k1', 'PM k0', 'PM k1', 'V1→PM k0', 'V1→PM k1'], rotation=45, ha='right')
    ax.set_title('%s, iso-tuned pairs' % protocol, fontsize=6)
axes[0].set_ylabel('perpendicular enhancement\n(perp. - coll., surround, corr.)')
axes[0].legend(frameon=False, fontsize=5)
fig.tight_layout()
my_savefig(fig, savedir, 'Perp_enhancement_naive_composition_stratified_iso')


#%% 4. Maps, GR V1-V1 iso: observed, composition-only, observed - composition (session means)
binedges, bincenters = map_bins()
X, Y    = np.meshgrid(bincenters, bincenters)
fig, axes = plt.subplots(2, 3, figsize=panel_figsize(3, 2))
for ik, (k, col) in enumerate(KS.items()):
    maps    = {m: ([], []) for m in ['observed', 'composition', 'observed - composition']}
    for P in load_pairs('GR', 'V1-V1'):
        Q   = P[P['dori'] == 0]
        if len(Q) < 1000:
            continue
        pred = Q.groupby(['ax_src', 'rb'])[col].transform('mean').to_numpy()
        ring = Q.groupby('rb')[col].transform('mean').to_numpy()
        for m, v in [('observed', Q[col].to_numpy()), ('composition', pred),
                     ('observed - composition', Q[col].to_numpy() - pred + ring)]:
            s, n = bin_pairs_2d(Q['x'].to_numpy(), Q['y'].to_numpy(), v, Q['w'].to_numpy(), binedges)
            maps[m][0].append(s / np.where(n > 0, n, np.nan)); maps[m][1].append(n)
    vals    = {m: session_mean_map(np.array(a), np.array(b), gaussian_sigma=params['gaussian_sigma'])[0]
               for m, (a, b) in maps.items()}
    allv    = np.concatenate([v[np.isfinite(v)] for v in vals.values()])
    vmin, vmax = np.percentile(allv, [2, 98])
    for im, (m, v) in enumerate(vals.items()):
        ax  = axes[ik, im]
        pc  = ax.pcolor(X, Y, v, vmin=vmin, vmax=vmax, cmap='magma')
        ax.set_facecolor('grey')
        ax.set_xlim(-50, 50); ax.set_ylim(-50, 50); ax.set_aspect('equal')
        for rr in SURR:
            ax.add_patch(plt.Circle((0, 0), rr, color='white', fill=False, ls='--', lw=0.4))
        ax.set_title('%s, %s' % (k, m) + ('\n(+ ring)' if m.startswith('observed -') else ''), fontsize=6)
        ax.set_xlabel('Δ deg collinear')
        if im == 0:
            ax.set_ylabel('Δ deg motion axis')
    fig.colorbar(pc, ax=axes[ik, -1], fraction=0.046)
fig.suptitle('GR V1-V1 iso-tuned (Δori 0): composition = source pref. orientation x |ΔRF| bin means', fontsize=7)
fig.tight_layout()
my_savefig(fig, savedir, 'Maps_GR_V1_iso_observed_composition')


#%% 5. Shared fluctuation of the driven V1 population per stimulus direction, with behaviour regressed out
B       = pd.read_pickle(os.path.join(resultdir, 'driven_shared_variance_GR.pkl'))
B['hv'] = np.where(np.isin(B['dir'], [90, 270]), 'horizontal', np.where(np.isin(B['dir'], [0, 180]), 'vertical', 'oblique'))
fig, axes = plt.subplots(1, 2, figsize=panel_figsize(2, 1))
ax      = axes[0]
for pop, clr in [('drv', 'k'), ('oth', 'grey')]:
    g   = B.groupby('dir')['var_%s' % pop]
    ax.errorbar(g.mean().index, g.mean(), g.sem(), color=clr, marker='o', ms=2,
                label='driven (|stim - pref| <= 22.5)' if pop == 'drv' else 'orthogonal (>= 67.5)')
ax.set_xticks(np.arange(0, 360, 90))
ax.set_xlabel('stimulus direction (deg; 90/270 = horizontal motion)')
ax.set_ylabel('var. population-mean residual')
ax.legend(frameon=False, fontsize=5)
ax      = axes[1]
E       = B[B['has_eye'] & (B['hv'] != 'oblique')]
rows_h  = []
for ic, c in enumerate(['var_drv', 'var_drv_res_run', 'var_drv_res_eye', 'var_drv_res_all']):
    w   = E.groupby(['session_id', 'hv'])[c].mean().unstack()
    p   = stats.ttest_rel(w['horizontal'], w['vertical']).pvalue
    for ih, hv in enumerate(['vertical', 'horizontal']):
        ax.bar(ic + (ih - 0.5) * 0.35, w[hv].mean(), 0.35, yerr=w[hv].sem(), color=['tab:gray', 'k'][ih],
               label=hv + ' motion' if ic == 0 else None)
    ax.text(ic, w.values.max() * 1.02, 'h/v %.2f\np=%.2g' % (w['horizontal'].mean() / w['vertical'].mean(), p),
            ha='center', fontsize=5)
    rows_h.append(dict(measure=c, horizontal=w['horizontal'].mean(), vertical=w['vertical'].mean(), p=p, nses=len(w)))
ax.set_xticks(range(4), ['raw', '- running', '- eye', '- running, eye'], rotation=30, ha='right')
ax.set_ylabel('var. driven population residual')
ax.legend(frameon=False, fontsize=5)
fig.tight_layout()
my_savefig(fig, savedir, 'Driven_shared_variance_per_direction_GR')
pd.DataFrame(rows_h).to_csv(os.path.join(savedir, 'driven_shared_variance_horizontal_vertical.csv'), index=False)
print(pd.DataFrame(rows_h).round(4))


#%% 6. Stimulus frame: observed vs composition (direction x |ΔRF|) vs residual, and the level per motion axis
C       = pd.read_pickle(os.path.join(resultdir, 'stimulus_frame_GR.pkl'))
rows_c  = []
for (k, sel), G in C.groupby(['k', 'pairs']):
    row = dict(k=k, pairs=sel, nses=len(G))
    for c in ['obs', 'comp', 'resid']:
        row[c], row[c + '_sem'], row[c + '_p'], _ = mean_sem_p(G[c])
    row['level_horizontal'], row['level_vertical'] = G['level_horizontal'].mean(), G['level_vertical'].mean()
    row['level_p'] = stats.ttest_rel(G['level_horizontal'], G['level_vertical']).pvalue
    rows_c.append(row)
stim    = pd.DataFrame(rows_c)
stim.to_csv(os.path.join(savedir, 'stimulus_frame_GR.csv'), index=False)
print(stim.round(4).to_string())
