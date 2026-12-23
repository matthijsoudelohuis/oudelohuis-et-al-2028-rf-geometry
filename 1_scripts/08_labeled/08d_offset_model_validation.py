# -*- coding: utf-8 -*-
"""
Offset model for labeled vs unlabeled source neurons, explained and validated on simulated data (no recorded data).
The question of 08a-08c: does the ΔRF geometry of the correlations of labeled projection neurons (V1lab = feedforward,
PMlab = feedback) with unlabeled partners (in the same or the other area) differ from that of unlabeled neurons?
Labeled neurons are few (PM: median ~35 per session), so fitting their maps with the full harmonic model (ring, A2, B2,
A1 per 5 deg |ΔRF| bin: ~40 parameters) and subtracting is noisy. The offset model (geom_lib.fit_offset_model) fits,
per session, all pairs jointly:
    corr(r, θ) = baseline(r, θ) + lab * [ c_level + c_center G(r) + S(r) (a2 cos2θ + a1 sinθ + b2 sin2θ) ]
baseline = the harmonic model per |ΔRF| bin, shared by all pairs and so estimated mostly from the unlabeled-source pairs;
lab = 1 for pairs with a labeled source; G(r) = exp(-r^2 / 2 σ_c^2), σ_c = 10 deg (center), also added to the baseline
for all pairs (the per-bin baseline is flat within a 5 deg bin and cannot follow the steep center peak; without the
shared term the labeled center offset absorbs part of that misfit: +0.0006 bias here); S(r) = 1 in the surround
(params['deltarf_surround'], 20-50 deg). Five offsets, in correlation units: level (all |ΔRF|), center (extra at matched
RFs), a2 (> 0: more collinear, < 0: more perpendicular; 4/π a2 = the change of collinear - perpendicular), a1 (> 0:
more ahead, < 0: more behind along the source's preferred direction), b2 (oblique: a control, expected 0).
Inference: per session offsets, then mean +- SEM and a t-test across sessions (as all other analyses).

Simulation: sessions with uniformly scattered RFs of source (unlabeled and labeled) and target (unlabeled, other or
same area) neurons, source preferred directions in 22.5 deg steps, rotation as extract_pairs; true correlations =
baseline map (an across-area-like ring with perpendicular surround structure) + a labeled-specific difference
(scenarios: none, level, stronger / weaker center, more collinear, more perpendicular, ahead, behind, broader
radial decay, a smoothly varying perpendicular profile, center + perpendicular), plus noise: per-pair noise
(SIGMA_PAIR) and per-neuron random offsets of source and target neurons (pairs sharing a neuron are not independent).
'True' offsets: the offset model fitted to the noise-free data (for the scenarios that are not exactly in the model,
the best approximation by the five offset terms). Compared estimator: separate harmonic fits of labeled and unlabeled
pairs, difference projected onto the same five terms (geom_lib.separate_fit_offsets).
Figures: 1 the model (baseline, basis functions, scenario difference maps); 2 recovery per scenario (one simulated
experiment of NSES sessions); 3 calibration: false positive rate without a difference and the spread of the
estimates for the offset model vs separate fits, for several numbers of labeled neurons.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.geom_lib import (fit_offset_model, separate_fit_offsets, offset_basis, OFFSET_TERMS,
                                       OFFSET_LABELS)
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

savedir     = pipeline_dir('08d_offset_model_validation', 'out')

redges      = np.arange(0, 55, 5)               # |ΔRF| bins of the baseline (deg), as 06d-06f / 08c
NSES        = 12                                # sessions per simulated experiment
NLAB        = 35                                # labeled source neurons per session (PM median ~35)
NUNL        = 300                               # unlabeled source neurons per session
NTGT        = 500                               # (unlabeled) target neurons per session
FIELD       = (80, 50)                          # deg, azimuth x elevation range of the RF centers
SIGMA_PAIR  = 0.05                              # per-pair noise SD (correlation units)
SD_NEURON   = 0.005                             # SD of per-neuron random offsets (source and target)
EFFECT      = 0.004                             # size of the simulated labeled-specific differences (corr.)
NREP        = 30                                # simulated experiments for the calibration
NLABS       = [10, 35, 100]                     # numbers of labeled neurons for the calibration
SEED        = 0
TERMLABEL   = {'level': 'level', 'center': 'center', 'A2s': 'a2 (coll.+)', 'A1s': 'a1 (ahead+)', 'B2s': 'b2 (obl.)'}


#%% Ground truth: baseline (unlabeled) map and labeled - unlabeled difference scenarios, as functions of (r, θ)
def _bump(r, mu=30, sd=10):
    return np.exp(-(r - mu) ** 2 / (2 * sd ** 2))

def baseline(r, th):
    """Across-area-like baseline: ring decaying with |ΔRF| and perpendicular (motion-axis) surround structure."""
    return 0.006 + 0.02 * np.exp(-r / 12) - 0.002 * _bump(r) * np.cos(2 * th)

def _basis(term, r, th):
    return offset_basis(r, th, terms=(term,))[term]

d = EFFECT
SCENARIOS = {
    'none':                   lambda r, th: 0 * r,
    'level +':                lambda r, th: d * _basis('level', r, th),
    'center +':               lambda r, th: d * _basis('center', r, th),
    'center -':               lambda r, th: -d * _basis('center', r, th),
    'collinear +':            lambda r, th: d * _basis('A2s', r, th),
    'perpendicular +':        lambda r, th: -d * _basis('A2s', r, th),
    'ahead +':                lambda r, th: d * _basis('A1s', r, th),
    'behind +':               lambda r, th: -d * _basis('A1s', r, th),
    'broader decay\n(λ 12 -> 18 deg)': lambda r, th: 0.02 * (np.exp(-r / 18) - np.exp(-r / 12)),
    'perpendicular,\nsmooth profile':  lambda r, th: -d * _bump(r) * np.cos(2 * th),
    'center + and\nperpendicular +':   lambda r, th: d * _basis('center', r, th) - d * _basis('A2s', r, th),
}


def simulate_session(rng, scenario, nlab=NLAB, nunl=NUNL, ntgt=NTGT, noise=True):
    """Pairs (all source x target with |ΔRF| <= redges[-1]) of one simulated session: r, θ (rotated ΔRF), lab, corr."""
    nsrc    = nlab + nunl
    src     = rng.uniform(-0.5, 0.5, (nsrc, 2)) * FIELD            # (az, el)
    tgt     = rng.uniform(-0.5, 0.5, (ntgt, 2)) * FIELD
    pref    = rng.choice(np.arange(0, 360, 22.5), nsrc)
    lab_n   = np.arange(nsrc) < nlab
    d_az    = tgt[None, :, 0] - src[:, None, 0]                     # target - source
    d_el    = tgt[None, :, 1] - src[:, None, 1]
    t       = np.deg2rad(360 - pref)[:, None]                       # rotation as extract_pairs
    c, s    = np.cos(t), np.sin(t)
    d_el, d_az = c * d_el - s * d_az, s * d_el + c * d_az
    r, th   = np.hypot(d_az, d_el), np.arctan2(d_el, d_az)
    lab     = np.repeat(lab_n[:, None], ntgt, axis=1)
    y       = baseline(r, th) + lab * SCENARIOS[scenario](r, th)
    if noise:
        y   = y + rng.normal(0, SD_NEURON, (nsrc, 1)) + rng.normal(0, SD_NEURON, (1, ntgt)) + \
              rng.normal(0, SIGMA_PAIR, r.shape)
    keep    = r <= redges[-1]
    return r[keep], th[keep], lab[keep], y[keep]


def fit_both(r, th, lab, y):
    return (fit_offset_model(r, th, y, lab, redges)['offsets'], separate_fit_offsets(r, th, y, lab, redges))


def run_experiment(rng, scenario, nses=NSES, **simkw):
    """Offsets per session for both estimators: DataFrame (session, estimator, term, value)."""
    rows = []
    for ises in range(nses):
        off, sep = fit_both(*simulate_session(rng, scenario, **simkw))
        rows += [dict(session=ises, estimator=e, term=k, value=v[k]) for e, v in (('offset', off), ('separate', sep))
                 for k in OFFSET_TERMS]
    return pd.DataFrame(rows)


#%% True offsets per scenario: the offset model on noise-free data (large session)
rng         = np.random.default_rng(SEED)
truth       = {}
for sc in SCENARIOS:
    r, th, lab, y = simulate_session(rng, sc, nlab=300, nunl=300, noise=False)
    truth[sc]   = fit_offset_model(r, th, y, lab, redges)['offsets']
truth_df    = pd.DataFrame(truth).T
truth_df.to_csv(os.path.join(savedir, 'True_offsets_per_scenario.csv'))
print(truth_df.round(5))


#%% Figure 1: the model. Top: baseline map and the offset basis functions; bottom: labeled - unlabeled difference
# maps of the scenarios. Rotated ΔRF coordinates: x = collinear (source's preferred orientation), y = motion axis
# (+ = ahead of the source along its preferred direction), as in the maps of 06/07/08.
grid        = np.arange(-50, 51, 1.0)
GX, GY      = np.meshgrid(grid, grid)
GR_, GTH    = np.hypot(GX, GY), np.arctan2(GY, GX)
out50       = GR_ > 50

def _show(ax, Z, title, cmap='RdBu_r', sym=True):
    Z       = np.where(out50, np.nan, Z)
    lim     = np.nanmax(np.abs(Z)) if sym else None
    pc      = ax.pcolormesh(GX, GY, Z, cmap=cmap, vmin=-lim if sym else None, vmax=lim if sym else None,
                            shading='auto')
    for rr in params['deltarf_surround']:
        ax.add_patch(plt.Circle((0, 0), rr, color='k', fill=False, linestyle=':', linewidth=0.4))
    ax.set_aspect('equal')
    ax.set_xticks([-50, 0, 50])
    ax.set_yticks([-50, 0, 50])
    ax.set_title(title, fontsize=6)
    plt.colorbar(pc, ax=ax, fraction=0.046, pad=0.02)

show_sc     = ['center +', 'collinear +', 'perpendicular +', 'behind +', 'broader decay\n(λ 12 -> 18 deg)',
               'center + and\nperpendicular +']
fig, axes   = plt.subplots(2, 6, figsize=panel_figsize(6, 2))
_show(axes[0, 0], baseline(GR_, GTH), 'baseline (unlabeled):\nring + perpendicular surround', cmap='magma', sym=False)
for i, k in enumerate(OFFSET_TERMS):
    _show(axes[0, i + 1], offset_basis(GR_, GTH, terms=(k,))[k], 'offset basis: %s' % OFFSET_LABELS[k].replace(': ', ':\n'))
for i, sc in enumerate(show_sc):
    _show(axes[1, i], SCENARIOS[sc](GR_, GTH), 'lab - unl: %s' % sc)
for ax in axes[:, 0]:
    ax.set_ylabel(u'Δ deg motion axis')
for ax in axes[1]:
    ax.set_xlabel(u'Δ deg collinear')
fig.suptitle('Offset model: corr = baseline(r, θ) [all pairs] + lab × Σ offset_k basis_k(r, θ) [labeled-source pairs]',
             fontsize=7)
fig.tight_layout()
my_savefig(fig, savedir, 'Offset_model_explained')


#%% Figure 2: recovery per scenario, one simulated experiment of NSES sessions (mean +- SEM over sessions; * p < 0.05,
# t-test across sessions); offset model (black) vs separate fits (grey), true offsets (orange bars)
rng         = np.random.default_rng(SEED + 1)
rec         = pd.concat([run_experiment(rng, sc).assign(scenario=sc) for sc in SCENARIOS])
rec.to_csv(os.path.join(savedir, 'Recovery_per_scenario.csv'), index=False)

ncol        = 4
nrow        = int(np.ceil(len(SCENARIOS) / ncol))
fig, axes   = plt.subplots(nrow, ncol, figsize=panel_figsize(ncol, nrow), sharey=True)
xs          = np.arange(len(OFFSET_TERMS))
for ax, sc in zip(axes.flat, SCENARIOS):
    ax.bar(xs, [truth[sc][k] for k in OFFSET_TERMS], width=0.7, color='#fdae6b', label='true')
    for e, dx, clr in (('offset', -0.15, 'k'), ('separate', 0.15, 'grey')):
        g   = rec[(rec['scenario'] == sc) & (rec['estimator'] == e)]
        m   = [g[g['term'] == k]['value'].mean() for k in OFFSET_TERMS]
        se  = [g[g['term'] == k]['value'].sem() for k in OFFSET_TERMS]
        ps  = [stats.ttest_1samp(g[g['term'] == k]['value'], 0)[1] for k in OFFSET_TERMS]
        ax.errorbar(xs + dx, m, yerr=se, fmt='o', color=clr, markersize=2.5, capsize=1.5, linewidth=0.7,
                    markerfacecolor=clr if e == 'offset' else 'white', label='%s model' % e if e == 'offset' else 'separate fits')
        for x, mm, s_, p in zip(xs + dx, m, se, ps):
            if p < 0.05:
                ax.text(x, mm + s_ + 0.0004, '*', ha='center', fontsize=6, color=clr)
    ax.axhline(0, color='k', linewidth=0.4)
    ax.set_xticks(xs, [TERMLABEL[k] for k in OFFSET_TERMS], rotation=45, ha='right', fontsize=5)
    ax.set_title(sc, fontsize=6)
for ax in axes.flat[len(SCENARIOS):]:
    ax.set_axis_off()
for ax in axes[:, 0]:
    ax.set_ylabel('Offset (corr.)')
axes.flat[0].legend(frameon=False, fontsize=5)
fig.suptitle('Recovery of labeled - unlabeled differences, %d simulated sessions, %d labeled / %d unlabeled sources'
             % (NSES, NLAB, NUNL), fontsize=7)
fig.tight_layout()
my_savefig(fig, savedir, 'Offset_model_recovery')


#%% Figure 3: calibration. NREP simulated experiments without a labeled-specific difference ('none') and with a
# perpendicular difference, for several numbers of labeled neurons: false positive rate (p < 0.05, t-test across
# sessions) per term, the spread of the per-session estimates (SD across sessions), and the power for a2
rng         = np.random.default_rng(SEED + 2)
cal_rows    = []
for nlab in NLABS:
    for sc in ['none', 'perpendicular +']:
        for rep in range(NREP):
            ex  = run_experiment(rng, sc, nlab=nlab)
            for (e, k), g in ex.groupby(['estimator', 'term']):
                cal_rows.append(dict(nlab=nlab, scenario=sc, rep=rep, estimator=e, term=k, mean=g['value'].mean(),
                                     sd=g['value'].std(), p=stats.ttest_1samp(g['value'], 0)[1]))
        print('nlab %d done' % nlab)
cal         = pd.DataFrame(cal_rows)
cal.to_csv(os.path.join(savedir, 'Calibration.csv'), index=False)
summ        = cal.groupby(['nlab', 'scenario', 'estimator', 'term']).agg(rate_p05=('p', lambda p: np.mean(p < 0.05)),
                                                                        sd_sessions=('sd', 'mean'),
                                                                        mean=('mean', 'mean')).reset_index()
summ.to_csv(os.path.join(savedir, 'Calibration_summary.csv'), index=False)
pd.set_option('display.width', 250)
print(summ.round(5).to_string(index=False))

fig, axes   = plt.subplots(1, 3, figsize=panel_figsize(3, 1))
clr_n       = dict(zip(NLABS, ['#c6dbef', '#4292c6', '#08306b']))
for nlab in NLABS:
    for e, mk in (('offset', 'o'), ('separate', 's')):
        g   = summ[(summ['nlab'] == nlab) & (summ['estimator'] == e) & (summ['scenario'] == 'none')].set_index('term').loc[list(OFFSET_TERMS)]
        kw  = dict(color=clr_n[nlab], marker=mk, markersize=3, linewidth=0.7, linestyle='-' if e == 'offset' else '--',
                   markerfacecolor=clr_n[nlab] if e == 'offset' else 'white')
        axes[0].plot(xs, g['rate_p05'], label='%d lab, %s' % (nlab, e), **kw)
        axes[1].plot(xs, g['sd_sessions'], **kw)
        gp  = summ[(summ['nlab'] == nlab) & (summ['estimator'] == e) & (summ['scenario'] == 'perpendicular +')
                   & (summ['term'] == 'A2s')]
        axes[2].bar(NLABS.index(nlab) + (-0.2 if e == 'offset' else 0.2), gp['rate_p05'].iloc[0], width=0.35,
                    color=clr_n[nlab], edgecolor='k', linewidth=0.4, hatch=None if e == 'offset' else '///')
axes[0].axhline(0.05, color='k', linestyle=':', linewidth=0.5)
axes[0].set_ylabel('False positive rate (p < 0.05)\nno labeled difference')
axes[0].set_ylim(0, 0.3)
axes[1].set_ylabel('SD of per-session estimates (corr.)')
for ax in axes[:2]:
    ax.set_xticks(xs, [TERMLABEL[k] for k in OFFSET_TERMS], rotation=45, ha='right', fontsize=5)
axes[0].legend(frameon=False, fontsize=4)
axes[2].set_xticks(range(len(NLABS)), ['%d lab' % n for n in NLABS])
axes[2].set_ylabel('Power: a2 detected (p < 0.05)\nperpendicular + %.3f' % EFFECT)
axes[2].set_title('solid: offset model, hatched: separate', fontsize=5)
fig.suptitle('Calibration over %d simulated experiments of %d sessions' % (NREP, NSES), fontsize=7)
fig.tight_layout()
my_savefig(fig, savedir, 'Offset_model_calibration')

# %%
