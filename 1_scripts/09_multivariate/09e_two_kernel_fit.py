# -*- coding: utf-8 -*-
"""
Two-kernel model fitted to the full V1 x PM noise correlation matrix (model and simulation: 09d,
rfgeometry.utils.twokernel_lib). Proof of principle.

Data: GR noise correlations with the first FA factor removed per area and direction (k = 1, 01b noise_corr_FA),
V1 x PM block of each session; cells with a v2 shuffle-significant, non-outlier RF (corrsign_lib.rf_ok 'sig').
Model (every pair, no binning), 'shared kernel + shrunk band':
    C_ij = b_i + b'_j + sum_r g^r_i g'^r_j + a_c Kc_ij + a_s Ks_ij + m_i m'_j Bc_ij + s_i s'_j Bs_ij
d = |ΔRF| (deg); Kc = exp(-d / lam), Ks = exp(-(d - mu)^2 / (2 sig^2)): the full kernels, one amplitude (a_c, a_s) for
all pairs, carrying the population ΔRF structure. Bc, Bs: the kernel bands (Kc, Ks minus their rank-Q_REMOVE SVD
approximation, unit RMS; twokernel_lib.remove_lowrank) with per-cell loadings m, s shrunk toward 0 by a ridge (BAND_RIDGE,
chosen per session on a validation split of the training pairs). g: a rank-GAIN_RANK non-retinotopic gain part.
Fitted jointly by alternating least squares (twokernel_lib.fit_als, shared amplitudes refitted every iteration).
Section 1: kernel shapes fixed, lam = 15, mu = 35, sig = 15 deg. Section 2 (to do): shapes fitted within bounds
(lam 10-25, mu 20-50, sig 10-25 deg).
Held-out test (cheap): 10% of the pairs held out (test), 10% of the rest for the ridge choice (validation). Held-out R^2
of: offsets + gain (baseline), + shared kernels, + shared kernels + band (ridge chosen on validation), and the same with
RF positions shuffled across cells within area (N_SHUFFLE shuffles: same cells and correlations, retinotopy destroyed).
Amplitudes a_c, a_s from the fit on all pairs, with the shuffled amplitudes as the null.
ΔRF binning (display only): 5 deg.

Why this construction (December 28 2026, GR, 8 sessions; earlier versions in the git history):
1. Per-cell kernel loadings on the full kernels (C = offsets + m_i m'_j Kc + s_i s'_j Ks, also with a gain term): RF
   shuffled kernels gained as much held-out R^2 as real ones (rank-1 gain: +m+s 84 vs 84 x1e-3). K (RF position x RF
   position) is close to low rank (rank 1: 70-100% of its variance) and m_i m'_j phi_i psi_j = (m_i phi_i)(m'_j psi_j)
   is a free rank-1 term when m, m' are free: the kernel terms act as extra generic low-rank components.
2. Per-cell loadings on the band only (K minus rank q): shuffles stop gaining, real mostly beats shuffled (two-kernel,
   gain rank 3, q = 6: +7.8 +- 2.7 x1e-3, p = 0.02, 1 of 12 settings), but no gain over the baseline (overfitting),
   and the population decay then leaked into the offsets (a cell with many matched partners has a higher row mean
   because of the decay): offsets alone reproduced about half of the near-RF elevation of the binned profile, offsets
   fitted on far pairs only (> 30 deg) did not (5-deg bin: data 4.55, offsets all pairs 3.41, far pairs 2.31 x1e-3;
   in 2 of 8 sessions far-pair offsets still decay: composition). Hence the shared full kernels here.
Simulation (realistic SNR: a_c 0.005, a_s -0.002, band amplitude 0.002, noise SD 0.04 per pair, 600 x 120 cells):
shared amplitudes recovered (a_c 0.0043-0.0046, a_s -0.0021 to -0.0023), per-cell band loadings not (r = 0.05-0.17).
Shared amplitude vs gain: Kc is mostly low rank, so a_c is identified only from the part of Kc beyond the gain rank;
more gain ranks = a noisier a_c (GAIN_RANK switch).
Result (December 28 2026, 7 sessions with matched-RF pairs, 2 shuffles; x1e-3, mean +- SEM, paired tests vs shuffled):
  gain rank 1: a_c 4.44 +- 1.60 (shuffled -0.22, 6/7, p = 0.024), a_s -0.05 +- 0.51 (ns); held-out R^2 of the shared
  kernels +0.58 +- 0.35 (shuffled -0.09, 5/7, p = 0.12); band +48.5 vs shuffled +43.7 (6/7, p = 0.20).
  gain rank 3: a_c 3.66 +- 1.08 (shuffled -0.22, 6/7, p = 0.015), a_s -0.24 +- 0.48 (ns); shared +0.36 (p = 0.11); band
  +22.1 vs +22.9 (ns).
  The shared matched kernel is retinotopic and consistent across sessions; no shared surround at mu = 35, sig = 15;
  the per-cell band loadings gain as much with shuffled RFs (generic flexibility again), the validation always chose the
  weakest ridge (1), and the loadings have extreme outliers: not interpretable per cell.
"""

#%% ###################################################
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.corrsign_lib import rf_ok
from rfgeometry.utils.twokernel_lib import Kernels, fit_als, als_predict, remove_lowrank
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

savedir     = pipeline_dir('09e_two_kernel_fit', 'out')
resultdir   = pipeline_dir('09e_two_kernel_fit', 'store')

PROTOCOL    = 'GR'
CORR_FIELD  = 'noise_corr_FA'           # k = 1
AREAS       = ('V1', 'PM')              # rows, columns
RF_FILTER   = 'sig'
SHAPE       = dict(lam=15.0, mu=35.0, sig=15.0)     # deg, section 1: fixed
GAIN_RANK   = 1                         # rank of the non-retinotopic gain part
Q_REMOVE    = 3                         # leading SVD components removed from the kernels for the band
BAND_RIDGES = [1.0, 10.0, 100.0]        # ridge of the per-cell band loadings, chosen on the validation pairs
TEST_FRAC   = 0.1                       # held-out pairs (test)
VAL_FRAC    = 0.1                       # of the remaining pairs: validation (ridge choice)
N_SHUFFLE   = 2                         # RF-position shuffles
MIN_CELLS   = 20                        # per area; sessions also need >= params['min_counts'] pairs within
                                        # params['deltarf_center'] (LPE11086_2024_01_10 has none below ~30 deg)
redges      = np.arange(0, 80, 5)       # deg, display only
rcent       = redges[:-1] + 2.5
C_MATCH, C_SURR = '#0072B2', '#D55E00'  # as 09d
TAG         = 'g%d_q%d' % (GAIN_RANK, Q_REMOVE)


#%% Load GR sessions and the k = 1 noise correlations
sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (PROTOCOL, params['calciumversion']))
sessions    = load_pairwise(sessions, protocol=PROTOCOL, corr_fields=[CORR_FIELD], pair_fields=[], delta_pref=False,
                            sign=False)


#%% Section 1: fixed kernel shapes
def session_block(ses):
    cd      = ses.celldata
    ok      = rf_ok(cd, RF_FILTER) & np.isfinite(cd['rf_az_F'].to_numpy(float)) & np.isfinite(cd['rf_el_F'].to_numpy(float))
    i1      = np.where(ok & (cd['roi_name'] == AREAS[0]).to_numpy())[0]
    i2      = np.where(ok & (cd['roi_name'] == AREAS[1]).to_numpy())[0]
    C       = np.asarray(getattr(ses, CORR_FIELD), dtype=float)[np.ix_(i1, i2)]
    pos1    = cd[['rf_az_F', 'rf_el_F']].to_numpy(float)[i1]
    pos2    = cd[['rf_az_F', 'rf_el_F']].to_numpy(float)[i2]
    return C, pos1, pos2, i1, i2


def pair_dist(p1, p2):
    return np.hypot(p1[:, None, 0] - p2[None, :, 0], p1[:, None, 1] - p2[None, :, 1])


def kernel_set(d):
    """Full kernels (Kc, Ks; raw, 0 far away) and their bands (Bc, Bs)."""
    Kc, Ks  = Kernels(d, **SHAPE).raw(d)
    return dict(Kc=Kc, Ks=Ks, Bc=remove_lowrank(Kc, Q_REMOVE), Bs=remove_lowrank(Ks, Q_REMOVE))


def model_spec(K, model):
    """(terms, shared) of the nested models: 'gain' (offsets + gain), 'shared' (+ a_c Kc + a_s Ks), 'band' (+ shrunk
    per-cell band loadings)."""
    G       = [('g%d' % r, None) for r in range(GAIN_RANK)]
    sh      = [('ac', K['Kc']), ('as', K['Ks'])]
    return {'gain': (G, []), 'shared': (G, sh), 'band': (G + [('m', K['Bc']), ('s', K['Bs'])], sh)}[model]


def fit_model(Cz, W, K, model, ridge=None):
    terms, shared = model_spec(K, model)
    P       = fit_als(Cz, terms, W, shared=shared, term_ridge=None if ridge is None else {'m': ridge, 's': ridge},
                      n_iter=300)
    return P, als_predict(P, terms, shared)


def r2(C, pred, W):
    y, p    = C[W > 0], pred[W > 0]
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def fit_session(ses, rng):
    sid     = ses.sessiondata['session_id'].iloc[0]
    C, p1, p2, i1, i2 = session_block(ses)
    if len(i1) < MIN_CELLS or len(i2) < MIN_CELLS:
        return None, None
    Wall    = np.isfinite(C).astype(float)
    if np.sum((pair_dist(p1, p2) <= params['deltarf_center'][1]) & (Wall > 0)) < params['min_counts']:
        return None, None                                           # no matched-RF pairs: a_c not identified
    Cz      = np.where(Wall > 0, C, 0.0)
    u       = rng.random(C.shape)
    Wte     = ((u < TEST_FRAC) & (Wall > 0)).astype(float)
    Wval    = ((u >= TEST_FRAC) & (u < TEST_FRAC + VAL_FRAC * (1 - TEST_FRAC)) & (Wall > 0)).astype(float)
    Wfit    = Wall - Wte - Wval                                     # fit pairs for the ridge choice
    Wtr     = Wall - Wte                                            # training pairs (fit + validation)
    res     = dict(session_id=sid, n_V1=len(i1), n_PM=len(i2), n_pairs=int(Wall.sum()))

    def evaluate(K, prefix):
        out     = {}
        base    = r2(Cz, fit_model(Cz, Wtr, K, 'gain')[1], Wte) if prefix == '' else None
        out['r2_shared'] = r2(Cz, fit_model(Cz, Wtr, K, 'shared')[1], Wte)
        val     = [r2(Cz, fit_model(Cz, Wfit, K, 'band', lam)[1], Wval) for lam in BAND_RIDGES]
        lam     = BAND_RIDGES[int(np.argmax(val))]
        out['ridge'] = lam
        out['r2_band'] = r2(Cz, fit_model(Cz, Wtr, K, 'band', lam)[1], Wte)
        P, _    = fit_model(Cz, Wall, K, 'shared')                  # amplitudes from all pairs
        out['ac'], out['as'] = P['ac'], P['as']
        return {prefix + k: v for k, v in out.items()}, base

    K       = kernel_set(pair_dist(p1, p2))
    out, base = evaluate(K, '')
    res.update(out, r2_gain=base)
    shuf    = []
    for _ in range(N_SHUFFLE):
        Ks_     = kernel_set(pair_dist(p1[rng.permutation(len(p1))], p2[rng.permutation(len(p2))]))
        shuf.append(evaluate(Ks_, 'shuf_')[0])
    for k in shuf[0]:
        res[k]  = np.mean([s_[k] for s_ in shuf])
    for k in ['shared', 'band']:
        res['gain_' + k] = res['r2_' + k] - res['r2_gain']
        res['gain_shuf_' + k] = res['shuf_r2_' + k] - res['r2_gain']
    P, pred = fit_model(Cz, Wall, K, 'band', res['ridge'])          # all pairs, for the loadings and the figure
    res.update(converged=P['converged'], n_iter=P['n_iter'])
    return res, dict(P=P, C=C, p1=p1, p2=p2, W=Wall, i1=i1, i2=i2, ridge=res['ridge'])


rng         = np.random.default_rng(0)
rows, fitres = [], {}
for ses in sessions:
    res, fr = fit_session(ses, rng)
    if res is None:
        continue
    rows.append(res)
    fitres[res['session_id']] = fr
    print('%s: V1 %d, PM %d | held-out R2 beyond offsets + gain (x1e-3): shared %.2f (shuf %.2f), band %.2f (shuf %.2f, '
          'ridge %g) | a_c %.4f (shuf %.4f), a_s %.4f (shuf %.4f)'
          % (res['session_id'], res['n_V1'], res['n_PM'], res['gain_shared'] * 1e3, res['gain_shuf_shared'] * 1e3,
             res['gain_band'] * 1e3, res['gain_shuf_band'] * 1e3, res['ridge'], res['ac'], res['shuf_ac'], res['as'],
             res['shuf_as']), flush=True)

table       = pd.DataFrame(rows)
table.to_csv(os.path.join(savedir, 'fit_sharedband_%s_%s.csv' % (PROTOCOL, TAG)), index=False)
with open(os.path.join(resultdir, 'fit_sharedband_%s_%s.pkl' % (PROTOCOL, TAG)), 'wb') as fh:
    pickle.dump(dict(table=table, fitres=fitres, shape=SHAPE, gain_rank=GAIN_RANK, q=Q_REMOVE), fh)


#%% Or load the stored fits
with open(os.path.join(resultdir, 'fit_sharedband_%s_%s.pkl' % (PROTOCOL, TAG)), 'rb') as fh:
    res = pickle.load(fh)
table, fitres = res['table'], res['fitres']


#%% Summary across sessions: held-out gains (real vs RF shuffled) and the shared amplitudes, paired tests
from scipy.stats import ttest_rel, wilcoxon
summ        = []
for k in ['gain_shared', 'gain_band', 'ac', 'as']:
    kk      = k.replace('gain_', 'gain_shuf_') if k.startswith('gain') else 'shuf_' + k
    x, y    = table[k].to_numpy(), table[kk].to_numpy()
    summ.append(dict(measure=k, real_mean=x.mean(), real_sem=x.std(ddof=1) / np.sqrt(len(x)), shuf_mean=y.mean(),
                     n_real_gt_shuf=int(np.sum(x > y)), n=len(x), p_ttest=ttest_rel(x, y).pvalue,
                     p_wilcoxon=wilcoxon(x, y).pvalue, p_ttest_vs0=ttest_rel(x, np.zeros_like(x)).pvalue))
summ        = pd.DataFrame(summ)
summ.to_csv(os.path.join(savedir, 'summary_sharedband_%s_%s.csv' % (PROTOCOL, TAG)), index=False)
pd.set_option('display.width', 250)
print(summ.to_string(index=False, float_format=lambda v: '%.5f' % v))

fig, axes   = plt.subplots(1, 3, figsize=panel_figsize(3, 1))
for ax, (k, lab, sc) in zip(axes, [('gain_shared', r'Held-out $R^2$, + shared ($\times10^{-3}$)', 1e3),
                                   ('gain_band', r'Held-out $R^2$, + shared + band ($\times10^{-3}$)', 1e3),
                                   (None, r'Shared amplitude ($\times10^{-3}$)', 1e3)]):
    if k is not None:
        kk  = k.replace('gain_', 'gain_shuf_')
        X   = np.c_[table[k], table[kk]] * sc
        xt  = ['Real', 'RF\nshuffled']
    else:
        X   = np.c_[table['ac'], table['shuf_ac'], table['as'], table['shuf_as']] * sc
        xt  = [r'$a_c$', r'$a_c$ shuf', r'$a_s$', r'$a_s$ shuf']
    for row in X:
        ax.plot(range(X.shape[1]), row, color='0.75', lw=0.4)
    ax.errorbar(range(X.shape[1]), X.mean(0), X.std(0, ddof=1) / np.sqrt(len(X)), color='k', marker='o', ms=2, lw=0.8)
    ax.axhline(0, color='grey', ls=':', lw=0.5)
    ax.set_xticks(range(X.shape[1])); ax.set_xticklabels(xt, fontsize=5); ax.set_ylabel(lab)
    ax.set_xlim(-0.5, X.shape[1] - 0.5)
fig.suptitle('%s V1-PM noise corr (k=1), shared kernels + shrunk band, gain rank %d, band = K minus rank %d (n=%d)'
             % (PROTOCOL, GAIN_RANK, Q_REMOVE, len(table)))
my_savefig(fig, savedir, 'Summary_sharedband_%s_%s' % (PROTOCOL, TAG))


#%% Example session (largest held-out gain of the shared kernels): matrices sorted by RF azimuth, the binned profile with
# the shared kernel components, and the per-cell band loadings of V1 and PM cells (as 09d panels b-g)
sid         = table.sort_values('gain_shared', ascending=False)['session_id'].iloc[0]
F           = fitres[sid]
P, C, W     = F['P'], F['C'], F['W']
d           = pair_dist(F['p1'], F['p2'])
K           = kernel_set(d)
terms, shared = model_spec(K, 'band')
pred        = als_predict(P, terms, shared)
Cn          = np.where(W > 0, C, np.nan)
o1, o2      = np.argsort(F['p1'][:, 0]), np.argsort(F['p2'][:, 0])
vm          = np.nanpercentile(np.abs(Cn), 98)

fig         = plt.figure(figsize=panel_figsize(4, 2), layout='constrained')
gs          = GridSpec(2, 4, figure=fig)
axm         = [fig.add_subplot(gs[0, j]) for j in range(3)]
ax_p        = fig.add_subplot(gs[0, 3])
ax_f, ax_g, ax_h = [fig.add_subplot(gs[1, j]) for j in range(3)]
for ax, mat, ttl in zip(axm, (Cn, pred, Cn - pred), ('Noise corr (k=1)', 'Model fit', 'Residual')):
    im  = ax.imshow(mat[np.ix_(o1, o2)], aspect='auto', cmap='RdBu_r', vmin=-vm, vmax=vm, interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(ttl, loc='left'); ax.set_xlabel('PM cells (by azimuth)')
axm[0].set_ylabel('V1 cells (by azimuth)')
fig.colorbar(im, ax=axm, location='bottom', shrink=0.5, pad=0.02, aspect=30, label='Noise correlation')

idx         = np.digitize(d, redges) - 1


def binned(M):
    return np.array([M[(idx == b) & (W > 0)].mean() * 1e3 if np.sum((idx == b) & (W > 0)) >= params['min_counts']
                     else np.nan for b in range(len(rcent))])


ax_p.plot(rcent, binned(C), 'o', color='0.4', ms=2, label='Data')
ax_p.plot(rcent, binned(pred), color='k', lw=1, label='Model fit')
ax_p.plot(rcent, binned(P['ac'] * K['Kc']), color=C_MATCH, lw=0.8, label=r'Shared matched $a_c K_c$')
ax_p.plot(rcent, binned(P['as'] * K['Ks']), color=C_SURR, lw=0.8, label=r'Shared surround $a_s K_s$')
ax_p.axhline(0, color='grey', ls=':', lw=0.5)
ax_p.set_xlabel(u'|ΔRF| (deg)'); ax_p.set_ylabel(r'Noise corr ($\times10^{-3}$)'); ax_p.set_title('Profile', loc='left')
ax_p.legend(fontsize=4)

for ax, m_, s_, ttl in ((ax_f, P['m_eff'], P['s_eff'], 'V1 cells (partners in PM)'),
                        (ax_g, P['m2_eff'], P['s2_eff'], 'PM cells (partners in V1)')):
    ax.scatter(m_ * 1e3, s_ * 1e3, s=3, c='0.3', linewidths=0, alpha=0.7)
    ax.axhline(0, color='0.8', lw=0.5); ax.axvline(0, color='0.8', lw=0.5)
    ax.set_xlabel(r'Band matched loading ($\times10^{-3}$)'); ax.set_ylabel(r'Band surround loading ($\times10^{-3}$)')
    ax.set_title(ttl, loc='left')

r_          = table.set_index('session_id').loc[sid]
ax_h.axis('off')
ax_h.text(0, 1, '%s\nV1 %d, PM %d cells, %d pairs\nshape: λ=%g°, μ=%g°, σ=%g°\ngain rank %d, band = K minus rank %d, '
          'ridge %g\n\nheld-out R2 (x 1e-3):\n  offsets + gain %.1f\n  beyond that (real / RF shuffled):\n'
          '  + shared kernels %.2f / %.2f\n  + shared + band %.2f / %.2f\n\nshared amplitudes (x 1e-3):\n'
          '  a_c %.2f (shuffled %.2f)\n  a_s %.2f (shuffled %.2f)'
          % (sid, r_['n_V1'], r_['n_PM'], r_['n_pairs'], SHAPE['lam'], SHAPE['mu'], SHAPE['sig'], GAIN_RANK, Q_REMOVE,
             r_['ridge'], r_['r2_gain'] * 1e3, r_['gain_shared'] * 1e3, r_['gain_shuf_shared'] * 1e3,
             r_['gain_band'] * 1e3, r_['gain_shuf_band'] * 1e3, r_['ac'] * 1e3, r_['shuf_ac'] * 1e3,
             r_['as'] * 1e3, r_['shuf_as'] * 1e3), va='top', fontsize=5, transform=ax_h.transAxes)
fig.suptitle('%s V1-PM noise corr (k=1), shared kernels + shrunk band, fixed shapes' % PROTOCOL)
my_savefig(fig, savedir, 'Example_fit_sharedband_%s_%s' % (TAG, sid))


#%% Section 2 (not yet): kernel shapes fitted within bounds, lam 10-25, mu 20-50, sig 10-25 deg
