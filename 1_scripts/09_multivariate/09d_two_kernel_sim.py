# -*- coding: utf-8 -*-
"""
Two-kernel model of the ΔRF structure of V1-PM noise correlations: simulation and explanatory figure.
(From the 2026-12-26/28 brainstorm; the fit to the data is 09e.)

Model (rfgeometry.utils.twokernel_lib): the correlation of a V1 cell i and a PM cell j at retinotopic distance d_ij is
    C_ij = amp_c u_i^c v_j^c Kc(d_ij) + amp_s u_i^s v_j^s Ks(d_ij) + noise
with a matched kernel Kc(d) = exp(-d / lam) (exponential decay) and a surround kernel Ks(d) = exp(-(d - mu)^2 / 2 sig^2)
(Gaussian bump at distant RFs), orthogonalized over the pair distribution (Ks = bump beyond what the exponential
predicts). Each cell has a matched and a surround loading. Per-cell loadings are recovered by regressing each row
(V1 cell, partners in PM) or column (PM cell, partners in V1) of C on [1, Kc, Ks].
Simulated cell types (true (matched, surround) profile): matched-dominant (1, 0), surround-dominant (0.2, 1), push-pull
(0.8, -0.8: center excitation, surround suppression), pull-push (-0.6, 0.8: center suppression, surround excitation)
and weak (0.15, 0.1); loadings = profile x lognormal scale + Gaussian jitter.
Setup: 150 V1 and 150 PM cells, RFs uniform over 90 x 24 deg, lam = 8 deg, mu = 35 deg, sig = 10 deg (placeholders;
09e estimates them from the data), noise SD 0.03 per pair, two independent trial halves.
Checks: recovery of the loadings (r with the expected loadings), split-half reliability, and on null data with
independent matched and surround loadings the matched-vs-surround correlation of the estimates (an estimation
artefact if the kernels overlap: raw vs orthogonalized kernels, same trial half vs loadings from different halves).
Limits: kernel shapes known (not fitted), one noise level, per-cell regressions on one side at a time (the other side's
loadings stay in the residual).
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.twokernel_lib import Kernels, fit_rows, predict_rows
from rfgeometry.paths import pipeline_dir

savedir     = pipeline_dir('09d_two_kernel_sim', 'out')

# Cell types: true (matched, surround) loading profile, fraction of cells, colour and marker.
# Colours bound to entities: blue = matched mode, vermillion = surround mode (also used for the matching cell types).
CL_NAMES    = ['Matched-dominant', 'Surround-dominant', 'Push-pull', 'Pull-push', 'Weak']
PROFILE     = np.array([[1.0, 0.05], [0.2, 1.0], [0.8, -0.8], [-0.6, 0.8], [0.15, 0.1]])
FRAC        = np.array([0.25, 0.20, 0.20, 0.15, 0.20])
CL_COL      = ['#0072B2', '#D55E00', '#CC79A7', '#6A3D9A', '#7F7F7F']
CL_MARK     = ['o', 's', '^', 'v', 'D']
C_MATCH, C_SURR = '#0072B2', '#D55E00'
NCL         = len(CL_NAMES)

KERNEL      = dict(lam=8.0, mu=35.0, sig=10.0)     # deg, placeholders (09e)


#%% Simulation and fits
def make_loadings(rng, n):
    lab     = rng.choice(NCL, size=n, p=FRAC)
    scale   = np.exp(rng.normal(0, 0.25, size=(n, 1)))
    load    = PROFILE[lab] * scale + rng.normal(0, 0.12, size=(n, 2))
    return lab, load


def simulate(seed=1, n1=150, n2=150, amp=(0.02, 0.05), noise=0.03, basis='ortho', loadings='clusters'):
    """C_ij = amp_c u_i^c v_j^c Kc(d_ij) + amp_s u_i^s v_j^s Ks(d_ij) + noise, two independent trial halves."""
    rng     = np.random.default_rng(seed)
    p1      = np.c_[rng.uniform(-45, 45, n1), rng.uniform(-12, 12, n1)]     # RF azimuth, elevation (deg)
    p2      = np.c_[rng.uniform(-45, 45, n2), rng.uniform(-12, 12, n2)]
    d       = np.hypot(p1[:, None, 0] - p2[None, :, 0], p1[:, None, 1] - p2[None, :, 1])
    K       = Kernels(d, **KERNEL)
    kc, ks  = K.ortho(d) if basis == 'ortho' else K.raw(d)
    if loadings == 'clusters':
        lab1, u = make_loadings(rng, n1)
        lab2, v = make_loadings(rng, n2)
    else:   # independent loadings: no true relation between matched and surround
        lab1, lab2 = np.full(n1, -1), np.full(n2, -1)
        u, v    = rng.normal(0.5, 0.5, (n1, 2)), rng.normal(0.5, 0.5, (n2, 2))
    M       = amp[0] * np.outer(u[:, 0], v[:, 0]) * kc + amp[1] * np.outer(u[:, 1], v[:, 1]) * ks
    Ca      = M + noise * rng.standard_normal(M.shape)
    Cb      = M + noise * rng.standard_normal(M.shape)
    return dict(p1=p1, p2=p2, d=d, K=K, kc=kc, ks=ks, lab1=lab1, lab2=lab2, u=u, v=v, M=M, Ca=Ca, Cb=Cb, amp=amp,
                noise=noise, basis=basis)


def _r(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def analyse(seed=1):
    S       = simulate(seed=seed)
    kc, ks  = S['kc'], S['ks']
    Cavg    = (S['Ca'] + S['Cb']) / 2
    F1      = fit_rows(Cavg, kc, ks)                    # V1 cells (rows), partners in PM
    F2      = fit_rows(Cavg.T, kc.T, ks.T)              # PM cells (columns), partners in V1
    Fa, Fb  = fit_rows(S['Ca'], kc, ks), fit_rows(S['Cb'], kc, ks)
    pred    = predict_rows(F1, kc, ks)
    u, v, amp = S['u'], S['v'], S['amp']
    e1      = np.c_[amp[0] * u[:, 0] * v[:, 0].mean(), amp[1] * u[:, 1] * v[:, 1].mean()]
    e2      = np.c_[amp[0] * v[:, 0] * u[:, 0].mean(), amp[1] * v[:, 1] * u[:, 1].mean()]
    m       = dict(rec_matched_v1=_r(F1[:, 1], e1[:, 0]), rec_surround_v1=_r(F1[:, 2], e1[:, 1]),
                   rec_matched_pm=_r(F2[:, 1], e2[:, 0]), rec_surround_pm=_r(F2[:, 2], e2[:, 1]),
                   split_matched=_r(Fa[:, 1], Fb[:, 1]), split_surround=_r(Fa[:, 2], Fb[:, 2]),
                   resid_sd=float((Cavg - pred).std()), data_sd=float(Cavg.std()),
                   r_matched_surround_v1=_r(F1[:, 1], F1[:, 2]))
    return dict(S=S, Cavg=Cavg, F1=F1, F2=F2, Fa=Fa, Fb=Fb, pred=pred, metrics=m)


def artifact_check(n_seeds=20):
    """Null data with independent matched / surround loadings: is the estimated matched-vs-surround correlation
    nonzero by construction? Same trial half vs loadings from different halves, raw vs orthogonalized kernels."""
    out     = {}
    for basis, amp in (('raw', (0.06, 0.06)), ('ortho', (0.02, 0.05))):
        same, cross = [], []
        for s in range(n_seeds):
            S   = simulate(seed=100 + s, basis=basis, loadings='independent', amp=amp)
            fa  = fit_rows(S['Ca'], S['kc'], S['ks'])
            fb  = fit_rows(S['Cb'], S['kc'], S['ks'])
            same.append(_r(fa[:, 1], fa[:, 2]))
            cross.append(_r(fa[:, 1], fb[:, 2]))
        out[basis] = dict(same_mean=float(np.mean(same)), same_sd=float(np.std(same)),
                          cross_mean=float(np.mean(cross)), cross_sd=float(np.std(cross)))
    return out


R           = analyse(seed=1)
ART         = artifact_check()
metrics     = pd.Series(R['metrics'])
print(metrics.round(3).to_string())
print(pd.DataFrame(ART).T.round(3))
metrics.to_csv(os.path.join(savedir, 'sim_metrics.csv'), header=['value'])
pd.DataFrame(ART).T.to_csv(os.path.join(savedir, 'sim_null_check.csv'))


#%% Explanatory figure
def _letter(ax, s):
    ax.text(-0.22, 1.08, s, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='left')


S, F1, F2, Cavg, pred = R['S'], R['F1'], R['F2'], R['Cavg'], R['pred']
K, d        = S['K'], S['d']
fig         = plt.figure(figsize=panel_figsize(4, 3), layout='constrained')
gs          = GridSpec(3, 4, figure=fig)
ax_a, ax_b, ax_c, ax_d = [fig.add_subplot(gs[0, j]) for j in range(4)]
ax_e        = fig.add_subplot(gs[1, 0:2]); ax_f = fig.add_subplot(gs[1, 2]); ax_g = fig.add_subplot(gs[1, 3])
ax_h        = fig.add_subplot(gs[2, 0:2]); ax_i = fig.add_subplot(gs[2, 2]); ax_j = fig.add_subplot(gs[2, 3])
dg          = np.linspace(0, 90, 300)
fc, fsr     = K.ortho(dg)
rc, rs      = K.raw(dg)

# a: kernels, raw and orthogonalized
ax_a.plot(dg, rc, color=C_MATCH, ls='--', lw=0.8); ax_a.plot(dg, rs, color=C_SURR, ls='--', lw=0.8)
ax_a.plot(dg, fc, color=C_MATCH, lw=1.2); ax_a.plot(dg, fsr, color=C_SURR, lw=1.2)
ax_a.axhline(0, color='0.7', lw=0.5)
ax_a.set_xlabel(u'ΔRF (deg)'); ax_a.set_ylabel('Kernel value (a.u.)'); ax_a.set_title('Two kernels', loc='left')
ax_a.set_ylim(-2.5, 10)
ax_a.legend(handles=[Line2D([], [], color=C_MATCH, lw=1.2, label=u'Matched (λ=%g°)' % KERNEL['lam']),
                     Line2D([], [], color=C_SURR, lw=1.2, label=u'Surround (μ=%g°, σ=%g°)' % (KERNEL['mu'], KERNEL['sig'])),
                     Line2D([], [], color='k', lw=0.8, ls='--', label='Raw'),
                     Line2D([], [], color='k', lw=1.2, label='Orthogonalized')], loc='upper right', fontsize=4.5)

# b-d: matrices sorted by RF azimuth
o1, o2      = np.argsort(S['p1'][:, 0]), np.argsort(S['p2'][:, 0])
vm          = round(float(np.percentile(np.abs(Cavg), 99)), 2)
ims         = []
for ax, mat, ttl in ((ax_b, Cavg, 'Simulated'), (ax_c, pred, 'Model fit'), (ax_d, Cavg - pred, 'Residual')):
    ims.append(ax.imshow(mat[np.ix_(o1, o2)], aspect='auto', cmap='RdBu_r', vmin=-vm, vmax=vm, interpolation='nearest'))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(ttl, loc='left'); ax.set_xlabel('PM cells (by azimuth)')
ax_b.set_ylabel('V1 cells (by azimuth)')
cb          = fig.colorbar(ims[0], ax=[ax_b, ax_c, ax_d], location='bottom', shrink=0.5, pad=0.02, aspect=30)
cb.set_ticks(np.round(np.linspace(-vm, vm, 5), 3)); cb.set_label('Noise correlation')

# e: population average vs ΔRF with the two components
edges       = np.arange(0, 96, 4.0); idx = np.digitize(d.ravel(), edges) - 1
cen, dm     = [], []
for b in range(len(edges) - 1):
    sel     = idx == b
    if sel.sum() >= 30:
        cen.append(edges[b] + 2); dm.append(Cavg.ravel()[sel].mean())
b0, bcm, bsm = F1[:, 0].mean(), F1[:, 1].mean(), F1[:, 2].mean()
ax_e.plot(cen, np.array(dm) * 1e3, 'o', color='0.45', ms=2.5, label='Data (bin means)')
ax_e.plot(dg, (b0 + bcm * fc + bsm * fsr) * 1e3, color='k', lw=1.1, label='Model')
ax_e.plot(dg, bcm * fc * 1e3, color=C_MATCH, lw=1, label='Matched component')
ax_e.plot(dg, bsm * fsr * 1e3, color=C_SURR, lw=1, label='Surround component')
ax_e.axhline(0, color='0.7', lw=0.5)
ax_e.set_xlabel(u'ΔRF (deg)'); ax_e.set_ylabel(u'Noise correlation ($\times10^{-3}$)')
ax_e.set_title('Population average', loc='left'); ax_e.legend(loc='upper right')

# f, g: per-cell loadings coloured by true cell type
for ax, F, lab, ttl in ((ax_f, F1, S['lab1'], 'V1 cells (partners in PM)'), (ax_g, F2, S['lab2'], 'PM cells (partners in V1)')):
    for k in range(NCL):
        sel = lab == k
        ax.scatter(F[sel, 1] * 1e3, F[sel, 2] * 1e3, s=5, c=CL_COL[k], marker=CL_MARK[k], alpha=0.8, linewidths=0)
    ax.axhline(0, color='0.8', lw=0.5); ax.axvline(0, color='0.8', lw=0.5)
    ax.set_xlabel(u'Matched loading ($\times10^{-3}$)'); ax.set_ylabel(u'Surround loading ($\times10^{-3}$)'); ax.set_title(ttl, loc='left')

# h: fitted coupling profile per V1 cell type
for k in range(NCL):
    sel     = S['lab1'] == k
    cur     = (F1[sel, 0:1] + F1[sel, 1:2] * fc[None] + F1[sel, 2:3] * fsr[None]) * 1e3
    ax_h.plot(dg, cur.mean(0), color=CL_COL[k], lw=1.2)
    ax_h.fill_between(dg, cur.mean(0) - cur.std(0), cur.mean(0) + cur.std(0), color=CL_COL[k], alpha=0.12, lw=0)
ax_h.axhline(0, color='0.7', lw=0.5)
ax_h.set_xlabel(u'ΔRF (deg)'); ax_h.set_ylabel(u'Fitted coupling ($\times10^{-3}$)')
ax_h.set_title(u'Coupling profile per V1 cell type (mean ± SD)', loc='left')

# i: split-half reliability of the loadings
Fa, Fb, m   = R['Fa'], R['Fb'], R['metrics']
ax_i.plot(Fa[:, 1] * 1e3, Fb[:, 1] * 1e3, 'o', ms=1.8, color=C_MATCH, alpha=0.7, mew=0,
          label='Matched, r = %.2f' % m['split_matched'])
ax_i.plot(Fa[:, 2] * 1e3, Fb[:, 2] * 1e3, 's', ms=1.8, color=C_SURR, alpha=0.7, mew=0,
          label='Surround, r = %.2f' % m['split_surround'])
lim         = [min(ax_i.get_xlim()[0], ax_i.get_ylim()[0]), max(ax_i.get_xlim()[1], ax_i.get_ylim()[1])]
ax_i.plot(lim, lim, color='0.6', lw=0.5, zorder=0)
ax_i.set_xlabel(u'Loading, trial half A ($\times10^{-3}$)'); ax_i.set_ylabel(u'Loading, trial half B ($\times10^{-3}$)')
ax_i.set_title('Reliability', loc='left'); ax_i.legend(loc='lower right')

# j: matched-vs-surround correlation on null data (independent loadings)
xs          = np.array([0, 1])
for off, key, hatch, fcol, lab_ in ((-0.2, 'same', None, '0.35', 'Same half'), (0.2, 'cross', '////', '0.8', 'Across halves')):
    mu_     = [ART[b][key + '_mean'] for b in ('raw', 'ortho')]
    sd_     = [ART[b][key + '_sd'] for b in ('raw', 'ortho')]
    ax_j.bar(xs + off, mu_, width=0.36, color=fcol, edgecolor='0.25', hatch=hatch, lw=0.5, yerr=sd_,
             error_kw=dict(lw=0.6, capsize=1.5), label=lab_)
ax_j.axhline(0, color='k', lw=0.5)
ax_j.set_xticks(xs); ax_j.set_xticklabels(['Raw\nkernels', 'Orthogonal\nkernels'])
ax_j.set_ylabel('r (matched vs surround)'); ax_j.set_title('Null data check', loc='left')
ax_j.set_ylim(-0.2, 0.5); ax_j.legend(loc='upper right')

for ax, s in zip([ax_a, ax_b, ax_c, ax_d, ax_e, ax_f, ax_g, ax_h, ax_i, ax_j], 'abcdefghij'):
    _letter(ax, s)
handles     = [Line2D([], [], marker=CL_MARK[k], color=CL_COL[k], ls='', ms=3, label=CL_NAMES[k]) for k in range(NCL)]
fig.legend(handles=handles, loc='outside lower center', ncols=NCL, title='True cell type (panels f-h)')
my_savefig(fig, savedir, 'two_kernel_model_explainer')
