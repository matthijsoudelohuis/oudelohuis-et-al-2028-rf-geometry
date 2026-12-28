# -*- coding: utf-8 -*-
"""
LNP fits of high-SNR V1 neurons to natural images: figures from 10k_run_IM_LNP.
1. Validation on the two example neurons (by rule: highest presentation 1 vs 2 correlation, two sessions):
   filters of M0 (ridge, 10h) and M2 (LNP, softplus, Laplacian penalty), M2 split halves, held-out predictions of
   M0 / M1 / M2 against the 10-repeat means, the nonlinearity (binned test responses vs M2 drive, fitted softplus),
   the CV curve of the penalty, convergence vs the L-BFGS iteration cap, and the semi-synthetic recovery (responses
   simulated from the neuron's own M2 fit with gamma noise matched to its mean-variance relation, refitted).
2. Population (RUN_ALL in 10k): M0 vs M1 vs M2 vs M2exp per neuron (q, FEVE), split-half filter reliability,
   agreement of RF center / orientation between M0 and M2, mean-variance slope of the responses.
"""

#%% ###################################################
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.lnp_lib import lnp_predict, binned_nonlinearity
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

savedir     = pipeline_dir('10l_ana_IM_LNP', 'out')
resultdir   = pipeline_dir('10k_run_IM_LNP', 'store')
CLR         = dict(M0='#3b75af', M1='#7fb2d9', M2='#e07b39', M2exp='#8c510a', true='k')
fv          = os.path.join(resultdir, 'examples_validation.pkl')
if not os.path.exists(fv):
    raise FileNotFoundError('run 10k_run_IM_LNP (sections 1-3) first')
with open(fv, 'rb') as f:
    val     = pickle.load(f)


def show_filter(ax, w, crop, title):
    cny, cnx, caz, cel, _ = crop
    v       = np.max(np.abs(w))
    ax.imshow(w.reshape(cny, cnx), origin='lower', cmap='RdBu_r', vmin=-v, vmax=v,
              extent=[caz[0] - 1.5, caz[-1] + 1.5, cel[0] - 1.5, cel[-1] + 1.5])
    ax.set_xlabel('Azimuth (deg)')
    ax.set_ylabel('Elevation (deg)')
    ax.set_title(title)


def cos(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)


#%% 1a. Example neurons: filters, predictions, nonlinearity
for v in val:
    row, res = v['row'], v['res']
    lab     = '%s cell %d' % (row['session_id'][:8], row['n'])
    crop    = res['crop']
    F       = res['filters']
    fig, axes = plt.subplots(2, 4, figsize=panel_figsize(4, 2))
    show_filter(axes[0, 0], F['M0'], crop, 'M0 ridge (10h)\nsplit-half cos %.2f' % res['split_cos_M0'])
    show_filter(axes[0, 1], F['M2'], crop, 'M2 LNP (softplus)\nsplit-half cos %.2f' % res['split_cos_M2'])
    show_filter(axes[0, 2], res['halves'][('M2', 1)], crop, 'M2, presentation 1')
    show_filter(axes[0, 3], res['halves'][('M2', 2)], crop, 'M2, presentation 2')

    ax      = axes[1, 0]
    Y10     = res['Y10']
    m, sem  = Y10.mean(1), Y10.std(1, ddof=1) / np.sqrt(Y10.shape[1])
    for name in ['M0', 'M1', 'M2']:
        ax.scatter(res['pred'][name], m, s=3, lw=0, color=CLR[name],
                   label='%s q %.2f' % (name, res['q_' + name]))
    lim     = [min(0, min(res['pred'][n].min() for n in ['M0', 'M1', 'M2'])), max(m.max(), 1) * 1.05]
    ax.plot(lim, lim, color='k', lw=0.6)
    ax.set_xlabel('Predicted (test images)')
    ax.set_ylabel('Mean of 10 presentations')
    ax.set_title('Held out, r_max %.2f' % res['r_max_M2'])
    ax.legend(frameon=False)

    ax      = axes[1, 1]
    w       = res['w_M2']
    npix    = res['npix']
    g_te    = np.log(np.expm1(np.maximum(res['pred']['M2'] / np.exp(w[npix + 1]), 1e-9)))  # drive of the test images
    gc, ym, ys = binned_nonlinearity(np.repeat(g_te, Y10.shape[1]), Y10.ravel(), nbins=10)
    ax.errorbar(gc, ym, ys, fmt='o', ms=2, lw=0.6, color=CLR['M2'], label='binned (test)')
    gg      = np.linspace(g_te.min(), g_te.max(), 100)
    ax.plot(gg, np.exp(w[npix + 1]) * np.logaddexp(0, gg), color=CLR['M2'], lw=0.6, label='fitted softplus')
    ax.set_xlabel('M2 drive g = k·x + b')
    ax.set_ylabel('Response (/ training mean)')
    ax.set_title('Nonlinearity')
    ax.legend(frameon=False)

    ax      = axes[1, 2]
    lams    = np.logspace(-1, 4, len(res['cvll_M2']))
    for name in ['M2', 'M2exp']:
        ax.plot(lams, res['cvll_' + name] - res['cvll_' + name].max(), 'o-', ms=2, color=CLR[name], label=name)
        ax.axvline(res['lam_' + name], color=CLR[name], ls=':', lw=0.6)
    ax.set_xscale('log')
    ax.set_ylim(-0.1, 0.01)
    ax.set_xlabel('Penalty λ')
    ax.set_ylabel('CV log-lik. − max (per trial)')
    ax.set_title('Penalty by CV likelihood')
    ax.legend(frameon=False)

    ax      = axes[1, 3]
    names   = ['M0', 'M1', 'M2', 'M2exp']
    x       = np.arange(len(names))
    ax.bar(x - 0.2, [res['q_' + n] for n in names], 0.4, color='0.4', label='q = r / r_max')
    ax.bar(x + 0.2, [res['feve_' + n] for n in names], 0.4, color='0.75', label='FEVE')
    ax.set_xticks(x, names)
    ax.axhline(0, color='k', lw=0.4)
    ax.set_ylim(min(0, min(res['feve_' + n] for n in names)) - 0.05, 1)
    ax.set_title('Test performance')
    ax.legend(frameon=False)
    fig.suptitle('%s: ev %.2f, r(pres. 1, 2) %.2f, depth %d µm' % (lab, row['ev'], row['r_rep2'], row['depth']))
    fig.tight_layout()
    my_savefig(fig, savedir, '10l_1_example_%s_%d' % (row['session_id'], row['n']))


#%% 1b. Example neurons: convergence and semi-synthetic recovery
fig, axes   = plt.subplots(len(val), 4, figsize=panel_figsize(4, len(val)), squeeze=False)
for r_, v in enumerate(val):
    row, res = v['row'], v['res']
    crop    = res['crop']
    conv    = res['convergence']
    mis     = sorted(conv)
    wref    = conv[mis[-1]][0][:res['npix']]
    ax      = axes[r_, 0]
    ax.plot(mis, [conv[m][2] - conv[mis[-1]][2] for m in mis], 'o-', ms=2, color=CLR['M2'])
    ax.set_xscale('log')
    ax.set_xlabel('L-BFGS iteration cap')
    ax.set_ylabel('Train log-lik. − final (per trial)')
    ax2     = ax.twinx()
    ax2.plot(mis, [np.corrcoef(conv[m][0][:res['npix']], wref)[0, 1] for m in mis], 's--', ms=2, color='0.5')
    ax2.set_ylabel('Filter r with %d-iter. fit' % mis[-1], color='0.5')
    ax2.set_ylim(0.9, 1.005)
    ax.set_title('Convergence (used: %d)' % conv[mis[-1]][1])
    syn     = res['synthetic']
    fs      = syn['fit']
    show_filter(axes[r_, 1], syn['true_k'], crop, 'Planted (M2 fit of the neuron)')
    show_filter(axes[r_, 2], fs['filters']['M2'], crop, 'Recovered M2: r %.2f\n(M0 r %.2f)' % (
        np.corrcoef(fs['filters']['M2'], syn['true_k'])[0, 1], np.corrcoef(fs['filters']['M0'], syn['true_k'])[0, 1]))
    ax      = axes[r_, 3]
    names   = ['M0', 'M1', 'M2', 'M2exp']
    ax.bar(np.arange(4) - 0.2, [res['q_' + n] for n in names], 0.4, color='0.4', label='data')
    ax.bar(np.arange(4) + 0.2, [fs['q_' + n] for n in names], 0.4, color='0.75', label='synthetic')
    ax.set_xticks(np.arange(4), names)
    ax.set_ylim(0, 1)
    ax.set_ylabel('q = r / r_max')
    ax.set_title('var = %.2f μ^%.2f' % (syn['mv_c'], syn['mv_p']))
    ax.legend(frameon=False)
fig.tight_layout()
my_savefig(fig, savedir, '10l_2_examples_convergence_recovery')
for v in val:
    res = v['res']
    print(v['row']['session_id'], v['row']['n'], 'fit time %.0f s' % res['fit_time'],
          {k: round(res[k], 3) for k in res if k.startswith(('q_', 'feve_', 'lam_', 'nit_', 'split_cos', 'cos_'))
           and not isinstance(res[k], np.ndarray)})


#%% 2. Population (10k RUN_ALL)
files       = sorted(f for f in os.listdir(resultdir) if f.startswith('LNP_') and f.endswith('.csv'))
if files:
    df      = pd.concat([pd.read_csv(os.path.join(resultdir, f)).assign(session_id=f[4:-4]) for f in files])
    names   = [n for n in ['M0', 'M1', 'M2', 'M2exp'] if 'q_' + n in df]
    fig, axes = plt.subplots(1, 4, figsize=panel_figsize(4, 1))
    ax      = axes[0]
    ax.scatter(df['q_M0'], df['q_M2'], s=2, lw=0, color='0.3')
    ax.plot([0, 1], [0, 1], color='k', lw=0.6)
    ax.set_xlabel('q, M0 ridge')
    ax.set_ylabel('q, M2 LNP')
    ax.set_title('n = %d neurons, %d sessions' % (len(df), len(files)))
    ax      = axes[1]
    med     = df.groupby('session_id')[['feve_' + n for n in names]].median()
    for _, r in med.iterrows():
        ax.plot(np.arange(len(names)), r.to_numpy(), color='0.6', lw=0.6)
    ax.plot(np.arange(len(names)), med.mean().to_numpy(), 'o-', color='k', ms=3)
    ax.set_xticks(np.arange(len(names)), names)
    ax.set_ylabel('FEVE (median per session)')
    ax      = axes[2]
    ax.scatter(df['split_cos_M0'], df['split_cos_M2'], s=2, lw=0, color='0.3')
    ax.plot([0, 1], [0, 1], color='k', lw=0.6)
    ax.set_xlabel('Split-half cos, M0')
    ax.set_ylabel('Split-half cos, M2')
    ax      = axes[3]
    ax.hist(df['mv_slope'], bins=30, color='0.6')
    ax.axvline(1, color='k', lw=0.6, ls='--')
    ax.set_xlabel('Mean-variance slope (log-log)')
    ax.set_ylabel('Neurons')
    fig.tight_layout()
    my_savefig(fig, savedir, '10l_3_population')
