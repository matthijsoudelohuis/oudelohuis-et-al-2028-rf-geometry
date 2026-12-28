# -*- coding: utf-8 -*-
"""
Linear-nonlinear-Poisson (LNP) model of a V1 neuron viewing the natural images of the IM protocol: simulation and
teaching figures, before fitting the model to single V1 neurons with high SNR in 10k.

Model (rfgeometry.utils.lnp_lib; Chichilnisky 2001, Simoncelli et al. 2004, Paninski 2004, Pillow et al. 2008):
    L  linear filter:   g_i  = k . x_i + b        x_i = image i on the 10h RF grid (right screen, az 0-135 deg,
                                                  3 x 3 deg pixels, z-scored per pixel over the 2800 images)
    N  nonlinearity:    mu_i = exp(g_i)           expected response per presentation (exp = canonical link)
    P  Poisson noise:   y_it ~ Poisson(mu_i)      variance = mean
The simulated neuron has a Gabor filter (simple cell: position, orientation, spatial frequency and phase in deg on the
screen) and sees the IM design of the 5 sessions with repeats: 2300 images x 2 presentations (training) and 100
images x 10 presentations (test, noise ceiling), as in 10h.

1. The filter and the screen; distribution of the linear drive over the images, the nonlinearity, the (sparse,
   heavy-tailed) distribution of the rates.
2. Example images (drive percentiles 5, 50, 90, 99): image patch with the filter, the pixel-wise product x·k whose
   sum is the drive, the operating point on the nonlinearity and the response distribution over 10 presentations.
3. Variability: mean vs variance over the 10 presentations (Poisson: Fano factor 1; modulated Poisson, Goris et al.
   2014: a shared multiplicative gain, variance = mu + s2 * mu^2), and the explainable variance of the 10-repeat means
   (the noise ceiling of 10h) as a function of the mean response: the SNR that decides which neurons 10k can fit.
4. Estimating the filter from the simulated responses: spike-triggered average (STA), ridge regression of the
   mean response on the pixels (10h) and the Poisson GLM (maximum likelihood of the LNP model, L2 penalty from
   cross-validated likelihood, folds by image). Filters vs the true one, held-out predictions, the recovered
   nonlinearity (two-step LN: ridge filter, then the binned mean response per drive quantile), RF quality
   q = r / r_max (10h) and bits per spike.
5. Filter recovery vs the number of training images and vs the mean response (a few fits, section-4 penalties).
Differences between the Poisson GLM and the 10h ridge regression: see the notes at the end.
"""

#%% ###################################################
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy import stats

from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.imagelib import load_natural_images
from rfgeometry.utils.lnp_lib import (image_matrix, gabor, fit_poisson_glm, fit_poisson_glm_cv, ridge_cv, poisson_ll,
                                      bits_per_spike, binned_nonlinearity, AZ_FULL, ROW0_EL, ROWN_EL)
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

savedir     = pipeline_dir('10j_LNP_simulation', 'out')

# simulated neuron (screen coordinates: az right, el up; ori = bar axis, 0 = horizontal, counter-clockwise)
RF          = dict(az0=60, el0=15, sigma=5, sf=0.08, ori=30, phase=0, aspect=1.2)
GAIN        = 1.0       # SD of the drive g over the images (log units: exp(+-2 SD) spans a factor e^4 ~ 55)
MEANRESP    = 2.0       # mean response per presentation (spikes per response window)
GAIN_SD2    = 0.3       # variance of the shared multiplicative gain of the modulated-Poisson variant
N_TEST, REP_TEST    = 100, 10       # IM design (10h): 100 images x 10, 2300 x 2
N_TRAIN, REP_TRAIN  = 2300, 2
LAM_GLM     = np.logspace(1, 4, 7)  # L2 penalties of the Poisson GLM (z-scored pixels)
LAM_RIDGE   = np.logspace(1, 6, 11) # as 10h
ZOOM        = 27                    # deg around the RF center in the filter panels
EX_PCT      = [5, 50, 90, 99]       # drive percentiles of the example images
CLR         = dict(true='k', sta='0.6', ridge='#3b75af', glm='#e07b39', mod='#7b3294')
rng         = np.random.default_rng(1)

natimg      = load_natural_images()
X, ny, nx, az_c, el_c = image_matrix(natimg)
nimg        = X.shape[0]
K           = gabor(az_c, el_c, **RF)                           # (ny, nx), rows = el increasing
k0          = K.ravel()
s           = GAIN / np.std(X @ k0)
k_true      = k0 * s
b_true      = np.log(MEANRESP) - np.log(np.mean(np.exp(X @ k_true)))
g_all       = X @ k_true + b_true
mu_all      = np.exp(g_all)
print('mean response %.2f, median %.2f, 99th pct %.1f, max %.1f' % (mu_all.mean(), np.median(mu_all),
                                                                     np.percentile(mu_all, 99), mu_all.max()))

# IM design: test and training images, presentations
perm        = rng.permutation(nimg)
img_te, img_tr = perm[:N_TEST], perm[N_TEST:N_TEST + N_TRAIN]


def simulate(img, nrep, mu=mu_all, gain_sd2=0.0, rng=rng):
    """Responses (n_img, nrep) to each image; gain_sd2 > 0: modulated Poisson (gamma gain, mean 1)."""
    lam     = np.repeat(mu[img][:, None], nrep, axis=1)
    if gain_sd2 > 0:
        lam = lam * rng.gamma(1 / gain_sd2, gain_sd2, size=lam.shape)
    return rng.poisson(lam).astype(float)


Y_te        = simulate(img_te, REP_TEST)
Y_tr        = simulate(img_tr, REP_TRAIN)

# full-resolution image grid and the filter on it (display only)
az_full     = np.linspace(*AZ_FULL, natimg.shape[1])
el_full     = np.linspace(ROW0_EL, ROWN_EL, natimg.shape[0])
K_full      = gabor(az_full, el_full, **RF)
ext_full    = [az_full[0], az_full[-1], el_full[0], el_full[-1]]
ext_grid    = [az_c[0] - 1.5, az_c[-1] + 1.5, el_c[0] - 1.5, el_c[-1] + 1.5]


def zoom(ax):
    ax.set_xlim(RF['az0'] - ZOOM, RF['az0'] + ZOOM)
    ax.set_ylim(max(RF['el0'] - ZOOM, ROW0_EL), min(RF['el0'] + ZOOM, ROWN_EL))
    ax.set_xlabel('Azimuth (deg)')
    ax.set_ylabel('Elevation (deg)')


def show_filter(ax, w, title):
    v       = np.max(np.abs(w))
    ax.imshow(w.reshape(ny, nx), origin='lower', extent=ext_grid, cmap='RdBu_r', vmin=-v, vmax=v)
    zoom(ax)
    ax.set_title(title)


def nl_axes(ax):
    gg      = np.linspace(np.percentile(g_all, 0.1), np.percentile(g_all, 99.9), 200)
    ax.plot(gg, np.exp(gg), color='k')
    ax.set_xlabel('Linear drive g = k·x + b')
    ax.set_ylabel('Rate μ = exp(g)')


#%% 1. The filter, the drive, the nonlinearity and the rate distribution
fig, axes   = plt.subplots(1, 4, figsize=panel_figsize(4, 1))
ax          = axes[0]
iex         = img_te[0]
ax.imshow(natimg[:, :, iex], origin='lower', extent=ext_full, cmap='gray', aspect='auto')
ax.contour(az_full, el_full, K_full, levels=[-0.4, 0.4], colors=['#3b75af', '#d6604d'], linewidths=0.6)
ax.axvline(0, color='w', lw=0.4, ls=':')
ax.set_xlabel('Azimuth (deg)')
ax.set_ylabel('Elevation (deg)')
ax.set_title('Image on the screens, RF of the neuron')
show_filter(axes[1], k_true, 'L: Gabor filter k\nori %d°, SF %.2f cpd, σ %d°' % (RF['ori'], RF['sf'], RF['sigma']))
ax          = axes[2]
ax.hist(g_all, bins=50, color='0.8', density=True)
ax.set_xlabel('Linear drive g = k·x + b')
ax.set_ylabel('Density (images)')
ax2         = ax.twinx()
gg          = np.linspace(g_all.min(), g_all.max(), 200)
ax2.plot(gg, np.exp(gg), color='k')
ax2.set_ylabel('N: rate μ = exp(g)')
ax.set_title('Drive over %d images' % nimg)
ax          = axes[3]
ax.hist(mu_all, bins=np.linspace(0, np.percentile(mu_all, 99.5), 50), color='0.5')
ax.axvline(mu_all.mean(), color='k', ls='--', lw=0.6)
ax.set_xlabel('Rate μ (spikes / presentation)')
ax.set_ylabel('Images')
ax.set_title('Rates: sparse, heavy tail\nskewness %.1f' % stats.skew(mu_all))
fig.tight_layout()
my_savefig(fig, savedir, '10j_1_filter_drive_nonlinearity')


#%% 2. Example images: patch, x * k, operating point on the nonlinearity, responses over 10 presentations
ex_img      = [np.argsort(g_all)[int(round(p / 100 * (nimg - 1)))] for p in EX_PCT]
Y_ex        = simulate(np.array(ex_img), REP_TEST)
fig, axes   = plt.subplots(len(ex_img), 4, figsize=panel_figsize(4, len(ex_img)))
prod_all    = X[ex_img] * k_true
vprod       = np.max(np.abs(prod_all))
for r, (i, p) in enumerate(zip(ex_img, EX_PCT)):
    ax      = axes[r, 0]
    ax.imshow(natimg[:, :, i], origin='lower', extent=ext_full, cmap='gray')
    ax.contour(az_full, el_full, K_full, levels=[-0.4, 0.4], colors=['#3b75af', '#d6604d'], linewidths=0.6)
    zoom(ax)
    ax.set_title('Image %d (drive pct %d)' % (i, p))
    ax      = axes[r, 1]
    ax.imshow(prod_all[r].reshape(ny, nx), origin='lower', extent=ext_grid, cmap='RdBu_r',
              norm=TwoSlopeNorm(0, -vprod, vprod))
    zoom(ax)
    ax.set_title('x·k per pixel: Σ = %.2f, g = %.2f' % (prod_all[r].sum(), g_all[i]))
    ax      = axes[r, 2]
    nl_axes(ax)
    ax.plot([g_all[i], g_all[i], ax.get_xlim()[0]], [0, mu_all[i], mu_all[i]], color=CLR['glm'], lw=0.6, ls='--')
    ax.plot(g_all[i], mu_all[i], 'o', color=CLR['glm'], ms=3)
    ax.set_title('μ = %.2f' % mu_all[i])
    ax      = axes[r, 3]
    cmax    = int(max(Y_ex.max(), stats.poisson.ppf(0.999, mu_all[i]))) + 1
    cc      = np.arange(cmax + 1)
    ax.bar(cc, np.bincount(Y_ex[r].astype(int), minlength=cmax + 1)[:cmax + 1] / REP_TEST, color='0.7',
           label='%d presentations' % REP_TEST)
    ax.plot(cc, stats.poisson.pmf(cc, mu_all[i]), 'o-', color='k', ms=2, label='Poisson(μ)')
    ax.set_xlabel('Response y (spikes)')
    ax.set_ylabel('P(y)')
    ax.set_title('P: mean %.2f, var %.2f' % (Y_ex[r].mean(), Y_ex[r].var(ddof=1)))
    if r == 0:
        ax.legend(frameon=False)
fig.tight_layout()
my_savefig(fig, savedir, '10j_2_example_images')


#%% 3. Variability: mean vs variance, Fano factor, explainable variance (noise ceiling) vs mean response
Y_mod       = simulate(img_te, REP_TEST, gain_sd2=GAIN_SD2)
fig, axes   = plt.subplots(1, 3, figsize=panel_figsize(3, 1))
ax          = axes[0]
mm          = np.logspace(-2, 2, 50)
for Y, c, lab in [(Y_te, 'k', 'Poisson'), (Y_mod, CLR['mod'], 'modulated Poisson')]:
    ok      = Y.mean(1) > 0
    ax.scatter(Y.mean(1)[ok], np.maximum(Y.var(1, ddof=1)[ok], 1e-2), s=3, color=c, alpha=0.6, lw=0, label=lab)
ax.plot(mm, mm, color='k', lw=0.6)
ax.plot(mm, mm + GAIN_SD2 * mm ** 2, color=CLR['mod'], lw=0.6, ls='--')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('Mean over %d presentations' % REP_TEST)
ax.set_ylabel('Variance')
ax.set_title('Var = μ (Poisson)\nvar = μ + %.1f μ² (gain)' % GAIN_SD2)
ax.legend(frameon=False)
ax          = axes[1]
for Y, c in [(Y_te, 'k'), (Y_mod, CLR['mod'])]:
    ok      = Y.mean(1) > 0.2
    ax.scatter(Y.mean(1)[ok], Y.var(1, ddof=1)[ok] / Y.mean(1)[ok], s=3, color=c, alpha=0.6, lw=0)
ax.plot(mm, np.ones_like(mm), color='k', lw=0.6)
ax.plot(mm, 1 + GAIN_SD2 * mm, color=CLR['mod'], lw=0.6, ls='--')
ax.set_xscale('log')
ax.set_xlim(0.2, 20)
ax.set_ylim(0, 8)
ax.set_xlabel('Mean over %d presentations' % REP_TEST)
ax.set_ylabel('Fano factor')
ax.set_title('Fano factor per image')


def explainable_variance(Y):
    """Fraction of the variance of the 10-repeat means that is not trial noise (10h's ev)."""
    within  = Y.var(1, ddof=1).mean()
    vm      = Y.mean(1).var(ddof=1)
    return np.clip((vm - within / Y.shape[1]) / vm, 0, 1)


ax          = axes[2]
scales      = np.logspace(-1.5, 1.5, 13)
for gsd2, c, lab in [(0, 'k', 'Poisson'), (GAIN_SD2, CLR['mod'], 'modulated')]:
    ev      = np.array([[explainable_variance(simulate(img_te, REP_TEST, mu=mu_all * sc / MEANRESP, gain_sd2=gsd2))
                         for _ in range(20)] for sc in scales])
    ax.plot(scales, ev.mean(1), 'o-', color=c, ms=2, label=lab)
ax.axvline(MEANRESP, color='0.6', ls=':', lw=0.6)
ax.set_xscale('log')
ax.set_ylim(0, 1)
ax.set_xlabel('Mean response (spikes / presentation)')
ax.set_ylabel('Explainable variance (10 rep.)')
ax.set_title('SNR: noise ceiling r_max² = ev')
ax.legend(frameon=False)
fig.tight_layout()
my_savefig(fig, savedir, '10j_3_variability')


#%% 4. Estimating the filter: STA, ridge regression (10h), Poisson GLM
def fit_all(Y_tr, img_tr):
    """STA, ridge (mean of the presentations, as 10h) and Poisson GLM (all presentations, folds by image)."""
    ybar    = Y_tr.mean(1)
    Xtr     = X[img_tr]
    sta     = Xtr.T @ (ybar - ybar.mean()) / len(ybar)
    w_r, lam_r = ridge_cv(Xtr, ybar, LAM_RIDGE)
    nrep    = Y_tr.shape[1]
    k_g, b_g, lam_g, cvll = fit_poisson_glm_cv(np.repeat(Xtr, nrep, axis=0), Y_tr.ravel(), LAM_GLM,
                                               groups=np.repeat(img_tr, nrep))
    return dict(sta=sta, ridge=w_r, glm=k_g, b_glm=b_g, ridge_mean=ybar.mean(), lam_ridge=lam_r, lam_glm=lam_g,
                cvll=cvll)


def fcorr(w):
    return np.corrcoef(w, k_true)[0, 1]


fit         = fit_all(Y_tr, img_tr)
Xte         = X[img_te]
ybar_te     = Y_te.mean(1)
pred        = dict(ridge=Xte @ fit['ridge'] + fit['ridge_mean'], glm=np.exp(Xte @ fit['glm'] + fit['b_glm']),
                   true=mu_all[img_te])
# two-step LN: ridge filter, then an exp nonlinearity on its drive fitted by the 1D Poisson GLM on the training data,
# with the drive predicted out of fold (the in-sample drive contains the fitted noise: too wide, so a too shallow N)
folds       = np.random.default_rng(0).permutation(N_TRAIN) % 5
g_r_tr      = np.zeros(N_TRAIN)
for f_ in range(5):
    tr_     = folds != f_
    U, sv, Vt = np.linalg.svd(X[img_tr[tr_]], full_matrices=False)
    yb      = Y_tr[tr_].mean(1)
    g_r_tr[~tr_] = X[img_tr[~tr_]] @ (Vt.T @ (sv / (sv ** 2 + fit['lam_ridge']) * (U.T @ (yb - yb.mean()))))
ab, bb      = fit_poisson_glm(np.repeat(g_r_tr[:, None], REP_TRAIN, 0), Y_tr.ravel(), 0.0)
pred['ridge+exp'] = np.exp((Xte @ fit['ridge']) * ab[0] + bb)
r_max       = np.sqrt(explainable_variance(Y_te))

fig, axes   = plt.subplots(2, 4, figsize=panel_figsize(4, 2))
show_filter(axes[0, 0], k_true, 'True filter')
show_filter(axes[0, 1], fit['sta'], 'STA\nr = %.2f with true' % fcorr(fit['sta']))
show_filter(axes[0, 2], fit['ridge'], 'Ridge regression (10h)\nr = %.2f' % fcorr(fit['ridge']))
show_filter(axes[0, 3], fit['glm'], 'Poisson GLM (LNP)\nr = %.2f' % fcorr(fit['glm']))

ax          = axes[1, 0]
ax.scatter(pred['true'], pred['ridge'], s=3, color=CLR['ridge'], lw=0, label='ridge (linear)')
ax.scatter(pred['true'], pred['glm'], s=3, color=CLR['glm'], lw=0, label='Poisson GLM')
lim         = [min(0, pred['ridge'].min()), pred['true'].max() * 1.05]
ax.plot(lim, lim, color='k', lw=0.6)
ax.axhline(0, color='0.6', lw=0.4, ls=':')
ax.set_xlabel('True rate μ (test images)')
ax.set_ylabel('Predicted response')
ax.set_title('Held-out predictions')
ax.legend(frameon=False)

ax          = axes[1, 1]
g_r_te      = Xte @ fit['ridge']
gc, ym, ys  = binned_nonlinearity(np.repeat(g_r_te, REP_TEST), Y_te.ravel(), nbins=10)
ax.errorbar(gc, ym, ys, fmt='o', color=CLR['ridge'], ms=2, lw=0.6, label='binned (test)')
gg          = np.linspace(g_r_te.min(), g_r_te.max(), 100)
ax.plot(gg, np.exp(gg * ab[0] + bb), color=CLR['ridge'], lw=0.6, label='exp fit (train, out of fold)')
ax.plot(gg, fit['ridge_mean'] + gg, color='0.6', lw=0.6, ls='--', label='linear (ridge)')
ax.set_xlabel('Drive of the ridge filter')
ax.set_ylabel('Mean response')
ax.set_title('Two-step LN: recovered N')
ax.legend(frameon=False)

ax          = axes[1, 2]
names       = ['ridge', 'ridge+exp', 'glm', 'true']
q           = [np.corrcoef(pred[n], ybar_te)[0, 1] / r_max for n in names]
ax.bar(np.arange(4), q, color=[CLR['ridge'], CLR['ridge'], CLR['glm'], CLR['true']])
ax.set_xticks(np.arange(4), ['ridge', 'ridge\n+exp', 'GLM', 'true\nmodel'])
ax.set_ylabel('RF quality q = r / r_max')
ax.set_ylim(0, 1.1)
ax.axhline(1, color='0.6', lw=0.4, ls=':')
ax.set_title('Correlation with 10-rep. means')

ax          = axes[1, 3]
bps         = [bits_per_spike(Y_te.ravel(), np.repeat(pred[n], REP_TEST)) for n in names[1:]]
ax.bar(np.arange(1, 4), bps, color=[CLR['ridge'], CLR['glm'], CLR['true']])
ax.set_xticks(np.arange(4), ['ridge\n(μ ≤ 0)', 'ridge\n+exp', 'GLM', 'true\nmodel'])
ax.set_ylabel('Bits / spike (held out)')
ax.set_title('Likelihood (single trials)')
fig.tight_layout()
my_savefig(fig, savedir, '10j_4_estimation')
print('lambda ridge %.0f, GLM %.0f; q:' % (fit['lam_ridge'], fit['lam_glm']),
      dict(zip(names, np.round(q, 3))), 'bits/spike:', dict(zip(names[1:], np.round(bps, 3))))


#%% 5. Filter recovery vs the number of training images and vs the mean response
# Few fits, fast: one simulation per condition, penalties fixed to those chosen by CV in section 4 (no CV here),
# L-BFGS capped at MAXITER iterations (the filter correlation has converged long before the likelihood).
MAXITER     = 200
ntrains     = [300, 1000, 2300]
means       = [0.3, 2, 10]


def fit_fixed(Y_tr, img_tr):
    """STA, ridge and Poisson GLM with the section-4 penalties."""
    ybar    = Y_tr.mean(1)
    Xtr     = X[img_tr]
    U, sv, Vt = np.linalg.svd(Xtr, full_matrices=False)
    k_g, _  = fit_poisson_glm(np.repeat(Xtr, Y_tr.shape[1], axis=0), Y_tr.ravel(), fit['lam_glm'], maxiter=MAXITER)
    return dict(sta=Xtr.T @ (ybar - ybar.mean()), glm=k_g,
                ridge=Vt.T @ (sv / (sv ** 2 + fit['lam_ridge']) * (U.T @ (ybar - ybar.mean()))))


rs          = np.random.default_rng(100)
res_n       = np.zeros((len(ntrains), 1, 3))
res_m       = np.zeros((len(means), 1, 3))
for i_, n_ in enumerate(ntrains):
    im      = img_tr[rs.permutation(N_TRAIN)[:n_]]
    f       = fit_fixed(simulate(im, REP_TRAIN, rng=rs), im)
    res_n[i_, 0] = [fcorr(f[m]) for m in ['sta', 'ridge', 'glm']]
for i_, m_ in enumerate(means):
    f       = fit_fixed(simulate(img_tr, REP_TRAIN, mu=mu_all * m_ / MEANRESP, rng=rs), img_tr)
    res_m[i_, 0] = [fcorr(f[m]) for m in ['sta', 'ridge', 'glm']]

fig, axes   = plt.subplots(1, 3, figsize=panel_figsize(3, 1))
for ax, xv, res, xl in [(axes[0], ntrains, res_n, 'Training images (x %d presentations)' % REP_TRAIN),
                        (axes[1], means, res_m, 'Mean response (spikes / presentation)')]:
    for j, m in enumerate(['sta', 'ridge', 'glm']):
        ax.plot(xv, res[:, 0, j], 'o-', ms=2, lw=0.6, color=CLR[m],
                    label={'sta': 'STA', 'ridge': 'ridge', 'glm': 'Poisson GLM'}[m])
    ax.set_xscale('log')
    ax.set_ylim(0, 1)
    ax.set_xlabel(xl)
    ax.set_ylabel('Filter r with true')
    ax.legend(frameon=False)
axes[0].set_xscale('linear')
axes[0].set_xticks(ntrains)
axes[1].set_xticks(means, [str(m) for m in means])
axes[0].set_title('Data (mean resp. %.0f)' % MEANRESP)
axes[1].set_title('SNR (%d images)' % N_TRAIN)
ax          = axes[2]
ax.plot(LAM_GLM, (fit['cvll'] - fit['cvll'].max()) / np.log(2) / Y_tr.sum(), 'o-', color=CLR['glm'], ms=2)
ax.axvline(fit['lam_glm'], color='0.6', ls=':', lw=0.6)
ax.set_xscale('log')
ax.set_xlabel('L2 penalty λ')
ax.set_ylabel('CV log-lik. − max (bits / spike)')
ax.set_title('GLM penalty by CV likelihood')
fig.tight_layout()
my_savefig(fig, savedir, '10j_5_recovery')

#%% Notes: LNP / Poisson GLM vs the ridge regression of 10h
# - Ridge (10h) fits a linear-Gaussian model to the mean response per image: least squares, every image weighted
#   equally, no output nonlinearity, so it predicts negative responses and underestimates the sparse high-rate tail.
#   The filter is a regularized whitened STA (C + lam I)^-1 X'y; its shape is right only if the nonlinearity does not
#   interact with the non-Gaussian image statistics (Bussgang / Chichilnisky: exact for Gaussian stimuli).
# - The Poisson GLM maximizes the likelihood of the single-trial responses under the LNP model: the nonlinearity is
#   part of the fit, the noise model sets the weighting (variance = mean: high-rate images are noisier and weigh less
#   per unit of squared error), and the log-likelihood is concave for exp (and softplus), so the fit is unique.
# - Evaluation: correlation with the 10-repeat means (q) only scores the ranking of the images; bits per spike scores
#   the full predicted response distribution, single trials included.
# - For 10k: deconvolved activity / meanF is not a spike count; the Poisson likelihood still gives a consistent filter
#   (quasi-Poisson: only the mean model must be right), but the scale of y sets the effective SNR and the
#   over-dispersion (Fano > 1, shared gain) has to be checked per neuron, e.g. with the 10-repeat images.
