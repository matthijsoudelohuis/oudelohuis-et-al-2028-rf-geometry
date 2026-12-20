# -*- coding: utf-8 -*-
"""
Fraction of significantly positive and negative pairwise correlations as a function of anatomical distance (ΔXY,
lateral distance in the imaging plane, um), within area (V1-V1, PM-PM), for SP trace correlations and GR noise
correlations with the first FA factor removed per area (k=1, Rosenbaum et al. 2016). All neurons (ΔXY needs no RF).
The ΔXY counterpart of the |ΔRF| profiles of 06j (V1) and 06k (peak of the negative fraction).
Data: per-pair correlations and their significance (01b <corr>_logp: stratified circular-shift null, calibrated in
06i/06j, loaded by load_pairwise);
anatomical distance from 01b. Fractions at two-sided alpha = params['corr_thr'], per session (unordered pairs, ΔXY >= params['min_dist'],
bins with < params['min_counts'] pairs left out per session); markers are the means across sessions.
Fraction positive: exponential decay b + a exp(-ΔXY / lambda), weighted least squares on the session-mean profile
(weights = pairs per bin), 95% CI of lambda from bootstrapping sessions.
Fraction negative: Gaussian bump fit, bootstrap CI of the peak and leave-one-session-out test as in 06k
(corrsign_lib.peak_stats), with distance windows scaled to um: near 0-50 um, peak +- 25 um, far >= peak + 100 um.
"""

#%% ###################################################
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.corrsign_lib import sign_profiles, peak_stats, ses_profiles, _bump
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

savedir     = pipeline_dir('05b_ana_corr_sign_dxy', 'out')
resultdir   = pipeline_dir('05b_ana_corr_sign_dxy', 'store')

AREAPAIRS   = ['V1-V1', 'PM-PM']
PROTOCOLS   = ['SP', 'GR']
K           = 1                         # FA factors removed per area
CORR_FIELD  = {'SP': 'trace_corr_FA', 'GR': 'noise_corr_FA'}     # k = 1
xyedges     = np.arange(0, 625, 25)     # anatomical distance bins (um); the first bin holds 15-25 um (min_dist)
xycent      = xyedges[:-1] + 12.5
NBOOT       = 1000
PEAK_KW     = dict(near=(0, 50), halfwidth=25, far_offset=100, sig_bounds=(25, 250))   # um


#%% Exponential decay fit of the fraction positive
def _expdecay(x, b, a, lam):
    return b + a * np.exp(-x / lam)

def fit_exp(cent, prof, weights):
    ok      = np.isfinite(prof) & (weights > 0)
    if ok.sum() < 4:
        return dict(b=np.nan, a=np.nan, lam=np.nan)
    x, y, w = cent[ok], prof[ok], weights[ok]
    try:
        p, _ = curve_fit(_expdecay, x, y, p0=[y.min(), max(y.max() - y.min(), 1e-6), 150], sigma=1 / np.sqrt(w),
                         bounds=([-np.inf, 0, 5], [np.inf, np.inf, 5000]), maxfev=10000)
    except (RuntimeError, ValueError):
        return dict(b=np.nan, a=np.nan, lam=np.nan)
    return dict(b=p[0], a=p[1], lam=p[2])

def exp_stats(cent, prof, count, nboot=1000, seed=0, min_sessions=3):
    """Exponential fit to the session-mean profile (weights = total pairs per bin), bootstrap CI over sessions."""
    P       = ses_profiles(prof, count)
    sesok   = np.any(np.isfinite(P), axis=1)
    P, C    = P[sesok], count[sesok]

    def group_fit(Pb, Cb):
        n   = np.sum(np.isfinite(Pb), axis=0)
        with np.errstate(invalid='ignore'):
            m = np.nanmean(Pb, axis=0)
        m[n < min_sessions] = np.nan
        return fit_exp(cent, m, np.sum(np.where(np.isfinite(Pb), Cb, 0), axis=0).astype(float)), m

    grp, m  = group_fit(P, C)
    rng     = np.random.default_rng(seed)
    lams    = np.array([group_fit(P[b], C[b])[0]['lam'] for b in (rng.integers(0, len(P), len(P)) for _ in range(nboot))])
    return dict(group=grp, mean_profile=m, lam_ci=np.nanpercentile(lams, [2.5, 97.5]), nses=len(P))


#%% Profiles vs anatomical distance, exponential fits (positive) and peak statistics (negative)
profiles, expfits, peaks, rows = {}, {}, {}, []
for protocol in PROTOCOLS:
    sessions, nSessions = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
    for ses in sessions:
        if hasattr(ses, 'calciumdata'):
            del ses.calciumdata
    sessions    = load_pairwise(sessions, protocol=protocol, corr_fields=[CORR_FIELD[protocol]], pair_fields=['distmat_xy'],
                                delta_pref=False)
    pr          = sign_profiles(sessions, [CORR_FIELD[protocol]], AREAPAIRS, xyedges, rf_filter=None,
                                xvar='dxy')
    profiles[protocol] = pr
    for ia, ap in enumerate(AREAPAIRS):
        es      = exp_stats(xycent, pr['pos'][ia, 0], pr['count'][ia], nboot=NBOOT)
        ps      = peak_stats(xycent, pr['neg'][ia, 0], pr['count'][ia], nboot=NBOOT, **PEAK_KW)
        expfits[(protocol, ap)], peaks[(protocol, ap)] = es, ps
        g       = ps['group']
        rows.append(dict(protocol=protocol, areapair=ap, k=K, nses=ps['nses'],
                         median_pairs=np.median(pr['count'][ia].sum(axis=1)),
                         pos_lambda=es['group']['lam'], pos_lambda_ci_lo=es['lam_ci'][0], pos_lambda_ci_hi=es['lam_ci'][1],
                         pos_baseline=es['group']['b'], pos_amplitude=es['group']['a'],
                         neg_peak=g['mu'], neg_peak_ci_lo=ps['mu_ci'][0], neg_peak_ci_hi=ps['mu_ci'][2],
                         neg_width_sd=g['sig'], neg_baseline=g['b'], neg_amplitude=g['a'],
                         loo_peak_minus_near=ps['loo_peak_minus_near'][0], loo_p_near=ps['loo_peak_minus_near'][2],
                         loo_peak_minus_far=ps['loo_peak_minus_far'][0], loo_p_far=ps['loo_peak_minus_far'][2],
                         peak_exists=bool(ps['loo_peak_minus_near'][0] > 0 and ps['loo_peak_minus_near'][2] < 0.05
                                          and ps['loo_peak_minus_far'][0] > 0 and ps['loo_peak_minus_far'][2] < 0.05)))
    del sessions

table       = pd.DataFrame(rows)
table.to_csv(os.path.join(savedir, 'Frac_sign_dxy_fits.csv'), index=False)
pd.set_option('display.width', 250)
print(table.round(4).to_string(index=False))
with open(os.path.join(resultdir, 'frac_sign_dxy.pkl'), 'wb') as fh:
    pickle.dump(dict(profiles=profiles, expfits=expfits, peaks=peaks), fh)


#%% Or load the stored profiles and fits instead of recomputing (for the figure only)
with open(os.path.join(resultdir, 'frac_sign_dxy.pkl'), 'rb') as fh:
    res = pickle.load(fh)
profiles, expfits, peaks = res['profiles'], res['expfits'], res['peaks']


#%% Figure per protocol: fraction positive (red, left axis, exponential fit) and fraction negative (blue, right axis,
# bump fit with the peak +- bootstrap CI) in one panel; columns = V1-V1, PM-PM
clr_pos, clr_neg = '#c0392b', '#2c5aa0'
xf          = np.linspace(xyedges[0], xyedges[-1], 200)
for protocol in PROTOCOLS:
    fig, axes = plt.subplots(1, len(AREAPAIRS), figsize=panel_figsize(len(AREAPAIRS), 1))
    for ia, ap in enumerate(AREAPAIRS):
        ax      = axes[ia]
        ax2     = ax.twinx()
        # fraction positive, left axis
        es      = expfits[(protocol, ap)]
        ax.plot(xycent, es['mean_profile'], 'o', color=clr_pos, markersize=2.5, markeredgewidth=0)
        g       = es['group']
        txt_pos = ''
        if np.isfinite(g['lam']):
            ax.plot(xf, _expdecay(xf, g['b'], g['a'], g['lam']), color=clr_pos, linestyle=':', linewidth=0.8)
            txt_pos = u'λ = %.0f µm [%.0f, %.0f]' % (g['lam'], *es['lam_ci'])
        # fraction negative, right axis
        ps      = peaks[(protocol, ap)]
        ax2.plot(xycent, ps['mean_profile'], 'o', color=clr_neg, markersize=2.5, markeredgewidth=0)
        g       = ps['group']
        txt_neg = ''
        if np.isfinite(g['mu']):
            ax2.plot(xf, _bump(xf, g['b'], g['a'], g['mu'], g['sig']), color=clr_neg, linestyle=':', linewidth=0.8)
            lo, _, hi = ps['mu_ci']
            ax2.errorbar(g['mu'], g['b'] + g['a'], xerr=[[g['mu'] - lo], [hi - g['mu']]], fmt='v', color=clr_neg,
                         markersize=3, capsize=1.5, linewidth=0.6)
            txt_neg = u'peak %.0f µm [%.0f, %.0f]\np near %.2g, far %.2g' \
                      % (g['mu'], lo, hi, ps['loo_peak_minus_near'][2], ps['loo_peak_minus_far'][2])
        # headroom for the statistics: positive data in the lower part, negative data in the middle
        for a, frac_top in [(ax, 0.6), (ax2, 0.45)]:
            lo_, hi_ = a.get_ylim()
            a.set_ylim(lo_, lo_ + (hi_ - lo_) / frac_top)
        ax.text(0.98, 0.98, txt_pos, transform=ax.transAxes, ha='right', va='top', fontsize=5, color=clr_pos)
        ax.text(0.98, 0.88, txt_neg, transform=ax.transAxes, ha='right', va='top', fontsize=5, color=clr_neg)
        ax.set_ylabel('Fraction sig. positive', color=clr_pos)
        ax2.set_ylabel('Fraction sig. negative', color=clr_neg)
        ax.tick_params(axis='y', colors=clr_pos)
        ax2.tick_params(axis='y', colors=clr_neg)
        ax.spines['left'].set_color(clr_pos)
        ax2.spines['right'].set_color(clr_neg)
        for a, side in [(ax, 'right'), (ax2, 'left')]:
            a.spines[side].set_visible(False)
            a.spines['top'].set_visible(False)
        ax.spines['left'].set_position(('outward', 3))
        ax2.spines['right'].set_position(('outward', 3))
        ax.spines['bottom'].set_position(('outward', 3))
        ax2.spines['bottom'].set_visible(False)
        ax.set_xlabel(u'ΔXY (µm)')
        ax.set_title('%s (n=%d sessions)' % (ap, es['nses']))
    fig.suptitle('%s, k=%d FA factor removed, all neurons, alpha=%g' % (protocol, K, params['corr_thr']))
    fig.tight_layout(w_pad=3)
    my_savefig(fig, savedir, 'Dxy_frac_sign_%s' % protocol)

# %%
