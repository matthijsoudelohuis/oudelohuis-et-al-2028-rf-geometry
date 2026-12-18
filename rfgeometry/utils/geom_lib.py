# -*- coding: utf-8 -*-
"""
Geometry of pairwise correlations in rotated delta RF coordinates, per pair rather than per 2D bin: extraction of
the pairs of a session (same filters and rotation as corr_lib.bin_corr_deltarf_ses) and the harmonic (polar)
decomposition corr(r, theta) = ring(r) + A2(r) cos 2theta + B2(r) sin 2theta + A1(r) sin theta, fitted jointly per
|delta RF| bin so that the angular terms are estimated at matched |delta RF| (not biased by uneven delta RF
sampling, unlike the sector CSI). Validated on model maps in 05d_validation_collinear.

Coordinates (as in bin_corr_deltarf_ses / plot_2D_mean_corr_dori): x = rotated delta azimuth = collinear axis (the
source's preferred orientation), y = rotated delta elevation = motion axis (+ = ahead of the source along its
preferred direction); delta RF = target - source; theta = arctan2(y, x), 0 = collinear, +90 = ahead.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests

from rfgeometry.utils.params import params
from rfgeometry.utils.plot_lib import panel_figsize
from rfgeometry.utils.pair_lib import filter_2d_areapair, filter_2d_layerpair, filter_2d_projpair

HARMONIC_TERMS = ('ring', 'A2', 'B2', 'A1')


def harmonic_map(X, Y, ring, A2=None, B2=None, A1=None):
    """Model correlation at rotated delta RF (X collinear, Y motion axis): each term is a function of r = |delta RF|
    (callable) or None (0)."""
    r, th = np.hypot(X, Y), np.arctan2(Y, X)
    out = ring(r)
    for f, basis in ((A2, np.cos(2 * th)), (B2, np.sin(2 * th)), (A1, np.sin(th))):
        if f is not None:
            out = out + f(r) * basis
    return out


def extract_pairs(ses, areapair=' ', layerpair=' ', projpair=' ', corr_type=None, rf_type=None, r2_thr=None,
                  tuned_thr=0, tuned_filter='both', dsi_thr=0, dsi_filter='both', min_dist=None, noise_thr=None,
                  dpref_field='delta_pref', rotate_prefori=True, rmax=None):
    """Ordered pairs (source i = row, target j = column) of one session that pass the same filters as
    bin_corr_deltarf_ses (RF fit r2 of both neurons, tuning, noise, minimal anatomical distance, NaN, pair category),
    as 1D arrays: x, y (rotated delta RF, deg), r, theta, corr, dori (from dpref_field), src, tgt and w (pair weight:
    1/2 when the pair is in the category in both orders, e.g. V1-V1, so every unordered pair counts once).
    With rotate_prefori, neurons without a preferred orientation are left out. rmax: keep r <= rmax only.
    dsi_thr / dsi_filter: DSI > dsi_thr for both neurons or the source only, as in bin_corr_deltarf_ses."""
    corr_type   = params['corr_type'] if corr_type is None else corr_type
    rf_type     = params['rf_type'] if rf_type is None else rf_type
    r2_thr      = params['r2_thr'] if r2_thr is None else r2_thr
    min_dist    = params['min_dist'] if min_dist is None else min_dist
    cd          = ses.celldata
    N           = len(cd)

    el, az      = cd['rf_el_' + rf_type].to_numpy(float), cd['rf_az_' + rf_type].to_numpy(float)
    d_el        = el[None, :] - el[:, None]               # target - source
    d_az        = az[None, :] - az[:, None]
    if rotate_prefori:                                    # identical to bin_corr_deltarf_ses
        theta   = np.deg2rad(360 - cd['pref_ori'].to_numpy(dtype=float))[:, None]
        c, s    = np.cos(theta), np.sin(theta)
        d_el, d_az = c * d_el - s * d_az, s * d_el + c * d_az
    corr        = getattr(ses, corr_type)

    ok_n        = np.asarray(cd['rf_r2_' + rf_type] > r2_thr)
    if noise_thr is not None:
        ok_n    = ok_n & np.asarray(cd['noise_level'] < noise_thr)
    filt        = np.outer(ok_n, ok_n)
    if tuned_thr:
        if tuned_thr < 1:
            tuned = np.asarray(cd['tuning_var'] > tuned_thr)
        else:
            tuned = np.asarray(cd['gOSI'] > np.nanpercentile(cd['gOSI'], 100 - tuned_thr))
        filt    = filt & (np.outer(tuned, tuned) if tuned_filter == 'both' else np.repeat(tuned[:, None], N, axis=1))
    if dsi_thr:
        dsi_ok  = np.asarray(cd['DSI'] > dsi_thr)
        filt    = filt & (np.outer(dsi_ok, dsi_ok) if dsi_filter == 'both' else np.repeat(dsi_ok[:, None], N, axis=1))
    filt        = filt & ~(ses.distmat_xy < min_dist) & np.isfinite(corr) & np.isfinite(d_el) & np.isfinite(d_az)
    filt        = filt & filter_2d_areapair(ses, areapair) & filter_2d_layerpair(ses, layerpair) & \
                  filter_2d_projpair(ses, projpair)
    np.fill_diagonal(filt, False)
    w           = np.where(filt.T, 0.5, 1.0)

    src, tgt    = np.nonzero(filt)
    x, y        = d_az[src, tgt], d_el[src, tgt]
    out         = dict(x=x, y=y, r=np.hypot(x, y), theta=np.arctan2(y, x), corr=corr[src, tgt],
                       dori=getattr(ses, dpref_field)[src, tgt] if hasattr(ses, dpref_field) else np.full(len(src), np.nan),
                       src=src, tgt=tgt, w=w[src, tgt])
    if rmax is not None:
        keep    = out['r'] <= rmax
        out     = {k: v[keep] for k, v in out.items()}
    return out


def fit_harmonic(r, theta, y, redges, weights=None, direction=True, min_counts=None):
    """Weighted least-squares fit of corr = ring + A2 cos 2theta + B2 sin 2theta (+ A1 sin theta if direction) with a
    separate coefficient of each term per |delta RF| bin (redges), fitted jointly so the angular terms are estimated
    at matched |delta RF|. Returns a dict of arrays (nbins,): ring, A2, B2, (A1), n (summed weights per bin).
    Bins with fewer than min_counts (default params['min_counts']) pairs are NaN for all terms."""
    min_counts  = params['min_counts'] if min_counts is None else min_counts
    r, theta, y = (np.asarray(a, float) for a in (r, theta, y))
    w           = np.ones_like(y) if weights is None else np.asarray(weights, float)
    nb          = len(redges) - 1
    ib          = np.digitize(r, redges) - 1
    ok          = (ib >= 0) & (ib < nb) & np.isfinite(y) & np.isfinite(theta)
    n           = np.bincount(ib[ok], weights=w[ok], minlength=nb)
    good        = n >= max(min_counts, 1)
    ok          = ok & good[np.clip(ib, 0, nb - 1)]
    terms       = {'ring': np.ones_like(theta), 'A2': np.cos(2 * theta), 'B2': np.sin(2 * theta)}
    if direction:
        terms['A1'] = np.sin(theta)
    out         = {k: np.full(nb, np.nan) for k in terms}
    out['n']    = n
    if not ok.any():
        return out
    bins        = np.nonzero(good)[0]
    col         = np.full(nb, -1)
    col[bins]   = np.arange(len(bins))
    nrow, nbg   = ok.sum(), len(bins)
    D           = np.zeros((nrow, nbg * len(terms)))
    sw          = np.sqrt(w[ok])
    for it, v in enumerate(terms.values()):
        D[np.arange(nrow), it * nbg + col[ib[ok]]] = v[ok] * sw
    coef        = np.linalg.lstsq(D, y[ok] * sw, rcond=None)[0]
    for it, k in enumerate(terms):
        out[k][bins] = coef[it * nbg:(it + 1) * nbg]
    return out


def harmonic_csi(fit, redges, surround=None):
    """CSI (collinear - perpendicular sector means) implied by the fitted A2 in the surround (params['geom_surround']):
    4/pi * the count-weighted mean of A2 over the bins whose centers lie in the surround. Same units as the sector
    CSI of collinear_selectivity_index, but at matched |delta RF|."""
    surround    = params['geom_surround'] if surround is None else surround
    rc          = (np.asarray(redges[:-1]) + np.asarray(redges[1:])) / 2
    sel         = (rc >= surround[0]) & (rc <= surround[1]) & np.isfinite(fit['A2'])
    if not sel.any():
        return np.nan
    return 4 / np.pi * np.average(fit['A2'][sel], weights=fit['n'][sel])


def harmonic_surround(fit, redges, term, surround=None):
    """Count-weighted mean of one fitted term over the surround bins (e.g. 'B2' as the oblique control, 'A1' for ahead
    vs behind)."""
    surround    = params['geom_surround'] if surround is None else surround
    rc          = (np.asarray(redges[:-1]) + np.asarray(redges[1:])) / 2
    sel         = (rc >= surround[0]) & (rc <= surround[1]) & np.isfinite(fit[term])
    return np.average(fit[term][sel], weights=fit['n'][sel]) if sel.any() else np.nan


def reconstruct_harmonic_map(fit, redges, bincenters_2d, terms=HARMONIC_TERMS):
    """Fitted map on the 2D grid of bin centers (rows = y (motion axis), columns = x (collinear), like the maps of
    bin_corr_deltarf_ses): the per-bin coefficients are linearly interpolated in r; NaN outside the fitted range."""
    rc          = (np.asarray(redges[:-1]) + np.asarray(redges[1:])) / 2
    X, Y        = np.meshgrid(bincenters_2d, bincenters_2d)
    R, TH       = np.hypot(X, Y), np.arctan2(Y, X)
    basis       = {'ring': np.ones_like(TH), 'A2': np.cos(2 * TH), 'B2': np.sin(2 * TH), 'A1': np.sin(TH)}
    out         = np.zeros_like(R)
    for k in terms:
        if k not in fit:
            continue
        c       = fit[k]
        okc     = np.isfinite(c)
        if not okc.any():
            return np.full_like(R, np.nan)
        out     = out + np.interp(R, rc[okc], c[okc], left=c[okc][0], right=np.nan) * basis[k]
    out[(R > rc[np.isfinite(fit['ring'])].max()) | ~np.isfinite(out)] = np.nan
    return out


def fit_harmonic_sessions(sessions, areapairs, deltaoris, redges, bincenters_2d=None, dpref_field='delta_pref',
                          min_pairs=None, **pairkwargs):
    """fit_harmonic per session, area pair and delta ori (pairs with dpref_field == each value of deltaoris), on the
    pairs of extract_pairs(**pairkwargs) with r <= redges[-1]. Returns a dict of arrays:
    fit[term] (deltaoris, sessions, nbins, areapairs) for ring, A2, B2, A1 and n; csi (4/pi * surround A2), b2 (4/pi *
    surround B2), a1 (surround A1), each (deltaoris, sessions, areapairs); and with bincenters_2d also map (deltaoris,
    sessions, ny, nx, areapairs), the fitted maps on that grid. Fits with fewer than min_pairs pairs (default
    10 * params['min_counts']) are NaN."""
    min_pairs   = 10 * params['min_counts'] if min_pairs is None else min_pairs
    nO, nS, nA  = len(deltaoris), len(sessions), len(areapairs)
    nb          = len(redges) - 1
    out         = {'fit': {k: np.full((nO, nS, nb, nA), np.nan) for k in HARMONIC_TERMS + ('n',)},
                   'csi': np.full((nO, nS, nA), np.nan), 'b2': np.full((nO, nS, nA), np.nan),
                   'a1': np.full((nO, nS, nA), np.nan)}
    if bincenters_2d is not None:
        out['map'] = np.full((nO, nS, len(bincenters_2d), len(bincenters_2d), nA), np.nan)
    for ises, ses in enumerate(sessions):
        for iap, areapair in enumerate(areapairs):
            if areapair != ' ' and not np.isin(areapair.split('-'), ses.celldata['roi_name'].unique()).all():
                continue
            P   = extract_pairs(ses, areapair, dpref_field=dpref_field, rmax=redges[-1], **pairkwargs)
            for iori, dori in enumerate(deltaoris):
                sel = P['dori'] == dori
                if sel.sum() < min_pairs:
                    continue
                fit = fit_harmonic(P['r'][sel], P['theta'][sel], P['corr'][sel], redges, weights=P['w'][sel])
                for k in out['fit']:
                    out['fit'][k][iori, ises, :, iap] = fit[k]
                out['csi'][iori, ises, iap] = harmonic_csi(fit, redges)
                out['b2'][iori, ises, iap]  = 4 / np.pi * harmonic_surround(fit, redges, 'B2')
                out['a1'][iori, ises, iap]  = harmonic_surround(fit, redges, 'A1')
                if bincenters_2d is not None:
                    out['map'][iori, ises, :, :, iap] = reconstruct_harmonic_map(fit, redges, bincenters_2d)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Statistics and figures of the harmonic fits (fit_harmonic_sessions output), shared by 05e/05f and 06b/06c/06e
# ----------------------------------------------------------------------------------------------------------------------
HTERM_STYLE = [('ring', 'k', 'ring: isotropic'), ('A2', 'tab:red', 'A2 cos2θ: >0 collinear, <0 perpendicular'),
               ('B2', 'tab:purple', 'B2 sin2θ: oblique (axis rotation), control'),
               ('A1', 'tab:blue', 'A1 sinθ: >0 ahead, <0 behind')]
SURR_KEYS   = {'A2': 'csi', 'B2': 'b2', 'A1': 'a1'}     # surround summaries in fit_harmonic_sessions output


def mean_sem_t(a, axis=1):
    """Mean, SEM, t (= mean / SEM) and n of the finite values along axis (sessions)."""
    m, n = np.nanmean(a, axis=axis), np.sum(np.isfinite(a), axis=axis)
    se   = np.nanstd(a, axis=axis, ddof=1) / np.sqrt(n)
    return m, se, m / se, n


def harmonic_surround_tests(hres, areapairs, dvals, method=None, verbose=True):
    """One-sample t-tests across sessions of the surround-averaged A2, B2 and A1 against 0, per area pair and delta
    value, corrected over delta values x terms (method, default params['multcomp_method']). Returns {iap: p array
    (len(dvals), 3)} with columns A2, B2, A1 (the 4/pi scaling of csi/b2 does not change t or p)."""
    method  = params['multcomp_method'] if method is None else method
    pcorr   = {}
    for iap, areapair in enumerate(areapairs):
        p   = np.array([[stats.ttest_1samp(hres[SURR_KEYS[t]][i, :, iap], 0, nan_policy='omit').pvalue
                         for t in SURR_KEYS] for i in range(len(dvals))], dtype=float)
        ok  = np.isfinite(p)
        pc  = np.full(p.shape, np.nan)
        if ok.any():
            pc[ok] = multipletests(p[ok], method=method)[1]
        pcorr[iap] = pc
        if verbose:
            print('%s surround t-tests (corrected p), rows delta, columns A2, B2, A1:' % areapair)
            print(pd.DataFrame(pc, index=list(dvals), columns=list(SURR_KEYS)).round(4))
    return pcorr


def _stars(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''


def _ses_mean_map(m, cnt=None):
    m = np.array(m, dtype=float)
    if cnt is not None:
        m[cnt < params['min_counts']] = np.nan
    return np.nanmean(m, axis=0)


def _split_half_r(maps, cnt=None):
    a = _ses_mean_map(maps[0::2], None if cnt is None else cnt[0::2])
    b = _ses_mean_map(maps[1::2], None if cnt is None else cnt[1::2])
    ok = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 3 else np.nan


def plot_harmonic_maps(hres, obs2d, cnt2d, bincenters_2d, redges, dvals, iap, areapair, pcorr=None, dlabel='Δori',
                       ylabel_map='Motion axis Δ RF (deg)'):
    """4 rows x len(dvals): observed maps (session means, bins with < params['min_counts'] pairs left out), harmonic-
    fitted maps (split-half r over odd vs even sessions in the titles), the ring term and the angular terms A2, B2, A1
    vs |delta RF| (mean +- SEM over sessions), with asterisks (pcorr from harmonic_surround_tests) in the color of the
    term above the surround band. obs2d, cnt2d: (dvals, sessions, ny, nx, areapairs)."""
    rcent   = (np.asarray(redges[:-1]) + np.asarray(redges[1:])) / 2
    rmax    = redges[-1]
    inr     = np.hypot(*np.meshgrid(bincenters_2d, bincenters_2d)) <= rmax
    nD      = len(dvals)
    fig, axes = plt.subplots(4, nD, figsize=panel_figsize(nD, 4), squeeze=False)
    for i, d in enumerate(dvals):
        obs, cnt, hm = obs2d[i, ..., iap], cnt2d[i, ..., iap], hres['map'][i, ..., iap]
        mo, mh  = _ses_mean_map(obs, cnt), _ses_mean_map(hm)
        mo[~inr] = np.nan
        vals    = np.concatenate([mo[inr], mh[inr]])
        vmin, vmax = np.nanpercentile(vals, [2, 98]) if np.isfinite(vals).any() else (0, 1)
        for irow, (M, lab, rsh) in enumerate([(mo, 'observed', _split_half_r(np.where(inr, obs, np.nan), cnt)),
                                              (mh, 'harmonic fit', _split_half_r(hm))]):
            ax = axes[irow, i]
            ax.pcolormesh(bincenters_2d, bincenters_2d, M, cmap='magma', vmin=vmin, vmax=vmax, shading='nearest')
            ax.set_xlim([-rmax, rmax]); ax.set_ylim([-rmax, rmax])
            ax.set_aspect('equal')
            ax.set_title('%s %g, %s\nsplit-half r %.2f' % (dlabel, d, lab, rsh))
            ax.set_xticks([-rmax, 0, rmax]); ax.set_yticks([-rmax, 0, rmax])
        for term, clr, lab in HTERM_STYLE:
            ax      = axes[2 if term == 'ring' else 3, i]
            m, se, _, _ = mean_sem_t(hres['fit'][term][i, :, :, iap], axis=0)
            ax.plot(rcent, m, color=clr, label=lab)
            ax.fill_between(rcent, m - se, m + se, color=clr, alpha=0.2, linewidth=0)
        for irow, ttl in [(2, 'ring'), (3, 'angular terms')]:
            ax      = axes[irow, i]
            ax.axhline(0, color='grey', linewidth=0.3)
            ax.axvspan(*params['geom_surround'], color='grey', alpha=0.1, linewidth=0)
            ax.set_xlabel('|Δ RF| (deg)')
            ax.set_title('%s %g, %s' % (dlabel, d, ttl))
    for irow in (2, 3):
        lims = np.array([a.get_ylim() for a in axes[irow, :]])
        for a in axes[irow, :]:
            a.set_ylim(lims[:, 0].min(), lims[:, 1].max())
    if pcorr is not None:
        ylo, yhi = axes[3, 0].get_ylim()
        for i in range(nD):
            for k, (term, clr, _) in enumerate(HTERM_STYLE[1:]):
                st = _stars(pcorr[iap][i, k]) if np.isfinite(pcorr[iap][i, k]) else ''
                if st:
                    axes[3, i].text(np.mean(params['geom_surround']), yhi - (k + 0.5) * 0.08 * (yhi - ylo), st,
                                    color=clr, ha='center', va='center', fontsize=7)
    axes[1, 0].set_xlabel('Collinear Δ RF (deg)')
    axes[1, 0].set_ylabel(ylabel_map)
    axes[2, 0].set_ylabel('ring (corr)')
    axes[3, 0].set_ylabel('Angular coefficient (corr)')
    for ax in axes[2:, :].flat:
        sns.despine(ax=ax, top=True, right=True, offset=3)
    h, l = [], []
    for irow in (2, 3):
        hh, ll = axes[irow, -1].get_legend_handles_labels()
        h, l = h + hh, l + ll
    fig.legend(h, l, frameon=False, fontsize=5, loc='lower center', ncol=4)
    fig.suptitle('%s: observed vs harmonic-fitted maps' % areapair)
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def plot_harmonic_vs_sector(sector, hres, dvals, areapairs, dlabel='Δ pref ori (deg)', sector_label='sector CSI',
                            harm_key='csi', harm_scale=1.0, harm_label='harmonic 4/π·A2', ylabel='Surround CSI (corr)'):
    """Top: a sector measure (sessions as columns: (dvals, sessions, areapairs)) vs its harmonic counterpart
    (harm_scale * hres[harm_key]), mean +- SEM over sessions with t per delta value in the legend. Bottom: the other
    surround terms (4/pi B2, A1, 4/pi A2 except the one on top)."""
    nAP     = len(areapairs)
    dv      = np.asarray(dvals, dtype=float)
    off     = 0.06 * (dv.max() - dv.min()) / max(len(dv) - 1, 1)
    others  = [(k, c, l) for k, c, l in [('csi', 'tab:red', '4/π·A2 (collinear)'), ('b2', 'tab:purple', '4/π·B2 (oblique)'),
                                         ('a1', 'tab:blue', 'A1 (ahead)')] if k != harm_key]
    fig, axes = plt.subplots(2, nAP, figsize=panel_figsize(nAP, 2.6), sharex=True, squeeze=False)
    for iap, areapair in enumerate(areapairs):
        ax = axes[0, iap]
        for data, lab, clr, o in [(sector, sector_label, 'grey', -off), (harm_scale * hres[harm_key], harm_label, 'k', off)]:
            m, se, t, n = mean_sem_t(data[:, :, iap])
            ax.errorbar(dv + o, m, se, color=clr, marker='o', markersize=2,
                        label='%s\nt: %s' % (lab, ' '.join('%.1f' % v for v in t)))
        ax.axhline(0, color='grey', linewidth=0.3)
        ax.set_title('%s (n=%d ses)' % (areapair, np.max(n)))
        ax.legend(frameon=False, fontsize=4, loc='upper center', bbox_to_anchor=(0.5, -0.08))
        ax = axes[1, iap]
        for j, (k, clr, lab) in enumerate(others):
            m, se, t, n = mean_sem_t(hres[k][:, :, iap])
            ax.errorbar(dv + (2 * j - 1) * off, m, se, color=clr, marker='o', markersize=2,
                        label='%s\nt: %s' % (lab, ' '.join('%.1f' % v for v in t)))
        ax.axhline(0, color='grey', linewidth=0.3)
        ax.set_xlabel(dlabel)
        ax.set_xticks(dv)
        ax.set_xticklabels(['%g' % v for v in dv], rotation=45 if len(dv) > 5 else 0)
        ax.legend(frameon=False, fontsize=4, loc='upper center', bbox_to_anchor=(0.5, -0.3))
    axes[0, 0].set_ylabel(ylabel)
    axes[1, 0].set_ylabel('Surround coefficient (corr)')
    sns.despine(fig=fig, top=True, right=True, offset=3)
    if len(dv) > 5:                                     # despine resets the tick label rotation
        for ax in axes[1, :]:
            plt.setp(ax.get_xticklabels(), rotation=45)
    plt.tight_layout(h_pad=3)
    return fig


def plot_harmonic_profile(hres, redges, dvals, areapairs, term='A2', dlabel='Δori',
                          ylabel='A2 (corr; >0 collinear)'):
    """One term vs |delta RF| per delta value (mean +- SEM over sessions), one panel per area pair."""
    rcent   = (np.asarray(redges[:-1]) + np.asarray(redges[1:])) / 2
    nAP     = len(areapairs)
    fig, axes = plt.subplots(1, nAP, figsize=panel_figsize(nAP, 1), sharey=True, squeeze=False)
    clrs    = plt.cm.viridis(np.linspace(0, 0.9, len(dvals)))
    for iap, areapair in enumerate(areapairs):
        ax = axes[0, iap]
        for i, d in enumerate(dvals):
            m, se, _, _ = mean_sem_t(hres['fit'][term][i, :, :, iap], axis=0)
            ax.plot(rcent, m, color=clrs[i], label='%s %g' % (dlabel, d))
            ax.fill_between(rcent, m - se, m + se, color=clrs[i], alpha=0.2, linewidth=0)
        ax.axhline(0, color='grey', linewidth=0.3)
        ax.axvspan(*params['geom_surround'], color='grey', alpha=0.1, linewidth=0)
        ax.set_title(areapair)
        ax.set_xlabel('|Δ RF| (deg)')
    axes[0, 0].set_ylabel(ylabel)
    axes[0, 0].legend(frameon=False, fontsize=5)
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout()
    return fig
