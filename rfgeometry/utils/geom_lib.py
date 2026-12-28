# -*- coding: utf-8 -*-
"""
Geometry of pairwise correlations in rotated delta RF coordinates, per pair rather than per 2D bin: extraction of
the pairs of a session (same filters and rotation as corr_lib.bin_corr_deltarf_ses) and the harmonic (polar)
decomposition corr(r, theta) = ring(r) + A2(r) cos 2theta + B2(r) sin 2theta + A1(r) sin theta, fitted jointly per
|delta RF| bin so that the angular terms are estimated at matched |delta RF| (not biased by uneven delta RF
sampling, unlike the sector CSI). Validated on model maps in 06c_validation_collinear.

Coordinates (as in bin_corr_deltarf_ses / plot_2D_mean_corr_dori): x = rotated delta azimuth = collinear axis (the
source's preferred orientation), y = rotated delta elevation = motion axis (+ = ahead of the source along its
preferred direction); delta RF = target - source; theta = arctan2(y, x), 0 = collinear, +90 = ahead.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from matplotlib.colors import Normalize, TwoSlopeNorm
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


def fit_harmonic(r, theta, y, redges, weights=None, direction=True, min_counts=None, strata=None):
    """Weighted least-squares fit of corr = ring + A2 cos 2theta + B2 sin 2theta (+ A1 sin theta if direction) with a
    separate coefficient of each term per |delta RF| bin (redges), fitted jointly so the angular terms are estimated
    at matched |delta RF|. Returns a dict of arrays (nbins,): ring, A2, B2, (A1), n (summed weights per bin).
    Bins with fewer than min_counts (default params['min_counts']) pairs are NaN for all terms.
    strata (optional, one label per pair, e.g. the source neuron's preferred orientation): the ring is fitted per
    stratum and |delta RF| bin (the angular terms stay shared per bin), so the angular terms are estimated within
    strata. Needed when the correlation level differs between strata whose pairs sample delta RF angles differently:
    rotating by the preferred orientation maps the session's (azimuth-elongated) RF sampling onto different rotated
    axes for different preferences, so level differences between preferences become spurious A2 (06p/06q). The
    returned ring is then the count-weighted mean over strata."""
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
    if strata is not None:
        return _fit_harmonic_strata(ib, ok, w, y, terms, np.asarray(strata)[ok], good, nb, out)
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


def _fit_harmonic_strata(ib, ok, w, y, terms, strata, good, nb, out):
    """fit_harmonic with a ring coefficient per (stratum, |delta RF| bin) and the angular terms per bin."""
    bins        = np.nonzero(good)[0]
    col         = np.full(nb, -1)
    col[bins]   = np.arange(len(bins))
    nbg         = len(bins)
    cb          = col[ib[ok]]
    _, sidx     = np.unique(strata, return_inverse=True)
    cell        = sidx * nbg + cb                                   # (stratum, bin) cell of each pair
    ucell, cidx = np.unique(cell, return_inverse=True)
    ang         = [k for k in terms if k != 'ring']
    nrow        = ok.sum()
    sw          = np.sqrt(w[ok])
    D           = np.zeros((nrow, len(ucell) + nbg * len(ang)))
    D[np.arange(nrow), cidx] = sw
    for it, k in enumerate(ang):
        D[np.arange(nrow), len(ucell) + it * nbg + cb] = terms[k][ok] * sw
    coef        = np.linalg.lstsq(D, y[ok] * sw, rcond=None)[0]
    for it, k in enumerate(ang):
        out[k][bins] = coef[len(ucell) + it * nbg:len(ucell) + (it + 1) * nbg]
    wc          = np.bincount(cidx, weights=w[ok])                  # weight per cell
    cbin        = ucell % nbg
    for b in range(nbg):
        m       = cbin == b
        out['ring'][bins[b]] = np.average(coef[:len(ucell)][m], weights=wc[m])
    return out


def harmonic_csi(fit, redges, surround=None):
    """CSI (collinear - perpendicular sector means) implied by the fitted A2 in the surround (params['deltarf_surround']):
    4/pi * the count-weighted mean of A2 over the bins whose centers lie in the surround. Same units as the sector
    CSI of collinear_selectivity_index, but at matched |delta RF|."""
    surround    = params['deltarf_surround'] if surround is None else surround
    rc          = (np.asarray(redges[:-1]) + np.asarray(redges[1:])) / 2
    sel         = (rc >= surround[0]) & (rc <= surround[1]) & np.isfinite(fit['A2'])
    if not sel.any():
        return np.nan
    return 4 / np.pi * np.average(fit['A2'][sel], weights=fit['n'][sel])


def harmonic_surround(fit, redges, term, surround=None):
    """Count-weighted mean of one fitted term over the surround bins (e.g. 'B2' as the oblique control, 'A1' for ahead
    vs behind)."""
    surround    = params['deltarf_surround'] if surround is None else surround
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
                          min_pairs=None, strata=None, **pairkwargs):
    """fit_harmonic per session, area pair and delta ori (pairs with dpref_field == each value of deltaoris), on the
    pairs of extract_pairs(**pairkwargs) with r <= redges[-1]. Returns a dict of arrays:
    fit[term] (deltaoris, sessions, nbins, areapairs) for ring, A2, B2, A1 and n; csi (4/pi * surround A2), b2 (4/pi *
    surround B2), a1 (surround A1), each (deltaoris, sessions, areapairs); and with bincenters_2d also map (deltaoris,
    sessions, ny, nx, areapairs), the fitted maps on that grid. Fits with fewer than min_pairs pairs (default
    10 * params['min_counts']) are NaN.
    strata: None, 'pref' = ring per source preferred orientation (pref_ori mod 180) and |delta RF| bin
    (fit_harmonic(strata=...)): angular terms estimated within preferred orientations, free of the confound between
    preference-dependent correlation levels and preference-dependent rotated RF sampling (06p/06q). 'pref_dir' = the
    same per source preferred direction (mod 360), needed for A1 (ahead / behind), which flips between opposite
    directions (07e)."""
    if strata not in (None, 'pref', 'pref_dir'):
        raise ValueError("strata must be None, 'pref' or 'pref_dir'")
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
                st  = None
                if strata is not None:
                    period = 180 if strata == 'pref' else 360
                    st  = np.mod(ses.celldata['pref_ori'].to_numpy(float), period)[P['src'][sel]]
                fit = fit_harmonic(P['r'][sel], P['theta'][sel], P['corr'][sel], redges, weights=P['w'][sel],
                                   strata=st)
                for k in out['fit']:
                    out['fit'][k][iori, ises, :, iap] = fit[k]
                out['csi'][iori, ises, iap] = harmonic_csi(fit, redges)
                out['b2'][iori, ises, iap]  = 4 / np.pi * harmonic_surround(fit, redges, 'B2')
                out['a1'][iori, ises, iap]  = harmonic_surround(fit, redges, 'A1')
                if bincenters_2d is not None:
                    out['map'][iori, ises, :, :, iap] = reconstruct_harmonic_map(fit, redges, bincenters_2d)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Statistics and figures of the harmonic fits (fit_harmonic_sessions output), shared by 06d/06e and 07b/07c/07e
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
            ax.axvspan(*params['deltarf_surround'], color='grey', alpha=0.1, linewidth=0)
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
                    axes[3, i].text(np.mean(params['deltarf_surround']), yhi - (k + 0.5) * 0.08 * (yhi - ylo), st,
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
        ax.axvspan(*params['deltarf_surround'], color='grey', alpha=0.1, linewidth=0)
        ax.set_title(areapair)
        ax.set_xlabel('|Δ RF| (deg)')
    axes[0, 0].set_ylabel(ylabel)
    axes[0, 0].legend(frameon=False, fontsize=5)
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout()
    return fig


# ----------------------------------------------------------------------------------------------------------------------
# Alternative map constructions (06g GR / 06h SP within area, 07f GR / 07g SP across areas): instead of the session-mean
# correlation per rotated delta RF bin, a difference of two maps built on comparable delta RF sampling:
#   (1) tuned vs untuned neurons (above vs below a percentile of a tuning measure per area), both rotated by their own
#       preferred direction: untuned neurons have a noisy preferred direction, so their map carries the delta RF
#       sampling and the isotropic structure but little tuning-related geometry;
#   (2) observed vs a preferred direction shuffle (within area, among the neurons that enter the pairs):
#       'target': each source keeps its own preferred direction, so every pair keeps its rotated delta RF (the maps
#                 sample exactly the same rotated delta RFs); only the target's preference is permuted, which destroys
#                 delta ori. Null of a delta ori group = a random subset of all pairs with the same rotated geometry.
#       'all':    preferences permuted across neurons (null (b) of analysis_plan 0.4): unrotated delta RFs and the
#                 preference distribution kept, the relation between a neuron's RF position and its tuning destroyed.
#                 The null map is what RF sampling (e.g. an offset between the V1 and PM RF populations) and the
#                 preference distribution alone produce after rotation.
# All per pair (extract_pairs with rotate_prefori=False, rotated here), so the shuffles do not re-extract the pairs.
# ----------------------------------------------------------------------------------------------------------------------
def map_bins(binresolution=None, binlim=None):
    """Bin edges and centers of the 2D delta RF maps, as in corr_lib.bin_corr_deltarf_ses (binresolution default
    params['binresolution'], binlim default params['deltarf_max'])."""
    binresolution   = params['binresolution'] if binresolution is None else binresolution
    binlim          = params['deltarf_max'] if binlim is None else binlim
    binedges        = np.arange(-binlim, binlim, binresolution) + binresolution / 2
    return binedges, binedges[:-1] + binresolution / 2


def rotate_pairs(d_az, d_el, pref_src):
    """Rotate the delta RF of each pair (target - source) by the source's preferred direction (deg), identical to
    bin_corr_deltarf_ses: returns x (collinear axis) and y (motion axis, + = ahead)."""
    theta   = np.deg2rad(360 - np.asarray(pref_src, dtype=float))
    c, s    = np.cos(theta), np.sin(theta)
    return s * d_el + c * d_az, c * d_el - s * d_az


def delta_pref_pairs(pref_a, pref_b, direction=False):
    """Difference in preferred orientation (0-90 deg) or, with direction, preferred direction (0-180 deg), as
    loaddata.pairwise.compute_delta_pref."""
    d   = np.asarray(pref_a, dtype=float) - np.asarray(pref_b, dtype=float)
    return np.abs(np.mod(d + 180, 360) - 180) if direction else np.abs(np.mod(d + 90, 180) - 90)


def group_mask(dori, group):
    """Pairs in a delta ori group: None = all pairs, a value, or an inclusive [min, max] range."""
    if group is None:
        return np.ones(len(dori), dtype=bool)
    lo, hi  = (group, group) if np.isscalar(group) else group
    return (dori >= lo - 1e-6) & (dori <= hi + 1e-6)


def group_label(group):
    return 'all' if group is None else ('%g' % group if np.isscalar(group) else '%g-%g' % tuple(group))


def bin_pairs_2d(x, y, val, w, binedges):
    """Weighted sum of val and summed weights per 2D bin: (ny, nx) arrays, rows = y (motion axis), columns = x
    (collinear), like the maps of bin_corr_deltarf_ses."""
    nb      = len(binedges) - 1
    ix      = np.searchsorted(binedges, x, side='right') - 1
    iy      = np.searchsorted(binedges, y, side='right') - 1
    ok      = (ix >= 0) & (ix < nb) & (iy >= 0) & (iy < nb)
    flat    = iy[ok] * nb + ix[ok]
    s       = np.bincount(flat, weights=(w * val)[ok], minlength=nb * nb).reshape(nb, nb)
    n       = np.bincount(flat, weights=w[ok], minlength=nb * nb).reshape(nb, nb)
    return s, n


def sector_csi_pairs(x, y, val, w, surround=None, min_counts=None):
    """Surround sector CSI from pairs, as collinear_selectivity_index on the bin_corr_deltarf_ses angular surround bins:
    four 90 deg sectors centered on +collinear, ahead, -collinear, behind, in |delta RF| within surround (default
    params['deltarf_surround']); mean of the collinear sectors - mean of the perpendicular sectors; sectors with fewer than
    min_counts (weighted) pairs left out."""
    surround    = params['deltarf_surround'] if surround is None else surround
    min_counts  = params['min_counts'] if min_counts is None else min_counts
    r           = np.hypot(x, y)
    sel         = (r >= surround[0]) & (r <= surround[1])
    # sector assignment exactly as the angular bins of bin_corr_deltarf_ses (same handling of the 45 deg borders):
    # collinear = sectors 0 and 2, perpendicular = 1 and 3
    phi         = np.mod(np.arctan2(x[sel], y[sel]) + np.pi / 2, 2 * np.pi)
    phi         = np.mod(phi + np.pi / 4, 2 * np.pi) - np.pi / 4
    k           = np.clip(np.floor((phi + np.pi / 4) / (np.pi / 2)).astype(int), 0, 3)
    s           = np.bincount(k, weights=(w * val)[sel], minlength=4)
    n           = np.bincount(k, weights=w[sel], minlength=4)
    with np.errstate(invalid='ignore', divide='ignore'):
        m       = s / n
    m[n < min_counts] = np.nan
    col, perp   = m[[0, 2]], m[[1, 3]]
    if not (np.isfinite(col).any() and np.isfinite(perp).any()):
        return np.nan
    return np.nanmean(col) - np.nanmean(perp)


def _session_pairs(ses, areapairs, **pairkwargs):
    """Unrotated pairs per area pair (extract_pairs, rotate_prefori=False) with a finite preferred direction for both
    neurons; None for an area pair the session does not have."""
    pref    = ses.celldata['pref_ori'].to_numpy(dtype=float)
    out     = []
    for areapair in areapairs:
        if areapair != ' ' and not np.isin(areapair.split('-'), ses.celldata['roi_name'].unique()).all():
            out.append(None)
            continue
        P   = extract_pairs(ses, areapair, rotate_prefori=False, **pairkwargs)
        ok  = np.isfinite(pref[P['src']]) & np.isfinite(pref[P['tgt']])
        out.append({'d_az': P['x'][ok], 'd_el': P['y'][ok], 'corr': P['corr'][ok], 'w': P['w'][ok],
                    'src': P['src'][ok], 'tgt': P['tgt'][ok]})
    return out


def _empty_maps(nG, nS, nb, nA):
    return np.full((nG, nS, nb, nb, nA), np.nan), np.zeros((nG, nS, nb, nb, nA))


def tuning_split_maps(sessions, areapairs, groups, split_field='tuning_var', split_perc=50, direction_dori=False,
                      redges=None, binedges=None, **pairkwargs):
    """Rotated delta RF maps of pairs of two tuned neurons vs pairs of two untuned neurons: per session and area, the
    neurons with an RF fit (r2 > r2_thr) and a preferred direction are split at the split_perc percentile of
    celldata[split_field] ('tuned' above, 'untuned' at or below). Every pair is rotated by its source's preferred
    direction, delta ori groups (group_mask) from celldata['pref_ori'] (orientation, or direction with
    direction_dori). pairkwargs go to extract_pairs (corr_type, rf_type, r2_thr, ...; tuned_thr is set to 0).
    Returns a dict with, per class ('tuned', 'untuned'): map / cnt (groups, sessions, ny, nx, areapairs; mean
    correlation and weighted pair count per bin), csi (sector CSI) and hcsi (harmonic 4/pi A2 at matched |delta RF|,
    redges default 0:5:55) (groups, sessions, areapairs), npairs; plus bincenters and the split thresholds."""
    binedges        = map_bins()[0] if binedges is None else binedges
    redges          = np.arange(0, 55, 5) if redges is None else redges
    r2_thr          = params['r2_thr'] if pairkwargs.get('r2_thr') is None else pairkwargs['r2_thr']
    rf_type         = params['rf_type'] if pairkwargs.get('rf_type') is None else pairkwargs['rf_type']
    pairkwargs      = {**pairkwargs, 'tuned_thr': 0}
    nG, nS, nA, nb  = len(groups), len(sessions), len(areapairs), len(binedges) - 1
    classes         = ('tuned', 'untuned')
    res             = {'bincenters': binedges[:-1] + np.diff(binedges) / 2, 'groups': groups, 'classes': classes,
                       'thr': np.full((nS, 2), np.nan)}
    for cl in classes:
        res[cl]     = dict(zip(('map', 'cnt'), _empty_maps(nG, nS, nb, nA)))
        for k in ('csi', 'hcsi', 'npairs'):
            res[cl][k] = np.full((nG, nS, nA), np.nan)

    for ises, ses in enumerate(sessions):
        cd          = ses.celldata
        pref        = cd['pref_ori'].to_numpy(dtype=float)
        field       = cd[split_field].to_numpy(dtype=float)
        elig        = np.asarray(cd['rf_r2_' + rf_type] > r2_thr) & np.isfinite(pref) & np.isfinite(field)
        member      = {cl: np.zeros(len(cd), dtype=bool) for cl in classes}
        for ia, area in enumerate(params['areas']):
            inarea  = elig & np.asarray(cd['roi_name'] == area)
            if inarea.sum() < 10:
                continue
            thr     = np.percentile(field[inarea], split_perc)
            res['thr'][ises, ia] = thr
            member['tuned']   |= inarea & (field > thr)
            member['untuned'] |= inarea & (field <= thr)

        for iap, P in enumerate(_session_pairs(ses, areapairs, **pairkwargs)):
            if P is None:
                continue
            x, y    = rotate_pairs(P['d_az'], P['d_el'], pref[P['src']])
            dori    = delta_pref_pairs(pref[P['src']], pref[P['tgt']], direction=direction_dori)
            for cl in classes:
                incl    = member[cl][P['src']] & member[cl][P['tgt']]
                for ig, g in enumerate(groups):
                    m   = incl & group_mask(dori, g)
                    if m.sum() < 10 * params['min_counts']:
                        continue
                    s, n = bin_pairs_2d(x[m], y[m], P['corr'][m], P['w'][m], binedges)
                    with np.errstate(invalid='ignore'):
                        res[cl]['map'][ig, ises, :, :, iap] = s / n
                    res[cl]['cnt'][ig, ises, :, :, iap]    = n
                    res[cl]['csi'][ig, ises, iap]          = sector_csi_pairs(x[m], y[m], P['corr'][m], P['w'][m])
                    r, th = np.hypot(x[m], y[m]), np.arctan2(y[m], x[m])
                    fit = fit_harmonic(r, th, P['corr'][m], redges, weights=P['w'][m])
                    res[cl]['hcsi'][ig, ises, iap]         = harmonic_csi(fit, redges)
                    res[cl]['npairs'][ig, ises, iap]       = P['w'][m].sum()
    return res


def pref_shuffle_maps(sessions, areapairs, groups, nshuf=100, modes=('target', 'all'), direction_dori=False, seed=0,
                      binedges=None, **pairkwargs):
    """Observed rotated delta RF maps per delta ori group and the same maps under preferred direction shuffles (see the
    section comment): per shuffle, celldata['pref_ori'] is permuted within each area among the neurons that enter any
    of the area pairs; 'target' uses the permuted preference for the target only (delta ori), 'all' for the rotation
    and delta ori. One permutation per shuffle and session, shared by the area pairs and modes. pairkwargs go to
    extract_pairs (corr_type, rf_type, r2_thr, tuned_thr, ...).
    Returns a dict: bincenters, groups, modes; obs: map / cnt (groups, sessions, ny, nx, areapairs) and csi (groups,
    sessions, areapairs); per mode: map (pooled over shuffles: summed correlations / summed counts), cnt (mean count
    per shuffle), csi (nshuf, groups, sessions, areapairs)."""
    binedges        = map_bins()[0] if binedges is None else binedges
    rng             = np.random.default_rng(seed)
    nG, nS, nA, nb  = len(groups), len(sessions), len(areapairs), len(binedges) - 1
    res             = {'bincenters': binedges[:-1] + np.diff(binedges) / 2, 'groups': groups, 'modes': modes,
                       'nshuf': nshuf, 'obs': dict(zip(('map', 'cnt'), _empty_maps(nG, nS, nb, nA)))}
    res['obs']['csi'] = np.full((nG, nS, nA), np.nan)
    for mode in modes:
        res[mode]   = dict(zip(('map', 'cnt'), _empty_maps(nG, nS, nb, nA)))
        res[mode]['csi'] = np.full((nshuf, nG, nS, nA), np.nan)

    def _fill(dest, ig, ises, iap, x, y, corr, w, m, ishuf=None):
        if m.sum() < 10 * params['min_counts']:
            return None
        s, n    = bin_pairs_2d(x[m], y[m], corr[m], w[m], binedges)
        csi     = sector_csi_pairs(x[m], y[m], corr[m], w[m])
        if ishuf is None:
            with np.errstate(invalid='ignore'):
                dest['map'][ig, ises, :, :, iap] = s / n
            dest['cnt'][ig, ises, :, :, iap] = n
            dest['csi'][ig, ises, iap]       = csi
        else:
            dest['csi'][ishuf, ig, ises, iap] = csi
        return s, n

    for ises, ses in enumerate(tqdm(sessions, desc='Preference shuffles')):
        cd          = ses.celldata
        pref        = cd['pref_ori'].to_numpy(dtype=float)
        area        = cd['roi_name'].to_numpy()
        pairs       = _session_pairs(ses, areapairs, **pairkwargs)
        used        = np.zeros(len(cd), dtype=bool)
        for P in pairs:
            if P is not None:
                used[P['src']] = True
                used[P['tgt']] = True
        # observed
        for iap, P in enumerate(pairs):
            if P is None:
                continue
            x, y    = rotate_pairs(P['d_az'], P['d_el'], pref[P['src']])
            dori    = delta_pref_pairs(pref[P['src']], pref[P['tgt']], direction=direction_dori)
            for ig, g in enumerate(groups):
                _fill(res['obs'], ig, ises, iap, x, y, P['corr'], P['w'], group_mask(dori, g))
        # shuffles: summed maps over shuffles per mode
        acc         = {mode: (np.zeros((nG, nb, nb, nA)), np.zeros((nG, nb, nb, nA))) for mode in modes}
        for ishuf in range(nshuf):
            perm        = pref.copy()
            for a in np.unique(area[used]):
                idx     = np.nonzero(used & (area == a))[0]
                perm[idx] = pref[rng.permutation(idx)]
            for iap, P in enumerate(pairs):
                if P is None:
                    continue
                for mode in modes:
                    psrc    = pref[P['src']] if mode == 'target' else perm[P['src']]
                    x, y    = rotate_pairs(P['d_az'], P['d_el'], psrc)
                    dori    = delta_pref_pairs(psrc, perm[P['tgt']], direction=direction_dori)
                    for ig, g in enumerate(groups):
                        out = _fill(res[mode], ig, ises, iap, x, y, P['corr'], P['w'], group_mask(dori, g), ishuf)
                        if out is not None:
                            acc[mode][0][ig, :, :, iap] += out[0]
                            acc[mode][1][ig, :, :, iap] += out[1]
        for mode in modes:
            s, n    = acc[mode]
            with np.errstate(invalid='ignore'):
                res[mode]['map'][:, ises] = np.where(n > 0, s / n, np.nan)
            res[mode]['cnt'][:, ises] = n / nshuf
    return res


# ----------------------------------------------------------------------------------------------------------------------
# Screen-referenced, preference-group-averaged maps (Marques et al. 2018, Nat Neurosci, Fig. 5g-j / 6f-h, ported from
# bouton counts to pairwise correlations; 06u). The standard rotated map pools the pairs of all source preferences in
# each rotated bin, so a bin's mean mixes preference-specific correlation levels in proportions that depend on the
# angle (RF sampling elongated on the screen): composition confound, 06p/06q. Here, in this order:
#   1. reference: per session and area pair, the mean correlation per (unrotated) screen delta RF bin of the pairs of
#      reference sources (untuned neurons) with the same targets; each tuned-source pair gets its residual
#      corr - reference(screen bin). Removes structure fixed to the screen (sampling, azimuth vs elevation decay).
#   2. per preference group (orientation, groups of `step` deg): rotate the residuals by the group's preference and
#      compute the sector CSI / rotated map of that group alone.
#   3. average over groups with one fixed weight per group (its number of tuned source neurons), the same in every bin,
#      so level differences between groups add an isotropic offset only.
# Variants for the decomposition: 'pooled' (standard: all tuned-source pairs pooled, no reference), 'pooled_ref'
# (reference subtracted, pooled), 'groupavg' (per group, fixed weights, no reference), 'screenref' (both).
# Null: preference labels permuted among the tuned sources (the reference and the tuned / untuned split are kept).
# ----------------------------------------------------------------------------------------------------------------------
SCREENREF_VARIANTS = ('pooled', 'pooled_ref', 'groupavg', 'screenref')


def screen_reference_residuals(d_az, d_el, corr, w, is_ref, binedges, min_counts=None):
    """Residual of every pair from the mean correlation of the reference pairs (is_ref) in its unrotated screen delta
    RF bin (binedges, deg); NaN where the reference bin has fewer than min_counts (weighted) pairs (default
    params['min_counts']) or the pair lies outside the grid."""
    min_counts  = params['min_counts'] if min_counts is None else min_counts
    nb          = len(binedges) - 1
    s, n        = bin_pairs_2d(d_az[is_ref], d_el[is_ref], corr[is_ref], w[is_ref], binedges)   # rows = d_el
    with np.errstate(invalid='ignore', divide='ignore'):
        ref     = s / n
    ref[n < min_counts] = np.nan
    ix          = np.searchsorted(binedges, d_az, side='right') - 1
    iy          = np.searchsorted(binedges, d_el, side='right') - 1
    ok          = (ix >= 0) & (ix < nb) & (iy >= 0) & (iy < nb)
    refval      = np.full(len(corr), np.nan)
    refval[ok]  = ref[iy[ok], ix[ok]]
    return corr - refval


def _csi_measures(x, y, val, w, ranges, redges, min_counts):
    """(2, len(ranges)): sector CSI and harmonic CSI (4/pi A2 at matched |delta RF|, fit_harmonic on redges) per
    |delta RF| range, of rotated pairs (x collinear, y motion axis)."""
    out     = np.full((2, len(ranges)), np.nan)
    fit     = fit_harmonic(np.hypot(x, y), np.arctan2(y, x), val, redges, weights=w)
    for ir, rng in enumerate(ranges):
        out[0, ir] = sector_csi_pairs(x, y, val, w, surround=rng, min_counts=min_counts)
        out[1, ir] = harmonic_csi(fit, redges, surround=rng)
    return out


def group_weighted_csi(d_az, d_el, val, w, pref_src, src, step=22.5, binedges=None, ranges=None, min_counts=None,
                       maps=True, redges=None, min_cover=0.8):
    """Per preference group (round(pref mod 180 / step)), rotate the pairs by the group's orientation and compute the
    sector CSI and the harmonic CSI (4/pi A2 at matched |delta RF|, redges default 0:5:55; robust to the uneven angular
    sampling within one group, where the sector CSI is biased towards 0) per |delta RF| range (ranges: list of (lo, hi),
    default [params['deltarf_surround']]) and the rotated map (mean val per bin, binedges default map_bins()); average
    over groups with one weight per group = its number of distinct source neurons (src). Pairs with NaN val are left
    out. The map is only fixed-weight where every group samples the bin: a bin far from the center is reached mainly by
    the groups whose collinear (or motion) axis lies along the long axis of the RF sampling, so averaging over the groups
    present brings the composition confound back. Map bins where the groups present carry less than min_cover of the
    total weight are NaN (the CSI is not affected: it averages within-group CSIs). Returns csi (2 measures (sector,
    harmonic), len(ranges)), map (ny, nx) or None, the per-group csi (ngroups, 2, len(ranges)), the weights (ngroups,)
    and the per-group maps (ngroups, ny, nx) or None."""
    binedges    = map_bins()[0] if binedges is None else binedges
    ranges      = [params['deltarf_surround']] if ranges is None else ranges
    min_counts  = params['min_counts'] if min_counts is None else min_counts
    redges      = np.arange(0, 55, 5) if redges is None else redges
    ngr         = int(round(180 / step))
    k           = np.round(np.mod(pref_src, 180) / step).astype(int) % ngr
    ok          = np.isfinite(val)
    nb          = len(binedges) - 1
    csi_g       = np.full((ngr, 2, len(ranges)), np.nan)
    wts         = np.zeros(ngr)
    map_g       = np.full((ngr, nb, nb), np.nan) if maps else None
    for g in range(ngr):
        m       = ok & (k == g)
        if not m.any():
            continue
        x, y    = rotate_pairs(d_az[m], d_el[m], g * step)
        wts[g]  = len(np.unique(src[m]))
        csi_g[g] = _csi_measures(x, y, val[m], w[m], ranges, redges, min_counts)
        if maps:
            s, n = bin_pairs_2d(x, y, val[m], w[m], binedges)
            with np.errstate(invalid='ignore', divide='ignore'):
                map_g[g] = np.where(n >= min_counts, s / n, np.nan)
    def wmean(a):                                   # weighted mean over groups, weights renormalized where finite
        W   = np.where(np.isfinite(a), wts.reshape((-1,) + (1,) * (a.ndim - 1)), 0)
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.nansum(np.nan_to_num(a) * W, axis=0) / W.sum(axis=0)
    mp          = None
    if maps:
        cover   = np.where(np.isfinite(map_g), wts[:, None, None], 0).sum(axis=0) / max(wts.sum(), 1)
        mp      = wmean(map_g)
        mp[cover < min_cover] = np.nan
    return wmean(csi_g), mp, csi_g, wts, map_g


def screenref_pairs(d_az, d_el, corr, w, pref, src, is_tuned_src, is_ref_src, step=22.5, binedges=None, ranges=None,
                    min_counts=None, maps=True):
    """All SCREENREF_VARIANTS for one set of pairs (unrotated delta RF d_az, d_el = target - source; pref = the
    source's preferred orientation per pair; is_tuned_src / is_ref_src: pair has a tuned / reference source). Returns
    {variant: (csi (2 measures (sector, harmonic), len(ranges)), map or None)}, plus, for 'groupavg' and 'screenref',
    the per-group maps (ngroups, ny, nx) and group weights (ngroups,) as third and fourth element. The pooled maps
    are composition-confounded at every |delta RF|; the group-averaged maps only where all groups sample the bin
    (see group_weighted_csi)."""
    binedges    = map_bins()[0] if binedges is None else binedges
    ranges      = [params['deltarf_surround']] if ranges is None else ranges
    resid       = screen_reference_residuals(d_az, d_el, corr, w, is_ref_src, binedges, min_counts)
    t           = is_tuned_src & np.isfinite(pref)
    out         = {}
    for variant, val in [('pooled', corr), ('pooled_ref', resid)]:
        m       = t & np.isfinite(val)
        x, y    = rotate_pairs(d_az[m], d_el[m], np.round(np.mod(pref[m], 180) / step) * step)
        csi     = _csi_measures(x, y, val[m], w[m], ranges, np.arange(0, 55, 5), min_counts)
        mp      = None
        if maps:
            s, n = bin_pairs_2d(x, y, val[m], w[m], binedges)
            with np.errstate(invalid='ignore', divide='ignore'):
                mp = np.where(n >= (params['min_counts'] if min_counts is None else min_counts), s / n, np.nan)
        out[variant] = (csi, mp)
    for variant, val in [('groupavg', corr), ('screenref', resid)]:
        csi, mp, _, wts, map_g = group_weighted_csi(d_az[t], d_el[t], val[t], w[t], pref[t], src[t], step=step,
                                                    binedges=binedges, ranges=ranges, min_counts=min_counts, maps=maps)
        out[variant] = (csi, mp, map_g, wts)
    return out


def screenref_sessions(sessions, areapairs, corr_type, tuned_field='gOSI', tuned_perc=50, ref_perc=50, step=22.5,
                       ranges=None, nshuf=0, seed=0, binedges=None, min_counts=None, **pairkwargs):
    """screenref_pairs per session and area pair. Sources: per session and area, neurons with an RF fit and a preferred
    orientation are 'tuned' above the tuned_perc percentile of celldata[tuned_field] and 'reference' at or below the
    ref_perc percentile (the reference needs no preference). Targets: all neurons of the target area with an RF fit
    (no tuning filter, as the V1 map position in Marques et al.). pairkwargs go to extract_pairs (rf_type, r2_thr,
    min_dist, ...). nshuf > 0: 'screenref' CSI under preference permutations among the tuned sources of each area.
    Returns a dict: csi[variant] (sessions, areapairs, 2 measures (sector, harmonic), len(ranges)), map[variant]
    (sessions, ny, nx, areapairs), map_g[variant] per preference group (sessions, ngroups, ny, nx, areapairs) and
    group_w (sessions, ngroups, areapairs) for 'groupavg' and 'screenref', null (nshuf, sessions, areapairs, 2,
    len(ranges)), n_tuned / n_ref (sessions, areapairs) source neurons, bincenters."""
    binedges    = map_bins()[0] if binedges is None else binedges
    ranges      = [params['deltarf_surround']] if ranges is None else ranges
    rf_type     = pairkwargs.get('rf_type') or params['rf_type']
    r2_thr      = params['r2_thr'] if pairkwargs.get('r2_thr') is None else pairkwargs['r2_thr']
    rng_        = np.random.default_rng(seed)
    nS, nA, nR, nb = len(sessions), len(areapairs), len(ranges), len(binedges) - 1
    res         = {'csi': {v: np.full((nS, nA, 2, nR), np.nan) for v in SCREENREF_VARIANTS},
                   'map': {v: np.full((nS, nb, nb, nA), np.nan) for v in SCREENREF_VARIANTS},
                   'null': np.full((nshuf, nS, nA, 2, nR), np.nan), 'n_tuned': np.zeros((nS, nA)),
                   'n_ref': np.zeros((nS, nA)), 'bincenters': binedges[:-1] + np.diff(binedges) / 2, 'ranges': ranges}
    ngr         = int(round(180 / step))
    res['map_g'] = {v: np.full((nS, ngr, nb, nb, nA), np.nan) for v in ('groupavg', 'screenref')}
    res['group_w'] = np.zeros((nS, ngr, nA))
    for ises, ses in enumerate(tqdm(sessions, desc='Screen-referenced maps')):
        cd      = ses.celldata
        pref    = cd['pref_ori'].to_numpy(dtype=float)
        field   = cd[tuned_field].to_numpy(dtype=float)
        area    = cd['roi_name'].to_numpy()
        elig    = np.asarray(cd['rf_r2_' + rf_type] > r2_thr) & np.isfinite(field)
        tuned   = np.zeros(len(cd), bool)
        ref     = np.zeros(len(cd), bool)
        for a in np.unique(area):
            ina = elig & (area == a)
            if ina.sum() < 10:
                continue
            tuned |= ina & np.isfinite(pref) & (field > np.percentile(field[ina], tuned_perc))
            ref   |= ina & (field <= np.percentile(field[ina], ref_perc))
        perms   = []
        for _ in range(nshuf):                       # permute preferences among tuned neurons within each area
            p   = pref.copy()
            for a in np.unique(area):
                idx = np.nonzero(tuned & (area == a))[0]
                p[idx] = pref[rng_.permutation(idx)]
            perms.append(p)
        for iap, ap in enumerate(areapairs):
            if not np.isin(ap.split('-'), cd['roi_name'].unique()).all():
                continue
            P   = extract_pairs(ses, ap, corr_type=corr_type, rotate_prefori=False, tuned_thr=0, **pairkwargs)
            src = P['src']
            ist, isr = tuned[src], ref[src]
            res['n_tuned'][ises, iap] = len(np.unique(src[ist]))
            res['n_ref'][ises, iap]   = len(np.unique(src[isr]))
            if res['n_tuned'][ises, iap] < 10 or res['n_ref'][ises, iap] < 10:
                continue
            out = screenref_pairs(P['x'], P['y'], P['corr'], P['w'], pref[src], src, ist, isr, step=step,
                                  binedges=binedges, ranges=ranges, min_counts=min_counts)
            for v in SCREENREF_VARIANTS:
                res['csi'][v][ises, iap] = out[v][0]
                res['map'][v][ises, :, :, iap] = out[v][1]
                if v in res['map_g']:
                    res['map_g'][v][ises, :, :, :, iap] = out[v][2]
                    res['group_w'][ises, :, iap] = out[v][3]
            if nshuf:
                resid = screen_reference_residuals(P['x'], P['y'], P['corr'], P['w'], isr, binedges, min_counts)
                for ishuf, p in enumerate(perms):
                    t   = ist & np.isfinite(p[src])
                    res['null'][ishuf, ises, iap] = group_weighted_csi(P['x'][t], P['y'][t], resid[t], P['w'][t],
                                                                       p[src][t], src[t], step=step, ranges=ranges,
                                                                       min_counts=min_counts, maps=False)[0]
    return res


def session_diff(map_a, cnt_a, map_b, cnt_b, min_counts=None):
    """Per-session difference map a - b, NaN where either has fewer than min_counts pairs (default
    params['min_counts']); returns the difference and the smaller count, same shape as the inputs."""
    min_counts  = params['min_counts'] if min_counts is None else min_counts
    cnt         = np.minimum(cnt_a, cnt_b)
    d           = np.where((cnt_a >= min_counts) & (cnt_b >= min_counts), map_a - map_b, np.nan)
    return d, cnt


def plot_map_difference(maps, cnts, bincenters_2d, groups, labels, title='', deglim=60, gaussian_sigma=None, perclim=2):
    """Rows: map a, map b (session means) and a - b (session mean of the per-session differences); columns: delta ori
    groups. maps, cnts: [a, b], each (groups, sessions, ny, nx) for one area pair. Bins with fewer than
    params['min_counts'] pairs in a session are left out; maps smoothed for display with gaussian_sigma (default
    params['gaussian_sigma']). Every map has its own color scale and colorbar, from its perclim to 100 - perclim
    percentile; row 3 (a - b) is diverging with white = 0 when the range spans 0, else sequential (Reds / Blues).
    Dashed: the surround ring (params['deltarf_surround']); dotted: the 45 deg sector borders of the CSI."""
    from rfgeometry.utils.corr_lib import session_mean_map
    gaussian_sigma = params['gaussian_sigma'] if gaussian_sigma is None else gaussian_sigma
    nG          = len(groups)
    fig, axes   = plt.subplots(3, nG, figsize=panel_figsize(nG, 3), squeeze=False)
    X, Y        = np.meshgrid(bincenters_2d, bincenters_2d)
    outside     = np.hypot(X, Y) > deglim
    for ig, g in enumerate(groups):
        d, dc       = session_diff(maps[0][ig], cnts[0][ig], maps[1][ig], cnts[1][ig])
        mab         = [session_mean_map(maps[i][ig], cnts[i][ig], gaussian_sigma=gaussian_sigma)[0] for i in range(2)]
        md, _       = session_mean_map(d, dc, gaussian_sigma=gaussian_sigma)
        for irow, (M, cmap, lab) in enumerate([(mab[0], 'magma', labels[0]), (mab[1], 'magma', labels[1]),
                                               (md, 'RdBu_r', '%s - %s' % tuple(labels))]):
            ax      = axes[irow, ig]
            M       = np.where(outside, np.nan, M)
            vals    = M[np.isfinite(M)]
            lims    = np.percentile(vals, [perclim, 100 - perclim]) if len(vals) else (0, 1)
            if irow < 2:
                norm = Normalize(vmin=lims[0], vmax=lims[1])
            elif lims[0] < 0 < lims[1]:     # difference with both signs: diverging, white = 0
                norm = TwoSlopeNorm(vmin=lims[0], vcenter=0, vmax=lims[1])
            else:                           # one sign only: sequential (white would not mean 0)
                cmap, norm = ('Reds' if lims[0] >= 0 else 'Blues_r'), Normalize(vmin=lims[0], vmax=lims[1])
            im      = ax.pcolormesh(bincenters_2d, bincenters_2d, M, cmap=cmap, norm=norm, shading='nearest')
            ax.set_facecolor('grey')
            ax.set_aspect('equal')
            ax.set_xlim([-deglim, deglim]); ax.set_ylim([-deglim, deglim])
            ax.set_xticks([-deglim, 0, deglim]); ax.set_yticks([-deglim, 0, deglim])
            for rad in params['deltarf_surround']:
                ax.add_patch(plt.Circle((0, 0), rad, color='white', fill=False, linestyle='--', linewidth=0.4))
            for sx, sy in ((1, 1), (-1, -1), (-1, 1), (1, -1)):
                ax.plot([0, sx * deglim], [0, sy * deglim], color='white', linestyle=':', linewidth=0.4)
            ax.set_title('Δori %s: %s' % (group_label(g), lab), fontsize=5)
            cb      = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cb.ax.tick_params(labelsize=4)
    axes[-1, 0].set_xlabel('Collinear Δ RF (deg)')
    axes[-1, 0].set_ylabel('Motion axis Δ RF (deg)')
    fig.suptitle(title)
    plt.tight_layout()
    return fig


def plot_csi_difference(csi_a, csi_b, groups, areapairs, labels, ylabel='Surround CSI (corr)'):
    """Per area pair: CSI of a and b (mean +- SEM over sessions) per delta ori group (top) and the paired difference
    a - b (bottom) with the paired t-test p per group (uncorrected). csi_a, csi_b: (groups, sessions, areapairs).
    Returns the figure and a DataFrame of the tests."""
    gl          = [group_label(g) for g in groups]
    xg          = np.arange(len(groups))
    nA          = len(areapairs)
    fig, axes   = plt.subplots(2, nA, figsize=panel_figsize(nA, 2), sharex=True, squeeze=False)
    rows        = []
    for iap, areapair in enumerate(areapairs):
        ax      = axes[0, iap]
        for data, lab, clr, o in [(csi_a, labels[0], 'k', -0.1), (csi_b, labels[1], 'grey', 0.1)]:
            m, se, _, _ = mean_sem_t(data[:, :, iap])
            ax.errorbar(xg + o, m, se, color=clr, marker='o', markersize=2, label=lab)
        ax.axhline(0, color='grey', linewidth=0.3)
        ax.set_title(areapair)
        ax.legend(frameon=False, fontsize=5)
        ax      = axes[1, iap]
        d       = csi_a[:, :, iap] - csi_b[:, :, iap]
        m, se, t, n = mean_sem_t(d)
        ax.errorbar(xg, m, se, color='k', marker='o', markersize=2)
        for ig in range(len(groups)):
            ok  = np.isfinite(d[ig])
            ax.plot(np.full(ok.sum(), xg[ig]) + 0.15, d[ig][ok], '.', color='grey', markersize=1.5)
            p   = stats.ttest_1samp(d[ig][ok], 0).pvalue if ok.sum() > 2 else np.nan
            rows.append(dict(areapair=areapair, group=gl[ig], label_a=labels[0], label_b=labels[1],
                             csi_a=np.nanmean(csi_a[ig, :, iap]), csi_b=np.nanmean(csi_b[ig, :, iap]),
                             diff=m[ig], sem=se[ig], t=t[ig], n=n[ig], p=p))
        ax.axhline(0, color='grey', linewidth=0.3)
        for r in rows[-len(groups):]:
            if np.isfinite(r['p']):
                ax.text(gl.index(r['group']), ax.get_ylim()[1], _stars(r['p']), ha='center', va='top', fontsize=6)
        ax.set_xticks(xg)
        ax.set_xticklabels(gl, rotation=45)
        ax.set_xlabel('Δ pref ori group (deg)')
    axes[0, 0].set_ylabel(ylabel)
    axes[1, 0].set_ylabel('%s - %s' % tuple(labels))
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout(rect=(0, 0, 1, 0.93))     # room for a suptitle set by the caller
    return fig, pd.DataFrame(rows)


ISO_ORTHO_CLRS = {'iso-tuned': '#2166ac', 'ortho-tuned': '#e08214'}      # blue vs orange (no red/green pairs)


def csi_iso_ortho_tests(csi, classes, cats, areapairs, method=None):
    """Tests of surround CSIs per area pair: csi[cl] (cats, sessions, areapairs) for each class cl (e.g. tuned,
    untuned) and delta ori category (e.g. iso-, ortho-tuned). Families, each corrected over its tests per area pair
    (method, default params['multcomp_method']): 'vs 0' (one-sample t, every class x category), 'iso vs ortho' (paired
    t across sessions, per class) and '<class 0> vs <class 1>' (paired t, per category; only with two classes, e.g.
    'tuned vs untuned' or 'observed vs null'). Returns a
    DataFrame with mean, sem, n, t, p and p_corr per test."""
    method  = params['multcomp_method'] if method is None else method
    rows    = []
    for iap, areapair in enumerate(areapairs):
        fam = []
        for cl in classes:
            for ic, cat in enumerate(cats):
                a = csi[cl][ic, :, iap]
                a = a[np.isfinite(a)]
                r = stats.ttest_1samp(a, 0) if len(a) > 2 else None
                fam.append(dict(test='vs 0', comparison='%s %s' % (cl, cat), mean=np.mean(a) if len(a) else np.nan,
                                sem=stats.sem(a) if len(a) > 1 else np.nan, n=len(a),
                                t=r.statistic if r else np.nan, p=r.pvalue if r else np.nan))
        pairs = [('iso vs ortho', '%s: %s - %s' % (cl, cats[0], cats[1]), csi[cl][0, :, iap], csi[cl][1, :, iap])
                 for cl in classes]
        if len(classes) == 2:
            pairs += [('%s vs %s' % tuple(classes), '%s: %s - %s' % (cat, classes[0], classes[1]),
                       csi[classes[0]][ic, :, iap], csi[classes[1]][ic, :, iap]) for ic, cat in enumerate(cats)]
        for test, comp, a, b in pairs:
            d = (a - b)[np.isfinite(a - b)]
            r = stats.ttest_1samp(d, 0) if len(d) > 2 else None
            fam.append(dict(test=test, comparison=comp, mean=np.mean(d) if len(d) else np.nan,
                            sem=stats.sem(d) if len(d) > 1 else np.nan, n=len(d),
                            t=r.statistic if r else np.nan, p=r.pvalue if r else np.nan))
        df  = pd.DataFrame(fam).assign(areapair=areapair)
        df['p_corr'] = np.nan
        for test, g in df.groupby('test'):
            ok = g['p'].notna()
            if ok.any():
                df.loc[g.index[ok], 'p_corr'] = multipletests(g['p'][ok], method=method)[1]
        rows.append(df)
    cols    = ['areapair', 'test', 'comparison', 'mean', 'sem', 'n', 't', 'p', 'p_corr']
    return pd.concat(rows, ignore_index=True)[cols]


def plot_csi_iso_ortho(csi, classes, cats, areapairs, tests, xlabel='Surround CSI (corr)', clrs=None):
    """Horizontal surround CSI plot, one panel per area pair: x = CSI (< 0 perpendicular, > 0 collinear enhanced),
    rows = delta ori categories (cats, e.g. iso- and ortho-tuned, colors clrs), within a row one marker per class
    (classes[0] filled, classes[1] open), mean +- SEM over sessions with the sessions as dots. Asterisks: CSI vs 0
    (p_corr of tests from csi_iso_ortho_tests); the paired tests (iso vs ortho, class vs class) are written in the
    panel."""
    clrs    = ISO_ORTHO_CLRS if clrs is None else clrs
    nA      = len(areapairs)
    offs    = np.linspace(0.15, -0.15, len(classes)) if len(classes) > 1 else [0]
    fig, axes = plt.subplots(1, nA, figsize=panel_figsize(nA, 1.3), squeeze=False)
    for iap, areapair in enumerate(areapairs):
        ax  = axes[0, iap]
        T   = tests[tests['areapair'] == areapair]
        for ic, cat in enumerate(cats):
            yrow = len(cats) - 1 - ic
            for icl, cl in enumerate(classes):
                a   = csi[cl][ic, :, iap]
                a   = a[np.isfinite(a)]
                if not len(a):
                    continue
                y   = yrow + offs[icl]
                ax.plot(a, y + np.random.default_rng(icl).uniform(-0.04, 0.04, len(a)), '.', color=clrs[cat],
                        alpha=0.35, markersize=2, markeredgewidth=0)
                ax.errorbar(np.mean(a), y, xerr=stats.sem(a) if len(a) > 1 else 0, color=clrs[cat], marker='o',
                            markersize=3.5, markerfacecolor=clrs[cat] if icl == 0 else 'white', capsize=0,
                            linewidth=0.8)
                p   = T.loc[(T['test'] == 'vs 0') & (T['comparison'] == '%s %s' % (cl, cat)), 'p_corr']
                if len(p) and np.isfinite(p.iloc[0]) and _stars(p.iloc[0]):
                    ax.text(1.02, y, _stars(p.iloc[0]), transform=ax.get_yaxis_transform(), color=clrs[cat],
                            va='center', ha='left', fontsize=6)
        ax.axvline(0, color='grey', linewidth=0.4, linestyle='--')
        ax.set_yticks(range(len(cats)))
        ax.set_yticklabels(cats[::-1])
        for lab in ax.get_yticklabels():
            lab.set_color(clrs[lab.get_text()])
        ax.set_ylim(-0.6, len(cats) - 0.4)
        lo, hi = ax.get_xlim()
        lim = max(abs(lo), abs(hi))
        ax.set_xlim(-lim, lim)
        ax.set_xlabel('%s\n← perpendicular   collinear →' % xlabel)
        txt = ['%s: p=%.3g' % (r['comparison'], r['p_corr']) for _, r in T[T['test'] != 'vs 0'].iterrows()]
        ax.set_title('%s\n%s' % (areapair, '\n'.join(txt)), fontsize=5)
        if iap == 0 and len(classes) > 1:
            from matplotlib.lines import Line2D
            ax.legend([Line2D([], [], color='k', marker='o', markersize=3.5, markerfacecolor=f, linestyle='none')
                       for f in ('k', 'white')], classes, frameon=False, fontsize=5, loc='center left',
                      bbox_to_anchor=(0, 0.5))     # in the empty band between the two rows
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout(rect=(0, 0, 1, 0.93))     # room for a suptitle set by the caller
    return fig


# ----------------------------------------------------------------------------------------------------------------------
# Offset model for a small subpopulation (labeled projection neurons as the source): the harmonic baseline (ring, A2, B2,
# A1 per |delta RF| bin) is shared by all pairs and therefore estimated mostly from the many unlabeled-source pairs;
# pairs with a labeled source get only a few smooth offset terms on top. Validated on simulated sessions in
# 08d_offset_model_validation.
# ----------------------------------------------------------------------------------------------------------------------
OFFSET_TERMS = ('level', 'center', 'A2s', 'A1s', 'B2s')
OFFSET_LABELS = {'level': 'level (all |ΔRF|)', 'center': 'center (Gaussian, |ΔRF| near 0)',
                 'A2s': 'surround A2: >0 collinear, <0 perpendicular', 'A1s': 'surround A1: >0 ahead, <0 behind',
                 'B2s': 'surround B2: oblique (control)'}


def offset_basis(r, theta, terms=OFFSET_TERMS, center_sigma=None, surround=None):
    """Offset basis functions at (r, theta) (arrays of equal shape), dict term -> values:
    level = 1; center = exp(-r^2 / (2 center_sigma^2)) (default center_sigma = params['deltarf_center'][1] / 1.5, 10 deg);
    A2s, A1s, B2s = cos 2theta, sin theta, sin 2theta inside the surround annulus (params['deltarf_surround'], 0 outside).
    Coefficients are in correlation units: the labeled - unlabeled difference at the center (center), everywhere
    (level), and the harmonic amplitudes in the surround (A2s: 4/pi * A2s = collinear - perpendicular sector difference,
    as harmonic_csi)."""
    center_sigma = params['deltarf_center'][1] / 1.5 if center_sigma is None else center_sigma
    surround     = params['deltarf_surround'] if surround is None else surround
    r, theta     = np.asarray(r, float), np.asarray(theta, float)
    ins          = ((r >= surround[0]) & (r <= surround[1])).astype(float)
    allb         = {'level': np.ones_like(r), 'center': np.exp(-r ** 2 / (2 * center_sigma ** 2)),
                    'A2s': np.cos(2 * theta) * ins, 'A1s': np.sin(theta) * ins, 'B2s': np.sin(2 * theta) * ins}
    return {k: allb[k] for k in terms}


def fit_offset_model(r, theta, y, lab, redges, weights=None, terms=OFFSET_TERMS, shared_terms=('center',),
                     min_counts=None, **basiskw):
    """Joint weighted least-squares fit of corr = harmonic baseline (ring + A2 cos2θ + B2 sin2θ + A1 sinθ, one
    coefficient per |delta RF| bin of redges, shared by all pairs) + lab * sum_k offset_k * basis_k(r, θ) (offset_basis),
    with lab = 1 for pairs with a labeled source. Bins with fewer than min_counts (default params['min_counts']) pairs
    are left out. shared_terms: offset basis functions also added to the baseline for all pairs (default the center
    Gaussian): the per-bin baseline is flat within a bin and cannot follow the steep center peak, and without a shared
    center term the labeled-only center offset absorbs part of that misfit (a bias of ~+0.0006 corr. for a 0.02 peak
    in 08d). Returns dict: baseline (as fit_harmonic: ring, A2, B2, A1, n per bin, plus shared: term -> coefficient),
    offsets (term -> coefficient), n_lab, n_unl (summed weights)."""
    min_counts  = params['min_counts'] if min_counts is None else min_counts
    r, theta, y = (np.asarray(a, float) for a in (r, theta, y))
    lab         = np.asarray(lab, bool)
    w           = np.ones_like(y) if weights is None else np.asarray(weights, float)
    nb          = len(redges) - 1
    ib          = np.digitize(r, redges) - 1
    ok          = (ib >= 0) & (ib < nb) & np.isfinite(y) & np.isfinite(theta)
    n           = np.bincount(ib[ok], weights=w[ok], minlength=nb)
    good        = n >= max(min_counts, 1)
    ok          = ok & good[np.clip(ib, 0, nb - 1)]
    out         = {'baseline': {k: np.full(nb, np.nan) for k in HARMONIC_TERMS}, 'offsets': {k: np.nan for k in terms},
                   'n_lab': np.sum(w[ok & lab]), 'n_unl': np.sum(w[ok & ~lab])}
    out['baseline']['n'] = n
    if not (ok & lab).any() or not (ok & ~lab).any():
        return out
    bins        = np.nonzero(good)[0]
    col         = np.full(nb, -1)
    col[bins]   = np.arange(len(bins))
    nbg         = len(bins)
    hb          = {'ring': np.ones_like(theta), 'A2': np.cos(2 * theta), 'B2': np.sin(2 * theta), 'A1': np.sin(theta)}
    shared_terms = tuple(shared_terms)
    ob          = offset_basis(r, theta, terms=tuple(dict.fromkeys(terms + shared_terms)), **basiskw)
    rows        = np.nonzero(ok)[0]
    sw          = np.sqrt(w[ok])
    n0          = nbg * len(hb)
    D           = np.zeros((len(rows), n0 + len(shared_terms) + len(terms)))
    for it, v in enumerate(hb.values()):
        D[np.arange(len(rows)), it * nbg + col[ib[ok]]] = v[ok]
    for it, k in enumerate(shared_terms):
        D[:, n0 + it] = ob[k][ok]
    for it, k in enumerate(terms):
        D[:, n0 + len(shared_terms) + it] = ob[k][ok] * lab[ok]
    coef        = np.linalg.lstsq(D * sw[:, None], y[ok] * sw, rcond=None)[0]
    for it, k in enumerate(hb):
        out['baseline'][k][bins] = coef[it * nbg:(it + 1) * nbg]
    out['baseline']['shared'] = {k: coef[n0 + it] for it, k in enumerate(shared_terms)}
    for it, k in enumerate(terms):
        out['offsets'][k] = coef[n0 + len(shared_terms) + it]
    return out


def separate_fit_offsets(r, theta, y, lab, redges, weights=None, terms=OFFSET_TERMS, min_counts=None, **basiskw):
    """The comparison estimator: full harmonic fits (fit_harmonic) to the labeled and to the unlabeled pairs
    separately, the difference of the fitted values (lab - unl) at the labeled pairs projected onto the offset basis
    (weighted least squares). Same parameters as fit_offset_model, without the shared baseline."""
    r, theta, y = (np.asarray(a, float) for a in (r, theta, y))
    lab         = np.asarray(lab, bool)
    w           = np.ones_like(y) if weights is None else np.asarray(weights, float)
    fits        = {g: fit_harmonic(r[m], theta[m], y[m], redges, weights=w[m], min_counts=min_counts)
                   for g, m in (('lab', lab), ('unl', ~lab))}
    rl, tl, wl  = r[lab], theta[lab], w[lab]
    ib          = np.digitize(rl, redges) - 1
    inb         = (ib >= 0) & (ib < len(redges) - 1)
    ibc         = np.clip(ib, 0, len(redges) - 2)
    hb          = {'ring': np.ones_like(tl), 'A2': np.cos(2 * tl), 'B2': np.sin(2 * tl), 'A1': np.sin(tl)}
    pred        = {g: sum(f[k][ibc] * hb[k] for k in HARMONIC_TERMS) for g, f in fits.items()}
    d           = pred['lab'] - pred['unl']
    ok          = inb & np.isfinite(d)
    out         = {k: np.nan for k in terms}
    if ok.sum() < len(terms) + 1:
        return out
    ob          = offset_basis(rl[ok], tl[ok], terms=terms, **basiskw)
    B           = np.column_stack([ob[k] for k in terms]) * np.sqrt(wl[ok])[:, None]
    coef        = np.linalg.lstsq(B, d[ok] * np.sqrt(wl[ok]), rcond=None)[0]
    return dict(zip(terms, coef))
