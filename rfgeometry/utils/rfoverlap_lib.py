# -*- coding: utf-8 -*-
"""
RF overlap of neuron pairs and its relation to pairwise correlations (06y within area, 07j across areas).

RFs are the v2 axis-aligned 2D Gaussian fits (celldata rf_az_, rf_el_, rf_sx_, rf_sy_ <rf_type>, deg). For a pair
(i, j) with center offset (daz, del) (target - source):
    normalized distance  d_N = sqrt(daz^2 / (sx_i^2 + sx_j^2) + del^2 / (sy_i^2 + sy_j^2))
        (the Mahalanobis distance of the offset under the summed covariance: the ΔRF in units of the pair's joint RF
        size, the 'distance in RF overlap space'; d_N = 0 for identical centers, d_N ~ 1.2 at half-maximum overlap)
    overlap  O = sqrt(2 sx_i sx_j / (sx_i^2 + sx_j^2)) * sqrt(2 sy_i sy_j / (sy_i^2 + sy_j^2)) * exp(-d_N^2 / 2)
        (the normalized overlap integral of the two Gaussians, int g_i g_j / sqrt(int g_i^2 int g_j^2), 0-1: 1 only
        for identical RFs; the size term penalizes RFs of different size at the same center)
    pair RF size  s_pair = sqrt(sx_i sy_i sx_j sy_j)^(1/2) (geometric mean of the four sigmas, deg)
Size correction (size_correction=True): the maps are smoothed with a Gaussian of 1 block and sampled in blocks before
the fit, so the fitted sigma is ~ sqrt(sigma_true^2 + block^2 + block^2 / 12) per axis; corrected sigma =
sqrt(max(sigma^2 - 13/12 block^2, (block / 4)^2)), block width / height from sessiondata['RF_blockdeg'] (5 or 9 deg
grids: 270 / 52 or 270 / 26 deg wide, 66.9 / 13 or 66.9 / 7 deg high, as locate_rf_v2.grid_to_screen).
"""
import numpy as np
from scipy import stats

from rfgeometry.utils.params import params

SCREEN_AZ, SCREEN_EL = 270.0, 66.9         # deg, as locate_rf (vec_azimuth -135..135, vec_elevation -16.7..50.2)
GRIDS       = {5: (52, 13), 9: (26, 7)}     # RF_blockdeg -> (ncols, nrows)


def block_size(ses):
    """Block width and height (deg) of the session's sparse-noise grid (sessiondata['RF_blockdeg'], 5 or 9)."""
    bd      = int(round(float(ses.sessiondata['RF_blockdeg'].iloc[0])))
    ncols, nrows = GRIDS[bd]
    return SCREEN_AZ / ncols, SCREEN_EL / nrows


def rf_params(ses, rf_type=None, size_correction=False):
    """az, el, sx, sy (deg) per neuron; sigmas optionally corrected for the map smoothing and the block size."""
    rf_type = params['rf_type'] if rf_type is None else rf_type
    cd      = ses.celldata
    az, el  = cd['rf_az_' + rf_type].to_numpy(float), cd['rf_el_' + rf_type].to_numpy(float)
    sx, sy  = cd['rf_sx_' + rf_type].to_numpy(float), cd['rf_sy_' + rf_type].to_numpy(float)
    if size_correction:
        w, h    = block_size(ses)
        sx      = np.sqrt(np.maximum(sx ** 2 - 13 / 12 * w ** 2, (w / 4) ** 2))
        sy      = np.sqrt(np.maximum(sy ** 2 - 13 / 12 * h ** 2, (h / 4) ** 2))
    return az, el, sx, sy


def pair_geometry(ses, rf_type=None, size_correction=False):
    """N x N matrices (row = source): drf (|ΔRF|, deg), dN (normalized distance), overlap, spair (pair RF size,
    deg), daz, del (target - source)."""
    az, el, sx, sy = rf_params(ses, rf_type, size_correction)
    daz     = az[None, :] - az[:, None]
    dele    = el[None, :] - el[:, None]
    SX      = sx[:, None] ** 2 + sx[None, :] ** 2
    SY      = sy[:, None] ** 2 + sy[None, :] ** 2
    dN      = np.sqrt(daz ** 2 / SX + dele ** 2 / SY)
    size_t  = np.sqrt(2 * sx[:, None] * sx[None, :] / SX) * np.sqrt(2 * sy[:, None] * sy[None, :] / SY)
    overlap = size_t * np.exp(-dN ** 2 / 2)
    spair   = (sx[:, None] * sy[:, None] * sx[None, :] * sy[None, :]) ** 0.25
    return dict(drf=np.hypot(daz, dele), dN=dN, overlap=overlap, spair=spair, daz=daz, dele=dele)


def pair_mask(ses, areapair, neuron_ok, min_dist=None):
    """Upper-triangle boolean mask of the unordered pairs of an area pair ('V1-V1', 'PM-PM', 'V1-PM'), both neurons
    neuron_ok; within-area pairs need distmat_xy >= min_dist (default params['min_dist'])."""
    min_dist = params['min_dist'] if min_dist is None else min_dist
    areas   = ses.celldata['roi_name'].to_numpy()
    a1, a2  = areapair.split('-')
    m       = np.outer(areas == a1, areas == a2)
    m       = (m | m.T) & np.outer(neuron_ok, neuron_ok)
    m       = np.triu(m, k=1)
    if a1 == a2:
        m   = m & (ses.distmat_xy >= min_dist)
    return m


def stratum_index(strata_vals, strata_edges):
    """Joint stratum label per pair from a list of 1D variables and their bin edges (-1 = outside)."""
    lab     = np.zeros(len(strata_vals[0]), dtype=np.int64)
    ok      = np.ones(len(strata_vals[0]), dtype=bool)
    for v, e in zip(strata_vals, strata_edges):
        b   = np.digitize(v, e) - 1
        ok &= (b >= 0) & (b < len(e) - 1) & np.isfinite(v)
        lab = lab * (len(e) + 1) + np.clip(b, 0, len(e))
    lab[~ok] = -1
    return lab


def within_stratum_partial(y, x, lab, min_per_stratum=20, rank=True):
    """Correlation of y and x after removing the mean of each stratum from both (within-stratum, pooled over strata
    with >= min_per_stratum pairs); rank=True: ranks of y and x first (robust to the heavy tails of correlations).
    Returns r, n pairs used, slope of y on x (raw units, within strata)."""
    ok      = (lab >= 0) & np.isfinite(y) & np.isfinite(x)
    y, x, lab = y[ok], x[ok], lab[ok]
    if len(y) < 100:
        return np.nan, len(y), np.nan
    u, inv, cnt = np.unique(lab, return_inverse=True, return_counts=True)
    keep    = cnt[inv] >= min_per_stratum
    y, x, inv = y[keep], x[keep], inv[keep]
    if len(y) < 100:
        return np.nan, len(y), np.nan

    def demean(v):
        s   = np.bincount(inv, weights=v)
        c   = np.bincount(inv)
        return v - (s / np.maximum(c, 1))[inv]
    yr, xr  = demean(y), demean(x)
    slope   = np.sum(yr * xr) / np.sum(xr ** 2) if np.sum(xr ** 2) > 0 else np.nan
    if rank:
        yr, xr = demean(stats.rankdata(y)), demean(stats.rankdata(x))
    r       = np.sum(yr * xr) / np.sqrt(np.sum(yr ** 2) * np.sum(xr ** 2))
    return r, len(y), slope


def quantile_profile(y, x, nbins=10):
    """Mean of y in nbins quantile bins of x: (bin centers = median x per bin, means, eta^2 = between-bin variance /
    total variance of y)."""
    ok      = np.isfinite(y) & np.isfinite(x)
    y, x    = y[ok], x[ok]
    if len(y) < nbins * 20:
        return np.full(nbins, np.nan), np.full(nbins, np.nan), np.nan
    e       = np.quantile(x, np.linspace(0, 1, nbins + 1))
    b       = np.clip(np.searchsorted(e, x, side='right') - 1, 0, nbins - 1)
    c       = np.bincount(b, minlength=nbins)
    m       = np.bincount(b, weights=y, minlength=nbins) / np.maximum(c, 1)
    xc      = np.array([np.median(x[b == i]) if c[i] else np.nan for i in range(nbins)])
    eta2    = np.sum(c * (m - y.mean()) ** 2) / np.sum((y - y.mean()) ** 2)
    return xc, m, eta2


# ---------------------------------------------------------------------------------------------------------------
# Per-session statistics of one correlation field and area pair (06y, 07j)
# ---------------------------------------------------------------------------------------------------------------
DRF_EDGES   = np.arange(0, 60, 5)               # deg, 0-55 (as 06w)
DXY_EDGES   = np.arange(15, 615, 50)            # um
DN_EDGES    = np.arange(0, 4.25, 0.25)          # normalized distance
DRF_STRATA  = np.arange(0, 57.5, 2.5)           # fine strata for the partial correlations
DXY_STRATA  = np.arange(15, 640, 25)
DN_STRATA   = np.arange(0, 4.1, 0.1)
# partial correlations: name -> (predictor, strata); predictors are pair variables (see session_stats)
PARTIALS    = {'overlap | dRF': ('overlap', ['drf']), 'overlap | dXY': ('overlap', ['dxy']),
               'overlap | dRF, dXY': ('overlap', ['drf', 'dxy']),
               'dN | dRF': ('dN', ['drf']), 'dN | dXY': ('dN', ['dxy']), 'dN | dRF, dXY': ('dN', ['drf', 'dxy']),
               'dRF | dN': ('drf', ['dN']), 'dRF | dN, dXY': ('drf', ['dN', 'dxy']),
               'dRF | dXY': ('drf', ['dxy']), 'dXY | dRF': ('dxy', ['drf']), 'dXY | dN': ('dxy', ['dN']),
               'RF size | dRF, dXY': ('logsize', ['drf', 'dxy']), 'RF size | dRF': ('logsize', ['drf']),
               'RF r2 | dRF, dXY': ('r2pair', ['drf', 'dxy']), 'RF r2 | dRF': ('r2pair', ['drf']),
               'RF split | dRF, dXY': ('splitpair', ['drf', 'dxy']), 'RF split | dRF': ('splitpair', ['drf']),
               'size ratio | dRF, dXY': ('sizeratio', ['drf', 'dxy'])}
STRATA_EDGES = {'drf': DRF_STRATA, 'dxy': DXY_STRATA, 'dN': DN_STRATA}


def session_stats(ses, corr_field, areapair, neuron_ok, rf_type=None, size_correction=False, drf_max=55,
                  nquant=10):
    """Pair variables of one session and area pair (unordered pairs, both neurons neuron_ok, |ΔRF| < drf_max) and
    their relation to the correlation corr_field:
    partial: dict name -> (r, n, slope) of PARTIALS (within-stratum rank correlations, within_stratum_partial);
             dXY strata only for within-area pairs (NaN across areas)
    quant:   dict var -> (centers, means, eta2) quantile profiles (nquant bins) of the correlation vs drf, dN, overlap
    prof:    dict var -> (means, counts) on fixed bins (DRF_EDGES, DN_EDGES, DXY_EDGES)
    reliab:  fixed-bin profiles vs drf for pairs with both neurons' split-half RF distance below / above the session
             median (rf_split_<rf_type>): dict 'low' / 'high' -> (means, counts)
    pairs:   number of pairs."""
    rf_type = params['rf_type'] if rf_type is None else rf_type
    g       = pair_geometry(ses, rf_type, size_correction)
    cd      = ses.celldata
    m       = pair_mask(ses, areapair, neuron_ok) & (g['drf'] < drf_max) & np.isfinite(g['dN'])
    within  = areapair.split('-')[0] == areapair.split('-')[1]
    r       = np.asarray(getattr(ses, corr_field), dtype=float)
    m       = m & np.isfinite(r)
    r2      = cd['rf_r2_' + rf_type].to_numpy(float)
    split   = cd['rf_split_' + rf_type].to_numpy(float) if 'rf_split_' + rf_type in cd else np.full(len(cd), np.nan)
    sx, sy  = rf_params(ses, rf_type, size_correction)[2:]
    size    = np.sqrt(sx * sy)
    i, j    = np.where(m)
    v       = dict(y=r[i, j], drf=g['drf'][i, j], dN=g['dN'][i, j], overlap=g['overlap'][i, j],
                   logsize=np.log(g['spair'][i, j]), r2pair=np.sqrt(np.clip(r2[i] * r2[j], 0, None)),
                   splitpair=(split[i] + split[j]) / 2,
                   sizeratio=np.abs(np.log(size[i] / size[j])),
                   dxy=ses.distmat_xy[i, j] if within else np.full(len(i), np.nan))
    out     = dict(pairs=len(i), partial={}, quant={}, prof={}, reliab={})
    for name, (pred, strata) in PARTIALS.items():
        if 'dxy' in strata and not within:
            out['partial'][name] = (np.nan, 0, np.nan)
            continue
        lab     = stratum_index([v[s] for s in strata], [STRATA_EDGES[s] for s in strata])
        out['partial'][name] = within_stratum_partial(v['y'], v[pred], lab)
    for var in ['drf', 'dN', 'overlap']:
        out['quant'][var] = quantile_profile(v['y'], v[var], nquant)
    for var, edges in [('drf', DRF_EDGES), ('dN', DN_EDGES), ('dxy', DXY_EDGES)]:
        b       = np.digitize(v[var], edges) - 1
        ok      = (b >= 0) & (b < len(edges) - 1)
        c       = np.bincount(b[ok], minlength=len(edges) - 1).astype(float)
        s       = np.bincount(b[ok], weights=v['y'][ok], minlength=len(edges) - 1)
        with np.errstate(invalid='ignore', divide='ignore'):
            out['prof'][var] = (s / c, c)
    med     = np.nanmedian(split[np.unique(np.r_[i, j])]) if len(i) else np.nan
    for grp, sel in [('low', (split[i] < med) & (split[j] < med)), ('high', (split[i] >= med) & (split[j] >= med))]:
        b       = np.digitize(v['drf'][sel], DRF_EDGES) - 1
        ok      = (b >= 0) & (b < len(DRF_EDGES) - 1)
        c       = np.bincount(b[ok], minlength=len(DRF_EDGES) - 1).astype(float)
        s       = np.bincount(b[ok], weights=v['y'][sel][ok], minlength=len(DRF_EDGES) - 1)
        with np.errstate(invalid='ignore', divide='ignore'):
            out['reliab'][grp] = (s / c, c)
    return out
