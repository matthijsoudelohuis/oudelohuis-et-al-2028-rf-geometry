# -*- coding: utf-8 -*-
"""
Pilot: RF v2 with tilted (rotated) 2D Gaussians instead of axis-aligned ones. Does the extra parameter (the angle of
the RF's long axis) degrade the stability of the RF estimate? Exploratory: nothing is written to the data folder or
used downstream; the RFs in celldata stay the v2 axis-aligned fits.
Same maps as v2 (rfgeometry.preprocessing.locate_rf_v2: rectified F response, response-weighted |stimulus| per block,
smoothed with 1 block), same data-driven start and bounds (fit_rf_robust), plus the angle theta in (-90, 90] deg
(3 starts: 0, +45, -45 deg; best least squares kept). Both models are refit here on the same maps, on all frames and
on two halves of the session (alternating chunks of 60 stimulus frames), with a shuffle null per model (responses
circularly shifted relative to the stimulus) for the significance threshold at alpha = 0.01, as in v2.
Fit in block units; the covariance is converted to degrees with the block width and height (they differ on the
9 deg grid) and the angle and major / minor sigma are taken from its eigendecomposition (deg).
Stability measures per neuron (iscell ROIs): split-half center distance (deg), split-half log ratio of RF area,
center shift between the models, and for the tilted model the split-half difference of the long-axis angle (axial,
0-90 deg) for elongated RFs (aspect ratio > 1.5).
Sessions as 00e: two with 5 deg blocks (13 x 52), one with 9 deg blocks (7 x 26). Needs the raw data (suite2p folders
and RF logs) and molanalysis on the path (locate_rf imports run_suite2p).
"""

#%% Imports
import os
import sys
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from natsort import natsorted
from joblib import Parallel, delayed
from scipy.optimize import curve_fit
from scipy import stats

sys.path.append('E:/Python/molanalysis')      # run_suite2p, labeling (preprocessing packages; as for 00e)
from rfgeometry.loaddata.get_data_folder import get_rawdata_drive, get_data_folder
from rfgeometry.preprocessing.locate_rf import proc_RF, gaussian_2d
from rfgeometry.preprocessing.locate_rf_v2 import (frame_responses, rf_maps, fit_rf_robust, grid_to_screen,
                                                   T_RESP_START, T_RESP_STOP_ISI, vec_azimuth, vec_elevation)
from rfgeometry.preprocessing.preprocesslib import align_timestamps
from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.paths import pipeline_dir

savedir     = pipeline_dir('00h_rf_tilted_pilot', 'out')
resultdir   = pipeline_dir('00h_rf_tilted_pilot', 'store')

session_list = [('LPE10885', '2023_10_19'), ('LPE11086', '2024_01_10'), ('LPE12223', '2024_06_10')]
CHUNK_FRAMES = 60
NSHUF       = 5             # circular shifts per plane for the null (v2: 10)
NULL_NCELLS = 50
MIN_SHIFT   = 100
ALPHA       = 0.01
ELONG_THR   = 1.5           # aspect ratio (major / minor sigma) above which the angle is meaningful
N_JOBS      = -2
rng         = np.random.default_rng(0)


#%% Tilted 2D Gaussian
def gaussian_2d_tilted(xy, x0, y0, sx, sy, theta, amplitude, offset):
    x, y    = xy
    c, s    = np.cos(theta), np.sin(theta)
    a       = c ** 2 / (2 * sx ** 2) + s ** 2 / (2 * sy ** 2)
    b       = -np.sin(2 * theta) / (4 * sx ** 2) + np.sin(2 * theta) / (4 * sy ** 2)
    cc      = s ** 2 / (2 * sx ** 2) + c ** 2 / (2 * sy ** 2)
    dx, dy  = x - x0, y - y0
    return offset + amplitude * np.exp(-(a * dx ** 2 + 2 * b * dx * dy + cc * dy ** 2))


def fit_rf_tilted(m):
    """As fit_rf_robust, with the angle theta (rad) of the sx axis: x, y, sx, sy, theta, r2 (blocks)."""
    if not np.all(np.isfinite(m)):
        return np.full(6, np.nan)
    ny, nx  = m.shape
    y, x    = np.mgrid[:ny, :nx]
    xy      = (x.ravel(), y.ravel())
    z       = m.ravel()
    off0    = np.median(m)
    amp0    = max(m.max() - off0, 1e-6)
    iy, ix  = np.unravel_index(np.argmax(m), m.shape)
    s0      = np.sqrt(np.sum(m > off0 + amp0 / 2) / np.pi)
    smax    = min(nx / 4, ny / 2)       # both axes can point anywhere: the smaller bound of v2 for both
    lb      = [-0.5, -0.5, 0.5, 0.5, -np.pi / 2, 0, 0]
    ub      = [nx - 0.5, ny - 0.5, smax, smax, np.pi / 2, 1, 1]
    best, bestsse = None, np.inf
    for th0 in [0, np.pi / 4, -np.pi / 4]:
        p0  = np.clip([ix, iy, s0, s0, th0, amp0, off0], np.array(lb) + 1e-6, np.array(ub) - 1e-6)
        try:
            popt, _ = curve_fit(gaussian_2d_tilted, xy, z, p0=p0, bounds=(lb, ub), maxfev=2000)
        except Exception:
            continue
        sse = np.sum((z - gaussian_2d_tilted(xy, *popt)) ** 2)
        if sse < bestsse:
            best, bestsse = popt, sse
    if best is None:
        return np.full(6, np.nan)
    r2      = 1 - bestsse / np.sum((z - z.mean()) ** 2)
    return np.r_[best[:5], r2]


def fit_maps_both(maps):
    """Axis-aligned (v2) and tilted fits of every map: (N, 5), (N, 6)."""
    N   = maps.shape[2]
    a   = Parallel(n_jobs=N_JOBS, batch_size=16)(delayed(fit_rf_robust)(maps[:, :, n]) for n in range(N))
    t   = Parallel(n_jobs=N_JOBS, batch_size=16)(delayed(fit_rf_tilted)(maps[:, :, n]) for n in range(N))
    return np.array(a).reshape(N, 5), np.array(t).reshape(N, 6)


def tilted_to_deg(f, nrows, ncols):
    """Tilted fits (blocks) -> az, el, major sigma, minor sigma (deg), angle of the major axis (deg, -90..90,
    0 = horizontal, counter-clockwise; elevation up), r2."""
    wdeg    = np.diff(vec_azimuth)[0] / ncols
    hdeg    = np.diff(vec_elevation)[0] / nrows
    az      = vec_azimuth[0] + (f[:, 0] + 0.5) * wdeg
    el      = vec_elevation[0] + (f[:, 1] + 0.5) * hdeg
    out     = np.full((len(f), 6), np.nan)
    out[:, 0], out[:, 1], out[:, 5] = az, el, f[:, 5]
    D       = np.diag([wdeg, hdeg])
    for i, p in enumerate(f):
        if not np.all(np.isfinite(p[:5])):
            continue
        c, s    = np.cos(p[4]), np.sin(p[4])
        R       = np.array([[c, -s], [s, c]])
        S       = D @ R @ np.diag([p[2] ** 2, p[3] ** 2]) @ R.T @ D
        w, v    = np.linalg.eigh(S)
        out[i, 2], out[i, 3] = np.sqrt(w[1]), np.sqrt(w[0])
        out[i, 4] = np.rad2deg(np.arctan2(v[1, 1], v[0, 1]))
    out[:, 4] = (out[:, 4] + 90) % 180 - 90
    return out


#%% Fit both models per session and plane (all frames, two halves) and their nulls
for animal_id, sessiondate in session_list:
    session_id  = animal_id + '_' + sessiondate
    fname       = os.path.join(resultdir, 'tilted_%s.pkl' % session_id)
    if os.path.exists(fname):
        print('%s: exists' % session_id)
        continue
    rawdatadir  = get_rawdata_drive(animal_id, 'RF')
    sesfolder   = os.path.join(rawdatadir, animal_id, sessiondate)
    rf_folder   = os.path.join(sesfolder, 'RF', 'Behavior')
    sessiondata = pd.DataFrame({'protocol': ['RF'], 'animal_id': [animal_id], 'sessiondate': [sessiondate],
                                'fs': [5.317], 'session_id': [session_id]})
    triggerfile = [f for f in os.listdir(rf_folder) if 'triggerdata' in f][0]
    triggerdata = pd.read_csv(os.path.join(rf_folder, triggerfile), skiprows=1).to_numpy()
    grid_array, RF_timestamps = proc_RF(rawdatadir, sessiondata)
    nrows, ncols, nstim = grid_array.shape
    t_resp      = (T_RESP_START, np.diff(RF_timestamps).mean() + T_RESP_STOP_ISI)
    stim        = np.abs(grid_array.reshape(-1, nstim)).astype(np.float32)
    halfmask    = ((np.arange(nstim) // CHUNK_FRAMES) % 2 == 0).astype(float)
    cd          = pd.read_csv(os.path.join(get_data_folder(), 'GR', animal_id, sessiondate, 'celldata.csv'),
                              usecols=['plane_idx', 'roi_name'])
    plane_area  = cd.groupby('plane_idx').roi_name.first().to_dict()
    planes      = natsorted([f.path for f in os.scandir(os.path.join(sesfolder, 'suite2p'))
                             if f.is_dir() and f.name[:5] == 'plane'])
    res         = dict(grid=(nrows, ncols), planes=[], null_a=[], null_t=[])
    for iplane, plane_folder in enumerate(planes):
        ops     = np.load(os.path.join(plane_folder, 'ops.npy'), allow_pickle=True).item()
        iscell  = np.load(os.path.join(plane_folder, 'iscell.npy'))[:, 0] == 1
        ts, frame_idx = align_timestamps(sessiondata, ops, triggerdata)
        sig     = np.load(os.path.join(plane_folder, 'F.npy'))[iscell][:, frame_idx == 1].T
        resp    = frame_responses(sig, np.squeeze(ts), RF_timestamps, t_resp)
        out     = {}
        for part, mask in [('all', None), ('h1', halfmask), ('h2', 1 - halfmask)]:
            fa, ft  = fit_maps_both(rf_maps(resp, stim, (nrows, ncols), mask))
            az, el, sx, sy = grid_to_screen(fa, nrows, ncols)
            out[part] = dict(a=np.c_[az, el, sx, sy, fa[:, 4]], t=tilted_to_deg(ft, nrows, ncols))
        for _ in range(NSHUF):
            cells   = rng.choice(resp.shape[1], size=min(NULL_NCELLS, resp.shape[1]), replace=False)
            rshuf   = np.roll(resp[:, cells], rng.integers(MIN_SHIFT, nstim - MIN_SHIFT), axis=0)
            fa, ft  = fit_maps_both(rf_maps(rshuf, stim, (nrows, ncols)))
            res['null_a'].append(fa[:, 4])
            res['null_t'].append(ft[:, 5])
        res['planes'].append(dict(plane=iplane, area=plane_area.get(iplane, '?'), fits=out))
        print('%s plane %d (%s): %d cells' % (session_id, iplane, plane_area.get(iplane, '?'), resp.shape[1]))
    with open(fname, 'wb') as fh:
        pickle.dump(res, fh)


#%% Per-neuron stability table
rows = []
for animal_id, sessiondate in session_list:
    session_id  = animal_id + '_' + sessiondate
    with open(os.path.join(resultdir, 'tilted_%s.pkl' % session_id), 'rb') as fh:
        res = pickle.load(fh)
    thr_a   = np.nanquantile(np.concatenate(res['null_a']), 1 - ALPHA)
    thr_t   = np.nanquantile(np.concatenate(res['null_t']), 1 - ALPHA)
    grid    = '%dx%d' % res['grid']
    for pl in res['planes']:
        f   = pl['fits']
        A, T = f['all']['a'], f['all']['t']
        Ah1, Ah2, Th1, Th2 = f['h1']['a'], f['h2']['a'], f['h1']['t'], f['h2']['t']
        dth = np.abs(Th1[:, 4] - Th2[:, 4])
        dth = np.minimum(dth, 180 - dth)                     # axial difference, 0-90
        rows.append(pd.DataFrame(dict(
            session_id=session_id, grid=grid, area=pl['area'], thr_a=thr_a, thr_t=thr_t,
            r2_a=A[:, 4], r2_t=T[:, 5], sig_a=A[:, 4] > thr_a, sig_t=T[:, 5] > thr_t,
            split_a=np.hypot(Ah1[:, 0] - Ah2[:, 0], Ah1[:, 1] - Ah2[:, 1]),
            split_t=np.hypot(Th1[:, 0] - Th2[:, 0], Th1[:, 1] - Th2[:, 1]),
            logarea_a=np.abs(np.log(Ah1[:, 2] * Ah1[:, 3]) - np.log(Ah2[:, 2] * Ah2[:, 3])),
            logarea_t=np.abs(np.log(Th1[:, 2] * Th1[:, 3]) - np.log(Th2[:, 2] * Th2[:, 3])),
            shift_at=np.hypot(A[:, 0] - T[:, 0], A[:, 1] - T[:, 1]),
            aspect_t=T[:, 2] / T[:, 3], angle_t=T[:, 4], dangle_split=dth,
            aspect_t_h=np.minimum(Th1[:, 2] / Th1[:, 3], Th2[:, 2] / Th2[:, 3]),
            sx_a=A[:, 2], sy_a=A[:, 3], smaj_t=T[:, 2], smin_t=T[:, 3])))
df          = pd.concat(rows, ignore_index=True)
df.to_csv(os.path.join(resultdir, 'tilted_pilot_neurons.csv'), index=False)


#%% Summary per session x area: yield, r2 gain, split-half stability (neurons significant under both models)
summ = []
for (ses, grid, area), d in df.groupby(['session_id', 'grid', 'area']):
    both    = d[d.sig_a & d.sig_t]
    el      = both[both.aspect_t_h > ELONG_THR]
    w       = stats.wilcoxon(both.split_t, both.split_a) if len(both) > 10 else None
    summ.append(dict(session_id=ses, grid=grid, area=area, n=len(d), thr_a=d.thr_a.iloc[0], thr_t=d.thr_t.iloc[0],
                     frac_sig_a=d.sig_a.mean(), frac_sig_t=d.sig_t.mean(), n_both=len(both),
                     r2_gain_median=np.nanmedian(both.r2_t - both.r2_a),
                     split_a_median=np.nanmedian(both.split_a), split_t_median=np.nanmedian(both.split_t),
                     split_t_minus_a_median=np.nanmedian(both.split_t - both.split_a),
                     p_split=w.pvalue if w is not None else np.nan,
                     logarea_a_median=np.nanmedian(both.logarea_a), logarea_t_median=np.nanmedian(both.logarea_t),
                     shift_at_median=np.nanmedian(both.shift_at),
                     frac_elongated=np.mean(both.aspect_t > ELONG_THR),
                     n_elong_both_halves=len(el), dangle_split_median=np.nanmedian(el.dangle_split),
                     frac_dangle_lt_22=np.mean(el.dangle_split < 22.5) if len(el) else np.nan))
summ        = pd.DataFrame(summ)
summ.to_csv(os.path.join(savedir, 'Tilted_pilot_summary.csv'), index=False)
pd.set_option('display.width', 250)
print(summ.round(3).to_string(index=False))


#%% Figure: per area (pooled sessions), significant under both models
fig, axes   = plt.subplots(2, 4, figsize=panel_figsize(4, 2))
for ia, area in enumerate(['V1', 'PM']):
    d       = df[(df.area == area) & df.sig_a & df.sig_t]
    el      = d[d.aspect_t_h > ELONG_THR]
    ax      = axes[ia, 0]
    lim     = np.nanpercentile(np.r_[d.split_a, d.split_t], 95)
    ax.scatter(d.split_a, d.split_t, s=1, alpha=0.3, color='k', linewidths=0)
    ax.plot([0, lim], [0, lim], color='grey', linestyle=':')
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel('Split-half distance, axis-aligned (deg)')
    ax.set_ylabel('Split-half distance, tilted (deg)')
    ax.set_title('%s (n=%d)' % (area, len(d)))
    ax      = axes[ia, 1]
    ax.hist(d.r2_t - d.r2_a, bins=np.linspace(0, 0.1, 41), color='grey')
    ax.set_xlabel('r2 tilted - axis-aligned')
    ax.set_ylabel('Neurons')
    ax      = axes[ia, 2]
    ax.hist(d.aspect_t, bins=np.linspace(1, 4, 31), color='grey')
    ax.axvline(ELONG_THR, color='k', linestyle=':')
    ax.set_xlabel('Aspect ratio (major / minor sigma)')
    ax      = axes[ia, 3]
    ax.hist(el.dangle_split, bins=np.linspace(0, 90, 19), color='grey')
    ax.set_xlabel('Split-half angle difference (deg)')
    ax.set_title('aspect > %g in both halves (n=%d)' % (ELONG_THR, len(el)))
    ax.axhline(len(el) / 18, color='k', linestyle=':')      # uniform = no reliable angle
fig.suptitle('Tilted vs axis-aligned RF fits (v2 maps), neurons significant under both, 3 sessions')
fig.tight_layout()
my_savefig(fig, savedir, 'Tilted_pilot_stability')

# %%
