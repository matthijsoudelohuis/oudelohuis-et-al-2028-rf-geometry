# -*- coding: utf-8 -*-
"""
Compares ways of estimating somatic RFs from sparse noise (RF protocol), to see which localizes the most RFs
reliably. Variants differ in
- the activity signal: suite2p F (current) vs deconvolved spks,
- the map: ON and OFF pooled as |stimulus| (current) vs separate ON and OFF maps; 'best' keeps, per neuron, the
  map (pooled, on, off) with the highest fit r2,
- the Gaussian fit: the current initialization ('orig', locate_rf.fit_2d_gaussian) vs a data-driven one with
  bounded sigma ('robust').
The current pipeline (locate_rf_session(method='2dgauss') on F, saved as RF_Fgauss.npy -> rf_*_F in celldata) is
recomputed as variant 'F_orig' and also read from disk as 'existing', as a check.

For every neuron, variant and map it stores the fit (az, el, sigma, r2) on all frames and on two halves of the
session (alternating chunks of frames), and the distance between the two half-session RF centers. Per plane it
stores a null distribution of r2: responses circularly shifted relative to the stimulus, the whole pipeline (incl.
choosing the best map) rerun on a subset of neurons. This allows comparing yields at a matched false-positive rate,
not at a fixed r2 (r2 of a 'best of three maps' is inflated, and r2 differs between 5 and 9 deg grids).

Needs the raw data (suite2p folders and RF behavior logs) and the preprocessing packages. No plotting: the
comparison is in 00f_ana_rf_methods.py. Output: 2_pipeline/00e_run_rf_methods/store/rfmethods_<session_id>.pkl
"""

#%% Imports
import os
import time
import numpy as np
import pandas as pd
from natsort import natsorted
from joblib import Parallel, delayed
from scipy.ndimage import gaussian_filter
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score

from rfgeometry.loaddata.get_data_folder import get_rawdata_drive
from rfgeometry.preprocessing.locate_rf import (proc_RF, fit_2d_gaussian, gaussian_2d,
                                                vec_azimuth, vec_elevation)
from rfgeometry.preprocessing.preprocesslib import align_timestamps
from rfgeometry.paths import pipeline_dir

resultdir = pipeline_dir('00e_run_rf_methods', 'store')

#%% Settings
# Sessions: two with 5 deg blocks (13 x 52 grid), one with 9 deg blocks (7 x 26 grid, from May 2024 on)
session_list    = [('LPE10885', '2023_10_19'),
                   ('LPE11086', '2024_01_10'),
                   ('LPE12223', '2024_06_10')]
rawdatadir      = None          # None: get_rawdata_drive per animal; or set e.g. 'L:\\RawData\\' (as in 00b)
overwrite       = False         # recompute sessions that already have a result file

# Variants. Response window: from t_resp_start to ISI + t_resp_stop_isi s after frame onset (the current
# pipeline uses 0 to ISI + 0.3 s), or to t_resp_stop s if given (spks: 0-0.8 s, from the evoked spks time course:
# V1 peaks at 0.15-0.35 s, PM at ~0.5 s, both mostly back to baseline by ~1 s). Baseline window (s) is subtracted when not None; rectify sets negative
# responses to 0 (current pipeline). Add variants here (e.g. other windows, or 'Fc' = F - 0.7 * Fneu).
variants = {
    'F_orig': dict(signal='F',    t_resp_start=0.0, t_resp_stop_isi=0.3, t_base=(-5, 0), rectify=True,
                   maps=['pooled'], fit='orig'),
    'F':      dict(signal='F',    t_resp_start=0.0, t_resp_stop_isi=0.3, t_base=(-5, 0), rectify=True,
                   maps=['pooled', 'on', 'off'], fit='robust'),
    'spks':   dict(signal='spks', t_resp_start=0.0, t_resp_stop=0.8,     t_base=None,    rectify=False,
                   maps=['pooled', 'on', 'off'], fit='robust'),
    # 'Fc':   dict(signal='Fc',   t_resp_start=0.0, t_resp_stop_isi=0.3, t_base=(-5, 0), rectify=True,
    #              maps=['pooled', 'on', 'off'], fit='robust'),
}

smooth_sigma    = 1             # Gaussian smoothing of the maps before the fit (blocks), as in locate_rf
do_splithalf    = True          # fit two halves of the session separately
chunk_frames    = 60            # halves = alternating chunks of this many stimulus frames (~30 s)
nshuf           = 10            # circular shifts for the r2 null, per plane
null_ncells     = 50            # neurons per plane and shift in the null (random subset)
min_shift       = 100           # minimal circular shift (stimulus frames)
n_jobs          = -2            # joblib workers for the Gaussian fits (1 = no parallelization)
rng             = np.random.default_rng(0)

#%% Functions
def load_signal(plane_folder, signal):
    """Activity of all ROIs in a plane, (n_rois, n_frames) as saved by suite2p."""
    if signal == 'Fc':
        F       = np.load(os.path.join(plane_folder, 'F.npy'))
        Fneu    = np.load(os.path.join(plane_folder, 'Fneu.npy'))
        return F - 0.7 * Fneu
    return np.load(os.path.join(plane_folder, '%s.npy' % signal))


def frame_responses(sig, ts, onsets, t_resp, t_base=None, rectify=False):
    """Mean activity per stimulus frame in a window after onset (minus a baseline window), (n_stim, N).

    Windows are open intervals (ts > onset + start and ts < onset + stop), as in locate_rf. Frames with an empty
    window get NaN (they are left out of the maps)."""
    cs = np.vstack([np.zeros((1, sig.shape[1])), np.cumsum(sig, axis=0, dtype=np.float64)])

    def winmean(start, stop):
        i0  = np.searchsorted(ts, onsets + start, side='right')
        i1  = np.searchsorted(ts, onsets + stop, side='left')
        n   = (i1 - i0).astype(float)
        with np.errstate(invalid='ignore', divide='ignore'):
            m = (cs[i1] - cs[i0]) / n[:, None]
        m[n <= 0] = np.nan
        return m

    resp = winmean(*t_resp)
    if t_base is not None:
        resp = resp - winmean(*t_base)
    if rectify:
        resp = np.where(resp < 0, 0, resp)      # keeps NaN
    return resp


def sta_maps(resp, stim, shape, frame_mask=None, sigma=1):
    """Response-weighted average of a stimulus indicator per block, smoothed: (nrows, ncols, N).

    Same as np.average(stim, weights=resp) in locate_rf (method '2dgauss')."""
    w = np.nan_to_num(resp, nan=0.0)
    if frame_mask is not None:
        w = w * frame_mask[:, None]
    with np.errstate(invalid='ignore', divide='ignore'):
        maps = (stim @ w) / w.sum(axis=0)
    maps = maps.reshape(shape[0], shape[1], -1)
    if sigma:
        maps = gaussian_filter(maps, sigma=(sigma, sigma, 0))
    return maps


def fit_orig(m):
    """The current fit (locate_rf.fit_2d_gaussian): x, y, sigma_x, sigma_y (blocks), r2."""
    try:
        popt, _, r2, _ = fit_2d_gaussian(m)
        return np.r_[popt[:4], r2]
    except Exception:
        return np.full(5, np.nan)


def fit_robust(m):
    """2D Gaussian fit with data-driven initialization and bounded sigma: x, y, sigma_x, sigma_y (blocks), r2."""
    if not np.all(np.isfinite(m)):
        return np.full(5, np.nan)
    ny, nx  = m.shape
    y, x    = np.mgrid[:ny, :nx]
    off0    = np.median(m)
    amp0    = max(m.max() - off0, 1e-6)
    iy, ix  = np.unravel_index(np.argmax(m), m.shape)
    s0      = np.sqrt(np.sum(m > off0 + amp0 / 2) / np.pi)     # radius of the area above half maximum
    lb      = [-0.5, -0.5, 0.5, 0.5, 0, 0]
    ub      = [nx - 0.5, ny - 0.5, nx / 4, ny / 2, 1, 1]
    p0      = np.clip([ix, iy, s0, s0, amp0, off0], np.array(lb) + 1e-6, np.array(ub) - 1e-6)
    try:
        popt, _ = curve_fit(gaussian_2d, (x.ravel(), y.ravel()), m.ravel(), p0=p0, bounds=(lb, ub), maxfev=2000)
        r2      = r2_score(m.ravel(), gaussian_2d((x.ravel(), y.ravel()), *popt))
        return np.r_[popt[:4], r2]
    except Exception:
        return np.full(5, np.nan)


def fit_maps(maps, fit):
    """Fit every neuron's map, (N, 5): x, y, sigma_x, sigma_y (blocks), r2."""
    fun = fit_orig if fit == 'orig' else fit_robust
    N   = maps.shape[2]
    if n_jobs == 1:
        out = [fun(maps[:, :, n]) for n in range(N)]
    else:
        out = Parallel(n_jobs=n_jobs, batch_size=16)(delayed(fun)(maps[:, :, n]) for n in range(N))
    return np.array(out).reshape(N, 5)


def to_degrees(fits, nrows, ncols, blockdeg):
    """Grid fit -> azimuth, elevation, sigma_x, sigma_y in deg, with the same conversion as locate_rf."""
    az  = fits[:, 0] / ncols * np.diff(vec_azimuth)[0] + vec_azimuth[0]
    el  = fits[:, 1] / nrows * np.diff(vec_elevation)[0] + vec_elevation[0]
    return az, el, fits[:, 2] * blockdeg, fits[:, 3] * blockdeg


def stim_indicators(grid_array):
    """Block x frame indicators for the pooled (|stim|), ON and OFF maps."""
    g = grid_array.reshape(-1, grid_array.shape[2]).astype(np.float32)
    return {'pooled': np.abs(g), 'on': (g == 1).astype(np.float32), 'off': (g == -1).astype(np.float32)}


#%% Run
for animal_id, sessiondate in session_list:
    session_id  = animal_id + '_' + sessiondate
    outfile     = os.path.join(resultdir, 'rfmethods_%s.pkl' % session_id)
    if os.path.exists(outfile) and not overwrite:
        print('%s: result exists, skipping' % session_id)
        continue

    rawdir          = rawdatadir if rawdatadir is not None else get_rawdata_drive([animal_id], protocols=['RF'])
    sesfolder       = os.path.join(rawdir, animal_id, sessiondate)
    suite2p_folder  = os.path.join(sesfolder, 'suite2p')
    rf_folder       = os.path.join(sesfolder, 'RF', 'Behavior')
    if not (os.path.exists(suite2p_folder) and os.path.exists(rf_folder)):
        print('%s: no suite2p or RF folder in %s, skipping' % (session_id, sesfolder))
        continue

    sessiondata = pd.DataFrame({'protocol': ['RF'], 'animal_id': [animal_id], 'sessiondate': [sessiondate],
                                'fs': [5.317], 'session_id': [session_id]})

    triggerfile     = [f for f in os.listdir(rf_folder) if 'triggerdata' in f][0]
    triggerdata     = pd.read_csv(os.path.join(rf_folder, triggerfile), skiprows=1).to_numpy()
    grid_array, RF_timestamps = proc_RF(rawdir, sessiondata)
    nrows, ncols, nstim = grid_array.shape
    blockdeg        = 5.16 if nrows == 13 else 10.38             # as in locate_rf
    isi             = np.diff(RF_timestamps).mean()
    stim            = stim_indicators(grid_array)
    halfmask        = ((np.arange(nstim) // chunk_frames) % 2 == 0).astype(float)
    print('\n%s: grid %d x %d, %d stimulus frames, ISI %.2f s' % (session_id, nrows, ncols, nstim, isi))

    plane_folders   = natsorted([f.path for f in os.scandir(suite2p_folder) if f.is_dir() and f.name[:5] == 'plane'])
    results, nulls  = [], []

    for iplane, plane_folder in enumerate(plane_folders):
        t0      = time.time()
        ops     = np.load(os.path.join(plane_folder, 'ops.npy'), allow_pickle=True).item()
        iscell  = np.load(os.path.join(plane_folder, 'iscell.npy'))
        ts_plane, frame_idx = align_timestamps(sessiondata, ops, triggerdata)
        ts_plane = np.squeeze(ts_plane)
        N       = iscell.shape[0]
        base    = pd.DataFrame({'session_id': session_id, 'plane': iplane, 'roi': np.arange(N),
                                'cell_id': ['%s_%d_%04d' % (session_id, iplane, k) for k in range(N)],
                                'iscell': iscell[:, 0].astype(int), 'blockdeg': blockdeg})

        # The current results on disk:
        existfile = os.path.join(plane_folder, 'RF_Fgauss.npy')
        if os.path.exists(existfile):
            ex = np.load(existfile)
            results.append(base.assign(variant='existing', map='pooled', rf_az=ex[:, 0], rf_el=ex[:, 1],
                                       rf_sx=ex[:, 2], rf_sy=ex[:, 3], rf_r2=ex[:, 4]))

        signals = {}
        for vname, v in variants.items():
            if v['signal'] not in signals:
                signals[v['signal']] = load_signal(plane_folder, v['signal'])[:, frame_idx == 1].T
            sig     = signals[v['signal']]
            t_stop  = v['t_resp_stop'] if 't_resp_stop' in v else isi + v['t_resp_stop_isi']
            resp    = frame_responses(sig, ts_plane, RF_timestamps, (v['t_resp_start'], t_stop),
                                      v['t_base'], v['rectify'])

            # Fits on all frames and on both halves, per map:
            fits = {}
            for mname in v['maps']:
                f = {'all': fit_maps(sta_maps(resp, stim[mname], (nrows, ncols), sigma=smooth_sigma), v['fit'])}
                if do_splithalf:
                    for h, mask in zip(['h1', 'h2'], [halfmask, 1 - halfmask]):
                        f[h] = fit_maps(sta_maps(resp, stim[mname], (nrows, ncols), mask, smooth_sigma), v['fit'])
                fits[mname] = f

            # Best map per neuron (highest r2 on all frames):
            if len(v['maps']) > 1:
                r2s     = np.stack([fits[m]['all'][:, 4] for m in v['maps']], axis=1)
                ibest   = np.argmax(np.nan_to_num(r2s, nan=-np.inf), axis=1)
                fits['best'] = {k: np.stack([fits[m][k][n] for n, m in enumerate(np.array(v['maps'])[ibest])])
                                for k in fits[v['maps'][0]]}
                bestmap = np.array(v['maps'])[ibest]
            else:
                bestmap = np.full(N, v['maps'][0])

            for mname, f in fits.items():
                az, el, sx, sy  = to_degrees(f['all'], nrows, ncols, blockdeg)
                df              = base.assign(variant=vname, map=mname, rf_az=az, rf_el=el, rf_sx=sx, rf_sy=sy,
                                              rf_r2=f['all'][:, 4], best_map=bestmap if mname == 'best' else mname)
                if do_splithalf:
                    az1, el1, _, _  = to_degrees(f['h1'], nrows, ncols, blockdeg)
                    az2, el2, _, _  = to_degrees(f['h2'], nrows, ncols, blockdeg)
                    df = df.assign(rf_r2_h1=f['h1'][:, 4], rf_r2_h2=f['h2'][:, 4],
                                   split_dist=np.sqrt((az1 - az2) ** 2 + (el1 - el2) ** 2))
                results.append(df)

            # Null: circularly shift the responses relative to the stimulus, rerun maps + fits (+ best map choice)
            # on a random subset of neurons:
            for s in range(nshuf):
                shift   = rng.integers(min_shift, nstim - min_shift)
                cells   = rng.choice(N, size=min(null_ncells, N), replace=False)
                rshuf   = np.roll(resp[:, cells], shift, axis=0)
                r2null  = {m: fit_maps(sta_maps(rshuf, stim[m], (nrows, ncols), sigma=smooth_sigma), v['fit'])[:, 4]
                           for m in v['maps']}
                if len(v['maps']) > 1:
                    r2null['best'] = np.nanmax(np.stack(list(r2null.values()), axis=1), axis=1)
                for m, r2 in r2null.items():
                    nulls.append(pd.DataFrame({'session_id': session_id, 'plane': iplane, 'variant': vname,
                                               'map': m, 'shuffle': s, 'roi': cells,
                                               'iscell': iscell[cells, 0].astype(int), 'rf_r2': r2}))
        print('plane %d / %d: %d ROIs, %.0f s' % (iplane + 1, len(plane_folders), N, time.time() - t0))

    settings = dict(variants=variants, smooth_sigma=smooth_sigma, chunk_frames=chunk_frames, nshuf=nshuf,
                    null_ncells=null_ncells, min_shift=min_shift, grid=(nrows, ncols), nstim=nstim, isi=isi,
                    blockdeg=blockdeg)
    pd.to_pickle({'results': pd.concat(results, ignore_index=True), 'null': pd.concat(nulls, ignore_index=True),
                  'settings': settings}, outfile)
    print('saved %s' % outfile)

# %%
