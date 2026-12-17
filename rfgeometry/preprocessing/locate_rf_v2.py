# -*- coding: utf-8 -*-
"""
Receptive fields from sparse noise (RF protocol), version 2. Same response measure and map as
locate_rf.locate_rf_session(method='2dgauss') (the 'F_pooled' variant of 00e/00f), with these changes:

1. Gaussian fit with a data-driven initialization and bounded sigma (fit_rf_robust), instead of
   locate_rf.fit_2d_gaussian (start offset 1, amplitude 0.25, sigma 1 block, sigma unbounded), which is unstable:
   refitting the same maps moved the centers by a median of 11 deg (00f).
2. Grid -> screen conversion at the block centers: az = (x + 0.5) / ncols * 270 - 135 (and the same for elevation).
   locate_rf used x / ncols * 270 - 135, which puts the center of block 0 on the screen edge: all RFs shifted by
   half a block towards left and down (-2.6 deg on the 5 deg grid, -5.2 / -4.8 deg on the 9 deg grid).
   RF sizes are converted per axis with the block width and height (locate_rf used the width for both; they differ
   on the 7 x 26 grid: 10.38 vs 9.56 deg).
3. Significance from a shuffle null instead of a fixed r2: responses circularly shifted relative to the stimulus,
   the whole map + fit rerun for a random subset of neurons per plane; rf_r2thr_<signal> is the (1 - alpha)
   quantile of the null r2 over all planes of the session, rf_sig_<signal> = rf_r2 > rf_r2thr. The r2 of a chance
   map differs strongly between grids (null 99th percentile ~0.2 for 5 deg, ~0.5 for 9 deg blocks).
4. Split-half reliability: the map is also fit on two halves of the session (alternating chunks of chunk_frames
   stimulus frames); rf_split_<signal> = distance (deg) between the two half-session RF centers.
5. Fsmooth (update_celldata_rf_v2): as locate_rf.preprocess_smoothRF (median of the Fneu RFs of nearby neurons,
   replaced by the soma F RF where that one is good and not an outlier), but with significance (rf_sig_*) instead
   of r2 > 0.2, neighbors within radius_um um in the same area (iscell ROIs of celldata; v1: all ROIs within 50 px).

Two steps, per session:
- locate_rf_session_v2(rawdatadir, animal_id, sessiondate): needs the raw data (suite2p folders, RF behavior logs)
  and the preprocessing env (molanalysis on the path, as for locate_rf). Saves per plane folder
  RF_<signal>_v2.npy, (nROIs, len(RF_V2_COLUMNS)), all suite2p ROIs in suite2p order.
- update_celldata_rf_v2(rawdatadir, animal_id, sessiondate): writes the v2 RFs into celldata.csv of every protocol
  of this session in the data folder (matched on cell_id), with Fsmooth. The previous rf_* columns are kept once
  as rf_*_v1 (e.g. rf_az_F_v1), so v1 and v2 can be compared (plot_rf_plane(celldata, rf_type='F_v1')).
  Rerunning 00a_preprocess_main rebuilds celldata from RF_Fgauss.npy (v1): run this step again afterwards.

celldata columns per signal (F, Fneu): rf_az_, rf_el_, rf_sx_, rf_sy_ (deg), rf_r2_, rf_r2thr_, rf_sig_ (bool),
rf_split_ (deg); for Fsmooth: rf_az_, rf_el_, rf_sx_, rf_sy_, rf_r2_ (1 where interpolated), rf_sig_, and
rf_outlier_F (soma RF far from the local neuropil RF: > outlier_thr deg).
"""

import os
import time
import numpy as np
import pandas as pd
from natsort import natsorted
from joblib import Parallel, delayed
from scipy.ndimage import gaussian_filter
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score

from rfgeometry.loaddata.get_data_folder import get_data_folder
from rfgeometry.preprocessing.locate_rf import proc_RF, gaussian_2d, vec_azimuth, vec_elevation
from rfgeometry.preprocessing.preprocesslib import align_timestamps

RF_V2_COLUMNS   = ['az', 'el', 'sx', 'sy', 'r2', 'r2thr', 'sig', 'split',
                   'az_h1', 'el_h1', 'r2_h1', 'az_h2', 'el_h2', 'r2_h2']
CELLDATA_VARS   = ['az', 'el', 'sx', 'sy', 'r2', 'r2thr', 'sig', 'split']

# Response measure, as locate_rf (2dgauss): mean F from stimulus onset to ISI + 0.3 s, minus the mean over the
# 5 s before onset, negative responses set to 0; map = response-weighted average of |stimulus| per block,
# Gaussian smoothed with sigma 1 block.
T_RESP_START    = 0.0
T_RESP_STOP_ISI = 0.3           # response window ends at ISI + this (s)
T_BASE          = (-5.0, 0.0)
SMOOTH_SIGMA    = 1


#%% Building blocks
def load_signal(plane_folder, signal):
    """suite2p activity (nROIs, nframes)."""
    if signal not in ['F', 'Fneu']:
        raise ValueError('signal must be F or Fneu, not %s' % signal)
    return np.load(os.path.join(plane_folder, '%s.npy' % signal), allow_pickle=True)


def frame_responses(sig, ts, onsets, t_resp, t_base=T_BASE, rectify=True):
    """Mean activity per stimulus frame in a window after onset, minus a baseline window: (n_stim, N).

    sig is (nframes, N) on timestamps ts. Open intervals (ts > onset + start and ts < onset + stop), as locate_rf.
    Frames with an empty window get NaN and are left out of the maps."""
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


def rf_maps(resp, stim, shape, frame_mask=None, sigma=SMOOTH_SIGMA):
    """Response-weighted average of |stimulus| per block, smoothed: (nrows, ncols, N).

    stim is (nblocks, n_stim) with |grid_array| (1 = black or white block, 0 = gray); same as
    np.average(np.abs(grid_array), weights=resp) in locate_rf. frame_mask (n_stim,) selects frames (split halves)."""
    w = np.nan_to_num(resp, nan=0.0)
    if frame_mask is not None:
        w = w * frame_mask[:, None]
    with np.errstate(invalid='ignore', divide='ignore'):
        maps = (stim @ w) / w.sum(axis=0)
    maps = maps.reshape(shape[0], shape[1], -1)
    if sigma:
        maps = gaussian_filter(maps, sigma=(sigma, sigma, 0))
    return maps


def fit_rf_robust(m):
    """2D Gaussian fit of one map with a data-driven start and bounded parameters.

    Start: center at the maximum, sigma = radius of the area above half maximum, offset = median of the map,
    amplitude = max - median. Bounds: center within the grid, sigma 0.5 block to ncols/4 (x) and nrows/2 (y),
    amplitude and offset 0-1 (the map is a fraction of frames with a non-gray block).
    Returns x, y, sigma_x, sigma_y (blocks, row/column index units), r2; NaN if the fit fails."""
    if not np.all(np.isfinite(m)):
        return np.full(5, np.nan)
    ny, nx  = m.shape
    y, x    = np.mgrid[:ny, :nx]
    off0    = np.median(m)
    amp0    = max(m.max() - off0, 1e-6)
    iy, ix  = np.unravel_index(np.argmax(m), m.shape)
    s0      = np.sqrt(np.sum(m > off0 + amp0 / 2) / np.pi)
    lb      = [-0.5, -0.5, 0.5, 0.5, 0, 0]
    ub      = [nx - 0.5, ny - 0.5, nx / 4, ny / 2, 1, 1]
    p0      = np.clip([ix, iy, s0, s0, amp0, off0], np.array(lb) + 1e-6, np.array(ub) - 1e-6)
    try:
        popt, _ = curve_fit(gaussian_2d, (x.ravel(), y.ravel()), m.ravel(), p0=p0, bounds=(lb, ub), maxfev=2000)
        r2      = r2_score(m.ravel(), gaussian_2d((x.ravel(), y.ravel()), *popt))
        return np.r_[popt[:4], r2]
    except Exception:
        return np.full(5, np.nan)


def fit_maps(maps, n_jobs=-2):
    """Fit every neuron's map: (N, 5) x, y, sigma_x, sigma_y (blocks), r2."""
    N = maps.shape[2]
    if n_jobs == 1:
        out = [fit_rf_robust(maps[:, :, n]) for n in range(N)]
    else:
        out = Parallel(n_jobs=n_jobs, batch_size=16)(delayed(fit_rf_robust)(maps[:, :, n]) for n in range(N))
    return np.array(out).reshape(N, 5)


def grid_to_screen(fits, nrows, ncols):
    """Grid fit (x = column, y = row, in block units; row 0 = bottom) -> az, el, sigma_x, sigma_y in deg.

    Block k spans [k, k + 1] block widths from the screen edge, so its center is at k + 0.5."""
    wdeg    = np.diff(vec_azimuth)[0] / ncols           # block width (deg)
    hdeg    = np.diff(vec_elevation)[0] / nrows         # block height (deg)
    az      = vec_azimuth[0] + (fits[:, 0] + 0.5) * wdeg
    el      = vec_elevation[0] + (fits[:, 1] + 0.5) * hdeg
    return az, el, fits[:, 2] * wdeg, fits[:, 3] * hdeg


#%% Step 1: fit per plane, from the raw data
def locate_rf_session_v2(rawdatadir, animal_id, sessiondate, signals=['F', 'Fneu'], alpha=0.01,
                         chunk_frames=60, nshuf=10, null_ncells=50, min_shift=100, n_jobs=-2, seed=0,
                         overwrite=True):
    """Fit RFs (v2) for all planes and signals of a session; saves RF_<signal>_v2.npy per plane folder.

    alpha:          false-positive rate for the significance threshold (null quantile 1 - alpha)
    chunk_frames:   split halves = alternating chunks of this many stimulus frames (60 = ~30 s)
    nshuf, null_ncells, min_shift: per plane and signal, nshuf circular shifts (>= min_shift stimulus frames) of the
                    responses of null_ncells random iscell ROIs; the threshold pools all planes of the session.
    Returns the session thresholds {signal: r2thr}, or None if the session has no suite2p or RF data."""
    if isinstance(signals, str):
        signals = [signals]

    session_id      = animal_id + '_' + sessiondate
    sesfolder       = os.path.join(rawdatadir, animal_id, sessiondate)
    suite2p_folder  = os.path.join(sesfolder, 'suite2p')
    rf_folder       = os.path.join(sesfolder, 'RF', 'Behavior')
    if not (os.path.exists(suite2p_folder) and os.path.exists(rf_folder)):
        print('%s: no suite2p or RF folder in %s, skipping' % (session_id, sesfolder))
        return None

    plane_folders   = natsorted([f.path for f in os.scandir(suite2p_folder) if f.is_dir() and f.name[:5] == 'plane'])
    if not overwrite and all(os.path.exists(os.path.join(p, 'RF_%s_v2.npy' % s))
                             for p in plane_folders for s in signals):
        print('%s: RF v2 exists, skipping' % session_id)
        return None

    sessiondata     = pd.DataFrame({'protocol': ['RF'], 'animal_id': [animal_id], 'sessiondate': [sessiondate],
                                    'fs': [5.317], 'session_id': [session_id]})
    triggerfile     = [f for f in os.listdir(rf_folder) if 'triggerdata' in f][0]
    triggerdata     = pd.read_csv(os.path.join(rf_folder, triggerfile), skiprows=1).to_numpy()
    grid_array, RF_timestamps = proc_RF(rawdatadir, sessiondata)
    nrows, ncols, nstim = grid_array.shape
    isi             = np.diff(RF_timestamps).mean()
    t_resp          = (T_RESP_START, isi + T_RESP_STOP_ISI)
    stim            = np.abs(grid_array.reshape(-1, nstim)).astype(np.float32)
    halfmask        = ((np.arange(nstim) // chunk_frames) % 2 == 0).astype(float)
    rng             = np.random.default_rng(seed)
    print('\n%s: grid %d x %d, %d stimulus frames, ISI %.2f s, response window %.2f-%.2f s'
          % (session_id, nrows, ncols, nstim, isi, *t_resp))

    fits    = {s: [] for s in signals}      # per signal, per plane: (N, len(RF_V2_COLUMNS))
    nulls   = {s: [] for s in signals}      # per signal: null r2 of iscell ROIs, all planes
    t0      = time.time()
    for iplane, plane_folder in enumerate(plane_folders):
        ops     = np.load(os.path.join(plane_folder, 'ops.npy'), allow_pickle=True).item()
        iscell  = np.load(os.path.join(plane_folder, 'iscell.npy'))[:, 0] == 1
        ts_plane, frame_idx = align_timestamps(sessiondata, ops, triggerdata)
        ts_plane = np.squeeze(ts_plane)

        for signal in signals:
            sig     = load_signal(plane_folder, signal)[:, frame_idx == 1].T
            resp    = frame_responses(sig, ts_plane, RF_timestamps, t_resp)
            N       = resp.shape[1]

            f_all   = fit_maps(rf_maps(resp, stim, (nrows, ncols)), n_jobs)
            f_h1    = fit_maps(rf_maps(resp, stim, (nrows, ncols), halfmask), n_jobs)
            f_h2    = fit_maps(rf_maps(resp, stim, (nrows, ncols), 1 - halfmask), n_jobs)
            az, el, sx, sy  = grid_to_screen(f_all, nrows, ncols)
            az1, el1, _, _  = grid_to_screen(f_h1, nrows, ncols)
            az2, el2, _, _  = grid_to_screen(f_h2, nrows, ncols)
            out     = np.full((N, len(RF_V2_COLUMNS)), np.nan)
            out[:, :5]      = np.c_[az, el, sx, sy, f_all[:, 4]]
            out[:, 7]       = np.hypot(az1 - az2, el1 - el2)
            out[:, 8:]      = np.c_[az1, el1, f_h1[:, 4], az2, el2, f_h2[:, 4]]
            fits[signal].append(out)

            # Null: shift the responses relative to the stimulus, rerun map + fit:
            pool    = np.where(iscell)[0]
            for _ in range(nshuf):
                if len(pool) == 0:
                    break
                shift   = rng.integers(min_shift, nstim - min_shift)
                cells   = rng.choice(pool, size=min(null_ncells, len(pool)), replace=False)
                rshuf   = np.roll(resp[:, cells], shift, axis=0)
                nulls[signal].append(fit_maps(rf_maps(rshuf, stim, (nrows, ncols)), n_jobs)[:, 4])

        print('plane %d / %d: %d ROIs, %.0f s elapsed' % (iplane + 1, len(plane_folders), N, time.time() - t0))

    thr = {}
    for signal in signals:
        null        = np.concatenate(nulls[signal])
        thr[signal] = np.nanquantile(null, 1 - alpha)
        for iplane, plane_folder in enumerate(plane_folders):
            out         = fits[signal][iplane]
            out[:, 5]   = thr[signal]
            out[:, 6]   = out[:, 4] > thr[signal]          # NaN r2 -> False
            np.save(os.path.join(plane_folder, 'RF_%s_v2.npy' % signal), out)
        print('%s %s: r2 threshold %.3f (null %d fits, p < %.2f), %.1f%% of iscell ROIs significant'
              % (session_id, signal, thr[signal], len(null), alpha,
                 100 * np.mean(np.concatenate([fits[signal][i][:, 6] for i in range(len(plane_folders))]))))
    np.save(os.path.join(suite2p_folder, 'RF_v2_null.npy'),
            {'thr': thr, 'null': {s: np.concatenate(nulls[s]) for s in signals}, 'alpha': alpha,
             'chunk_frames': chunk_frames, 'nshuf': nshuf, 'null_ncells': null_ncells, 'grid': (nrows, ncols),
             't_resp': t_resp, 't_base': T_BASE}, allow_pickle=True)
    return thr


#%% Step 2: into celldata of all protocols, with Fsmooth
def load_rf_v2(rawdatadir, animal_id, sessiondate, signals=['F', 'Fneu']):
    """v2 RF fits of all suite2p ROIs of a session as a DataFrame with cell_id and rf_<var>_<signal> columns."""
    session_id      = animal_id + '_' + sessiondate
    suite2p_folder  = os.path.join(rawdatadir, animal_id, sessiondate, 'suite2p')
    plane_folders   = natsorted([f.path for f in os.scandir(suite2p_folder) if f.is_dir() and f.name[:5] == 'plane'])
    dfs = []
    for iplane, plane_folder in enumerate(plane_folders):
        df = None
        for signal in signals:
            out = np.load(os.path.join(plane_folder, 'RF_%s_v2.npy' % signal))
            if df is None:
                df = pd.DataFrame({'cell_id': ['%s_%d_%04d' % (session_id, iplane, k) for k in range(len(out))]})
            for icol, var in enumerate(RF_V2_COLUMNS):
                if var in CELLDATA_VARS:
                    df['rf_%s_%s' % (var, signal)] = out[:, icol]
            df['rf_sig_%s' % signal] = df['rf_sig_%s' % signal].astype(bool)
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def smooth_rf_v2(celldata, radius_um=50, mincells=5, outlier_thr={'V1': 20, 'PM': 40}):
    """Fsmooth: for every neuron the median RF of the significant Fneu RFs of other neurons in the same area within
    radius_um (xy, all planes), if there are more than mincells; replaced by the neuron's own F RF where that is
    significant and within outlier_thr deg (per area) of the local neuropil RF. Adds rf_*_Fsmooth and rf_outlier_F
    (True also where there is no local neuropil RF to compare with; as v1, such F RFs are not used for Fsmooth)."""
    xy      = celldata[['xloc', 'yloc']].to_numpy(float)
    area    = celldata['roi_name'].to_numpy()
    signeu  = celldata['rf_sig_Fneu'].to_numpy(bool)
    azneu   = celldata['rf_az_Fneu'].to_numpy(float)
    elneu   = celldata['rf_el_Fneu'].to_numpy(float)
    N       = len(celldata)
    az_s, el_s = np.full(N, np.nan), np.full(N, np.nan)
    for i in range(N):
        near = (np.hypot(*(xy - xy[i]).T) < radius_um) & (area == area[i]) & signeu
        near[i] = False
        if near.sum() > mincells:
            az_s[i], el_s[i] = np.median(azneu[near]), np.median(elneu[near])

    dist        = np.hypot(celldata['rf_az_F'] - az_s, celldata['rf_el_F'] - el_s).to_numpy()
    thr         = np.array([outlier_thr.get(a, np.inf) for a in area])
    outlier     = ~(dist <= thr)                                 # also when no local neuropil RF
    useF        = celldata['rf_sig_F'].to_numpy(bool) & ~outlier

    celldata['rf_outlier_F']    = outlier
    celldata['rf_az_Fsmooth']   = np.where(useF, celldata['rf_az_F'], az_s)
    celldata['rf_el_Fsmooth']   = np.where(useF, celldata['rf_el_F'], el_s)
    celldata['rf_sx_Fsmooth']   = np.where(useF, celldata['rf_sx_F'], np.nan)
    celldata['rf_sy_Fsmooth']   = np.where(useF, celldata['rf_sy_F'], np.nan)
    celldata['rf_r2_Fsmooth']   = np.where(useF, celldata['rf_r2_F'], np.where(np.isnan(az_s), np.nan, 1))
    celldata['rf_sig_Fsmooth']  = ~np.isnan(celldata['rf_az_Fsmooth'].to_numpy(float))
    return celldata


def update_celldata_rf_v2(rawdatadir, animal_id, sessiondate, protocols=None, radius_um=50, mincells=5,
                          outlier_thr={'V1': 20, 'PM': 40}):
    """Write the v2 RFs (F, Fneu, Fsmooth) into celldata.csv of every protocol of this session in the data folder.
    The previous rf_*_{F,Fneu,Fsmooth} columns are kept as rf_*_v1 the first time (not overwritten on reruns)."""
    rf      = load_rf_v2(rawdatadir, animal_id, sessiondate)
    if protocols is None:
        protocols = [p for p in os.listdir(get_data_folder())
                     if os.path.exists(os.path.join(get_data_folder(), p, animal_id, sessiondate, 'celldata.csv'))]
    for protocol in protocols:
        fn          = os.path.join(get_data_folder(), protocol, animal_id, sessiondate, 'celldata.csv')
        celldata    = pd.read_csv(fn)
        oldcols     = [c for c in celldata.columns if c.startswith('rf_') and c.split('_')[-1] in ['F', 'Fneu', 'Fsmooth']]
        for c in oldcols:
            if c + '_v1' not in celldata.columns and not c.startswith(('rf_r2thr_', 'rf_sig_', 'rf_split_', 'rf_outlier_')):
                celldata[c + '_v1'] = celldata[c]
        celldata    = celldata.drop(columns=oldcols)
        n0          = len(celldata)
        celldata    = celldata.merge(rf, on='cell_id', how='left')
        assert len(celldata) == n0, 'cell_id not unique'
        for signal in ['F', 'Fneu']:
            celldata['rf_sig_%s' % signal] = celldata['rf_sig_%s' % signal].fillna(False).astype(bool)
        nmiss       = celldata['rf_r2_F'].isna().sum()
        celldata    = smooth_rf_v2(celldata, radius_um=radius_um, mincells=mincells, outlier_thr=outlier_thr)
        celldata.to_csv(fn, index=False)
        print('%s %s %s: %d neurons, %d with a significant F RF, %d with Fsmooth, %d without a v2 fit'
              % (protocol, animal_id, sessiondate, len(celldata), celldata['rf_sig_F'].sum(),
                 celldata['rf_sig_Fsmooth'].sum(), nmiss))
