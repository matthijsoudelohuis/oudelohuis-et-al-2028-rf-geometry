# -*- coding: utf-8 -*-
"""
Run script: eye position (pupil x, y of the left eye, camera pixels) during the spontaneous-activity (SP) sessions,
for 11d_ana_eye_SP. No plotting. Same measures as 11a for the gratings, without a stimulus: per video frame the pupil
position, area and running speed; saccades (pupil speed above median + SACC_MAD x MAD of the session, sessions with
>= SACC_MIN_FS Hz video); running onsets (speed crosses RUN_THR cm/s after >= STILL_DUR s below STILL_THR cm/s and
stays above RUN_THR for >= RUN_DUR s), with the pupil x, y, area and running speed around each onset (T_GRID).
Session selection as the SP datasets (01a): SP sessions with RF mapping, drift-excluded sessions removed; sessions
without pupil tracking are skipped. Saved to 2_pipeline/11c_run_eye_SP/store/<session_id>.npz.
"""

#%% ###################################################
import os
import numpy as np
from tqdm import tqdm

from rfgeometry.loaddata.session_info import filter_sessions
from rfgeometry.loaddata.datasets import exclude_sessions
from rfgeometry.utils.params import params
from rfgeometry.paths import pipeline_dir

resultdir   = pipeline_dir('11c_run_eye_SP', 'store')

T_GRID      = np.arange(-3, 5 + 1e-9, 1 / 30)   # s relative to running onset, 30 Hz
SACC_MAD    = 6         # as 11a
SACC_MIN_FS = 14        # Hz, as 11a
RUN_THR     = 2         # cm/s
STILL_THR   = 0.5       # cm/s
STILL_DUR   = 2         # s still before a running onset
RUN_DUR     = 1         # s running after a running onset
overwrite   = False

#%% Helpers (as in 11a)
def interp_masked(t_src, y_src, t_new, max_gap):
    """Linear interpolation of the finite samples of y_src onto t_new; NaN where the nearest finite sample is more
    than max_gap (s) away."""
    ok      = np.isfinite(y_src)
    ts, ys  = t_src[ok], y_src[ok]
    out     = np.interp(t_new, ts, ys, left=np.nan, right=np.nan)
    idx     = np.clip(np.searchsorted(ts, t_new), 1, len(ts) - 1)
    gap     = np.minimum(np.abs(t_new - ts[idx - 1]), np.abs(ts[idx] - t_new))
    out[gap > max_gap] = np.nan
    return out

def detect_saccades(ts, x, y, k=SACC_MAD):
    """Saccades from raw video samples: speed (px/s) between consecutive frames above median + k * MAD; consecutive
    supra-threshold intervals are merged. Returns onset time, displacement dx, dy and peak speed, and the threshold."""
    dt      = np.diff(ts)
    vx, vy  = np.diff(x) / dt, np.diff(y) / dt
    sp      = np.hypot(vx, vy)
    med     = np.nanmedian(sp)
    mad     = np.nanmedian(np.abs(sp - med))
    thr     = med + k * 1.4826 * mad
    above   = np.nan_to_num(sp, nan=0) > thr
    d       = np.diff(np.r_[0, above.astype(int), 0])
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    out     = dict(t=ts[starts], dx=x[ends] - x[starts], dy=y[ends] - y[starts],
                   peak=np.array([np.nanmax(sp[s:e]) for s, e in zip(starts, ends)]))
    return out, thr

def running_onsets(ts, speed):
    """Times where speed crosses RUN_THR after >= STILL_DUR s below STILL_THR and stays above RUN_THR >= RUN_DUR s."""
    fs      = 1 / np.median(np.diff(ts))
    cross   = np.where((speed[1:] >= RUN_THR) & (speed[:-1] < RUN_THR))[0] + 1
    n_pre, n_post = int(STILL_DUR * fs), int(RUN_DUR * fs)
    keep    = [i for i in cross if i >= n_pre and i + n_post <= len(speed)
               and np.all(speed[i - n_pre:i - int(0.2 * fs)] < STILL_THR) and np.all(speed[i:i + n_post] >= RUN_THR)]
    return ts[keep]

#%% Sessions (same selection as the SP datasets)
sessions, nSessions = filter_sessions(protocols='SP', filter_areas=params['areas'], session_rf=True)
sessions, nSessions = exclude_sessions(sessions, params['exclude_sessions_drift'])

for ses in tqdm(sessions, desc='Eye during SP'):
    fn = os.path.join(resultdir, ses.session_id + '.npz')
    if os.path.exists(fn) and not overwrite:
        continue
    ses.load_data(load_behaviordata=True, load_videodata=True)
    v, b    = ses.videodata, ses.behaviordata
    if 'pupil_xpos' not in v or v['pupil_xpos'].notna().mean() < 0.5:
        print('%s: no pupil tracking, skipped' % ses.session_id)
        continue
    tv      = v['ts'].to_numpy(float)
    fs      = 1 / np.median(np.diff(tv))
    px, py  = v['pupil_xpos'].to_numpy(float), v['pupil_ypos'].to_numpy(float)
    pa      = v['pupil_area'].to_numpy(float)
    tb, rs  = b['ts'].to_numpy(float), b['runspeed'].to_numpy(float)

    onsets  = running_onsets(tb, rs)
    tt      = onsets[:, None] + T_GRID[None, :]
    traces  = {k: interp_masked(tv, s, tt.ravel(), 2 / fs).reshape(tt.shape) if len(onsets) else np.zeros((0, len(T_GRID)))
               for k, s in [('x', px), ('y', py), ('area', pa)]}
    traces['run'] = np.interp(tt.ravel(), tb, rs).reshape(tt.shape) if len(onsets) else np.zeros((0, len(T_GRID)))

    if fs >= SACC_MIN_FS:
        sacc, thr = detect_saccades(tv, px, py)
    else:
        sacc, thr = dict(t=np.array([]), dx=np.array([]), dy=np.array([]), peak=np.array([])), np.nan

    np.savez_compressed(fn, session_id=ses.session_id, fs=fs, t_grid=T_GRID, run_onset=onsets,
                        x=traces['x'].astype(np.float32), y=traces['y'].astype(np.float32),
                        area=traces['area'].astype(np.float32), run=traces['run'].astype(np.float32),
                        sacc_t=sacc['t'], sacc_dx=sacc['dx'], sacc_dy=sacc['dy'], sacc_peak=sacc['peak'], sacc_thr=thr,
                        frame_ts=tv, frame_x=px.astype(np.float32), frame_y=py.astype(np.float32),
                        frame_area=pa.astype(np.float32), frame_run=np.interp(tv, tb, rs).astype(np.float32))
    print('%s: %.0f min, video %.1f Hz, %d running onsets, %d saccades'
          % (ses.session_id, (tv[-1] - tv[0]) / 60, fs, len(onsets), len(sacc['t'])))
    del ses.videodata, ses.behaviordata

# %%
