# -*- coding: utf-8 -*-
"""
Run script: eye position (pupil x, y of the left eye, camera pixels) around the grating stimuli of the GR sessions,
per trial, plus saccades and the session-wide pupil position, for 11b_ana_eye_stimulus. No plotting.

Setup: the left eye is filmed; imaging is in left V1 / PM, whose RFs lie mostly in the right visual field (right part
of the three screens, spread mostly in azimuth). Mouse eye movements are largely conjugate, so the left eye stands in
for both eyes. Gratings: 16 directions, 0.75 s, TF 1 Hz, SF 0.04 cpd (25 deg/s), every ~2 s.
Directions in the Marques et al. 2018 convention (ori_remapping): 0 = horizontal bars moving up, 90 = vertical bars
moving right, 180 = moving down, 270 = moving left.
Pupil coordinates are in camera pixels; how image x / y map onto nasal-temporal / up-down is not stored with the data
and is inferred in 11b from the eye's response to the drifting gratings.

Per session (same GR selection as the datasets, 01a; sessions without pupil tracking are skipped):
- traces: pupil x, y, area and running speed per trial on a common time base (T_GRID around stimulus onset, linear
  interpolation of the video and treadmill samples; NaN where the nearest video sample is > 2 frames away);
- saccades: from the raw video samples, pupil speed above median + SACC_MAD x MAD of the session (px/s), merged
  over consecutive frames; onset time, displacement (x, y) and peak speed;
- the pupil position and running speed of every video frame (for the 2D occupancy in 11b), and the stimulus period.
Saved to 2_pipeline/11a_run_eye_trials/store/<session_id>.npz.
"""

#%% ###################################################
import os
import numpy as np
from tqdm import tqdm

from rfgeometry.loaddata.session_info import filter_sessions
from rfgeometry.loaddata.datasets import exclude_sessions
from rfgeometry.utils.tuning import ori_remapping
from rfgeometry.utils.params import params
from rfgeometry.paths import pipeline_dir

resultdir   = pipeline_dir('11a_run_eye_trials', 'store')

T_GRID      = np.arange(-1.0, 1.75 + 1e-9, 1 / 30)     # s relative to stimulus onset, 30 Hz
SACC_MAD    = 6         # saccade threshold: pupil speed > median + SACC_MAD * MAD (px/s), per session
SACC_MIN_FS = 14        # Hz: saccades only detected in sessions with at least this video rate (10 Hz is too slow)
overwrite   = False

#%% Helpers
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
    supra-threshold intervals are merged. Returns onset time, displacement dx, dy (position after - before) and peak
    speed per saccade, and the threshold."""
    dt      = np.diff(ts)
    vx, vy  = np.diff(x) / dt, np.diff(y) / dt
    sp      = np.hypot(vx, vy)
    med     = np.nanmedian(sp)
    mad     = np.nanmedian(np.abs(sp - med))
    thr     = med + k * 1.4826 * mad
    above   = np.nan_to_num(sp, nan=0) > thr
    d       = np.diff(np.r_[0, above.astype(int), 0])
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]     # interval indices [start, end)
    out     = dict(t=ts[starts], dx=x[ends] - x[starts], dy=y[ends] - y[starts],
                   peak=np.array([np.nanmax(sp[s:e]) for s, e in zip(starts, ends)]))
    return out, thr

#%% Sessions (same selection as the GR datasets)
sessions, nSessions = filter_sessions(protocols='GR', filter_areas=params['areas'], session_rf=True)
sessions, nSessions = exclude_sessions(sessions, params['exclude_sessions_drift'])

for ses in tqdm(sessions, desc='Eye traces per trial'):
    fn = os.path.join(resultdir, ses.session_id + '.npz')
    if os.path.exists(fn) and not overwrite:
        continue
    ses.load_data(load_behaviordata=True, load_videodata=True)
    ori_remapping([ses])
    v, b, td = ses.videodata, ses.behaviordata, ses.trialdata
    if 'pupil_xpos' not in v or v['pupil_xpos'].notna().mean() < 0.5:
        print('%s: no pupil tracking, skipped' % ses.session_id)
        continue
    tv      = v['ts'].to_numpy(float)
    fs      = 1 / np.median(np.diff(tv))
    px, py  = v['pupil_xpos'].to_numpy(float), v['pupil_ypos'].to_numpy(float)
    pa      = v['pupil_area'].to_numpy(float)
    tb, rs  = b['ts'].to_numpy(float), b['runspeed'].to_numpy(float)

    onsets  = td['tOnset'].to_numpy(float)
    tt      = onsets[:, None] + T_GRID[None, :]                     # trials x time
    max_gap = 2 / fs
    traces  = {k: interp_masked(tv, s, tt.ravel(), max_gap).reshape(tt.shape)
               for k, s in [('x', px), ('y', py), ('area', pa)]}
    traces['run'] = np.interp(tt.ravel(), tb, rs).reshape(tt.shape)

    if fs >= SACC_MIN_FS:
        sacc, thr = detect_saccades(tv, px, py)
    else:
        sacc, thr = dict(t=np.array([]), dx=np.array([]), dy=np.array([]), peak=np.array([])), np.nan

    np.savez_compressed(fn, session_id=ses.session_id, fs=fs, t_grid=T_GRID,
                        direction=td['Orientation'].to_numpy(float), onset=onsets,
                        offset=td['tOffset'].to_numpy(float),
                        x=traces['x'].astype(np.float32), y=traces['y'].astype(np.float32),
                        area=traces['area'].astype(np.float32), run=traces['run'].astype(np.float32),
                        sacc_t=sacc['t'], sacc_dx=sacc['dx'], sacc_dy=sacc['dy'], sacc_peak=sacc['peak'], sacc_thr=thr,
                        frame_ts=tv, frame_x=px.astype(np.float32), frame_y=py.astype(np.float32),
                        frame_run=np.interp(tv, tb, rs).astype(np.float32))
    print('%s: %d trials, video %.1f Hz, %d saccades' % (ses.session_id, len(onsets), fs, len(sacc['t'])))
    del ses.videodata, ses.behaviordata

# %%
