# -*- coding: utf-8 -*-
"""
Why does the GR iso-tuned V1-V1 'perpendicular enhancement' (stripe along the source's motion axis in the rotated ΔRF
maps of 06e, k = 0) disappear when the shared mode is removed (k = 1, 06e/06o)? Computations for 06q (no plots).
Hypothesis tested (and confirmed in 06q): a composition (Simpson) confound, not spatial structure.
  1. RF sampling within a session is strongly anisotropic on the screen: most V1 pairs are separated in azimuth.
     Rotating ΔRF by the source's preferred direction puts these azimuth separations on the collinear axis for
     sources preferring horizontal bars and on the motion axis for sources preferring vertical bars.
  2. The k = 0 noise correlation of iso-tuned pairs differs between preferred orientations (vertical-bar /
     horizontal-motion pairs more correlated), because the shared fluctuation of the stimulus-driven population is
     larger during horizontal motion. This level difference sits in the shared mode, so k = 1 equalizes it.
  1 x 2 gives a stripe along the motion axis without any angular dependence within a preferred orientation.
Sections (results in store/):
  A. Pair tables per protocol (GR, GN, SP), session and area pair (V1-V1, PM-PM, V1-PM, PM-V1): pairs within 50 deg,
     filters as 06d-06f / 07b-07d (geom_lib.extract_pairs; RF F r2 > params['r2_thr'], tuning_var > TUNED_THR),
     rotated and screen ΔRF, Δori, k = 0 and k = 1 correlations (01b), source preferred orientation.
  B. GR, per stimulus direction: variance of the population-mean residual of the stimulus-driven V1 neurons
     (preferred orientation within 22.5 deg of the stimulus axis) and of the non-driven ones, with and without
     running speed and eye movement (pupil displacement and speed during the stimulus) regressed out.
  C. GR stimulus frame: per-direction k = 0 / k = 1 noise correlations of V1 pairs with ΔRF rotated by the stimulus
     direction (y = stimulus motion axis); perpendicular enhancement observed, predicted from the composition
     (direction x |ΔRF| bin means) and the residual.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.loaddata.session import Session
from rfgeometry.utils.corr_lib import remove_fa_mode
from rfgeometry.utils.geom_lib import extract_pairs, fit_harmonic, harmonic_csi
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

resultdir   = pipeline_dir('06p_run_shared_mode_anisotropy', 'store')
PROTOCOLS   = ['GR', 'GN', 'SP']
CORR0       = {'GR': 'noise_corr', 'GN': 'noise_corr', 'SP': 'trace_corr'}    # k = 0; + '_FA' = k = 1 (01b)
TUNED_THR   = {'GR': 0.025, 'GN': 0.05, 'SP': 0.05}  # local override of params['tuned_thr'] (as 06e, 06f, 06d)
AREAPAIRS   = ['V1-V1', 'PM-PM', 'V1-PM', 'PM-V1']
RMAX        = 50                                     # deg, pairs used (the harmonic fits run to 50 deg)
DRIVEN      = 22.5                                   # deg, |stimulus axis - preferred axis| of 'driven' neurons
redges      = np.arange(0, 55, 5)


def axial_offset(stim_dir, pref):
    """|stimulus orientation axis - preferred orientation axis|, 0-90 deg."""
    return np.abs(((np.mod(stim_dir, 180) - np.mod(pref, 180)) + 90) % 180 - 90)


#%% A. Pair tables per protocol, session and area pair
for protocol in PROTOCOLS:
    sessions, _ = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
    cells       = []
    for ses in sessions:
        for a in ['calciumdata', 'respmat']:
            if hasattr(ses, a):
                delattr(ses, a)
        c0      = CORR0[protocol]
        ses     = load_pairwise([ses], protocol=protocol, corr_fields=[c0, c0 + '_FA'],
                                pair_fields=['delta_pref', 'distmat_xy'], sign=False)[0]
        cd      = ses.celldata
        c       = cd[['roi_name', 'pref_ori', 'tuning_var', 'rf_az_F', 'rf_el_F', 'rf_r2_F']].copy()
        c['session_id'], c['idx'] = ses.session_id, np.arange(len(cd))
        c['tuning_protocol'] = ses.sessiondata['tuning_protocol'][0] if 'tuning_protocol' in ses.sessiondata else protocol
        cells.append(c)
        az, el  = cd['rf_az_F'].to_numpy(float), cd['rf_el_F'].to_numpy(float)
        for ap in AREAPAIRS:
            P   = pd.DataFrame(extract_pairs(ses, ap, corr_type=c0, rf_type='F', r2_thr=params['r2_thr'],
                                             tuned_thr=TUNED_THR[protocol], rmax=RMAX))
            P['corr1']      = getattr(ses, c0 + '_FA')[P.src, P.tgt]
            P['theta_scr']  = np.arctan2(el[P.tgt] - el[P.src], az[P.tgt] - az[P.src])  # screen frame, 0 = azimuth
            P['pref_src']   = cd['pref_ori'].to_numpy(float)[P.src]
            P['session_id'] = ses.session_id
            P.to_pickle(os.path.join(resultdir, 'pairs_%s_%s_%s.pkl' % (protocol, ses.session_id, ap)))
        for f in [c0, c0 + '_FA']:
            delattr(ses, f)
        print(protocol, ses.session_id, flush=True)
    pd.concat(cells).to_pickle(os.path.join(resultdir, 'cells_%s.pkl' % protocol))
    del sessions


#%% B and C. GR per stimulus direction: shared fluctuation of driven neurons (with behaviour) and stimulus frame
def perp_enh(r, theta, y):
    return -harmonic_csi(fit_harmonic(r, theta, y, redges, direction=False), redges)


sessions, _ = load_dataset('dataset_GR_%s_2_all' % params['calciumversion'])
rows_b, rows_c = [], []
for ses in sessions:
    cd, td  = ses.celldata, ses.trialdata
    ori     = td['Orientation'].to_numpy()
    X       = np.asarray(ses.respmat, float)
    pref    = cd['pref_ori'].to_numpy(float)
    iA      = np.where(cd['roi_name'] == 'V1')[0]
    ok      = iA[(cd['rf_r2_F'].to_numpy()[iA] > params['r2_thr']) & (cd['tuning_var'].to_numpy()[iA] > TUNED_THR['GR'])]
    pos     = np.searchsorted(iA, ok)

    # behaviour per trial: running speed, pupil displacement (offset - onset) and pupil speed during the stimulus
    raw     = Session('GR', ses.session_id[:8], ses.session_id[9:])
    raw.load_data(load_behaviordata=True, load_videodata=True)
    on, off = td['tOnset'].to_numpy(), td['tOffset'].to_numpy()
    bts, run = raw.behaviordata['ts'].to_numpy(), raw.behaviordata['runspeed'].to_numpy()
    beh     = {'run': np.array([np.nanmean(run[(bts >= o) & (bts <= f)]) for o, f in zip(on, off)])}
    vd      = raw.videodata
    has_eye = 'pupil_xpos' in vd and vd['pupil_xpos'].isna().mean() < 0.5
    if has_eye:
        ts  = vd['ts'].to_numpy()
        px, py = vd['pupil_xpos'].interpolate().to_numpy(), vd['pupil_ypos'].interpolate().to_numpy()
        beh['dx'] = np.interp(off, ts, px) - np.interp(on, ts, px)
        beh['dy'] = np.interp(off, ts, py) - np.interp(on, ts, py)
        beh['vx'] = np.array([np.nanstd(np.diff(px[(ts >= o) & (ts <= f)])) if ((ts >= o) & (ts <= f)).sum() > 2
                              else np.nan for o, f in zip(on, off)])
    del raw

    # stimulus-frame pairs (V1, unordered, |ΔRF| <= RMAX, >= params['min_dist'] um apart)
    az, el  = cd['rf_az_F'].to_numpy()[ok], cd['rf_el_F'].to_numpy()[ok]
    xl, yl  = cd['xloc'].to_numpy()[ok], cd['yloc'].to_numpy()[ok]
    i, j    = np.triu_indices(len(ok), 1)
    daz, dele = az[j] - az[i], el[j] - el[i]
    r       = np.hypot(daz, dele)
    keep    = (r <= RMAX) & (np.hypot(xl[j] - xl[i], yl[j] - yl[i]) >= params['min_dist'])
    i, j, daz, dele, r = i[keep], j[keep], daz[keep], dele[keep], r[keep]

    recs    = []
    for d in np.unique(ori):
        idx = ori == d
        R   = X[:, idx] - X[:, idx].mean(axis=1, keepdims=True)
        # B: driven vs non-driven population-mean residual
        rel = axial_offset(d, pref)
        v1t = np.isin(np.arange(len(cd)), ok)
        Z   = R / (R.std(axis=1, keepdims=True) + 1e-12)
        pm  = {'drv': Z[v1t & (rel <= DRIVEN)].mean(0), 'oth': Z[v1t & (rel >= 90 - DRIVEN)].mean(0)}
        row = dict(session_id=ses.session_id, dir=d, n_drv=(v1t & (rel <= DRIVEN)).sum(), has_eye=has_eye)
        regs = {'run': ['run'], 'eye': ['dx', 'dy', 'vx', 'adx'], 'all': ['run', 'dx', 'dy', 'vx', 'adx']}
        b   = {k: v[idx] for k, v in beh.items()}
        if has_eye:
            b['adx'] = np.abs(b['dx'] - np.nanmean(b['dx']))
            row.update(dx_mean=np.nanmean(b['dx']), dx_sd=np.nanstd(b['dx']), vx_mean=np.nanmean(b['vx']))
        okt = np.all(np.isfinite(np.column_stack(list(b.values()))), axis=1)
        for pop, y in pm.items():
            row['var_%s' % pop] = np.var(y[okt])
            row['r_run_%s' % pop] = np.corrcoef(y[okt], b['run'][okt])[0, 1]
            for nm, cols in regs.items():
                if not all(c in b for c in cols):
                    continue
                B   = np.column_stack([np.ones(okt.sum())] + [(b[c][okt] - b[c][okt].mean()) / (b[c][okt].std() + 1e-12)
                                                             for c in cols])
                res = y[okt] - B @ np.linalg.lstsq(B, y[okt], rcond=None)[0]
                row['var_%s_res_%s' % (pop, nm)] = np.var(res)
        rows_b.append(row)
        # C: stimulus frame, k = 0 and k = 1 (first FA mode per direction in V1, as 01b)
        RA  = R[iA]
        dr  = np.deg2rad(d)
        y_s = np.sin(dr) * daz + np.cos(dr) * dele          # along the stimulus motion axis
        x_s = np.cos(dr) * daz - np.sin(dr) * dele          # along the stimulus bar axis
        drv = (rel[ok][i] <= DRIVEN) & (rel[ok][j] <= DRIVEN)
        for k, RR in [('k0', RA), ('k1', remove_fa_mode(RA, np.zeros(len(iA)), n_components=1))]:
            C   = np.corrcoef(RR[pos])
            recs.append(pd.DataFrame(dict(d=d, k=k, r=r, th=np.arctan2(y_s, x_s), corr=C[i, j], drv=drv)))
    Q       = pd.concat(recs)
    Q       = Q[np.isfinite(Q['corr'])]
    Q['rb'] = np.digitize(Q['r'], redges)
    Q['hv'] = np.where(np.isin(Q['d'], [90, 270]), 'horizontal', np.where(np.isin(Q['d'], [0, 180]), 'vertical', 'oblique'))
    for k in ['k0', 'k1']:
        for sel in ['all', 'driven']:
            S   = Q[(Q['k'] == k) & (Q['drv'] if sel == 'driven' else True)]
            pred = S.groupby(['d', 'rb'])['corr'].transform('mean')
            row = dict(session_id=ses.session_id, k=k, pairs=sel, obs=perp_enh(S['r'], S['th'], S['corr']),
                       comp=perp_enh(S['r'], S['th'], pred), resid=perp_enh(S['r'], S['th'], S['corr'] - pred))
            for hv in ['horizontal', 'vertical']:
                row['level_' + hv] = S.loc[S['hv'] == hv, 'corr'].mean()
            rows_c.append(row)
    del Q, recs
    print('GR B/C', ses.session_id, flush=True)

pd.DataFrame(rows_b).to_pickle(os.path.join(resultdir, 'driven_shared_variance_GR.pkl'))
pd.DataFrame(rows_c).to_pickle(os.path.join(resultdir, 'stimulus_frame_GR.pkl'))
