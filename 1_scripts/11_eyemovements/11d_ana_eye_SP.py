# -*- coding: utf-8 -*-
"""
Eye movements during spontaneous activity (SP), from 11c_run_eye_SP; the counterpart of 11b for the gratings, without
a stimulus. Left eye filmed (camera pixels), imaging in left V1 / PM.
- example traces of pupil x, y and running speed;
- 2D occupancy of the pupil position (all / still / running frames) and the horizontal vs vertical spread;
- still vs running: spread of the pupil position, saccade rate, pupil area;
- saccades: direction and amplitude, still vs running;
- eye position, pupil area and saccade rate aligned to running onset (the SP analogue of stimulus onset);
- same-day comparison with the gratings (11a): spread, saccade rate and median position, GR vs SP.
Still frames: running speed < STILL_THR cm/s, running: > RUN_THR cm/s (as 11b). Statistics over sessions.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from glob import glob
from scipy.stats import wilcoxon
from scipy.ndimage import gaussian_filter

from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.plot_lib import *  # shared colors, styling, panel_figsize, my_savefig, format_pval

RUNDIR      = pipeline_dir('11c_run_eye_SP', 'store', create=False)
GRDIR       = pipeline_dir('11a_run_eye_trials', 'store', create=False)
savedir     = pipeline_dir('11d_ana_eye_SP', 'out')

files = sorted(glob(os.path.join(RUNDIR, '*.npz')))
if not files:
    raise FileNotFoundError('no results in %s: run 11c_run_eye_SP.py first' % RUNDIR)
R           = [dict(np.load(f)) for f in files]
ids         = [str(r['session_id']) for r in R]
nses        = len(R)

RUN_THR     = 2             # cm/s, as 11b
STILL_THR   = 0.5           # cm/s
SACC_MIN_AMP = 1            # px, as 11b
MIN_RUN_S   = 30            # s of running frames for a session to enter the still vs running comparison
MIN_ONSETS  = 5             # running onsets for a session to enter the running-onset average
example     = 'LPE11622_2024_03_25'
clr_still, clr_run = 'grey', 'k'

def frame_dt(q):
    return np.r_[np.diff(q['frame_ts']), np.median(np.diff(q['frame_ts']))]

def sacc_mask(q):
    return np.hypot(q['sacc_dx'], q['sacc_dy']) >= SACC_MIN_AMP

def state_at(q, times):
    """Running speed at the given times (frame running speed, nearest preceding frame)."""
    i = np.clip(np.searchsorted(q['frame_ts'], times) - 1, 0, len(q['frame_ts']) - 1)
    return q['frame_run'][i]

#%% Per session: running fraction, spread, saccade rate per state
rows = []
for q, sid in zip(R, ids):
    dt      = frame_dt(q)
    run, still = q['frame_run'] > RUN_THR, q['frame_run'] < STILL_THR
    big     = sacc_mask(q)
    srun    = state_at(q, q['sacc_t'][big])
    row     = dict(session_id=sid, fs=float(q['fs']), dur_min=(q['frame_ts'][-1] - q['frame_ts'][0]) / 60,
                   frac_run=np.sum(dt[run]) / np.sum(dt), n_onsets=len(q['run_onset']),
                   sd_x=np.nanstd(q['frame_x']), sd_y=np.nanstd(q['frame_y']),
                   sacc_rate=big.sum() / np.sum(dt), sacc_amp=np.median(np.hypot(q['sacc_dx'], q['sacc_dy'])[big]))
    for cl, m, ms in [('still', still, srun < STILL_THR), ('running', run, srun > RUN_THR)]:
        tcl = np.sum(dt[m])
        if tcl >= MIN_RUN_S:
            row.update({'sd_x_' + cl: np.nanstd(q['frame_x'][m]), 'sd_y_' + cl: np.nanstd(q['frame_y'][m]),
                        'sacc_rate_' + cl: ms.sum() / tcl, 'area_' + cl: np.nanmedian(q['frame_area'][m])})
    rows.append(row)
sesdf = pd.DataFrame(rows)
sesdf.to_csv(os.path.join(savedir, 'Eye_SP_per_session.csv'), index=False)
print('SP sessions with pupil tracking: %d; running fraction (> %g cm/s) per session: %s'
      % (nses, RUN_THR, ', '.join('%.0f%%' % (100 * f) for f in sesdf['frac_run'])))

#%% Figure 1: example traces (pupil x, y, running speed; saccades as ticks)
q   = R[ids.index(example)]
t0  = q['frame_ts'][0]
tm  = (q['frame_ts'] - t0) / 60
fig, axes = plt.subplots(3, 1, figsize=panel_figsize(4, 2), sharex=True)
for ax, k, lab in zip(axes[:2], ['frame_x', 'frame_y'], ['Pupil x (px)', 'Pupil y (px)']):
    ax.plot(tm, q[k], color='k', lw=0.3)
    ax.set_ylabel(lab)
big = sacc_mask(q)
for st in (q['sacc_t'][big] - t0) / 60:
    axes[0].axvline(st, color='tab:blue', lw=0.2, alpha=0.5, ymax=0.08)
axes[2].plot(tm, q['frame_run'], color='k', lw=0.4)
axes[2].axhline(RUN_THR, color='grey', lw=0.4, ls=':')
axes[2].set_ylabel('Running speed (cm/s)')
axes[2].set_xlabel('Time (min)')
axes[0].set_title('%s (SP): saccades as ticks (bottom of the top panel)' % example, fontsize=5)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Eye_SP_example_traces_%s' % example)

#%% Figure 2: 2D occupancy of the pupil position (relative to the session median), all / still / running frames
edges   = np.arange(-8, 8 + 1e-9, 0.25)     # px
H       = {cl: [] for cl in ['all', 'still', 'running']}
for q in R:
    fx, fy  = q['frame_x'] - np.nanmedian(q['frame_x']), q['frame_y'] - np.nanmedian(q['frame_y'])
    for cl, m in [('all', np.ones(len(fx), bool)), ('still', q['frame_run'] < STILL_THR),
                  ('running', q['frame_run'] > RUN_THR)]:
        ok  = m & np.isfinite(fx) & np.isfinite(fy)
        if ok.sum() < MIN_RUN_S * q['fs']:
            continue
        h   = np.histogram2d(fx[ok], fy[ok], bins=[edges, edges])[0]
        H[cl].append(h / h.sum())
fig, axes = plt.subplots(1, 4, figsize=panel_figsize(4, 1))
ext = [edges[0], edges[-1], edges[0], edges[-1]]
for ax, cl in zip(axes[:3], ['all', 'still', 'running']):
    M = gaussian_filter(np.mean(H[cl], axis=0), 1)
    ax.imshow(np.log10(M.T + 1e-6), origin='lower', extent=ext, cmap='magma', vmin=-5)
    ax.set_title('%s frames (mean of %d sessions)' % (cl, len(H[cl])), fontsize=5)
    ax.set_xlabel('Pupil x - median (px)')
    ax.set_ylabel('Pupil y - median (px)')
    ax.axhline(0, color='w', lw=0.3)
    ax.axvline(0, color='w', lw=0.3)
ax = axes[3]
ax.scatter(sesdf['sd_x'], sesdf['sd_y'], s=8, color='k')
mx_ = max(sesdf['sd_x'].max(), sesdf['sd_y'].max()) * 1.1
ax.plot([0, mx_], [0, mx_], color='grey', lw=0.5, ls=':')
ax.set_xlim(0, mx_)
ax.set_ylim(0, mx_)
ax.set_xlabel('SD pupil x (px)')
ax.set_ylabel('SD pupil y (px)')
ax.set_title('per session: x vs y spread\n%s' % format_pval(wilcoxon(sesdf['sd_x'], sesdf['sd_y'])[1]), fontsize=5)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Eye_SP_position_occupancy_2D')

#%% Figure 3: still vs running (sessions with >= MIN_RUN_S s of running): spread, saccade rate, pupil area
both = sesdf.dropna(subset=['sd_x_running', 'sd_x_still'])
fig, axes = plt.subplots(1, 4, figsize=panel_figsize(4, 1))
for ax, (c, lab) in zip(axes, [('sd_x', 'SD pupil x (px)'), ('sd_y', 'SD pupil y (px)'),
                               ('sacc_rate', 'Saccade rate (/s)'), ('area', 'Pupil area (px$^2$)')]):
    ax.plot([0, 1], both[[c + '_still', c + '_running']].to_numpy().T, color='grey', lw=0.5)
    ax.scatter(np.zeros(len(both)), both[c + '_still'], s=8, color=clr_still, zorder=3)
    ax.scatter(np.ones(len(both)), both[c + '_running'], s=8, color=clr_run, zorder=3)
    p = wilcoxon(both[c + '_running'], both[c + '_still'])[1] if len(both) > 1 else np.nan
    ax.set_title('%s (n=%d)' % (format_pval(p), len(both)), fontsize=5)
    ax.set_xticks([0, 1], labels=['still', 'running'])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(bottom=0)
    ax.set_ylabel(lab)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Eye_SP_running_vs_still')
print('\nStill vs running (sessions with >= %d s running, n=%d):' % (MIN_RUN_S, len(both)))
for c in ['sd_x', 'sd_y', 'sacc_rate', 'area']:
    if len(both) > 1:
        print('  %-9s still %.2f, running %.2f, Wilcoxon %s'
              % (c, both[c + '_still'].mean(), both[c + '_running'].mean(),
                 format_pval(wilcoxon(both[c + '_running'], both[c + '_still'])[1])))

#%% Figure 4: saccade direction (camera coordinates) and amplitude, still vs running
hb      = np.linspace(-np.pi, np.pi, 25)
amp_b   = np.arange(SACC_MIN_AMP, 10 + 1e-9, 0.5)
Hd      = {cl: [] for cl in ['still', 'running']}
Ha      = {cl: [] for cl in ['still', 'running']}
for q in R:
    big     = sacc_mask(q)
    dx, dy  = q['sacc_dx'][big], q['sacc_dy'][big]
    srun    = state_at(q, q['sacc_t'][big])
    for cl, m in [('still', srun < STILL_THR), ('running', srun > RUN_THR)]:
        if m.sum() >= 20:
            Hd[cl].append(np.histogram(np.arctan2(dy[m], dx[m]), hb)[0] / m.sum())
            Ha[cl].append(np.histogram(np.hypot(dx[m], dy[m]), amp_b)[0] / m.sum())
fig = plt.figure(figsize=panel_figsize(3, 1))
for i, cl in enumerate(['still', 'running']):
    ax = fig.add_subplot(1, 3, i + 1, projection='polar')
    if len(Hd[cl]):
        ax.bar(hb[:-1] + np.diff(hb) / 2, np.mean(Hd[cl], axis=0), width=np.diff(hb),
               color=clr_still if cl == 'still' else clr_run, edgecolor='k', linewidth=0.3)
    ax.set_title('saccade direction, %s\n(%d sessions; 0 = +x, 90 = +y)' % (cl, len(Hd[cl])), fontsize=5)
    ax.set_yticklabels([])
ax = fig.add_subplot(1, 3, 3)
for cl, clr in [('still', clr_still), ('running', clr_run)]:
    if len(Ha[cl]):
        shaded_error(amp_b[:-1] + 0.25, np.array(Ha[cl]), error='sem', ax=ax, color=clr)
        ax.plot([], [], color=clr, label='%s (%d ses)' % (cl, len(Ha[cl])))
ax.set_xlabel('Saccade amplitude (px)')
ax.set_ylabel('Fraction of saccades')
ax.legend(frameon=False, fontsize=5)
sns.despine(ax=ax, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Eye_SP_saccades')

#%% Figure 5: aligned to running onset: pupil x, y, area, running speed, saccade rate (sessions with >= MIN_ONSETS)
SO      = [q for q in R if len(q['run_onset']) >= MIN_ONSETS]
t       = R[0]['t_grid']
base    = (t >= -2) & (t < -0.5)
bins_s  = np.arange(t[0], t[-1] + 1e-9, 0.25)
fig, axes = plt.subplots(1, 5, figsize=panel_figsize(5, 1), sharex=True)
for ax, k, lab in zip(axes[:4], ['x', 'y', 'area', 'run'],
                      ['$\\Delta$ pupil x (px)', '$\\Delta$ pupil y (px)', '$\\Delta$ pupil area (px$^2$)',
                       'Running speed (cm/s)']):
    M = []
    for q in SO:
        tr = q[k] - (np.nanmean(q[k][:, base], axis=1, keepdims=True) if k != 'run' else 0)
        if q is SO[0]:
            ax.plot(t, tr.T, color='grey', lw=0.3, alpha=0.4)      # individual onsets of the first session
        M.append(np.nanmean(tr, axis=0))
    shaded_error(t, np.array(M), error='sem', ax=ax, color='k')
    ax.axvline(0, color='k', lw=0.4, ls=':')
    ax.set_ylabel(lab)
    ax.set_xlabel('Time from running onset (s)')
ax = axes[4]
Rt = []
for q in SO:
    big = sacc_mask(q)
    rel = q['sacc_t'][big][None, :] - q['run_onset'][:, None]
    Rt.append(np.histogram(rel[(rel >= bins_s[0]) & (rel < bins_s[-1])], bins_s)[0] / len(q['run_onset']) / np.diff(bins_s))
shaded_error(bins_s[:-1] + np.diff(bins_s) / 2, np.array(Rt), error='sem', ax=ax, color='k')
ax.axvline(0, color='k', lw=0.4, ls=':')
ax.set_ylabel('Saccade rate (/s)')
ax.set_xlabel('Time from running onset (s)')
fig.suptitle('Running onsets: %d sessions with >= %d onsets (%s onsets); grey: onsets of %s'
             % (len(SO), MIN_ONSETS, '+'.join(str(len(q['run_onset'])) for q in SO), SO[0]['session_id']), fontsize=6)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Eye_SP_running_onset')

#%% Figure 6: same-day comparison with the gratings (11a): spread, saccade rate, median position offset
gr = {os.path.basename(f)[:-4]: f for f in glob(os.path.join(GRDIR, '*.npz'))}
cmp_rows = []
for q, sid in zip(R, ids):
    if sid not in gr:
        continue
    g   = dict(np.load(gr[sid]))
    row = dict(session_id=sid, sd_x_SP=np.nanstd(q['frame_x']), sd_y_SP=np.nanstd(q['frame_y']),
               sd_x_GR=np.nanstd(g['frame_x']), sd_y_GR=np.nanstd(g['frame_y']),
               dmed_x=np.nanmedian(g['frame_x']) - np.nanmedian(q['frame_x']),
               dmed_y=np.nanmedian(g['frame_y']) - np.nanmedian(q['frame_y']))
    if np.isfinite(g['sacc_thr']):
        bq, bg = sacc_mask(q), sacc_mask(g)
        row['sacc_rate_SP'] = bq.sum() / np.sum(frame_dt(q))
        row['sacc_rate_GR'] = bg.sum() / np.sum(frame_dt(g))
    cmp_rows.append(row)
cmpdf = pd.DataFrame(cmp_rows)
cmpdf.to_csv(os.path.join(savedir, 'Eye_SP_vs_GR_same_day.csv'), index=False)
fig, axes = plt.subplots(1, 4, figsize=panel_figsize(4, 1))
for ax, (c, lab) in zip(axes[:3], [('sd_x', 'SD pupil x (px)'), ('sd_y', 'SD pupil y (px)'),
                                   ('sacc_rate', 'Saccade rate (/s)')]):
    d = cmpdf.dropna(subset=[c + '_SP', c + '_GR'])
    ax.plot([0, 1], d[[c + '_SP', c + '_GR']].to_numpy().T, color='grey', lw=0.5)
    ax.scatter(np.zeros(len(d)), d[c + '_SP'], s=8, color='k', zorder=3)
    ax.scatter(np.ones(len(d)), d[c + '_GR'], s=8, color='k', zorder=3)
    p = wilcoxon(d[c + '_GR'], d[c + '_SP'])[1] if len(d) > 1 else np.nan
    ax.set_title('%s (n=%d)' % (format_pval(p), len(d)), fontsize=5)
    ax.set_xticks([0, 1], labels=['SP', 'GR'])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(bottom=0)
    ax.set_ylabel(lab)
ax = axes[3]
ax.scatter(cmpdf['dmed_x'], cmpdf['dmed_y'], s=8, color='k')
lim = 1.2 * np.nanmax(np.abs(cmpdf[['dmed_x', 'dmed_y']].to_numpy()))
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_aspect('equal')
ax.axhline(0, color='k', lw=0.3)
ax.axvline(0, color='k', lw=0.3)
ax.set_xlabel('Median pupil x, GR - SP (px)')
ax.set_ylabel('Median pupil y, GR - SP (px)')
ax.set_title('same-day position offset', fontsize=5)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Eye_SP_vs_GR_same_day')
print('\nSame day GR vs SP (n=%d sessions):' % len(cmpdf))
for c in ['sd_x', 'sd_y', 'sacc_rate']:
    d = cmpdf.dropna(subset=[c + '_SP', c + '_GR'])
    if len(d) > 1:
        print('  %-9s SP %.2f, GR %.2f, Wilcoxon %s (n=%d)' % (c, d[c + '_SP'].mean(), d[c + '_GR'].mean(),
                                                           format_pval(wilcoxon(d[c + '_GR'], d[c + '_SP'])[1]), len(d)))
print('  median position GR - SP: x %.2f +- %.2f, y %.2f +- %.2f px'
      % (cmpdf['dmed_x'].mean(), cmpdf['dmed_x'].sem(), cmpdf['dmed_y'].mean(), cmpdf['dmed_y'].sem()))

# %%
