# -*- coding: utf-8 -*-
"""
Eye movements during the drifting gratings (GR), from 11a_run_eye_trials. Left eye filmed (camera pixels), imaging in
left V1 / PM (RFs mostly in the right visual field, spread in azimuth).
Questions: does the eye follow the drift of the gratings (optokinetic slow phase), along which axis, does it differ
between running and still trials, and where does the pupil sit (2D occupancy)?
Measures, per trial: eye displacement = mean position 0.5-0.75 s after stimulus onset - mean position -0.25-0 s
(the stimulus lasts 0.75 s). Per session, the displacement per direction is fitted with the stimulus motion vector,
d = a + b_az sin(theta) + b_el cos(theta) (theta = direction, Marques convention: 0 = up, 90 = right), separately for
pupil x and pupil y. b_az / b_el = displacement (px) per unit of rightward / upward motion. Statistics over sessions.
Running trials: mean speed -0.5-0.75 s > RUN_THR cm/s, still: < STILL_THR cm/s.
Saccades (sessions with >= 14 Hz video only): pupil speed threshold in 11a, amplitude >= SACC_MIN_AMP px.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from glob import glob
from scipy.stats import wilcoxon, ttest_1samp, ttest_rel
from scipy.ndimage import gaussian_filter

from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
from rfgeometry.utils.plot_lib import *  # shared colors, styling, panel_figsize, my_savefig, format_pval

RUNDIR      = pipeline_dir('11a_run_eye_trials', 'store', create=False)
savedir     = pipeline_dir('11b_ana_eye_stimulus', 'out')

files = sorted(glob(os.path.join(RUNDIR, '*.npz')))
if not files:
    raise FileNotFoundError('no results in %s: run 11a_run_eye_trials.py first' % RUNDIR)
R           = [dict(np.load(f)) for f in files]
nses        = len(R)
t           = R[0]['t_grid']
directions  = np.unique(R[0]['direction'])
theta       = np.deg2rad(directions)
clrs_dir    = plt.get_cmap('twilight')(np.linspace(0, 1, len(directions), endpoint=False))
example     = 'LPE11086_2024_01_05'     # 30 Hz video, few running trials

WIN_BASE    = (-0.25, 0)    # s
WIN_LATE    = (0.5, 0.75)   # s, end of the stimulus
WIN_RUN     = (-0.5, 0.75)  # s, running speed of a trial
RUN_THR     = 2             # cm/s
STILL_THR   = 0.5           # cm/s
SACC_MIN_AMP = 1            # px
STIM_DUR    = 0.75          # s
clr_still, clr_run = 'grey', 'k'

def win(w):
    return (t >= w[0]) & (t < w[1])

def stim_patch(ax):
    ax.axvspan(0, STIM_DUR, color='grey', alpha=0.12, linewidth=0)

def motion_fit(d, dirs):
    """Least-squares fit of d = a + b_az sin(theta) + b_el cos(theta) over trials (or direction means); NaN-safe."""
    ok  = np.isfinite(d)
    th  = np.deg2rad(dirs[ok])
    X   = np.c_[np.ones(ok.sum()), np.sin(th), np.cos(th)]
    return np.linalg.lstsq(X, d[ok], rcond=None)[0]        # a, b_az, b_el

#%% Per session: baseline-subtracted traces, displacement per trial, running class
for r in R:
    for k in ['x', 'y']:
        r['d' + k + '_trace'] = r[k] - np.nanmean(r[k][:, win(WIN_BASE)], axis=1, keepdims=True)
        r['d' + k]            = np.nanmean(r['d' + k + '_trace'][:, win(WIN_LATE)], axis=1)
    run             = np.nanmean(r['run'][:, win(WIN_RUN)], axis=1)
    r['running']    = run > RUN_THR
    r['still']      = run < STILL_THR
    # trials with a saccade between the start of the baseline and the end of the measurement window
    if np.isfinite(r['sacc_thr']):
        big     = np.hypot(r['sacc_dx'], r['sacc_dy']) >= SACC_MIN_AMP
        st      = r['sacc_t'][big]
        rel     = st[None, :] - r['onset'][:, None]
        r['has_sacc'] = np.any((rel >= WIN_BASE[0]) & (rel < WIN_LATE[1]), axis=1)
    else:
        r['has_sacc'] = np.full(len(r['onset']), np.nan)
ids = [str(r['session_id']) for r in R]
iex = ids.index(example)
print('%d sessions with pupil tracking; running trials (> %g cm/s): %s %%' %
      (nses, RUN_THR, ', '.join('%.0f' % (100 * r['running'].mean()) for r in R)))

#%% Figure 1: example session, individual trials and mean, pupil x and y, for the four cardinal directions
cardinal    = [0, 90, 180, 270]
names       = {0: 'up', 90: 'right', 180: 'down', 270: 'left'}
rng         = np.random.default_rng(0)
r           = R[iex]
fig, axes   = plt.subplots(2, 4, figsize=panel_figsize(4, 2), sharex=True, sharey='row')
for ic, d in enumerate(cardinal):
    idx = np.where(r['direction'] == d)[0]
    sub = rng.choice(idx, size=min(40, len(idx)), replace=False)
    clr = clrs_dir[list(directions).index(d)]
    for irow, k in enumerate(['x', 'y']):
        ax  = axes[irow, ic]
        stim_patch(ax)
        ax.plot(t, r['d%s_trace' % k][sub].T, color='grey', lw=0.3, alpha=0.5)
        ax.plot(t, np.nanmean(r['d%s_trace' % k][idx], axis=0), color='k', lw=1)
        ax.axhline(0, color='k', lw=0.4, ls=':')
        if irow == 0:
            ax.set_title('%d$\\degree$ (%s), n=%d' % (d, names[d], len(idx)))
        if ic == 0:
            ax.set_ylabel('$\\Delta$ pupil %s (px)' % k)
        if irow == 1:
            ax.set_xlabel('Time from stimulus onset (s)')
for ax in axes[0]:
    ax.set_ylim(-3, 3)
for ax in axes[1]:
    ax.set_ylim(-3, 3)
fig.suptitle('%s: 40 random trials (grey) and mean (black); shaded: stimulus' % example, fontsize=6)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Eye_trials_cardinal_%s' % example)

#%% Figure 2: mean traces per direction, example session and mean over sessions
fig, axes = plt.subplots(2, 2, figsize=panel_figsize(2, 2), sharex=True)
for icol, (title, rs) in enumerate([(example, [R[iex]]), ('mean of %d sessions' % nses, R)]):
    for irow, k in enumerate(['x', 'y']):
        ax = axes[irow, icol]
        stim_patch(ax)
        for idr, d in enumerate(directions):
            M = np.array([np.nanmean(q['d%s_trace' % k][q['direction'] == d], axis=0) for q in rs])
            ax.plot(t, np.nanmean(M, axis=0), color=clrs_dir[idr], lw=0.8)
        ax.axhline(0, color='k', lw=0.4, ls=':')
        ax.set_title(title if irow == 0 else '')
        ax.set_ylabel('$\\Delta$ pupil %s (px)' % k)
        if irow == 1:
            ax.set_xlabel('Time from stimulus onset (s)')
sm = plt.cm.ScalarMappable(cmap='twilight', norm=plt.Normalize(0, 360))
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout(rect=(0, 0, 0.84, 1))                 # room for the colorbar on the right
cax = fig.add_axes([0.87, 0.3, 0.025, 0.4])
fig.colorbar(sm, cax=cax, label='Direction (deg)\n0 up, 90 right', ticks=[0, 90, 180, 270])
my_savefig(fig, savedir, 'Eye_mean_traces_per_direction')

#%% Figure 3: displacement per direction (tuning curves) and the motion-vector fit, per session
rows = []
fig, axes = plt.subplots(1, 3, figsize=panel_figsize(3, 1))
D = {k: np.array([[np.nanmean(q['d' + k][q['direction'] == d]) for d in directions] for q in R]) for k in ['x', 'y']}
for ik, k in enumerate(['x', 'y']):
    ax = axes[ik]
    ax.plot(directions, D[k].T, color='grey', lw=0.4, alpha=0.6)
    shaded_error(directions, D[k], error='sem', ax=ax, color='k')
    ax.scatter(directions, np.nanmean(D[k], axis=0), s=10, c=clrs_dir, edgecolors='k', linewidths=0.3, zorder=4)
    ax.axhline(0, color='k', lw=0.4, ls=':')
    ax.set_xticks([0, 90, 180, 270])
    ax.set_xlabel('Grating direction (deg)')
    ax.set_ylabel('$\\Delta$ pupil %s (px)\n(0.5-0.75 s - baseline)' % k)
for q, i in zip(R, range(nses)):
    fx, fy = motion_fit(q['dx'], q['direction']), motion_fit(q['dy'], q['direction'])
    rows.append(dict(session_id=ids[i], fs=float(q['fs']), x_az=fx[1], x_el=fx[2], y_az=fy[1], y_el=fy[2]))
fitdf = pd.DataFrame(rows)
for ik, k in enumerate(['x', 'y']):
    p_az, p_el = wilcoxon(fitdf['%s_az' % k])[1], wilcoxon(fitdf['%s_el' % k])[1]
    axes[ik].set_title('pupil %s\nb_az %.2f (%s), b_el %.2f (%s)'
                       % (k, fitdf['%s_az' % k].mean(), format_pval(p_az), fitdf['%s_el' % k].mean(), format_pval(p_el)),
                       fontsize=5)
# Panel 3: displacement vectors (x, y) per direction (mean over sessions) vs the stimulus motion direction
ax = axes[2]
mx, my = np.nanmean(D['x'], axis=0), np.nanmean(D['y'], axis=0)
for idr, d in enumerate(directions):
    ax.annotate('', xy=(mx[idr], my[idr]), xytext=(0, 0),
                arrowprops=dict(arrowstyle='-|>', color=clrs_dir[idr], lw=0.8, mutation_scale=5))
    ax.plot([], [], color=clrs_dir[idr], lw=1, label='%g$\\degree$' % d)
ax.legend(title='Direction\n(0 up, 90 right)', frameon=False, fontsize=4, title_fontsize=5, ncol=2,
          loc='upper left', bbox_to_anchor=(1.02, 1), handlelength=1, columnspacing=0.8)
lim = 1.2 * np.max(np.abs(np.r_[mx, my]))
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_aspect('equal')
ax.axhline(0, color='k', lw=0.3)
ax.axvline(0, color='k', lw=0.3)
ax.set_xlabel('$\\Delta$ pupil x (px)')
ax.set_ylabel('$\\Delta$ pupil y (px)')
ax.set_title('mean displacement per direction', fontsize=5)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Eye_displacement_per_direction')
fitdf.to_csv(os.path.join(savedir, 'Eye_motion_fit_per_session.csv'), index=False)
print('\nEye displacement per unit stimulus motion (px), per session (d = a + b_az sin + b_el cos):')
print(fitdf.round(3).to_string(index=False))
for k in ['x', 'y']:
    for c in ['az', 'el']:
        v = fitdf['%s_%s' % (k, c)]
        print('  pupil %s, b_%s: %.3f +- %.3f px, %d/%d sessions > 0, Wilcoxon %s'
              % (k, c, v.mean(), v.sem(), np.sum(v > 0), len(v), format_pval(wilcoxon(v)[1])))

#%% Figure 4: time course of the horizontal following: rightward - leftward directions (pupil x and y)
right   = (directions > 0) & (directions < 180)
left    = directions > 180
fig, axes = plt.subplots(1, 2, figsize=panel_figsize(2, 1), sharey=True)
for ik, k in enumerate(['x', 'y']):
    ax = axes[ik]
    stim_patch(ax)
    M = np.array([np.nanmean(q['d%s_trace' % k][np.isin(q['direction'], directions[right])], axis=0)
                  - np.nanmean(q['d%s_trace' % k][np.isin(q['direction'], directions[left])], axis=0) for q in R])
    ax.plot(t, M.T, color='grey', lw=0.4, alpha=0.6)
    shaded_error(t, M, error='sem', ax=ax, color='k')
    ax.axhline(0, color='k', lw=0.4, ls=':')
    ax.set_xlabel('Time from stimulus onset (s)')
    ax.set_ylabel('$\\Delta$ pupil %s (px)\nrightward - leftward motion' % k)
    ax.set_title('pupil %s (n=%d sessions)' % (k, nses))
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Eye_right_minus_left_timecourse')

#%% Figure 5: running vs still trials: horizontal following (b_az of pupil x), its time course, and eye position spread
min_trials = 100        # per class and session
rs_rows = []
for q, sid in zip(R, ids):
    row = dict(session_id=sid, n_run=int(q['running'].sum()), n_still=int(q['still'].sum()))
    for cl in ['running', 'still']:
        m = q[cl]
        if m.sum() >= min_trials:
            row['x_az_' + cl] = motion_fit(q['dx'][m], q['direction'][m])[1]
            row['sd_x_' + cl] = np.nanstd(q['x'][m][:, win(WIN_BASE)].mean(1))     # spread of baseline position
            row['sd_y_' + cl] = np.nanstd(q['y'][m][:, win(WIN_BASE)].mean(1))
            row['rl_' + cl]   = (np.nanmean(q['dx_trace'][m & np.isin(q['direction'], directions[right])], axis=0)
                                 - np.nanmean(q['dx_trace'][m & np.isin(q['direction'], directions[left])], axis=0))
    rs_rows.append(row)
rsdf = pd.DataFrame(rs_rows)
both = rsdf.dropna(subset=['x_az_running', 'x_az_still'])

fig, axes = plt.subplots(1, 3, figsize=panel_figsize(3, 1))
ax = axes[0]
ax.plot([0, 1], both[['x_az_still', 'x_az_running']].to_numpy().T, color='grey', lw=0.5)
for i, (c, clr) in enumerate([('x_az_still', clr_still), ('x_az_running', clr_run)]):
    ax.scatter(np.full(len(both), i), both[c], s=8, color=clr, zorder=3)
p = wilcoxon(both['x_az_running'], both['x_az_still'])[1] if len(both) > 1 else np.nan
ax.set_xticks([0, 1], labels=['still', 'running'])
ax.set_xlim(-0.5, 1.5)
ax.axhline(0, color='k', lw=0.4, ls=':')
ax.set_ylabel('Horizontal following, pupil x b_az (px)')
ax.set_title('%s (n=%d sessions)' % (format_pval(p), len(both)))
ax = axes[1]
stim_patch(ax)
for cl, clr in [('still', clr_still), ('running', clr_run)]:
    M = np.array([v for v in both['rl_' + cl]])
    shaded_error(t, M, error='sem', ax=ax, color=clr)
    ax.plot([], [], color=clr, label=cl)
ax.axhline(0, color='k', lw=0.4, ls=':')
ax.set_xlabel('Time from stimulus onset (s)')
ax.set_ylabel('$\\Delta$ pupil x (px)\nrightward - leftward')
ax.legend(frameon=False, fontsize=5)
ax = axes[2]
for i, k in enumerate(['x', 'y']):
    for j, (cl, clr) in enumerate([('still', clr_still), ('running', clr_run)]):
        v = both['sd_%s_%s' % (k, cl)]
        ax.scatter(np.full(len(v), 2 * i + j), v, s=8, color=clr)
    ax.plot([2 * i, 2 * i + 1], both[['sd_%s_still' % k, 'sd_%s_running' % k]].to_numpy().T, color='grey', lw=0.5)
    pk = wilcoxon(both['sd_%s_running' % k], both['sd_%s_still' % k])[1] if len(both) > 1 else np.nan
    ax.text(2 * i + 0.5, 1.02, format_pval(pk), transform=ax.get_xaxis_transform(), ha='center', fontsize=5)
ax.set_xticks([0, 1, 2, 3], labels=['x still', 'x run', 'y still', 'y run'])
ax.set_ylabel('SD of pupil position\nbetween trials (px)')
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Eye_running_vs_still')
print('\nRunning vs still (sessions with >= %d trials in both, n=%d):' % (min_trials, len(both)))
for c in ['x_az', 'sd_x', 'sd_y']:
    print('  %-5s still %.3f, running %.3f, Wilcoxon %s'
          % (c, both[c + '_still'].mean(), both[c + '_running'].mean(),
             format_pval(wilcoxon(both[c + '_running'], both[c + '_still'])[1])))

#%% Figure 6: 2D occupancy of the pupil position (all video frames, relative to the session median), still vs running
edges   = np.arange(-8, 8 + 1e-9, 0.25)     # px
H       = {cl: [] for cl in ['all', 'still', 'running']}
for q in R:
    fx, fy  = q['frame_x'] - np.nanmedian(q['frame_x']), q['frame_y'] - np.nanmedian(q['frame_y'])
    fr      = q['frame_run']
    for cl, m in [('all', np.ones(len(fx), bool)), ('still', fr < STILL_THR), ('running', fr > RUN_THR)]:
        ok  = m & np.isfinite(fx) & np.isfinite(fy)
        h   = np.histogram2d(fx[ok], fy[ok], bins=[edges, edges])[0]
        H[cl].append(h / max(h.sum(), 1))
fig, axes = plt.subplots(1, 4, figsize=panel_figsize(4, 1))
ext = [edges[0], edges[-1], edges[0], edges[-1]]
for ax, cl in zip(axes[:3], ['all', 'still', 'running']):
    M = gaussian_filter(np.nanmean(H[cl], axis=0), 1)
    ax.imshow(np.log10(M.T + 1e-6), origin='lower', extent=ext, cmap='magma', vmin=-5)
    ax.set_title('%s frames (mean of %d sessions)' % (cl, nses), fontsize=5)
    ax.set_xlabel('Pupil x - median (px)')
    ax.set_ylabel('Pupil y - median (px)')
    ax.axhline(0, color='w', lw=0.3)
    ax.axvline(0, color='w', lw=0.3)
ax = axes[3]
sdx = [np.nanstd(q['frame_x']) for q in R]
sdy = [np.nanstd(q['frame_y']) for q in R]
ax.scatter(sdx, sdy, s=8, color='k')
mx_ = max(max(sdx), max(sdy)) * 1.1
ax.plot([0, mx_], [0, mx_], color='grey', lw=0.5, ls=':')
ax.set_xlim(0, mx_)
ax.set_ylim(0, mx_)
ax.set_xlabel('SD pupil x (px)')
ax.set_ylabel('SD pupil y (px)')
ax.set_title('per session: x vs y spread\n%s' % format_pval(wilcoxon(sdx, sdy)[1]), fontsize=5)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Eye_position_occupancy_2D')

#%% Figure 7: saccades: rate around stimulus onset, direction distribution, and direction vs stimulus motion
SR          = [q for q in R if np.isfinite(q['sacc_thr'])]
bins_s      = np.arange(-1.0, 1.75 + 1e-9, 0.05)
rate, sdir, sacc_rows = [], [], []
for q in SR:
    big     = np.hypot(q['sacc_dx'], q['sacc_dy']) >= SACC_MIN_AMP
    st, sdx_, sdy_ = q['sacc_t'][big], q['sacc_dx'][big], q['sacc_dy'][big]
    rel     = st[None, :] - q['onset'][:, None]
    cnt     = np.array([np.histogram(rel[i][(rel[i] >= bins_s[0]) & (rel[i] < bins_s[-1])], bins_s)[0]
                        for i in range(len(q['onset']))])
    rate.append(cnt.mean(0) / np.diff(bins_s))
    # horizontal saccade component during the stimulus, per stimulus direction
    itr, isac = np.where((rel >= 0.1) & (rel < STIM_DUR + 0.1))
    dirs_s  = q['direction'][itr]
    sacc_rows.append(dict(session_id=str(q['session_id']),
                          rate_total=len(st) / (q['frame_ts'][-1] - q['frame_ts'][0]),
                          dx_right=np.nanmean(sdx_[isac][np.isin(dirs_s, directions[right])]),
                          dx_left=np.nanmean(sdx_[isac][np.isin(dirs_s, directions[left])]),
                          n_right=np.isin(dirs_s, directions[right]).sum(), n_left=np.isin(dirs_s, directions[left]).sum()))
    sdir.append(np.arctan2(sdy_, sdx_))
saccdf = pd.DataFrame(sacc_rows)
fig = plt.figure(figsize=panel_figsize(3, 1))
ax  = fig.add_subplot(1, 3, 1)
stim_patch(ax)
bc  = bins_s[:-1] + np.diff(bins_s) / 2
shaded_error(bc, np.array(rate), error='sem', ax=ax, color='k')
ax.set_xlabel('Time from stimulus onset (s)')
ax.set_ylabel('Saccade rate (/s)')
ax.set_title('n=%d sessions (>= 14 Hz video)' % len(SR), fontsize=5)
ax  = fig.add_subplot(1, 3, 2, projection='polar')
hb  = np.linspace(-np.pi, np.pi, 25)
Hs  = np.array([np.histogram(s, hb)[0] / max(len(s), 1) for s in sdir])
ax.bar(hb[:-1] + np.diff(hb) / 2, Hs.mean(0), width=np.diff(hb), color='grey', edgecolor='k', linewidth=0.3)
ax.set_title('saccade direction in camera\ncoordinates (0 = +x, 90 = +y)', fontsize=5)
ax.set_yticklabels([])
ax  = fig.add_subplot(1, 3, 3)
ax.plot([0, 1], saccdf[['dx_left', 'dx_right']].to_numpy().T, color='grey', lw=0.5)
ax.scatter(np.zeros(len(saccdf)), saccdf['dx_left'], s=8, color='k')
ax.scatter(np.ones(len(saccdf)), saccdf['dx_right'], s=8, color='k')
ps  = wilcoxon(saccdf['dx_right'], saccdf['dx_left'])[1]
ax.axhline(0, color='k', lw=0.4, ls=':')
ax.set_xticks([0, 1], labels=['leftward', 'rightward'])
ax.set_xlim(-0.5, 1.5)
ax.set_xlabel('Stimulus motion')
ax.set_ylabel('Mean saccade $\\Delta$x during stimulus (px)')
ax.set_title(format_pval(ps), fontsize=5)
for a_ in [fig.axes[0], fig.axes[2]]:      # not the polar axis
    sns.despine(ax=a_, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Eye_saccades')
saccdf.to_csv(os.path.join(savedir, 'Eye_saccades_per_session.csv'), index=False)
print('\nSaccades (amplitude >= %g px), %d sessions: rate %.2f +- %.2f /s; horizontal component during the stimulus: '
      'leftward motion %.2f, rightward motion %.2f px (Wilcoxon %s)'
      % (SACC_MIN_AMP, len(saccdf), saccdf['rate_total'].mean(), saccdf['rate_total'].sem(), saccdf['dx_left'].mean(),
         saccdf['dx_right'].mean(), format_pval(ps)))

#%% Figure 8: slow phase only: displacement per direction on trials without a saccade (baseline to end of window)
fig, ax = plt.subplots(1, 1, figsize=panel_figsize(1, 1))
Dn  = np.array([[np.nanmean(q['dx'][(q['direction'] == d) & (q['has_sacc'] == 0)]) for d in directions] for q in SR])
Da  = np.array([[np.nanmean(q['dx'][q['direction'] == d]) for d in directions] for q in SR])
shaded_error(directions, Da, error='sem', ax=ax, color='grey')
shaded_error(directions, Dn, error='sem', ax=ax, color='k')
ax.plot([], [], color='grey', label='all trials')
ax.plot([], [], color='k', label='no saccade')
ax.axhline(0, color='k', lw=0.4, ls=':')
ax.set_xticks([0, 90, 180, 270])
ax.set_xlabel('Grating direction (deg)')
ax.set_ylabel('$\\Delta$ pupil x (px)')
ax.legend(frameon=False, fontsize=5)
b_n = [motion_fit(q['dx'][q['has_sacc'] == 0], q['direction'][q['has_sacc'] == 0])[1] for q in SR]
b_a = [motion_fit(q['dx'], q['direction'])[1] for q in SR]
ax.set_title('b_az: all %.2f, no saccade %.2f px (%s)' % (np.mean(b_a), np.mean(b_n), format_pval(wilcoxon(b_n, b_a)[1])),
             fontsize=5)
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Eye_slowphase_no_saccade')
print('Horizontal following b_az (pupil x): all trials %.3f, trials without saccade %.3f px (n=%d, Wilcoxon %s)'
      % (np.mean(b_a), np.mean(b_n), len(SR), format_pval(wilcoxon(b_n, b_a)[1])))

# %%
#%% Figure 9: running vs still, split into slow phase and saccades (optokinetic nystagmus)
# Per session and class: rightward - leftward motion of (1) the net displacement (all trials), (2) the displacement on
# trials without a saccade (slow phase), (3) the summed horizontal saccade displacement per trial (quick phases),
# saccades with onset -0.25-0.75 s. Sessions with >= 14 Hz video and >= min_trials trials per class.
comp_rows = []
for q in SR:
    big     = np.hypot(q['sacc_dx'], q['sacc_dy']) >= SACC_MIN_AMP
    rel     = q['sacc_t'][big][None, :] - q['onset'][:, None]
    insac   = (rel >= WIN_BASE[0]) & (rel < WIN_LATE[1])
    sdx_tr  = (insac * q['sacc_dx'][big][None, :]).sum(1)
    R_, L_  = np.isin(q['direction'], directions[right]), np.isin(q['direction'], directions[left])
    row     = dict(session_id=str(q['session_id']))
    for cl in ['still', 'running']:
        m = q[cl]
        if m.sum() < min_trials:
            row = None
            break
        ns = m & (insac.sum(1) == 0)
        row.update({'net_' + cl: np.nanmean(q['dx'][m & R_]) - np.nanmean(q['dx'][m & L_]),
                    'slow_' + cl: np.nanmean(q['dx'][ns & R_]) - np.nanmean(q['dx'][ns & L_]),
                    'sacc_' + cl: sdx_tr[m & R_].mean() - sdx_tr[m & L_].mean(),
                    'nsacc_' + cl: insac[m].sum(1).mean()})
    if row is not None:
        comp_rows.append(row)
compdf = pd.DataFrame(comp_rows)
fig, axes = plt.subplots(1, 3, figsize=panel_figsize(3, 1), sharey=True)
for ax, (c, lab) in zip(axes, [('net', 'net displacement'), ('slow', 'slow phase\n(trials without saccade)'),
                               ('sacc', 'saccades\n(summed $\\Delta$x per trial)')]):
    ax.plot([0, 1], compdf[[c + '_still', c + '_running']].to_numpy().T, color='grey', lw=0.5)
    ax.scatter(np.zeros(len(compdf)), compdf[c + '_still'], s=8, color=clr_still, zorder=3)
    ax.scatter(np.ones(len(compdf)), compdf[c + '_running'], s=8, color=clr_run, zorder=3)
    ax.axhline(0, color='k', lw=0.4, ls=':')
    p = wilcoxon(compdf[c + '_running'], compdf[c + '_still'])[1]
    ax.set_title('%s\n%s (n=%d)' % (lab, format_pval(p), len(compdf)), fontsize=5)
    ax.set_xticks([0, 1], labels=['still', 'running'])
    ax.set_xlim(-0.5, 1.5)
axes[0].set_ylabel('$\\Delta$ pupil x (px)\nrightward - leftward motion')
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'Eye_running_slowphase_saccades')
compdf.to_csv(os.path.join(savedir, 'Eye_running_slowphase_saccades.csv'), index=False)
print('\nRightward - leftward motion, pupil x (px), mean over %d sessions (still / running, Wilcoxon):' % len(compdf))
for c in ['net', 'slow', 'sacc', 'nsacc']:
    print('  %-5s still %.2f, running %.2f, %s' % (c, compdf[c + '_still'].mean(), compdf[c + '_running'].mean(),
                                                   format_pval(wilcoxon(compdf[c + '_running'], compdf[c + '_still'])[1])))

# %%
