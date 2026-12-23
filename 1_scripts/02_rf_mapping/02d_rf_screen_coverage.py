"""
Where on the screen were the receptive fields of V1 and PM neurons sampled, and how much do the two areas overlap?
Groundwork for the 2D (rotated) delta RF maps: V1-PM pairs with matched RFs only exist where both areas sample the
same part of visual space.
- RFs (1-sigma ellipses of the sparse-noise Gaussian fit, F) on the screen for an example session and for every session.
- Density of RF centers on the screen for V1 and PM across all sessions, and their overlap.
Screen coordinates: azimuth -135 to 135 deg (+ = right), elevation -16.7 to 50.2 deg (+ = up); dashed lines at
+-45 deg are the screen borders. RF centers were moved here from 02a_quantification_RF.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.ndimage import gaussian_filter

from rfgeometry.loaddata.session_info import filter_sessions
from rfgeometry.loaddata.datasets import exclude_sessions
from rfgeometry.utils.rf_lib import plot_rf_screen
from rfgeometry.utils.params import params
from rfgeometry.utils.plot_lib import *  # shared colors and styling
from rfgeometry.paths import pipeline_dir

savedir = pipeline_dir('02d_rf_screen_coverage', 'out')

#%% Load celldata of all GR and GN sessions with RF mapping (same selection as the datasets, 01a; as in 02c):
sessions = []
for protocol in ['GR', 'GN']:
    ses_p, _    = filter_sessions(protocols=protocol, filter_areas=params['areas'], session_rf=True)
    ses_p, _    = exclude_sessions(ses_p, params['exclude_sessions_drift'])
    sessions   += [s for s in ses_p if s.session_id not in [t.session_id for t in sessions]]  # GR first if both
nSessions = len(sessions)

#%% RF fit version: celldata.csv holds v1 in rf_*_<signal> and v2 (locate_rf_v2) in rf_*_<signal>_v2. Use v2 under
# the standard names, as 01a's apply_rf_v2 does (as in 02c).
RF_VERSION = 'v2'   # 'v1' or 'v2'
rftag = params['rf_type'] + ('_v2' if RF_VERSION == 'v2' else '')   # in output names: v1 outputs keep the old names
if RF_VERSION == 'v2':
    for ses in sessions:
        cd     = ses.celldata
        v2cols = [c for c in cd.columns if c.startswith('rf_') and c.endswith('_v2')]
        assert 'rf_r2_%s_v2' % params['rf_type'] in v2cols and cd['rf_r2_%s_v2' % params['rf_type']].notna().any(), \
            '%s has no v2 RF fit: run 00b with locate_rf_v2' % ses.session_id
        ses.celldata = cd.drop(columns=[c[:-3] for c in v2cols if c[:-3] in cd]).rename(
            columns={c: c[:-3] for c in v2cols})

clrs_areas  = get_clr_areas(params['areas'])

#%% Per session: number of good RFs, median RF center and median RF size (geometric mean sigma) per area:
rows = []
for ses in sessions:
    cd = ses.celldata
    for area in params['areas']:
        g = cd[(cd['roi_name'] == area) & (cd['rf_r2_' + params['rf_type']] > params['r2_thr'])]
        rows.append(dict(session_id=ses.session_id, RF_blockdeg=ses.sessiondata['RF_blockdeg'][0], area=area,
                         n=len(g), frac=len(g) / np.sum(cd['roi_name'] == area),
                         az=g['rf_az_' + params['rf_type']].median(), el=g['rf_el_' + params['rf_type']].median(),
                         sigma=np.sqrt(g['rf_sx_' + params['rf_type']] * g['rf_sy_' + params['rf_type']]).median()))
ses_rf = pd.DataFrame(rows).pivot(index=['session_id', 'RF_blockdeg'], columns='area',
                                  values=['n', 'frac', 'az', 'el', 'sigma'])
ses_rf['dcenter']  = np.sqrt((ses_rf[('az', 'V1')] - ses_rf[('az', 'PM')])**2
                             + (ses_rf[('el', 'V1')] - ses_rf[('el', 'PM')])**2)   # deg, V1 vs PM median center
ses_rf['PM/V1 size'] = ses_rf[('sigma', 'PM')] / ses_rf[('sigma', 'V1')]
print(ses_rf.round(2).sort_values(('n', 'PM'), ascending=False).to_string())

#%% Example session: many good RFs in both params['areas'], V1 and PM sampling the same part of the screen (median RF
# centers ~15 deg apart), PM RFs clearly larger (PM/V1 sigma 1.27), 5 deg sparse-noise blocks:
example_session = 'LPE10885_2023_10_19'
ises = [ses.session_id for ses in sessions].index(example_session)
fig, ax = plt.subplots(1, 1, figsize=panel_figsize(2, 1))
plot_rf_screen(sessions[ises].celldata, r2_thr=params['r2_thr'], rf_type=params['rf_type'], ax=ax, areas=params['areas'][::-1])  # PM below V1
ax.set_title('%s (%s, r$^2$ > %.1f)' % (example_session, rftag, params['r2_thr']))
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'RF_screen_example_%s_%s' % (example_session, rftag))

#%% RFs on the screen for every session:
params['r2_thr'] = 0.2

for ses in sessions:
    fig, ax = plt.subplots(1, 1, figsize=panel_figsize(2, 1))
    plot_rf_screen(ses.celldata, r2_thr=params['r2_thr'], rf_type=params['rf_type'], ax=ax, areas=params['areas'][::-1])  # PM below V1
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout()
    my_savefig(fig, os.path.join(savedir, 'RF_screen_sessions'), 'RF_screen_%s_%s' % (ses.session_id, rftag))
    plt.close(fig)

#%% Density of RF centers on the screen across all sessions (neurons pooled, each neuron counted once):
celldata = pd.concat([ses.celldata for ses in sessions])
celldata = celldata.drop_duplicates(subset='cell_id', keep='first').reset_index(drop=True)
celldata = celldata[celldata['rf_r2_' + params['rf_type']] > params['r2_thr']]

binres      = 2.5   # deg, bin size of the RF center histogram
smooth_sd   = 5     # deg, gaussian smoothing of the density (display)
az_edges    = np.arange(-135, 135 + binres, binres)
el_edges    = np.arange(-16.7, 50.2 + binres, binres)
extent      = [az_edges[0], az_edges[-1], el_edges[0], el_edges[-1]]

density = {}
for area in params['areas']:
    g = celldata[celldata['roi_name'] == area]
    H, _, _ = np.histogram2d(g['rf_az_' + params['rf_type']], g['rf_el_' + params['rf_type']], bins=[az_edges, el_edges])
    H = gaussian_filter(H, sigma=smooth_sd / binres)
    density[area] = H / (H.sum() * binres**2)    # probability density per deg^2

cmaps = {'V1': sns.light_palette(clrs_areas[0], as_cmap=True), 'PM': sns.light_palette(clrs_areas[1], as_cmap=True)}
vmax  = np.max([density[area].max() for area in params['areas']])

fig, axes = plt.subplots(len(params['areas']) + 1, 1, figsize=panel_figsize(2, len(params['areas']) + 1))
for iarea, area in enumerate(params['areas']):
    ax = axes[iarea]
    im = ax.imshow(density[area].T, origin='lower', extent=extent, cmap=cmaps[area], vmin=0, vmax=vmax,
                   aspect='equal')
    ax.set_title('%s (n = %d neurons, %d sessions)' % (area, np.sum(celldata['roi_name'] == area), nSessions))
    fig.colorbar(im, ax=ax, label='Density (deg$^{-2}$)', shrink=0.6)

# Overlap: contours enclosing 50% and 75% of each area's RF centers (90% mostly follows the sparse PM outliers)
def density_levels(D, fracs):
    """Density values whose super-level sets enclose the given fractions of the total mass."""
    d = np.sort(D.ravel())[::-1]
    c = np.cumsum(d) / d.sum()
    return np.sort([d[np.searchsorted(c, f)] for f in fracs])

ax = axes[-1]
for iarea, area in enumerate(params['areas']):
    ax.contour(density[area].T, levels=density_levels(density[area], [0.75, 0.5]), extent=extent,
               colors=[clrs_areas[iarea]], linestyles=['--', '-'], linewidths=0.8)
ax.set_aspect('equal')
ax.set_title('Overlap (contours: 50%, 75% of RF centers)')
ax.legend([plt.Line2D([0], [0], color=c) for c in clrs_areas], params['areas'], loc='upper left', frameon=False)

for ax in axes:
    ax.axvline(x=45, color='black', linestyle=':', linewidth=0.5)
    ax.axvline(x=-45, color='black', linestyle=':', linewidth=0.5)
    ax.set_xlim([-135, 135])
    ax.set_ylim([-16.7, 50.2])
    ax.set_xlabel('Azimuth (deg)')
    ax.set_ylabel('Elevation (deg)')
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'RF_center_density_V1_PM_%s' % rftag)

# Fraction of each area's RF centers that fall within the other area's 75% contour (sampling overlap):
for iarea, area in enumerate(params['areas']):
    other   = params['areas'][1 - iarea]
    lvl     = density_levels(density[other], [0.75])[0]
    g       = celldata[celldata['roi_name'] == area]
    iaz     = np.clip(np.digitize(g['rf_az_' + params['rf_type']], az_edges) - 1, 0, len(az_edges) - 2)
    iel     = np.clip(np.digitize(g['rf_el_' + params['rf_type']], el_edges) - 1, 0, len(el_edges) - 2)
    print('%.0f%% of %s RF centers lie within the 75%% region of %s RF centers'
          % (100 * np.mean(density[other][iaz, iel] >= lvl), area, other))

#%% Distributions of the pairwise RF differences per area pair, per session (mean +- SEM across sessions):
# delta = target RF - source RF (signed for azimuth and elevation; V1-PM: PM minus V1), delta RF = euclidean distance.
areapairs   = ['V1-V1', 'PM-PM', 'V1-PM']
clrs_pairs  = get_clr_area_pairs(areapairs)
deltas      = ['az', 'el', 'rf']
bins        = {'az': np.arange(-150, 152.5, 5), 'el': np.arange(-60, 62.5, 2.5), 'rf': np.arange(0, 152.5, 2.5)}
labels      = {'az': '$\\Delta$ azimuth (deg)', 'el': '$\\Delta$ elevation (deg)', 'rf': '$\\Delta$ RF (deg)'}

hists = {d: np.full((nSessions, len(areapairs), len(bins[d]) - 1), np.nan) for d in deltas}
for ises, ses in enumerate(sessions):
    cd   = ses.celldata.drop_duplicates(subset='cell_id', keep='first')   # GR/GN same-day duplicates
    good = cd[cd['rf_r2_' + params['rf_type']] > params['r2_thr']]
    for ipair, areapair in enumerate(areapairs):
        source, target = areapair.split('-')
        src = good[good['roi_name'] == source]
        tgt = good[good['roi_name'] == target]
        if len(src) < 2 or len(tgt) < 2:
            continue
        daz = tgt['rf_az_' + params['rf_type']].to_numpy()[None, :] - src['rf_az_' + params['rf_type']].to_numpy()[:, None]
        delv = tgt['rf_el_' + params['rf_type']].to_numpy()[None, :] - src['rf_el_' + params['rf_type']].to_numpy()[:, None]
        if source == target:    # each unordered pair once, no self-pairs
            iu      = np.triu_indices(len(src), k=1)
            daz, delv = daz[iu], delv[iu]
        daz, delv = daz.ravel(), delv.ravel()
        vals = {'az': daz, 'el': delv, 'rf': np.sqrt(daz**2 + delv**2)}
        for d in deltas:
            hists[d][ises, ipair], _ = np.histogram(vals[d], bins=bins[d], density=True)

fig, axes = plt.subplots(1, len(deltas), figsize=panel_figsize(len(deltas), 1))
for idelta, d in enumerate(deltas):
    ax      = axes[idelta]
    centers = (bins[d][:-1] + bins[d][1:]) / 2
    for ipair, areapair in enumerate(areapairs):
        nses = np.sum(~np.isnan(hists[d][:, ipair, 0]))
        shaded_error(centers, hists[d][:, ipair], ax=ax, error='sem', color=clrs_pairs[ipair],
                     label='%s (%d ses)' % (areapair, nses))
    if d != 'rf':
        ax.axvline(0, color='k', linestyle=':', linewidth=0.5)
    ax.set_xlim([bins[d][0], bins[d][-1]])
    ax.set_ylim(bottom=0)
    ax.set_xlabel(labels[d])
    ax.set_ylabel('Density')
axes[0].legend(frameon=False, loc='upper left')
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'DeltaRF_az_el_hist_areapairs_%s' % rftag)

#%% 2D density of delta RF (delta azimuth x delta elevation) per directed area pair, averaged over sessions:
# delta = target RF - source RF, not rotated. PM-V1 is the point mirror of V1-PM (V1 minus PM), shown for comparison
# with the directed maps. Each session's map is normalized to a probability density before averaging, so every
# session counts equally. Circles: the surround (params['deltarf_surround'], 20-50 deg). Reported per area pair: the
# fraction of pairs in the center (params['deltarf_center'], matched RFs) and in the surround.
areapairs_2d = ['V1-V1', 'PM-PM', 'V1-PM', 'PM-V1']
binres_d     = 5     # deg, bin size of the delta RF maps
daz_edges    = np.arange(-150, 150 + binres_d, binres_d)
del_edges    = np.arange(-60, 60 + binres_d, binres_d)
extent_d     = [daz_edges[0], daz_edges[-1], del_edges[0], del_edges[-1]]

dens_d      = np.full((nSessions, len(areapairs_2d), len(daz_edges) - 1, len(del_edges) - 1), np.nan)
in_range    = lambda x, rng: (x >= rng[0]) & (x <= rng[1])
frac_center = np.full((nSessions, len(areapairs_2d)), np.nan)   # fraction of pairs with delta RF in params['deltarf_center']
frac_surr   = np.full((nSessions, len(areapairs_2d)), np.nan)   # fraction of pairs with delta RF in params['deltarf_surround']
npairs      = np.zeros((nSessions, len(areapairs_2d)))
for ises, ses in enumerate(sessions):
    cd   = ses.celldata.drop_duplicates(subset='cell_id', keep='first')   # GR/GN same-day duplicates
    good = cd[cd['rf_r2_' + params['rf_type']] > params['r2_thr']]
    for ipair, areapair in enumerate(areapairs_2d):
        source, target = areapair.split('-')
        src = good[good['roi_name'] == source]
        tgt = good[good['roi_name'] == target]
        if len(src) < 2 or len(tgt) < 2:
            continue
        daz  = tgt['rf_az_' + params['rf_type']].to_numpy()[None, :] - src['rf_az_' + params['rf_type']].to_numpy()[:, None]
        delv = tgt['rf_el_' + params['rf_type']].to_numpy()[None, :] - src['rf_el_' + params['rf_type']].to_numpy()[:, None]
        if source == target:    # no self-pairs; both orders kept, so within-area maps are point-symmetric
            offdiag   = ~np.eye(len(src), dtype=bool)
            daz, delv = daz[offdiag], delv[offdiag]
        daz, delv = daz.ravel(), delv.ravel()
        H, _, _ = np.histogram2d(daz, delv, bins=[daz_edges, del_edges])
        dens_d[ises, ipair]      = H / (len(daz) * binres_d**2)   # density per deg^2 (pairs outside range included)
        drf = np.sqrt(daz**2 + delv**2)
        frac_center[ises, ipair] = np.mean(in_range(drf, params['deltarf_center']))
        frac_surr[ises, ipair]   = np.mean(in_range(drf, params['deltarf_surround']))
        npairs[ises, ipair]      = len(daz) if source != target else len(daz) / 2

dens_mean = np.nanmean(dens_d, axis=0)

clrs_pairs_2d = get_clr_area_pairs(areapairs_2d)
fig, axes = plt.subplots(2, 2, figsize=panel_figsize(4, 2))
for ipair, areapair in enumerate(areapairs_2d):
    ax   = axes.flat[ipair]
    D    = gaussian_filter(dens_mean[ipair], sigma=params['gaussian_sigma'])   # display smoothing
    im   = ax.imshow(D.T, origin='lower', extent=extent_d, aspect='equal',
                     cmap=sns.light_palette(clrs_pairs_2d[ipair], as_cmap=True), vmin=0)
    fig.colorbar(im, ax=ax, label='Density (deg$^{-2}$)', shrink=0.7)
    for r, ls in zip(params['deltarf_surround'], ['-', '--']):
        ax.add_patch(plt.Circle((0, 0), r, fill=False, color='k', linestyle=ls, linewidth=0.5))
    ax.axhline(0, color='grey', linewidth=0.3)
    ax.axvline(0, color='grey', linewidth=0.3)
    nses = np.sum(npairs[:, ipair] > 0)
    ax.set_title('%s: center %.0f%%, surround %.0f%%\n(%d ses, median %d pairs/ses)'
                 % (areapair, 100 * np.nanmean(frac_center[:, ipair]), 100 * np.nanmean(frac_surr[:, ipair]), nses,
                    np.median(npairs[npairs[:, ipair] > 0, ipair])))
    ax.set_xlabel('$\\Delta$ azimuth (deg)')
    ax.set_ylabel('$\\Delta$ elevation (deg)')
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'DeltaRF_2D_density_areapairs_%s' % rftag)

print('Fraction of pairs in the center (delta RF %g-%g deg) and surround (%g-%g deg), mean +- SEM over sessions:'
      % (params['deltarf_center'] + params['deltarf_surround']))
sem = lambda f: np.nanstd(f) / np.sqrt(np.sum(~np.isnan(f)))
for ipair, areapair in enumerate(areapairs_2d):
    fc, fs = frac_center[:, ipair], frac_surr[:, ipair]
    print('  %s: center %.1f +- %.1f %%, surround %.1f +- %.1f %%'
          % (areapair, 100 * np.nanmean(fc), 100 * sem(fc), 100 * np.nanmean(fs), 100 * sem(fs)))
