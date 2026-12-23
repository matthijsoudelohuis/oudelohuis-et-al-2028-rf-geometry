"""
Cortical magnification: relates the pairwise anatomical distance to the pairwise delta RF within V1 and within PM
for an example session, and across all GR and GN sessions (zero-intercept slope of delta RF on delta XY, in deg per
100 um). Pairwise distances (distmat_xy, distmat_rf) are loaded from 01b_run_pairwise.
"""

#%% ###################################################

import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from rfgeometry.loaddata.session_info import load_sessions,filter_sessions
from rfgeometry.loaddata.datasets import exclude_sessions
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.utils.rf_lib import *
from rfgeometry.utils.params import params
from rfgeometry.utils.plot_lib import * #get all the fixed color schemes

from rfgeometry.paths import pipeline_dir
savedir = pipeline_dir('02b_cortical_mag','out')

rf_type     = 'Fsmooth'  # local override of params['rf_type']: cortical magnification of the smoothed RFs
# rf_type     = 'Fsmooth_v2'  # local override of params['rf_type']: cortical magnification of the smoothed RFs
# params['rf_type'] = 'F_v2'
# params['r2_thr'] = 0.1

#%% ################### Loading the data ##############################
session_list        = np.array([['LPE09665','2023_03_21']])
sessions,nSessions = load_sessions(protocol = 'GR',session_list=session_list,filter_areas=params['areas'])

#Load delta RF and delta XY (sets distmat_xy, distmat_xyz, distmat_rf_<F/Fneu/Fsmooth>, delta_pref):
sessions    = load_pairwise(sessions, protocol='GR', corr_fields=[], rf_type=rf_type)

#%% 
session_list        = np.array([['LPE12013','2024_05_07']])
sessions,nSessions = load_sessions(protocol = 'GN',session_list=session_list,filter_areas=params['areas'])

#Load delta RF and delta XY (sets distmat_xy, distmat_xyz, distmat_rf_<F/Fneu/Fsmooth>, delta_pref):
sessions    = load_pairwise(sessions, protocol='GN', corr_fields=[], rf_type=rf_type)

#%% Show correlation between anatomical distance and delta receptive field distance for V1 and PM:
areapairs = ['V1-V1','PM-PM']
# fig = scatter_dXY_dRF(sessions[0],areapairs)

ses = sessions[0]
clrs_areapairs = get_clr_area_pairs(areapairs)
fig,axes = plt.subplots(1,len(areapairs),figsize=panel_figsize(len(areapairs),1))
for iap,areapair in enumerate(areapairs):
    ax = axes[iap]

    # Define function to filter neuronpairs based on area combination
    areafilter = filter_2d_areapair(ses,areapair)
    nanfilter  = ~np.isnan(ses.distmat_rf_Fsmooth) & ~np.isnan(ses.distmat_xy)
    cellfilter = np.all((areafilter,~np.isnan(ses.distmat_rf_Fsmooth),~np.isnan(ses.distmat_xy)),axis=0)
    xdata = ses.distmat_xy[cellfilter].flatten()
    ydata = ses.distmat_rf_Fsmooth[cellfilter].flatten()

    # ax.scatter(xdata,ydata,s=3,alpha=0.01,c='k')
    sns.histplot(x=xdata, y=ydata, bins=50, pthresh=.1, cmap="mako",ax=ax)

    # Fit a linear regression model with the intercept fixed to zero
    intercept = 0.0
    slope = np.dot(xdata, ydata) / np.dot(xdata, xdata)
    regression_line = slope * xdata + intercept
    # Plot the regression line
    ax.plot(xdata, regression_line, color='blue', label='Fit',linestyle='-')
    # Report cortical magnification in degrees per 100 um
    cortical_magnification = slope * 100
    ax.text(0.25, 0.95, f'cortical magnification: \n{cortical_magnification:.1f} deg / 100 $\\mu$m',
            transform=ax.transAxes, verticalalignment='top',horizontalalignment='center')

    ax.set_title(areapair,color=clrs_areapairs[iap])
    ax.set_xlabel(r'dXY ($\mu$m)')
    ax.set_ylabel(u'dRF (\N{DEGREE SIGN})')
    ax.set_xlim([0,600])
    ax.set_ylim([0,120])
    ax.set_aspect('auto')
    ax.tick_params(axis='both', which='major')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()

my_savefig(fig,savedir,'dXY_dRF_%s' % sessions[0].sessiondata['session_id'][0])

#%% ################### Cortical magnification across all GR and GN sessions ##############################
# Same session selection as the datasets (01a), so every session has its pairwise geometry in the 01b store.
sessions    = []
for protocol in ['GR', 'GN']:
    ses_p, _    = filter_sessions(protocols=protocol, filter_areas=params['areas'], session_rf=True)
    ses_p, _    = exclude_sessions(ses_p, params['exclude_sessions_drift'])
    ses_p       = [s for s in ses_p if s.session_id not in [t.session_id for t in sessions]]  # GR first if both
    sessions   += load_pairwise(ses_p, protocol=protocol, corr_fields=[], rf_type=rf_type)
nSessions   = len(sessions)

#%% Zero-intercept regression of delta RF on delta XY, per session and area (as in the example above):
areas       = ['V1', 'PM']
rows        = []
for ses in sessions:
    iu      = np.triu_indices(len(ses.celldata), k=1)       # each pair once
    for area in areas:
        inarea  = (ses.celldata['roi_name'] == area).to_numpy()
        x       = ses.distmat_xy[iu]
        y       = ses.distmat_rf[iu]
        ok      = inarea[iu[0]] & inarea[iu[1]] & ~np.isnan(x) & ~np.isnan(y)
        x, y    = x[ok], y[ok]
        slope   = np.dot(x, y) / np.dot(x, x)
        r2      = 1 - np.sum((y - slope * x) ** 2) / np.sum((y - y.mean()) ** 2)
        rows.append(dict(session_id=ses.session_id, protocol=ses.sessiondata['protocol'][0], area=area,
                         cortical_mag=slope * 100, r2=r2, npairs=len(x)))
r2_fit_thr      = 0.2       # min R2 of the regression fit for a session's area to be included
df_cm = pd.DataFrame(rows)
df_cm['included'] = df_cm['r2'] >= r2_fit_thr
df_cm.to_csv(os.path.join(savedir, 'cortical_magnification_%s.csv' % rf_type), index=False)

print('Cortical magnification (deg / 100 um, delta RF %s), fits with R2 >= %.1f:' % (rf_type, r2_fit_thr))
for area in areas:
    sel = (df_cm['area'] == area) & df_cm['included']
    cm  = df_cm.loc[sel, 'cortical_mag']
    print('  %s: %.1f +- %.1f (mean +- SEM), median %.1f, range %.1f-%.1f, %d of %d sessions'
          % (area, cm.mean(), cm.sem(), cm.median(), cm.min(), cm.max(), sel.sum(), nSessions))
    print('     excluded: %s' % ', '.join('%s (R2 %.2f)' % (r.session_id, r.r2) for r in
                                         df_cm[(df_cm['area'] == area) & ~df_cm['included']].itertuples()))
cm_wide = df_cm[df_cm['included']].pivot(index='session_id', columns='area', values='cortical_mag')
cm_pair = cm_wide.dropna()          # sessions where both V1 and PM pass
stat, p = wilcoxon(cm_pair['V1'], cm_pair['PM'])
print('  paired (%d sessions): PM / V1 ratio %.2f +- %.2f, Wilcoxon V1 vs PM %s'
      % (len(cm_pair), (cm_pair['PM'] / cm_pair['V1']).mean(), (cm_pair['PM'] / cm_pair['V1']).sem(), format_pval(p)))

#%% Plot cortical magnification per session (lines connect V1 and PM of sessions where both pass):
fig, ax = plt.subplots(figsize=panel_figsize(1, 1))
clrs_areas = get_clr_areas(areas)
for sid, row in cm_pair.iterrows():
    ax.plot([0, 1], row[areas].to_numpy(), color='grey', linewidth=0.5, zorder=1)
for iarea, area in enumerate(areas):
    cm = cm_wide[area].dropna()
    ax.scatter(np.full(len(cm), iarea), cm, s=8, color=clrs_areas[iarea], zorder=2)
    ax.errorbar(iarea + 0.2, cm.mean(), yerr=cm.sem(), fmt='o', color='k', markersize=3)
ax.set_xticks([0, 1], labels=['%s\n(n=%d)' % (a, cm_wide[a].notna().sum()) for a in areas])
ax.set_xlim([-0.5, 1.5])
ax.set_ylim(bottom=0)
ax.set_ylabel('Cortical magnification\n(deg / 100 $\\mu$m)')
ax.set_title('fit $R^2$ $\\geq$ %.1f, paired %s (n = %d)' % (r2_fit_thr, format_pval(p), len(cm_pair)))
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'cortical_magnification_sessions_%s' % rf_type)
