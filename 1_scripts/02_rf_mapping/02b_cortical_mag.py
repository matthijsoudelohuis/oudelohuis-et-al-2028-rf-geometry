"""
Cortical magnification: relates the pairwise anatomical distance to the pairwise delta RF within V1 and within PM
for an example session.
"""

#%% ###################################################

import numpy as np
from rfgeometry.loaddata.session_info import load_sessions
from rfgeometry.utils.rf_lib import *
from rfgeometry.utils.corr_lib import compute_pairwise_anatomical_distance
from rfgeometry.utils.plot_lib import * #get all the fixed color schemes

from rfgeometry.paths import pipeline_dir
savedir = pipeline_dir('02b_cortical_mag','out')

#%% ################### Loading the data ##############################

# session_list        = np.array([['LPE11086','2024_01_10']])
# session_list        = np.array([['LPE12013','2024_05_02']])
session_list        = np.array([['LPE09665','2023_03_21']])

sessions,nSessions = load_sessions(protocol = 'GR',session_list=session_list)


#%% Compute delta RF and delta XY:
sessions    = compute_pairwise_anatomical_distance(sessions)
sessions    = compute_pairwise_delta_rf(sessions,rf_type='Fsmooth')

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
    nanfilter  = ~np.isnan(ses.distmat_rf)
    cellfilter = np.all((areafilter,~np.isnan(ses.distmat_rf),~np.isnan(ses.distmat_xy)),axis=0)
    xdata = ses.distmat_xy[cellfilter].flatten()
    ydata = ses.distmat_rf[cellfilter].flatten()

    # ax.scatter(xdata,ydata,s=3,alpha=0.01,c='k')	
    sns.set_theme(style="ticks")
    sns.histplot(x=xdata, y=ydata, bins=50, pthresh=.1, cmap="mako",ax=ax)

    # Fit a linear regression model
    slope, intercept = np.polyfit(xdata, ydata, 1)
    regression_line = slope * xdata + intercept
    # Plot the regression line
    ax.plot(xdata, regression_line, color='blue', label='Fit',linestyle='-')
    # Add text with regression coefficients
    ax.text(0.05, 0.95, f'Slope: {slope:.2f} (deg/um) \nIntercept: {intercept:.2f}',
            transform=ax.transAxes, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    ax.set_title(areapair,color=clrs_areapairs[iap])
    ax.set_xlabel(r'dXY ($\mu$m)')
    ax.set_ylabel(u'dRF (\N{DEGREE SIGN})')
    ax.set_xlim([0,650])
    ax.set_ylim([0,140])
    ax.set_aspect('auto')
    ax.tick_params(axis='both', which='major')
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()

my_savefig(fig,savedir,'dXY_dRF_%s' % sessions[0].sessiondata['session_id'][0])

#%% 
