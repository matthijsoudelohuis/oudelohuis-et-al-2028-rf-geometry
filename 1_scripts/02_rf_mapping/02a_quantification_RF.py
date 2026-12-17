"""
Quantifies the sparse-noise receptive fields in V1 and PM: retinotopic maps in the imaging plane, fraction of
neurons with an RF per session, delta RF distributions per area and projection pair.
(RF size in V1 vs PM: 02c_rf_size; RF locations on the screen and V1-PM overlap: 02d_rf_screen_coverage;
RF jitter relative to the neuropil estimate: 02e_RF_jitter.)
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statannotations.Annotator import Annotator
from rfgeometry.loaddata.session_info import filter_sessions,load_sessions
from rfgeometry.loaddata.datasets import exclude_sessions
from rfgeometry.utils.rf_lib import *
from rfgeometry.utils.corr_lib import compute_pairwise_anatomical_distance
from rfgeometry.utils.plot_lib import * #get all the fixed color schemes

from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir = pipeline_dir('02a_quantification_RF','out')

#%% Example session: many good RFs (F, r2 > params['r2_thr']) in both V1 and PM (734 V1, 481 PM neurons) with a clear
# retinotopic gradient in PM too (same example as 02d). LPE10919_2023_11_06 has more RFs (1504 V1, 768 PM), but its
# PM RFs show no retinotopy: many r2 > 0.1 PM fits there are spurious.
session_list        = np.array([['LPE10885','2023_10_19']])
ex_sessions,_       = load_sessions(protocol='GR',session_list=session_list,filter_areas=params['areas'])

fig = plot_rf_plane(ex_sessions[0].celldata,r2_thr=params['r2_thr'],rf_type=params['rf_type'])
my_savefig(fig,savedir,'V1_PM_plane_example_%s_%s' % (ex_sessions[0].session_id,params['rf_type']))

#%% Load celldata of all GR and GN sessions with RF mapping (same selection as the datasets, 01a; as in 02c):
sessions = []
for protocol in ['GR','GN']:
    ses_p,_     = filter_sessions(protocols=protocol,filter_areas=params['areas'],session_rf=True)
    ses_p,_     = exclude_sessions(ses_p,params['exclude_sessions_drift'])
    sessions   += [s for s in ses_p if s.session_id not in [t.session_id for t in sessions]]  # GR first if both
nSessions = len(sessions)

#%% Fraction of neurons with an RF (F fit, r2 > params['r2_thr']) per session:
fig,rf_frac = plot_RF_frac(sessions,rf_type=params['rf_type'],r2_thr=params['r2_thr'],figsize=panel_figsize(0.5,1))
my_savefig(fig,savedir,'RF_fraction_%s' % params['rf_type'])

#%% ##################### Retinotopic mapping within V1 and PM #####################
for ises in range(nSessions):
    fig = plot_rf_plane(sessions[ises].celldata,r2_thr=params['r2_thr'],rf_type=params['rf_type']) 
    my_savefig(fig,os.path.join(savedir,'RF_planes'),'V1_PM_plane_' + sessions[ises].sessiondata['session_id'][0] + params['rf_type'])
    plt.close(fig)
