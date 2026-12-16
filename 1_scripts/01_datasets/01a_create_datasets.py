"""
Builds the dataset .npz files that later scripts load from 2_pipeline/01a_create_datasets/store
(via rfgeometry.loaddata.datasets.load_dataset):
    GR  drifting gratings (16 directions), trial-averaged responses (respmat), behavior per trial
    GN  gratings with center orientation x speed conditions, trial-averaged responses
    SP  spontaneous activity, full (unfiltered) traces, behavior on the imaging timebase, with the
        orientation tuning of each neuron copied over from the GR session recorded on the same day
Each dataset is built for both calcium versions, named dataset_<protocol>_<calciumversion>_<1_exampleses|2_all>,
e.g. dataset_GR_dF_2_all and dataset_GR_deconv_2_all:
    dF      dF/F traces as stored in dFdata.csv
    deconv  deconvolved activity (deconvdata.csv) divided by the mean fluorescence (celldata['meanF']) of each
            neuron, so that activity is comparable across neurons of different brightness

Common preprocessing, done once here so all analyses start from the same data:
    - sessions with V1 and PM neurons and RF mapping (session_rf), excluding drifting sessions
      (params['exclude_sessions_drift'])
    - orientations remapped to the Marques et al. 2018 convention (ori_remapping; 0 = horizontal, moving up)
    - tuning metrics (OSI, gOSI, DSI, tuning_var, pref_ori; GN: pref_ori, pref_speed)
    - layer assignment with a single split depth (params['layer_splitdepth']) and 'arealayer'/'arealayerlabel'
No neurons are excluded on noise level here: pair selection happens in the analyses.
Matthijs Oude Lohuis, 2023-2026, Champalimaud Center
"""

#%% ###################################################
import numpy as np
import pandas as pd
from tqdm import tqdm

from rfgeometry.loaddata.session_info import filter_sessions, report_sessions
from rfgeometry.loaddata.datasets import save_dataset, exclude_sessions
from rfgeometry.utils.tuning import compute_tuning_wrapper, ori_remapping
from rfgeometry.utils.layer_lib import assign_layer2
from rfgeometry.utils.params import params

areas           = params['areas']

example_sessions = {'GR': 'LPE10919_2023_11_06',
                    'GN': 'LPE11998_2024_05_02',
                    'SP': 'LPE11086_2024_01_05'}

tuning_metrics  = ['OSI', 'gOSI', 'DSI', 'tuning_var', 'pref_ori']

def add_layers(sessions):
    """Assign L2/3 vs L5 by depth and build the combined area/layer(/label) columns."""
    for ses in sessions:
        ses.celldata                    = assign_layer2(ses.celldata, splitdepth=params['layer_splitdepth'])
        ses.celldata['arealayer']       = ses.celldata['roi_name'] + ses.celldata['layer']
        ses.celldata['arealayerlabel']  = ses.celldata['arealabel'] + ses.celldata['layer']
    return sessions

def normalize_meanF(values, ses):
    """Divide deconvolved activity (time x neurons) by the mean fluorescence (celldata['meanF']) of each neuron."""
    meanF = ses.celldata['meanF'].to_numpy()
    assert np.all(meanF > 0), 'meanF <= 0 for some neurons in %s' % ses.session_id
    return values / meanF[None, :]

def load_trial_sessions(protocol, calciumversion, only_session_id=None):
    """Select, load and preprocess trial-based (GR/GN) sessions."""
    sessions, nSessions = filter_sessions(protocols=protocol, filter_areas=areas, session_rf=True,
                                          only_session_id=only_session_id)
    sessions, nSessions = exclude_sessions(sessions, params['exclude_sessions_drift'])
    for ses in tqdm(sessions, desc='Loading %s sessions' % protocol):
        ses.load_respmat(load_behaviordata=True, load_calciumdata=True, load_videodata=True,
                         calciumversion=calciumversion, keepraw=False)
        if calciumversion == 'deconv':  # respmat is a mean over a window, so dividing it equals dividing the traces
            ses.respmat = normalize_meanF(ses.respmat.T, ses).T
    sessions = ori_remapping(sessions)
    sessions = compute_tuning_wrapper(sessions)
    sessions = add_layers(sessions)
    return sessions

def interp_video_ts_F(ses, nvideoPCs=30):
    """Interpolate video variables onto the imaging timebase, so the raw high-rate behavior/video tables
    can be dropped: videome_F (motion energy), pupil_area_F, videoPC_F (time x nvideoPCs).
    (runspeed_F is already made by Session.load_data.)"""
    ts_vid              = ses.videodata['ts'].to_numpy()
    ses.videome_F       = np.interp(ses.ts_F, ts_vid, ses.videodata['motionenergy'].to_numpy())
    ses.pupil_area_F    = np.interp(ses.ts_F, ts_vid, ses.videodata['pupil_area'].to_numpy())  # NaN if no pupil tracking
    ses.videoPC_F       = np.stack([np.interp(ses.ts_F, ts_vid, ses.videodata['videoPC_%d' % k].to_numpy())
                                    for k in range(nvideoPCs)], axis=1)
    return ses

def load_SP_sessions(calciumversion, only_session_id=None):
    """Select and load spontaneous sessions, keeping only those with a GR session on the same day
    (needed for orientation tuning). Full traces are kept (float32), behavior is put on the imaging timebase."""
    sessions, nSessions = filter_sessions(protocols='SP', filter_areas=areas, session_rf=True,
                                          only_session_id=only_session_id)
    sessions, nSessions = exclude_sessions(sessions, params['exclude_sessions_drift'])

    keep = []
    for ses in tqdm(sessions, desc='Loading SP sessions + GR tuning'):
        GRsessions, nGR = filter_sessions(protocols='GR', filter_areas=areas, only_session_id=[ses.session_id])
        if nGR == 0:
            print('No GR session for %s, skipping' % ses.session_id)
            continue
        # Orientation tuning from the GR session of the same day (same suite2p ROIs):
        GRsessions[0].load_respmat(load_behaviordata=True, load_calciumdata=True, load_videodata=True,
                                   calciumversion=calciumversion)
        GRsessions = ori_remapping(GRsessions)
        GRsessions = compute_tuning_wrapper(GRsessions)

        # Spontaneous activity (load_data re-reads celldata.csv, so copy the tuning afterwards):
        ses.load_data(load_behaviordata=True, load_calciumdata=True, load_videodata=True,
                      calciumversion=calciumversion)  # no high-pass filter in the datasets
        if calciumversion == 'deconv':
            ses.calciumdata = normalize_meanF(ses.calciumdata, ses)
        assert np.array_equal(GRsessions[0].celldata['cell_id'].to_numpy(), ses.celldata['cell_id'].to_numpy()), \
            'GR and SP cells do not match for %s' % ses.session_id
        for metric in tuning_metrics:
            ses.celldata[metric] = GRsessions[0].celldata[metric].to_numpy()
        del GRsessions
        ses.calciumdata = ses.calciumdata.astype(np.float32)
        ses             = interp_video_ts_F(ses)
        ses.behaviordata, ses.videodata = None, None    # raw behavior/video tables: only *_F versions are kept
        keep.append(ses)

    keep = add_layers(keep)
    return keep

#%% Which calcium versions to build (run a single one by redefining this list):
calciumversions = ['dF', 'deconv']

#%% GR (gratings)
for calciumversion in calciumversions:
    sessions = load_trial_sessions('GR', calciumversion, only_session_id=[example_sessions['GR']])
    save_dataset(sessions, 'dataset_GR_%s_1_exampleses' % calciumversion)

    sessions = load_trial_sessions('GR', calciumversion)
    report_sessions(sessions)
    save_dataset(sessions, 'dataset_GR_%s_2_all' % calciumversion)
    del sessions

#%% GN (gratings, center orientation x speed)
for calciumversion in calciumversions:
    sessions = load_trial_sessions('GN', calciumversion, only_session_id=[example_sessions['GN']])
    save_dataset(sessions, 'dataset_GN_%s_1_exampleses' % calciumversion)

    sessions = load_trial_sessions('GN', calciumversion)
    report_sessions(sessions)
    save_dataset(sessions, 'dataset_GN_%s_2_all' % calciumversion)
    del sessions

#%% SP (spontaneous activity)
for calciumversion in calciumversions:
    sessions = load_SP_sessions(calciumversion, only_session_id=[example_sessions['SP']])
    save_dataset(sessions, 'dataset_SP_%s_1_exampleses' % calciumversion)

    sessions = load_SP_sessions(calciumversion)
    report_sessions(sessions)
    save_dataset(sessions, 'dataset_SP_%s_2_all' % calciumversion)
    del sessions

# %%
