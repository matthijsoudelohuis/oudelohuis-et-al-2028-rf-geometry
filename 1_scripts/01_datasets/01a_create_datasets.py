"""
Builds the GR, GN and SP datasets (lists of Session objects) that all later analyses load, in a dF and a deconv
version (deconvolved activity divided by each neuron's meanF), without high-pass filtering. GR and GN keep the
trial response matrix with behavior, tuning (GR also a double von Mises fit with bootstrap, vm_* columns) and layers; SP keeps the full traces with behavior and the tuning of
the same-day GR session (GN if there is no GR session). Saves to 2_pipeline/01a_create_datasets/store (load with load_dataset).
"""

#%% ###################################################
import numpy as np
from tqdm import tqdm

from rfgeometry.loaddata.session_info import filter_sessions, report_sessions
from rfgeometry.loaddata.datasets import save_dataset, exclude_sessions
from rfgeometry.utils.tuning import compute_tuning_wrapper, ori_remapping, VM_FIELDS
from rfgeometry.utils.layer_lib import assign_layer2
from rfgeometry.utils.params import params


example_sessions = {'GR': 'LPE10919_2023_11_06',
                    'GN': 'LPE11998_2024_05_02',
                    'SP': 'LPE11086_2024_01_05'}

tuning_metrics  = ['OSI', 'gOSI', 'DSI', 'tuning_var', 'pref_ori'] + VM_FIELDS  # VM_FIELDS: von Mises fit (GR only)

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
    sessions, nSessions = filter_sessions(protocols=protocol, filter_areas=params['areas'], session_rf=True,
                                          only_session_id=only_session_id)
    sessions, nSessions = exclude_sessions(sessions, params['exclude_sessions_drift'])
    for ses in tqdm(sessions, desc='Loading %s sessions' % protocol):
        ses.load_respmat(load_behaviordata=True, load_calciumdata=True, load_videodata=True,
                         calciumversion=calciumversion, keepraw=False)
        if calciumversion == 'deconv':  # respmat is a mean over a window, so dividing it equals dividing the traces
            ses.respmat = normalize_meanF(ses.respmat.T, ses).T
    sessions = ori_remapping(sessions)
    sessions = compute_tuning_wrapper(sessions, fit_vonmises=True)    # GR: + double von Mises fit with bootstrap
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

def load_tuning_session(session_id, calciumversion):
    """Gratings session of the same day for the orientation tuning of an SP session: GR if there is one,
    otherwise GN (pref_ori from only 3 center orientations, 60 deg apart; no OSI/gOSI/DSI). Returns
    (session, protocol), or (None, None) if neither exists."""
    for protocol in ['GR', 'GN']:
        tsessions, nt = filter_sessions(protocols=protocol, filter_areas=params['areas'], only_session_id=[session_id])
        if nt > 0:
            tsessions[0].load_respmat(load_behaviordata=True, load_calciumdata=True, load_videodata=True,
                                      calciumversion=calciumversion)
            tsessions = ori_remapping(tsessions)
            tsessions = compute_tuning_wrapper(tsessions, fit_vonmises=True)
            return tsessions[0], protocol
    return None, None

def load_SP_sessions(calciumversion, only_session_id=None):
    """Select and load spontaneous sessions, keeping only those with a GR or GN session on the same day
    (needed for orientation tuning; GR preferred, see load_tuning_session). The tuning protocol is stored in
    sessiondata['tuning_protocol']. Full traces are kept (float32), behavior is put on the imaging timebase."""
    sessions, nSessions = filter_sessions(protocols='SP', filter_areas=params['areas'], session_rf=True,
                                          only_session_id=only_session_id)
    sessions, nSessions = exclude_sessions(sessions, params['exclude_sessions_drift'])

    keep = []
    for ses in tqdm(sessions, desc='Loading SP sessions + GR/GN tuning'):
        tses, tprotocol = load_tuning_session(ses.session_id, calciumversion)
        if tses is None:
            print('No GR or GN session for %s, skipping' % ses.session_id)
            continue

        # Spontaneous activity (load_data re-reads celldata.csv, so copy the tuning afterwards):
        ses.load_data(load_behaviordata=True, load_calciumdata=True, load_videodata=True,
                      calciumversion=calciumversion)  # no high-pass filter in the datasets
        if calciumversion == 'deconv':
            ses.calciumdata = normalize_meanF(ses.calciumdata, ses)
        # Match by cell_id: the gratings session can lack a few of the SP cells (their tuning becomes NaN).
        tuning  = tses.celldata.set_index('cell_id')
        missing = ~ses.celldata['cell_id'].isin(tuning.index)
        if missing.any():
            print('%s: %d of %d SP cells not in the %s session, tuning set to NaN'
                  % (ses.session_id, missing.sum(), len(missing), tprotocol))
        for metric in tuning_metrics + ['pref_speed']:     # metrics the tuning protocol lacks become NaN
            ses.celldata[metric] = (ses.celldata['cell_id'].map(tuning[metric]).to_numpy(dtype=float)
                                    if metric in tuning else np.nan)
        ses.sessiondata['tuning_protocol'] = tprotocol
        del tses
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
