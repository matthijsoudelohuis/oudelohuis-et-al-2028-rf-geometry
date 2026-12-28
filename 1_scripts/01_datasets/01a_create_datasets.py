"""
Builds the GR, GN and SP datasets (lists of Session objects) that all later analyses load, in a dF and a deconv
version (deconvolved activity divided by each neuron's meanF), without high-pass filtering. GR and GN keep the
trial response matrix with behavior, tuning (GR also a double von Mises fit with bootstrap, vm_* columns) and layers; SP keeps the full traces with behavior and the tuning of
the same-day GR session (GN if there is no GR session). Saves to 2_pipeline/01a_create_datasets/store (load with load_dataset).
RFs: the v2 fit (locate_rf_v2, stored in celldata.csv with a _v2 suffix) is moved into the standard rf_*_{F,Fneu,Fsmooth}
columns, with rf_r2thr_*, rf_sig_*, rf_split_*, rf_outlier_F; the v1 values are kept as rf_*_v1 (apply_rf_v2).
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
from tqdm import tqdm

from rfgeometry.loaddata.session_info import filter_sessions, report_sessions
from rfgeometry.loaddata.datasets import save_dataset, load_dataset, exclude_sessions
from rfgeometry.loaddata.get_data_folder import get_data_folder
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

def apply_rf_v2(sessions):
    """Use the v2 RF fit (locate_rf_v2) under the standard column names. celldata.csv holds the v2 fit as
    rf_<var>_<signal>_v2 next to the v1 fit in rf_<var>_<signal>: each v2 column replaces its standard name
    (rf_az_F_v2 -> rf_az_F, also the v2-only rf_r2thr_*, rf_sig_*, rf_split_*, rf_outlier_F), the v1 value is kept
    as rf_<var>_<signal>_v1. Raises if a session has no v2 fit."""
    for ses in sessions:
        cd      = ses.celldata
        v2cols  = [c for c in cd.columns if c.startswith('rf_') and c.endswith('_v2')]
        missing = [c for c in ['rf_az_F_v2', 'rf_el_F_v2', 'rf_r2_F_v2', 'rf_sig_F_v2'] if c not in v2cols]
        if missing:
            raise ValueError('%s has no (complete) RF v2 fit in celldata (missing %s): run 00b with locate_rf_v2'
                             % (ses.session_id, missing))
        for c in v2cols:
            base = c[:-len('_v2')]
            if base in cd.columns and base + '_v1' not in cd.columns:
                cd[base + '_v1'] = cd[base]
            cd[base] = cd[c]
        cd = cd.drop(columns=v2cols)
        for c in [c for c in cd.columns if c.startswith('rf_sig_') and not c.endswith('_v1')]:
            cd[c] = cd[c].fillna(False).astype(bool)
        ses.celldata = cd
    return sessions

def update_rf_dataset(name):
    """Update only the RF fields of an existing dataset (no reload of calcium or behavior data): replace the rf_*
    columns of each session's celldata by those in its celldata.csv on disk (matched by cell_id; cells no longer on
    disk get NaN RFs), then apply_rf_v2.
    Everything else in the dataset (tuning, von Mises fit, layers, traces) is kept as it was built."""
    sessions, nSessions = load_dataset(name)
    for ses in sessions:
        fn      = os.path.join(get_data_folder(), ses.protocol, ses.animal_id, ses.sessiondate, 'celldata.csv')
        disk    = pd.read_csv(fn, index_col=0)
        rfcols  = [c for c in disk.columns if c.startswith('rf_')]
        missing = ~ses.celldata['cell_id'].isin(disk['cell_id'])
        if missing.any():   # celldata.csv changed after the dataset was built: these cells get NaN RFs
            print('%s: %d of %d dataset cells not in %s, their RFs set to NaN (rebuild the dataset)'
                  % (ses.session_id, missing.sum(), len(missing), fn))
        cd      = ses.celldata.drop(columns=[c for c in ses.celldata.columns if c in rfcols])
        ses.celldata = cd.join(disk.set_index('cell_id')[rfcols], on='cell_id')   # keeps the dataset's cell order
    sessions = apply_rf_v2(sessions)
    save_dataset(sessions, name)
    return sessions

def normalize_meanF(values, ses):
    """Divide deconvolved activity (time x neurons) by the mean fluorescence (celldata['meanF']) of each neuron."""
    meanF = ses.celldata['meanF'].to_numpy()
    assert np.all(meanF > 0), 'meanF <= 0 for some neurons in %s' % ses.session_id
    return values / meanF[None, :]

def load_trial_sessions(protocol, calciumversion, only_session_id=None, areas=None):
    """Select, load and preprocess trial-based (GR/GN) sessions (cells in areas, default params['areas'])."""
    areas = params['areas'] if areas is None else areas
    sessions, nSessions = filter_sessions(protocols=protocol, filter_areas=areas, session_rf=True,
                                          only_session_id=only_session_id)
    sessions, nSessions = exclude_sessions(sessions, params['exclude_sessions_drift'])
    for ses in tqdm(sessions, desc='Loading %s sessions' % protocol):
        ses.load_respmat(load_behaviordata=True, load_calciumdata=True, load_videodata=True,
                         calciumversion=calciumversion, keepraw=False)
        if calciumversion == 'deconv':  # respmat is a mean over a window, so dividing it equals dividing the traces
            ses.respmat = normalize_meanF(ses.respmat.T, ses).T
    sessions = ori_remapping(sessions)
    sessions = compute_tuning_wrapper(sessions, fit_vonmises=True)    # GR: + double von Mises fit with bootstrap
    sessions = apply_rf_v2(sessions)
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

def load_tuning_session(session_id, calciumversion, areas=None):
    """Gratings session of the same day for the orientation tuning of an SP session: GR if there is one,
    otherwise GN (pref_ori from only 3 center orientations, 60 deg apart; no OSI/gOSI/DSI). Returns
    (session, protocol), or (None, None) if neither exists."""
    for protocol in ['GR', 'GN']:
        tsessions, nt = filter_sessions(protocols=protocol, filter_areas=params['areas'] if areas is None else areas,
                                        only_session_id=[session_id])
        if nt > 0:
            tsessions[0].load_respmat(load_behaviordata=True, load_calciumdata=True, load_videodata=True,
                                      calciumversion=calciumversion)
            tsessions = ori_remapping(tsessions)
            tsessions = compute_tuning_wrapper(tsessions, fit_vonmises=True)
            return tsessions[0], protocol
    return None, None

def load_SP_sessions(calciumversion, only_session_id=None, areas=None):
    """Select and load spontaneous sessions, keeping only those with a GR or GN session on the same day
    (needed for orientation tuning; GR preferred, see load_tuning_session). The tuning protocol is stored in
    sessiondata['tuning_protocol']. Full traces are kept (float32), behavior is put on the imaging timebase."""
    areas = params['areas'] if areas is None else areas
    sessions, nSessions = filter_sessions(protocols='SP', filter_areas=areas, session_rf=True,
                                          only_session_id=only_session_id)
    sessions, nSessions = exclude_sessions(sessions, params['exclude_sessions_drift'])

    keep = []
    for ses in tqdm(sessions, desc='Loading SP sessions + GR/GN tuning'):
        tses, tprotocol = load_tuning_session(ses.session_id, calciumversion, areas)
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

    keep = apply_rf_v2(keep)     # after load_data, which re-reads celldata.csv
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

#%% Alternative to a full rebuild: update only the RF fields (v2 fit from celldata.csv) of the existing datasets
for protocol in ['GR', 'GN', 'SP']:
    for calciumversion in calciumversions:
        for part in ['1_exampleses', '2_all']:
            sessions = update_rf_dataset('dataset_%s_%s_%s' % (protocol, calciumversion, part))
            del sessions

#%% Datasets with AL: V1, PM and AL cells of the sessions with >= MIN_AL_CELLS AL cells (deconv only), for the V1-AL
# analyses (07l). Separate datasets (dataset_<protocol>_deconv_3_V1PMAL) so the V1/PM datasets are not changed;
# their pairwise matrices are made by 01b's last section.
AREAS_AL    = ['V1', 'PM', 'AL']
MIN_AL_CELLS = 20

def sessions_with_area(protocol, area, min_cells):
    """Session ids (animal_date) of a protocol with >= min_cells cells in area, from the celldata.csv files on disk."""
    import glob
    out = []
    for fn in sorted(glob.glob(os.path.join(get_data_folder(), protocol, '*', '*', 'celldata.csv'))):
        n = (pd.read_csv(fn, usecols=['roi_name'])['roi_name'] == area).sum()
        if n >= min_cells:
            parts = os.path.normpath(fn).split(os.sep)
            out.append(parts[-3] + '_' + parts[-2])
    return out

for protocol in ['GR', 'GN', 'SP']:
    ids     = sessions_with_area(protocol, 'AL', MIN_AL_CELLS)
    print('%s sessions with >= %d AL cells: %s' % (protocol, MIN_AL_CELLS, ids))
    if protocol == 'SP':
        sessions = load_SP_sessions(params['calciumversion'], only_session_id=ids, areas=AREAS_AL)
    else:
        sessions = load_trial_sessions(protocol, params['calciumversion'], only_session_id=ids, areas=AREAS_AL)
    report_sessions(sessions)
    save_dataset(sessions, 'dataset_%s_%s_3_V1PMAL' % (protocol, params['calciumversion']))
    del sessions
