# -*- coding: utf-8 -*-
"""
Saving and loading of the preprocessed datasets built by 1_scripts/01_datasets/01a_create_datasets.py.

A dataset is a list of Session objects pickled in one .npz file in 2_pipeline/01a_create_datasets/store/,
e.g. 'dataset_GR_dF_2_all'. Analysis scripts start from these instead of re-reading the Procdata CSVs:

    from rfgeometry.loaddata.datasets import load_dataset
    sessions = load_dataset('dataset_GR_dF_2_all')
"""
import os
import numpy as np

from rfgeometry.paths import datasets_dir


def dataset_path(name):
    """Full path of dataset `name` (with or without .npz extension)."""
    name = name if name.endswith('.npz') else name + '.npz'
    return os.path.join(datasets_dir(), name)


def save_dataset(sessions, name):
    """Pickle a list of Session objects to 2_pipeline/01a_create_datasets/store/<name>.npz."""
    path = dataset_path(name)
    np.savez(path, sessions=np.array(sessions, dtype=object), allow_pickle=True)
    print('Saved %d sessions to %s' % (len(sessions), path))
    return path


def load_dataset(name):
    """Load a list of Session objects saved by save_dataset. Returns (sessions, nSessions)."""
    path = dataset_path(name)
    if not os.path.exists(path):
        raise FileNotFoundError('%s not found: run 1_scripts/01_datasets/01a_create_datasets.py first' % path)
    sessions = list(np.load(path, allow_pickle=True)['sessions'])
    return sessions, len(sessions)


def exclude_sessions(sessions, session_ids):
    """Drop sessions whose session_id is in `session_ids` (e.g. params['exclude_sessions_drift'])."""
    keep = [ses for ses in sessions if ses.session_id not in session_ids]
    if len(keep) < len(sessions):
        print('Excluded %d sessions: %s' % (len(sessions) - len(keep),
                                            [ses.session_id for ses in sessions if ses.session_id in session_ids]))
    return keep, len(keep)
