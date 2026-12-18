# -*- coding: utf-8 -*-
"""
Run script: effect of how the preferred orientation is estimated and which neurons count as tuned on the
within-area surround CSI of co-tuned pairs in GR (the 05f co-tuned vs orthogonal measure). Factors: the preferred
direction used to rotate the delta RF (argmax vs double von Mises fit), the one used for delta ori (same two), and
a neuron filter (gOSI, OSI, tuning_var, cross-validated von Mises r2, or bootstrap SD of the von Mises preferred
orientation / direction; top 75, 50 or 25% of neurons per session). Saves the CSI per session, area pair and delta
ori group to 2_pipeline/04e_run_tuning_grid/store; no plotting (analysis in 04f).
"""

#%% ###################################################
import os
import time
import numpy as np
import pandas as pd

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise, compute_delta_pref
from rfgeometry.utils.corr_lib import bin_corr_deltarf_ses, collinear_selectivity_index
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

resultdir = pipeline_dir('04e_run_tuning_grid', 'store')

#%% Grid
calciumversions = ['dF', 'deconv']
areapairs       = ['V1-V1', 'PM-PM']
dori_groups     = {'co-tuned': [0, 22.5], 'orthogonal': [67.5, 90]}     # as in 05f
PREF_SOURCES    = {'argmax': 'pref_ori', 'vonmises': 'vm_pref_dir'}     # preferred direction (deg, 0-360)
# filter metric: (celldata column, True if higher = better tuned)
FILTER_METRICS  = {'gOSI': ('gOSI', True), 'OSI': ('OSI', True), 'tuning_var': ('tuning_var', True),
                   'vm_r2_cv': ('vm_r2_cv', True), 'vm_pref_ori_sd': ('vm_pref_ori_sd', False),
                   'vm_pref_dir_sd': ('vm_pref_dir_sd', False)}
KEEP_FRACS      = [0.75, 0.5, 0.25]   # fraction of neurons kept per session (best tuned by the metric)
FILTERS         = [('none', 1.0)] + [(m, k) for m in FILTER_METRICS for k in KEEP_FRACS]

binkwargs = dict(areapairs=areapairs, layerpairs=' ', projpairs=' ', corr_type=params['corr_type'],
                 binresolution=params['binresolution'], rotate_prefori=True, r2_thr=params['r2_thr'],
                 rf_type=params['rf_type'], tuned_thr=0, dpref_field='delta_pref')

def keep_mask(celldata, metric, keep):
    """Neurons kept by the filter: the best-tuned fraction `keep` of the neurons of this session (by percentile)."""
    if metric == 'none':
        return np.ones(len(celldata), bool)
    col, higher = FILTER_METRICS[metric]
    v       = celldata[col].to_numpy(dtype=float)
    thr     = np.nanpercentile(v, 100 * (1 - keep) if higher else 100 * keep)
    return (v >= thr) if higher else (v <= thr)

#%% Run
for calciumversion in calciumversions:
    t0 = time.time()
    sessions, nSessions = load_dataset('dataset_GR_%s_2_all' % calciumversion)
    assert all('vm_pref_dir' in s.celldata for s in sessions), 'no von Mises fit in the dataset: rerun 01a (GR)'
    sessions = load_pairwise(sessions, protocol='GR', calciumversion=calciumversion,
                             corr_fields=[params['corr_type']], pair_fields=['distmat_xy'])
    orig = [s.celldata[['pref_ori']].copy() for s in sessions]
    rows = []
    for rot_name, rot_col in PREF_SOURCES.items():
        for dori_name, dori_col in PREF_SOURCES.items():
            for metric, keep in FILTERS:
                nkept = []
                for ses, o in zip(sessions, orig):
                    cd      = ses.celldata
                    kept    = keep_mask(cd, metric, keep)
                    nkept.append(kept.mean())
                    # delta ori from the chosen source; excluded neurons get NaN (left out of every pair)
                    dori    = np.where(kept, cd[dori_col].to_numpy(dtype=float), np.nan)
                    ses.delta_pref = compute_delta_pref(pd.DataFrame({'pref_ori': dori}))
                    # rotation by the chosen source (NaN = neuron left out, see bin_corr_deltarf_ses)
                    cd['pref_ori'] = np.where(kept, cd[rot_col].to_numpy(dtype=float), np.nan)
                res = bin_corr_deltarf_ses(sessions, deltaoris=list(dori_groups.values()), method='mean', **binkwargs)
                csi = collinear_selectivity_index(res[8], res[10], res[9], axis=2)  # (groups, sessions, areapairs, 1, 1)
                nsurr = np.nansum(res[9], axis=2)                                   # surround pairs (groups, sessions, areapairs, 1, 1)
                for ig, group in enumerate(dori_groups):
                    for ises, ses in enumerate(sessions):
                        for iap, ap in enumerate(areapairs):
                            rows.append(dict(calciumversion=calciumversion, rotation=rot_name, delta_ori=dori_name,
                                             filter=metric, keep=keep, group=group, areapair=ap,
                                             session_id=ses.session_id, csi=csi[ig, ises, iap, 0, 0],
                                             n_surround_pairs=nsurr[ig, ises, iap, 0, 0], frac_neurons=nkept[ises]))
                for ses, o in zip(sessions, orig):      # restore the original preferred orientation
                    ses.celldata['pref_ori'] = o['pref_ori'].to_numpy()
                print('%s rot=%s dori=%s %s %.2f done (%.0f s)' % (calciumversion, rot_name, dori_name, metric, keep,
                                                                   time.time() - t0), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(resultdir, 'tuning_grid_GR_%s.csv' % calciumversion), index=False)
    print('Saved %d rows for %s (%.1f min)' % (len(df), calciumversion, (time.time() - t0) / 60))
    del sessions

# %%
