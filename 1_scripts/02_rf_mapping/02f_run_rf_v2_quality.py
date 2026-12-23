# -*- coding: utf-8 -*-
"""
Run script: do the v2 RFs (locate_rf_v2: robust fit, block-center coordinates, shuffle-null significance, split
halves) improve the results compared with v1, and which RF quality metric and threshold should select neurons?
For many neuron selections (RF version x quality metric x threshold) it computes, per GR session:
  1. local RF jitter: distance of each selected neuron's RF (F) to (a) its own neuropil RF (Fneu, same version) and
     (b) the median RF of the other selected neurons of the same area within 50 um (xy, all planes);
  2. decay of noise correlations with delta RF: near (params['deltarf_center']) - far (params['deltarf_surround']) mean
     correlation for V1-V1, PM-PM and V1-PM (no rotation, no tuning filter);
  3. spatial geometry of co-tuned pairs within area (06e): surround CSI (collinear - perpendicular,
     params['deltarf_surround']) of pairs with delta ori <= 22.5, rotated by the source's preferred orientation,
     tuning filter params['tuned_thr'], for V1-V1 and PM-PM.
Selections: absolute thresholds (v1 r2; v2 r2, shuffle significance, split-half distance, outlier flag) and, to
compare metrics at an equal number of neurons, the top fraction of neurons per session and area ranked by each metric.
Data: GR deconv dataset (v2 RFs in rf_*_F, v1 in rf_*_F_v1, see 01a apply_rf_v2) and the 01b noise correlations.
Saves a long table per session to 2_pipeline/02f_run_rf_v2_quality/store/rf_v2_quality.csv; statistics and
plots in 02g_ana_rf_v2_quality.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
from tqdm import tqdm

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.utils.corr_lib import bin_corr_deltarf_ses, collinear_selectivity_index
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
resultdir = pipeline_dir('02f_run_rf_v2_quality', 'store')

#%% Load the GR dataset and the noise correlations (only what is needed for binning):
sessions, nSessions = load_dataset('dataset_GR_%s_2_all' % params['calciumversion'])
sessions            = load_pairwise(sessions, protocol='GR', corr_fields=[params['corr_type']], pair_fields=['distmat_xy'])
assert all('rf_az_F_v1' in ses.celldata for ses in sessions), 'dataset has no v1/v2 RF columns: run 01a (apply_rf_v2)'

#%% RF versions and quality metrics (per neuron; higher = better for the ranked selections)
VERSIONS = {'v1': dict(az='rf_az_F_v1', el='rf_el_F_v1', azneu='rf_az_Fneu_v1', elneu='rf_el_Fneu_v1'),
            'v2': dict(az='rf_az_F', el='rf_el_F', azneu='rf_az_Fneu', elneu='rf_el_Fneu')}

def metric(cd, name):
    """Quality metric per neuron, higher = better."""
    if name == 'r2_v1':     return cd['rf_r2_F_v1'].to_numpy(float)
    if name == 'r2_v2':     return cd['rf_r2_F'].to_numpy(float)
    if name == 'r2z_v2':    return (cd['rf_r2_F'] / cd['rf_r2thr_F']).to_numpy(float)   # r2 relative to the shuffle threshold
    if name == 'split_v2':  return -cd['rf_split_F'].to_numpy(float)                    # split-half center distance (deg)
    raise ValueError(name)

# Absolute selections: (name, version, function celldata -> boolean)
ABS = [('v1 r2>0.1',          'v1', lambda cd: cd['rf_r2_F_v1'] > 0.1),     # current default (params['r2_thr'])
       ('v1 r2>0.2',          'v1', lambda cd: cd['rf_r2_F_v1'] > 0.2),
       ('v1 r2>0.3',          'v1', lambda cd: cd['rf_r2_F_v1'] > 0.3),
       ('v2 all fits',        'v2', lambda cd: cd['rf_r2_F'].notna()),
       ('v2 r2>0.1',          'v2', lambda cd: cd['rf_r2_F'] > 0.1),
       ('v2 r2>0.2',          'v2', lambda cd: cd['rf_r2_F'] > 0.2),
       ('v2 r2>0.3',          'v2', lambda cd: cd['rf_r2_F'] > 0.3),
       ('v2 sig',             'v2', lambda cd: cd['rf_sig_F']),
       ('v2 sig & split<10',  'v2', lambda cd: cd['rf_sig_F'] & (cd['rf_split_F'] < 10)),
       ('v2 sig & split<5',   'v2', lambda cd: cd['rf_sig_F'] & (cd['rf_split_F'] < 5)),
       ('v2 split<10',        'v2', lambda cd: cd['rf_split_F'] < 10),
       ('v2 sig & no outlier','v2', lambda cd: cd['rf_sig_F'] & ~cd['rf_outlier_F'].astype(bool)),
       ('v1 r2>0.1 & v2 sig', 'v2', lambda cd: (cd['rf_r2_F_v1'] > 0.1) & cd['rf_sig_F'])]
# Ranked selections: top fraction per session and area by metric (equal numbers of neurons across metrics)
RANKED_METRICS  = {'r2_v1': 'v1', 'r2_v2': 'v2', 'r2z_v2': 'v2', 'split_v2': 'v2'}
FRACTIONS       = [0.2, 0.4, 0.6, 0.8]

def top_fraction(cd, name, frac):
    m       = metric(cd, name)
    keep    = np.zeros(len(cd), bool)
    for area in params['areas']:
        idx = np.where((cd['roi_name'] == area).to_numpy() & np.isfinite(m))[0]
        if len(idx):
            k = int(round(frac * len(idx)))
            keep[idx[np.argsort(-m[idx])[:k]]] = True
    return keep

SELECTIONS = [(name, ver, fn) for name, ver, fn in ABS] + \
             [('top %d%% %s' % (100*f, m), ver, (lambda cd, m=m, f=f: top_fraction(cd, m, f)))
              for m, ver in RANKED_METRICS.items() for f in FRACTIONS]

#%% Measures
def local_jitter(cd, keep, v, radius_um=50, minneighbors=3):
    """Per area: median over selected neurons of (a) |RF_F - RF_Fneu| and (b) |RF_F - median RF_F of the other selected
    neurons of the same area within radius_um (xy)|, in deg."""
    az, el   = cd[v['az']].to_numpy(float), cd[v['el']].to_numpy(float)
    azn, eln = cd[v['azneu']].to_numpy(float), cd[v['elneu']].to_numpy(float)
    xy       = cd[['xloc', 'yloc']].to_numpy(float)
    out      = {}
    for area in params['areas']:
        sel     = np.where(keep & (cd['roi_name'] == area).to_numpy() & np.isfinite(az))[0]
        dneu    = np.hypot(az[sel] - azn[sel], el[sel] - eln[sel])
        dloc    = np.full(len(sel), np.nan)
        for k, i in enumerate(sel):
            nb  = sel[(np.hypot(*(xy[sel] - xy[i]).T) < radius_um) & (sel != i)]
            if len(nb) >= minneighbors:
                dloc[k] = np.hypot(az[i] - np.median(az[nb]), el[i] - np.median(el[nb]))
        out[area] = (np.nanmedian(dneu) if len(sel) else np.nan, np.nanmedian(dloc) if np.any(np.isfinite(dloc)) else np.nan, len(sel))
    return out

def range_mean(bin_dist, bin_count, centers, rng, axis=1):
    """Pair-weighted mean over the radial bins with centers in rng (inclusive)."""
    sel = (centers >= rng[0]) & (centers <= rng[1])
    num = np.nansum(np.take(bin_dist * bin_count, np.where(sel)[0], axis=axis), axis=axis)
    den = np.nansum(np.take(bin_count, np.where(sel)[0], axis=axis), axis=axis)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den >= params['min_counts'], num / den, np.nan)

areapairs_decay = ['V1-V1', 'PM-PM', 'V1-PM']
areapairs_geom  = ['V1-V1', 'PM-PM']
originals       = [ses.celldata.copy() for ses in sessions]

#%% Loop over selections: put the selection into pseudo RF columns (rf_*_sel) and bin with bin_corr_deltarf_ses
rows = []
for name, ver, fn in tqdm(SELECTIONS, desc='Selections'):
    v = VERSIONS[ver]
    for ises, ses in enumerate(sessions):
        cd                  = originals[ises].copy()
        keep                = np.asarray(fn(cd), dtype=bool) & np.isfinite(cd[v['az']].to_numpy(float))
        cd['rf_az_sel']     = cd[v['az']]
        cd['rf_el_sel']     = cd[v['el']]
        cd['rf_r2_sel']     = keep.astype(float)
        ses.celldata        = cd
        for area, (jneu, jloc, n) in local_jitter(cd, keep, v).items():
            rows += [dict(selection=name, version=ver, session_id=ses.session_id, pairs=area, measure=m, value=val, nneurons=n)
                     for m, val in [('jitter_neuropil', jneu), ('jitter_local', jloc), ('nneurons', n)]]

    common = dict(rf_type='sel', r2_thr=0.5, corr_type=params['corr_type'], layerpairs=' ', projpairs=' ', method='mean')
    # 2. decay with delta RF (no rotation, no tuning filter)
    r = bin_corr_deltarf_ses(sessions, areapairs=areapairs_decay, binresolution=5, rotate_prefori=False, **common)
    near = range_mean(r[3], r[4], r[5], params['deltarf_center'])[:, :, 0, 0]       # (sessions, areapairs)
    far  = range_mean(r[3], r[4], r[5], params['deltarf_surround'])[:, :, 0, 0]
    for ises, ses in enumerate(sessions):
        for iap, ap in enumerate(areapairs_decay):
            rows += [dict(selection=name, version=ver, session_id=ses.session_id, pairs=ap, measure=m, value=val)
                     for m, val in [('near', near[ises, iap]), ('far', far[ises, iap]),
                                    ('near_minus_far', near[ises, iap] - far[ises, iap])]]
    # 3. co-tuned spatial geometry within area (surround CSI, delta ori <= 22.5)
    r = bin_corr_deltarf_ses(sessions, areapairs=areapairs_geom, binresolution=params['binresolution'],
                             rotate_prefori=True, tuned_thr=params['tuned_thr'], deltaoris=[[0, 22.5]], **common)
    csi = collinear_selectivity_index(r[8], r[10], r[9], axis=2)[0, :, :, 0, 0]   # (sessions, areapairs)
    for ises, ses in enumerate(sessions):
        for iap, ap in enumerate(areapairs_geom):
            rows.append(dict(selection=name, version=ver, session_id=ses.session_id, pairs=ap, measure='csi_cotuned',
                             value=csi[ises, iap]))

for ises, ses in enumerate(sessions):
    ses.celldata = originals[ises]

#%% Save
results = pd.DataFrame(rows)
results.to_csv(os.path.join(resultdir, 'rf_v2_quality.csv'), index=False)
print('Saved %d rows to %s' % (len(results), os.path.join(resultdir, 'rf_v2_quality.csv')))

#%% Full decay curves (correlation vs |delta RF|) for a few selections, for the plots in 02g
CURVE_SELECTIONS = ['v1 r2>0.1', 'v2 r2>0.1', 'v2 r2>0.2', 'v2 sig', 'top 60% r2_v1', 'top 60% r2_v2']
selfn   = {name: (ver, fn) for name, ver, fn in SELECTIONS}
curves  = {}
for name in tqdm(CURVE_SELECTIONS, desc='Decay curves'):
    ver, fn = selfn[name]
    v       = VERSIONS[ver]
    for ises, ses in enumerate(sessions):
        cd                  = originals[ises].copy()
        keep                = np.asarray(fn(cd), dtype=bool) & np.isfinite(cd[v['az']].to_numpy(float))
        cd['rf_az_sel']     = cd[v['az']]
        cd['rf_el_sel']     = cd[v['el']]
        cd['rf_r2_sel']     = keep.astype(float)
        ses.celldata        = cd
    r = bin_corr_deltarf_ses(sessions, areapairs=areapairs_decay, binresolution=5, rotate_prefori=False,
                             rf_type='sel', r2_thr=0.5, corr_type=params['corr_type'], layerpairs=' ', projpairs=' ',
                             method='mean')
    curves[name] = (r[3][..., 0, 0], r[4][..., 0, 0])        # (sessions, bins, areapairs)
    bincenters  = r[5]
for ises, ses in enumerate(sessions):
    ses.celldata = originals[ises]

np.savez(os.path.join(resultdir, 'decay_curves.npz'), selections=np.array(CURVE_SELECTIONS),
         areapairs=np.array(areapairs_decay), bincenters=bincenters,
         sessions=np.array([ses.session_id for ses in sessions]),
         mean=np.stack([curves[s][0] for s in CURVE_SELECTIONS]), count=np.stack([curves[s][1] for s in CURVE_SELECTIONS]))
print('Saved decay curves to %s' % os.path.join(resultdir, 'decay_curves.npz'))
