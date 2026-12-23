# -*- coding: utf-8 -*-
"""
Screen-referenced, preference-group-averaged rotated delta RF geometry within area (V1-V1, PM-PM), the construction of
Marques et al. 2018 (Nat Neurosci, LM feedback boutons, Fig. 5g-j / 6f-h) ported from bouton counts to pairwise
correlations (geom_lib.screenref_sessions; see the section comment there). Per session and area pair:
    tuned sources       gOSI above the session's median in their area, with a preferred orientation
    reference sources   gOSI at or below the median (the 'nonselective' group; no preference needed)
    targets             all neurons of the target area with an RF fit (no tuning filter)
    1. each tuned-source pair minus the reference mean in its unrotated screen delta RF bin (10 deg)
    2. per preference group (22.5 deg): rotate by the group's orientation, sector CSI and harmonic CSI (4/pi A2 at
       matched |delta RF|)
    3. mean over groups with one weight per group (its number of tuned sources)
Variants 'pooled' (standard, = 06d/06e with a source tuning filter), 'pooled_ref', 'groupavg', 'screenref', for the
surround (params['deltarf_surround']) and the |delta RF| range where Marques et al. found the largest effect (15-30).
Null: preferences permuted among the tuned sources of each area (NSHUF), 'screenref' only.
Data: SP (trace correlations, GR tuning from the same day) and GR (noise correlations), each k = 0 and k = 1 (first FA
mode removed, 01b). Validated on synthetic pairs in 06v (composition by preference level, screen-fixed anisotropy, true
collinear structure). Statistics and figures: 06v_ana_screenref_maps.
"""

#%% ###################################################
import os
import pickle
import numpy as np

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.utils.geom_lib import screenref_sessions
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
resultdir = pipeline_dir('06u_run_screenref_maps', 'store')

AREAPAIRS   = ['V1-V1', 'PM-PM']
RANGES      = [tuple(params['deltarf_surround']), (15, 30)]
NSHUF       = 50
PROTOCOLS   = {'SP': params['corr_type_SP'], 'GR': params['corr_type']}

#%% Per protocol and k: screen-referenced CSI, maps and the preference-permutation null
results = {}
for protocol, corr in PROTOCOLS.items():
    sessions, _ = load_dataset('dataset_%s_%s_2_all' % (protocol, params['calciumversion']))
    if protocol == 'SP':
        sessions = [ses for ses in sessions if ses.sessiondata['tuning_protocol'][0] == 'GR']
        for ses in sessions:
            del ses.calciumdata
    sessions    = load_pairwise(sessions, protocol=protocol, corr_fields=[corr, corr + '_FA'], pair_fields=['distmat_xy'])
    for cf in [corr, corr + '_FA']:
        res     = screenref_sessions(sessions, AREAPAIRS, cf, tuned_field='gOSI', tuned_perc=50, ref_perc=50,
                                     ranges=RANGES, nshuf=NSHUF, seed=0, rf_type=params['rf_type'],
                                     r2_thr=params['r2_thr'])
        res['session_ids'] = [ses.session_id for ses in sessions]
        results[(protocol, cf)] = res
        print('%s %s: median tuned / reference sources per session:' % (protocol, cf),
              np.median(res['n_tuned'], 0), np.median(res['n_ref'], 0))
    del sessions

with open(os.path.join(resultdir, 'screenref_%s.pkl' % params['calciumversion']), 'wb') as f:
    pickle.dump(dict(results=results, areapairs=AREAPAIRS, ranges=RANGES, nshuf=NSHUF), f)

# %%
