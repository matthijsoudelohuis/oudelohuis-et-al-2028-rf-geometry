# -*- coding: utf-8 -*-
"""
State-dependent correlations within an area vs delta RF: stationary vs running (V1-V1 and PM-PM). Layout and choices as
06a_NC_FA_deltaRF. Gratings (GR and GN sessions pooled, each session counts once): noise correlations per stimulus
condition, averaged over conditions, without (raw) and with the first FA mode removed per area and condition (FA),
each from the stationary trials (mean running speed in the response window < params['still_thr']) and from the running
trials (> params['run_thr']) separately, trial counts matched per condition (corr_lib.state_trial_masks).
Spontaneous (SP): trace correlations (params['trace_corr_binwidth'] bins) without and with the first FA mode per area,
from the stationary and running bins (bins next to a state transition dropped, bin counts matched in whole epochs,
corr_lib.state_bin_masks). Correlations from 01b (STATE_FIELDS, STATE_FIELDS_SP); sessions with fewer than
min_samples matched trials / bins per state are left out (an FA mode fitted on a few samples means little).
Neurons with RF fit r2 > params['r2_thr'] (params['rf_type'], v2), within-area pairs closer than params['min_dist']
excluded. Per session: mean correlation per delta RF bin, matched (params['deltarf_center']) and distant
(params['deltarf_surround']) RF means, and an exponential decay a * exp(-x / tau) + c on 0-50 deg (decay_lib, as 06a),
also fitted to the mean curve with a bootstrap over sessions. States paired over sessions (Wilcoxon signed-rank).
All of it in rfgeometry.utils.state_lib (shared with 12b, V1-PM).
"""

#%% ###################################################
import os
import pandas as pd

from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
from rfgeometry.utils.plot_lib import *  # shared colors, styling, panel_figsize, my_savefig, format_pval
from rfgeometry.utils.state_lib import (STIMSETS, load_state_curves, fit_state_decay, plot_state_curves,
                                        plot_state_stats, print_state_stats)

savedir     = pipeline_dir('12a_NC_state_deltaRF_within', 'out')

areapairs   = ['V1-V1', 'PM-PM']
edges       = np.arange(0, 75 + 1e-9, 2.5)      # deg, delta RF bins (as 06a)
xmax        = 50                                # deg, plotted and fitted range
tau_ymax    = 60                                # deg, y axis of the tau plot is clipped here (outliers as ^)
min_samples = 100                               # min. matched trials (GR/GN) or 0.5 s bins (SP) per state

#%% Load, bin and fit
results = {}
for s in STIMSETS:
    results[s] = fit_state_decay(load_state_curves(s, areapairs, edges, min_samples=min_samples), xmax)
    print(results[s]['sesinfo'].to_string(index=False, float_format='%.2f'))

#%% Figures: correlation vs delta RF per state, and decay constant / matched / distant RF per session
stats = []
for s, res in results.items():
    for ap in areapairs:
        plot_state_curves(res, ap, xmax, savedir=savedir)
        _, st = plot_state_stats(res, ap, tau_ymax=tau_ymax, savedir=savedir)
        stats.append(st)
stats = pd.concat(stats, ignore_index=True)
stats.to_csv(os.path.join(savedir, 'Corr_state_stats_%s_%s.csv' % (params['rf_type'], params['calciumversion'])),
             index=False)
print_state_stats(stats)

# %%
