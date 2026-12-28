# -*- coding: utf-8 -*-
"""
State-dependent correlations across areas vs delta RF: stationary vs running, V1-PM pairs (all pairs of a V1 and a PM
neuron, as 07a's 'V1-PM' group without layer split). Same as 12a (within area), see its docstring and
rfgeometry.utils.state_lib: gratings (GR and GN pooled, noise correlations, trial counts matched per condition) and
spontaneous (SP, trace correlations, bin counts matched), raw and with the first FA mode per area removed; per
session the mean correlation per delta RF bin, matched / distant RF means and an exponential decay on 0-50 deg, also
fitted to the mean curve with a bootstrap over sessions; states paired over sessions.
"""

#%% ###################################################
import os
import pandas as pd

from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
from rfgeometry.utils.plot_lib import *  # shared colors, styling, panel_figsize, my_savefig, format_pval
from rfgeometry.utils.state_lib import (STIMSETS, load_state_curves, fit_state_decay, plot_state_curves,
                                        plot_state_stats, print_state_stats)

savedir     = pipeline_dir('12b_NC_state_deltaRF_across', 'out')

areapairs   = ['V1-PM']
edges       = np.arange(0, 75 + 1e-9, 2.5)      # deg, delta RF bins (as 07a's fine bins)
xmax        = 50                                # deg, plotted and fitted range (as 07a)
tau_ymax    = 60                                # deg, y axis of the tau plot is clipped here (outliers as ^)
min_samples = 100                               # min. matched trials (GR/GN) or 0.5 s bins (SP) per state

#%% Load, bin and fit
results = {}
for s in STIMSETS:
    results[s] = fit_state_decay(load_state_curves(s, areapairs, edges, min_samples=min_samples), xmax)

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
