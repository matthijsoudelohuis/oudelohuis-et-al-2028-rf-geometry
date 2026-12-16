# -*- coding: utf-8 -*-
"""
Shared analysis parameters for the RF-geometry project.
Import with `from rfgeometry.utils.params import params`. Change a value here, not in a script, when it
should hold for the whole paper (session selection, layer split, center radius, ...). Values that are still
being explored can be overridden locally in a script, but say so in a comment.
Matthijs Oude Lohuis, 2023-2026, Champalimaud Center
"""

params = dict(
    # Output locations: see rfgeometry/paths.py (2_pipeline/<script>/out|store, 3_output/)

    # ---- Data version ----
    calciumversion  = 'dF',     # 'dF' or 'deconv'. Most correlation analyses so far used dF (see analysis_plan.md, controls)
    filter_hp_SP    = 0.01,     # high-pass cutoff (Hz) applied to spontaneous (SP) traces before correlations

    # ---- Session and neuron selection ----
    areas           = ['V1','PM'],
    # Sessions excluded because of too much z-drift (was hard-coded in each script as a session list):
    exclude_sessions_drift = ['LPE12013_2024_05_02','LPE10884_2023_10_20','LPE09830_2023_04_12'],
    filter_nearby   = True,
    radius          = 50,       # distance in um to look for nearby (labeled) cells
    minnneurons     = 10,       # minimum number of neurons in labeled or unlabeled population to include session

    # ---- Layers ----
    # Depth (um) splitting superficial 'L2/3' from deep 'L5' (assign_layer2). NB: scripts used 250 (GR) and
    # 275 (SP); this is the single value to use from now on.
    layer_splitdepth = 250,

    # ---- Receptive fields ----
    rf_type         = 'Fsmooth', # which RF estimate to use for delta RF ('F','Fneu','Fsmooth', ...)
    rf_r2_thr       = 0.2,      # neurons with RF fit R2 below this get their RF estimated from nearby neurons
    rf_smooth_radius = 50,      # um, radius for smoothing RF estimates from neighbours (smooth_rf)
    rf_outlier_thr_V1 = 20,     # deg, max deviation of a neuron's RF from its neighbours (exclude_outlier_rf)
    rf_outlier_thr_PM = 40,

    # ---- Delta RF geometry ----
    centerthr       = 20,       # deg, radius of the 'center' (matched RF) region for RAI and CSI
    deltarf_max     = 75,       # deg, max delta RF included in binned analyses (extend for PM, see analysis plan)
    deltarf_binsize = 5,        # deg
    gaussian_sigma  = 1,        # bins, smoothing of 2D delta RF heatmaps (display only)
    nbootstrap      = 500,      # bootstraps for confidence intervals on fit parameters

    # ---- Grating response window ----
    t_pre           = -1,       # pre s
    t_post          = 2.17,     # post s
    binsize         = 1/5.35,   # imaging frame rate 5.35 Hz

    # ---- Figures ----
    # Default figure panel size (cm), used via plot_lib.panel_figsize(ncols,nrows) for every figure:
    panel_width     = 4.5,
    panel_height    = 4.0,

    # ---- Statistics ----
    multcomp_method = 'bonferroni', # multiple comparisons correction, e.g. 'holm', 'fdr_bh', 'bonferroni'
    )
