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
    calciumversion  = 'deconv', # 'dF' or 'deconv': which dataset version analyses load (dataset_<protocol>_<calciumversion>_...).
                                # deconv datasets are divided by each neuron's meanF (see 01a_create_datasets.py)
    filter_hp_SP    = 0.01,     # high-pass cutoff (Hz) some older scripts apply to SP traces. NOT applied in the datasets
    trace_corr_binwidth = 0.5,  # s, traces are averaged in bins of this width before computing trace correlations
    noise_min_trials = 10,      # min. trials per stimulus condition for it to enter the per-condition noise corr/cov
    vm_nboot        = 100,      # bootstrap samples (trials resampled per direction) for the double von Mises tuning fit (01a)

    # ---- Session and neuron selection ----
    areas           = ['V1','PM'],
    # Sessions excluded because of too much z-drift (was hard-coded in each script as a session list):
    exclude_sessions_drift = ['LPE12013_2024_05_02','LPE10884_2023_10_20','LPE09830_2023_04_12'],
    filter_nearby   = True,
    radius          = 50,       # distance in um to look for nearby (labeled) cells
    minnneurons     = 10,       # minimum number of neurons in labeled or unlabeled population to include session
    # No noise_level filter on neurons (params['noise_thr'] = 20 removed December 2026; corr_lib noise_thr=None).

    # ---- Layers ----
    # Depth (um) splitting superficial 'L2/3' from deep 'L5' (assign_layer2). NB: scripts used 250 (GR) and
    # 275 (SP); this is the single value to use from now on.
    layer_splitdepth = 250,

    # ---- Receptive fields ----
    rf_type         = 'F',      # which RF estimate to use for delta RF ('F','Fneu','Fsmooth', ...)
    rf_r2_thr       = 0.2,      # neurons with RF fit R2 below this get their RF estimated from nearby neurons
    rf_smooth_radius = 50,      # um, radius for smoothing RF estimates from neighbours (smooth_rf)
    rf_outlier_thr_V1 = 20,     # deg, max deviation of a neuron's RF from its neighbours (exclude_outlier_rf)
    rf_outlier_thr_PM = 40,
    r2_thr          = 0.1,      # RF fit R2 to include a neuron in delta RF pair analyses (rf_r2_thr is for smoothing)

    # ---- Delta anatomical distance ----
    min_dist        = 15,       # um, min anatomical distance of a pair (excludes overlapping ROIs / neuropil)
    binresolution   = 10,       # deg, bin size of the (rotated) delta RF maps and radial profiles

    # ---- Delta RF geometry ----
    centerthr       = 20,       # deg, radius of the circle drawn in 2D map plots (RAI and CSI use deltarf_center/deltarf_surround)
    deltarf_center  = (0, 15),  # deg, center = matched-RF pairs: 0 <= delta RF <= 15 (near vs far measures, angular center bins, RAI)
    deltarf_surround = (20, 50),# deg, surround = distant-RF pairs: 20 <= delta RF <= 50 (near vs far measures, angular surround bins, CSI, RAI)
    deltarf_max     = 75,       # deg, max delta RF included in binned analyses (extend for PM, see analysis plan)
    min_counts      = 50,       # min number of pairs in a delta RF bin to show/use it
    gaussian_sigma  = 1,        # bins, smoothing of 2D delta RF heatmaps (display only)
    rotate_prefori  = True,     # rotate delta RF by the source neuron's preferred orientation (collinear maps)
    tuned_thr       = 50,       # tuning filter for pairs: >1 = keep neurons above the (100-x)th percentile of gOSI,
                                # <1 = tuning_var threshold, 0 = no filter

    # ---- Correlations ----
    corr_type       = 'noise_corr', # correlation measure for the trial-based protocols (GR, GN)
    corr_type_SP    = 'trace_corr', # correlation measure for spontaneous activity (SP, not trial-based)
    corr_thr        = 0.01,     # two-sided alpha of the per-pair significance test (01b <corr>_logp, corr_lib.corr_sign_masks)
    still_thr       = 0.5,      # cm/s, trials with mean running speed (respmat_runspeed) below this are stationary
    run_thr         = 2,        # cm/s, trials above this are running (state-split noise correlations, 01b; 12_*)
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
