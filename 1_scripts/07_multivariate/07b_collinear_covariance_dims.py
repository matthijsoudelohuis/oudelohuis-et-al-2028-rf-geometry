# -*- coding: utf-8 -*-
"""
IDEA / SKETCH: which dimensions of the V1-PM covariance carry the collinear spatial structure?

Motivation
    The pairwise maps (06_rf_geometry) show that V1-PM noise correlations depend on the RF offset relative to
    the preferred orientation (collinear vs perpendicular surround) and on delta ori. Pairwise correlations
    mix many sources of shared variability: a dominant, global mode (arousal, running, gain; see
    05_deltaRF_correlations behavior vs residual, and Rosenbaum et al. 2016 where center-surround structure
    only appeared after removing the dominant mode) and finer, feature-specific structure. A pairwise map
    cannot tell whether the collinear structure is
        (a) part of the dominant low-dimensional shared fluctuations (e.g. a gain mode whose loadings happen to
            be geometrically organized), or
        (b) carried by a small number of separate dimensions (a geometry-specific "communication subspace"), or
        (c) spread over many weak dimensions (fine-scale, connectivity-like structure).
    The goal is to find the dimension(s) of the cross-area covariance that depend on collinearly oriented
    spatial alignment, and how much of the covariance they account for.

Definitions (per session, GR noise covariance, V1 = source x, PM = target y; and the reverse PM-V1)
    C       N_V1 x N_PM cross-area noise covariance (residuals after subtracting the mean per orientation)
    G       N_V1 x N_PM geometry template for each pair, using the source neuron's preferred orientation to
            rotate delta RF (as in 06_rf_geometry):
                +1  co-tuned pair (delta ori < 22.5) with the target RF in the collinear surround
                -1  co-tuned pair with the target RF in the perpendicular surround
                 0  otherwise (center pairs, ortho-tuned pairs, untuned neurons, no RF)
            Variants: graded template from the measured collinear map of the other sessions
            (leave-one-session-out, to avoid circularity); separate templates per delta ori.
    CSI(C)  collinear contrast of a matrix: mean over G=+1 pairs minus mean over G=-1 pairs (the pairwise
            effect in 06 is CSI(C) != 0)

Analyses
    1. Mode-wise contrast. SVD of C = sum_k s_k u_k v_k^T. For each mode, the collinear contrast of its
       rank-1 part, CSI(s_k u_k v_k^T), and the cumulative CSI of the rank-k approximation. Is the
       contrast captured by the first mode(s), or does it build up over many modes?
    2. Removal. Remove the top-k shared dimensions (joint PCA / factor analysis of V1+PM residuals, or the
       behavior-predicted subspace from RRR on running, pupil and video PCs) and recompute CSI(C) as a
       function of k. If the effect survives removal of the dominant modes it is not a gain artifact.
    3. Geometry-aligned subspace. Find the rank-r subspace of C that is most aligned with G: the top
       singular vectors of C restricted to the template (C o |G|), or the u, v that maximize u^T (C o G) v.
       Measure the fraction of cross-area covariance in that subspace and its dimensionality
       (participation ratio), cross-validated over trials (fit on half the trials, test CSI and variance on
       the other half).
    4. Nulls. Shuffle preferred orientations within area (breaks the collinear rotation but keeps RF and
       tuning distributions), or rotate all delta RF vectors by a random angle; compare CSI per mode and
       the aligned-subspace variance with the null.
    5. Comparisons: V1-V1 and PM-PM vs V1-PM; feedforward (V1lab sources) vs feedback (PMlab sources);
       running vs stationary trials; GR vs SP (SP: covariance of the full traces).

Status: sketch. Cells below run on dataset_GR_dF_2_all but nothing has been checked yet. Verify the
delta RF rotation against 06a_validation_collinear.py before interpreting anything.
Matthijs Oude Lohuis, 2026, Champalimaud Center
"""

#%% ###################################################
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.utils.params import params
from rfgeometry.utils.plot_lib import *
from rfgeometry.paths import pipeline_dir

savedir = pipeline_dir('07b_collinear_covariance_dims', 'out')

#%% Parameters (sketch values; move to params.py once settled)
rf_type         = params['rf_type']
r2_thr          = params['r2_thr']
noise_thr       = params['noise_thr']
centerthr       = params['centerthr']   # deg, pairs within this delta RF are 'center' and excluded
surroundmax     = 50                    # deg, outer edge of the surround
angle_halfwidth = 22.5                  # deg, half-width of the collinear and perpendicular sectors
dori_cotuned    = 22.5                  # deg, max delta ori for a co-tuned pair
nmodes          = 20

#%% Load data
sessions, nSessions = load_dataset('dataset_GR_%s_2_all' % params['calciumversion'])

#%% Helper functions
def noise_residuals(ses):
    """Neurons x trials residuals: response minus the mean response to the same orientation."""
    resp    = ses.respmat
    oris    = ses.trialdata['Orientation'].to_numpy()
    res     = np.empty_like(resp)
    for ori in np.unique(oris):
        idx         = oris == ori
        res[:, idx] = resp[:, idx] - resp[:, idx].mean(axis=1, keepdims=True)
    return res

def neuron_filter(ses, area):
    """Neurons of one area with a reliable RF, low noise level and a preferred orientation."""
    cd = ses.celldata
    return np.where((cd['roi_name'] == area) &
                    (cd['rf_r2_' + rf_type] > r2_thr) &
                    (cd['noise_level'] < noise_thr) &
                    (~np.isnan(cd['pref_ori'])))[0]

def geometry_template(ses, idx_source, idx_target):
    """+1 co-tuned collinear surround, -1 co-tuned perpendicular surround, 0 otherwise.
    Delta RF (target minus source, + az right, + el up) is rotated by the source neuron's preferred
    orientation (0 = horizontal bar), so that x is collinear and y orthogonal to the preferred orientation.
    TODO check sign/axis convention against 06a_validation_collinear.py.
    NB: with the discrete GR orientations, co-tuned pairs share the same preferred orientation, so this
    template is symmetric and V1-PM and PM-V1 give identical results. They only differ once the template
    includes non-co-tuned pairs (per delta ori) or uses graded orientation estimates."""
    cd      = ses.celldata
    az      = cd['rf_az_' + rf_type].to_numpy()
    el      = cd['rf_el_' + rf_type].to_numpy()
    ori     = cd['pref_ori'].to_numpy() % 180
    d_az    = az[idx_target][None, :] - az[idx_source][:, None]
    d_el    = el[idx_target][None, :] - el[idx_source][:, None]
    theta   = np.deg2rad(ori[idx_source])[:, None]
    x_col   = d_az * np.cos(theta) + d_el * np.sin(theta)   # along the preferred orientation
    y_ort   = -d_az * np.sin(theta) + d_el * np.cos(theta)  # perpendicular to it
    dist    = np.hypot(x_col, y_ort)
    angle   = np.rad2deg(np.arctan2(np.abs(y_ort), np.abs(x_col)))  # 0 = collinear axis, 90 = perpendicular
    dori    = np.abs((ori[idx_target][None, :] - ori[idx_source][:, None] + 90) % 180 - 90)

    surround = (dist > centerthr) & (dist < surroundmax) & (dori < dori_cotuned)
    G = np.zeros(dist.shape)
    G[surround & (angle < angle_halfwidth)]         = 1
    G[surround & (angle > 90 - angle_halfwidth)]    = -1
    return G

def csi_contrast(M, G):
    """Collinear minus perpendicular mean of matrix M over the template pairs."""
    return np.nanmean(M[G == 1]) - np.nanmean(M[G == -1])

#%% 1. Mode-wise collinear contrast of the cross-area covariance
areapairs   = [('V1', 'PM'), ('PM', 'V1')]
csi_mode    = np.full((nSessions, len(areapairs), nmodes), np.nan)   # contrast of each rank-1 mode
csi_cum     = np.full((nSessions, len(areapairs), nmodes), np.nan)   # contrast of the rank-k approximation
csi_full    = np.full((nSessions, len(areapairs)), np.nan)
var_mode    = np.full((nSessions, len(areapairs), nmodes), np.nan)   # fraction of squared covariance per mode

for ises, ses in tqdm(enumerate(sessions), total=nSessions, desc='Mode-wise collinear contrast'):
    res = noise_residuals(ses)
    for iap, (source, target) in enumerate(areapairs):
        idx_s, idx_t = neuron_filter(ses, source), neuron_filter(ses, target)
        if len(idx_s) < nmodes or len(idx_t) < nmodes:
            continue
        X   = res[idx_s] - res[idx_s].mean(axis=1, keepdims=True)
        Y   = res[idx_t] - res[idx_t].mean(axis=1, keepdims=True)
        C   = X @ Y.T / (X.shape[1] - 1)
        G   = geometry_template(ses, idx_s, idx_t)
        U, s, Vt = np.linalg.svd(C, full_matrices=False)
        csi_full[ises, iap] = csi_contrast(C, G)
        var_mode[ises, iap] = s[:nmodes]**2 / np.sum(s**2)
        Ck = np.zeros_like(C)
        for k in range(nmodes):
            Mk                      = s[k] * np.outer(U[:, k], Vt[k])
            Ck                      += Mk
            csi_mode[ises, iap, k]  = csi_contrast(Mk, G)
            csi_cum[ises, iap, k]   = csi_contrast(Ck, G)

#%% Plot: cumulative collinear contrast (normalized to the full matrix) vs number of modes
fig, axes = plt.subplots(1, 2, figsize=panel_figsize(2, 1))
for iap, (source, target) in enumerate(areapairs):
    ax      = axes[iap]
    frac    = csi_cum[:, iap] / csi_full[:, iap][:, None]
    ax.plot(np.arange(1, nmodes + 1), frac.T, color='grey', alpha=0.4, linewidth=0.5)
    ax.plot(np.arange(1, nmodes + 1), np.nanmean(frac, axis=0), color='k', linewidth=1.5)
    ax.axhline(1, linestyle=':', color='k', linewidth=0.5)
    ax.set_xlabel('Number of modes')
    ax.set_ylabel('Collinear contrast\n(fraction of full)')
    ax.set_title('%s-%s' % (source, target))
sns.despine(fig=fig,top=True,right=True,offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'CSI_cumulative_modes_GR_%dsessions' % nSessions)

#%% 2. Removal of the dominant shared dimensions (TODO)
# Joint PCA of [X; Y] residuals, project out the top k components, recompute C and csi_contrast(C, G) for
# k = 0..10. Same with the behavior-predicted subspace (RRRlib.regress_out_behavior_modulation).

#%% 3. Geometry-aligned subspace (TODO)
# Split trials in halves. On the train half, take the top-r singular vectors of (C_train o G); on the test half
# measure the variance of C_test in that subspace and csi_contrast of its projection. Compare with the same
# number of top singular vectors of C_test itself (variance ceiling) and with the shuffle null.

#%% 4. Nulls (TODO)
# Shuffle 'pref_ori' within each area (keeping RFs), rebuild G, repeat 1 and 3; 100+ shuffles per session.

# %%
