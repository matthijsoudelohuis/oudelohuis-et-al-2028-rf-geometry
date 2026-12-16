# -*- coding: utf-8 -*-
"""
Sketch: which dimensions of the V1-PM noise covariance carry the collinear spatial structure? Projects the
covariance onto a geometry template (co-tuned collinear vs perpendicular surround) and computes the collinear
contrast of each SVD mode and of the cumulative modes; removal of dominant modes, a geometry-aligned subspace and
null models are still to do.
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
    ax.plot(np.arange(1, nmodes + 1), frac.T, color='grey', alpha=0.4)
    ax.plot(np.arange(1, nmodes + 1), np.nanmean(frac, axis=0), color='k')
    ax.axhline(1, linestyle=':', color='k')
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
