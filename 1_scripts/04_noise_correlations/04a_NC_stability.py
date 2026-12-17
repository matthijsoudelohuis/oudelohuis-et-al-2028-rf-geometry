"""
Stability of signal and noise correlations across a GR session: both are computed separately on the first and the
second half of the trials (same method as 01b: noise correlations per direction, then averaged; signal correlations
as split-half correlations of the direction means) and the two halves are compared. Heatmaps for an example session,
correlation between halves for all sessions.
"""
#%% ###################################################
import copy
import numpy as np
import matplotlib.pyplot as plt

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.utils.corr_lib import compute_signal_noise_correlation

from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
from rfgeometry.utils.plot_lib import *
savedir = pipeline_dir('04a_NC_stability', 'out')

nhalves = 2
seed    = 0     # signal correlations use a random split of trials within each half

#%% Helper functions
def corr_halves(ses):
    """Signal and noise correlations (N x N x 2) of the first and second half of the trials of a GR session."""
    K       = ses.respmat.shape[1]
    N       = ses.respmat.shape[0]
    SC      = np.full((N, N, nhalves), np.nan)
    NC      = np.full((N, N, nhalves), np.nan)
    for ihalf in range(nhalves):
        idx             = np.arange(int(ihalf * K / nhalves), int((ihalf + 1) * K / nhalves))
        tmp             = copy.copy(ses)     # shallow copy: the dataset session is not modified
        tmp.respmat     = ses.respmat[:, idx]
        tmp.respmat_runspeed = ses.respmat_runspeed[idx]
        tmp.trialdata   = ses.trialdata.iloc[idx].reset_index(drop=True)
        np.random.seed(seed)
        tmp             = compute_signal_noise_correlation([tmp], uppertriangular=False)[0]
        SC[:, :, ihalf] = tmp.sig_corr
        NC[:, :, ihalf] = tmp.noise_corr
    return SC, NC

def corr_between_halves(data):
    """Pearson correlation between the pairwise values (upper triangle) of the two halves."""
    N       = data.shape[0]
    triu    = np.triu_indices(N, k=1)
    x, y    = data[:, :, 0][triu], data[:, :, 1][triu]
    ok      = ~np.isnan(x) & ~np.isnan(y)
    return np.corrcoef(x[ok], y[ok])[0, 1]

#%% Load example session
sessions, nSessions = load_dataset('dataset_GR_%s_1_exampleses' % params['calciumversion'])
ises        = 0
ses_id      = sessions[ises].session_id
SC, NC      = corr_halves(sessions[ises])

#%% Heatmaps of signal and noise correlations in each half of the example session
fig, axes = plt.subplots(2, nhalves, figsize=panel_figsize(nhalves, 2))
for irow, (data, label) in enumerate(zip([SC, NC], ['Signal corr.', 'Noise corr.'])):
    lim = np.nanpercentile(np.abs(data), 95)
    for ihalf in range(nhalves):
        ax = axes[irow, ihalf]
        im = ax.imshow(data[:, :, ihalf], cmap='coolwarm', vmin=-lim, vmax=lim, interpolation='none')
        ax.set_title('%s - half %d' % (label, ihalf + 1))
        ax.set_xticks([])
        ax.set_yticks([])
    axes[irow, 0].set_ylabel('r(halves) = %1.2f' % corr_between_halves(data))
    fig.colorbar(im, ax=axes[irow, :].tolist(), shrink=0.8)
fig.suptitle(ses_id)
my_savefig(fig, savedir, 'SC_NC_halves_heatmaps_%s' % ses_id)

#%% Correlation between halves for all sessions
sessions, nSessions = load_dataset('dataset_GR_%s_2_all' % params['calciumversion'])

r_halves = np.full((nSessions, 2), np.nan)     # columns: signal, noise
for ises, ses in enumerate(sessions):
    SC, NC = corr_halves(ses)
    r_halves[ises, 0] = corr_between_halves(SC)
    r_halves[ises, 1] = corr_between_halves(NC)

#%% Plot correlation between halves across sessions
labels  = ['Signal', 'Noise']
fig, ax = plt.subplots(1, 1, figsize=panel_figsize(1, 1))
for i in range(2):
    ax.scatter(np.full(nSessions, i) + np.random.uniform(-0.1, 0.1, nSessions), r_halves[:, i],
               s=6, color='grey', alpha=0.6)
    m, sem = np.nanmean(r_halves[:, i]), np.nanstd(r_halves[:, i]) / np.sqrt(np.sum(~np.isnan(r_halves[:, i])))
    ax.errorbar(i + 0.25, m, yerr=sem, fmt='o', color='k', markersize=3)
ax.set_xticks([0, 1])
ax.set_xticklabels(labels)
ax.set_xlim([-0.5, 1.5])
ax.set_ylim([0, 1])
ax.set_ylabel('Corr. 1st vs 2nd half')
ax.set_title('GR, %d sessions' % nSessions)
my_savefig(fig, savedir, 'SC_NC_halves_r_allsessions')

print('Signal corr. r(halves): %1.2f +- %1.2f' % (np.nanmean(r_halves[:, 0]), np.nanstd(r_halves[:, 0]) / np.sqrt(nSessions)))
print('Noise corr.  r(halves): %1.2f +- %1.2f' % (np.nanmean(r_halves[:, 1]), np.nanstd(r_halves[:, 1]) / np.sqrt(nSessions)))
