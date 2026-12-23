# -*- coding: utf-8 -*-
"""
Rotated delta RF geometry of within-area trace correlations during spontaneous activity (SP; V1-V1 and PM-PM), as 06d,
with the preferred orientation from the double von Mises fit of the same-day GR session (01a, vm_* columns) instead of
the argmax of the trial-averaged responses. Does the collinear / perpendicular structure of the maps change when each
source neuron's delta RF is rotated by its continuous von Mises orientation, with only well-fitted neurons?

Neurons: RF fit r2 > params['r2_thr'] and a proper von Mises fit: cross-validated r2 (even / odd trials) > VM_R2CV_THR
and bootstrap SD of the preferred orientation < VM_ORISD_THR (keeps ~57% of V1 and ~46% of PM neurons with an RF, about
as many as the 06d tuning filter tuning_var > 0.05). Delta ori is computed from the same continuous orientations
(0-90 deg) and binned into iso-tuned (0-22.5) and ortho-tuned (67.5-90) pairs.

Three variants, same pipeline (bin_corr_deltarf_ses and the harmonic fits of geom_lib take celldata['pref_ori'] and
ses.delta_pref; each variant sets them, so the helpers are unchanged):
    vm              von Mises orientation (continuous), von Mises-filtered neurons
    argmax_vmsel    argmax orientation (22.5 deg steps), the same von Mises-filtered neurons: isolates the orientation
                    estimate from the neuron selection
    argmax_06d      argmax orientation, the 06d tuning filter (tuning_var > 0.05): the 06d reference
Measures per session (surround, params['deltarf_surround']): sector CSI = collinear - perpendicular mean correlation
(collinear_selectivity_index), and the harmonic CSI (4/pi * surround A2 at matched |delta RF|, geom_lib.fit_harmonic),
naive and stratified by the source's preferred orientation (22.5 deg bins; removes the composition confound of
06p/06q, see CLAUDE.md). Tests across sessions: CSI != 0 (t-test, Wilcoxon), iso vs ortho (paired), vm vs argmax
(paired, same sessions).
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.loaddata.pairwise import load_pairwise
from rfgeometry.loaddata.session_info import report_sessions
from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.corr_lib import *
from rfgeometry.utils.geom_lib import extract_pairs, fit_harmonic, harmonic_csi
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
savedir = pipeline_dir('06t_SP_geometry_vonmises', 'out')

VM_R2CV_THR     = 0.5       # cross-validated r2 of the von Mises fit
VM_ORISD_THR    = 10        # deg, bootstrap SD of the von Mises preferred orientation
TVAR_06D        = 0.05      # tuning_var threshold of 06d (its local override of params['tuned_thr'])
VARIANTS        = ['vm', 'argmax_vmsel', 'argmax_06d']
DORI_GROUPS     = {'iso': [0, 22.5], 'ortho': [67.5, 90]}
STRATA_BIN      = 22.5      # deg, bins of the source preferred orientation for the stratified harmonic fit
areapairs       = ['V1-V1', 'PM-PM']
clrs_ap         = get_clr_area_pairs(areapairs)

#%% Load the SP dataset (sessions with GR tuning, which have the von Mises fit) and the 01b trace correlations
sessions, nSessions = load_dataset('dataset_SP_%s_2_all' % params['calciumversion'])
sessions            = [ses for ses in sessions if ses.sessiondata['tuning_protocol'][0] == 'GR']
nSessions           = len(sessions)
for ses in sessions:
    del ses.calciumdata
sessions            = load_pairwise(sessions, protocol='SP', corr_fields=[params['corr_type_SP']],
                                    pair_fields=['distmat_xy'])
report_sessions(sessions)
assert all('vm_pref_ori' in ses.celldata for ses in sessions), 'no von Mises fit in the SP dataset: rerun 01a'
for ses in sessions:                                    # keep the argmax preference
    ses.celldata['pref_ori_argmax'] = ses.celldata['pref_ori'].astype(float)

def delta_ori_matrix(pref):
    """Delta preferred orientation (0-90 deg) of all pairs, NaN where either preference is NaN."""
    d = np.abs(pref[:, None] - pref[None, :]) % 180
    return np.minimum(d, 180 - d)

def set_variant(sessions, variant):
    """Set celldata['pref_ori'] (NaN for excluded neurons: bin_corr_deltarf_ses and extract_pairs then leave them out)
    and ses.delta_pref for a variant; returns the tuned_thr to pass on."""
    for ses in sessions:
        cd      = ses.celldata
        vm_ok   = (cd['vm_r2_cv'] > VM_R2CV_THR) & (cd['vm_pref_ori_sd'] < VM_ORISD_THR)
        if variant == 'vm':
            pref = cd['vm_pref_ori'].where(vm_ok)
        elif variant == 'argmax_vmsel':
            pref = cd['pref_ori_argmax'].where(vm_ok)
        elif variant == 'argmax_06d':
            pref = cd['pref_ori_argmax']
        cd['pref_ori']  = pref.to_numpy(dtype=float)
        ses.delta_pref  = delta_ori_matrix(cd['pref_ori'].to_numpy())
    return TVAR_06D if variant == 'argmax_06d' else 0

def n_neurons(sessions, variant, tuned_thr):
    """Median number of neurons per session and area that enter the maps (RF r2, preference, tuning filter)."""
    rows = []
    for ses in sessions:
        cd  = ses.celldata
        ok  = (cd['rf_r2_' + params['rf_type']] > params['r2_thr']) & cd['pref_ori'].notna()
        if tuned_thr:
            ok &= cd['tuning_var'] > tuned_thr
        for a in ['V1', 'PM']:
            rows.append(dict(variant=variant, area=a, n=np.sum(ok & (cd['roi_name'] == a)),
                             frac=np.mean(ok[cd['roi_name'] == a])))
    return pd.DataFrame(rows)

#%% Binning per variant: all pairs, iso and ortho (one pass), sector CSI and the harmonic CSI (naive and stratified)
redges      = np.arange(0, 55, 5)
dsel        = {'all': None, **DORI_GROUPS}
res, csi, hcsi, ncells = {}, {}, {}, []
for variant in VARIANTS:
    tuned_thr   = set_variant(sessions, variant)
    ncells.append(n_neurons(sessions, variant, tuned_thr))
    binkwargs   = dict(areapairs=areapairs, layerpairs=' ', projpairs=' ', corr_type=params['corr_type_SP'],
                       binresolution=params['binresolution'], rotate_prefori=params['rotate_prefori'],
                       r2_thr=params['r2_thr'], rf_type=params['rf_type'], tuned_thr=tuned_thr)
    res[variant] = bin_corr_deltarf_ses(sessions, deltaoris=list(dsel.values()), method='mean', **binkwargs)
    bincenters_2d, bincenters_angle = res[variant][0], res[variant][10]
    # sector CSI per group and session: (groups, sessions, areapairs)
    csi[variant] = collinear_selectivity_index(res[variant][8], bincenters_angle, res[variant][9], axis=2)[..., 0, 0]

    # harmonic CSI at matched |delta RF|, naive and stratified by the source's preferred orientation
    H = np.full((2, len(dsel), nSessions, len(areapairs)), np.nan)     # (naive / strat, groups, sessions, areapairs)
    for ises, ses in enumerate(sessions):
        strata_all = np.round(np.mod(ses.celldata['pref_ori'].to_numpy(float), 180) / STRATA_BIN) % (180 / STRATA_BIN)
        for iap, ap in enumerate(areapairs):
            P = extract_pairs(ses, ap, corr_type=params['corr_type_SP'], rf_type=params['rf_type'],
                              r2_thr=params['r2_thr'], tuned_thr=tuned_thr, rmax=redges[-1])
            for ig, rng in enumerate(dsel.values()):
                sel = np.ones(len(P['r']), bool) if rng is None else (P['dori'] >= rng[0]) & (P['dori'] <= rng[1])
                if sel.sum() < 10 * params['min_counts']:
                    continue
                for istr, st in enumerate([None, strata_all[P['src'][sel]]]):
                    fit = fit_harmonic(P['r'][sel], P['theta'][sel], P['corr'][sel], redges, weights=P['w'][sel],
                                       strata=st)
                    H[istr, ig, ises, iap] = harmonic_csi(fit, redges)
    hcsi[variant] = H
set_variant(sessions, 'vm')
ncells = pd.concat(ncells)
print(ncells.groupby(['variant', 'area'])[['n', 'frac']].median().round(2))

#%% Maps per variant: rows V1-V1, PM-PM; columns all pairs, iso-tuned, ortho-tuned (mean over sessions)
for variant in VARIANTS:
    fig = plot_2D_mean_corr_dori(res[variant][1], res[variant][2], bincenters_2d,
                                 ['all', 'iso 0-22.5', 'ortho 67.5-90'], areapairs=areapairs,
                                 layerpairs=' ', projpairs=' ', centerthr=params['centerthr'],
                                 min_counts=params['min_counts'], gaussian_sigma=params['gaussian_sigma'], cmap='magma')
    my_savefig(fig, savedir, 'Collinear_DeltaRF_2D_iso_ortho_%s_%s_SP' % (variant, params['corr_type_SP']))

#%% Iso vs ortho sector CSI per session (06d style, two-sided tests), per variant
for variant in VARIANTS:
    fig, table = plot_csi_cotuned_orthogonal(csi[variant][1:], sessions, areapairs, clrs_ap,
                                             {'co-tuned': DORI_GROUPS['iso'], 'orthogonal': DORI_GROUPS['ortho']})
    my_savefig(fig, savedir, 'Collinear_CSI_iso_ortho_%s_%s_SP' % (variant, params['corr_type_SP']))

#%% Statistics: CSI != 0 per group, iso - ortho (paired), for sector and harmonic (naive, stratified) CSI
def test_row(x, **keys):
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return dict(**keys, n=len(x), mean=np.nan, sem=np.nan, p_t=np.nan, p_w=np.nan)
    return dict(**keys, n=len(x), mean=x.mean(), sem=stats.sem(x), p_t=stats.ttest_1samp(x, 0).pvalue,
                p_w=stats.wilcoxon(x).pvalue)

measures = lambda v: {'sector': csi[v], 'harmonic': hcsi[v][0], 'harmonic strat': hcsi[v][1]}
rows = []
for variant in VARIANTS:
    for mname, M in measures(variant).items():
        for iap, ap in enumerate(areapairs):
            for ig, g in enumerate(dsel):
                rows.append(test_row(M[ig, :, iap], variant=variant, measure=mname, areapair=ap, group=g))
            rows.append(test_row(M[1, :, iap] - M[2, :, iap], variant=variant, measure=mname, areapair=ap,
                                 group='iso - ortho'))
csistats = pd.DataFrame(rows)
csistats.to_csv(os.path.join(savedir, 'CSI_stats_variants_%s_SP.csv' % params['corr_type_SP']), index=False)
with pd.option_context('display.width', 200, 'display.max_rows', 200):
    print(csistats.round(4))

#%% von Mises vs argmax with the same neurons, and vs the 06d reference: paired over sessions, iso-tuned CSI
rows = []
for mname in ['sector', 'harmonic', 'harmonic strat']:
    for ref in ['argmax_vmsel', 'argmax_06d']:
        for iap, ap in enumerate(areapairs):
            for ig, g in enumerate(dsel):
                d = measures('vm')[mname][ig, :, iap] - measures(ref)[mname][ig, :, iap]
                rows.append(test_row(d, measure=mname, comparison='vm - %s' % ref, areapair=ap, group=g))
vmcomp = pd.DataFrame(rows)
vmcomp.to_csv(os.path.join(savedir, 'CSI_vm_vs_argmax_%s_SP.csv' % params['corr_type_SP']), index=False)
with pd.option_context('display.width', 200, 'display.max_rows', 200):
    print(vmcomp.round(4))

#%% Summary figure: CSI per variant (x) for all / iso / ortho pairs, rows = measures, columns = area pairs
gclrs   = {'all': 'grey', 'iso': '#3b4cc0', 'ortho': '#b40426'}
mnames  = ['sector', 'harmonic', 'harmonic strat']
fig, axes = plt.subplots(len(mnames), len(areapairs), figsize=panel_figsize(len(areapairs), len(mnames)),
                         sharex=True, squeeze=False)
for im, mname in enumerate(mnames):
    for iap, ap in enumerate(areapairs):
        ax = axes[im, iap]
        for ig, g in enumerate(dsel):
            for iv, variant in enumerate(VARIANTS):
                r = csistats[(csistats.variant == variant) & (csistats.measure == mname) & (csistats.areapair == ap)
                             & (csistats.group == g)].iloc[0]
                x = iv + (ig - 1) * 0.22
                ax.errorbar(x, r['mean'], yerr=r['sem'], fmt='o', ms=2.5, color=gclrs[g],
                            label=g if (iv == 0) else None)
                if np.isfinite(r.p_w) and r.p_w < 0.05:
                    ax.text(x, r['mean'] + r['sem'], '*', ha='center', va='bottom', fontsize=7, color=gclrs[g])
        ax.axhline(0, color='k', lw=0.5, ls=':')
        ax.set_xticks(range(len(VARIANTS)), VARIANTS, rotation=30, ha='right', fontsize=5)
        ax.set_title('%s, %s CSI' % (ap, mname), color=clrs_ap[iap], fontsize=6)
        ax.set_ylabel('Collinear - perpendicular\n(trace corr.)')
axes[0, -1].legend(frameon=False, fontsize=5, loc='upper left', bbox_to_anchor=(1, 1))
sns.despine(fig=fig, top=True, right=True, offset=3)
plt.tight_layout()
my_savefig(fig, savedir, 'CSI_summary_variants_%s_SP' % params['corr_type_SP'])

# %%
