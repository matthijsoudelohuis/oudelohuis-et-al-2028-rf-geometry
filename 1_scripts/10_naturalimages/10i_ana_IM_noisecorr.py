# -*- coding: utf-8 -*-
"""
Natural images (IM, 5 sessions with repeats): do the within- and across-area noise correlations follow the functional
(RF) organization found with gratings and spontaneous activity? From the per-session results of 10h (linear RFs from
ridge regression, noise correlations from the image residuals, k = 0 / k = 1, signal correlations, RF similarity).
0. RF quality per area; RF position vs sparse noise (LPE13959); orientation distribution of the IM filters.
1. Noise correlation vs |ΔRF| (IM RFs) within V1, within PM and V1-PM: profiles (k0, k1), near - far per session
   (params['deltarf_center'], params['deltarf_surround']), fractions of significantly positive / negative pairs.
2. What predicts the noise correlation of a pair at matched |ΔRF|? Per session a regression of the noise
   correlation on |ΔRF| bin dummies + signal correlation + RF filter similarity (cosine, z-scored) + envelope overlap
   + Δori (iso vs ortho, for pairs with oriented filters), standardized coefficients, t-test across sessions.
3. Orientation frame: |ΔRF| rotated by the source filter's orientation (axial; static images: no direction), harmonic
   fit naive and stratified by the source orientation (geom_lib.fit_harmonic(strata=...), see 06q), iso (Δori <=
   22.5) and ortho (>= 67.5) pairs, within V1, PM and V1-PM: perpendicular enhancement (-4/pi * surround A2).
Pair measures are cross-fitted (10h, cell 5): source RF (position, orientation) from the filter fitted on presentation
1, target RF from presentation 2, filter similarity between presentation-1 and presentation-2 filters; with filters
fitted on the same trials, the noise correlation itself makes the filters of correlated pairs alike ('cos_same', kept
to show the size of that leak).
Inclusion: RF quality q = r_test / r_max > Q_THR and r_test > R_THR and explainable variance > EV_THR (both neurons), pairs >= params['min_dist'] um
apart; orientation analyses also filter OSI > OSI_THR (filter orientation selectivity) for both neurons.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from rfgeometry.utils.plot_lib import *  # get all the fixed color schemes
from rfgeometry.utils.geom_lib import fit_harmonic, harmonic_csi
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params

savedir     = pipeline_dir('10i_ana_IM_noisecorr', 'out')
resultdir   = pipeline_dir('10h_run_IM_rf_noisecorr', 'store')
SESSIONS    = ['LPE11495_2024_02_29', 'LPE11622_2024_03_27', 'LPE11998_2024_05_08', 'LPE12223_2024_06_11',
               'LPE13959_2025_02_24']
Q_THR       = 0.3       # RF quality (r_test / noise ceiling)
R_THR       = 0.15      # held-out prediction correlation
EV_THR      = 0.1       # explainable variance of the 10-repeat means; below it the ceiling is ~0 and q is meaningless
OSI_THR     = 0.2       # orientation selectivity of the filter spectrum (orientation analyses)
AREAPAIRS   = ['V1-V1', 'PM-PM', 'V1-PM']
redges      = np.arange(0, 55, 5)
rcent       = (redges[:-1] + redges[1:]) / 2
KS          = ['k0', 'k1']
missing     = [s for s in SESSIONS if not os.path.exists(os.path.join(resultdir, 'IM_%s.npz' % s))]
if missing:
    raise FileNotFoundError('run 10h_run_IM_rf_noisecorr first: %s' % missing)


def axial_diff(a, b):
    return np.abs(np.mod(a - b + 90, 180) - 90)


def session_pairs(sid):
    """All pairs (ordered: source i, target j) of the area pairs that pass the RF filters, with their variables."""
    d       = np.load(os.path.join(resultdir, 'IM_%s.npz' % sid))
    dx      = np.load(os.path.join(resultdir, 'IM_xfit_%s.npz' % sid))
    rf      = pd.read_csv(os.path.join(resultdir, 'IM_rf_%s.csv' % sid))
    good    = ((rf['q'] > Q_THR) & (rf['r_test'] > R_THR) & (rf['ev'] > EV_THR)).to_numpy()
    out     = []
    for ap in AREAPAIRS:
        a1, a2  = ap.split('-')
        src     = np.where(good & (rf['roi_name'] == a1).to_numpy())[0]
        tgt     = np.where(good & (rf['roi_name'] == a2).to_numpy())[0]
        if len(src) < 10 or len(tgt) < 10:
            continue
        S, T    = np.meshgrid(src, tgt, indexing='ij')
        S, T    = S.ravel(), T.ravel()
        keep    = (S != T) & (d['distmat_xy'][S, T] >= params['min_dist'])
        S, T    = S[keep], T[keep]
        daz     = rf['rf_az_IM_h2'].to_numpy()[T] - rf['rf_az_IM_h1'].to_numpy()[S]    # cross-fitted
        dele    = rf['rf_el_IM_h2'].to_numpy()[T] - rf['rf_el_IM_h1'].to_numpy()[S]
        ori     = np.deg2rad(rf['ori_IM_h1'].to_numpy()[S])
        x       = daz * np.cos(ori) + dele * np.sin(ori)          # along the source's orientation (collinear)
        y       = -daz * np.sin(ori) + dele * np.cos(ori)         # orthogonal to it
        P       = pd.DataFrame(dict(ap=ap, session_id=sid, src=S, tgt=T, r=np.hypot(daz, dele), x=x, y=y,
                                    theta=np.arctan2(y, x), k0=d['nc_k0'][S, T].astype(float),
                                    k1=d['nc_k1'][S, T].astype(float), lp0=d['nc_k0_logp'][S, T].astype(float),
                                    lp1=d['nc_k1_logp'][S, T].astype(float), sig=d['sig_corr'][S, T].astype(float),
                                    cos=dx['rf_cos_x'][S, T].astype(float), env=dx['rf_env_x'][S, T].astype(float),
                                    cos_same=d['rf_cos'][S, T].astype(float),
                                    dori=axial_diff(rf['ori_IM_h1'].to_numpy()[S], rf['ori_IM_h2'].to_numpy()[T]),
                                    ori_src=rf['ori_IM_h1'].to_numpy()[S],
                                    osi_ok=(rf['osi_IM_h1'].to_numpy()[S] > OSI_THR) & (rf['osi_IM_h2'].to_numpy()[T] > OSI_THR)))
        P['w']  = 0.5 if a1 == a2 else 1.0                        # unordered within-area pairs count once
        out.append(P)
    return pd.concat(out) if out else pd.DataFrame(), rf


def msp(v):
    v   = pd.Series(v).dropna()
    return v.mean(), v.sem(), (stats.ttest_1samp(v, 0).pvalue if len(v) > 2 else np.nan), len(v)


pairs, rfs  = {}, {}
for sid in SESSIONS:
    pairs[sid], rfs[sid] = session_pairs(sid)
    print(sid, pairs[sid].groupby('ap').size().to_dict())


#%% 0. RF quality, position vs sparse noise, orientation distribution
RF      = pd.concat([rf.assign(session_id=s) for s, rf in rfs.items()])
RF['good'] = (RF['q'] > Q_THR) & (RF['r_test'] > R_THR) & (RF['ev'] > EV_THR)
print(RF.groupby(['session_id', 'roi_name'])['good'].agg(['mean', 'sum']).round(2))
fig, axes = plt.subplots(1, 4, figsize=panel_figsize(4, 1))
for area, clr in zip(['V1', 'PM'], get_clr_areas(['V1', 'PM'])):
    axes[0].hist(RF.loc[(RF['roi_name'] == area) & (RF['ev'] > EV_THR), 'q'].clip(-0.5, 1.5), bins=40, histtype='step', color=clr, label=area,
                 density=True)
axes[0].axvline(Q_THR, color='k', ls=':', lw=0.5)
axes[0].set_xlabel('RF quality r_test / r_max')
axes[0].legend(frameon=False)
# sparse-noise RFs v2 (10h: block-center coordinates; the v1 RFs of celldata.csv sit half a block = 2.6 deg left and
# down on this 5 deg grid), shuffle-significant (rf_sig_F) instead of v1 r2 > 0.2
sn      = RF[(RF['session_id'] == 'LPE13959_2025_02_24') & RF['good'] & RF['rf_sig_F'].astype(bool)]
for ia, (c_im, c_sn, lab) in enumerate([('rf_az_IM', 'rf_az_F', 'azimuth'), ('rf_el_IM', 'rf_el_F', 'elevation')]):
    ax  = axes[1 + ia]
    ax.scatter(sn[c_sn], sn[c_im], s=1, c='k', alpha=0.3)
    r   = np.corrcoef(sn[c_sn], sn[c_im])[0, 1] if len(sn) > 3 else np.nan
    ax.set_title('%s: r = %.2f (n=%d)\nmedian IM - SN %+.1f deg' % (lab, r, len(sn), np.median(sn[c_im] - sn[c_sn])), fontsize=6)
    ax.set_xlabel('sparse noise (deg)')
    ax.set_ylabel('natural images (deg)')
    lim = [min(sn[c_sn].min(), sn[c_im].min()), max(sn[c_sn].max(), sn[c_im].max())] if len(sn) else [0, 1]
    ax.plot(lim, lim, 'r:', lw=0.5)
for area, clr in zip(['V1', 'PM'], get_clr_areas(['V1', 'PM'])):
    o   = RF.loc[RF['good'] & (RF['osi_IM'] > OSI_THR) & (RF['roi_name'] == area), 'ori_IM']
    axes[3].hist(o, bins=np.arange(0, 181, 15), histtype='step', color=clr, density=True, label='%s (n=%d)' % (area, len(o)))
axes[3].set_xlabel('filter orientation (deg, 0 = horizontal)')
axes[3].legend(frameon=False, fontsize=5)
fig.tight_layout()
my_savefig(fig, savedir, 'IM_RF_quality_position_orientation')
if len(sn):
    print('sparse noise (v2) vs IM, LPE13959 (n=%d): az r=%.2f, el r=%.2f, median IM - SN az %+.1f el %+.1f deg, '
          'median |d| = %.1f deg' % (
        len(sn), np.corrcoef(sn['rf_az_F'], sn['rf_az_IM'])[0, 1], np.corrcoef(sn['rf_el_F'], sn['rf_el_IM'])[0, 1],
        np.median(sn['rf_az_IM'] - sn['rf_az_F']), np.median(sn['rf_el_IM'] - sn['rf_el_F']),
        np.median(np.hypot(sn['rf_az_F'] - sn['rf_az_IM'], sn['rf_el_F'] - sn['rf_el_IM']))))


#%% 1. Noise correlation vs |ΔRF|: profiles, near - far, fractions of significant pairs
alpha_lp    = -np.log10(params['corr_thr'] / 2)                   # one-sided -log10 p at the two-sided alpha
prof_rows, nf_rows = [], []
for sid, P in pairs.items():
    for ap, G in P.groupby('ap'):
        G   = G[G['r'] <= redges[-1]]
        ib  = np.digitize(G['r'], redges) - 1
        for k, lp in [('k0', 'lp0'), ('k1', 'lp1')]:
            for b in range(len(rcent)):
                m   = ib == b
                if m.sum() < params['min_counts']:
                    continue
                prof_rows.append(dict(session_id=sid, ap=ap, k=k, r=rcent[b], mean=np.average(G[k][m], weights=G['w'][m]),
                                      posf=np.average(G[lp][m] > alpha_lp, weights=G['w'][m]),
                                      negf=np.average(G[lp][m] < -alpha_lp, weights=G['w'][m]), n=m.sum()))
            near    = (G['r'] >= params['deltarf_center'][0]) & (G['r'] <= params['deltarf_center'][1])
            far     = (G['r'] >= params['deltarf_surround'][0]) & (G['r'] <= params['deltarf_surround'][1])
            if near.sum() >= params['min_counts'] and far.sum() >= params['min_counts']:
                nf_rows.append(dict(session_id=sid, ap=ap, k=k, near=G.loc[near, k].mean(), far=G.loc[far, k].mean(),
                                    near_minus_far=G.loc[near, k].mean() - G.loc[far, k].mean()))
prof    = pd.DataFrame(prof_rows)
nf      = pd.DataFrame(nf_rows)
nf.to_csv(os.path.join(savedir, 'IM_near_far.csv'), index=False)
fig, axes = plt.subplots(3, len(AREAPAIRS), figsize=panel_figsize(len(AREAPAIRS), 3), squeeze=False)
for iap, ap in enumerate(AREAPAIRS):
    for ist, st in enumerate(['mean', 'posf', 'negf']):
        ax  = axes[ist, iap]
        for k, clr in zip(KS, ['grey', 'k']):
            g   = prof[(prof['ap'] == ap) & (prof['k'] == k)].groupby('r')[st]
            if len(g.mean()) == 0:
                continue
            ax.errorbar(g.mean().index, g.mean(), g.sem(), color=clr, marker='o', ms=2, label=k)
        ax.set_title(ap, fontsize=6)
        ax.set_xlabel('|ΔRF| (deg, IM RFs)')
        ax.set_ylabel({'mean': 'noise corr.', 'posf': 'frac. sig. pos.', 'negf': 'frac. sig. neg.'}[st])
        if ist == 0:
            nfk = nf[(nf['ap'] == ap)]
            txt = '\n'.join('%s near-far %+.4f p=%.3f' % ((k,) + tuple(np.array(msp(nfk.loc[nfk['k'] == k, 'near_minus_far']))[[0, 2]]))
                            for k in KS if (nfk['k'] == k).sum() > 2)
            ax.text(0.98, 0.95, txt, transform=ax.transAxes, ha='right', va='top', fontsize=5)
axes[0, 0].legend(frameon=False, fontsize=5)
fig.tight_layout()
my_savefig(fig, savedir, 'IM_noisecorr_vs_deltaRF')
print(nf.groupby(['ap', 'k'])['near_minus_far'].agg(['mean', 'sem', 'count']).round(4))


#%% 2. Predictors of the noise correlation at matched |ΔRF|: per-session standardized regression
coef_rows = []
for sid, P in pairs.items():
    for ap, G in P.groupby('ap'):
        G   = G[(G['r'] <= redges[-1])].copy()
        if len(G) < 500:
            continue
        G['rb'] = np.digitize(G['r'], redges)
        Dm  = pd.get_dummies(G['rb'], prefix='rb', drop_first=True).astype(float)
        for spec, cols, sub in [('base', ['sig', 'cos', 'env'], np.ones(len(G), bool)),
                                ('same', ['sig', 'cos_same', 'env'], np.ones(len(G), bool)),
                                ('ori', ['sig', 'cos', 'env', 'iso'], G['osi_ok'].to_numpy())]:
            H   = G[sub].copy()
            H['iso'] = (H['dori'] <= 22.5).astype(float) - (H['dori'] >= 67.5).astype(float)  # +1 iso, -1 ortho, 0 mid
            if len(H) < 500:
                continue
            Z   = (H[cols] - H[cols].mean()) / H[cols].std()
            Xd  = np.column_stack([np.ones(len(H)), Dm[sub].to_numpy(), Z.to_numpy()])
            for k in KS:
                b   = np.linalg.lstsq(Xd, H[k].to_numpy(), rcond=None)[0][-len(cols):]
                coef_rows += [dict(session_id=sid, ap=ap, spec=spec, k=k, term=c, beta=bb) for c, bb in zip(cols, b)]
coefs   = pd.DataFrame(coef_rows)
coefs.to_csv(os.path.join(savedir, 'IM_noisecorr_predictors_per_session.csv'), index=False)
ctab    = []
for (ap, spec, k, term), G in coefs.groupby(['ap', 'spec', 'k', 'term']):
    m, s, p, n = msp(G['beta'])
    ctab.append(dict(ap=ap, spec=spec, k=k, term=term, beta=m, sem=s, p=p, nses=n))
ctab    = pd.DataFrame(ctab)
ctab.to_csv(os.path.join(savedir, 'IM_noisecorr_predictors.csv'), index=False)
print(ctab.round(5).to_string())
fig, axes = plt.subplots(1, len(AREAPAIRS), figsize=panel_figsize(len(AREAPAIRS), 1), sharey=True, squeeze=False)
terms   = ['sig', 'cos', 'env', 'iso']
tlabels = ['signal corr.', 'RF filter similarity', 'RF envelope overlap', 'iso vs ortho (Δori)']
for iap, ap in enumerate(AREAPAIRS):
    ax  = axes[0, iap]
    for ik, (k, clr) in enumerate(zip(KS, ['grey', 'k'])):
        for it, term in enumerate(terms):
            spec = 'ori' if term == 'iso' else 'base'
            r_  = ctab[(ctab['ap'] == ap) & (ctab['spec'] == spec) & (ctab['k'] == k) & (ctab['term'] == term)]
            if len(r_) == 0:
                continue
            ax.errorbar(it + (ik - 0.5) * 0.25, r_['beta'], r_['sem'], marker='o', ms=3, color=clr, ls='none',
                        label=k if it == 0 else None)
            if r_['p'].iloc[0] < 0.05:
                ax.text(it + (ik - 0.5) * 0.25, r_['beta'].iloc[0] + r_['sem'].iloc[0], '*', ha='center', fontsize=6)
    ax.axhline(0, color='grey', lw=0.5, ls=':')
    ax.set_xticks(range(len(terms)), tlabels, rotation=40, ha='right')
    ax.set_title('%s (at matched |ΔRF|)' % ap, fontsize=6)
axes[0, 0].set_ylabel('noise corr. per SD of predictor')
axes[0, 0].legend(frameon=False, fontsize=5)
fig.tight_layout()
my_savefig(fig, savedir, 'IM_noisecorr_predictors')


#%% 3. Orientation frame: harmonic fits (naive and stratified by the source orientation), iso / ortho
h_rows  = []
for sid, P in pairs.items():
    for ap, G in P.groupby('ap'):
        G   = G[(G['r'] <= redges[-1]) & G['osi_ok']]
        G   = G.assign(stratum=(np.round(G['ori_src'] / 30) % 6).astype(int))   # 6 source orientation bins
        for sel, m in [('iso', G['dori'] <= 22.5), ('ortho', G['dori'] >= 67.5), ('all', np.ones(len(G), bool))]:
            H   = G[m]
            if len(H) < 1000:
                continue
            row = dict(session_id=sid, ap=ap, sel=sel, npairs=len(H))
            for k in KS:
                for meth, st in [('naive', None), ('stratified', H['stratum'].to_numpy())]:
                    f   = fit_harmonic(H['r'], H['theta'], H[k], redges, weights=H['w'], direction=False, strata=st)
                    row['%s_%s' % (meth, k)] = -harmonic_csi(f, redges)
            h_rows.append(row)
harm    = pd.DataFrame(h_rows)
harm.to_csv(os.path.join(savedir, 'IM_orientation_frame_harmonic.csv'), index=False)
htab    = []
for (ap, sel), G in harm.groupby(['ap', 'sel']):
    for c in [c for c in G.columns if c.startswith(('naive', 'stratified'))]:
        m, s, p, n = msp(G[c])
        htab.append(dict(ap=ap, sel=sel, measure=c, perp_enh=m, sem=s, p=p, nses=n))
htab    = pd.DataFrame(htab)
htab.to_csv(os.path.join(savedir, 'IM_orientation_frame_summary.csv'), index=False)
print(htab.round(5).to_string())

fig, axes = plt.subplots(1, len(AREAPAIRS), figsize=panel_figsize(len(AREAPAIRS), 1), sharey=True, squeeze=False)
for iap, ap in enumerate(AREAPAIRS):
    ax  = axes[0, iap]
    for isel, sel in enumerate(['iso', 'ortho', 'all']):
        for ic, (c, clr, mfc) in enumerate([('naive_k0', 'grey', 'none'), ('stratified_k0', 'grey', 'grey'),
                                            ('naive_k1', 'k', 'none'), ('stratified_k1', 'k', 'k')]):
            v   = harm.loc[(harm['ap'] == ap) & (harm['sel'] == sel), c].dropna()
            if len(v) < 3:                                        # PM-PM iso / ortho: 2 sessions
                continue
            m, s, p, n = msp(v)
            xp  = isel + (ic - 1.5) * 0.18
            ax.errorbar(xp, m, s, marker='o', ms=3, color=clr, mfc=mfc, ls='none', label=c.replace('_', ' ') if isel == 2 else None)
            if p < 0.05:
                ax.text(xp, m + s, '*', ha='center', fontsize=6)
    ax.axhline(0, color='grey', lw=0.5, ls=':')
    ax.set_xticks(range(3), ['iso', 'ortho', 'all'])
    ax.set_xlim(-0.5, 2.5)
    ax.set_title(ap, fontsize=6)
axes[0, 0].set_ylabel('perpendicular enhancement\n(perp. - coll., surround, corr.)')
axes[0, 0].legend(frameon=False, fontsize=5)
fig.tight_layout()
my_savefig(fig, savedir, 'IM_orientation_frame')


#%% 4. Example RF fits (10h, cell 6): neurons at fixed percentiles of the RF quality per area, not hand-picked
D       = np.load(os.path.join(resultdir, 'IM_examples.npz'))
rf      = rfs['LPE13959_2025_02_24']
ny, nx  = int(D['ny']), int(D['nx'])
fig, axes = plt.subplots(len(D['ex']), 4, figsize=panel_figsize(4, len(D['ex'])))
for i, n in enumerate(D['ex']):
    c   = rf.iloc[n]
    for j, (key, ttl) in enumerate([('W', 'filter, both presentations'), ('W1', 'presentation 1'), ('W2', 'presentation 2')]):
        ax  = axes[i, j]
        F   = D[key][:, i].reshape(ny, nx)
        v   = np.abs(F).max()
        ax.pcolormesh(D['az_c'], D['el_c'], F, cmap='RdBu_r', vmin=-v, vmax=v, shading='nearest', rasterized=True)
        if c['rf_sig_F']:
            ax.plot(c['rf_az_F'], c['rf_el_F'], 'k+', ms=5, mew=0.8)      # sparse-noise RF center (v2, significant)
        ax.plot(c['rf_az_IM'], c['rf_el_IM'], 'o', mfc='none', mec='k', ms=5, mew=0.6)
        ax.set_xlim(max(0, c['rf_az_IM'] - 35), min(135, c['rf_az_IM'] + 35))
        ax.set_aspect('equal')
        ax.set_title(('%s, q = %.2f\n' % (c['roi_name'], c['q']) if j == 0 else '') + ttl, fontsize=6)
        ax.set_xlabel('azimuth (deg)')
        if j == 0:
            ax.set_ylabel('elevation (deg)')
    ax  = axes[i, 3]
    ax.errorbar(D['pred'][:, i], D['obs'][:, i], D['obs_sem'][:, i], fmt='o', ms=1.5, color='k', ecolor='lightgrey', elinewidth=0.4)
    ax.set_xlabel('predicted response')
    ax.set_ylabel('measured (10 repeats)')
    ax.set_title('100 held-out images: r = %.2f\n(ceiling %.2f)' % (c['r_test'], np.sqrt(c['ev'])), fontsize=6)
fig.tight_layout()
my_savefig(fig, savedir, 'IM_example_RF_fits')


#%% 5. Noise correlation vs cross-fitted filter similarity, for near and distant RFs (raw data behind section 2)
cedges  = np.arange(-0.25, 0.51, 0.125)
ccent   = (cedges[:-1] + cedges[1:]) / 2
rows_c  = []
for sid, P in pairs.items():
    for ap, G in P.groupby('ap'):
        for rl, (r0, r1) in {'0-10': (0, 10), '10-20': (10, 20), '20-50': (20, 50)}.items():
            H   = G[(G['r'] >= r0) & (G['r'] < r1)]
            ib  = np.digitize(H['cos'], cedges) - 1
            for b in range(len(ccent)):
                m   = ib == b
                if m.sum() >= params['min_counts']:
                    rows_c.append(dict(session_id=sid, ap=ap, dRF=rl, cos=ccent[b], k1=H.loc[m, 'k1'].mean(), n=m.sum()))
simprof = pd.DataFrame(rows_c)
fig, axes = plt.subplots(1, len(AREAPAIRS), figsize=panel_figsize(len(AREAPAIRS), 1), squeeze=False)
for iap, ap in enumerate(AREAPAIRS):
    ax  = axes[0, iap]
    for rl, clr in zip(['0-10', '10-20', '20-50'], ['k', 'tab:blue', 'tab:orange']):
        g   = simprof[(simprof['ap'] == ap) & (simprof['dRF'] == rl)].groupby('cos')['k1']
        g   = g.agg(['mean', 'sem', 'count']).query('count >= 3')
        ax.errorbar(g.index, g['mean'], g['sem'], color=clr, marker='o', ms=2, label='|ΔRF| %s°' % rl)
    ax.axhline(0, color='grey', lw=0.5, ls=':')
    ax.set_title(ap, fontsize=6)
    ax.set_xlabel('RF filter similarity (cross-fitted cosine)')
axes[0, 0].set_ylabel('noise corr. (k1)')
axes[0, 0].legend(frameon=False, fontsize=5)
fig.tight_layout()
my_savefig(fig, savedir, 'IM_noisecorr_vs_filter_similarity')
