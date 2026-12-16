# -*- coding: utf-8 -*-
"""
Analysis of 04c_run_pipeline_grid: how analysis choices change three established results, quantified per session
and compared across sessions.
    E1  within-area decay of correlations with anatomical distance   near 15-50 um vs far 300-500 um (range 15-500)
    E2  within-area decay with delta RF                              near 0-10 deg vs far 35-50 deg (range 0-50)
    E3  across V1-PM decay with delta RF, all / co-tuned (dori <= 22.5) / ortho-tuned (> 75) pairs; same bins as E2.
        Only GR and the SP sessions tuned from GR (GN: no fine preferred orientation).
Per session and configuration two unit-free measures, signed so that > 0 means the expected decay:
    d   (mean near - mean far) / SD over the near and far pairs (standardized difference)
    r   -Pearson correlation between pair values and distance (or delta RF) over the range, from the binned sums
        (bins of 5 um / 2.5 deg; R2 of a pair-level linear fit = r^2)
Reliability across sessions: mean, SEM, t = mean/SEM, fraction of sessions > 0. Choices are compared
(a) one factor at a time from the current default pipeline and (b) as marginal main effects (per session averaged
over all other factors, then across sessions). E1 uses rf_type 'F' (the RF type only enters E1 via the r2 filters).
Within area, effects are computed per area (V1-V1, PM-PM); 'within' is their average per session.
"""

#%% ###################################################
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from glob import glob
from scipy.stats import wilcoxon

from rfgeometry.loaddata.get_data_folder import get_data_folder
from rfgeometry.paths import pipeline_dir
from rfgeometry.utils.params import params
from rfgeometry.utils.plot_lib import *  # shared colors, styling, panel_figsize, my_savefig, format_pval

RUNDIR      = pipeline_dir('04c_run_pipeline_grid', 'store', create=False)
savedir     = pipeline_dir('04d_ana_pipeline_grid', 'out')
storedir    = pipeline_dir('04d_ana_pipeline_grid', 'store')

protocols   = ['GR', 'GN', 'SP']
calciumversions = ['dF', 'deconv']
min_counts  = params['min_counts']      # min pairs in the near and in the far bin of a session

EFFECTS = {  # near, far, range (lower inclusive, upper exclusive), in um or deg
    'E1': dict(near=(15, 50), far=(300, 500), rng=(15, 500)),
    'E2': dict(near=(0, 10),  far=(35, 50),   rng=(0, 50)),
    'E3': dict(near=(0, 10),  far=(35, 50),   rng=(0, 50)),
}
EFFECT_LABELS = {'E1': 'E1: distance (within)', 'E2': '$\\Delta$RF (within)', 'E3': '$\\Delta$RF (V1-PM)'}

# Aggregations over the stored pair groups (area pair | plane pair | depth pair):
WITHIN_AREAS = {'V1-V1': ['V1-V1'], 'PM-PM': ['PM-PM']}   # 'within' = mean of the two areas' effects (added below)
PLANES       = {'all': ['same', 'diff'], 'same': ['same'], 'diff': ['diff']}
DEPTHS       = {'all': ['sup-sup', 'deep-deep', 'sup-deep'], 'sup-sup': ['sup-sup'], 'deep-deep': ['deep-deep'],
                'sup-deep': ['sup-deep']}
TCLASSES     = {'all': ['cotuned', 'orthotuned', 'other'], 'cotuned': ['cotuned'], 'orthotuned': ['orthotuned']}

# Baseline for one-factor-at-a-time comparisons: the default pipeline before this analysis (params until 2026-12-16:
# calciumversion 'dF', rf_type 'Fsmooth'); fixed here so the comparison does not change with params.
BASELINE = {'GR': dict(calcium='dF', variant='noise_corr_cond', filter='none', rf_type='Fsmooth',
                       plane='all', depth='all', area='within', tclass='all'),
            'SP': dict(calcium='dF', variant='trace_corr', filter='none', rf_type='Fsmooth',
                       plane='all', depth='all', area='within', tclass='all')}
BASELINE['GN'] = BASELINE['GR']
FACTORS = ['calcium', 'variant', 'filter', 'rf_type', 'plane', 'depth', 'area']
SHORT   = {'noise_corr_cond': 'NC cond', 'noise_corr_pool': 'NC pool', 'noise_corr_condFA': 'NC cond-FA',
           'noise_cov_cond': 'Ncov cond', 'noise_cov_pool': 'Ncov pool', 'noise_cov_condFA': 'Ncov cond-FA',
           'raw_corr': 'raw corr', 'raw_cov': 'raw cov', 'trace_corr': 'trace corr', 'trace_cov': 'trace cov',
           'trace_corr_FA': 'trace corr-FA', 'trace_cov_FA': 'trace cov-FA'}   # tick labels

#%% Helper functions: effect sizes from binned sums
def binsel(centers, lohi):
    return (centers >= lohi[0]) & (centers < lohi[1])

def effect_sizes(S, SS, N, centers, eff):
    """d and r (both > 0 for decay) from sums S, sums of squares SS and counts N with bins on the last axis."""
    near, far, rng = (binsel(centers, eff[k]) for k in ['near', 'far', 'rng'])
    with np.errstate(invalid='ignore', divide='ignore'):
        Sn, SSn, Nn = S[..., near].sum(-1), SS[..., near].sum(-1), N[..., near].sum(-1)
        Sf, SSf, Nf = S[..., far].sum(-1), SS[..., far].sum(-1), N[..., far].sum(-1)
        Nt  = Nn + Nf
        mu  = (Sn + Sf) / Nt
        sd  = np.sqrt((SSn + SSf) / Nt - mu ** 2)
        d   = (Sn / Nn - Sf / Nf) / sd
        c   = centers[rng]
        n, Sy, Syy = N[..., rng].sum(-1), S[..., rng].sum(-1), SS[..., rng].sum(-1)
        Sx, Sxx, Sxy = (N[..., rng] * c).sum(-1), (N[..., rng] * c ** 2).sum(-1), (S[..., rng] * c).sum(-1)
        r   = -(n * Sxy - Sx * Sy) / np.sqrt((n * Sxx - Sx ** 2) * (n * Syy - Sy ** 2))
    bad = (Nn < min_counts) | (Nf < min_counts)
    d[bad], r[bad] = np.nan, np.nan
    return d, r, Nn, Nf

def group_masks(groups, areas, planes=PLANES, depths=DEPTHS):
    """0/1 matrix (aggregations x groups) and the (area, plane, depth) label of every aggregation."""
    parts   = [g.split('|') for g in groups]
    labels, rows = [], []
    for a, al in areas.items():
        for p, pl in planes.items():
            for dp, dl in depths.items():
                rows.append([(x[0] in al) and (x[1] in pl) and (x[2] in dl) for x in parts])
                labels.append((a, p, dp))
    return np.array(rows, dtype=float), labels

def blockdeg_of(protocol, session_id):
    animal, date = session_id[:8], session_id[9:]
    f = os.path.join(get_data_folder(), protocol, animal, date, 'sessiondata.csv')
    sd = pd.read_csv(f, nrows=1)
    return sd['RF_blockdeg'][0] if 'RF_blockdeg' in sd else np.nan

def to_long(arrs, axes, base):
    """Flatten arrays (same shape, named by `arrs` keys) with axis labels `axes` (list of (name, labels))."""
    idx = pd.MultiIndex.from_product([lab for _, lab in axes], names=[n for n, _ in axes]).to_frame(index=False)
    for k, v in arrs.items():
        idx[k] = v.reshape(-1)
    for k, v in base.items():
        idx[k] = v
    return idx

#%% Compute per-session effects for every configuration
def session_effects(path, protocol, calciumversion):
    r       = np.load(path)
    sid     = os.path.splitext(os.path.basename(path))[0]
    V, F, R = list(r['variants']), list(r['filters']), list(r['rf_types'])
    groups  = list(r['groups'])
    dc      = (r['dist_edges'][:-1] + r['dist_edges'][1:]) / 2
    rc      = (r['drf_edges'][:-1] + r['drf_edges'][1:]) / 2
    base    = dict(protocol=protocol, session_id=sid, calcium=calciumversion,
                   tuning_protocol=str(r['tuning_protocol']), blockdeg=blockdeg_of(protocol, sid))
    out     = []

    # E1 and E2: within-area aggregations
    Mw, labw = group_masks(groups, WITHIN_AREAS)
    dist    = np.einsum('svfrgb,ag->svfrab', r['dist'], Mw)                  # 3, V, F, R, A, B
    drfw    = np.einsum('svfrgtb,ag->svfrab', r['drf'], Mw)
    for eff, arr, c in [('E1', dist, dc), ('E2', drfw, rc)]:
        d, rr, nn, nf = effect_sizes(arr[0], arr[1], arr[2], c, EFFECTS[eff])
        if eff == 'E1':     # E1 does not depend on the RF type apart from the r2 filters: keep rf_type 'F'
            iF = R.index('F')
            d, rr, nn, nf = (x[:, :, [iF]] for x in (d, rr, nn, nf))
            Rl = ['F']
        else:
            Rl = R
        ax = [('variant', V), ('filter', F), ('rf_type', Rl), ('agg', range(len(labw)))]
        df = to_long(dict(d=d, r=rr, n_near=nn, n_far=nf), ax, dict(base, effect=eff, tclass='all'))
        out.append(df.join(pd.DataFrame(labw, columns=['area', 'plane', 'depth']), on='agg').drop(columns='agg'))

    # E3: across-area aggregations x tuning class (plane is always different for across-area pairs)
    if protocol == 'GR' or (protocol == 'SP' and base['tuning_protocol'] == 'GR'):
        Ma, laba = group_masks(groups, {'V1-PM': ['V1-PM']}, planes={'all': ['same', 'diff']})
        tcl      = list(r['tuneclasses'])
        Mt       = np.array([[t in tl for t in tcl] for tl in TCLASSES.values()], dtype=float)
        drfa     = np.einsum('svfrgtb,ag,kt->svfrakb', r['drf'], Ma, Mt)        # 3, V, F, R, A, K, B
        d, rr, nn, nf = effect_sizes(drfa[0], drfa[1], drfa[2], rc, EFFECTS['E3'])
        ax = [('variant', V), ('filter', F), ('rf_type', R), ('agg', range(len(laba))), ('tclass', list(TCLASSES))]
        df = to_long(dict(d=d, r=rr, n_near=nn, n_far=nf), ax, dict(base, effect='E3'))
        out.append(df.join(pd.DataFrame(laba, columns=['area', 'plane', 'depth']), on='agg').drop(columns='agg'))
    return pd.concat(out, ignore_index=True)

dfs = []
for protocol in protocols:
    for calciumversion in calciumversions:
        files = sorted(glob(os.path.join(RUNDIR, '%s_%s' % (protocol, calciumversion), '*.npz')))
        print('%s %s: %d sessions' % (protocol, calciumversion, len(files)))
        dfs += [session_effects(f, protocol, calciumversion) for f in files]
df = pd.concat(dfs, ignore_index=True)

# 'within' = average of the V1-V1 and PM-PM effects of a session (both required). Pooling the pairs of both areas
# instead mixes area differences into the near/far contrast (PM pairs have larger delta RF and other mean levels).
w   = df[df['area'].isin(['V1-V1', 'PM-PM'])]
idx = [c for c in df.columns if c not in ['area', 'd', 'r', 'n_near', 'n_far']]
w   = w.groupby(idx, dropna=False, observed=True).agg(d=('d', lambda x: x.mean() if x.notna().sum() == 2 else np.nan),
                                                       r=('r', lambda x: x.mean() if x.notna().sum() == 2 else np.nan),
                                                       n_near=('n_near', 'sum'), n_far=('n_far', 'sum')).reset_index()
w['area'] = 'within'
df  = pd.concat([df, w[df.columns]], ignore_index=True)
for c in ['protocol', 'session_id', 'calcium', 'variant', 'filter', 'rf_type', 'area', 'plane', 'depth', 'tclass',
          'effect', 'tuning_protocol']:
    df[c] = df[c].astype('category')
df.to_pickle(os.path.join(storedir, 'session_effects.pkl'))
print('%d rows (session x configuration x effect)' % len(df))

#%% Summaries across sessions
CONFIG = ['protocol', 'effect', 'calcium', 'variant', 'filter', 'rf_type', 'area', 'plane', 'depth', 'tclass']

def summarize(g, col='d'):
    x = g[col].dropna()
    n = len(x)
    sem = x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return pd.Series(dict(mean=x.mean(), sem=sem, t=x.mean() / sem if n > 1 else np.nan,
                          frac_pos=(x > 0).mean() if n else np.nan, n_ses=n,
                          mean_r=g['r'].mean(), n_near=g['n_near'].median(), n_far=g['n_far'].median()))

summ = df.groupby(CONFIG, observed=True).apply(summarize).reset_index()
summ.to_pickle(os.path.join(storedir, 'config_summary.pkl'))

def select(data, protocol, effect, **kw):
    """Rows of one protocol and effect, with the factors in kw fixed (others free)."""
    m = (data['protocol'] == protocol) & (data['effect'] == effect)
    for k, v in kw.items():
        m &= data[k] == v
    return data[m]

def baseline_kw(protocol, effect, vary=None):
    """Baseline settings for an effect, leaving out the factor `vary` and factors not defined for the effect."""
    kw = dict(BASELINE[protocol])
    if effect == 'E1':
        kw['rf_type'] = 'F'
    if effect == 'E3':
        kw.update(area='V1-PM', plane='all')
    kw.pop(vary, None)
    return kw

#%% One factor at a time from the baseline: per-session d for every level, figure per protocol
def ofat_table(protocol, effect, tclass='all'):
    rows = []
    for fac in FACTORS:
        if (effect == 'E3' and fac in ['plane', 'area']) or (effect == 'E1' and fac == 'rf_type'):
            continue
        kw  = baseline_kw(protocol, effect, vary=fac)
        kw['tclass'] = tclass
        sub = select(df, protocol, effect, **kw)
        ref = select(df, protocol, effect, **dict(kw, **{fac: baseline_kw(protocol, effect)[fac]}))
        ref = ref.set_index('session_id')['d']
        for lev, g in sub.groupby(fac, observed=True):
            x = g.set_index('session_id')['d'].dropna()
            both = pd.concat([x, ref], axis=1, join='inner').dropna()
            p = wilcoxon(both.iloc[:, 0], both.iloc[:, 1])[1] if len(both) > 5 and \
                not np.allclose(both.iloc[:, 0], both.iloc[:, 1]) else np.nan
            rows.append(dict(protocol=protocol, effect=effect, tclass=tclass, factor=fac, level=lev,
                             is_baseline=lev == baseline_kw(protocol, effect)[fac],
                             mean=x.mean(), sem=x.sem(), t=x.mean() / x.sem() if len(x) > 1 else np.nan,
                             frac_pos=(x > 0).mean(), n_ses=len(x), p_vs_baseline=p,
                             n_near=g['n_near'].median(), n_far=g['n_far'].median()))
    return pd.DataFrame(rows)

EFFECT_ROWS = {'GR': [('E1', 'all'), ('E2', 'all'), ('E3', 'all'), ('E3', 'cotuned')],
               'GN': [('E1', 'all'), ('E2', 'all')],
               'SP': [('E1', 'all'), ('E2', 'all'), ('E3', 'all'), ('E3', 'cotuned')]}
ofat = pd.concat([ofat_table(p, e, t) for p in protocols for e, t in EFFECT_ROWS[p]], ignore_index=True)
ofat.to_csv(os.path.join(savedir, 'ofat_effects.csv'), index=False)

for protocol in protocols:
    rows = EFFECT_ROWS[protocol]
    fig, axes = plt.subplots(len(rows), len(FACTORS), figsize=panel_figsize(len(FACTORS), len(rows)),
                             sharey='row', squeeze=False)
    for ir, (eff, tcl) in enumerate(rows):
        for ifac, fac in enumerate(FACTORS):
            ax  = axes[ir, ifac]
            sub = ofat[(ofat['protocol'] == protocol) & (ofat['effect'] == eff) & (ofat['tclass'] == tcl) &
                       (ofat['factor'] == fac)]
            if len(sub) == 0:
                ax.axis('off')
                continue
            xs = np.arange(len(sub))
            ax.bar(xs, sub['mean'], yerr=sub['sem'], color=np.where(sub['is_baseline'], 'k', 'grey'),
                   width=0.7, error_kw=dict(lw=0.5))
            for x, (_, s) in zip(xs, sub.iterrows()):
                if s['p_vs_baseline'] < 0.05:
                    ax.text(x, s['mean'] + s['sem'], '*', ha='center', va='bottom')
            ax.axhline(0, color='k', lw=0.5)
            ax.set_xticks(xs, [SHORT.get(l, l) for l in sub['level'].astype(str)], rotation=60, ha='right')
            if ir == 0:
                ax.set_title(fac)
            if ifac == 0:
                ax.set_ylabel('%s%s\nd (near - far)' % (EFFECT_LABELS[eff], '' if tcl == 'all' else ', ' + tcl))
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout()
    my_savefig(fig, savedir, 'ofat_%s' % protocol)

#%% Marginal main effects: per session, average d over all other factors, then across sessions
def main_effects(protocol, effect, tclass='all'):
    sub = select(df, protocol, effect, tclass=tclass)
    if effect == 'E1':
        sub = sub[sub['rf_type'] == 'F']
    rows = []
    for fac in FACTORS:
        if sub[fac].nunique() < 2:
            continue
        m = sub.groupby(['session_id', fac], observed=True)['d'].mean().unstack(fac)
        for lev in m.columns:
            x = m[lev].dropna()
            rows.append(dict(protocol=protocol, effect=effect, tclass=tclass, factor=fac, level=lev,
                             mean=x.mean(), sem=x.sem(), n_ses=len(x)))
    return pd.DataFrame(rows)

mains = pd.concat([main_effects(p, e, t) for p in protocols for e, t in EFFECT_ROWS[p]], ignore_index=True)
mains.to_csv(os.path.join(savedir, 'main_effects.csv'), index=False)

#%% Ranking of full pipelines by E1 and E2 (t across sessions), with E3 alongside
KEY = ['calcium', 'variant', 'filter', 'rf_type', 'plane', 'depth']
min_ses_frac = 0.75    # min fraction of a protocol's sessions with E1 and E2 for a pipeline to be ranked
def ranking(protocol):
    s  = summ[(summ['protocol'] == protocol) & (summ['area'] == 'within') & (summ['tclass'] == 'all')]
    e1 = s[s['effect'] == 'E1'].drop(columns='rf_type')
    e2 = s[s['effect'] == 'E2']
    cols = ['mean', 'sem', 't', 'frac_pos', 'n_ses', 'n_near', 'n_far']
    rk = e2[KEY + cols].merge(e1[[k for k in KEY if k != 'rf_type'] + cols],
                              on=[k for k in KEY if k != 'rf_type'], suffixes=('_E2', '_E1'))
    if protocol in ['GR', 'SP']:
        s3 = summ[(summ['protocol'] == protocol) & (summ['effect'] == 'E3') & (summ['plane'] == 'all')]
        for tcl in ['all', 'cotuned']:
            e3 = s3[s3['tclass'] == tcl][['calcium', 'variant', 'filter', 'rf_type', 'depth', 'mean', 't']]
            rk = rk.merge(e3.rename(columns={'mean': 'mean_E3_' + tcl, 't': 't_E3_' + tcl}),
                          on=['calcium', 'variant', 'filter', 'rf_type', 'depth'], how='left')
    rk['score'] = rk[['t_E1', 't_E2']].mean(axis=1)
    # t is unstable with few sessions: rank only pipelines with E1 and E2 in >= min_ses_frac of the sessions
    nses = df.loc[df['protocol'] == protocol, 'session_id'].nunique()
    rk['ranked'] = (rk['n_ses_E1'] >= min_ses_frac * nses) & (rk['n_ses_E2'] >= min_ses_frac * nses)
    return rk.sort_values(['ranked', 'score'], ascending=False)

ranks = {p: ranking(p) for p in protocols}
for p, rk in ranks.items():
    rk.to_csv(os.path.join(savedir, 'ranking_%s.csv' % p), index=False)

#%% Print summary
pd.set_option('display.width', 250, 'display.max_columns', 30, 'display.max_rows', 200)
for protocol in protocols:
    print('\n' + '=' * 100 + '\n%s: one factor at a time from the baseline %s' % (protocol, BASELINE[protocol]))
    o = ofat[ofat['protocol'] == protocol].copy()
    o['level'] = o['level'].astype(str) + np.where(o['is_baseline'], ' (base)', '')
    print(o[['effect', 'tclass', 'factor', 'level', 'mean', 'sem', 't', 'frac_pos', 'n_ses', 'p_vs_baseline',
             'n_near', 'n_far']].round(3).to_string(index=False))
    print('\n%s: top 15 pipelines by mean t of E1 and E2 (within area)' % protocol)
    cols = KEY + ['mean_E1', 't_E1', 'mean_E2', 't_E2', 'n_ses_E2', 'n_near_E2'] + \
           ([c for c in ranks[protocol].columns if c.startswith(('mean_E3', 't_E3'))]) + ['score']
    print(ranks[protocol][cols].head(15).round(3).to_string(index=False))

#%% RF block size (5 vs 9 deg sparse-noise blocks) at baseline
print('\nBaseline effects per RF block size (d, mean +- SEM over sessions):')
for protocol in protocols:
    for eff, tcl in EFFECT_ROWS[protocol]:
        b = select(df, protocol, eff, **dict(baseline_kw(protocol, eff), tclass=tcl))
        txt = ', '.join('%d deg: %.3f +- %.3f (n=%d)' % (bd, g['d'].mean(), g['d'].sem(), g['d'].notna().sum())
                        for bd, g in b.groupby('blockdeg'))
        print('  %s %s %-8s %s' % (protocol, eff, tcl, txt))

#%% Standardized decay curves: baseline vs best-ranked pipeline
def session_curve(protocol, sid, cfg, effect, tclass='all', rebin=5):
    """Standardized binned curve ((bin mean - mean) / SD over the range) of one session and configuration;
    for area 'within' the average of the V1-V1 and PM-PM curves."""
    if effect != 'E3' and cfg['area'] == 'within':
        cs = [session_curve(protocol, sid, dict(cfg, area=a), effect, tclass, rebin) for a in ['V1-V1', 'PM-PM']]
        return cs[0][0], np.nanmean([cs[0][1], cs[1][1]], axis=0)
    r   = np.load(os.path.join(RUNDIR, '%s_%s' % (protocol, cfg['calcium']), sid + '.npz'))
    iv, ifl, ir = list(r['variants']).index(cfg['variant']), list(r['filters']).index(cfg['filter']), \
                  list(r['rf_types']).index('F' if effect == 'E1' else cfg['rf_type'])
    groups = list(r['groups'])
    if effect == 'E3':
        M, _ = group_masks(groups, {'V1-PM': ['V1-PM']}, planes={'all': ['same', 'diff']},
                           depths={cfg['depth']: DEPTHS[cfg['depth']]})
        tsel = np.isin(r['tuneclasses'], TCLASSES[tclass])
        A, edges = np.einsum('sgtb,g->sb', r['drf'][:, iv, ifl, ir][:, :, tsel], M[0]), r['drf_edges']
    else:
        M, _ = group_masks(groups, {cfg['area']: WITHIN_AREAS[cfg['area']]}, planes={cfg['plane']: PLANES[cfg['plane']]},
                           depths={cfg['depth']: DEPTHS[cfg['depth']]})
        if effect == 'E1':
            A, edges = np.einsum('sgb,g->sb', r['dist'][:, iv, ifl, ir], M[0]), r['dist_edges']
        else:
            A, edges = np.einsum('sgtb,g->sb', r['drf'][:, iv, ifl, ir], M[0]), r['drf_edges']
    nb  = (A.shape[1] // rebin) * rebin
    A   = A[:, :nb].reshape(3, -1, rebin).sum(-1)
    c   = edges[:nb + 1:rebin][:-1] + np.diff(edges[:2]) * rebin / 2
    rng = binsel(c, EFFECTS[effect]['rng'])
    with np.errstate(invalid='ignore', divide='ignore'):
        mu  = A[0, rng].sum() / A[2, rng].sum()
        sd  = np.sqrt(A[1, rng].sum() / A[2, rng].sum() - mu ** 2)
        y   = np.where(A[2] >= min_counts, (A[0] / A[2] - mu) / sd, np.nan)
    return c[rng], y[rng]

def plot_curves(protocol, configs, labels, colors, name):
    effs = [('E1', 'all'), ('E2', 'all')] + ([('E3', 'cotuned')] if protocol in ['GR', 'SP'] else [])
    fig, axes = plt.subplots(1, len(effs), figsize=panel_figsize(len(effs), 1))
    for ax, (eff, tcl) in zip(axes, effs):
        for cfg, lab, clr in zip(configs, labels, colors):
            sids = select(df, protocol, eff, calcium=cfg['calcium'])['session_id'].unique()
            if eff == 'E3' and protocol == 'SP':
                sids = [s for s in sids if (df[(df['session_id'] == s)]['tuning_protocol'] == 'GR').any()]
            curves = [session_curve(protocol, s, cfg, eff, tcl) for s in sids]
            c = curves[0][0]
            Y = np.array([y for _, y in curves])
            m, se = np.nanmean(Y, 0), np.nanstd(Y, 0) / np.sqrt(np.sum(~np.isnan(Y), 0))
            ax.plot(c, m, color=clr, label=lab)
            ax.fill_between(c, m - se, m + se, color=clr, alpha=0.3, lw=0)
        ax.axhline(0, color='k', lw=0.5, ls=':')
        ax.set_xlabel('Anatomical distance ($\\mu$m)' if eff == 'E1' else '$\\Delta$RF (deg)')
        ax.set_ylabel('Correlation (z, within session)')
        ax.set_title(EFFECT_LABELS[eff] + ('' if tcl == 'all' else ', ' + tcl))
    sns.despine(fig=fig, top=True, right=True, offset=3)
    plt.tight_layout()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0), frameon=False, ncol=len(l))
    my_savefig(fig, savedir, name)

for protocol in protocols:
    best = ranks[protocol].iloc[0]
    cfg_best = dict(best[KEY]); cfg_best['area'] = 'within'
    cfg_base = dict(BASELINE[protocol])
    lab_best = 'best: ' + ', '.join(SHORT.get(str(best[k]), str(best[k])) for k in KEY)
    plot_curves(protocol, [cfg_base, cfg_best], ['baseline', lab_best], ['grey', 'k'], 'curves_baseline_best_%s' % protocol)

# %%
