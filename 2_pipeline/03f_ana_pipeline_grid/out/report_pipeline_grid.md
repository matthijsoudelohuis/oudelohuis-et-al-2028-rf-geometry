# Analysis choices for pairwise correlations: pipeline grid report

*03e_run_pipeline_grid / 03f_ana_pipeline_grid / 03g_NC_FA_distance, December 2026*

## Question

Pairwise correlations as a function of anatomical distance and ΔRF are noisy and depend on the neuron selection and
preprocessing. Before interpreting across-area interactions, we varied analysis choices systematically and measured
how they change three established results:

| | result | near | far | range |
|---|---|---|---|---|
| **E1** | correlations decay with anatomical distance within area | 15–50 µm | 300–500 µm | 15–500 µm |
| **E2** | correlations decay with ΔRF within area | 0–10° | 35–50° | 0–50° |
| **E3** | across V1–PM, correlations are highest for matched RFs and decay with ΔRF (all, co-tuned Δori ≤ 22.5°, ortho-tuned > 75°) | 0–10° | 35–50° | 0–50° |

E3 is weaker and treated as less indicative than E1 and E2. E3 uses GR and the SP sessions tuned from GR (GN has only
three center orientations, 60° apart).

## Data and grid

GR 12, GN 8, SP 18 sessions (V1 and PM, L2/3 and L5). Every combination of:

| factor | levels |
|---|---|
| calcium | dF/F, deconvolved (÷ meanF) |
| measure (GR, GN) | noise corr/cov per condition then averaged (`cond`); from residuals pooled over all trials (`pool`); raw trial responses (`raw`); per condition after removing per area the first factor of a one-factor FA (`condFA`); trace corr/cov |
| measure (SP) | trace corr/cov, with and without the first FA mode per area |
| neuron filter | none; noise level < 20; RF fit r² > 0.1; r² > 0.2; tuning_var > 0.025; OSI > 0.4 |
| RF estimate | F (soma fit), Fneu (neuropil fit), Fsmooth (neighbourhood median) |
| planes | all, same plane, different planes |
| depth (250 µm split) | all, L2/3–L2/3, L5–L5, mixed |
| area | V1–V1, PM–PM, average of both |

About 3000 combinations per session. Pairs closer than 15 µm are excluded. The per-condition noise correlations of the
grid match the stored ones from 01b_run_pairwise exactly (38 of 38 GR/GN runs).

## Measures

Per session and combination, unit-free and signed so that > 0 means the expected decay:

- **d** = (mean near − mean far) / SD of the near and far pairs: standardized difference.
- **r** = −Pearson correlation between pair value and distance (or ΔRF) over the range (R² of a pair-level fit = r²).

Reliability across sessions: mean ± SEM, **t** = mean / SEM, fraction of sessions > 0, Wilcoxon tests paired over
sessions. Within-area effects are computed per area and then averaged (pooling V1 and PM pairs mixes area differences
into the near/far contrast because PM pairs have larger ΔRF and different correlation levels; pooled, E2 dropped from
0.084 to 0.039). Pair-level d values are small (0.05–0.25) because single pairs are noisy, but each session contributes
10⁴–10⁵ pairs.

## Results per choice

Marginal main effects (d, mean ± SEM over sessions; per session averaged over all other choices). One-factor-at-a-time
comparisons from the previous default give the same picture (`ofat_effects.csv`, `ofat_<protocol>.png`).

| choice | E1 distance | E2 ΔRF within | E3 ΔRF V1–PM | conclusion |
|---|---|---|---|---|
| **RF estimate** | – | **F** 0.098 > Fsmooth 0.077 > Fneu 0.049 (GR) | **F** 0.049 vs Fsmooth 0.018, Fneu 0.008 (GR); SP 0.042 vs 0.007 / 0.005 | Largest single factor for E2 and E3, same in GR, GN and SP |
| **correlation vs covariance** | corr ≈ 3× cov (GR 0.17 vs 0.05) | corr > cov | ≈ | use correlations |
| **FA mode 1 removed (per area)** | strongest standardized effect (GR 0.149 → 0.256; t 6.7 → 9.7) | same size, more consistent (t 4.6 → 7.8) | no gain | see 03g below: removes an offset, not structure |
| **per condition vs pooled** | per condition better for correlations (GR 0.17 vs 0.14) | slightly better | ≈ | per condition; for covariances identical (equal trials per condition) |
| **raw trial responses** | below noise corr | below | ≈ | not useful |
| **dF vs deconv** | deconv slightly better in all protocols (+0.01–0.02) | same | ≈ | minor; deconv |
| **neuron filter** | r² > 0.1 +15 %; r² > 0.2 +70 % but only 9 of 12 GR sessions keep enough pairs | no effect with Fsmooth (its r² is 1 for interpolated RFs) | ≈ | r² > 0.1 on the F fit; noise, OSI, tuning filters add little |
| **same vs different plane** | different planes larger (GR 0.216 vs 0.123) | ≈ | – | all planes; near pairs across planes exist only between adjacent planes and include z distance |
| **depth** | similar | similar | positive only for mixed-depth pairs (GR 0.072; L2/3–L2/3 −0.038) | follow up with directed layer pairs |
| **area** | V1 > PM | V1 > PM | – | |

### FA mode removal (03g)

![](../../03g_NC_FA_distance/out/NC_vs_NC_FA_distance_deconv.png)

Removing the first FA mode per area subtracts an almost distance-independent offset (GR ≈ 0.03, GN ≈ 0.02–0.025,
SP ≈ 0.007 in V1 and 0.019 in PM). The absolute decay (near − far) stays the same or increases slightly
(GR V1 0.0083 → 0.0098, PM 0.0075 → 0.0107; GN PM p = 0.023; other comparisons n.s.). The larger standardized effect
with FA therefore comes from removing a shared, distance-independent component and its variance, not from adding
distance-dependent structure. It is a useful separate measure of local structure, not a replacement for the noise
correlation itself.

## Best pipelines

Ranked by the mean t of E1 and E2, among pipelines with both effects in ≥ 75 % of a protocol's sessions
(`ranking_<protocol>.csv`). The single top pipeline is selected from many on the same sessions, so its t is optimistic;
the per-factor results above are more trustworthy.

| | pipeline | E1 d (t) | E2 d (t) | E3 co-tuned d (t) |
|---|---|---|---|---|
| GR previous default | dF, noise corr cond, no filter, Fsmooth | 0.149 (6.7) | 0.084 (4.6) | 0.027 (1.6) |
| GR | deconv, noise corr cond-FA, noise filter, **F**, same plane | 0.237 (19) | 0.143 (13) | 0.052 (3.2) |
| SP previous default | dF, trace corr, no filter, Fsmooth | 0.16 | 0.07 | ≈ 0 |
| SP | deconv, trace corr-FA, r² > 0.1, **F**, same plane | 0.187 (17) | 0.138 (19) | 0.050 (2.5) |

![](curves_baseline_best_GR.png)
![](curves_baseline_best_SP.png)

With F RFs the across-area co-tuned SP curve falls from +0.04 to −0.015 z (within session); with Fsmooth it is flat.

## Decisions

1. **RF estimate: F** (soma fit) for ΔRF, `params['rf_type'] = 'F'`.
2. **Calcium: deconvolved** (÷ meanF), `params['calciumversion'] = 'deconv'`.
3. **Measure:** correlations, not covariances. GR/GN noise correlations per stimulus condition, then averaged; SP trace
   correlations.
4. **FA mode removal:** report as a separate measure of local structure, not as the default.
5. **Neuron filter:** RF fit r² > 0.1 (`params['r2_thr']`) for ΔRF analyses.
6. **Within area:** analyse V1 and PM separately (or average per-area effects); do not pool pairs across areas.

## Caveats and follow-ups

- **Selection:** about 1000 pipelines on the same sessions; use the per-factor results, not the single winner.
- **ΔRF vs distance:** within-area ΔRF is partly confounded with anatomical distance (not controlled here). F is less
  spatially smoothed than Fsmooth and Fneu, so this confound does not explain why F performs best.
- **Depth and E3:** mixed-depth pairs combine V1 L2/3–PM L5 and V1 L5–PM L2/3; split by direction (FF/FB question).
- **RF block size:** sessions from May 2024 on used 9° sparse-noise blocks (`RF_blockdeg`); GR E2 is weaker there
  (0.044 vs 0.093) but with only 2 sessions.
- **Different-plane E1:** the larger effect may be geometric (adjacent planes, z distance).

## Files

`2_pipeline/03f_ana_pipeline_grid/out/`: `ofat_<protocol>.png`, `curves_baseline_best_<protocol>.png`,
`ofat_effects.csv`, `main_effects.csv`, `ranking_<protocol>.csv`; per-session effects in `store/session_effects.pkl`.
`2_pipeline/03g_NC_FA_distance/out/`: FA comparison figures and `NC_vs_NC_FA_nearfar_deconv.csv`.
