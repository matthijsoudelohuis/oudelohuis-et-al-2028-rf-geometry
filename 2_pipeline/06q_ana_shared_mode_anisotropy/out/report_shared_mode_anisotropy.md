# Why the GR iso-tuned perpendicular enhancement appears at k0 and disappears at k1

December 2026. Scripts: `1_scripts/06_within_area_dRF/06p_run_shared_mode_anisotropy.py` (computation) and
`06q_ana_shared_mode_anisotropy.py` (statistics, figures). Figures and tables are in this folder.

## Conclusion

In V1, noise correlations of iso-tuned pairs during gratings (GR) look stronger along the motion axis than along the
collinear axis when no shared mode is removed (k0). **This is a sampling artefact (a composition, or Simpson,
confound), not a spatial structure of the correlations.** Two facts together produce it:

1. RF positions are spread mainly in azimuth, so rotating ΔRF by the preferred orientation puts pairs of different
   preferred orientations on different axes of the map.
2. At k0, pairs preferring vertical bars are more correlated than pairs preferring horizontal bars, at any ΔRF direction.

Removing the first shared mode (k1) makes the correlation level equal across preferred orientations, so the stripe
disappears. The k0 - k1 difference is a difference in level, not in geometry.

## Definitions

- **k0 / k1**: noise correlation per stimulus direction, then averaged; k1 = first factor-analysis mode removed per
  area and direction.
- **Iso-tuned**: Δori = 0. **Surround**: |ΔRF| 20-50°.
- **Rotated map**: ΔRF rotated by the source neuron's preferred orientation; x = collinear, y = motion axis.
- **Perpendicular enhancement**: perpendicular - collinear correlation in the surround, from the harmonic fit
  (-4/π · A2), in correlation units.
- **Naive**: fit on all pairs together. **Composition**: same fit after replacing each pair's correlation by the mean
  of its source orientation × |ΔRF| bin, so it contains no angular dependence. **Stratified**: angular terms
  estimated within source preferred orientations.
- Values are mean ± SEM across sessions, p from t-tests across sessions, not corrected for multiple comparisons.

## Evidence (GR, V1-V1, iso-tuned)

### 1. Sampling and correlation level differ by preferred orientation

Only 10% of V1 surround pairs are separated mainly in elevation (PM-PM 43%, V1-PM 28%).

| Source preference | Pairs on the motion axis | Correlation k0 | Correlation k1 |
|---|---|---|---|
| Horizontal bar (0°) | 10% | 0.046 ± 0.006 | 0.012 ± 0.003 |
| Vertical bar (90°) | 90% | 0.073 ± 0.011 | 0.010 ± 0.003 |
| 90° vs 0° (paired, 12 sessions) | | p = 0.004 | p = 0.71 |

![Sampling and correlation level](Sampling_and_iso_level_per_pref_GR.png)

### 2. The composition alone reproduces the effect

| Perpendicular enhancement (11 sessions) | k0 | k1 |
|---|---|---|
| Naive | +0.0075 ± 0.0020 (p = 0.004) | -0.0002 ± 0.0010 (p = 0.88) |
| Composition only | +0.0080 ± 0.0015 (p = 0.0004) | -0.0003 ± 0.0010 (p = 0.77) |
| Stratified | -0.0007 ± 0.0022 (p = 0.74) | +0.0006 ± 0.0005 (p = 0.31) |

At k0, naive minus composition is -0.0005 ± 0.0009 (p = 0.61), and naive differs from stratified (paired p = 0.011).
The naive estimate changes from k0 to k1 (+0.0077 ± 0.0022, p = 0.006); the stratified estimate does not
(-0.0013 ± 0.0022, p = 0.55).

The map predicted from composition has the same stripe as the observed map. Without the composition a round
center remains, which is the ordinary decay with ΔRF.

![Observed, composition and residual maps](Maps_GR_V1_iso_observed_composition.png)

### 3. The same holds in the stimulus frame

With ΔRF rotated by the stimulus direction (pairs driven by that stimulus, k0, 12 sessions): observed
+0.0117 ± 0.0029 (p = 0.002), composition +0.0144 ± 0.0031, residual -0.0027 ± 0.0018 (p = 0.16). The correlation level
is 0.120 for horizontal and 0.077 for vertical motion (p = 0.0001); at k1 it is 0.017 for both (p = 0.96).

### 4. Where the level difference comes from

The trial-to-trial fluctuation shared by the stimulus-driven V1 population is larger during horizontal motion
(vertical bars). Running and measured eye movements do not explain the difference (11 sessions with eye data):

| Variance of the driven population mean | Horizontal | Vertical | Ratio | p |
|---|---|---|---|---|
| Raw | 0.122 | 0.082 | 1.49 | 0.0002 |
| Running regressed out | 0.076 | 0.052 | 1.46 | < 0.0001 |
| Eye movements regressed out | 0.106 | 0.074 | 1.43 | 0.001 |
| Both regressed out | 0.066 | 0.046 | 1.43 | < 0.0001 |

Why the fluctuation is larger for horizontal motion is not known.

![Driven population variance](Driven_shared_variance_per_direction_GR.png)

### 5. Other ways of removing the shared fluctuation

The k0 stripe also disappears with one mode removed over all directions together, with the population mean regressed
out, and with three modes removed (`06o_fa_scope`). It does not depend on the details of the factor analysis.

## Other area pairs and protocols (iso-tuned)

| Protocol, pair (sessions) | Naive k0 | Stratified k0 | Naive k1 | Stratified k1 |
|---|---|---|---|---|
| GR V1-V1 (11) | **+0.0075 ± 0.0020** | -0.0007 ± 0.0022 | -0.0002 ± 0.0010 | +0.0006 ± 0.0005 |
| GR PM-PM (8) | -0.0000 ± 0.0045 | -0.0012 ± 0.0040 | +0.0010 ± 0.0019 | +0.0000 ± 0.0014 |
| GR V1-PM (11) | +0.0039 ± 0.0021 | -0.0003 ± 0.0022 | -0.0002 ± 0.0008 | -0.0002 ± 0.0010 |
| GN V1-V1 (7) | **+0.0031 ± 0.0012** | +0.0013 ± 0.0018 | +0.0018 ± 0.0011 | **+0.0017 ± 0.0005** |
| GN PM-PM (7) | +0.0001 ± 0.0034 | -0.0005 ± 0.0029 | -0.0015 ± 0.0016 | -0.0005 ± 0.0014 |
| GN V1-PM (7) | -0.0000 ± 0.0017 | -0.0009 ± 0.0021 | -0.0004 ± 0.0006 | +0.0002 ± 0.0006 |
| SP V1-V1 (17) | -0.0003 ± 0.0005 | +0.0014 ± 0.0010 | -0.0001 ± 0.0004 | +0.0013 ± 0.0008 |
| SP PM-PM (13) | -0.0027 ± 0.0019 | -0.0020 ± 0.0012 | -0.0015 ± 0.0009 | -0.0003 ± 0.0014 |
| SP V1-PM (16) | +0.0002 ± 0.0005 | -0.0002 ± 0.0005 | +0.0004 ± 0.0005 | +0.0002 ± 0.0004 |

Bold: p < 0.05.

![Naive, composition and stratified estimates](Perp_enhancement_naive_composition_stratified_iso.png)

GN V1-V1 at k1 is the only iso-tuned case with anisotropy within preferred orientations (p = 0.010). It is small, from
7 sessions, and one of many uncorrected tests, so treat it as tentative.

## Limits

- "Not significant" is not "zero". At k0 the stratified estimate for GR V1-V1 has a 95% interval of about -0.006 to
  +0.004, so a real effect about half the naive size is not excluded. At k1 the interval is tighter
  (about -0.001 to +0.002).
- V1 sampling is very elongated, so within one preferred orientation few pairs lie on the under-sampled axis. This is
  what limits the precision of the stratified estimate.
- For Δori = 90° within an area the measure is zero by construction (swapping source and target rotates the pair by
  90°), so those rows in `perp_enhancement_summary.csv` carry no information.

## What to use for structure within and across V1 and PM

1. Estimate anisotropy with the stratified harmonic fit: `geom_lib.fit_harmonic_sessions(..., strata='pref')`.
2. Do not use rotated 2D maps or sector CSI from `bin_corr_deltarf_ses` as evidence for anisotropy; they mix preferred
   orientations with different sampling. They remain useful as illustrations.
3. k1 reduces the confound but does not guarantee its absence. Stratify at k1 too.
4. The decay with |ΔRF| is not an angular measure, so rotation cannot create it.
5. **Still to do:** repeat the anisotropy analyses of `07c` (GR across areas) and `08` (labeled neurons) with strata,
   and add the source orientation as a stratum to the offset model (`08d`-`08f`). Until then their anisotropy
   results may carry the same confound.

## Source tables

`perp_enhancement_summary.csv` (all protocols, pairs and Δori groups), `perp_enhancement_naive_composition_stratified.csv`
(per session), `iso_level_per_pref_GR.csv`, `sampling_frac_elevation.csv`, `stimulus_frame_GR.csv`,
`driven_shared_variance_horizontal_vertical.csv`.
