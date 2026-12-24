# RF overlap, RF size and RF position vs pairwise correlations (December 2026)

Scripts: `00h_rf_tilted_pilot` (tilted RF fit pilot), `06y_rf_overlap` (V1–V1, PM–PM), `07j_rf_overlap_across`
(V1–PM), library `rfgeometry/utils/rfoverlap_lib.py`. Neurons with v2 shuffle-significant RFs (`rf_ok 'sig'`),
|ΔRF| < 55°, ΔXY ≥ `params['min_dist']`. SP trace correlations, GR noise correlations, k0 (raw) and k1 (first FA
mode removed). Statistics per session, then mean ± SEM / t-test across sessions (SP 18, GR 12 sessions for V1–V1; fewer
for PM–PM and V1–PM).

**Conclusion:** raw |ΔRF| is the right variable. Normalizing by RF size does not make the ΔRF profiles cleaner, and RF
overlap adds only a small effect on top of |ΔRF| and ΔXY. The apparent benefit of size normalization at k0 is a
shared-gain effect of RF size that disappears with FA mode removal. Keep the axis-aligned v2 RF fits.

## Measures

- Size-normalized distance d_N = sqrt(Δaz² / (sx_i² + sx_j²) + Δel² / (sy_i² + sy_j²)).
- RF overlap O = normalized overlap integral of the two Gaussians (1 for identical RFs):
  sqrt(2 sx_i sx_j / (sx_i² + sx_j²)) · sqrt(2 sy_i sy_j / (sy_i² + sy_j²)) · exp(−d_N² / 2).
- Pair RF size = geometric mean of the four sigmas.
- Size correction (`size_correction=True`): σ_corr = sqrt(max(σ² − 13/12 · block², (block/4)²)). This removes the
  inflation of the fitted sigma by the map smoothing and the sparse-noise block size (5° before May 2024, 9° after).
- "X on top of Y": Spearman correlation of the pair correlation with X within strata of Y (|ΔRF| 2.5° bins,
  ΔXY 25 µm bins, d_N 0.1 bins, or joint bins; ≥ 20 pairs per stratum), averaged over strata, per session.
- Profile cleanness: η² of a 10-quantile-bin profile of the correlation vs |ΔRF|, d_N or overlap, per session; the
  table gives the median ratio to |ΔRF| and a Wilcoxon test across sessions.

## 1. Tilted 2D Gaussian RF fits (pilot, 00h)

The pilot used three sessions (two on the 5° block grid, one on the 9° block grid). It refitted the v2 RF maps with a
tilted Gaussian (free angle, 3 starts) and compared it with the axis-aligned v2 fit: all trials, split halves, and a
shuffle null. Nothing was written to Procdata.

| | V1 | PM |
|---|---|---|
| r² gain (median) | 0.003 | ~0.005–0.008 |
| fraction significant, axis-aligned vs tilted | equal (e.g. 0.83 vs 0.83, 0.71 vs 0.72) | equal |
| split-half center distance, tilted − axis-aligned | +0.3–0.4°, p ≤ 0.009 | n.s. |
| split-half angle difference of elongated RFs (aspect > 1.5), median | 24–33° | 18–42° |

- The two halves give inconsistent angles (chance is 45°), so the RF orientation is not measurable from these maps.
- The extra parameter makes the V1 centers slightly less stable.
- Decision: keep the axis-aligned v2 fits. Figure: `00h_rf_tilted_pilot/out/Tilted_pilot_stability.png`.

## 2. Does overlap predict correlations on top of ΔRF, ΔXY or both?

The table gives mean r across sessions and its p-value (`Partial_correlations_within.csv`, fitted sizes).

| | SP V1 k0 | SP V1 k1 | GR V1 k0 | GR V1 k1 |
|---|---|---|---|---|
| overlap on top of ΔRF | 0.018 (<0.001) | 0.012 (<0.001) | 0.077 (<0.001) | 0.013 (<0.001) |
| overlap on top of ΔRF, ΔXY | 0.017 (<0.001) | 0.010 (0.003) | 0.075 (<0.001) | 0.008 (0.013) |
| d_N on top of ΔRF, ΔXY | −0.010 (0.03) | −0.005 (0.12) | −0.062 (<0.001) | −0.000 (0.93) |
| ΔRF on top of d_N, ΔXY | −0.007 (0.23) | −0.008 (0.026) | +0.041 (<0.001) | −0.011 (0.011) |
| ΔRF on top of ΔXY | −0.034 (<0.001) | −0.028 (<0.001) | −0.046 (<0.001) | −0.035 (<0.001) |
| ΔXY on top of ΔRF | −0.016 (<0.001) | −0.017 (<0.001) | 0.006 (0.59) | −0.028 (<0.001) |
| RF size on top of ΔRF | 0.003 (0.57) | −0.003 (0.36) | 0.095 (<0.001) | −0.007 (0.09) |

How to read the table:
- **ΔRF and ΔXY:** each predicts the correlation on top of the other (except ΔXY in GR k0).
- **k1, V1:** overlap adds a small, significant effect beyond |ΔRF| and ΔXY. d_N adds nothing once |ΔRF| and ΔXY are
  fixed, while |ΔRF| still predicts at fixed d_N.
- **k0, GR:** pairs with larger RFs are much more correlated (RF size on top of ΔRF r = 0.09). Larger RFs give larger
  overlap at a given ΔRF, so overlap and d_N look strong, and ΔRF at fixed d_N even turns positive. All of this goes
  away at k1. Likely explanation: large-RF neurons couple more strongly to the shared (gain) mode during full-field
  gratings.
- **PM–PM:** the same direction, with larger effects (overlap on top of ΔRF r ≈ 0.03–0.05 at k1). Few pairs per
  session (median 2–5k), so the tests that also hold ΔXY fixed are mostly n.s.
- **V1–PM (07j):** overlap on top of ΔRF r = 0.015 (SP k1, p = 0.013) and 0.011 (GR k1, n.s.). ΔRF at fixed d_N is
  n.s. RF size has the same pattern as within area: strong at GR k0 (0.11), small at k1.
- **With size-corrected sigmas** (`Partial_correlations_within_sizecorr.png`): same picture, with ΔRF on top of d_N
  more strongly negative at k1 (V1 r ≈ −0.02 to −0.03, p < 0.001).

## 3. Does normalizing by RF size make the ΔRF profiles cleaner?

The table gives the median η² ratio to |ΔRF| (`Profile_cleanness_within.csv`, `Profile_cleanness_across.csv`,
`Profiles_dRF_vs_dN_k0/k1.png`).

| | d_N | d_N, corrected sizes | overlap |
|---|---|---|---|
| V1–V1 k1 (SP / GR) | 0.96 / 0.97 | 0.78 (p = 0.001) / 0.82 (p = 0.005) | 1.02 / 1.04 |
| PM–PM k1 (SP / GR) | 1.11 / 1.35 (n.s.) | 1.22 / 1.42 (n.s.) | 1.30 (p = 0.04) / 1.26 (n.s.) |
| V1–PM k1 (SP / GR) | 1.17 / 1.01 (n.s.) | 1.22 / 1.10 (n.s.) | 1.15 (p = 0.03) / 0.92 |
| V1–V1 k0 (GR) | 1.67 (p = 0.002) | 2.09 | 1.74 |
| PM–PM k0 (GR) | 2.05 (p = 0.008) | 2.61 | 2.67 |

- **No improvement at k1** in V1; corrected sizes make it worse.
- **PM:** a modest gain (up to ~1.3–1.4×), rarely significant.
- **k0:** the large gains come from the shared-gain RF size effect of section 2, not from RF overlap.
- **Profile shapes:** on the d_N axis the V1 and PM profiles come closer together (PM decays over a similar d_N range
  as V1), but the PM profile does not get less noisy.

## 4. Other RF size and position issues

**RF center errors weaken the ΔRF effect** (`Reliability_split_within.csv`). Pairs where both neurons have split-half
RF distance below the session median were compared with pairs where both are above it. Matched − distant at k0:

| | reliable | unreliable | p |
|---|---|---|---|
| SP V1 | 0.0090 | 0.0058 | 0.009 |
| GR V1 | 0.0091 | 0.0060 | 0.03 |
| PM | | | n.s. |

The measured ΔRF dependence underestimates the true one by roughly a third.

**RF fit quality:** at fixed ΔRF, better-fit pairs (higher RF r²) are more correlated (r ≈ 0.02–0.05, significant in
most conditions). Neurons with a cleaner response probably have higher SNR and therefore higher measured correlations.
RF selection by r² therefore also selects on correlation level.

**RF size and block size** (`RF_descriptives.csv`). Median sigma, fitted → corrected:

| | 5° blocks | 9° blocks |
|---|---|---|
| V1 | 8.2 → 5.8° | 13.4 → 8.0° |
| PM | 11.6 → 10.0° | 18.7 → 14.5° |

- The correction does not fully remove the block-size dependence, so don't compare absolute RF sizes across block
  sizes.
- Aspect sx/sy ≈ 1.3 (RFs are wider in azimuth).
- RF size decreases with elevation (r ≈ −0.2 to −0.3) and does not depend on depth.
- Larger RFs have less stable centers (r ≈ 0.4 with split-half distance).

**Screen edge** (`Edge_control_within.csv`):
- **Where:** a column of V1 RF centers is pinned at the bottom screen edge (elevation −16.7°, a fit bound). 9% of V1
  centers and 33–46% of PM centers lie within one sigma of an edge.
- **Test:** neurons with the center within one sigma of any edge were excluded. This keeps 95% of V1 and 60% of PM
  neurons.
- **V1 matched − distant:** rises slightly (SP k0 0.0069 → 0.0074, p = 0.02; k1 and GR n.s.).
- **PM matched − distant:** rises ~30% (n.s., 5–10 sessions).
- **Conclusion:** edge RFs dilute the ΔRF effect slightly, mostly in PM. The overlap and d_N conclusions do not change.

## Recommendations

1. Keep |ΔRF| (not size-normalized) as the main variable and the axis-aligned v2 fits.
2. When an RF-size-related effect appears in a k0 analysis, check it at k1 first: at k0 RF size covaries with the
   shared gain.
3. For PM, consider excluding edge RFs (center within one sigma of the screen border) as a robustness control.
4. When reporting ΔRF decay strengths, mention the regression dilution: the true dependence is roughly a third
   stronger than measured.
