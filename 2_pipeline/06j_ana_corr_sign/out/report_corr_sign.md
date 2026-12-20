# Significantly positive and negative V1–V1 correlations vs ΔRF (06i / 06j, December 2026)

**Question.** Earlier maps (06d SP, 06e GR) of the fraction of significantly negative pairs looked like
center–surround structure: few negative pairs at matched RFs, more in a ring around them. Is there a surround of
negative correlations, with or without removing the first FA mode(s) (Rosenbaum et al. 2017)?

**Short answer.** No robust surround. With a calibrated test and reliable RFs, the fraction of significantly negative
V1–V1 pairs is nearly flat in ΔRF. The earlier ring pattern came from three things:

1. **A miscalibrated test.** The old criterion (`filter_corr_p`, `params['corr_thr']` = 0.01) used the t-distribution
   *pdf* rather than a p-value. For SP it also took n = imaging frames, ~3× the number of 0.5-s bins actually
   correlated. On held-out circular-shift surrogates it called ~9× the nominal rate of negative pairs and ~13× the
   nominal rate of positive pairs in SP.
2. **Pairs with mislocalized RFs.** With RF r² > 0.1, both tails of the correlation distribution widen beyond
   ΔRF ≈ 40°. This comes mostly from anatomically nearby pairs (< 200 µm) with large ΔRF, which is not retinotopically
   plausible within V1. It disappears with v2 shuffle-significant, non-outlier RFs.
3. **Per-panel percentile color scaling without colorbars**, which stretches differences of ~0.1 percentage point.

## Test (06i, `rfgeometry/utils/corrsign_lib.py`)

- Correlations are identical to 01b (`trace_corr`, `noise_corr` and their `_FA` versions; max. difference 3e-8).
- z = r / Bartlett SD, using the autocorrelation of both series. This barely matters here: in 0.5-s deconvolved bins
  the autocorrelation is small.
- **The null is the problem.** Sparse deconvolved activity gives a skewed, heavy-tailed null: Gaussian p-values
  over-call positive and under-call negative pairs, more so for sparser pairs.
  - SP, Bartlett test at α = 0.01: positive tail 2.4×, negative tail 0.34× the nominal rate.
  - SP, sparsest quintile: positive tail 3–4×, negative tail 0.1×.
- **Fix: a stratified empirical null.** Circular-shift surrogates (each neuron shifted independently) are pooled
  within 20 strata of log(m4ᵢ·m4ⱼ), which sets the null's tail shape. This gives one-sided p-values per tail.
  - Held-out calibration: 0.99–1.02× nominal in both tails, at α = 0.05, 0.01 and 0.001, in every tail-shape
    quintile, for SP and GR and for k = 0, 1, 3 removed FA factors.
  - Runtime: ~25 s per session for 3 values of k.

| False-positive rate / nominal, α = 0.01 | SP pos | SP neg | GR pos | GR neg |
|---|---|---|---|---|
| old criterion (`corr_thr`) | 13.5 | 9.2 | 1.24 | 0.62 |
| Bartlett, Gaussian | 2.45 | 0.34 | 1.42 | 0.74 |
| stratified empirical null | 1.00 | 1.00 | 1.00 | 1.01 |

## Results

Setup: 18 SP sessions and 12 GR sessions. Pairs are V1–V1 with v2 shuffle-significant, non-outlier RFs, ≥ 15 µm
apart. Error bars are mean ± SEM across sessions.

- **Mean correlation** decays monotonically with ΔRF, for k = 0, 1 and 3 FA factors removed, in SP and GR. It never
  dips below its far level: the intermediate (20–35°) − far (40–60°) difference is ≥ 0 in every variant. So there
  is no Mexican hat in the mean, unlike Rosenbaum et al.
- **Fraction positive** falls steeply with ΔRF. At α = 0.01:

  | Fraction significantly positive | 0–5° | 30–40° |
  |---|---|---|
  | SP, k = 0 | 5% | 2% |
  | GR, k = 0 | 28% | 20% |

  Removing FA modes keeps the decay; it becomes relatively steeper.
- **Fraction negative:**
  - Without FA removal it is at chance: SP ≈ 0.4–0.5%, GR ≈ 0.5% (chance = α/2 = 0.5%). Raw V1 correlations have
    essentially no detectable negative pairs.
  - With FA removal it becomes ~1.3% (SP, k = 1) to ~3% (GR, k = 1). It is flat in ΔRF, apart from a small bump in
    SP, k = 1 (≈1.25% → 1.40% at 15–30° → 1.0–1.1% at 45–55°).
  - Per-session test, intermediate − far:

    | Variant | Difference (percentage points) | p |
    |---|---|---|
    | SP, k = 1 | +0.26 | 0.066 |
    | SP, k = 3 | +0.17 | 0.10 |
    | GR, k = 1 | +0.12 | 0.71 |

    None of these is corrected for multiple comparisons, and none is robust.
  - With r² > 0.1 RFs, the profiles instead rise at large ΔRF, the artifact described above.
- **Shift-only model.** The far-pair distribution of calibrated z, shifted to each bin's median, was compared with the
  observed fractions. At matched RFs (0–15°) there are *more* negative pairs than a shift predicts, and many more
  positive pairs. So the distribution is wider for matched-RF pairs, in both tails: neighbours in visual space are
  more strongly coupled, in both signs. It is not a surround effect. Excess negatives, near − intermediate:

  | Variant | Excess negatives (percentage points) | p |
  |---|---|---|
  | SP, k = 3 | +0.21 | 0.025 |
  | GR, k = 3 | +0.25 | 0.009 |

- **Anatomical distance:**
  - The fraction positive decays with distance.
  - The fraction negative is flat or slightly decreasing with distance (SP k = 1: 1.6% at 100–250 µm → 1.3% at
    500 µm).
  - Within distance bands, the ΔRF profiles of the negative fraction show no surround peak.
- **2D maps:**
  - Unrotated: a positive center, and a negative-fraction map that is flat within ~0.1 percentage point (now with
    colorbars).
  - Rotated (co-tuned / orthogonal): no consistent structure in the negative fraction; differences are within noise
    (range 0.8–1.2%).

## Files

- `2_pipeline/06i_run_corr_sign/store/`: per-session r and signed log p, per FA k; `calibration_<SP|GR>.csv`.
- `out/` (RF filter `sig`) and `out/rf_r2/` (r² > 0.1):
  - `Calibration_*`, `Radial_frac_sign_*`, `Radial_quantiles_*`, `Radial_shift_model_*`
  - `Band_tests_*.csv`, `Band_sessions_*`
  - `Distance_frac_sign_*`, `DeltaRF_by_distance_band_*`
  - `Map2D_unrotated_*`, `Map2D_rotated_k*_*`

## Implications for other scripts (not changed)

- The `posf`/`negf` maps and CSIs in 06d, 06e, 06f, 07b, 07c, 08b and 08c use `filter_corr_p` through
  `bin_corr_deltarf_ses(method='frac')`. In SP their "significant" pairs are mostly false positives, and their
  negative fraction depends on the bin's mean and width rather than on negative coupling.
- The same holds for `method='mean'` with `filtersign`.
- Consider replacing them with the 06i p-values (store them per pair), or dropping the sign-split maps.

## Peak |ΔRF| of the negative fraction: V1–V1, PM–PM, V1–PM (06k, 07h)

Method:
- Gaussian bump on a constant baseline, fitted to the session-mean profile (weighted by pairs per bin), with a
  bootstrap 95% CI over sessions.
- Leave-one-session-out (LOO) test: the peak is taken from the other sessions, then this session's fraction at the
  peak (±5°) is compared with near (0–10°) and with far (≥ peak + 20°).
- A peak counts only if both differences are positive with p < 0.05.

Validated on synthetic profiles. A true bump at 25° gives 26° [25, 28] with p < 1e-6. A flat profile also gets a
narrow-looking CI ([16, 36]), so the CI alone is not evidence. The table is in
`06k_ana_corr_sign_peak/out/Peak_fracneg_within.csv` and `07h_ana_corr_sign_peak_across/out/Peak_fracneg_across.csv`.

**No area pair meets the peak criterion** (36 conditions: SP/GR × v2-significant/r² RFs × k = 0/1/3 × three area
pairs).

- **V1–V1, reliable RFs:** the estimated peak is consistent, at 22–30°:

  | Variant | Peak [95% CI] | LOO peak − near (pp) | LOO peak − far (pp) |
  |---|---|---|---|
  | SP, k = 0 | 29° [23, 40] | +0.07, p = 0.01 | −0.16, p = 0.09 |
  | SP, k = 1 | 22° [14, 30] | +0.10, p = 0.15 | +0.31, p = 0.07 |
  | GR, k = 1 | 30° [17, 55] | — | — |
  | GR, k = 3 | 27° [17, 39] | +0.16, p = 0.04 | +0.09, p = 0.65 |

  The bump is shallow: about +0.2–0.4 percentage points on a 1–3% baseline, i.e. 10–20% of the baseline.
- **r² filter (V1–V1, PM–PM):** the profile rises to the edge of the range (60–77°), the mislocalized-RF artifact.
- **PM–PM with reliable RFs:** too few pairs (median 1.4k–3k per session) to locate a peak; the CIs span the range.
- **V1–PM, SP, reliable RFs, k = 0:** a bump at 23° [17, 73] (0.45% → 0.72% → 0.5%), peak − near p = 0.07,
  peak − far p = 0.22. It is not seen with FA removal (k = 1, 3), in GR, or with r² RFs.
- Calibration per area pair, stratified null:
  - Negative tail: 0.97–1.02× nominal in V1–V1, PM–PM and V1–PM.
  - Positive tail: 0.85–0.94× nominal for V1–V1 and 1.08–1.29× for PM–PM. The strata pool both areas; stratify per
    area pair if positive fractions in PM matter.

## Fractions vs anatomical distance ΔXY (05b_ana_corr_sign_dxy)

V1–V1 and PM–PM, k = 1 (first FA factor removed), all neurons (ΔXY needs no RF; ~470k V1 pairs per session), α = 0.01.
Fraction positive: exponential decay b + a exp(−ΔXY/λ), bootstrap CI over sessions. Fraction negative: bump fit and
peak test as in 06k with windows in µm (near 0–50, peak ± 25, far ≥ peak + 100).

| | λ positive (µm) | peak negative (µm) | peak − near p | peak − far p |
|---|---|---|---|---|
| SP V1–V1 | 254 [206, 324] | 162 [131, 215] | 0.0006 | 0.03 |
| SP PM–PM | 438 [268, 1274] | 149 [89, 220] | 0.30 | 0.03 |
| GR V1–V1 | 283 [204, 398] | 392 [163, 587] | 0.11 | 0.31 |
| GR PM–PM | 784 [370, ≥5000] | 184 [122, 288] | 0.07 | 0.06 |

- The positive fraction decays with ΔXY in both areas, faster in V1 (λ ≈ 250–280 µm) than in PM (λ ≥ 400 µm; GR PM is
  nearly linear over 600 µm, λ at the fit bound).
- The negative fraction rises from < 50 µm to a plateau at ~100–250 µm and falls slowly beyond. Only SP V1–V1 passes
  the peak test (+0.14 pp on ~1.6%); SP PM–PM and GR PM–PM show the same shape but are not significant against near.
  The low values at < 50 µm are what a positive shift of the whole distribution at short distance predicts (mean r is
  highest there), so the rise is not by itself evidence for distance-specific negative interactions.
