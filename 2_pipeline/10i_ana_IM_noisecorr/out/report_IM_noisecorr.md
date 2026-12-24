# Noise correlations during natural images: which functional features do they follow?

December 2026. Scripts: `1_scripts/10_naturalimages/10h_run_IM_rf_noisecorr.py` (RF fits, correlations) and
`10i_ana_IM_noisecorr.py` (statistics, figures); figures and tables in this folder. Section 4 also uses
`10j_run_IM_gain_model.py` / `10k_ana_IM_gain_model.py` (figures in `2_pipeline/10k_ana_IM_gain_model/out/`), section 6
`10l_IM_layers_labeled.py` (figures in `2_pipeline/10l_IM_layers_labeled/out/`).

## Conclusion

- **Within V1 and within PM**, noise correlations fall with RF distance. At matched distance they are higher for pairs
  with similar RFs (filter similarity) and similar image responses (signal correlation).
- **Across V1 and PM**, filter similarity is the one clear predictor. The decrease with RF distance is small and
  not significant, and signal correlation does not predict noise correlation.
- **Similar filters at distant RFs.** Pairs with similar filters have higher noise correlations even when their RFs
  are 20-50° apart. Three things contribute, none alone:
  - noisy RF positions (badly so for PM), so some "distant" pairs actually overlap;
  - a shared gain that scales each neuron's image response, which explains about a quarter of the similarity effect;
  - shared coarse structure of the filters, mainly across areas.

  The rest remains: noise correlations follow response similarity beyond RF overlap, one shared mode and a simple gain.
- **Orientation difference** adds little once filter similarity is known.
- **Collinear vs perpendicular geometry** is not established. With 5 sessions the estimates are too noisy to show
  it or rule it out.
- **PM layer** (14 sessions): V1-PM noise correlations are slightly higher with PM L2/3 than with PM L5, at matched RFs
  (k1, p = 0.05). The decay with RF distance is the same for both layers.
- **Projection neurons** (14 sessions): labeled V1 neurons (PM-projecting) do not differ from unlabeled ones in their
  correlations with PM, with or without the PM layer split. Labeled PM L5 neurons (V1-projecting) have higher
  matched-RF correlations with V1 than unlabeled PM L5 (k1, p = 0.03, 6 sessions). That is the opposite direction from
  gratings (08a) and rests on few labeled neurons, so it is a flag, not a result.

## Data and method

- Sections 1-5: 5 sessions with repeated images, 100 images × 10 presentations and 2300 images × 2.
- Section 6: all 14 IM sessions. The other 9 (2023 to January 2024) show 2800 images × 2.
- **RF fits**: linear filter per neuron (ridge regression on image pixels, 3° resolution), fitted on the 2300 images
  and tested on the 100 held-out images. Quality q = test correlation / noise ceiling. In the 9 sessions without
  repeats, a fixed random 10% of the images (280, with their 2 presentations) is the test set, the noise ceiling comes
  from the 2 presentations, and the other 2520 images are the training set. Median q of V1 neurons is 0.28-0.36 there,
  similar to the repeat sessions.
- **Included neurons**: q > 0.3, test correlation > 0.15, explainable variance > 0.1.
- **Noise correlation**: responses minus the mean response to each image, correlated over 5600 trials. k0 = as is;
  k1 = first shared (factor-analysis) mode per area removed.
- **Cross-fitting**: for each pair, one neuron's filter comes from presentation 1 and the other's from presentation 2.
  With filters fitted on the same trials, the noise correlation itself makes the filters look alike; that inflates
  the similarity effect 1.6-3.4 times.
- Values are mean ± SEM across the 5 sessions, p from t-tests across sessions, not corrected for multiple comparisons.

## 1. RF fits

| Session | V1 included | PM included |
|---|---|---|
| LPE11495_2024_02_29 | 980 (50%) | 178 (18%) |
| LPE11622_2024_03_27 | 539 (54%) | 519 (39%) |
| LPE11998_2024_05_08 | 497 (40%) | 157 (28%) |
| LPE12223_2024_06_11 | 615 (42%) | 251 (21%) |
| LPE13959_2025_02_24 | 1017 (35%) | 125 (17%) |

Example neurons from LPE13959. They were chosen by rule, not by eye: the 95th, 75th, 50th and 5th percentile of q among
the included neurons of each area. Circle: center from natural images. Cross: center from sparse noise (V1 only;
almost no included PM neuron in this session has a good sparse-noise RF). Red and blue: positive and negative weights.

![Example RF fits](IM_example_RF_fits.png)

- The same structure appears in both presentations for good and median neurons, and V1 centers lie close to the
  sparse-noise centers.
- Neurons near the inclusion threshold have diffuse filters with an uncertain center.
- The linear filter captures about 40-45% of the achievable correlation for the median included neuron. Measured
  responses rise steeply only at high predictions, a nonlinearity the linear filter misses.

Across the 5 sessions the median correlation (cosine) between the two filters of the same neuron is 0.46-0.57 in V1 and
0.25-0.38 in PM. Natural-image and sparse-noise positions agree (LPE13959, sparse-noise RF v2, shuffle-significant,
n = 798: azimuth r = 0.80, elevation r = 0.52, median distance 5.4°; median offset natural images − sparse noise
−1.7° azimuth, +1.1° elevation). An earlier version compared with the v1 sparse-noise RFs, which sit half a block
(2.6° on this 5° grid) left and down; that showed a +3.9° elevation offset. The remaining 1-2° is a third of a block.
The elevation correlation is lower than azimuth because the RFs span only ~16° in elevation; a few sparse-noise fits
pinned at the top or bottom screen edge also pull it down. Filter orientations are mostly horizontal and vertical.

![RF quality, position and orientation](IM_RF_quality_position_orientation.png)

## 2. Noise correlation falls with RF distance within areas

| Near minus far | k0 | k1 |
|---|---|---|
| V1-V1 | +0.0043 ± 0.0010 (p = 0.012) | +0.0040 ± 0.0003 (p < 0.001) |
| PM-PM | +0.0046 ± 0.0009 (p = 0.007) | +0.0034 ± 0.0012 (p = 0.044) |
| V1-PM | +0.0021 ± 0.0009 (p = 0.073) | +0.0006 ± 0.0003 (p = 0.097) |

Near: |ΔRF| 0-15°, far: 20-50° (the shared ranges of `params` since 23 December; the earlier version of this table used
30-50° for far). The V1-PM difference is positive in 5 of 5 sessions at k0 and 4 of 5 at k1, but not significant.

![Noise correlation vs RF distance](IM_noisecorr_vs_deltaRF.png)

## 3. At matched RF distance, similar RFs mean higher noise correlation

![Noise correlation vs filter similarity](IM_noisecorr_vs_filter_similarity.png)

Noise correlation rises with filter similarity at every RF distance, within and across areas, and is slightly negative for
pairs with opposite filters.

The regression below separates the predictors: change in noise correlation per SD of each predictor, at matched RF
distance (k1).

| Predictor (k1) | V1-V1 | PM-PM | V1-PM |
|---|---|---|---|
| Filter similarity | **+0.0071 ± 0.0010** | **+0.0060 ± 0.0007** | **+0.0038 ± 0.0004** |
| RF envelope overlap | **+0.0019 ± 0.0002** | **+0.0022 ± 0.0006** | **+0.0008 ± 0.0001** |
| Signal correlation | **+0.0094 ± 0.0011** | **+0.0083 ± 0.0011** | -0.0002 ± 0.0010 |
| Iso vs ortho orientation* | -0.0002 ± 0.0004 | +0.0011 ± 0.0009 | **+0.0010 ± 0.0003** |

Bold: p < 0.05. *Separate fit on orientation-selective pairs (PM-PM: 4 sessions).

- Within areas, signal correlation is the largest predictor and filter similarity the second, for k1.
- Filter similarity is positive in 5 of 5 sessions for every area pair, at k0 and k1 (all p < 0.01).
- k0 gives the same picture, except that envelope overlap is significant only within V1.

![Predictors of noise correlation](IM_noisecorr_predictors.png)

## 4. Why do pairs with similar filters correlate when their RFs are far apart?

In the figure of section 3, pairs with similar filters have higher k1 noise correlations even in the 20-50° band.
Three explanations were tested.

**RF distance is noisy, especially in PM.** The IM RF centers from the two presentations differ by a median of
2.5-4.9° in V1 (18-25% of neurons more than 10°), but 12-21° in PM (59-77%).

![RF center reliability](../../10k_ana_IM_gain_model/out/IM_deltaRF_reliability.png)

Distant pairs with similar filters (cosine > 0.25) are often near when the cross-fit is reversed (presentation 2 of the
first neuron, presentation 1 of the second). Their filter envelopes also overlap much more than those of other distant
pairs:

| Distant pairs (20-50°) | similar filters near in reversed fit | other pairs near in reversed fit | envelope overlap, similar | envelope overlap, other |
|---|---|---|---|---|
| V1-V1 | 38% | 14% | 0.32 | 0.05 |
| PM-PM | 24% | 16% | 0.19 | 0.03 |
| V1-PM | 30% | 18% | 0.21 | 0.02 |

"Near" is |ΔRF| < 15°. So part of the effect is pairs whose RFs actually overlap. That is not all of it, though:
within the distant band, filter similarity still predicts the noise correlation after adding envelope overlap and
signal correlation to the regression, and envelope overlap adds almost nothing.

**A shared gain explains about a quarter.** If a population gain scales every neuron's response to the image, the
residuals of two neurons covary in proportion to the product of their image responses. Averaged over images, that
follows response (and filter) similarity at any RF distance. Removing one shared mode with fixed loadings (k1) does
not remove it.

The test uses the 100 images × 10 repeats (900 dof), with the filter similarity from the 2300 other images, so no
trials are shared. Per area, the first factor score f(t) is regressed out of each neuron's residuals:
- in "k1 (additive mode)" alone;
- in "k1 + gain term" together with f(t) × the neuron's response to that image, taken as the mean of the other 9
  presentations so the trial's own noise is not in it;
- in "k1 + shuffled gain term" the same, with the images permuted (control).

![Similarity slope with and without the gain term](../../10k_ana_IM_gain_model/out/IM_similarity_slope_gain_model.png)

- The gain term is real: its loading is positive in every session (median V1 0.15-0.24, PM 0.07-0.13).
- It lowers the slope of the noise correlation on filter similarity, at matched |ΔRF|, by 22% (V1-V1), 12% (PM-PM)
  and 28% (V1-PM), and in the 20-50° band by 26%, 13% and 29%. All reductions are significant across the 5 sessions.
  The shuffled term removes less than 1%.
- k0 and k1 have the same similarity slope: removing the fixed shared mode does not touch this effect.
- The leave-one-out image means are noisy, so the gain share is probably somewhat underestimated.

**Coarse and fine filter structure both contribute.** The cross-fitted cosine was split into its low-pass part
(Gaussian, σ = 9°) and the rest. A shared broad sensitivity, e.g. to luminance in the upper part of the screen, gives
similarity in the low-pass part without overlapping RFs. For distant pairs, the k1 noise correlation per SD of each
part is:

| Distant pairs (20-50°) | coarse part | fine part | coarse share of the cosine of similar pairs |
|---|---|---|---|
| V1-V1 | +0.0031 ± 0.0003 | +0.0044 ± 0.0005 | 0.19 |
| PM-PM | +0.0045 ± 0.0010 | +0.0053 ± 0.0011 | 0.36 |
| V1-PM | +0.0023 ± 0.0005 | +0.0011 ± 0.0004 (p = 0.06) | 0.28 |

![Coarse vs fine similarity](../../10k_ana_IM_gain_model/out/IM_similarity_scale_far.png)

Across areas the coarse part dominates; within areas the fine part counts a bit more.

**Interpretation.** Misplaced RFs, a shared gain and shared coarse sensitivity together explain part of the effect.
The rest is a direct link between response similarity and noise correlation that RF overlap, one shared mode and a
simple gain do not explain. That fits like-to-like (functional) coupling more than purely retinotopic coupling.

## 5. No established collinear or perpendicular structure

Here ΔRF is rotated by the source filter's orientation. "Stratified" estimates the angular effect within source
orientations, which avoids the sampling confound found for gratings (see
[the report](../../06q_ana_shared_mode_anisotropy/out/report_shared_mode_anisotropy.md)).

![Perpendicular enhancement](IM_orientation_frame.png)

- No stratified estimate differs significantly from zero.
- Iso-tuned V1 pairs at k1 are uncertain: naive +0.0013 ± 0.0002 (p = 0.006), stratified +0.0016 ± 0.0009 (p = 0.15). The
  estimate is as large after stratifying, only less precise. This does not show that it is an artefact, nor that it is real.
- PM-PM iso and ortho pairs are not shown: only 2 sessions have enough of them.

## 6. V1-PM by PM layer and projection identity (14 sessions)

These are the IM counterparts of 07a (V1 L2/3 - PM L2/3 vs L5) and 08a (labeled vs unlabeled source), using all 14
sessions.
- V1 neurons are L2/3 only, because V1 L5 is missing in most sessions.
- Layer split at 250 µm (`params['layer_splitdepth']`).
- Partners of labeled and unlabeled sources are unlabeled.
- At least 5 included neurons per source group and 20 pairs per |ΔRF| bin (relaxed, as 08a).
- k1 values are shown; k0 gives the same signs with larger errors.

Values are per-session differences, mean ± SEM, at matched RFs (near, |ΔRF| 0-15°) and distant RFs (far, 20-50°).

**PM layer.**

![V1-PM by PM layer](../../10l_IM_layers_labeled/out/IM_V1PM_PMlayers.png)

| V1 L2/3 -> PM L5 minus -> PM L2/3 (k1) | near | far | near - far | sessions |
|---|---|---|---|---|
| | **-0.0012 ± 0.0006 (p = 0.049)** | -0.0006 ± 0.0004 (p = 0.15) | -0.0006 ± 0.0005 (p = 0.22) | 13 |

Correlations with PM L2/3 are slightly higher at all distances, and the decay with |ΔRF| is the same for both layers.

**Projection neurons.** Included labeled neurons per session: V1lab 6-170 (13 sessions with at least 5), PMlab 0-99
(8 sessions with at least 5; 6 for PM L5, 2 for PM L2/3).

![Labeled vs unlabeled, k1](../../10l_IM_layers_labeled/out/IM_V1PM_labeled_k1.png)

| lab - unl (k1) | near | far | near - far | sessions |
|---|---|---|---|---|
| FF: V1 -> PM | +0.0007 ± 0.0007 (p = 0.35) | -0.0000 ± 0.0006 | +0.0007 ± 0.0010 | 13 |
| FF: V1 -> PM L2/3 | +0.0013 ± 0.0012 (p = 0.31) | -0.0002 ± 0.0006 | +0.0015 ± 0.0014 | 13 |
| FF: V1 -> PM L5 | +0.0005 ± 0.0005 (p = 0.33) | -0.0002 ± 0.0007 | +0.0007 ± 0.0009 | 12 |
| FB: PM -> V1 | +0.0012 ± 0.0008 (p = 0.21) | +0.0005 ± 0.0005 | +0.0007 ± 0.0013 | 8 |
| FB: PM L2/3 -> V1 | +0.0015 ± 0.0002 | +0.0003 ± 0.0008 | +0.0013 ± 0.0006 | 2 |
| FB: PM L5 -> V1 | **+0.0031 ± 0.0010 (p = 0.028)** | +0.0008 ± 0.0006 (p = 0.22) | +0.0023 ± 0.0012 (p = 0.11) | 6 |

- **Feedforward:** PM-projecting V1 neurons do not differ from other V1 neurons in their correlations with PM, at any
  distance and with either PM layer.
- **Feedback from PM L5:** V1-projecting PM L5 neurons have higher matched-RF correlations with V1 than other PM L5
  neurons. The difference is positive in 5 of 6 sessions. The largest differences come from sessions with few labeled
  neurons (5-13). LPE11622, with 86 of them, contributes only +0.0007. At k0 the difference is zero
  (+0.0001 ± 0.0017).
- This is the opposite direction from gratings (08a: PMlab L5 lower matched-RF correlations with V1). With 6
  sessions, few labeled neurons and unreliable PM RF positions, it needs confirmation before it is interpreted.
- **Feedback from PM L2/3:** only 2 sessions, not interpretable.

Summary of all differences, k0 and k1: `IM_V1PM_layers_labeled_summary.png` and `.csv` in
`2_pipeline/10l_IM_layers_labeled/out/`.

## Limits

- 5 sessions, so small effects can be missed, especially across areas and in the orientation analysis.
- Filters are linear. Neurons with strongly nonlinear responses are underrepresented, more so in PM. "Included" is not a
  random sample of the population.
- Filter similarity, signal correlation and envelope overlap are measured with different reliability, so the sizes of
  their coefficients should not be read as a strict ranking.
- Position was checked against sparse noise in one session only, and almost entirely in V1. LPE10885_2023_10_20 also
  has sparse-noise RFs (v2) and can serve as a second check.
- IM RF positions of PM neurons are unreliable (section 4), which blurs every PM |ΔRF| analysis, including section 6.
- In the 9 sessions without repeats the noise ceiling, and so the inclusion criterion, comes from 2 presentations. It
  has not been checked that this selects the same neurons as the 10-repeat measure.

## Next steps

1. Sections 1-5 on all 14 sessions (now only section 6), after checking the 2-presentation inclusion criterion in the
   5 repeat sessions.
2. A nonlinear RF model (digital twin, `10e`/`10f`) to include more PM neurons and give more reliable PM RF positions.
3. Split filter similarity into orientation, spatial frequency and phase, to see which part noise correlations follow.
4. FB PM L5: check whether the IM result holds with a stricter PM RF reliability filter, and compare per session with
   the GR result of 08a in the same mice.

## Source tables

`IM_near_far.csv`, `IM_noisecorr_predictors.csv` (and `_per_session`; `spec = same` is the version without
cross-fitting), `IM_orientation_frame_summary.csv`, `IM_orientation_frame_harmonic.csv`. Section 4:
`IM_far_pairs_reliability.csv`, `IM_similarity_slope_gain_model.csv`, `IM_similarity_scale_far.csv` in
`2_pipeline/10k_ana_IM_gain_model/out/`. Section 6: `IM_V1PM_layers_labeled_summary.csv` and `_per_session.csv` in
`2_pipeline/10l_IM_layers_labeled/out/`.
