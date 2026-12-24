# Noise correlations during natural images: which functional features do they follow?

December 2026. Scripts: `1_scripts/10_naturalimages/10h_run_IM_rf_noisecorr.py` (RF fits, correlations) and
`10i_ana_IM_noisecorr.py` (statistics, figures). Figures and tables are in this folder.

## Conclusion

- **Within V1 and within PM**, noise correlations fall with RF distance. At matched distance they are higher for pairs
  with similar RFs (filter similarity) and similar image responses (signal correlation).
- **Across V1 and PM**, filter similarity is the one clear predictor. The decrease with RF distance is small and
  not significant, and signal correlation does not predict noise correlation.
- **Orientation difference** adds little once filter similarity is known.
- **Collinear vs perpendicular geometry** is not established. With 5 sessions the estimates are too noisy to show
  it or rule it out.

## Data and method

- 5 sessions with repeated images: 100 images × 10 presentations and 2300 images × 2.
- **RF fits**: linear filter per neuron (ridge regression on image pixels, 3° resolution), fitted on the 2300 images
  and tested on the 100 held-out images. Quality q = test correlation / noise ceiling.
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
| V1-V1 | +0.0050 ± 0.0012 (p = 0.016) | +0.0042 ± 0.0003 (p = 0.0002) |
| PM-PM | +0.0053 ± 0.0011 (p = 0.009) | +0.0040 ± 0.0014 (p = 0.042) |
| V1-PM | +0.0023 ± 0.0008 (p = 0.052) | +0.0007 ± 0.0003 (p = 0.077) |

The V1-PM difference is positive in all 5 sessions but not significant.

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

## 4. No established collinear or perpendicular structure

Here ΔRF is rotated by the source filter's orientation. "Stratified" estimates the angular effect within source
orientations, which avoids the sampling confound found for gratings (see
[the report](../../06q_ana_shared_mode_anisotropy/out/report_shared_mode_anisotropy.md)).

![Perpendicular enhancement](IM_orientation_frame.png)

- No stratified estimate differs significantly from zero.
- Iso-tuned V1 pairs at k1 are uncertain: naive +0.0013 ± 0.0002 (p = 0.006), stratified +0.0016 ± 0.0009 (p = 0.15). The
  estimate is as large after stratifying, only less precise. This does not show that it is an artefact, nor that it is real.
- PM-PM iso and ortho pairs are not shown: only 2 sessions have enough of them.

## Limits

- 5 sessions, so small effects can be missed, especially across areas and in the orientation analysis.
- Filters are linear. Neurons with strongly nonlinear responses are underrepresented, more so in PM. "Included" is not a
  random sample of the population.
- Filter similarity, signal correlation and envelope overlap are measured with different reliability, so the sizes of
  their coefficients should not be read as a strict ranking.
- Position was checked against sparse noise in one session only, and almost entirely in V1.

## Next steps

1. More sessions with repeats, or model-based residuals on all trials, to resolve V1-PM and the orientation frame.
2. A nonlinear RF model (digital twin, `10e`/`10f`) to include more PM neurons.
3. Split filter similarity into orientation, spatial frequency and phase, to see which part noise correlations follow.

## Source tables

`IM_near_far.csv`, `IM_noisecorr_predictors.csv` (and `_per_session`; `spec = same` is the version without
cross-fitting), `IM_orientation_frame_summary.csv`, `IM_orientation_frame_harmonic.csv`.
