# Comparison with Yu, Stirman, Dorsett & Smith (eLife 2024/2026)

*"Visual information is broadcast among cortical areas in discrete channels"*, eLife 13:RP97848
(DOI 10.7554/eLife.97848; Version of Record 24 March 2026). Code and data: github.com/yuyiyi/Broadcast_channel.
Written 24 December 2026; numbers from this repo are from the `2_pipeline` outputs named in each row
(deconvolved activity, v2 RFs (F), per session, then mean ± SEM over sessions).

## Summary

Yu et al. image V1 and four higher visual areas (LM, AL, PM, LI; L2/3 only) simultaneously and measure noise
correlations within and across areas. They find that noise correlations are higher between neurons with similar
tuning (signal correlation, preferred orientation, data-driven tuning class), also across areas and for neurons
with non-overlapping RFs, and conclude that V1 and the higher areas communicate through discrete, tuning-specific
"channels" that reflect stable recurrent connectivity.

- **Results that agree with ours:** reliability of single-pair noise correlations, tuning dependence at
  non-overlapping RFs within and across areas, and retinotopy as a determinant of across-area correlations.
- **Where our data challenge their interpretation:** they do not remove shared (gain) fluctuations, which by
  themselves make noise correlations follow signal correlations; in our data much of the across-area tuning
  dependence is gone after removing the first FA mode, and it is absent in spontaneous activity. Their "high NC"
  threshold is not calibrated per pair, and their statistics treat pairs as independent.
- **Code:** the release covers only part of the paper (no RF, Δori, clustering, Fig 4 or model code), lacks
  helper functions and neuron positions, and cannot be run as shipped. Their RF and Δori results can therefore
  not be reproduced from it.

## 1. Their design vs ours

| | Yu et al. | This repo |
|---|---|---|
| Areas, layers | V1, LM, AL, PM, LI; L2/3 | V1, PM; L2/3 and L5; retrogradely labeled V1→PM and PM→V1 neurons |
| Mice, neurons, pairs | 24 mice, 17,990 neurons, ~1.04 M pairs | see `01a` datasets |
| Stimuli | Full-field gratings, 8 directions × 3 SF × 3 TF (72 conditions), 2 s each, 7–25 repeats; subset: gratings + natural movies (2 × 32 s) | GR (16 directions), GN (orientation × speed), SP (spontaneous), IM (natural images) |
| RF mapping | Grating patches (7.5° × 8.8°) at random positions, 2D Gaussian fit | Sparse noise, robust 2D Gaussian fit with shuffle significance (v2) |
| Activity | MCMC-deconvolved spike counts, 1 s bins | Deconvolved activity ÷ mean F, trial response window (GR/GN), 0.5 s bins (SP) |
| Question | Is tuning-specific information mixed between areas? | How does correlated variability depend on RF geometry (ΔRF, collinear vs perpendicular), Δori, layer and projection identity? |

## 2. Results compared

| Yu et al. | This repo | Agreement |
|---|---|---|
| Single-pair noise correlations reproducible across trial halves: R² = 53 ± 24% (Fig 2D) | Split-half noise correlation r ≈ 0.66 (R² ≈ 0.43), 12 GR sessions (`04a_NC_stability`) | Same |
| Mean noise correlation within area 0.012 ± 0.052, across areas 0.0063 ± 0.04 (1 s spike counts) | GR V1–V1 ~0.03–0.06 (`06b`), SP V1–V1 ~0.01, V1–PM ~0.009 (trace correlations, `06b`, `07a`) | Not comparable in level (different bins and normalization) |
| Higher noise correlations for the same preferred orientation in pairs with non-overlapping RFs, within V1/LM/AL and V1–LM/V1–AL (Fig 3B) | GR V1 iso − ortho +0.027 ± 0.004 (p < 0.001, 12 sessions), unchanged with matched ΔRF distributions; PM +0.029 (`06b`). Fraction of significantly positive pairs at distant RFs (20–50°), iso vs ortho: V1–V1 8.9% vs 4.0%, V1–PM 8.5% vs 4.3% (`06x`, `07i`) | Strong |
| RF overlap explains ~6% (within) and ~3% (across) of noise-correlation variance; across-area correlation vs cortical distance is non-monotonic unless RF positions are accounted for (Fig 3A, Fig 3–S2) | Matched (0–15°) − distant (20–50°) RF correlation positive within and across areas. V1–PM: gratings +0.0039 ± 0.0009 (p < 0.001, 20 sessions), spontaneous +0.0028 ± 0.0010 (p = 0.002, 18 sessions) (`07a`) | Same; ours resolves the geometry (direction of ΔRF, layers, projection identity) |
| Area SF-TF biases follow the *number* of high-correlation pairs, not the mean correlation (Fig 4C/D) | Fractions of significantly positive / negative pairs vs ΔRF and Δori (`06w`, `06x`, `07h`, `07i`, `08g`) | Same kind of measure; ours uses a calibrated per-pair test (section 3.4) |
| Grating and natural-movie noise correlations correlate (r = 0.22 ± 0.13), more than the signal correlations do (0.084): a stimulus-independent network (Fig 5) | No grating vs movie comparison in the same neurons (the IM sessions have no GR). SP vs GR: see section 3.2 | Not tested directly |

## 3. Where our results bear on their interpretation

### 3.1 Shared gain is not removed

Signal correlation being the strongest predictor of noise correlation is what shared multiplicative gain
fluctuations predict (Goris et al. 2014; Lin et al. 2015; Arandia-Romero et al. 2016). Yu et al. control for arousal
(pupil and face video by reduced-rank regression, 3.5% of the variance) and use a network model to show that
recurrence *can* stabilize the correlation structure, but they do not remove the shared fluctuation itself.

In our data, removing the first FA mode per area (k = 1) changes the tuning-dependent results substantially. Across
areas, the iso − ortho effect at matched RFs survives only towards PM L2/3 (layer × tuning interaction
+0.0064 ± 0.0021, p = 0.027, gratings; `07a`). A k = 1 version of their within-class vs between-class comparison would
test whether the "channels" are more than shared gain.

### 3.2 The tuning dependence is weaker or absent without a stimulus

In spontaneous activity the retinotopic coupling remains, but the tuning dependence across areas disappears:

- V1–PM fraction of significantly positive pairs, iso − ortho at matched RFs: −0.35 pp (n.s.) in SP vs +5.5 pp
  (p < 0.001) in GR (`07i`).
- Within V1, mean correlation iso − ortho: +0.003 (SP) vs +0.027 (GR) (`06b`). Correlation levels differ about 5×,
  so the relative effect differs less (iso/ortho ratio 1.4 vs 1.8).

One reading: retinotopy is the stimulus-independent part of the across-area coupling, and much of the
orientation-specific part needs visual drive. Their stability argument compares two stimulus conditions (gratings
and movies), not stimulus vs no stimulus.

### 3.3 RF overlap mixes RF position with RF size

In `06y`, at k = 0 pairs with larger RFs are more correlated (RF size | ΔRF, r ≈ 0.09), which makes Gaussian RF
overlap look like a good predictor. This goes away at k = 1, where raw |ΔRF| is the better variable and overlap
adds little (`2_pipeline/06y_rf_overlap/out/report_rf_overlap.md`). Their RF-overlap predictor (code not released)
probably carries the same gain and RF-size effect.

### 3.4 The "high NC" threshold is not calibrated per pair

High-NC pairs are those above the population mean + 2.5 SD of trial-shuffled correlations: one threshold for a
whole population. The width of a pair's null depends on its rate and the sparseness of its counts, which differ
between tuning classes, so the in-class vs between-class difference in the fraction of high-NC pairs is partly a
firing-rate effect. We found the same kind of problem with our former `filter_corr_p` criterion (~10× too liberal
for SP) and replaced it with a per-pair test (Bartlett z with a circular-shift null stratified by tail shape;
`2_pipeline/06w_corr_sign_drf/out/report_corr_sign_calibration.md`).

## 4. Methods and code

### 4.1 Differences in the analysis

| | Yu et al. | This repo |
|---|---|---|
| Noise correlation | Residuals of all 72 conditions concatenated into one vector per neuron, then one Pearson r (methods; the function `NeuCor` is not released) | Per stimulus condition, then averaged; only conditions with ≥ 10 trials |
| Consequence | With deconvolved counts the residual variance grows with the mean, so conditions that drive both neurons dominate the correlation. This inflates its dependence on signal correlation. | Conditions weighted equally |
| Response window | First 1 s of each 2 s stimulus (`SinGratSpikecount.m`). The 8 directions of an SF-TF block are shown back-to-back without gray, in a fixed order `[0,135,270,45,180,315,90,225]`; the carryover from the previous direction is then the same in every repeat and ends up in the mean (mostly harmless). | Trial response window per protocol |
| Natural movie | 1 s bins of each 32 s movie, residuals across repeats per bin, 64 bins pooled (`NSC_compare.m`) | — |
| Neuron filter | Geometric-mean maximal rate > 0.5 (within) / 0.4 (across), responsiveness, reliable spike inference | RF fit r² > 0.1 for ΔRF analyses; no rate filter |
| Across-area inclusion | Only area pairs sharing > 40% of the population RF | All V1–PM pairs, analysed as a function of ΔRF |
| Shared-mode removal | None | k = 0 and k = 1 (first FA mode per area) |
| Significance of single pairs | Population mean + 2.5 SD of trial-shuffled correlations | Calibrated per-pair test (`corrsign_lib`) |
| Statistics | Pairs pooled across sessions: SEM = SD / √n_pairs and t-tests over pairs (e.g. Fig 3B, N = 3401 pairs); variance explained from random subsets of 100 pooled pairs | Effects per session, then mean ± SEM over sessions |
| Neuropil | First PC of a surrounding mask subtracted | suite2p neuropil subtraction |

Pooling pairs across sessions makes the p-values of Fig 3B and Fig 4B much too small (pairs of one session share
neurons and session-level fluctuations), and lets differences in correlation level between sessions enter the
variance-explained estimates of Fig 3A/C.

### 4.2 State of the released code

The repository contains five MATLAB files (`SinGratSpikecount.m`, `MovieSpikecount.m`, `NSCmean_vsDist.m`,
`NSC_compare.m`, `FR_pupilAna.m`) and the pooled spike times.

- Helper functions are missing: `NeuCor`, `NeuCor_shulf`, `NeuDistance`, `GeometricMeanFR`, `RRR_bySVD`, `myPSTH`,
  `vectCat`, `barwitherr`.
- File names do not match: the scripts load `pooldata_SinGrat.mat` and `pooldata_pupiltrack.mat`; the repository
  has `pooldata_SinGrat1–5.mat` and `poolpupildata_sub*.mat`.
- The data has no neuron positions (`pooldata.Region`, used for cortical distance), and `pooldata_ComboStim.mat`
  lacks `ROIloc`, which `NSC_compare.m` uses. It contains spike times, imaging parameters and area IDs only: no RFs
  and no tuning.
- No code for RF mapping and overlap, the Δori analysis (Fig 3B), GMM clustering (Fig 1), high-NC fractions and
  community detection (Fig 4) or the LIF network (Fig 6).
- Smaller inconsistencies: the code lists spatial frequencies 0.02 / 0.04 / 0.16 cpd where the paper says
  0.02 / 0.05 / 0.19; a comment in `NSC_compare.m` says stimuli last 2 s while `StimTimeIndv = 1` (correct for the
  1 s movie bins).

The shipped data could be used to recompute their noise correlations with our per-condition method, but not their
RF or tuning results.

## 5. Use for our paper

- Cite as independent support for tuning-dependent correlations at non-overlapping RFs, within and across areas,
  and for the reliability of single-pair noise correlations from mesoscopic imaging.
- What we add: the geometry of ΔRF (direction relative to the preferred orientation), V1 L2/3 vs PM L2/3 and L5,
  retrogradely labeled projection neurons, spontaneous activity, removal of the shared mode, a calibrated per-pair
  test and session-level statistics.
- Discussion point: the tuning dependence of across-area noise correlations is reduced by removing the shared mode
  and absent without a stimulus, whereas the retinotopic dependence persists in both cases. "Channels" may then be
  partly shared gain acting on similarly tuned neurons, and the stimulus-independent part of the coupling is
  retinotopic.

### Possible follow-up checks

- [ ] Their Fig 3A/C per session: variance of the noise correlation explained by signal correlation (`sig_corr` from
      `01b`), |ΔRF|, ΔXY and Δori, at k = 0 and k = 1.
- [ ] Their noise-correlation method: concatenated residuals over all directions instead of the per-condition average,
      and how much this changes our iso − ortho effect.
- [ ] Their "high NC" threshold applied to our data, compared with the calibrated test, per tuning group and rate.
