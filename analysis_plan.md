# RF geometry: Analysis Plan

Working title: *Functional organization of correlated variability in hierarchical visual cortex*.

Each analysis has a **Motivation** (why it is in the paper), **Analyses** (what to implement and run) and
**Checks** (open issues, controls, things that must be true before a result is trusted). Sections map to the
script steps in `1_scripts/` (step numbers in brackets). Check the existing code base first and reuse or extend
what is already there (`corr_lib.bin_corr_deltarf_ses`, `collinear_selectivity_index`,
`plot_2D_mean_corr_dori`, `pair_lib.compute_pairwise_delta_rf`, `rf_lib.smooth_rf`, ...) rather than
rewriting it. Sources: lab meeting 10-10-2025 (slides and comments), manuscript draft `MS_RF_Geometry_MOL_v1`.

---

## Key checks: what must hold for the V1-PM geometry result to be meaningful

The central result is that V1-PM correlations depend on the spatial offset between the RFs relative to the
preferred orientation (collinear vs perpendicular, per Δori). Three things must be shown before this result
carries weight; they come before any of the laminar/projection refinements (section 7) and go in Fig 4.

1. **Consistent across animals.** Is the dependence of V1-PM correlations on the RF offset relative to the
   tuning present in each animal, not driven by one or two sessions?
   - [ ] Compute the rotated V1-PM and PM-V1 maps, CSI and RAI per session, and show them per animal (all
         sessions of a mouse together); count how many animals show the effect with the same sign.
   - [ ] Test across animals (mean ± SEM over animals; mixed model with animal and session as random effects),
         and leave-one-animal-out: does the effect survive dropping any single mouse?
2. **Present for all orientations, not a sampling artifact.** Is it present for each preferred orientation
   separately, and/or is it driven by a systematic difference between the sampled V1 and PM RFs?
   - [x] **Answered December 2026 (`06p`/`06q`): within area it IS a sampling artifact for GR k = 0.** Per-session
         RF sampling is elongated in azimuth (V1: ~90% of surround pairs separated mainly in azimuth; PM ~60%, V1-PM
         ~70%), so rotation puts horizontal-bar sources' pairs on the collinear axis and vertical-bar sources' pairs
         on the motion axis; iso-pair correlation levels differ by preferred orientation at k = 0 (vertical >
         horizontal bars), so the pooled map shows a perpendicular stripe (GR V1 iso +0.0075) that a
         composition-only model (orientation x |ΔRF| bin means, no angle) reproduces (+0.0080) and that is absent
         within orientations (stratified harmonic fit −0.0007 ± 0.0022). Use `fit_harmonic(strata=...)` /
         `fit_harmonic_sessions(strata='pref')` for every geometry estimate; redo the V1-PM (07c) and labeled (08)
         geometry with it. Earlier sub-item kept for reference:
   - [ ] Split the source neurons by preferred orientation (0, 45, 90, 135; or the 8 GR orientations) and
         compute the map and CSI per orientation. With rotation, a fixed offset between the V1 and PM RF
         populations (e.g. PM RFs systematically above or nasal of V1 RFs) projects onto the collinear axis for
         one orientation and the perpendicular axis for the other, so a per-orientation analysis exposes it.
   - [ ] Quantify the mean V1→PM RF offset (azimuth, elevation) per session and its spread; build the null map
         expected from that offset alone (rotate the observed ΔRF distribution by shuffled preferred
         orientations, null (b)/(c) in section 0.4) and compare.
   - [ ] Match the ΔRF distributions across orientation groups (subsample pairs) and check the effect remains.
   - [ ] Difference maps instead of session-mean maps (`06g` GR / `06h` SP within, `07f` GR / `07g` SP across, exploratory, December 2026):
         tuned vs untuned neurons (median split of `tuning_var`, iso- vs ortho-tuned CSI), and (`07f`/`07g`) observed −
         preferred-direction shuffle null: 'target' shuffle (rotated ΔRFs identical, Δori destroyed) and 'all' shuffle (null (b) above). Validated
         on planted structure; check which Δori-specific CSI effects survive the 'all' null.
3. **Running vs stationary: related to visual flow?** Is it present during running and stationary periods, or
   only in one of them?
   - [ ] GR: split trials by running speed (`respmat_runspeed`, threshold e.g. 1 cm/s; match trial numbers) and
         recompute noise correlations, maps and CSI for each. SP: split frames by `runspeed_F`.
   - [ ] If the perpendicular surround effect appears only during running, relate it to the 90° (visual-flow)
         direction preference of PM: split by stimulus direction and by preferred direction (flow vs
         non-flow), and check whether it scales with running speed.

---

## Next analyses (added 21 December 2026)

Follow-up list after the co-author presentation, not started. Sections 5, 6, 7 and 8 have the background.

**Headline result to emphasize: spontaneous V1-PM correlations are higher for retinotopically matched pairs.** Without
any visual stimulus, V1-PM pairs with matched RFs (0-15°) are more correlated than distant pairs: 0.0113 vs 0.0085,
difference +0.0028 ± 0.0010, p = 0.002, 18 sessions (`07a`); with gratings +0.0039 ± 0.0009, p < 0.001, 20 sessions.
Ongoing activity is therefore coordinated between areas according to retinotopy, which a shared stimulus cannot
explain, and the two neurons lie in different areas, so neuropil or optical crosstalk is an unlikely explanation.
- [ ] Give it its own main-figure panel (proposal: lead Fig 2 with it) and a place in the abstract: curve per session
      and mean, unrotated 2D ΔRF map, and the effect per animal.
- [ ] Controls: k = 1, still frames only (item 1), RF-label shuffle within area, matched RF coverage per session,
      leave-one-animal-out.
- [ ] Effect size relative to the overall V1-PM level, next to the within-area effects (V1-V1, PM-PM).

**Second major result: V1 L2/3 couples to both PM layers by retinotopy, but like-to-like only to PM L2/3.** (`07a`,
23 December 2026; V1 L2/3 sources, deconv, v2 RFs with r² > 0.1, k = 1 = first FA mode per area removed.)
- *Retinotopic coupling to both PM layers.* Matched (0-15°) − distant (20-50°) RF correlation is positive for PM L2/3
  and PM L5 targets: gratings +0.0014 ± 0.0003 (p = 0.0003, 18 sessions) and +0.0021 ± 0.0005 (p < 0.0001, 19);
  spontaneous +0.0013 ± 0.0004 (p = 0.001, 17) and +0.0023 ± 0.0009 (p = 0.0005, 17). Not different between the PM
  layers (p = 0.64 and 0.10; L5 tends larger). The decay constant does not differ either (τ of the mean curve,
  bootstrap over sessions: gratings 7.3° vs 6.3°, spontaneous 4.0° vs 6.0°, PM L2/3 − L5 p = 0.73 and 0.51).
- *Tuning specificity only towards PM L2/3.* The matched − distant effect is larger for iso- (Δori 0°) than for
  ortho-tuned (90°) pairs towards PM L2/3 (gratings +0.0040 ± 0.0011, p = 0.007; spontaneous +0.0036 ± 0.0012,
  p = 0.014; 11 sessions), not towards PM L5 (−0.0004, p = 0.83; +0.0003, p = 0.32). Layer × tuning interaction,
  (iso − ortho)_L2/3 − (iso − ortho)_L5 per session: gratings +0.0064 ± 0.0021, p = 0.027; spontaneous
  +0.0036 ± 0.0016, p = 0.084 (10 sessions with both).
- Interpretation: V1 L2/3 → PM L2/3 coupling follows both retinotopy and orientation preference (like-to-like at
  matched RFs); V1 L2/3 → PM L5 coupling follows retinotopy regardless of orientation preference. Correlations, not
  connectivity: also consistent with shared input.
- [ ] Robustness: the interaction is weaker at k = 0 (gratings +0.0083 ± 0.0064, spontaneous +0.0032 ± 0.0018, both
      p = 0.19) and the spontaneous iso − ortho effect towards PM L2/3 was absent with dF (+0.0001, p = 0.97). Check
      per animal, leave-one-animal-out, and with the tuned-neuron filter (gOSI top 50%) varied.
- [ ] PM L5 has half the tuned pairs of PM L2/3 (SEM of iso − ortho 2× larger): a power-matched comparison
      (subsample PM L2/3 pairs to the PM L5 count) before claiming the absence in L5.
- [ ] Same test for PM → V1 direction-specific maps and for labeled V1 → PM projection neurons (08).

1. **Does the 2D geometry of spontaneous V1 correlations depend on locomotion?** (extends 06d, key check 3)
   - [ ] Split the SP frames into still and locomotion with `runspeed_F` (e.g. < 0.5 and > 1 cm/s, minimum bout duration,
         a margin around transitions); recompute the trace correlations per state with the same amount of
         data in both (subsample the longer state); keep sessions with enough of both states.
   - [ ] Per state: unrotated and rotated V1-V1 maps (all, iso, ortho), correlation vs |ΔRF|, stratified harmonic fit;
         paired comparison over sessions, k = 0 and k = 1. Locomotion probably raises the overall level, so compare
         structure, not only level. Same split for V1-PM.
2. **V1 2D map per orientation: show the artefactual structure directly** (extends 06q)
   - [ ] GR, k = 0: one map per stimulus orientation (noise correlations of those trials only) and one per preferred
         orientation, on one color scale, each with its pair-count map, next to the pooled map.
   - [ ] Expected if the perpendicular stripe is a composition effect: the pairs lie along the collinear axis for
         horizontal bars and along the motion axis for vertical bars, the level differs between the maps, no single
         map has a stripe, and pooling them creates it. A stripe within single orientations would contradict 06q.
   - [ ] Same at k = 1, where the level difference should be gone.
3. **V1 map for 0° vs 180°: directionality** (extends 07e to within area)
   - [ ] Rotate by the preferred direction; compare pairs with Δdir 0° and 180°, DSI-filtered. For V1-V1 at Δdir 0° each
         pair enters in both orders, so the map is point-symmetric and ahead - behind is 0 by construction. Only
         Δdir 180° can show it: neurons whose preferred directions point towards each other vs away from each other.
   - [ ] Also per stimulus direction, 0° vs 180° (and 90° vs 270°): same bar axis, opposite motion. For the same pairs,
         plotted without rotation, the RF sampling is identical, so the difference isolates direction.
   - [ ] Stratify by preferred direction (`strata='pref_dir'`).
4. **Maps of the fraction of significantly positive and negative pairs**
   - [ ] V1-V1 first (SP and GR; unrotated, all pairs, iso, ortho), then PM-PM and V1-PM, with the calibrated per-pair
         test (`method='frac'`, α = `params['corr_thr']`), k = 0 and k = 1. Existing posf/negf maps from before the new test
         must be rerun; this needs the `_logp` fields, so rerun `01b` where they are missing.
   - [ ] Show the chance level (α/2 per sign), pairs per bin and N sessions. The fractions follow the overall
         correlation level, so the composition confound applies here too: also show them per preferred orientation.
   - [ ] Validates (or not) the ΔRF version of surround inhibition; so far the former 06j/06k and 06w find no robust negative surround.
5. **V1 CSI, done carefully** (extends 06d, 06e, 06g, 06h, 04e/04f)
   - [ ] Fix one tuning filter in advance, from tuning reliability and not from the size of the CSI. Candidates:
         cross-validated von Mises fit (`vm_r2_cv`) and the bootstrap SD of the preferred orientation (`vm_pref_ori_sd`).
         06d and 06e now override `tuned_thr` with different values (0.05 and 0.025). For SP, rebuild the
         dataset to get the `vm_*` columns, and treat GN-tuned sessions (3 orientations) separately.
   - [ ] Tuned vs untuned maps as a control (untuned = no reliable preferred orientation): real geometry should
         be present for tuned pairs and grow with tuning reliability. Match the groups on ΔRF sampling, preferred
         orientation and activity. Also test which neuron has to be tuned: source, target or both.
   - [ ] Report naive, composition-only and stratified CSI side by side, k = 0 and k = 1, plus the preferred-orientation
         shuffle null. The tuned vs untuned difference in GR (06g: iso CSI -0.0099 vs -0.0031) and the 04f filter ranking
         are naive k = 0 estimates and therefore include the composition confound; redo both stratified.
   - [ ] Current SP status (06h): tuned iso +0.0005 ± 0.0005, untuned -0.0003 ± 0.0005 (18 sessions), n.s.
         Test the sensitivity to the surround range and sector width, and report the smallest detectable effect.
6. **Decay constant τ of V1 L2/3 - PM L5 vs PM L2/3: outliers and test** (07a)
   - [x] Paired or unpaired? **Paired**: Wilcoxon signed-rank over sessions with a valid τ in both layers. Only 5 of 20
         grating sessions (p = 1.0) and 8 of 18 spontaneous sessions (p = 0.46) qualify, but the plot also shows
         the unpaired sessions, and the medians use them: the visible difference is not what is tested.
   - [ ] Outliers: 71° (PM L5, gratings) and ~54° (PM L2/3, spontaneous), both in paired sessions. A τ beyond the fitted
         range (0-50°) is an extrapolation. Inspect the two curves and fits, then set a criterion that applies to all
         fits (e.g. discard τ > 50°, stricter relative SE) instead of removing single points. The 54° point
         is only just beyond a 50° limit, so report the result with and without the exclusion.
   - [ ] Show paired sessions separately from unpaired ones; add a test that uses all sessions (mixed model with session
         as random effect, or Mann-Whitney as a secondary test).
   - [ ] More robust than τ per session: fit both layers jointly with a hierarchical model or on session-averaged curves
         (bootstrap over sessions), and compare the matched - distant effect, which is defined in more sessions
         (spontaneous: L5 +0.0045 vs L2/3 +0.0025, paired p = 0.051, n = 16).
7. **Natural images: use all sessions where the 10 repeats are not needed** (extends 10h/10i)
   - Data: 14 IM sessions from 11 mice, 5600 trials each. 5 have 100 images x 10 + 2300 x 2; the other 9 have
     2800 images x 2 (now unused). Two presentations per image give noise residuals too (~2800 dof per session, vs
     3200 in the 5 sessions now used).
   - [ ] All 14 sessions: linear RFs, noise correlations (k = 0, k = 1), ΔRF decay, filter similarity (cross-fitted between
         presentations 1 and 2), orientation-frame harmonic fits (now underpowered) and per-animal consistency.
   - [ ] The 100 images x 10 are for validation only: RF prediction against the noise ceiling, never for fitting the RFs.
         In the other 9 sessions, hold out images with their 2 presentations (100 images, or cross-validation over all
         images, which is less noisy) and estimate the ceiling from the correlation between the presentations.
   - [ ] Check in the 5 repeat sessions that the 2-presentation quality measure selects the same neurons as the
         10-repeat measure before applying one inclusion criterion to all 14 sessions.
   - [ ] Only the 5 repeat sessions: noise correlations per image and the 900-dof `rep` variant.

Suggested order: 4 and 2 first (they decide which map claims stand), then 5, 1 and 3; 6 and 7 are independent.

---

## 0. Framework and shared conventions

### 0.1 Research questions
1. Are anatomical wiring rules and causal perturbation results reflected in functional connectivity
   (pairwise correlations) *in vivo*, within V1, within PM and between V1 and PM?
2. What is the tuning relationship between lower- and higher-order neurons as a function of RF geometry:
   matched vs mismatched RFs, collinear vs perpendicular displacement, feedforward vs feedback, L2/3 vs L5?

### 0.2 Hypotheses from the literature (what each result is compared against)
- **Within area, like-to-like:** nearby and co-tuned neurons connect preferentially (Ko 2011, Cossell 2015,
  Lee 2016, Wilson 2016); focal optogenetic activation gives nearby excitation + surround inhibition and
  activates co-tuned / suppresses ortho-tuned neurons (Chettih & Harvey 2019, Marshel 2019, Russell 2024,
  Finkelstein 2023, Oldenburg 2024, Fisek 2024) → a Mexican-hat profile in ΔRF. Rosenbaum 2016: noise
  correlations in monkey V1 positive in the center, negative in the surround, but only after removing the
  dominant mode of variability.
- **Within area, collinear:** long-range horizontal connections link co-oriented columns and extend along the
  axis of the preferred orientation (Gilbert & Wiesel 1989, Malach 1993, Bosking 1997); spine imaging shows
  co-oriented and co-axial inputs (Iacaruso 2017), matching edge co-occurrence statistics of natural images.
  Co-oriented and co-axial are separate claims and must be teased apart (Huang 2014: optogenetic column
  activation does not selectively drive co-axial columns).
- **Across areas:** connections are retinotopically matched but feedback is more diffuse (Marques 2018);
  feedback targets locations perpendicular to the bouton's preferred orientation (Marques 2018), which depends
  on visual experience and depletes the collinear center (Dias, Rajan et al. 2024/2025; argued to arise from
  anti-Hebbian plasticity — do *not* describe it as feedback extending its ΔRF). L5 feedback has a larger
  median ΔRF than L2/3 feedback (Dias 2025). Feedforward stimulation excites and inhibits equally across ΔRF;
  feedback (Tlx3 L5) stimulation suppresses the center and excites the surround — an inverse Mexican hat
  (Fisek 2023). "Dis-association field" for feedback (Keemink & van Rossum 2016).
- **Gain:** shared gain fluctuations make noise correlations tuning dependent independently of ΔRF
  (Arandia-Romero 2016, Ecker 2014, Goris 2014, Lin 2016); signal and noise correlations are correlated
  (early work by Kohn and colleagues; Papale et al. 2025); similar neurons also share spontaneous correlations.

### 0.3 Definitions (also in CLAUDE.md)
- ΔRF = vector from the source neuron's RF center to the target neuron's RF center (deg; + az right, + el up).
- Rotated ΔRF: rotated by the source neuron's preferred orientation → x = collinear axis, y = orthogonal axis.
- Δori = difference in preferred orientation (0–90°) or direction (0–180°) between the two neurons.
- Center vs surround (matched vs distant RFs): near (`params['deltarf_center']`) vs far (`params['deltarf_surround']`)
  per session, in `06a`/`06b`, `07a`, `08b`/`08c`. The RAI (center − surround)/(center + surround) is no longer
  computed in the geometry scripts, which study the surround only (it depends only on |ΔRF|, as the near/far
  measures).
- CSI = collinear − perpendicular (correlation units; `method='index'` gives the old normalized (c − p)/(c + p)),
  surround only (four 90° sectors).
- Correlation types: `noise_corr` (GR/GN: trial residuals after removing stimulus means, averaged over
  stimuli), spontaneous correlation (SP: trace correlation of the unfiltered traces in 0.5 s bins), each also split into positive and
  negative pairs.

### 0.4 Shared infrastructure to build once
1. **Datasets** `[01a]` — done: GR, GN, SP datasets with shared selection (see CLAUDE.md), each in a dF
   and a deconv version (deconvolved activity divided by each neuron's meanF): `dataset_GR_dF_2_all`,
   `dataset_GR_deconv_2_all`, ... Analyses load `params['calciumversion']`. Re-run when `params` changes.
2. **Pairwise matrices per session** `[01b]` — done for the basic matrices: trace, signal and noise
   correlations and the trace and noise covariances (dF and deconv), Δori, anatomical distance and |ΔRF| for F,
   Fneu and Fsmooth, stored per session
   and attached with `rfgeometry.loaddata.pairwise.load_pairwise`. Still to do: extend to the full pairwise table
   with, for every pair: area pair, layer pair, projection pair, correlation (noise/spont, pos/neg),
   ΔRF vector, |ΔRF|, rotated ΔRF (collinear, orthogonal), RF angle, Δori, Δdir, anatomical distance, RF fit
   quality of both neurons, tuning of both neurons, noise level. Every map/curve/index is then a groupby on this
   table. Stored in `store/`, not recomputed per figure.
3. **Session-level aggregation**: every curve, map and index is computed per session first; plots show mean ±
   SEM across sessions; pooled-pairs results only as a supplementary comparison. Report N pairs and N sessions
   in every plot.
4. **Null models** (`shuffle_lib`): (a) shuffle correlations across pairs within a session and area pair,
   (b) shuffle preferred orientation across neurons (breaks tuning-geometry relation, keeps ΔRF structure),
   (c) random rotation angle instead of the preferred orientation (breaks collinear axis).
5. **Statistics**: per-session indices tested against 0 (Wilcoxon/t-test across sessions) and against the null;
   mixed models with session as random effect for comparisons across Δori, layers, projection classes;
   multiple-comparison correction `params['multcomp_method']`.

---

## 1. RF mapping and retinotopy `[02_rf_mapping]` (Supplementary Figure: RF mapping in V1 and PM)

**Motivation.** Every result depends on ΔRF, so RF estimates must be accurate and their limits known. PM RFs
are ~2.5× larger (median 75 vs 199 deg²) and cortical magnification differs ~4× between V1 and PM; the
overlap of the imaged V1 and PM retinotopic regions varies across sessions, which shapes the ΔRF distribution
of V1–PM pairs.

**Analyses.**
1. Improve the RF estimate: fit a regression model of the sparse-noise response (e.g. ridge/RRR on the stimulus
   frames) instead of the activity-triggered average, smooth the RF map a little, then fit the 2D Gaussian.
   Run a second fitting round with the Gaussian initialized at the mean RF of nearby neurons. Compare with the
   current fits: fraction of well-fit neurons (R² > `params['rf_r2_thr']`), agreement with the retinotopic map,
   agreement with RFs estimated from natural images `[08d, 08g]`.
2. Quantify RF size (V1 vs PM, L2/3 vs L5, labeled vs unlabeled), cortical magnification (ΔRF vs Δxy
   slope) `[02a, 02b]`.
3. ΔRF distribution per area pair and per session (histograms per session) `[02a]`.
4. Figure details: colorbars and nasal/temporal labels on ISI maps; state the SD of the Gaussian ellipse shown
   (1 or 2 SD).

**Checks.**
- [ ] Head angle is 13–15° relative to the screens. Quantify how a rotation of the RF coordinates and of the
      grating orientations by this angle changes the collinear/orthogonal assignment and the CSI.
- [ ] How many neurons have their RF replaced by the neighbour estimate (`Fsmooth`), per area and layer? Run
      the main results with fitted RFs only (`F`, R² above threshold) as a control.
- [ ] RF outliers (`exclude_outlier_rf`) per area: thresholds 20° (V1) / 40° (PM) justified?

---

## 2. Noise correlations: data quality and controls `[04_noise_correlations]`

**Motivation.** Correlations from calcium imaging are sensitive to slow drift, neuropil, labeling-related
differences in trace properties and imaging timing. These must be excluded as explanations for ΔRF- and
label-dependent effects.

**Analyses.**
0. Compute trace, signal and noise correlations, trace and noise covariances and pair geometry once for all GR,
   GN and SP sessions
   `[01b_run_pairwise]`; later scripts load them instead of recomputing.
1. Stability of correlations across session halves `[03b]`; noise and trace correlations vs cell properties
   (skew, depth, noise level) `[03c, 03d]`.
2. dF/F vs deconvolved: do the main ΔRF curves and maps hold for both? Both dataset versions exist now: rerun
   the key analyses with `params['calciumversion'] = 'deconv'`. Choose one for the paper (currently dF) and
   show the other in a supplement.
3. Labeled vs unlabeled neurons: skew, noise level, event rate, mean F; are higher correlations of labeled
   cells explained by these? Match pairs on these properties.
4. The earlier exploratory scripts for dF vs deconv, high-pass filtering (0.01 Hz) and GR/GN confounds are in
   `1_scripts/deprecated/` (`03a`–`03d`): reuse pieces when redoing points 2–3, but do not run them as they are.

**Checks.**
- [ ] Asynchronous imaging in SP (and GR): planes and areas are scanned sequentially within a 5.35 Hz frame,
      so V1 and PM neurons are sampled at different times. Compare same-plane vs different-plane pairs and
      compute correlations at lag ±1 frame.
- [ ] Unequal elicited activity across stimuli (e.g. 90° visual flow overrepresented / stronger responses):
      subsample trials and/or neurons preferring 90° to match the other directions and recompute.
- [ ] Sessions with drift are excluded in `params['exclude_sessions_drift']`; document the criterion.
- [ ] Noise-level filtering: neurons are not filtered in the datasets; decide the pair-level criterion
      (`noise_level` < 20 as in `hist_corr_areas_labeling`) and apply it consistently.

---

## 3. Single-neuron tuning `[03_tuning]` (metrics computed in `01a`, overview in `03a_tuning_overview`)

**Motivation.** The collinear analysis rotates ΔRF by the preferred orientation; the tuning estimate and the
neuron selection determine which pairs enter each map. PM neurons over-represent cardinal directions and
visual flow (90°).

**Analyses.**
1. Preferred orientation/direction distributions for V1/PM, L2/3/L5, labeled/unlabeled (slide "cardinal
   directions and visual flow").
2. Fit von Mises functions to GR tuning curves (binned orientation); use well-fit neurons for the geometry
   analyses and compare with the current gOSI selection.
3. Direction selectivity: DSI distributions; preferred direction relative to the RF location.

**Checks.**
- [ ] Is the 90° visual-flow overrepresentation a feature of higher visual areas in general? (Also present in
      LM boutons, Dias et al.) Compare with V1.
- [ ] So far only pairs where *both* neurons are tuned (gOSI) are included. Does it matter whether the
      lower-order or the higher-order neuron is tuned?

---

## 4. Shared gain makes correlations tuning dependent, independent of ΔRF `[05_within_area_dXY, 06_within_area_dRF, 07_across_areas]`

**Motivation.** Behavioral state modulates activity across V1 and PM together (population rate, running,
pupil, video motion energy correlate). Shared multiplicative gain increases correlations between co-tuned
neurons independently of their RF positions. This component must be separated from the spatially organized
component before interpreting maps (slides "Impact of shared population activity" and "Shared gain").

**Analyses.**
1. Noise correlation vs Δori for V1-V1, PM-PM, V1-PM (GR): tuning dependence within and across areas.
2. Split activity into behavior-predicted (RRR on running, pupil, video PCs) and residual parts; show that only
   the residual (behavior-unrelated) correlations depend on ΔRF (MS Fig 3b) and on anatomical distance
   (Fig 3h). Do this for SP and GR.
3. Show that the tuning dependence scales with how strongly neurons are coupled to the global modulation
   (population coupling).

**Checks.**
- [ ] Which ΔRF results survive after removing the first factor/mode of shared variability (as in Rosenbaum
      2016)? The current scripts already reconstruct covariance from FA components 1..n; make the number of
      removed components a parameter and report results with and without.

---

## 5. Retinotopic structure of correlations, independent of tuning `[05_within_area_dXY, 06_within_area_dRF, 07_across_areas]` (MS Figs 1, 3)

**Motivation.** First establish the spatial structure without conditioning on Δori: how correlations depend on
ΔRF within and across areas and layers, and whether there is center–surround (Mexican hat) structure.

**Analyses.**
1. Correlation vs |ΔRF| for V1-V1, PM-PM, V1-PM; exponential fits (amplitude, decay, offset) with bootstrapped
   95% CIs (N = 500). Fits and error bars per session, mean ± SEM across sessions `[05a]`.
2. Extend the ΔRF bins, especially for PM (larger RFs, larger ΔRF range): bins up to the PM ΔRF range, and a
   version with ΔRF normalized by RF size.
   *Done (06y within, 07j V1-PM, December 2026):* size-normalized distance d_N and Gaussian RF overlap vs raw |ΔRF|.
   At k = 1 raw |ΔRF| is the better variable: |ΔRF| still predicts at fixed d_N (V1 r ≈ −0.01 to −0.03), d_N adds
   little at fixed |ΔRF| and ΔXY, and normalizing does not make the profiles cleaner (η² ratio 0.8–1.0 in V1, 1.1–1.5
   in PM, n.s. at k = 1). Overlap adds a small, significant amount on top of |ΔRF| and ΔXY in V1 (r ≈ 0.01). At k = 0
   (GR especially) pairs with larger RFs are more correlated (RF size | ΔRF r ≈ 0.09), which makes d_N and overlap look
   better; this goes away with FA mode 1, so it is a shared-gain effect, not RF overlap. Pairs with reliable RFs
   (split-half below median) have a ~50% larger matched − distant effect (regression dilution by RF center error).
   Screen-edge RFs (V1: centers pinned at the bottom edge; PM: ~40% within 1σ of an edge) dilute the effect slightly.
   Tilted Gaussian RF fits (pilot 00h) do not help: no reliable RF angle, slightly less stable centers.
3. Mexican-hat-type 2D (non-rotated) ΔRF map for PM at its own spatial scale, L2/3 only (L5 shows no such
   organization). Same for V1.
4. Layers: V1L2/3–PML2/3 vs V1L2/3–PML5. Is the peak of correlations with PM L5 at a larger ΔRF (as L5
   feedback has a larger ΔRF, Dias 2025)? Show the deep plane in L5 (400–450 µm) separately.
5. Within-session comparison: in sessions with both PM L2/3 and PM L5, does V1L2/3 interact differently with
   the two layers? (Strongest test, controls for session differences.)
6. Labeled neurons: higher correlations within V1, within PM and across V1–PM, depending on ΔRF (two-way ANOVA
   ΔRF × projection class) (MS Fig 3g).
7. Correlation vs anatomical distance (MS Fig 3h).
8. Positive and negative correlations separately: center–surround structure of E and I interactions?
   `[06i/06j, now 06w]` done for V1–V1 (SP, GR; December 2026): with a calibrated per-pair test and reliable (v2 significant)
   RFs, no robust surround of negative correlations, with or without FA mode removal; the earlier ring pattern came
   from the miscalibrated `filter_corr_p` criterion, mislocalized RFs at large ΔRF and color scaling. Matched-RF pairs
   have a wider distribution (more positive and, relative to a shift, more negative pairs). See
   `2_pipeline/06w_corr_sign_drf/out/report_corr_sign_calibration.md`. Peak of the negative fraction (`06k` V1–V1/PM–PM, `07h` V1–PM):
   V1–V1 at ΔRF ≈ 22–30° in SP and GR but shallow (+0.2–0.4 pp), not significant vs both near and far (LOO test);
   PM–PM underpowered; V1–PM only a non-significant bump in SP without FA removal. Done (December 2026): 01b stores the
   calibrated test for every correlation (`<corr>_logp`) and `filtersign` / `method='frac'` in 06d–08c use it
   (α = `params['corr_thr']`); the posf/negf maps of 06d–08c need a rerun. 06i/06j/06k were replaced by `06w`
   (December 2026): k = 1, v2 shuffle-significant RFs, V1–V1 and PM–PM (V1–PM in 07h, same layout), fraction positive (exponential fit) and negative (bump,
   LOO test) vs |ΔRF| in the 05b layout, and the |ΔRF| profiles within anatomical distance bands.
9. Generalization to a third area: V1–AL vs V1–PM in the same sessions `[07l]` (done December 2026; datasets
   `dataset_{GR,GN,SP}_deconv_3_V1PMAL`, sessions with ≥ 20 AL neurons). **V1–AL correlations are also
   retinotopically matched**, with a matched − distant effect of about the same size as V1–PM. With RF r² > 0.1
   (5 sessions per stimulus set; mean ± SEM across sessions, ×10⁻³): SP k = 1 V1–AL 2.3 ± 0.4 (p = 0.006) vs V1–PM
   1.4 ± 0.8; gratings (GR + GN) k = 1 V1–AL 2.0 ± 0.9 (p = 0.09) vs V1–PM 2.5 ± 0.4 (p = 0.003). V1–AL does not differ
   from V1–PM except for gratings at k = 0 (V1–AL weaker, p = 0.04). The V1–AL decay constant comes out shorter
   (~5–8° vs 8–17°), but the bootstrap CIs overlap widely. Caveats: in these sessions r² > 0.1 keeps nearly all
   neurons; with v2 shuffle-significant RFs only 0–57 AL neurons per session pass (0 in 2 of 3 GR sessions), too few
   for a test (`out/` vs `out/r2/`). Iso vs ortho: 2–3 sessions, no test.
10. *Supplementary:* behavioral state `[12a within area, 12b V1–PM]` (done December 2026). **Running does not
   drastically change the ΔRF patterns, within or across areas.** Correlations from stationary (< 0.5 cm/s) vs running
   (> 2 cm/s) trials (gratings, GR + GN, 16/20 sessions) or 0.5 s bins (SP, 9/18 sessions), sample counts matched
   between states (per stimulus condition; SP in whole epochs, transition bins dropped; sessions with ≥ 100 matched
   trials / bins per state), raw and k = 1. The decay constant does not differ between states in any area pair
   (gratings V1–V1 raw τ ≈ 14–15° in both, k = 1 ≈ 10–11°; PM–PM ≈ 7–9°; V1–PM ≈ 6–12°; per session and on the mean
   curve with a paired session bootstrap, all p > 0.3 except PM–PM gratings raw mean curve 7.6 vs 6.1°, p = 0.04), and
   the curves relative to the distant-RF level overlap. Running mainly shifts the level: at k = 1 correlations are
   higher when running at all ΔRF (gratings V1–V1, PM–PM, V1–PM all p < 0.001; mostly n.s. in SP's 9 sessions), a
   roughly flat offset in PM and V1–PM. Only in V1 does the matched − distant amplitude also grow (gratings raw 3.8 → 6.0
   ×10⁻³, p = 0.002; k = 1 2.9 → 4.0 ×10⁻³, p = 0.0004). Raw PM–PM gratings correlations are lower when running at
   distant RFs (23 → 19 ×10⁻³, p = 0.03), presumably a weaker shared mode. Not yet split by state: the tuning-dependent
   geometry (rotated maps, CSI; check in section 7).

**Checks.**
- [ ] V1–AL: does the matched − distant effect hold with a stricter RF filter (r² > 0.2–0.3 plus outlier removal)?
- [ ] Put N pairs (and N sessions) in every plot.
- [ ] Shuffle control: what does a map look like after shuffling correlations across pairs (null model 0.4.4)?
- [ ] Sessions differ in overall correlation level and in their ΔRF coverage, which creates hotspots in pooled
      maps where single sessions dominate. Compute maps per session and average (weighted by pair counts),
      normalize per session (subtract the session mean correlation or z-score), and/or model correlation ~ ΔRF
      with session as random effect.
- [ ] What does the error bar on the ΔRF projections entail and why is it so much smaller than in earlier
      plots? Recompute everything with sessions as the unit (SEM across sessions).

---

## 6. Tuning-dependent RF geometry within area `[06_within_area_dRF]` (MS Fig 2)

**Motivation.** Test whether correlated variability follows the collinear (co-oriented, co-axial) association
field predicted by horizontal connectivity, in spontaneous activity and under grating stimulation. Current
results: within-area correlations are increased for matched RFs independent of tuning (RAI > 0 for all Δori);
iso-tuned collinear surround interactions in SP; perpendicular surround enhancement in PM (SP) and in both
areas during gratings.

**Analyses.**
1. Validate the full chain (Bonsai orientation → `ori_remapping` → Δori → rotation of ΔRF → matplotlib
   display) `[06c]`: build synthetic pairs with a known collinear (and, separately, perpendicular) correlation
   structure, pass them through the exact analysis code and check the map and CSI recover it. This replaces the
   "90% sure" status of the collinear/perpendicular assignment.
2. Rotated 2D ΔRF maps per Δori (0, 22.5, 45, 67.5, 90) for V1-V1 and PM-PM, SP `[06d]` and GR `[06e]`;
   RAI and CSI per Δori, for mean, positive and negative correlations; per session, mean ± SEM.
3. Separate co-orientation from co-axiality: CSI for iso-tuned pairs vs ortho-tuned pairs, and the collinear
   profile for Δori = 0 vs a shuffled-orientation null.
4. Direction: with direction tuning, distinguish "ahead" vs "behind" sectors (Marques 2018: DS feedback biased
   to the preferred direction).
5. GN `[06f]`: does the spatial extent of correlations along the perpendicular axis depend on the neurons'
   speed tuning, or on the stimulus speed (compute correlations per speed condition)?
6. `07g_GR_centerinh_dOri`: center inhibition as a function of Δori (per projection pair, V1-PM).

**Result: the GR iso-tuned perpendicular enhancement is a composition confound (December 2026, `06o`-`06q`).**
Full report with figures: `2_pipeline/06q_ana_shared_mode_anisotropy/out/report_shared_mode_anisotropy.md`.
- The stripe along the motion axis in GR V1 iso-tuned maps at k = 0 (06e) disappears with any removal of the shared
  fluctuation (k1 per direction or pooled, population-mean regression, k3; 06o). It is not spatial structure: the
  per-session RF sampling is elongated in azimuth, rotation maps it onto the motion axis only for vertical-bar
  preferences, and vertical-bar (horizontal-motion) iso pairs are more correlated at k = 0 (surround 0.073 vs 0.046
  for horizontal bars, p = 0.004). A composition-only model reproduces the full effect; the stratified harmonic fit
  (anisotropy within preferred orientations) is −0.0007 ± 0.0022 (k0) and +0.0006 ± 0.0005 (k1), n.s. Same in the
  stimulus frame (ΔRF rotated by the stimulus direction): +0.0117 for driven pairs, composition +0.0144, residual
  −0.0027 n.s. The level difference: the shared fluctuation of the stimulus-driven population is 1.5x larger during
  horizontal than vertical motion, not explained by running or measured eye movements (ratio 1.43 after regressing
  both out); k = 1 equalizes it. Also explains the 06l GN speed trend at k1 (composition +0.0039 -> -0.0018 over
  periods 6 -> 30 deg) and the tuned vs untuned density difference in 06h.
- What survives within orientations: only GN V1 iso k1, +0.0017 ± 0.0005 (p = 0.01, 7 sessions). SP: no anisotropy
  (V1 iso stratified +0.0014 n.s.). GR across areas V1-PM iso: naive +0.0039, stratified −0.0003.
- Consequences: 2D maps and sector CSI from `bin_corr_deltarf_ses` mix preferred orientations with different
  angular sampling and must not be used to claim anisotropy; use the stratified harmonic fit (or per-orientation
  maps with equal angular sampling). Correlation-level differences between groups (Δori, labels, layers) interact
  with sampling the same way, so the labeled offset model (08d-08f) needs the source orientation as a stratum too.

**Checks.**
- [ ] Inconsistency: the heatmap of negative correlations shows perpendicular structure but the CSI for
      negative correlations is high (collinear). Check the sign conventions, which sectors enter the CSI and
      whether the CSI and the heatmap use the same pairs.
- [ ] For orientation (non-directional) maps, the upper and lower halves (and left and right) are equivalent by
      design: symmetrize the maps by flipping, which also doubles the counts per bin.
- [ ] Minimum pair count per bin; smoothing (`params['gaussian_sigma']`) for display only, never before
      computing indices.
- [ ] First make the maps without Δori splitting (section 5), then add Δori.

---

## 7. Across-area, laminar and projection-specific geometry `[07_across_areas, 08_labeled, 09_multivariate]` (MS Figs 4, 5)

**Motivation.** Interareal interactions may follow different rules than within-area ones: feedforward
retinotopically matched, feedback more diffuse and perpendicular, L5 feedback reaching further than L2/3
feedback. Current results (to be confirmed): V1–PM maps are close to mirror images for V1-PM vs PM-V1;
retinotopically precise interactions plus perpendicular surround interactions across areas; V1 labeled (FF)
neurons have higher correlations with co-tuned matched-RF PM neurons; ortho-tuned PM L2/3 feedback neurons have
lower correlations with matched-RF V1 neurons (and more negative correlations); PM L5 feedback neurons show
increased surround correlations with co-tuned neurons. The two feedback effects have opposite RAI.

**Analyses.**
1. V1-PM and PM-V1 rotated maps per Δori, SP and GR; RAI and CSI (`07b` SP, `07c` GR, `07d` GN).
2. Six populations: V1L2/3 PM-projecting / ND, PML2/3 V1-projecting / ND, PML5 V1-projecting / ND. Maps, radial
   profiles, RAI and CSI for unl-unl, unl-lab, lab-unl, lab-lab, per layer pair (`07d` GR, `07e` GN, `07f` SP).
3. Compare the feedback profiles with the inverse Mexican hat of Fisek 2023 (center suppression, surround
   excitation) separately for L2/3 and L5 feedback.
4. Directionality: correlations are undirected. Use (a) labeling (V1→PM vs PM→V1 neurons) and (b) lagged
   correlations (t + 1 frame at 5.35 Hz) to separate feedforward- from feedback-driven components.
5. Is a mean effect driven by collective small changes or by a subset of sign-changing pairs? Inspect the
   distributions, not only means.
6. Tuning properties of neurons with strongly positive vs strongly negative interareal correlations.
7. Multivariate: RRR between matched vs mismatched RF populations across areas (R2 and rank of the
   communication) `[08a]`; CCA weight maps as a function of ΔRF `[08c]`.
8. Which dimensions of the cross-area covariance carry the collinear structure `[08b]`: collinear contrast of
   each SVD mode of the V1-PM covariance, removal of the dominant shared modes (Rosenbaum 2016: center-surround
   structure only after removing the dominant mode), and the subspace most aligned with a collinear geometry
   template, cross-validated and against shuffled-orientation nulls. Tells whether the geometry is part of the
   global shared fluctuations, a low-dimensional geometry-specific subspace, or spread over many dimensions.

**Checks.**
- [ ] Lab-lab pairs (and unl-lab for L5) have very few pairs per bin: set count thresholds, bootstrap CIs
      across sessions, and consider a regression model (correlation ~ rotated ΔRF components × Δori × projection
      class, session as random effect) instead of binned maps.
- [x] Are the V1-PM and PM-V1 maps expected to be exact mirrors? With the same pairs in both (tuning/DSI filter
      on both neurons): at Δdir 0° PM-V1 is the exact point reflection of V1-PM, at 180° identical, at 90° the CSI
      nearly opposite; at other Δdir they are independent (whose orientation/direction the correlations follow).
      See `2_pipeline/07e_GR_direction_across/out/notes_direction_null.md` (December 2026).
- [ ] Ring-permutation null for the 2D maps and indices (permute correlations within source neuron and |ΔRF|
      ring), z-scored per session; then test ahead − behind and V1-PM − PM-V1 per Δdir range. Plan in
      `2_pipeline/07e_GR_direction_across/out/notes_direction_null.md`.
- [ ] Is the perpendicular surround enhancement specific to the 90° visual-flow stimulus and to locomotion?
      Split by stimulus direction and by running vs still trials.
      (|ΔRF| profiles: state does not change them much, section 5.10; the rotated maps are not split by state yet.)
- [ ] Do the interactions depend on RF size of the V1 or the PM neuron? On running speed?

---

## 8. Natural images `[10_naturalimages]`

**Motivation.** If the feedforward and feedback motifs reflect connectivity, they should generalize beyond
gratings to natural images: iso-tuned matched-RF facilitation from V1L2/3, ortho-tuned matched-RF suppression
from PM L2/3 feedback, perpendicular distal-RF facilitation from L5. Natural images are static: structure tied to
the motion axis in GR (perpendicular enhancement, the V1-PM "behind" asymmetry) should disappear if it is stimulus
driven, and an SP-like collinear structure should appear if it reflects wiring.

**All 14 IM sessions are to be used where the 10 repeats are not needed: see "Next analyses", item 7.**

**Data constraints (checked December 2026).** 5 IM sessions have the repeats (100 images x 10; LPE11495_2024_02_29,
LPE11622_2024_03_27, LPE11998_2024_05_08, LPE12223_2024_06_11, LPE13959_2025_02_24), each 5600 trials (1000 repeat
trials + 4600 single presentations). None has a same-day GR session (no grating tuning for the same ROIs) and only
LPE13959 has sparse-noise RFs: RF position *and* preferred orientation must come from the natural-image RFs.
5 sessions (4-5 mice): a replication / qualitative test, analysed per session with pair-level models (harmonic,
offset model) rather than per-bin 2D maps.

**Analyses (in order).**
0. Existing: response-triggered average RFs `[10c]` (IMrfdata, so far run for two animals only), linear / low-rank
   RF `[10d]`, digital-twin in-silico mapping `[10e, 10f]`, agreement with sparse-noise RFs `[10g]`, example traces
   and tuning of labeled neurons `[10a, 10b]`.
1. RFs for the 5 repeat sessions: regularized linear RF / LNP fitted on the 4600 single trials (whitened or PC-space
   ridge, not the raw STA, which the 1/f image spectrum low-passes and broadens), tested on the held-out repeat means
   (fraction of the explainable variance: the RF quality filter, analogous to the sparse-noise r²). Gabor fit:
   center (az, el), size, orientation, SF, phase, elongation. Validate position against sparse noise in LPE13959
   (10g) and the orientation distribution against GR (cardinal bias); digital-twin in-silico gratings as a second
   orientation estimate. Static RFs give orientation, not direction: ahead/behind (A1) cannot be defined.
2. Noise correlations from the repeats: residuals per image (10 trials), pooled over images (~900 dof; per-pair SD
   ~0.03 vs ~0.02 for GR), with and without FA mode 1 on the pooled residuals; variant with residuals z-scored per
   image (response-dependent variance). In 01a/01b as dataset_IM so load_pairwise and the per-pair test apply.
   Model-based residuals on all 5600 trials (response - held-out RF/twin prediction) give more power but contain
   model error that is shared by similar RFs (confound with feature similarity): secondary only.
3. ΔRF decay with IM RFs within V1, PM and V1-PM (near vs far as 06a/07a): does the retinotopic structure replicate?
4. Orientation frame: rotated maps and harmonic fits (A2: collinear vs perpendicular), iso vs ortho tuned, within
   V1 / PM and V1-PM; prediction: no perpendicular (motion-axis) enhancement; collinear if wiring.
5. Feature similarity: overlap of the linear RF filters (cosine similarity = spatial overlap x feature match),
   decomposed into envelope overlap (position, size) and carrier similarity (orientation, SF, phase) vs noise
   correlation, at matched ΔRF and controlling for signal correlation (split-half image means). Within vs across
   areas; PM RFs are larger and less linear (fit quality as a covariate). Phase (ON/OFF) similarity at matched
   position is a test of shared feedforward input.
6. Exploratory: stimulus-conditioned noise correlations per image (both neurons driven vs not: recruitment), and
   images with an edge extending through both RFs along the source's orientation (edge co-occurrence statistics) vs
   not; labeled FF / FB neurons with the offset model (08d), expected to be underpowered with 5 sessions.

**Result (10h/10i, December 2026; 5 sessions, cross-fitted pair measures, per session then mean ± SEM).**
- Full report with figures: `2_pipeline/10i_ana_IM_noisecorr/out/report_IM_noisecorr.md`. Inclusion now also requires
  explainable variance > 0.1 (q is meaningless when the ceiling is ~0; removed 12% of PM, 1% of V1 neurons).
- RFs: 17-54% of neurons included (V1 > PM). Position vs sparse noise (LPE13959): az r = 0.76, el r = 0.60.
- ΔRF decay replicates within areas: near - far V1-V1 +0.0050 ± 0.0012 (k1 +0.0042 ± 0.0003), PM-PM +0.0053 / +0.0040;
  V1-PM +0.0023 ± 0.0008 (p = 0.05), k1 +0.0007 ± 0.0003 (p = 0.08): not significant.
- At matched |ΔRF| (k1, per SD): cross-fitted filter cosine V1 +0.007, PM +0.006, V1-PM +0.004 (all p < 0.01); signal
  correlation V1 +0.009, PM +0.008, V1-PM ~0; envelope overlap small, positive. Same-trial filters inflate the cosine
  effect 1.6-3.4x. Iso vs ortho adds little (V1-PM k1 +0.0010, p = 0.02; V1, PM n.s.).
- Orientation frame: no significant stratified anisotropy, but underpowered. V1 iso k1 naive +0.0013 (p = 0.006),
  stratified +0.0016 ± 0.0009 (p = 0.15): same size, less precise, so unresolved rather than shown to be a confound.

---

## 9. Manuscript

Figure scripts in `1_scripts/99_figures/` (`fig_1`–`fig_5`, `fig_s1`–`fig_s5`) compose the panel PDFs; the
panel lists there are placeholders until the panels are final.
- **Fig 1** Simultaneous imaging of V1 and PM with labeled FF/FB neurons, RF mapping, ΔRF framework `[02, 07a]`.
- **Fig 2** Tuning-independent structure: correlations decay with ΔRF, carried by behavior-unrelated activity,
  increased between labeled neurons (sections 4–5) `[05]`. Lead with the spontaneous V1–PM ΔRF dependence (see "Next
  analyses").
- **Fig 3** Tuning-dependent geometry within area: rotated maps, RAI, CSI per Δori, SP and GR (section 6) `[07b–d]`.
- **Fig 4** Across-area geometry V1-PM, with the three key checks: per animal, per orientation, running vs
  stationary (section 7 and Key checks) `[07c]`.
- **Fig 5** Laminar and projection-specific interareal motifs, multivariate view, summary of motifs
  (section 7) `[07c, 07]`.
- **Fig S1** RF mapping in V1 and PM (section 1) `[02]`. **Fig S2** noise-correlation controls (section 2)
  `[03]`. **Fig S3** validation of the rotated maps and nulls `[07a]`. **Fig S4** GN center ori × speed
  `[07e]`. **Fig S5** natural images (section 8) `[08]`.
- **Summary figure** of motifs: spontaneous (V1, PM within; PM L2/3 and L5 feedback) and visual processing
  (within L2/3, V1 L2/3 feedforward, PM L2/3 feedback, PM L5 feedback).
- Introduction: like-to-like and Mexican-hat local rules → collinear horizontal connections and contour
  integration → interareal rules (Marques, Dias, Fisek) → the two research questions → simultaneous imaging of
  reciprocally projecting populations.
- Discussion points: feedforward sweep extracts matched features; L2/3 feedback amplifies matching inference and
  suppresses orthogonal features; L5 feedback targets distal RFs (spatiotemporal surround predictions for
  moving objects? figure/border-ownership signals?).
