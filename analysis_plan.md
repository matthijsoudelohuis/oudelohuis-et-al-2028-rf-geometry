# RF geometry: Analysis Plan

Working title: *Functional organization of correlated variability in hierarchical visual cortex*.

Each analysis has a **Motivation** (why it is in the paper), **Analyses** (what to implement and run) and
**Checks** (open issues, controls, things that must be true before a result is trusted). Sections map to the
script steps in `1_scripts/` (step numbers in brackets). Check the existing code base first and reuse or extend
what is already there (`corr_lib.bin_corr_deltarf_ses`, `collinear_selectivity_index`,
`plot_2D_mean_corr_dori`, `pair_lib.compute_pairwise_delta_rf`, `rf_lib.smooth_rf`, ...) rather than
rewriting it. Sources: lab meeting 10-10-2025 (slides and comments), manuscript draft `MS_RF_Geometry_MOL_v1`.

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
- RAI = (center − surround)/(center + surround), center = ΔRF < `params['centerthr']` (20°).
- CSI = (collinear − perpendicular)/(collinear + perpendicular), surround only (four 90° sectors).
- Correlation types: `noise_corr` (GR/GN: trial residuals after removing stimulus means, averaged over
  stimuli), spontaneous correlation (SP: high-pass filtered traces), each also split into positive and
  negative pairs.

### 0.4 Shared infrastructure to build once
1. **Datasets** `[01a]` — done: GR, GN, SP datasets with shared selection (see CLAUDE.md). Re-run when
   `params` changes.
2. **Pairwise table per session** `[new: 05 or 06 run script]` — one long-format table (or compact arrays) per
   session with, for every pair: area pair, layer pair, projection pair, correlation (noise/spont, pos/neg),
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
   agreement with RFs estimated from natural images `[02d, 02g]`.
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

## 2. Data quality and confounds `[03_controls]`

**Motivation.** Correlations from calcium imaging are sensitive to slow drift, neuropil, labeling-related
differences in trace properties and imaging timing. These must be excluded as explanations for ΔRF- and
label-dependent effects.

**Analyses.**
1. dF/F vs deconvolved: do the main ΔRF curves and maps hold for both `[03a]`? Choose one for the paper
   (`params['calciumversion']`, currently dF) and show the other in a supplement.
2. High-pass filtering of traces (0.01 Hz) and its effect on spontaneous correlations `[03b, 03c]`.
3. Labeled vs unlabeled neurons: skew, noise level, event rate, mean F; are higher correlations of labeled
   cells explained by these? Match pairs on these properties `[03d]`.
4. Stability of correlations across session halves `[03e]`; correlations vs cell properties `[03f, 03g]`.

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

## 3. Single-neuron tuning `[04_tuning]`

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

## 4. Shared gain makes correlations tuning dependent, independent of ΔRF `[05_deltaRF_correlations]`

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

## 5. Retinotopic structure of correlations, independent of tuning `[05_deltaRF_correlations]` (MS Figs 1, 3)

**Motivation.** First establish the spatial structure without conditioning on Δori: how correlations depend on
ΔRF within and across areas and layers, and whether there is center–surround (Mexican hat) structure.

**Analyses.**
1. Correlation vs |ΔRF| for V1-V1, PM-PM, V1-PM; exponential fits (amplitude, decay, offset) with bootstrapped
   95% CIs (N = 500). Fits and error bars per session, mean ± SEM across sessions `[05a]`.
2. Extend the ΔRF bins, especially for PM (larger RFs, larger ΔRF range): bins up to the PM ΔRF range, and a
   version with ΔRF normalized by RF size.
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

**Checks.**
- [ ] Put N pairs (and N sessions) in every plot.
- [ ] Shuffle control: what does a map look like after shuffling correlations across pairs (null model 0.4.4)?
- [ ] Sessions differ in overall correlation level and in their ΔRF coverage, which creates hotspots in pooled
      maps where single sessions dominate. Compute maps per session and average (weighted by pair counts),
      normalize per session (subtract the session mean correlation or z-score), and/or model correlation ~ ΔRF
      with session as random effect.
- [ ] What does the error bar on the ΔRF projections entail and why is it so much smaller than in earlier
      plots? Recompute everything with sessions as the unit (SEM across sessions).

---

## 6. Tuning-dependent RF geometry within area `[06_rf_geometry]` (MS Fig 2)

**Motivation.** Test whether correlated variability follows the collinear (co-oriented, co-axial) association
field predicted by horizontal connectivity, in spontaneous activity and under grating stimulation. Current
results: within-area correlations are increased for matched RFs independent of tuning (RAI > 0 for all Δori);
iso-tuned collinear surround interactions in SP; perpendicular surround enhancement in PM (SP) and in both
areas during gratings.

**Analyses.**
1. Validate the full chain (Bonsai orientation → `ori_remapping` → Δori → rotation of ΔRF → matplotlib
   display) `[06a]`: build synthetic pairs with a known collinear (and, separately, perpendicular) correlation
   structure, pass them through the exact analysis code and check the map and CSI recover it. This replaces the
   "90% sure" status of the collinear/perpendicular assignment.
2. Rotated 2D ΔRF maps per Δori (0, 22.5, 45, 67.5, 90) for V1-V1 and PM-PM, SP `[06b]` and GR `[06c]`;
   RAI and CSI per Δori, for mean, positive and negative correlations; per session, mean ± SEM.
3. Separate co-orientation from co-axiality: CSI for iso-tuned pairs vs ortho-tuned pairs, and the collinear
   profile for Δori = 0 vs a shuffled-orientation null.
4. Direction: with direction tuning, distinguish "ahead" vs "behind" sectors (Marques 2018: DS feedback biased
   to the preferred direction).
5. GN `[06e]`: does the spatial extent of correlations along the perpendicular axis depend on the neurons'
   speed tuning, or on the stimulus speed (compute correlations per speed condition)?
6. `06d_GR_centerinh_dOri`: center inhibition as a function of Δori.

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

## 7. Across-area, laminar and projection-specific geometry `[06_rf_geometry, 07_laminar_projection]` (MS Fig 4)

**Motivation.** Interareal interactions may follow different rules than within-area ones: feedforward
retinotopically matched, feedback more diffuse and perpendicular, L5 feedback reaching further than L2/3
feedback. Current results (to be confirmed): V1–PM maps are close to mirror images for V1-PM vs PM-V1;
retinotopically precise interactions plus perpendicular surround interactions across areas; V1 labeled (FF)
neurons have higher correlations with co-tuned matched-RF PM neurons; ortho-tuned PM L2/3 feedback neurons have
lower correlations with matched-RF V1 neurons (and more negative correlations); PM L5 feedback neurons show
increased surround correlations with co-tuned neurons. The two feedback effects have opposite RAI.

**Analyses.**
1. V1-PM and PM-V1 rotated maps per Δori, SP and GR; RAI and CSI (split the across-area parts out of `06b`/`06c`
   into a dedicated script).
2. Six populations: V1L2/3 PM-projecting / ND, PML2/3 V1-projecting / ND, PML5 V1-projecting / ND. Maps, radial
   profiles, RAI and CSI for unl-unl, unl-lab, lab-unl, lab-lab, per layer pair `[07]`.
3. Compare the feedback profiles with the inverse Mexican hat of Fisek 2023 (center suppression, surround
   excitation) separately for L2/3 and L5 feedback.
4. Directionality: correlations are undirected. Use (a) labeling (V1→PM vs PM→V1 neurons) and (b) lagged
   correlations (t + 1 frame at 5.35 Hz) to separate feedforward- from feedback-driven components.
5. Is a mean effect driven by collective small changes or by a subset of sign-changing pairs? Inspect the
   distributions, not only means.
6. Tuning properties of neurons with strongly positive vs strongly negative interareal correlations.
7. CCA maps of matched vs mismatched RF populations across areas `[07a]`.

**Checks.**
- [ ] Lab-lab pairs (and unl-lab for L5) have very few pairs per bin: set count thresholds, bootstrap CIs
      across sessions, and consider a regression model (correlation ~ rotated ΔRF components × Δori × projection
      class, session as random effect) instead of binned maps.
- [ ] Are the V1-PM and PM-V1 maps expected to be exact mirrors? Derive what the mirror relation should be
      given the rotation by the source neuron's orientation, and test the deviation.
- [ ] Is the perpendicular surround enhancement specific to the 90° visual-flow stimulus and to locomotion?
      Split by stimulus direction and by running vs still trials.
- [ ] Do the interactions depend on RF size of the V1 or the PM neuron? On running speed?

---

## 8. Natural images `[08_naturalimages]`

**Motivation.** If the feedforward and feedback motifs reflect connectivity, they should generalize beyond
gratings to natural images: iso-tuned matched-RF facilitation from V1L2/3, ortho-tuned matched-RF suppression
from PM L2/3 feedback, perpendicular distal-RF facilitation from L5.

**Analyses.**
1. Noise correlations in the IM sessions with repeated images (100 images × 10 repeats) as a function of ΔRF
   and Δori (orientation tuning from GR in the same session).
2. Check that matched-RF suppression by PM L2/3 feedback neurons holds.

---

## 9. Manuscript

- **Fig 1** Pairwise correlations within and across areas depend on retinotopic distance (sections 4–5).
- **Fig 2** Tuning-dependent geometry within area (section 6).
- **Fig 3** Within- and across-area noise correlations are retinotopic and increased between labeled cells
  (current draft panels a–h).
- **Fig 4** Laminar and projection-specific interareal geometry (section 7).
- **Supp** RF mapping in V1 and PM (section 1); controls (section 2); tuning (section 3).
- **Summary figure** of motifs: spontaneous (V1, PM within; PM L2/3 and L5 feedback) and visual processing
  (within L2/3, V1 L2/3 feedforward, PM L2/3 feedback, PM L5 feedback).
- Introduction: like-to-like and Mexican-hat local rules → collinear horizontal connections and contour
  integration → interareal rules (Marques, Dias, Fisek) → the two research questions → simultaneous imaging of
  reciprocally projecting populations.
- Discussion points: feedforward sweep extracts matched features; L2/3 feedback amplifies matching inference and
  suppresses orthogonal features; L5 feedback targets distal RFs (spatiotemporal surround predictions for
  moving objects? figure/border-ownership signals?).
