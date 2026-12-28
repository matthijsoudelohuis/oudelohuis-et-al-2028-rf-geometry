# Draft: systematic narrative for the correlation / RF-geometry results

Draft of 2026-12-17, written after re-reading the lab-meeting deck
*2025-10-10 Lab Meeting Petreanu – Correlations RF geometry* (67 slides). To be reviewed and merged into
`analysis_plan.md`. Slide numbers refer to that deck. Script numbers refer to the layout after commit 484aa0d.

## 1. Framing: nested components of a pair's correlation

The aim is to keep the narrative coherent by treating each pair's correlation as a sum of nested components.
Each step tests one component after the components established earlier have been removed. Steps 1–3 then serve
as the nulls for step 4, and steps 4–5 as the nulls for step 6. Without this, every map mixes ΔRF, Δori, shared
gain and how the pairs happen to be sampled.

For a pair i→j (source i, target j):

```
corr_ij = baseline
        + gain(Δori, tuning strength)        state-driven, independent of RF      (step 2)
        + radial(ΔRF | Δori)                 retinotopic decay, RAI               (steps 1, 3)
        + angular(θ_rel | ΔRF, Δori)         anisotropy relative to pref ori, CSI (step 4)
        + direction(θ_rel_dir | DS)          ahead vs behind                      (step 4d)
```

θ_rel is the ΔRF angle measured relative to the source neuron's preferred orientation.

### Proposed backbone: per-session pair-level regression

Fit one regression per session, for example:

```
corr ~ distance spline + ΔRF spline + Δori class + ΔRF × Δori
       + cos 2θ_rel × Δori class
       (+ cos θ_rel_dir for direction-selective pairs)
```

Then test each coefficient across sessions (mean ± SEM, t-test over sessions). The 2D ΔRF maps stay as
illustration only.

Advantages over binned maps plus CSI/RAI:
- It conditions on the uneven sampling of ΔRF space, instead of letting it shape the picture.
- Each effect comes out as one number per session, which fits the across-session statistics rule.
- A collinear β per Δori class replaces dozens of CSI panels with asterisks.

### Nulls and controls used throughout
- **Shuffled preferred orientation:** rotate ΔRF by shuffled preferred orientations, keeping RF positions and Δori.
  Gives the expected map under no tuning-related geometry. Show maps as data minus this null.
- **Point symmetry:** with orientation only (0–180°), a rotated map must satisfy value(x, y) = value(−x, −y).
  Deviations indicate direction leaking into the rotation or a sampling artefact.
- **Rotation by stimulus orientation** (gratings, per condition): separates "aligned with the neuron's
  preference" from "aligned with the grating on the screen".

## 2. Issues in the current slides to fix first

1. **Upper/lower asymmetry in the V1-PM maps (slide 32, 0°).** Such maps should be point-symmetric. Slide 16
   shows V1-PM ΔAz offset by about −30°, so V1-PM pairs sample one side of ΔRF space. A point-symmetry check and
   the shuffled-orientation null should be part of validation (`06c`) before any across-area geometry claim.
2. **Spontaneous-activity results disagree between slides.** The conclusions slide (62) says "iso-tuned
   collinear surround in spontaneous". Slide 30 says V1 collinear is not significant and PM is perpendicular;
   gratings give perpendicular in both areas (slide 50). Step W4 has to settle this with one fixed metric.
3. **Δori range is inconsistent.** Slides 60–61 use Δori 0–180°, the others 0–90°. Use Δori 0–90° for
   orientation geometry, and Δdir 0–180° only for direction analyses.
4. **Slide 34 is mislabelled.** Its y-axis says "Angular CSI", but the values equal the RAI on slide 27. The
   V1-PM and PM-V1 RAI panels are identical, as expected for an undirected radial measure, so only one is needed.
5. **Mean levels per label pair (slide 59).** unl-lab is about 0.07 vs 0.04 for unl-unl, which may reflect cell
   properties rather than projection identity. `04b` found mean response, ROI size (npix) and noise level to be
   strong predictors of a neuron's mean correlation. Labeled vs unlabeled comparisons need property-matched
   controls.
6. **RF size depends on sparse-noise block size.** Sessions with 9° blocks (from May 2024) have about 1.5× larger
   fitted RFs than sessions with 5° blocks. Any RF-size or RF-overlap analysis needs block size as a covariate.

## 3. Proposed steps

### Step 0. Foundations: what the null maps look like (02, 03)
- **Q0a.** How are ΔRF vectors distributed per area pair (2D, also rotated by preferred orientation)? How
  anisotropic is cortical magnification (azimuth vs elevation)?
- **Q0b.** How are preferred orientations distributed? Cardinal and 90° (visual-flow) over-representation in PM
  means that "collinear" partly means "along azimuth".
- **Output:** the shuffled-orientation null map per area pair, used by all later geometry steps.
- Scripts: `02a`–`02c`, `03a`; null map in `06c`.

### Within area (05)

Order follows the original points 1–4, with spontaneous activity tested before gratings for the geometry.

| Step | Question | Test | Data | Script |
|---|---|---|---|---|
| W1 | Are correlations organized in visual space beyond cortical distance? | ΔRF effect within anatomical-distance bins (2D distance × ΔRF, or the regression). PM's scatter of ΔRF at fixed distance gives leverage. | GR+GN noise corr, SP trace corr | `05a`, `06a` |
| W2 | Is the Δori dependence shared multiplicative gain (cortical state)? | Δori curve before vs after removing the first FA mode / a gain model; Δori × ΔRF interaction ≈ 0 (additive) | GR+GN | new, `06b` extended |
| W3 | Like-to-like correlations locally, without a stimulus? | Δori × distance and Δori × ΔRF interaction | SP (tuning from the same-day GR/GN session) | `06f` part 1 |
| W4a | Is the map anisotropic regardless of tuning? | Unrotated ΔAz/ΔEl maps vs the sampling null | SP, then GR+GN | `06c`, `06d`–`06f` |
| W4b | Is there anisotropy relative to preferred orientation (collinear vs perpendicular)? | cos 2θ_rel coefficient (> 0 = collinear), vs the shuffled-orientation null | SP first; GR+GN on gain-removed correlations | `06d`–`06f` |
| W4c | Does the geometry depend on tuning similarity? | β per Δori class (iso / oblique / ortho) | same | same |
| W4d | Ahead vs behind for direction-selective neurons | Rotate by preferred direction, DS neurons only; cos θ_dir term | GR (16 directions) | new |

Control for W4 on gratings: rotation by stimulus orientation, per condition.

### Across areas (06): same scaffold, plus asymmetry

| Step | Question | Test | Script |
|---|---|---|---|
| A1 | Are V1–PM interactions retinotopically matched? | Correlation vs ΔRF and vs **RF overlap** (PM RFs are about 2.5× larger, so overlap may predict better than ΔRF) | `07a`, `07b` |
| A2 | Gain across areas, and whose tuning matters? | Δori effect; 2×2 split by V1 tuned/untuned × PM tuned/untuned | new, 06 |
| A3 | Layer | V1L2/3–PML2/3 vs V1L2/3–PML5 for A1 and A2 | `07a`, `07c` |
| A4 | Geometry | Directed maps: V1-PM (rotated by the V1 neuron) vs PM-V1 (rotated by the PM neuron); same regression as W4. Does across differ from within (perpendicular surround)? | `07b`–`07d` |
| A5 | Center vs surround sign (Fisek inverse Mexican hat) | Radial profile split into positive and negative correlations, per layer | `07a` |

### Projection identity (07): only after 06 is established

- **L1.** Labeled vs unlabeled within the same area and layer, with mean response, ROI size and noise level
  matched (from `04b`).
- **L2. Feedforward:** V1lab–PMunl vs V1unl–PMunl, using the A1/A4 metrics.
- **L3. Feedback:** PMlab (L2/3 and L5)–V1unl vs PMunl–V1unl, using the A1/A4/A5 metrics. Test the literature
  predictions specifically:
  - Marques et al. 2018: feedback is perpendicular.
  - Fisek et al. 2023: L5 feedback has center suppression with surround excitation.
  - Dias et al. 2025: L5 feedback reaches larger ΔRF.
- **L4. Directionality:** lagged correlations (t+1 frame) for FF vs FB pairs.
- **Power:** lab-lab is essentially empty (slides 56–58). Drop it, pool Δori into iso and ortho, and use paired
  within-session comparisons.
- Scripts: `08a`–`07g`.

### Generalization (08, 09)
Multivariate checks (RRR between matched vs mismatched RF populations, CCA weight maps vs ΔRF), then whether the
motifs hold on natural images.
Supplementary, behavioral state (12a, 12b): running does not drastically change the ΔRF patterns within or across
areas. The decay constants are the same in stationary and running trials (gratings) and bins (SP), with sample counts
matched between states; running mainly raises the overall level of the correlations (k = 1), and only in V1 also
the matched − distant amplitude.

## 4. Statistics to fix up front
- One primary measure per step: the mean correlation coefficient. Fractions of positive and negative
  correlations are secondary.
- One primary contrast per hypothesis, decided in advance. This replaces scanning many
  Δori × area pair × measure panels for asterisks.
- Effects per session, then mean ± SEM over sessions; require a minimum number of sessions with enough pairs
  per bin.

## 5. Open decisions
1. **Backbone:** the per-session regression as the primary analysis with maps as illustration, or binned maps
   plus CSI/RAI as now?
2. **Gratings:** run step W4 on gain-removed correlations (first FA mode removed), or on raw correlations with
   the Δori class as a covariate?
3. **Direction (W4d):** in scope for this paper, or deferred?
