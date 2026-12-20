# 07e direction geometry: findings so far and the shuffle null for the next step

Status 18 December 2026. Script: `1_scripts/06_across_areas/07e_GR_direction_across.py` (GR, 12 sessions, deconv
noise correlations, tuning_var > 0.025 and DSI > 0.2 on both neurons for the Δdir split, on the source only for the
all-pairs map). Map convention: ΔRF = target − source, rotated by the source's preferred direction; x = collinear
(+x = right of the motion direction), y = motion axis, **+y = target ahead of the source** (verified with planted
pairs, see CLAUDE.md). Angular bins: 0/180° collinear, 90° ahead, 270° behind.

## 1. What 07e shows

- **Ahead vs behind:** no effect. All pairs: V1-PM center −0.0005 (p = 0.59), surround +0.0001 (p = 0.93); PM-V1
  center −0.0019 (p = 0.46), surround −0.0007 (p = 0.68). Per Δdir (0–180 in 22.5° steps), no point differs from 0.
  Surround halves per session (20–50° ring): right − left and ahead − behind all p > 0.06.
- **Surround CSI per Δdir** (collinear − perpendicular): negative for co-oriented pairs, i.e. for both the same
  (Δdir 0–45°) and the opposite direction (157.5–180°), about 0 at 90°. So the perpendicular-surround effect of
  co-tuned pairs in 07c is an orientation effect, not a direction effect. The axis-independent sum (V1-PM + PM-V1
  CSI) is −0.012 at 0° (p = 0.058), −0.018 at 22.5° (p = 0.046), −0.008 at 45° (p < 0.001), −0.013 at 157.5°
  (p = 0.007) and −0.012 at 180° (p = 0.059).
- **The 2D maps look strongly structured** (left/right asymmetries), but the colour range is the 2–98th percentile
  per panel, the brightest bins sit at the sparse edges, and the per-session half-map tests are not significant.
  Do not interpret them without the null below.

## 2. V1-PM vs PM-V1: what is an identity and what is information

With the DSI/tuning filter on both neurons, V1-PM and PM-V1 contain the same pairs; each pair's ΔRF is negated
and rotated by the other neuron's preferred direction. Checked numerically on the 07e maps:

| Δdir | relation between the maps | consequence |
|---|---|---|
| 0° | PM-V1 = point reflection of V1-PM (r = 1.000) | CSI equal; ahead − behind and right − left flip sign |
| 180° | identical (r = 1.000) | everything equal |
| 90° | one neuron's bar axis is the other's motion axis | CSI nearly opposite (−0.0011 vs +0.0008, sum p = 0.35) |
| other | different axes: not determined by each other | **independent information** |

So at intermediate Δdir the V1-PM and PM-V1 measures answer a real question: do correlations follow the
**V1 neuron's** or the **PM neuron's** orientation and direction? Two candidate signals, both not yet significant:
- CSI, V1-PM − PM-V1 at Δdir 67.5 / 90 / 112.5: −0.0034 / −0.0019 / −0.0038 (p = 0.016 at 67.5°, uncorrected,
  1 of 9 tests): correlations of near-orthogonal pairs elongated along the PM neuron's orientation axis rather
  than the V1 neuron's.
- Ahead − behind (surround): V1-PM slightly positive (~ +0.0004) at 22.5–112.5°, PM-V1 negative (−0.0010 at 22.5
  and 45°, p = 0.086 and 0.063).
Next: test these pooled over a Δdir range (e.g. 67.5–112.5° for the axis question, 22.5–67.5° for ahead − behind)
instead of 9 separate points, and against the null below.

## 3. The shuffle null (to implement)

The suspected artifact is not a property of correlations but of which pairs fill which bin: a bin's mean is an
average over a particular set of pairs, set by RF coverage and the systematic V1–PM RF offset, the distribution of
preferred directions and the filters. Neurons differ a lot in overall correlation level (04b), so a few highly
correlated sources whose targets mostly lie on one side make that side bright even if correlation depends only on
distance. The null must keep bin occupancy, each neuron's correlation level and the distance decay, and break only
the angle.

| shuffle | keeps | breaks | verdict |
|---|---|---|---|
| permute the whole correlation matrix (`shufflefield='corrdata'`) | bin occupancy | distance decay, neuron levels | too weak: any distance or neuron effect looks significant |
| shuffle RF positions within area (`'RF'`) | coverage distribution | RF–correlation link, radial decay | too weak, same reason |
| shuffle preferred direction across neurons within area | RFs, correlations, direction distribution | direction–position link; reassigns Δdir | keeps the global offset but also breaks real retinotopic direction biases (optic-flow-like), and the Δdir bins change content |
| random 180° flip of each source's direction, Δdir labels kept | orientation structure, Δdir labels | only the sign along the motion axis | targeted test of ahead/behind and left/right, but also removes the coverage artifact, which would then look significant |
| **permute correlations within each source neuron and within each \|ΔRF\| ring** (among targets passing the filters) | bin occupancy and coverage, radial decay, the source's correlation level, Δdir/Δori labels | only the angle at which a given correlation sits | **recommended** |

Refinement: within-source permutation keeps the source's level but mixes the targets' levels (in V1-PM vs PM-V1
every neuron is a source in one map and a target in the other). Remove an additive row and column effect per
ring first (correlation − source mean − target mean + grand mean), then permute the residuals.

Normalisation per session: z = (observed − null mean) / null SD per bin, over ~100 permutations; average z-maps
over sessions and show them on a fixed symmetric scale (e.g. ±3), which also replaces the per-panel percentile
scaling. For the indices (ahead − behind, right − left, CSI, V1-PM − PM-V1): observed − null mean per session, then
t-test across sessions (or the fraction of sessions with the observed value outside the null).

Implementation: a `shufflefield='ring'` option in `bin_corr_deltarf_ses` (ring width = `binresolution`), so the same
null also serves the CSI in 06d–07f. One pass over 12 sessions with all 9 Δdir takes ~30 s, so 100 permutations is
about an hour: a run script that stores the null maps (`06f_run_direction_null`) and an analysis script that reads
them (`06g_ana_direction_null`). The sign-flip null stays useful as a second, cheaper check: if something survives
the ring null, it tells whether the asymmetry is specific to direction (ahead vs behind) or already present along
the orientation axis.
