# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Analysis code for a systems-neuroscience paper (Oude Lohuis, Machens, Petreanu et al., working title
*"Functional organization of correlated variability in hierarchical visual cortex"*). Mesoscopic two-photon
calcium imaging of mouse V1 and PM (L2/3 and L5), with retrograde labeling of V1→PM (feedforward) and
PM→V1 (feedback) projection neurons. The question: how do pairwise (noise/spontaneous) correlations within and
across areas depend on the **retinotopic geometry** of the pair (ΔRF distance and direction relative to the
preferred orientation: collinear vs perpendicular), on tuning similarity (Δori), and on layer and projection
identity. See `analysis_plan.md` for the motivation, planned analyses and open checks.

The repo is a collection of numbered analysis scripts (`1_scripts/`), all built on top of one importable
library package (`rfgeometry/`). It is a research codebase, not an application: there is no test suite,
linter, or CLI entry point — scripts are run interactively cell-by-cell.

## Setup and environment

- Environment: conda, defined in `env_trimmed.yml` (name `rfgeometry`). Create with
  `conda env create -f env_trimmed.yml`.
- Only the library is installed (editable, `pip install -e .`, already in the yml); `pyproject.toml` includes
  just `rfgeometry*`. Scripts in `1_scripts/` are run, never imported. All intra-repo imports are absolute:
  `from rfgeometry.loaddata.session_info import filter_sessions`, `from rfgeometry.utils.plot_lib import *`.
  Never `os.chdir` into the repo or add to `sys.path`.
- No build, lint, or test commands exist. Do not invent `pytest`/`ruff`/etc. invocations — verify changes by
  running the relevant script or importing the module.
- Scripts use `#%%` cell markers and are meant to be run interactively (VSCode/Spyder Jupyter-style cells),
  not as top-to-bottom CLI scripts. Preserve this style when editing analysis scripts.

## Data access (machine-dependent — read before touching `rfgeometry/loaddata/get_data_folder.py`)

Raw/processed data is **not** in the repo; it lives on machine-specific drives resolved at runtime from
`os.environ['USERDOMAIN']`:

- `get_data_folder()` and `get_local_drive()` hard-code a path per known `USERDOMAIN` (e.g. `HERSENINSTITUUT`
  → `C:/Procdata`, `PCMatthijs` → `E:/Procdata`). A new machine needs a new `elif` branch — expected, not
  something to refactor away.
- `get_rawdata_drive()` / `get_animals_protocol()` map animal IDs to raw-data drives and protocol families.
- Session data on disk: `<DATA_FOLDER>/<protocol>/<animal_id>/<sessiondate>/` with `sessiondata.csv`,
  `trialdata.csv`, `celldata.csv`, `behaviordata.csv`, `videodata.csv`, `dFdata.csv`/`deconvdata.csv`,
  `Ftsdata.csv`, `Fchan2data.csv` (and `IMrfdata.csv` for RFs estimated from natural images, written by
  `10c_run_fit_rf_IM.py` — the only analysis script that writes into the data folder; besides the `00_preprocessing`
  scripts, which build it, incl. the v2 RF columns of `celldata.csv` from `00b`).
- `celldata` already holds per-neuron RF fits from sparse noise (`rf_az_F, rf_el_F, rf_sx_F, rf_sy_F, rf_r2_F`
  and the `Fneu`/`Fsmooth` variants), `roi_name` (area), `depth`, `labeled` (`lab`/`unl`), `arealabel`,
  `noise_level`, `cell_id`. RF version 2 (`rfgeometry/preprocessing/locate_rf_v2.py`, run from `00b`; robust fit,
  block-center coordinates, December 2026; run for all GR/GN/SP sessions) is stored in `celldata.csv` **next to** v1
  with a `_v2` suffix (`rf_az_F_v2`, …, plus `rf_r2thr_*_v2`, `rf_sig_*_v2` (r2 above the session's shuffle-null
  threshold, p < 0.01), `rf_split_*_v2` (split-half center distance, deg), `rf_outlier_F_v2`); `rf_az_F` etc. on disk
  are still v1. `01a` (`apply_rf_v2`) moves v2 into the standard names in the datasets (`rf_az_F`, `rf_sig_F`, …) and
  keeps v1 as `rf_*_v1`, so analyses on the datasets use v2. Data loaded directly from the CSVs is v1 unless mapped.
- GR tuning in the datasets (01a, `tuning.compute_tuning_wrapper(fit_vonmises=True)`) also has a double von Mises fit
  (peaks 180° apart, shared width): `vm_pref_dir` (larger peak), `vm_pref_ori`, `vm_amp_pref/null`, `vm_DSI` (from the
  amplitudes), `vm_width` (HWHM), `vm_r2`, `vm_r2_cv` (even/odd trials), and bootstrap reliability
  (`params['vm_nboot']`): `vm_pref_ori_sd` (axial, not affected by 180° flips), `vm_pref_dir_sd`, `vm_dir_consistency`.
  SP datasets get these only after a rebuild of SP with the current 01a.

## Core architecture: the `Session` object

Nearly everything flows through `rfgeometry/loaddata/session.py`'s `Session` class:

- `Session(protocol, animal_id, sessiondate)` just resolves paths; no I/O until `load_data()` (shallow by
  default: sessiondata/trialdata/celldata only).
- `load_data(load_behaviordata, load_calciumdata, load_videodata, calciumversion='dF'|'deconv', filter_hp=...)`
  reads the CSVs, applies `self.cellfilter` (boolean mask over cells, e.g. from area filtering), interpolates
  running speed onto the imaging timebase (`runspeed_F` on `ts_F`).
- `load_respmat(...)` collapses each trial to one mean response per cell over a protocol-specific window
  (`respmat`, neurons × trials) plus `respmat_runspeed`, `respmat_videome`, ... Raw traces are dropped unless
  `keepraw=True`.
- `filter_sessions(protocols, ...)` in `session_info.py` is the standard entry point to select sessions
  (`filter_areas=['V1','PM']`, `session_rf=True`, `only_session_id=[...]`, `min_lab_cells_V1`, ...).

### Datasets: start analyses from these, not from the CSVs

`1_scripts/01_datasets/01a_create_datasets.py` does the shared selection/preprocessing once and pickles lists
of `Session` objects to `2_pipeline/01a_create_datasets/store/`, named
`dataset_<protocol>_<calciumversion>_<1_exampleses|2_all>`:

| file | content |
|---|---|
| `dataset_GR_{dF,deconv}_{1_exampleses,2_all}` | gratings, `respmat` + behavior per trial, tuning, layers |
| `dataset_GN_{dF,deconv}_{1_exampleses,2_all}` | gratings (center ori × speed), `respmat`, `pref_ori`/`pref_speed`, layers |
| `dataset_SP_{dF,deconv}_{1_exampleses,2_all}` | spontaneous, full unfiltered traces (`calciumdata`, float32) + `runspeed_F`, `videome_F`, `pupil_area_F`, `videoPC_F`; tuning copied in from the same-day GR session, or GN if none (`sessiondata["tuning_protocol"]`; GN: coarse `pref_ori`, 3 orientations, no OSI/DSI) |
| `dataset_{GR,GN,SP}_deconv_3_V1PMAL` | sessions with ≥ 20 AL neurons, areas V1, PM and AL (last section of `01a`; 01b stores them as protocol `<GR|GN|SP>_V1PMAL`, load with `load_pairwise(protocol='GR_V1PMAL')`); 3 GR, 3 GN, 5 SP sessions, few AL neurons with significant RFs |

`dF` is dF/F as stored; `deconv` is deconvolved activity divided by each neuron's `celldata['meanF']` (done in
`01a`, not in `Session.load_data`, so data loaded directly from the CSVs is *not* normalized).

```python
from rfgeometry.loaddata.datasets import load_dataset
from rfgeometry.utils.params import params
sessions, nSessions = load_dataset('dataset_GR_%s_2_all' % params['calciumversion'])
```

No dataset is high-pass filtered. Pairwise matrices are not in the datasets: `01b_run_pairwise.py` computes
them once per session and `load_pairwise` attaches them (`trace_corr`; `sig_corr`, `noise_corr` for GR/GN;
`delta_pref` 0–90°; `distmat_xyz`, `distmat_xy`; `distmat_rf_F/_Fneu/_Fsmooth`, and `distmat_rf` for
`params['rf_type']`). The covariances `trace_cov`, `noise_cov` (same data, variances on the diagonal) are stored
too but only loaded on request, as are the correlations without the first FA mode per area (`FA_FIELDS`:
`trace_corr_FA` on the binned traces, `noise_corr_FA` per stimulus condition, `noise_corr_FApool` one FA on the
residuals of all conditions together (05c, 06o; added December 2026, older stores lack it); `corr_fields=['noise_corr_FA']`).
State-split noise correlations (GR, GN; `STATE_FIELDS`, on request: `corr_fields=STATE_FIELDS`): `noise_corr` and
`noise_corr_FA` from the stationary (`respmat_runspeed` < `params['still_thr']`, 0.5 cm/s) and running (>
`params['run_thr']`, 2 cm/s) trials only (`noise_corr_still`, `noise_corr_FA_still`, `noise_corr_run`,
`noise_corr_FA_run`), trial counts matched per condition (`corr_lib.state_trial_masks`); `ses.state_ntrials` = [still,
run] trials, 0 (and no state fields) for sessions with too little running. SP likewise (`STATE_FIELDS_SP`:
`trace_corr_still`, `trace_corr_FA_still`, `trace_corr_run`, `trace_corr_FA_run`) from the 0.5 s bins by mean running
speed, bins next to a state transition dropped, bin counts matched in whole epochs (`corr_lib.state_bin_masks`;
`state_ntrials` counts bins). 01b's last two sections add them to an existing store.
Every trace and noise correlation (also `_FA`) has its per-pair significance stored next to it (`<corr>_logp`,
float16: signed −log10 one-sided p of the calibrated test `corrsign_lib.signed_logp_matrix`, Bartlett z with a
circular-shift null stratified by tail shape; validated in the former 06i/06j), loaded automatically with the correlation
(`sign=False` skips it). `bin_corr_deltarf_ses(filtersign='pos'|'neg', method='frac'|'mean')` and the other sign
filters use it via `corr_lib.corr_sign_masks` at two-sided α = `params['corr_thr']` (0.01). This replaced the old
`filter_corr_p` criterion (t-distribution pdf with n = frames/trials, ~10× too liberal for SP) in December 2026, so
posf/negf maps made before then are not comparable. `load_pairwise` recomputes the tuning differences from the loaded `celldata['pref_ori']`
(the stored `delta_pref` is from the dF dataset's tuning, which differs from deconv for ~15% of neurons; fixed
December 2026, so earlier deconv Δori splits used the dF tuning): `delta_pref` = `delta_pref_ori` (0–90°) and
`delta_pref_dir` (0–180°, preferred direction; NaN when the tuning comes from GN). `bin_corr_deltarf_ses` selects one with
`dpref_field`; direction splits need a DSI filter (`dsi_thr`, `dsi_filter='source'|'both'`, like
`tuned_filter`). Use these rather than calling `compute_signal_noise_correlation` etc. in a script:

```python
from rfgeometry.loaddata.pairwise import load_pairwise, COV_FIELDS
sessions = load_pairwise(sessions, protocol='GR')   # calciumversion, rf_type default to params
sessions = load_pairwise(sessions, protocol='GR', cov_fields=COV_FIELDS)   # also the covariances
```

Noise correlations/covariances are computed per stimulus condition and then averaged: per direction (16) for GR,
per orientation × speed condition for GN; only conditions with ≥ `params['noise_min_trials']` (10) trials, NaN
ignored in the average; signal correlations are split-half correlations of
the condition means; trace correlations/covariances use the whole session (stimuli and gray periods) in bins.

### Parameters: `rfgeometry/utils/params.py`

Shared choices live in `params` (import `from rfgeometry.utils.params import params`): drift-excluded sessions,
calcium version, layer split depth, RF type and thresholds (`r2_thr`), ΔRF map
settings (`binresolution`, `centerthr`, `deltarf_center`/`deltarf_surround` (0–15° matched vs 20–50° distant RF pairs: near/far measures and the center/surround of the geometry maps), `min_counts`, `min_dist`, `gaussian_sigma`, `rotate_prefori`,
`tuned_thr`), correlation type (`corr_type` = `noise_corr` for GR/GN, `corr_type_SP` = `trace_corr` for SP) and
threshold. Scripts use `params` directly where a
value is needed (`load_dataset('dataset_GR_%s_2_all' % params['calciumversion'])`), never by repeating the literal
value and without copying it into a local variable first (no `calciumversion = params['calciumversion']`). A value that deliberately differs from
the shared one (exploration, a control) stays in the script with a trailing `# local override of params['x']`
comment. When a shared choice changes, change it in `params.py` and re-run `01a` if it affects the datasets.

### Analysis choices for pairwise correlations (decided December 2026)

Chosen from a systematic grid of preprocessing and selection choices, scored on three established results
(within-area decay with distance and with ΔRF, across-area decay with ΔRF). Report:
`2_pipeline/04d_ana_pipeline_grid/out/report_pipeline_grid.md` (scripts `04c`, `04d`, `05a`). Use these by default:

- **RF estimate: F** (soma fit), `params['rf_type'] = 'F'`. F gives clearly stronger and more reliable ΔRF effects
  than Fsmooth and Fneu, within and across areas (largest single factor). Fsmooth's `rf_r2_Fsmooth` is 1 for
  interpolated RFs, so r² filters do nothing on Fsmooth.
- **Calcium: deconvolved** (÷ meanF), `params['calciumversion'] = 'deconv'` (slightly better than dF everywhere).
- **Measure: correlations, not covariances.** GR/GN: noise correlations per stimulus condition (GR direction, GN
  orientation × speed), then averaged (the `01b` `noise_corr`). SP: trace correlations. Per-condition and pooled
  noise *covariances* are identical (equal trials per condition); raw trial correlations are worse.
- **Neuron filter:** RF fit r² > `params['r2_thr']` (0.1) on the F fit for ΔRF analyses. No filter on
  `noise_level` (removed December 2026; `noise_thr` in `corr_lib` defaults to None = no filter).
- **Within area:** analyse V1–V1 and PM–PM separately (or average per-area effects); never pool pairs across areas
  for a near/far or decay measure (PM pairs have larger ΔRF and other correlation levels).
- **FA mode removal** (first factor per area, per condition) removes a nearly distance-independent offset; it
  sharpens standardized local structure but is a separate measure, not the default.
- **Statistics:** effects per session, then mean ± SEM / t across sessions; rank or compare pipelines only when they
  are defined in most sessions.

## Repository layout

```
1_scripts/<NN_theme>/<NNx_name>.py   analysis scripts, numbered by step of the analysis story
2_pipeline/<NNx_name>/{out,store}    one folder per script, same name as the script
3_output/figures/                    finished publication figures (from 1_scripts/99_figures)
rfgeometry/                          the only importable package (library code)
analysis_plan.md                     motivation, planned analyses, open checks (keep up to date)
```

### `1_scripts/` — numbered analysis steps

The two-digit number gives the reading/dependency order; the letter orders scripts within a step. Number by
analysis order, not by paper figure number — figures get reshuffled across revisions, step numbers should not.

- `00_preprocessing/` — raw → Procdata: `00a_preprocess_main` (behavior, trials, video, suite2p), labeling +
  RF-mapping wrapper, RF response-window optimization, drive backup. Needs extra packages (see env file).
  `00h_rf_tilted_pilot`: pilot (3 sessions, molanalysis env, nothing written to Procdata) of v2 fits with a tilted 2D
  Gaussian vs the axis-aligned v2 fit: r² gain ~0.005, same significance yield, slightly worse split-half center
  stability in V1, and the angle of elongated RFs is not reproducible across halves, so v2 stays axis-aligned.
- `01_datasets/` — `01a_create_datasets` (the GR/GN/SP datasets above), `01b_run_pairwise` (the pairwise matrices below).
- `02_rf_mapping/` — RF quantification from sparse noise: retinotopic planes, fraction with RF, ΔRF distributions
  per area pair (`02a`), cortical magnification (`02b`), RF size V1 vs PM (`02c`), RF locations on the screen and
  V1–PM sampling overlap (`02d`), RF jitter relative to the neuropil RF vs fit r² (`02e`).
- `03_tuning/` — `03a_tuning_overview`: orientation tuning of V1 and PM neurons from the datasets (preferred
  orientation, OSI/gOSI/DSI/tuning variance per area, layer and label, fraction tuned, GN preferred speed);
  `03b_vonmises_validation`: the double von Mises fit of GR direction tuning (`vm_*` columns, see below);
  `03c_poprate_gain_tuning`: GR tuning curves per population rate quantile for each preferred direction (quantiles within
  direction, rate from the other half of the neurons, preference from the other half of the trials), gain and offset.
- `04_noise_correlations/` — validation of the pairwise correlations (computed by `01b`): stability across the
  session (`04a`), which single-cell properties drive a neuron's mean correlation (`04b`), and the pipeline grid
  of analysis choices (`04c_run_pipeline_grid`, `04d_ana_pipeline_grid`, see the analysis choices above), and the
  tuning grid (`04e_run_tuning_grid`, `04f_ana_tuning_grid`: co-tuned within-area CSI for argmax vs von Mises
  preferred direction, for rotation and Δori separately, and tuning-quality filters).
- `05_within_area_dXY/` — V1–V1 and PM–PM pairs as a function of anatomical distance ΔXY: noise/trace correlation
  with vs without the first FA mode (`05a`, GR, GN and SP, from the datasets and the `01b` correlations); the fractions of significantly
  positive / negative pairs vs ΔXY (V1–V1, PM–PM, k = 1, all neurons; exponential decay of the positive fraction, peak
  of the negative fraction) in `05b_ana_corr_sign_dxy`; the rotated ΔXY maps (`05c_geometry_dxy`, SP and GR, k = 1 pooled: one FA
  per area over the whole session; for GR 01b's `noise_corr_FApool`, one FA over all directions together):
  the cortical offset rotated by the source's preferred orientation like ΔRF in 06d/06e
  (`bin_corr_deltarf_ses(space='xy')`, 25 µm bins, center 0–100 µm, surround 100–300 µm), mean and fraction
  positive / negative maps, surround CSI per Δori and co-tuned vs orthogonal, and a preferred-orientation shuffle null
  (cortical axes have no fixed relation to visual axes, so this is not an association-field test).
- `06_within_area_dRF/` — V1–V1 and PM–PM pairs as a function of retinotopic distance ΔRF: noise/trace correlation with
  vs without the first FA mode vs ΔRF (`06a`, GR, GN and SP, from the datasets and the `01b` correlations), correlation vs ΔRF
  per Δori for GR and SP (`06b`), validation of the rotated
  ΔRF maps (`06c`), and the tuning-dependent geometry (rotated 2D ΔRF maps, surround CSI, per Δori) for SP (`06d`),
  GR (`06e`) and GN (`06f`), from the datasets and the `01b` correlations; alternative map constructions
  (exploratory, GR `06g`, SP `06h`): tuned vs untuned neurons (median `tuning_var`), maps and sector/harmonic
  CSI for iso-tuned (Δori 0–22.5) and ortho-tuned (67.5–90) pairs; the fraction of significantly positive / negative
  pairs vs |ΔRF| (`06w_corr_sign_drf`: V1–V1 and PM–PM, SP and GR, k = 1, v2 shuffle-significant RFs (`rf_ok` 'sig';
  with the r² filter mislocalized RFs make both fractions rise again beyond ~40° in V1, also at r² > 0.2; |ΔRF| clipped
  at 55°, beyond that the fractions are noisy; the same in 06x, 07h, 07i, 08g), from the 01b
  significance; layout of 05b: exponential decay of the positive fraction, bump fit, bootstrap CI and
  leave-one-session-out test of the peak of the negative fraction; and the |ΔRF| profiles within anatomical distance
  bands: |ΔRF| predicts on top of ΔXY), the same for V1–PM in `07h_ana_corr_sign_peak_across` (no distance bands);
  per Δori (`06x_corr_sign_drf_dori`, V1–PM `07i`: tuned neurons (gOSI > session median), each Δori and iso 0–22.5 vs
  ortho 67.5–90, fits per group, iso − ortho at matched / distant RFs per session; SP only with GR tuning).
  06w replaced 06i/06j/06k (December 2026; in the git history): the development and calibration of the per-pair test that 01b now stores for
  every correlation (circular-shift null stratified by tail shape, false positive rates on held-out surrogates,
  comparison with the old `filter_corr_p` criterion, ~10× too liberal for SP), k = 0/1/3 variants, 2D maps; their
  report is `report_corr_sign_calibration.md` in 06w's `out/` (06i's store is still on disk, gitignored);
  GN per spatiotemporal frequency (`06l_GN_geometry_sftf`: 3 speeds = grating periods
  6/10/30°, k = 1 noise correlations per speed (`compute_noise_corr_fa(trial_filter=...)`, cached in its `store/`),
  iso (Δori 0) vs cross-tuned (Δori 60) rotated maps, harmonic fits; perpendicular enhancement, ring decay length and
  A2 centroid vs grating period: does the extent scale with the period (stimulus) or stay fixed (wiring)?); the
  eye-movement control for GR V1–V1 (`06m_run_eye_regression`: pupil x, y regressed out of the trial residuals per
  direction (`compute_noise_corr_fa(regressors=...)`), with/without FA mode 1 and a shuffled-pupil control, same trials
  for all variants; `06n_ana_eye_regression`: maps, sector CSI and harmonic terms per variant, paired differences);
  the same with per-trial eye-movement regressors from 11a (`06r_run_eye_regressors`: pre-stimulus position, net
  displacement, saccades, 06m's mean position, shuffle control, saccade-free trials vs a matched random subset; V1 and
  PM, 9 sessions with saccade detection; `06s_ana_eye_regressors`: driven-population shared variance horizontal vs
  vertical motion, matched − distant RF per direction, iso-tuned harmonic anisotropy naive and stratified);
  the SP geometry with the von Mises preferred orientation (`06t_SP_geometry_vonmises`: continuous rotation by
  `vm_pref_ori`, neurons with `vm_r2_cv` > 0.5 and `vm_pref_ori_sd` < 10°, iso 0–22.5 vs ortho 67.5–90, sector and
  harmonic CSI (naive and stratified by preference) vs argmax with the same neurons and the 06d reference);
  the construction of Marques et al. 2018 (LM feedback boutons) ported to correlations (`06u_run_screenref_maps`,
  `06v_ana_screenref_maps`; `geom_lib.screenref_sessions`): tuned sources (gOSI above the area median) minus the mean of
  untuned reference sources in the same unrotated screen ΔRF bin, CSI per 22.5° preference group, groups averaged with
  fixed weights; variants pooled / pooled_ref / groupavg / screenref, sector and harmonic CSI (20–50° and 15–30°),
  preference-permutation null, synthetic validation; SP and GR, V1–V1 and PM–PM, k0/k1;
  the scope of the shared-mode removal (`06o_fa_scope`: k1 per direction vs pooled, population-mean regression, k3);
  and the origin of the GR iso-tuned perpendicular enhancement at k = 0 (`06p_run_shared_mode_anisotropy`,
  `06q_ana_shared_mode_anisotropy`): a composition (Simpson) confound, see the rotated-map convention below.
  RF overlap and RF size (`06y_rf_overlap`, `rfoverlap_lib`; V1–PM in `07j_rf_overlap_across`): within-stratum rank
  correlations of the correlation with RF overlap / size-normalized distance d_N on top of |ΔRF|, ΔXY or both (and the
  reverse), RF size, fit r², split-half reliability, size ratio; profile cleanness (η² of quantile profiles) of |ΔRF|
  vs d_N vs overlap, with fitted and smoothing/block-corrected sizes; regression dilution (reliable vs unreliable RF
  pairs); RF descriptives (size per block size, aspect, edge proximity); screen-edge control; report `report_rf_overlap.md` in 06y's `out/`. At k = 1 raw |ΔRF| is the
  better predictor (normalizing by RF size does not clean up the profiles); overlap adds little on top of |ΔRF| and ΔXY.
  Spread of the correlations vs |ΔRF| (`06z_corr_sd_drf`, V1-V1 and PM-PM; V1-PM in `07k_corr_sd_drf_across`): SD per
  bin against a circular-shift null SD from the same matrices as the 01b test (`corrsign_lib.sd_profiles`), excess
  variance (SD² − null SD²), center vs surround and the 06w peak test on it (`sd_stats`), SP and GR, k = 0 and 1: a
  population readout of center/surround heterogeneity (push-pull and pull-push cells cancel in the mean, not in the spread).
- `07_across_areas/` — V1–PM pairs (directed `V1-PM`/`PM-V1` for rotated maps): correlation vs ΔRF for all pairs
  (with exponential decay fits per session and on the mean curve with a session bootstrap) and per Δori, with V1 L2/3 –
  PM L2/3 vs L5 and the layer × tuning (iso − ortho) interaction, for gratings and SP (`07a`; `K_FA` = 1 by default:
  first FA mode removed, outputs `_k1`), and the
  tuning-dependent geometry for SP (`07b`), GR (`07c`, with old sections for center orientation, delta direction and
  tuning threshold) and GN (`07d`), and the direction geometry for GR (`07e`: rotation by the preferred direction,
  maps per delta preferred direction 0–180°, ahead vs behind along the motion axis, DSI-filtered), and the alternative
  map constructions across areas (GR `07f`, SP `07g`: tuned vs untuned and observed − preferred-direction-shuffle nulls, iso- vs ortho-tuned), and the fractions of significantly positive / negative V1–PM pairs vs |ΔRF| (`07h`, k = 1, as 06w; per Δori and
  iso vs ortho in `07i`, as 06x); RF overlap / size across areas in `07j` (as 06y); the spread (SD, excess variance)
  of V1-PM correlations vs |ΔRF| in `07k` (as 06z); V1–AL vs V1–PM in the sessions with AL (`07l_V1AL_deltaRF`,
  the V1PMAL datasets: RF coverage, profiles, decay and matched − distant, iso vs ortho; `RF_FILTER` 'sig' (too few AL RFs) or 'r2' (`out/r2/`): V1–AL
  retinotopically matched, like V1–PM).
- `08_labeled/` — projection identity: labeled projection neurons (V1lab = PM-projecting V1, PMlab = V1-projecting
  PM) vs unlabeled neurons of the same area as the *source*, partners unlabeled (`lab-unl` vs `unl-unl`, within V1,
  within PM, V1→PM, PM→V1, and V1 L2/3 → PM L2/3 vs PM L5), with per-session lab − unl differences: correlation vs ΔRF, matched − distant RF and per
  Δori (`08a`, GR+GN and SP, like 06b/07a), the rotated 2D maps, surround CSI, harmonic terms, co-tuned vs orthogonal
  and PM layers for SP (`08b`) and GR (`08c`, like 06d/07b and 06e/07c). Relaxed inclusion (local overrides: RF r² >
  0.05, ≥ 20 pairs per bin, `min_ncells=5`), because the labeled populations are small (PM: median ~35 labeled neurons
  per session); the tuning filter is not relaxed (gOSI above the session median, as 07a: `tuning_var > 0.01` removed
  the V1–PM iso − ortho effect). Switches at the top: `K_FA` (1 = first FA mode removed per area (and condition), from
  01b, outputs `_k1`), `RF_TYPE` (F/Fneu/Fsmooth, v2) and `RF_FILTER` (`r2` or `sig` = v2 shuffle
  significance); non-default choices write to `out/<variant>/`. The old 07 scripts are in `deprecated/`.
  Offset model (`geom_lib.fit_offset_model`): harmonic baseline per |ΔRF| bin shared by all pairs (so estimated mostly
  from unlabeled sources) plus five offsets for labeled-source pairs (level, center, surround A2/A1/B2), per session,
  then across sessions; explained and validated on simulated sessions in `08d_offset_model_validation` (recovery per
  scenario, false positive rate, spread vs separate fits); fitted to GR noise correlations (k0 and k1) for feedback
  (`08e_GR_offset_model_labeled`, PMlab vs PMunl -> V1) and feedforward (`08f_GR_offset_model_labeled_FF`, V1lab vs
  V1unl -> PM): lab/unl/lab - unl maps per Δori and the offsets per session and Δori group. Fractions of significantly
  positive / negative V1–PM pairs vs |ΔRF| (`08g_corr_sign_drf_labeled`, k = 1, GR+GN pooled and SP, 08a's relaxed
  inclusion with v2 shuffle-significant RFs by default; `corrsign_lib.sign_profiles_groups`): all pairs, per PM layer,
  per Δori and iso vs ortho (fits as 06w), FF V1lab vs V1unl -> PM per PM layer and FB PMlab vs PMunl per PM layer -> V1
  (per-session lab − unl at matched / distant RFs); and whether 08a's FB result (PMlab L2/3 -> V1 higher, PMlab L5
  lower matched-RF correlations) comes from positive or negative pairs (the mean split exactly into the contributions of
  significantly positive, negative and non-significant pairs, label x layer interaction).
- `09_multivariate/` — population-level interactions across areas: RRR between matched vs mismatched RF
  populations (`09a`), the covariance dimensions carrying the collinear structure (`09b`, sketch), CCA weight
  maps vs ΔRF (`09c`); the two-kernel model (`twokernel_lib`): correlation = per-cell offset + matched loading ×
  exp(−|ΔRF|/λ) + surround loading × Gaussian bump (μ, σ), kernels orthogonalized over the pair distribution;
  simulation with matched-dominant, surround-dominant, push-pull, pull-push and weak cells, recovery, split-half
  reliability and the raw-vs-orthogonal null check, explanatory figure (`09d_two_kernel_sim`); fit to the data
  (`09e_two_kernel_fit`): fit of the full V1×PM noise correlation matrix (GR, k = 1) by alternating least squares: offsets + rank-r gain +
  shared full kernels (one amplitude) + per-cell loadings on the kernel band (kernel minus its low-rank part), shrunk;
  RF-position shuffle as the null. The shared matched kernel is retinotopic (6/7 sessions); no shared surround; per-cell
  loadings not estimable (signal-to-noise; see the 09e docstring for why free per-cell kernel loadings act as generic
  low-rank terms).
- `10_naturalimages/` — natural-image (IM) protocol: example traces, tuning of labeled cells, RF estimates from
  natural images (response-triggered average, linear RF, digital-twin in-silico mapping) and their match with
  sparse-noise RFs; test of the FF/FB motifs on natural images. `10h_run_IM_rf_noisecorr` / `10i_ana_IM_noisecorr`:
  the 5 sessions with repeats (100 images x 10 + 2300 x 2): ridge linear RFs (position, orientation, SF, quality vs
  the noise ceiling), noise correlations from the image residuals (k0/k1, per-pair test), signal correlations, RF
  filter similarity; noise correlation vs IM ΔRF, its predictors at matched ΔRF, orientation-frame harmonic fits.
  `ImageNumber` indexes the image array directly (offset checked in 10h); image row 0 is the bottom of the screen
  (fixed after the sparse-noise check gave el r = -0.6). Pair measures in 10i are cross-fitted (source RF from the
  presentation-1 filter, target from presentation 2): filters fitted on the same trials pick up the noise correlation
  and inflate the filter-similarity effect 1.6-3.4x. Report with example fits: `report_IM_noisecorr.md` in 10i's `out/`
  (06q has `report_shared_mode_anisotropy.md`).
  `10j_LNP_simulation`: teaching figures of a linear-nonlinear-Poisson model (Gabor filter, exp nonlinearity,
  Poisson noise) on the IM images and design (2300 × 2 training, 100 × 10 test), and recovery of the filter by STA,
  10h's ridge regression and the Poisson GLM (`rfgeometry/utils/lnp_lib.py`). `10k_run_IM_LNP` / `10l_ana_IM_LNP`: LNP
  fits of high-SNR V1 neurons (explainable variance of the 10-repeat means, model-free): M0 ridge (10h), M1 two-step LN,
  M2 quasi-Poisson GLM with softplus (and exp) link and Laplacian smoothness penalty on a 45° crop around the ridge RF
  center; validation on two example neurons (CV curves, convergence, semi-synthetic recovery) before the full run.
- `11_eyemovements/` — eye movements (left eye, pupil x, y in camera px) during the GR gratings: `11a_run_eye_trials`
  (per-trial pupil x, y, area and running speed around stimulus onset, saccades, per-frame positions; GR sessions with
  pupil tracking) and `11b_ana_eye_stimulus` (traces per direction, displacement vs motion direction, running vs still,
  slow phase vs saccades, 2D occupancy of the pupil position, saccade rate and direction); the same for spontaneous
  activity in `11c_run_eye_SP` / `11d_ana_eye_SP` (occupancy, still vs running, saccades, eye position, pupil area and
  saccade rate aligned to running onset, same-day comparison with GR).
- `12_behavioral_state/` — state dependence of the correlations, stationary vs running (01b's `STATE_FIELDS` /
  `STATE_FIELDS_SP`, samples matched between states): correlation vs ΔRF, raw and k = 1, per-session and mean-curve
  (session bootstrap) decay constant, matched / distant RF per state, gratings (GR+GN noise corr.) and SP (trace corr.),
  sessions with ≥ 100 matched trials / bins per state; within area V1–V1, PM–PM (`12a_NC_state_deltaRF_within`), V1–PM
  (`12b_NC_state_deltaRF_across`); shared code in `rfgeometry/utils/state_lib.py`.
- `99_figures/` — publication figure composition (see below): `fig_1`–`fig_5`, `fig_s1`–`fig_s5`.
- `deprecated/` — superseded exploratory scripts (dF vs deconv comparison, high-pass filtering, GR/GN
  confounds, legacy cells of the old cell-properties script, the old 05f with the temporal binning and tuning
  threshold sections, the old 07a–07g labeled scripts). Kept for reference only: not maintained, not run,
  not imported.

New scripts get the next free letter in their step (`06l_...`); a new step gets the next two-digit number.
Within-area (ΔXY 05, ΔRF 06), across-area (07) and projection-specific (08) analyses live in separate steps: a new analysis
that covers several of these gets one script per step. The 05–08 scripts were split from older mixed scripts (and renumbered when 05 was split into ΔXY and ΔRF)
(December 2026); each section header names the old script and lines it came from, and they have not all been
re-run since the split.

### Script naming and separation of concerns

- **`NNx_run_xxx.py`** — long-running computation only (pairwise correlation maps over all sessions,
  shuffles/bootstraps, model fits). No plotting. Saves to its own `2_pipeline/<script>/store/`.
- **`NNy_ana_xxx.py`** — the next letter in the same step: loads the matching run script's output, does the
  (fast) statistics and plots. If that output is missing it should say so rather than silently recomputing.
- Exploratory scripts that load data and plot in one go are fine while an analysis is still changing.

### `2_pipeline/` — per-script outputs

Every script writes **only** into its own folder, named exactly like the script:

```python
from rfgeometry.paths import pipeline_dir
savedir   = pipeline_dir('06e_GR_geometry_within', 'out')   # figures, small tables (png/csv are committed)
resultdir = pipeline_dir('05h_run_collinear_maps', 'store')  # arrays, fits, caches (gitignored)
```

Pass the script name as a string (not `__file__`, which is unreliable in interactive cells). A script that
consumes another script's results reads them from *that* script's folder. Never write outputs to OneDrive or
hard-coded drive paths.

### `rfgeometry/` — library

- `loaddata/` — `Session`, `filter_sessions`/`load_sessions`, `datasets.py` (`load_dataset`, `save_dataset`,
  `exclude_sessions`), `pairwise.py` (`load_pairwise`: stored correlations and pair geometry from `01b`). Change
  with care: every script depends on it.
- `utils/` — shared helpers: `corr_lib.py` (correlation computation, ΔRF/Δori binning, collinear maps),
  `pair_lib.py` (pairwise anatomical distance, ΔRF), `rfoverlap_lib.py` (pair RF overlap, size-normalized
  distance, RF size correction for map smoothing and block size, within-stratum partial correlations; 06y/07j), `corrsign_lib.py` (significance of single pairwise correlations:
  Bartlett variance, stratified circular-shift null, `signed_logp_matrix` (the test, run by 01b), pair binning,
  `sign_profiles`, `exp_stats`, the peak fit and `plot_sign_panel` of 05b/06w/07h), `geom_lib.py` (per-pair harmonic decomposition of the rotated
  ΔRF maps: corr = ring(r) + A2 cos2θ + B2 sin2θ + A1 sinθ per |ΔRF| bin, fitted at matched |ΔRF| so not biased by ΔRF
  sampling; validated on model maps in `06c`; used in 06d/06e/07b/07c/07e; also the per-pair map constructions of
  06g/06h/07f/07g: tuned vs untuned split, iso/ortho CSI tests and plot, `pref_shuffle_maps` with 'target' (Δori destroyed, rotated ΔRF kept) and 'all'
  (preference permuted across neurons) shuffles; and the screen-referenced, preference-group-averaged CSI of 06u (`screenref_sessions`)), `rf_lib.py` (RF smoothing/outliers/filters near labeled
  cells), `tuning.py` (tuning metrics, `ori_remapping`), `RRRlib.py`/`regress_lib.py` (reduced-rank regression
  of behavior), `filter_lib.py`, `layer_lib.py` (`assign_layer2`), `psth.py`, `gain_lib.py`, `shuffle_lib.py`, `plot_lib.py` (shared colors and
  styling — import `*`; `panel_figsize`, `my_savefig`), `params.py`.
- `preprocessing/` — `preprocesslib.py`, `locate_rf.py` (sparse-noise RF mapping), `twoplib.py`. Needs
  extra packages and the molanalysis `labeling`/`run_suite2p` modules; analysis code must not import from here.
- `plots/` — promoted, final panel functions, one module per topic.
- `figlib.py` — publication figure canvas, panel labels, PDF export. `paths.py` — `pipeline_dir`,
  `output_dir`, `datasets_dir`. `data/` — natural-image stimulus set.

## Conventions specific to this project (get these right — they are easy to mix up)

- **Orientation convention.** Raw Bonsai/`trialdata.csv` orientations are remapped by `ori_remapping` to the
  Marques et al. 2018 convention: 0 = horizontal bar moving up, 90 = vertical moving right, 180 = horizontal
  moving down, 270 = vertical moving left (`Orientation_orig` keeps the raw value). Always call
  `ori_remapping` exactly once (the datasets already have it applied).
- **RF coordinates.** + azimuth = right, + elevation = up (as seen by the mouse facing the screens).
  ΔRF is the vector from the source neuron's RF to the target neuron's RF.
- **ΔRF sign (fixed December 2026).** The code computes `delta_az[i,j] = az_j − az_i` with row i the source:
  **target − source**, as in the convention above (before the fix it was source − target, which point-reflected every
  map: ahead/behind and left/right swapped; collinear vs perpendicular, CSI and |ΔRF| were never affected). Chain:
  rotation by the source's preferred *direction* (counter-clockwise by `pref_ori`) puts its bar axis on Δaz and its
  motion direction on +Δel; `histogram2d(x=Δel, y=Δaz)` gives rows = Δel, columns = Δaz; `plot_2D_mean_corr_dori`
  draws with pcolor (x = Δaz = collinear, y = Δel = motion axis, y up, cells centered on the bin centers). So a
  target RF **ahead** of the source along its preferred direction lies in the **upper** half of the map (+y), one
  behind it in the lower half. Verified by planting pairs (pref 0, 45, 90, 180, 270) through `bin_corr_deltarf_ses`
  and `plot_2D_mean_corr_dori`; rerun that test after any change to the ΔRF, rotation, binning or plotting code.
  Direction-specific maps made before the fix are reversed.
- **Rotated ΔRF maps.** ΔRF vectors are rotated by the source neuron's preferred orientation so the x-axis is
  "collinear" (along the preferred orientation) and the y-axis "orthogonal" (perpendicular to it).
  **Composition confound (06p/06q, December 2026):** the RF sampling of a session is elongated on the screen (V1:
  ~90% of surround pairs separated mainly in azimuth), so the rotation puts the pairs of horizontal-bar sources on
  the collinear axis and those of vertical-bar sources on the motion axis. Any correlation-level difference between
  preferred orientations then shows up as collinear/perpendicular anisotropy without any angular dependence within a
  preference (the GR V1 iso k = 0 'perpendicular enhancement' is entirely this; k = 1 removes the level difference).
  Estimate anisotropy within preferred orientations: `geom_lib.fit_harmonic(strata=...)` /
  `fit_harmonic_sessions(strata='pref')` (`'pref_dir'` for ahead/behind, see the last section of 07e); the 2D maps and sector CSI from `bin_corr_deltarf_ses` are not corrected. Plotting
  conventions (imshow origin, axis flips) have been a source of confusion: verify any change against
  `06c_validation_collinear.py` and document the convention in the figure.
- **Metrics.** The center vs surround effect (matched vs distant RFs) is measured in `06a`/`06b` (within area),
  `07a` (across areas) and `08a` (labeled vs unlabeled) as near (`params['deltarf_center']`) vs far
  (`params['deltarf_surround']`) per session. The geometry scripts (`06d`–`06f`, `07b`–`07d`, `08b`–`08c`) study the
  surround only: CSI (collinear selectivity, `collinear_selectivity_index`) = collinear − perpendicular in the
  surround (`params['deltarf_surround']`, 20–50°), in correlation units (`method='diff'`, default; the normalized index
  (c − p)/(c + p), `method='index'`, depends on the overall correlation level, which differs between sessions and
  Δori, and flips sign for negative correlations); >0 means co-axial enhancement, computed per session separately
  for mean, positive and negative correlations. The RAI (radial alignment index, `retinotopic_alignment_index`) is no longer
  used there: it depends only on |ΔRF| and duplicates the near/far measures. `params['centerthr']` only sets the
  circle in the 2D map plots.
- **Pair counts.** `bin_corr_deltarf_ses` counts unordered pairs: a pair that falls in a category in both orders
  (V1-V1, PM-PM, …) has weight ½ per order; directed categories (`V1-PM` vs `PM-V1`) count each pair once.
- **Area pairs are directed for maps:** `V1-PM` = V1 neuron is the (rotated, centered) source, PM neurons the
  targets; `PM-V1` the reverse. Projection pairs: `unl-lab` etc. refer to source-target label identity.
- **Layers.** `layer_lib.assign_layer2` with `params['layer_splitdepth']` (superficial 'L2/3' vs deep 'L5');
  `arealayer` e.g. `PML5`, `arealayerlabel` e.g. `PMlabL5`.
- **Protocol codes:** `GR` (gratings, 16 directions), `GN` (gratings, center ori × speed), `SP` (spontaneous,
  not trial-based), `RF` (sparse noise RF mapping), `IM` (natural images).
- **Statistics across sessions.** Report N pairs per plot and compute error bars across sessions (mean ±
  SEM over sessions), not across pooled pairs; see `analysis_plan.md`.
- **Figure size.** Every figure is a grid of standard panels (`params['panel_width']` × `params['panel_height']`,
  4.5 × 4.0 cm): `plt.subplots(nrows, ncols, figsize=panel_figsize(ncols, nrows))` (note the (ncols, nrows)
  order). Never hard-code a figsize; a figure made without one gets one standard panel (`rcParams`). Save every
  figure with `my_savefig(fig, savedir, name)` (png + pdf, creates subfolders), never `fig.savefig`. Text and line
  styles (6 pt Arial, 0.6 pt lines) are set in `plot_lib`'s `rcParams`, shared with the shared-gain repo.
  Exception: `99_figures/` composes at print size via `rfgeometry/figlib.py`.
- Colors: never use red and green as a contrasting pair in one panel; use the palettes in `plot_lib.py`.

## Publication figure pipeline (`1_scripts/99_figures/`)

`fig_<n>.py` / `fig_s<n>.py` — one script per main/supplementary figure. Each reads upstream `2_pipeline`
results, calls promoted `rfgeometry.plots` panel functions into axes placed with `rfgeometry/figlib.py`, adds
panel labels (`add_panel_label`, reading order) and exports a PDF to `3_output/figures/`. No analysis or
plotting logic lives in the `fig_*.py` scripts themselves.

- **Explore freely, unwrapped, in the numbered `#%%` script.** Only once a panel is final, copy it into a
  side-effect-free `plot_xxx(ax, data, **kwargs)` in `rfgeometry/plots/<topic>.py` (function definitions only,
  no top-level loading). Use `%load_ext autoreload` / `%autoreload 2` to keep tweaking it live.
- **Print specification:** build at final size (widths 85 / 114 / 174 mm, max 183 × 247 mm), Arial 6–8 pt,
  line widths 0.5–1.5 pt, `pdf.fonttype = 42` (editable text), 300 dpi for raster content, no
  `bbox_inches='tight'` for the final export, RGB colors.
