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
  `02c_run_fit_rf_IM.py` — the only script that writes into the data folder).
- `celldata` already holds per-neuron RF fits from sparse noise (`rf_az_F, rf_el_F, rf_sx_F, rf_sy_F, rf_r2_F`
  and the `Fneu`/`Fsmooth` variants), `roi_name` (area), `depth`, `labeled` (`lab`/`unl`), `arealabel`,
  `noise_level`, `cell_id`.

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
of `Session` objects to `2_pipeline/01a_create_datasets/store/`:

| file | content |
|---|---|
| `dataset_GR_{1_exampleses,2_all}` | gratings, `respmat` + behavior per trial, tuning, layers |
| `dataset_GN_{1_exampleses,2_all}` | gratings (center ori × speed), `respmat`, `pref_ori`/`pref_speed`, layers |
| `dataset_SP_{1_exampleses,2_all}` | spontaneous, full high-pass filtered traces (`calciumdata`, float32) + `runspeed_F`, `videome_F`, `pupil_area_F`, `videoPC_F`; GR tuning copied in |

```python
from rfgeometry.loaddata.datasets import load_dataset
sessions, nSessions = load_dataset('dataset_GR_2_all')
```

Shared selection choices (drift-excluded sessions, layer split depth, calcium version, RF thresholds, center
radius, ΔRF bins) live in `rfgeometry/utils/params.py`. Change them there, not per script. When a shared
choice changes, re-run `01a` rather than patching it in an analysis script.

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
- `01_datasets/` — `01a_create_datasets` (the GR/GN/SP datasets above), `01b_example_load_session`.
- `02_rf_mapping/` — RF quantification (fit quality, size V1 vs PM, ΔRF distributions per area pair),
  cortical magnification, RF estimates from natural images (response-triggered average, linear RF,
  digital-twin in-silico mapping) and their match with sparse-noise RFs.
- `03_controls/` — data-quality checks and confounds: dF vs deconv, high-pass filtering, labeled vs unlabeled
  trace properties, correlation stability, correlations vs single-cell properties (skew, depth, noise level).
- `04_tuning/` — single-neuron tuning: response examples, preferred orientation/direction distributions.
- `05_deltaRF_correlations/` — tuning-independent spatial structure: correlation vs ΔRF and anatomical
  distance within/across areas, behavior-related vs unrelated activity, decay fits, radial (center–surround)
  profiles, correlation statistics per area pair.
- `06_rf_geometry/` — tuning-dependent 2D ΔRF maps (collinear × orthogonal axes, rotated to the preferred
  orientation), RAI and CSI metrics, per Δori; validation of the rotation, SP, GR and GN.
- `07_laminar_projection/` — layer- (L2/3 vs L5) and projection-specific (labeled FF/FB) interactions across
  areas, CCA maps.
- `08_naturalimages/` — natural-image (IM) protocol: example traces, tuning of labeled cells; test of the
  FF/FB motifs on natural images.
- `99_figures/` — publication figure composition (see below).

New scripts get the next free letter in their step (`06f_...`); a new step gets the next two-digit number.
Several current scripts (`06b`, `06c`, `06e`) still mix within-area, across-area and laminar analyses: when
reworking them, split the parts into the matching steps (see `analysis_plan.md`).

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
savedir   = pipeline_dir('06c_GR_collinear', 'out')         # figures, small tables (png/csv are committed)
resultdir = pipeline_dir('06f_run_collinear_maps', 'store')  # arrays, fits, caches (gitignored)
```

Pass the script name as a string (not `__file__`, which is unreliable in interactive cells). A script that
consumes another script's results reads them from *that* script's folder. Never write outputs to OneDrive or
hard-coded drive paths.

### `rfgeometry/` — library

- `loaddata/` — `Session`, `filter_sessions`/`load_sessions`, `datasets.py` (`load_dataset`, `save_dataset`,
  `exclude_sessions`). Change with care: every script depends on it.
- `utils/` — shared helpers: `corr_lib.py` (correlation computation, ΔRF/Δori binning, collinear maps),
  `pair_lib.py` (pairwise anatomical distance, ΔRF), `rf_lib.py` (RF smoothing/outliers/filters near labeled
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
- **Rotated ΔRF maps.** ΔRF vectors are rotated by the source neuron's preferred orientation so the x-axis is
  "collinear" (along the preferred orientation) and the y-axis "orthogonal" (perpendicular to it). Plotting
  conventions (imshow origin, axis flips) have been a source of confusion: verify any change against
  `06a_validation_collinear.py` and document the convention in the figure.
- **Metrics.** RAI (radial alignment index) = (center − surround)/(center + surround), center = ΔRF <
  `params['centerthr']`; >0 means stronger correlations for matched RFs. CSI (collinear selectivity index) =
  (collinear − perpendicular)/(collinear + perpendicular) in the surround; >0 means co-axial enhancement.
  Both are computed separately for mean, positive and negative correlations.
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
  order). Never hard-code a figsize. Exception: `99_figures/` composes at print size via `rfgeometry/figlib.py`.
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
