# Plan: one shareable analysis codebase on top of geoarches

Status 2026-12-01. You write the code; this plan says **what** to build, **why**, in which
**order**, and **how to check** each step. Short API hints only. Ask for a review after
each phase.

---

## 0. Target end state

Two repositories with a strict boundary:

| Repo | Contains | Rule of thumb |
|---|---|---|
| **geoarches** (your fork `robert-DL/geoarches`, upstream `INRIA/geoarches`) | Everything needed to **train or run** a model: dataloaders, lightning modules, backbones, normalization, per-variable leads, rollout classes (`Forecast`, `CycledForecast`, `LaggedForecast`), `rollout_queue`, `sampler_shift`, `encode_dataset`, data-prep needed for training (residual stats, store index). | Would someone who only wants to train/run ArchesWeatherGen need it? → core. |
| **analysis repo** (new, name TBD, e.g. `awgen-s2s`) | Everything that **reads model outputs** or **drives experiments through the public geoarches API**: single-step diagnostics, denoising diagnostic, shift test, rollout evaluation, S2S metrics suite (today's `S2S` repo), plots, videos, training monitors, Slurm launchers, configs for runs/paths, notebooks, docs. | Imports `geoarches`, never the other way round. |

Target layout of the analysis repo (`src` layout, installable with `pip install -e .`):

```
awgen-s2s/
  pyproject.toml            # depends on geoarches (pinned git commit/tag), xarray, cartopy, ...
  README.md
  configs/
    paths.example.yaml      # template; real paths.yaml is per user (git-ignored)
    registry.yaml           # models, checkpoints, rollout tags, eval sets (one source of truth)
    s2s/                    # today's S2S/configs (hydra): config.yaml, forecasts/, grid/, plot*.yaml
  src/awgen_s2s/
    paths.py  registry.py  variables.py
    geo.py    spectra.py   model_io.py   sampling.py   stores.py
    plotting/ (style.py, maps.py, lines.py)
    experiments/   (GPU: checkpoint_dynamics, denoise_bands, det_rollout)
    diagnostics/   (CPU: eval_rollouts, eval_corrections, orography, spectra plots, shift plots, ...)
    videos/
    monitor/       (training monitors, validation plots)
    s2s/           (today's S2S repo: loaders, regrid, climatology, metrics/, metric_io, plotting, cli)
    pipelines/     (S2S eval-set production: regrid_watch, link_eval_set)
    cli.py
  slurm/levante/  (env.sh + thin sbatch wrappers)   slurm/jupiter/
  notebooks/      docs/      tests/
```

---

## 1. Inventory and destinations

### 1.1 geoarches core: what is on `feature/variable-lead`

125 commits ahead of `main` (2025-08-14 … 2026-11-16), 92 files, +9.7k/−2.4k lines.
Uncommitted on top: `dataloaders/era5.py` (`s2s_eval` domain/filter),
`inference/rollout.py` (`sampler_shift` in `_setup`), untracked `inference/rollout_queue.py`.

Topics to separate into clean commits (verify each with
`git log --oneline main..feature/variable-lead -- <path>`):

| Topic | Files (main ones) |
|---|---|
| Per-variable lead times | `utils/variable_lead.py`, `dataloaders/era5pred*` (`Era5ForecastVariableLead`), `lightning_modules/diffusion.py` (`VariableLeadEmbedder`, scaler), `backbones/dit.py`, `tests/dataloaders/test_era5pred_varlead.py` |
| Normalization / state scaler | `utils/normalization.py`, `configs/stats/*`, `tests/utils/test_normalization.py` |
| Rollouts: cycled/lagged, residual storage, queue, shift | `inference/rollout.py`, `inference/rollout_queue.py` (untracked!), `utils/batch_utils.py` (`advance_batch(hours=)`, `postprocess_state`), `configs/rollout_awgen_lead_*.yaml` |
| Domains / filename filters | `dataloaders/era5.py` (aimip_*, s2s_eval) |
| Data prep | `encode_dataset` `--domain`, `scripts/compute_residual_stats.py`, `scripts/rebuild_pred_index.py`, `scripts/regrid_lon_periodic.py` |
| Logging | `utils/logger.py` (VisualizeLogs) |
| Configs | `configs/dataloader/*`, `configs/module/*` |
| Paper results, stats binaries | `paper/results/*`, `stats/*.nc|*.pt` |

**Deletions vs `main` to review** (were they intended?): `.github/workflows/release.yml`,
`evaluation/compute_quantiles.py` (moved to `scripts/`), `stats/gc_stats_*.json`,
`stats/hres-quantiles-2016_2022.nc`, `stats/pangu_norm_stats2*.pt`. Upstream code may load
these; restore unless you are sure.

**Untracked binaries**: `stats/archesweather_constant_masks_2p8.pt`,
`stats/daily_norm_stats_w_log_2p8.nc`, used by the 2.8° runs. Decide: commit (small) or document
where they come from.

### 1.2 `geoarches/scripts/` (34 files) → destination

| Script | → Destination | Merge with / note |
|---|---|---|
| `compute_residual_stats.py` | **core** (data prep for training) | keep in geoarches, CLI under `geoarches/scripts` or `geoarches/data_prep` |
| `rebuild_pred_index.py`, `regrid_lon_periodic.py` | **core** (store maintenance) | same |
| `compute_quantiles.py` | **core**, back to `evaluation/` | restores upstream location |
| `fix_log_precip_step.py` | delete | one-off repair, done |
| `below_ground.py` | finish or delete | **syntax error at line 34** (unfinished) |
| `test_lagged_rollout.py` | **core tests** | convert to pytest (`tests/inference/`) |
| `check_variable_lead.py`, `check_normalization.py`, `compare_state_scaler.py` | core tests where possible, else `analysis/diagnostics/checks` | real-data checks → mark `@pytest.mark.data` |
| `checkpoint_dynamics.py` | `experiments/checkpoint_dynamics.py` | uses `model_io`, `spectra`, `geo`, `sampling`; output schema = contract for `stores.py` |
| `denoise_bands.py` | `experiments/denoise_bands.py` | split compute (GPU) from plot (CPU); Gaussian reference → `spectra.py` |
| `det_rollout.py` | `experiments/` | |
| `eval_rollouts.py`, `compare_rollout_families.py` | `diagnostics/rollouts.py` | `FAMILIES` → `registry.yaml` |
| `eval_corrections.py`, `plot_corrections.py` | `diagnostics/corrections.py` | |
| `orography_scores.py` | `diagnostics/orography.py` | |
| `plot_checkpoint_dynamics.py`, `plot_ft_singlestep.py`, `plot_shift_test.py`, `plot_cumulative_spectra.py` | `diagnostics/singlestep.py` (+ `plotting/`) | all read checkpoint_dynamics output → one reader in `stores.py` |
| `plot_residual_examples.py`, `plot_residual_examples_leads.py`, `plot_shift_maps.py`, `plot_shift_leads_maps.py` | **one** `plotting/maps.py` + presets | 4 scripts, same panel logic (truth | members | mean, corr/RMS ratio titles, row scale) |
| `make_error_growth_videos.py`, `make_residual_videos.py`, `make_target_residual_videos.py` | `videos/` (one module, 3 presets) | |
| `monitor_det_training.py`, `monitor_gen_training.py`, `plot_val_metrics.py`, `plot_val_overview.py` | `monitor/` | |
| `regrid_watch.py` | `pipelines/regrid_watch.py` | today does `sys.path.insert(0, S2S)`; after merge imports `awgen_s2s.s2s.regrid` |

### 1.3 Slurm scripts (34 in `geoarches/geoarches/*.sh`)

All are site-specific; none belongs in geoarches (upstream would not want them).

| Group | Scripts | → `slurm/levante/` (or `slurm/jupiter/` for `*.jupiter.sh`) |
|---|---|---|
| Training | `submit_det*.sh`, `submit_archesweathergen_chains.sh`, `submit_ft1418*.sh`, `submit_ft1418_2p8.sh`, `dependency*.sh`, `debug.sh`, `sync_wandb.sh` | `train/` |
| Data prep | `encode_dataset*.sh`, `submit_encode_chains*.sh`, `submit_residual_stats.sh`, `submit_quantiles.sh`, `submit_regrid_2p8.sh` | `data/` |
| Rollouts | `submit_rollout.sh`, `submit_rollout_eval.sh`, `submit_det_rollout.sh`, `submit_s2s_rollouts.sh`, `submit_s2s_pilot.sh` | `rollout/` |
| Analyses | `submit_checkpoint_dynamics.sh`, `submit_ft14*_dynamics*.sh`, `submit_denoise_bands.sh`, `submit_eval_corrections.sh`, `submit_orography_scores.sh`, `submit_*_videos.sh` | `analysis/` |

Common boilerplate repeated in all of them (venv, `GEOARCHES`, `PYTHONPATH`, `cd`, OMP
threads, GPU layout) → one `slurm/levante/env.sh` sourced by every wrapper.

### 1.4 Other material

| Item | → |
|---|---|
| `notes/RUNS.md`, `notes/TODO.md` | `docs/log/` (research log; decide if shared, see §10) |
| `notes/denoise_bands_exercise.md` | `docs/methods/denoising_diagnostic.md` |
| `notebooks/*.ipynb` (3), `check_stats.ipynb` | `notebooks/` (strip outputs) |
| `../snapshots/*` | stay outside both repos; document how they are made (§7) |

### 1.5 S2S repo (`robert-DL/S2S`, ~8k lines, 16 modified + many untracked files)

No `geoarches` imports (pure xarray). Classify:

| Kind | Files |
|---|---|
| Library | `utils.py` (860 lines: loaders, regrid, climatology, bias correction, velocity potential), `metrics/` (rpss, mabs, rmse, spread_skill, pit, mjo, hovmoeller, registry, base), `metric_io.py`, `plotting.py`, `main.py`, `plot.py` |
| Data prep (one-off or rarely run) | `download_ifs_hindcast.py`, `reduce_ifs_files.py`, `compute_ifs_climatology.py`, `compute_climatology.py`, `compute_stats.py`, `regrid_era5.py`, `regrid_rollouts.py`, `check_regrid.py` |
| Eval-set production | `link_eval_set.py`, `build_purely_generative_rollouts.py`, `rename_eval_results.py` |
| Diagnostics | `diagnose_bias.py`, `diagnose_lag_correlation.py`, `diagnose_spread_skill.py`, `rpss_per_date.py`, `rpss_subsets.py`, `summarize_cmp.py`, `plot_bias.py`, `animate.py`, `eof.py`, `gc_base.py` |
| Shell | `eval.sh`, `eval_levante.sh`, `plot.sh`, `plot_levante.sh`, `eval_rmm.sh`, `exc.sh`, `submit_*.sh` |
| Configs | `configs/forecasts/` has several generations (`aw-*`, `awg-*`, `cmp20-*`, `v2-*`, `m-*`); prune superseded ones; plot configs likewise |

---

## 2. Phase 0: safety net (do first, ~½ day)

1. **Don't disturb running work.**
   - The shifted S2S rollouts (jobs 29408055–82) run from `../snapshots/rollout-s2s-shift-20261201`, and Slurm copied the batch scripts when you submitted them. So refactoring the geoarches working tree is safe.
   - The H2 evaluation needs the current S2S repo and `link_eval_set.py`. Restructure S2S in a **new clone** (or wait until the H2 evaluation is done).
   - Don't delete or move `evalstore/`, `modelstore/` or `data/output/`. They stay where they are; the new code points at them through `paths.yaml`.
2. **Freeze the current state** so nothing gets lost:
   - geoarches: a branch `wip/2026-12-01` with everything committed, including untracked scripts, notes, `rollout_queue.py` and the 2.8° stats.
   - S2S: the same (its many untracked configs and scripts).
   - Tag both (`pre-refactor-2026-12-01`). This is the reference you diff against later.
3. **Record the reference numbers** the refactor must reproduce (§8.3). Example: shift test Z500 k1–3 R_mem s1_n25 = 0.143 (`evalstore/shift_test`).

Done when: both repos have a tagged commit containing every file listed in §1, and `git status` is clean on that branch.

---

## 3. Phase 1: geoarches core cleanup and merge (~2–4 days)

Goal: a reviewable branch from `main` with only core changes, split into topic commits, tested.

1. Create `core/2026-12` from `main`. For each topic in §1.1, bring the files over
   (`git checkout wip/2026-12-01 -- <paths>`), review the diff, and commit one topic at a time.
   No `scripts/` analysis files, no notes, no Slurm scripts.
2. **Review the deletions** (§1.1). Restore anything upstream code or tests still use.
3. **Fix the known core bugs** (TODO §G), each with a test:
   - G1 `forecast.py` `apply_relu`: wrong key, and `.bool` without parentheses.
   - G2 `era5.apply/invert_log_transform`: batch-dim detection breaks when the batch size equals the number of variables.
   - G3 dead NaN-mask code in the loss (decide: remove, or make it real).
   - **G5 seed reproducibility.** The same `seed` gave two different noise realizations in different processes.
     - Already ruled out: the order of TensorDict keys.
     - Plan: a test that runs `DiffusionModule.sample` noise generation (`torch.Generator(device=...)`, `manual_seed`, `normal_`) in two fresh processes and compares the tensors. If they are equal, compare the first network call. Bisect from there.
     - Until it's fixed, paired comparisons across processes need the member-0 correlation check.
4. **`sampler_shift`** (`inference/rollout.py::_setup`). Promote it to a documented option. It should ideally be a `DiffusionModule` method like `set_inference_schedule(shift, num_steps)`, so that `checkpoint_dynamics`, `denoise_bands` and the rollouts all use the same code path. Test it with the σ-grid counts in §8.2.
5. **`rollout_queue.py`**: add it, with unit tests on `tmp_path`:
   - task list (dates × members, `days_of_month`);
   - claim exclusivity (`O_EXCL`);
   - done detection with `done_suffix`;
   - stale-claim cleanup (mock `squeue`).
6. `regrid_watch.py` is **not** core; it moves to the analysis repo (§1.2). Make sure nothing in core imports it.
7. Run the existing test suite, plus the converted `test_lagged_rollout`, on CPU.
8. Merge into your fork's `main`. Decide separately which topics to offer upstream (§10).

Done when: `core/2026-12` contains only core paths, tests pass, and `pip install -e .` followed by the rollout configs works from a fresh venv. Also re-run one rollout task and compare it with an existing output (seed-identical where G5 allows).

---

## 4. Phase 2: analysis repo skeleton (~½ day)

1. Create the repo with the layout from §0 and `pyproject.toml`:
   - dependency `geoarches @ git+https://github.com/robert-DL/geoarches@<tag>`; during development use the editable install you already have (`geoarches.pth`);
   - extras: `cartopy`, `scipy`, `pandas`, `xarray`, `dask`, `matplotlib`, `hydra-core` (for s2s);
   - console scripts in `[project.scripts]` (or one `awgen` CLI with subcommands).
2. **`paths.py`** + `configs/paths.example.yaml`. One place for every root:
   - `geoarches_repo`, `modelstore`, `evalstore`, `era5_1deg`, `era5_1p5`, `pred_stores`, `s2s_rollouts`, `ifs_hindcast`, `s2s_results`.
   - Resolution order: env var → `paths.yaml` (git-ignored) → error with a helpful message.
   - Replaces the hard-coded `/work/bk1450/...`, `evalstore/...`, `data/output/s2s` found in 28 scripts, and the relative paths in S2S (`rollouts/`, `data/`, `results/`).
3. **`registry.py`** + `configs/registry.yaml`. One table of runs:
   - models: name, modelstore dir, lead (d), family (base/ft), resolution, checkpoints used, sampler settings;
   - rollout tags: model, config (cycled/lagged), sampler, years, members, path;
   - eval sets: S2S matched sets and their member lists.
   - It replaces the `FAMILIES` dicts (`eval_rollouts`, `eval_corrections`, `plot_val_overview`), the `RUNS`/`RUNS_SPEC`/`MODELS` arrays in the submit scripts, and most of `S2S/configs/forecasts/*.yaml`. Those can be **generated** from the registry, or the s2s loader reads the registry directly.
4. Pre-commit: `ruff` (format and lint), `nbstripout`; a `.gitignore` for outputs.

Done when: `python -c "import awgen_s2s, geoarches"` works, `awgen paths` prints the resolved roots, and `awgen registry list` prints the models.

---

## 5. Phase 3: shared library modules (~2–3 days)

These modules are the heart of the merge: every duplicated helper ends up in exactly one place. For each one: what to write, where the code comes from today, and the trap to watch for.

### 5.1 `variables.py`: one variable table
- Today:
  - `checkpoint_dynamics.VARIABLES` (label → group, var, level, scale);
  - `denoise_bands.VARIABLES`/`LEVEL_VARS`;
  - `eval_rollouts.FIELDS`, `eval_corrections.FIELDS`;
  - `make_*_videos.FIELDS`, `plot_corrections.FIELDS`;
  - `plot_shift_maps.UNITS/SCALE`, `compare_rollout_families.UNITS`;
  - the S2S `eval.vars` names.
- Write a frozen dataclass `Variable(label, group, name, level, plot_scale, plot_unit, ocean_only)`, plus lookup helpers (`by_label`, `levels(name)`).
- **Inconsistencies to resolve:**
  - Z500 is labelled "m" in some scripts and "gpm" in others.
  - MSLP is in Pa in some, hPa in others.
  - Q700 is scaled ×1000 to g/kg.
  - SST is ocean-only, with NaN over land.
- Test: every label maps to an existing channel of a real model config (`channel_index`).

### 5.2 `geo.py`: weights, masks and pointwise scores
- Today: `wmean`, `rms`, `pattern_corr` (checkpoint_dynamics); `rms`/`pattern_corr` (eval_corrections, xarray); `scores` (plot_residual_examples_leads, my map scripts); and pole masks written in two ways (`rows < n−2` vs `lat > −88`).
- Write: `lat_weights(lat)`, `pole_mask(lat, cutoff=-88)`, `band_mask(lat, (25, 65))`, `wmean`, `rms`, `pattern_corr(a, b, w, centered=True)`, `rms_ratio`.
- **Decide one definition of the correlation.**
  - `checkpoint_dynamics` removes the weighted global mean (centered).
  - The map titles use uncentered sums.
  - Document the choice; it changes the numbers slightly.
- Tests: corr(x, 2x) = 1; corr(x, −x) = −1; `rms_ratio(2x, x)` = 2; weights sum; the mask removes exactly the rows with lat ≤ −88.

### 5.3 `spectra.py`: zonal spectra and bands
- Today:
  - `zonal_fft`, `KMAX`, `SPEC_LAT` (checkpoint_dynamics, eval_rollouts, denoise_bands);
  - `BANDS` (denoise_bands and plot_shift_test, with slightly different labels);
  - `noise_power` (denoise_bands);
  - `band_ratio`, coherence (plot_shift_test and my scratch analysis).
- Write:
  - `zonal_fft(x)` (NaN → 0, rfft over longitude, cut at `kmax`);
  - `one_sided_weights(n_lon)` (the cₖ);
  - `band_sum(power, band)`;
  - `power_ratio`, `coherence`;
  - `white_noise_band_power(n_lat_sel, n_lon, n_samples, band)`;
  - `gaussian_r2(S_B, sigma)`.
- One `BANDS` constant with one label style (`k1-3`).
- Also check whether `geoarches.metrics.spherical_power_spectrum` can replace parts. It is spherical-harmonic and torch-based, so it is probably complementary rather than a replacement.
- Tests (CPU, synthetic):

$$
\sum_{k=0}^{N/2} c_k\,|X_k|^2 = N \sum_{j=0}^{N-1} x_j^2,
\qquad
\mathbb{E}\big[P_\varepsilon(B)\big] = n_s\,N\,\textstyle\sum\cos\varphi\,\sum_{k\in B} c_k
$$

| Symbol | Meaning |
|---|---|
| $x_j$ | Field values along one latitude circle, $j = 0 \dots N-1$ |
| $X_k$ | Real FFT coefficient at zonal wavenumber $k$ |
| $N$ | Number of longitudes (360) |
| $c_k$ | One-sided weight: 1 for $k = 0$ and $k = N/2$, otherwise 2 |
| $P_\varepsilon(B)$ | Cos-lat-weighted power of unit white noise in band $B$ |
| $n_s$ | Number of samples (dates × draws) |
| $\varphi$ | Latitude of the rows in the 25–65° band |

  Also test `gaussian_r2(S, σ = 1) = 0` and `gaussian_r2 = 0.5` at logit σ = ½ ln S.

### 5.4 `model_io.py`: loading a model and its dataset for analysis
- Today: the same pattern in `checkpoint_dynamics` and `denoise_bands`:
  - `load_module(..., ckpt_fname=)`;
  - turning the dataset config into a container and popping `filename_filter`;
  - `instantiate(..., domain=..., filename_filter=False)`;
  - `phys = invert_log_transform(denormalize(.))`;
  - `extract`;
  - two versions of `channel_index` (standard, and the 13-level extension).
- Write:
  - `load_for_analysis(model, ckpt, domain) -> (module, cfg, dataset)`;
  - `channel_index(cfg, channels="standard"|"levels")`;
  - `to_physical(dataset, td)`;
  - `extract(td, idx)`;
  - `tensor_lon(n_lon)`: the dataset rolls longitude by half the grid, so tensor column j sits at j·360/n − 180 °E. This is exactly why `fields.nc` runs from −180 to 179 while ERA5 runs from 0 to 359.
- Pitfall: the fine-tune configs keep a training `filename_filter` (2014–15) that silently removes the analysis dates. Your current code handles it; keep it in exactly one place.

### 5.5 `sampling.py`: sampler settings and seeds
- `configure_sampler(module, shift=None, num_steps=None)` should call the core method from Phase 1.4. If it has to live here instead, use `module.inference_scheduler.register_to_config(shift=s)`. **Never** construct a new `FlowMatchEulerDiscreteScheduler(shift=s)`: that also shifts `sigma_min` (last σ 0.035 at shift 6).
- `sigma_grid(shift, steps, sigma_min=1e-3)` (pure numpy) for plots and tests.
- `same_noise(a_member0, b_member0, w)`: the member-0 correlation check, used until G5 is fixed.

### 5.6 `stores.py`: readers with one schema each
- checkpoint_dynamics output: `read_spectra(root, days, sets, steps)`, `read_scores`, `read_fields`.
  - Normalize `set` to `str`: it is read back as int 2019 in some files, which is why I needed `.astype(str)` in several places.
  - Sort by `init`.
  - Concatenate chunks `_c*`.
  - Files written before 2026-12-01 have no `member1`.
- Rollout-eval corrections (`evalstore/rollout_eval_2019/corrections/...`) and S2S rollouts (`*_1p5/member_*/output_<init>T00.nc`): readers that return `(member, time, lat, lon)` DataArrays.
- ERA5 truth at the valid time.
- Test on tiny synthetic files written by a fixture.

### 5.7 `plotting/`
- `style.py`:
  - rcParams, ink and grid tokens, the categorical palette (blue `#257de0`, orange `#f47230`, aqua `#00b894`, …) used in a fixed order;
  - `title_legend(fig, title, handles)`, `spread_labels(y, gap)`.
- `maps.py`: the panel grid used by four scripts today.
  - A `MapPanel(source, kind, title)` spec;
  - `residual_grid(rows, columns, field, scale="row-98pct", mask=pole_mask)` draws Robinson projection, coastlines, a per-row colour bar, and corr/RMS-ratio titles.
  - Rows can be dates or leads, columns can be any (source, kind) pair. The four scripts become presets of 10 lines each.
- `lines.py`: spectra and ratio plots on a log-k axis with band separators.

Done when: each module has unit tests, and the duplicates in §1.2 have no remaining copies once the ports in Phase 4 are done.

---

## 6. Phase 4: port the scripts (~3–5 days)

Order (each step only uses modules that already exist):

1. `stores` readers, then the `diagnostics/singlestep.py` plots: `plot_checkpoint_dynamics`, `plot_ft_singlestep`, `plot_shift_test`, `plot_cumulative_spectra`. Reproduce the existing PNGs or CSVs (§8.3).
2. `plotting/maps.py` presets: `plot_residual_examples`, `_leads`, `plot_shift_maps`, `plot_shift_leads_maps`.
3. `experiments/checkpoint_dynamics.py`: keep the output schema stable. Add a `schema_version` attribute to `fields.nc`, and document the columns in the docstring as today.
4. `experiments/denoise_bands.py`: separate `compute` from the plots (`plot`, `plot-levels`); the Gaussian reference goes into `spectra.py`.
5. `diagnostics/rollouts.py` (`eval_rollouts` + `compare_rollout_families`), `diagnostics/corrections.py`, `diagnostics/orography.py`.
6. `videos/` (three presets in one module) and `monitor/` (four scripts in one module).

Per-script cleanup while porting:
- Replace the `sys.path.insert(...)` imports between scripts (`plot_residual_examples_leads` → `eval_rollouts`, `plot_shift_leads_maps` → `plot_shift_maps`, `regrid_watch` → S2S) with package imports.
- `plot_shift_test.py`: `--pair-with-old s6_n25 s1_n50` hard-codes the noise families of one run. Replace it with `sampling.same_noise` per date, or drop it once G5 is fixed.
- Every CLI takes paths from `paths.py` and model names from the registry, with no defaults pointing to `/work/...`.
- The CSV and NetCDF outputs of the experiments are the interface for later analyses: put the columns and dims in docstrings and check them in tests.

Done when: each ported command reproduces its reference output (§8.3), and the old script is deleted from `geoarches/scripts/`.

---

## 7. Phase 5: absorb the S2S repo (~2–3 days)

Do this in a new clone, after the H2 evaluation, or at least without touching the old checkout.

1. **Commit S2S's current state first** (Phase 0). Then import it into the analysis repo:
   - `git subtree add --prefix=src/awgen_s2s/s2s` keeps the history;
   - a plain copy is simpler, with the old repo archived.
2. **Split `utils.py`** (860 lines):
   - `s2s/loaders.py` (`S2SForecastLoader`, `S2SEnsembleForecastLoader`, `MemberDimEnsembleForecastLoader`, `ObsLoader`);
   - `s2s/regrid.py` (`conservative_regrid`, `regrid_and_convert_forecast`, `regular_grid`), shared with `pipelines/regrid_watch.py`;
   - `s2s/climatology.py`;
   - `s2s/bias_correction.py` (`LeaveOneOutBiasCorrection`);
   - `s2s/mjo` helpers (velocity potential).
3. `metrics/`, `metric_io.py`, `plotting.py` move as they are. `main.py` and `plot.py` become CLI entry points (`awgen s2s-eval`, `awgen s2s-plot`) and keep hydra with `configs/s2s/`.
4. **Fix while moving:**
   - **MABS memory:** `metrics/mabs.py::_compute_date` averages every variable and level of all members (about 4.3 GB per worker). Select `eval_vars` before `.compute()`, as RPSS and RMSE already do. Afterwards the `NWORKERS` workaround is no longer needed.
   - **Worker count:** `_default_max_workers` is tied to `SLURM_CPUS_PER_TASK`, which Slurm raises together with `--mem` (`MaxMemPerCPU` 3940 MB). Add a config key `eval.max_workers`.
   - **Paths:** the relative paths (`rollouts/`, `data/era5_1p5x1p5_daily`, `results/`) come from `paths.py`.
   - The `test_*` functions in `utils.py` (`test_velocity_potential`, `test_anomaly_computation`) move to `tests/s2s/`.
5. **Configs:**
   - generate `configs/s2s/forecasts/*.yaml` from `registry.yaml`, or let the loader take a registry eval-set name;
   - prune the superseded generations (`cmp20-*`, `v2-*`, `awg-*`) after checking which ones `RUNS.md` still cites.
6. **Eval-set production** (`link_eval_set.py`, `build_purely_generative_rollouts.py`) goes to `pipelines/`, together with `regrid_watch.py` and the S2S rollout launcher.

Done when: `awgen s2s-eval` reproduces an existing matched-set result (for example the IFS RPSS of weeks 3–4 on `m-ifs`) within the bootstrap noise, and the old S2S repo is archived.

---

## 8. Phase 6: Slurm layer, snapshots, tests and CI (~2 days)

### 8.1 Slurm
- `slurm/levante/env.sh` holds the module loads (git), the venv, `GEOARCHES`, the thread settings, and `ulimit` if needed. No `PYTHONPATH` hacks once both packages are installed.
- Thin wrappers per task type. They take the experiment parameters from env or arguments and call the CLI. Keep the documented layouts:
  - checkpoint_dynamics / denoise_bands: 2 processes per 80 GB GPU (3 run out of memory);
  - rollouts: 1 process per GPU (it saturates the GPU; 2 are about 10 % slower);
  - S2S eval: `--mem=500G` plus `eval.max_workers` around 64.
- **Snapshots:** jobs read their code when they start, so long queues need frozen code. Turn today's manual `cp -a snapshots/...` into a script, `slurm/make_snapshot.sh <name>`. It records the git commit of both repos in the snapshot (`SNAPSHOT_INFO`). An alternative is a dedicated venv per tagged version.

### 8.2 Tests (CPU, run in CI)
- `geo`, `spectra` (Parseval, white-noise power, Gaussian R²), `variables`, `paths`, `registry` parsing, `stores` round trip on fixture files, `plotting` smoke tests (Agg backend, writes a PNG), s2s metrics on tiny synthetic data.
- `sampling.sigma_grid` against the known counts:

| Shift / steps | σ > 0.95 | σ < 0.2 | Last σ > 0 |
|---|---|---|---|
| 1 / 25 | 2 | 5 | 0.001 |
| 3 / 25 | 4 | 2 | 0.003 |
| 6 / 25 | 6 | 1 | 0.006 |
| 3 / 50 | 7 | 4 | 0.003 |

- Mark the real-data tests `@pytest.mark.data` and skip them when `paths.yaml` is missing.

### 8.3 Regression numbers (data tests)
Recompute a few numbers from stored outputs and compare them with the log in `RUNS.md`:
- shift test Z500 k1–3 R_mem: s1_n25 0.143, s3_n50 0.254 (`evalstore/shift_test`);
- 5-day ft paired gain Z500 k1–9: ×1.78;
- denoising σ*: 1d-ft1418 MSLP k1–3 half_ln_S 1.183, Δ 2.000;
- corrected MSSS at 5 days ft (shift 1 / 25 → 3 / 50): Z500 +0.004 → +0.012:

$$
\mathrm{MSSS}_\infty = 1 - \frac{\mathrm{RMSE}_{\mathrm{em}}^2 - \mathrm{SSR}^2\,\mathrm{RMSE}_{\mathrm{em}}^2/(M+1)}{\mathrm{RMSE}_{\mathrm{det}}^2}
$$

| Symbol | Meaning |
|---|---|
| $\mathrm{RMSE}_{\mathrm{em}}$ | RMSE of the ensemble-mean correction against the true residual |
| $\mathrm{RMSE}_{\mathrm{det}}$ | RMSE of the deterministic forecast alone (RMS of the true residual) |
| SSR | Spread/skill ratio as stored (includes the $(M+1)/M$ factor) |
| $M$ | Ensemble size (8) |

### 8.4 CI
GitHub Actions: install CPU torch and `geoarches` at the pinned tag, run the CPU tests and ruff. Strip notebook outputs.

---

## 9. Phase 7: documentation and sharing (~1–2 days)

- **README**: purpose, install (`pip install -e .` with geoarches pinned), how to write `paths.yaml`, and a quickstart that runs one diagnostic on a small sample (e.g. `plot_shift_test` on a 2-date subset you ship or document).
- **docs/methods/**:
  - the denoising diagnostic and its Gaussian reference (from `denoise_bands_exercise.md`);
  - the sampler shift (formula, why it helps, pitfalls);
  - cycled and lagged rollouts;
  - definitions of the S2S metrics (RPSS with quintiles, MABS, spread/skill, MSSS and its ensemble-size correction), each formula with its symbol table.
- **docs/workflow.md**: train → encode det predictions → residual stats → fine-tune → single-step diagnostics → S2S rollouts (queue, regrid) → matched eval set → S2S eval → plots. For each step: command, inputs, outputs, typical cost (node-hours).
- **docs/log/**: `RUNS.md`, `TODO.md` (see the decision in §10).
- A `CITATION.cff` and a licence compatible with geoarches (BSD-3).
- Data for others: list what they need (checkpoints, prediction stores, ERA5 1° and 1.5°, IFS hindcasts) and where it can be obtained.

---

## 10. Decisions to make before or during the work

1. Name of the repo and package (`awgen-s2s` / `awgen_s2s` is a placeholder).
2. Which core topics go upstream to `INRIA/geoarches`: per-variable leads, cycled/lagged rollouts, rollout queue, sampler shift, bug fixes G1–G3. Smaller PRs per topic stand a better chance.
3. Where the training launchers live: the analysis repo `slurm/levante/train/` (recommended, because they are site-specific), or a third "experiments" repo.
4. S2S history: `git subtree` (keeps history) or a fresh copy.
5. What becomes public: the research log has internal details (job IDs, failed runs). Consider a private `docs/log/` or a separate private repo.
6. CLI style: one `awgen` command with subcommands (argparse or typer) for everything; S2S keeps hydra. Both read the same `paths.yaml` and `registry.yaml`.
7. Pin geoarches by tag (reproducible) or follow `main` (convenient).

---

## 11. Code I (Claude) wrote or changed: review it critically

| Where | What to check |
|---|---|
| `inference/rollout.py::_setup` (`sampler_shift`) | Applied once per loaded module. Calls `set_timesteps` for logging only (harmless: `sample()` sets it again). Should become a module method (Phase 1.4). |
| `submit_s2s_rollouts.sh` (`SHIFT`, `NUM_STEPS`, snapshot guard) | The guard greps for `sampler_shift` in the snapshot. That's crude; replace it with a version check. |
| `scripts/checkpoint_dynamics.py` (`--shift`, σ-grid print, `member1`) | The fields schema changed on 2026-12-01; the readers must handle old files. |
| `submit_ft1418_dynamics_shift.sh` (`MODELS`, `CONFIGS`, chunks = steps / 25) | The bash parsing of `name\|model\|step` lists. It gets replaced by registry-driven wrappers. |
| `scripts/denoise_bands.py` (your exercise code plus my fixes) | `noise_power` assumes 181×360 and the 25–65° band. Move it to `spectra.py` with parameters. |
| `scripts/plot_shift_test.py` | Hard-coded noise-family pairing (`--pair-with-old`); the palette validator was not run (no Node on Levante). |
| `scripts/plot_shift_maps.py`, `plot_shift_leads_maps.py`, `plot_residual_examples_leads.py` | Three near-copies of the map grid. The pole mask is `lat > -88` here but index-based in `plot_residual_examples`. |
| `S2S/eval_levante.sh` (`NWORKERS`) | A workaround. The real fix is MABS loading only `eval_vars` (Phase 5.4). |
| Earlier sessions: `CycledForecast`/`LaggedForecast`, `rollout_queue.py`, `regrid_watch.py`, most of the scripts in §1.2 | Read each against this plan while porting. They are the bulk of the code you're reviewing. |

---

## 12. Suggested order and checkpoints

| Week | Work | Review checkpoint |
|---|---|---|
| 1 | Phase 0, Phase 1 (core branch, deletions, G1–G3, G5 investigation, queue tests) | core branch diff + tests |
| 1–2 | Phase 2 (skeleton, paths, registry), Phase 3.1–3.4 | library API + unit tests |
| 2 | Phase 3.5–3.7, Phase 4 steps 1–2 (single-step plots, maps) | reproduced PNGs/CSVs |
| 3 | Phase 4 steps 3–6 | experiments rerun on 1–2 dates match old outputs |
| 3–4 | Phase 5 (S2S), Phase 6 (Slurm, snapshots, CI) | `s2s-eval` reproduces an IFS result |
| 4 | Phase 7 (docs, sharing) | a colleague installs it from the README |
