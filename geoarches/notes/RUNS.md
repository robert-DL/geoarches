# S2S ArchesWeather / ArchesWeatherGen: runs, data and findings

Status as of 2026-11-10, branch `dev-research`. Paths are relative to
`repositories/geoarches/geoarches/` unless absolute.

---

## 1. Infrastructure and conventions

### Cluster (Levante, DKRZ)
- GPU accounts: `bk1450_gpu` and `ab0995_gpu`, at most **5 running jobs** per account. Keep 1 GPU node free for experiments.
- `gpu` partition: 12 h limit, nodes with 4× A100. Use `--constraint=a100_80`: depth-2 generative models run out of memory on the 40 GB nodes.
- **Login node:** long CPU jobs are killed (exit 137 at the memory/CPU cap). Run tests on a GPU node.
- `/tmp` and the scratchpad are node-local and not visible from compute nodes.
- `git` is not on `PATH` in plain shells. Use `/sw/spack-levante/git-2.31.1-25ve7r/bin/git`.
- **Node l50018:** DataLoader workers segfault there repeatedly (2.8° seed 1 crashed 3× on 2026-11-09/10). Submit with `--exclude=l50018`.
- **Transient DataLoader segfaults** also happen elsewhere (zsnorm-prio-lead3d at 180k). The chains resume automatically from the last checkpoint.

### Submit scripts
| Script | Purpose | Notes |
|---|---|---|
| `submit_det.sh SEED MODULE DATALOADER STATS [overrides]` | Deterministic and generative training, 1 exclusive 4-GPU node | Trains from a **git worktree of HEAD**, so code changes must be committed first. `*overwrite.yaml` configs are copied in. Job name → `++name`. Resumes automatically from the last checkpoint in `modelstore/<name>`. |
| `submit_archesweathergen_chains.sh` | Chains of generative training jobs (`afterany`) | Env: `NUM_JOBS`, `DATALOADER`, `STATS`, `AFTER_JOB`. Per-family entries with an optional 5th STATS field. |
| `submit_rollout.sh` | Rollouts | Env: `ROLLOUT_CONFIG`, `MODEL` (Gen/Det), `EXTRA_OVERRIDES`, `NUM_MEMBERS`, `CODE_SNAPSHOT` (frozen code dir prepended to PYTHONPATH). Without a snapshot it runs from the working tree. |
| `submit_eval_corrections.sh` | Regrid + `scripts/eval_corrections.py` | Env: `DAYS`, `TAG`, `ROOT`, `DET_DIR` |
| `submit_residual_stats.sh` | Residual statistics per pred step | → `data/output/preds/awm-s2s-2x2-doy/stats/*_stepNN_residual_stats_1979-2013.nc` |
| `encode_dataset.sh` | Store deterministic predictions (`stepNN`) | Env: `YEARS`. **Delete `stepNN_index.json` after (re-)encoding**: the index is cached and never rebuilt. |
| `submit_checkpoint_dynamics.sh` | Checkpoint learning-dynamics analysis | Env: `OUT`, `STEPS`, `MEMBERS`, `NCHUNK`, `ONLY`. Max 2 processes per 80 GB GPU. |
| `submit_regrid_2p8.sh` | 2.8° longitude regridding (CPU) | |

### Code gotchas
- `load_module` / `init_from_ckpt`: `ckpt_fname` matches substrings. Use the full name `checkpoint_global_step=20000.ckpt`; a bare `20000` also matches `200000`.
- `Era5ForecastWithPrediction.select_from_nptime(t)` returns the sample whose state is at `t` (no shift).
- Domains: `aimip_train` 1979–2013; `aimip_val` 2014 (the training validation set); `aimip_trainval` 1979-01-02 … 2014-12-31.
- `DiffusionModule.loss()` takes a mean per key (surface mean + level mean), so each *variable* gets weight w_v / Σw.
- Pre-commit hooks (ruff, ruff-format) modify files and abort the first commit attempt. Re-add and commit again.
- Inference det rollouts must reproduce `encode_dataset` exactly: AvgModule of `archesW-s2s-2x2-doy-0..3`, then per step denorm → invert log → truncate → `_fill_land_points` → renorm.

### Uncommitted code (working tree, 2026-11-10)
- Modified: `dataloaders/era5pred.py`, `inference/encode_dataset.py`, `inference/rollout.py` (CycledForecast, LaggedForecast, residual_path), `lightning_modules/forecast.py`, `utils/logger.py`.
- Untracked:
  - `configs/rollout_awgen_lead_{corrections,cycled,lagged}.yaml`
  - all analysis scripts under `scripts/` (see §7)
- Frozen snapshots used by rollouts: `../snapshots/rollout-lagged-20261019`, `../snapshots/rollout-ft1415-20261023`.

---

## 2. Data

| Data | Path | Notes |
|---|---|---|
| ERA5 daily 1° | `data/era5_1x1_daily/full/` | 181×360. Variables: surface u10, v10, T2m, SST, MSLP, tp, olr; levels Z, U, V, T, Q, W (13 levels). tp and olr are log-transformed. |
| ERA5 daily 2.8° | `data/era5_2p8x2p8/full/` (lon 129) → `data/era5_2p8x2p8/full_128/` | Regridded to 65×128 (2.8125°) with `scripts/regrid_lon_periodic.py`, because the encoder needs an even lon count. 45 years, 1978–2022, validated. |
| 2.8° stats | `stats/daily_norm_stats_w_log_2p8.nc`, `stats/archesweather_constant_masks_2p8.pt` | Configs `*-2p8-overwrite.yaml` (module, dataloader, stats) |
| Det prediction stores | `data/output/preds/awm-s2s-2x2-doy/step01 … step07` | AvgModule of `archesW-s2s-2x2-doy-0..3`. Indexed by valid time. Steps 1–6 are clean. **step07 year 1987 is CORRUPT** (197/365 days; Z500 RMSE ~39800), so the step07 residual stats and lead7d training are affected. step01 also covers 2016 (fine-tuning val). |
| Residual stats | `data/output/preds/awm-s2s-2x2-doy/stats/` | Per step, incl. `_wms` (lat-weighted mean of r², for zsnorm) |
| Det baseline 2010 | `data/output/s2s/det-2010/` | |

---

## 3. Deterministic models (ArchesWeather-M, `ForecastModuleWithCond`, depth multiplier 2, day-of-year conditioning)

| Run | Grid | Steps | Status |
|---|---|---|---|
| `archesW-s2s-2x2-doy-{0..3}` | 1° | 300k | Done. **The deterministic base for all generative models** (averaged → awm-s2s-2x2-doy stores) |
| `archesW-s2s-2x2-cp-doy-{0..3}` | 1° | 300k | Done (seed 2 keeps all checkpoints). cp variant; its gen counterparts are `awgen-*-cp-*` (pred store `awm-s2s-2x2-cp-doy-013`) |
| `archesW-s2s-2p8-doy-{0..3}` | 2.8° | → 300k | **Running** (started 2026-11-09). ~2.9 steps/s on 4 GPUs (~29 h total). Seeds 0/2/3 at 220k checkpoint (~226k steps). Seed 1 at 100k after 3 segfaults on l50018, **restarted 2026-11-10** as chain 28867348 → 49 → 50 (excluding l50018). Module tensor_size [8,32,64], img_size [13,65,128]. |

2.8° monitoring: `scripts/monitor_det_training.py` (background, on another login node) writes
`evalstore/val_metrics/det_2p8/{summary.log,metrics.png}` every 10 min, with the 1° run
`archesW-s2s-2x2-cp-doy-2` as reference. It stops when all seeds reach 300k or no job is left.
At ~226k (val, 24 h): Z500 ≈ 52 m, T850 ≈ 0.46 K, T2m ≈ 0.39 K. Values are only roughly comparable to 1°.

---

## 4. Generative models (`DiffusionModule`, flow matching on the residual ERA5 − det pred)

All are 1° and day-of-year conditioned, with pred from `awm-s2s-2x2-doy/stepNN`, unless noted.

| Run | Lead | Last ckpt | Variant / purpose | Key result |
|---|---|---|---|---|
| `awgen-s2s-2x2-doy-depth2` | 1 d | 220k | Baseline 1-day, depth 2 | Amplitude ≈1 in-sample; val spread/skill Z500 ~0.70 |
| `awgen-s2s-2x2-doy-depth2-lead{3,5,7}d` | 3/5/7 d | 200k | Direct n-day target (`target_lead_hours`) | Under-dispersed (val spread/skill Z500 0.48/0.38 at 200k). Spread decays with training while CRPS stays flat. lead7d affected by the corrupt step07 1987. |
| `awgen-s2s-2x2-doy-depth2-ft1415` | 1 d | 5k | OOD fine-tuning on 2014–15 (lr 3e-5), val 2016; `-ft1415-lr0` is the lr=0 reference | Val 2016 Z500 spread/skill 0.70 → 0.77, fCRPS 19.4 → 19.0 (flat after 1k) |
| `awgen-s2s-2x2-doy-wo-sst-lead{1,3,5}d` | | deleted (stopped ~83k) | Without SST, depth 1 | == with-SST depth 2, so SST and depth are not the cause of under-dispersion |
| `awgen-s2s-2x2-doy-stdnorm-lead{1,3,5}d` | | 100k | std instead of diff_std target scaler, depth 1 | Not better; slightly worse at 3/5 d |
| `awgen-s2s-2x2-doy-z500t850-lead{3,5}d` | | 160k / 180k | Only Z500 and T850 corrected (`mask_variables`) | Best at the first step (amplitude Z500 0.70 vs 0.43 full), but the **ensemble collapses in rollouts**, so unsuitable for S2S |
| `awgen-s2s-2x2-doy-z500t850-lead{3,5}d-ft1415` | | 3k | OOD fine-tuning of the above | 2017: amplitude Z500 3d 0.74 → 0.84, 5d 0.70 → 0.75 |
| `awgen-s2s-2x2-doy-zsnorm-lead3d`, `-zsnorm-prio-lead{3,5}d` | | 200k | Zero-skill per-variable loss normalization (a09fd71) | **No measurable change** (3d spread/skill Z500 0.485/0.480 vs 0.482) |
| `awgen-2x2-doy-cp-depth2`, `awgen-s2s-2x2-cp-doy-200k` | 1 d | 200k | cp-variant gen models | |
| `awgen-s2s-2p8-doy-lead{1,3,5}d` | 1/3/5 d | → 200k | 2.8° gen, depth 1, det `archesW-s2s-2p8-doy-*`, pred store `awm-s2s-2p8-doy`, Brier quantiles `stats/era5-quantiles-2012_2017_s2s_2p8_daily.nc`. **Queued 2026-11-11**: chains 28911848→49→28912008→09 (1d), 28911850→51→28912010→11 (3d), after quantiles job 28911764; 5d: 28912547→48→49 after step05 residual stats 28912546. First runs with metrics in physical units for tp/olr. Monitored by `scripts/monitor_gen_training.py` (PID 561035 on levante2, started 2026-11-11) → `evalstore/val_metrics/gen_2p8/{summary.log,metrics.png}` every 10 min. | |

---

## 5. Rollouts (`data/output/s2s/`, `_1p5` = regridded to 1.5° for evaluation)

| Output | What |
|---|---|
| `archesW-s2s-2x2-{,cp-}doy-{0..3}_1p5` | Det seed rollouts (baseline) |
| `awgen-s2s-2x2-doy-depth2[_1p5]` | 1-day gen S2S rollouts. 2015–2019 (members 0–7), plus 2020, 2021 (53 inits) and 2022 (45 inits) |
| `awgen-s2s-2x2-doy-depth2-ft1415` | FT rollouts for 2017, 2019, 2021 (complete); the rest was cancelled |
| `awgen-s2s-2x2-doy-depth2-ft1415-heatwaves` | 10 members, 42 d, weekly inits 1–5 weeks before the peak: Russia 2010 (07-29), PNW 2021 (06-28). **Not yet evaluated.** |
| `awgen-s2s-2x2-doy-depth2-lead5d-cycled_1p5`, `-lead3d-cycled` | CycledForecast, 2015–2019, days 1/7/13/19/25, 4 members, 42 d |
| `awgen-s2s-2x2-doy-depth2-lead{3,5}d-lagged` | LaggedForecast, 2015, prev_source=shifted. lead7d: Jan 2015 only (cancelled). **Evaluation vs 1-day gen and det not yet done/recorded.** |
| `*-corrections[-2010/-2017]` | Correction-field rollouts (residual_path) for eval_corrections |

Cost model: 1 gen sample ≈ 15 s per GPU; 1 det day (4 models) ≈ 3 s. A lagged run costs 1 gen + n det per day.

---

## 6. Key findings (chronological)

1. **2026-10-21, in-sample effect.** The det models are in-sample before 2014: Z500 1-day det RMSE is 2.9 m in 2010 vs 4.0 m in 2015. The gen model learns the in-sample residual size, so it is under-dispersed out of sample. 2010 amplitude ratio: 1d ≈ 0.99, 3d 0.6–0.87, 5d 0.42–0.65.
2. **Correlation of the gen correction with the truth residual is ≈ 0 except SST.** There is no memorization (2010 ≈ 2015).
3. **SST and depth are not the cause** of the under-dispersion (wo-sst runs). The std scaler doesn't help. Zero-skill loss normalization doesn't help.
4. **Correcting only Z500/T850** restores the first-step amplitude, but the ensemble collapses in rollouts (perturbations are dynamically inconsistent and damped by the det model).
5. **OOD fine-tuning** on 2014–15 raises the amplitude (spread/skill +0.07–0.10) at a small cost.
6. **Normalization audit (2026-11-05).**
   - The pipeline is correct; the round trip is exact.
   - Diffusion target std in training years is only 0.73–0.88 for the atmosphere (SST 0.75 vs 1.46 out of sample at 1 d).
   - Latent bug: `apply/invert_log_transform` detects the batch dim via `shape[0] != len(mask)`, which is wrong when batch size == number of variables (6/7).
7. **Checkpoint learning dynamics (2026-11-10)**, `evalstore/checkpoint_dynamics_24d`, 24 train (2010) + 24 val (2014) dates, ckpts 20k–200k, 8 members:
   - **1 d:** slow, steady learning, still improving at 200k. A train/val gap opens (Z500 corr 0.15 vs 0.11). SST has no learnable 1-day signal (skill ≤ 0).
   - **3 d:** the gain is complete by ~40k, flat afterwards; amplitude decreases slowly.
   - **5 d:** circulation variables (Z500, U850, T850) peak at **20–40k**, then the amplitude halves (Z500 0.62 → 0.34) without a correlation gain. Slow variables keep learning: SST MSE skill 0.17 → 0.34, Q700 0.08 → 0.14.
   - Spectra: the correlation sits at synoptic scales (k > 10). Planetary scales (k < 10) have ≈ 0 correlation and strongly suppressed power at 3/5 d (0.1–0.3), which shrinks further with training.
   - Absolute one-step SST error at t: d1 0.18 K (d1 + corr 0.195) vs d5 + corr 0.37 K. **A lagged SST correction pays off only within rollouts, if at all.**
   - 5-day checkpoints at 20–40k may be better calibrated generators for the dynamics than 200k.
   - **Orography (U/V/T850, Z500 below ground):** the largest per-point skill sits over the Andes, Rockies and Tibet. 1 d V850 skill reaches 0.35–0.5 there (0.06 on flat/ocean), 3 d 0.2–0.45, 5 d 0.13–0.25, and it rises with training at every lead. A fixed per-point bias explains only 3–6 % of the det MSE there (≈ chance), so the correction depends on the day's state. It is likely a fix to how ERA5 extrapolates values below ground, so mask these points when judging meteorological skill.
   - **Orography classes (2026-11-16, `scripts/orography_scores.py`, job 29028709 → `evalstore/checkpoint_dynamics_24d/orography/`).** Points are classed by ERA5 p_s at the valid date: above / near (within 50 hPa) / below. At 850 hPa about 92 / 3 / 5 % of the weight.
     - 1 d, val, 200k: U/V850 skill is 0.21/0.26 near and 0.20/0.23 below ground, against 0.06/0.07 above. At 20k all classes are ≈ 0.
     - 3 d is the same pattern, about half as strong. At 5 d the classes no longer differ (≈ 0.05).
     - MSLP skill at 1 d: 0.16–0.18 over land above 500 m vs 0.04 over ocean.
     - SST at 5 d (0.36) is not tied to orography.
     - The below-ground extrapolation hypothesis does not hold: the det inconsistency (T vs. surface-extrapolated T, wind vs. lowest above-ground wind) has corr ≤ 0.09 with r and ≤ 0.11 with g, while corr(g, r) there is 0.23–0.46 at 1 d. The model corrects something terrain-related, but not that extrapolation.
   - Gotcha: model tensors are longitude-rolled by half the grid (`Era5Dataset.convert_to_tensordict`), so column j lies at j·360/n − 180. The same holds for `stats/archesweather_constant_masks_*.pt`. `fields*.nc` was fixed on 2026-11-10.

---

## 7. Analysis scripts (`scripts/`, mostly uncommitted)

| Script | Output |
|---|---|
| `checkpoint_dynamics.py` / `plot_checkpoint_dynamics.py` | `evalstore/checkpoint_dynamics[_24d]/{1,3,5}-days/{scores,spectra}*.csv, fields*.nc, plots/` |
| `eval_corrections.py`, `plot_corrections.py` | `evalstore/corrections/<family>/` (first-step correction vs truth, RMSE vs lead) |
| `plot_val_metrics.py`, `plot_val_overview.py` | `evalstore/val_metrics/*.png` (training validation curves) |
| `monitor_det_training.py` | `evalstore/val_metrics/det_2p8/` |
| `monitor_gen_training.py` | `evalstore/val_metrics/gen_2p8/` (2.8° gen lead1d/3d, refs 1° wo-sst-lead1d / zsnorm-lead3d / wo-sst-lead5d; no refs for TP/OLR) |
| `check_normalization.py`, `compare_state_scaler.py` | `evalstore/normalization/` |
| `regrid_lon_periodic.py` | 2.8° longitude regridding |
