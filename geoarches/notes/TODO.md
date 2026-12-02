# To-do: experiments and implementation

Status 2026-11-10. Background and run details: [RUNS.md](RUNS.md).
Priority: **P1** next, **P2** soon, **P3** later or nice to have.

---

## Running now / babysitting
- [ ] 2.8° det seeds 0/2/3 → 300k (chains 28842084/85, 090/091, 093/094). Seed 1 restarted from 100k: 28867348 → 49 → 50 (`--exclude=l50018`). Seed 1 needs ~19 h; extend the chain if it hasn't reached 300k when the last job ends.
- [ ] Check `evalstore/val_metrics/det_2p8/metrics.png` against the 1° reference once all seeds reach 300k.
- [ ] After the 2.8° training: encode det pred stores (step01…) for 2.8° to train 2.8° gen models (needs 2.8° residual stats).
  - 2026-11-11: 2.8° residual stats step01/03 DONE (28908806/07, `awm-s2s-2p8-doy/stats/*_wms.nc`) with `ERA5_DIR=data/era5_2p8x2p8/full_128` (the first attempt compared against 1° ERA5 and crashed). Before the 2.8° gen chains can run, `archesweathergen-s2s-2p8-doy-overwrite.yaml` needs `n_concatenated_states: 3`, the 2.8° det models in `load_deterministic_model`, Brier quantiles on the 2.8° grid (or Brier turned off), and a dataloader with `path=data/era5_2p8x2p8/full_128`. Also fixed (by user): val/test metrics now `invert_log_transform` after `denormalize` (tp/olr were scored in log space before; their val curves are not comparable with older runs), and `apply/invert_log_transform` index the var axis as `[..., mask, :, :, :]`.
  - 2026-11-11: config fixed, 2.8° gen chains submitted (see RUNS.md). Remaining: the module config's default `residual_stats_path` (no `_wms` file exists) and `era5pred-s2s-2p8-1day-overwrite.yaml`'s default `pred_path` (`awm-s2s-2.8-doy`, should be `2p8`) are wrong; the chain overrides both.

---

- [ ] ft1418 chain (encode 29029625 → index 29030254 → train 29030255/56/57). Afterwards: checkpoint dynamics + spectra on 2019 vs base and ft1415; does large-scale (k1–9) coherence rise above ≈ 0.1?
- [ ] ft1415 vs base single-step comparison on 2014/2016 (job 29029520, `submit_ft1415_dynamics.sh` → `evalstore/checkpoint_dynamics_ft1415`).
- [ ] 2.8° ft1418 chains (lead 1/3/5 d, `submit_ft1418_2p8.sh`). Status 2026-11-16 19:00: 1 d done (20k, 29033020; the follow-up 29033022 failed harmlessly: resume at max_steps); 3 d / 5 d at 18k (29033028/36). Val 2019 (20 batches, noisy): 1 d Z500 fCRPS 21.6 → ~20.8, spread/skill 0.79 → ~0.87; 3 d / 5 d flat.
- [ ] Base vs ft1418 single-step comparison at 2.8°, 2014 + 2019 (job 29040239 after the 3 d/5 d FTs, `submit_ft1418_dynamics_2p8.sh` → `evalstore/checkpoint_dynamics_ft1418_2p8`). Exclude lat ≤ −87 in the scores (pole-row artifact).
- [ ] **2.8° south-pole row artifact** (RUNS.md item 7, cause found 2026-11-16): exclude lat ≤ −87 in `orography_scores.py` / checkpoint-dynamics scores; decide on a training fix (zero loss on the duplicated pole row, or matching target), test with a 20k FT of `awgen-s2s-2p8-doy-lead1d`. The 2.8° ft1418 chains inherit the artifact.
- [ ] ERA5 1x1 daily extension 2025–Oct 2026 via hourly CDS data (`/home/b/b383170/repositories/scripts/download_era5_hourly_daily.py`). Recipe that reproduces the existing files bit for bit (found 2026-11-17): instantaneous variables = mean of 00/06/12/18 UTC; tp = sum and ttr = mean of the 24 hourly accumulations ending 01:00…24:00; CDS grid 1.0. The daily-statistics route stalled (pressure-level queue) and its 1-hourly means of instantaneous variables would NOT have matched. Verified 2026-11-17 on all of January 2022: every variable identical (ttr within float32 rounding, 1e-7). Extension running as Slurm jobs 29054098 → 29054099 (`/home/b/b383170/repositories/scripts/submit_era5_extension.sh`, compute nodes reach the CDS); afterwards `build_era5_daily_year.py --mode assemble --year 2025` / `2026`.
- [x] ERA5 1x1 daily: 2022–2024 OLR/TP patched 2026-11-16 (job 29040277; verified: OLR complete, TP 0.0029 m/day like 2021, other variables and timestamps unchanged, originals in `era5_1x1_daily/full_backup/`). Script: `/home/b/b383170/repositories/scripts/build_era5_daily_year.py --mode patch`. Still to do: regrid 2022 at 2.8° again (`data/era5_2p8x2p8/full_128` has the old OLR gap).
- [x] ERA5 2025/2026 DONE 2026-11-18: 1° `era5_2025_valid.nc` (365 d) and `era5_2026_valid.nc` (2026-01-01…10-31, 304 d) assembled from hourly CDS data, checked against 2021, index rebuilt; 1.5° 2022–2026 regridded (stale 2022–2024 1.5° files in `era5_1p5x1p5_daily/full_backup/`). Optional cleanup: `era5_1x1_daily/full_backup` (~30 GB), `era5_1p5x1p5_daily/full_backup` (~13 GB), `cds_monthly/`. 2.8° ERA5 still ends in 2022 (only needed for 2.8° rollouts). Extend 2026 later with `download_era5_hourly_daily.py --start 2026-11` + assemble (overwrites, old file to full_backup).
- [ ] 1° depth-2 lead 3 d / 5 d ft1418 (`submit_ft1418_1deg_lead35.sh`, submitted 2026-11-17): encode step03+05 2017–2019 29058146 → index 29058147 / 29058151 → train 29058148/49/50 (3 d), 29058152/53/55 (5 d) from 200k, 20k steps, lr 1e-4. Evaluation chained: rollouts 29058156/57 (base) + 29058158/59 (ft), single-step 29058160 (`submit_ft1418_dynamics.sh`, LEADS="3 5"), analysis 29058161 → `evalstore/rollout_eval_2019/1deg-lead{3,5}d`, `evalstore/checkpoint_dynamics_ft1418/plots`.
- [ ] 1° lead 5 d ft1418 **from 40k** (better calibrated before the collapse): `modelstore/awgen-s2s-2x2-doy-depth2-lead5d-at40k` exposes only the 40k checkpoint (symlink) for load_ckpt. Train 29058350/51/52 (after index 29058151) → rollouts base@40k 29058353, ft 29058354; single-step base@40k vs ft 10k/20k 29058355 (`RUNS_SPEC`, → `evalstore/checkpoint_dynamics_ft1418_from40k`); analysis 29058356 (family `1deg-lead5d-40k`).
- [ ] **S2S held-out rollouts 2020–2025** (2026-11-18, `submit_s2s_rollouts.sh`, 64 jobs s2s-1d/3d/5d, ~760 node-h, ≤5 GPU jobs at a time → ~1 week): 1° ft1418 1 d (cycled) and 3 d / 5 d (lagged), 360 inits × 10 members × 42 d → `data/output/s2s/s2s2020-*_1p5`. Check `_queue/failed_*.txt`, `_1p5/regrid_failed.txt`, top up jobs if the queue is not empty when they end. 2025 inits run once the ERA5 2025 index is in (jobs started earlier skip them). Then: S2S evaluation vs IFS (weekly means, weeks 1–6) with the S2S repo pipeline; det and climatology baselines on the same inits (det rollouts for 2020–2025 do not exist yet, cheap).
- [ ] **IFS clean-up + matched evaluation (2026-11-20; clean-up done 4.48 → 0.34 TB; first matched evaluation done, results in RUNS.md; re-run as rollouts progress).** **Rollouts all done (2026-11-26, 360 inits × 10 members × 3 models). Full matched set rebuilt: 320 inits 2020-01-07…2025-06-01 (59/yr, 2025 to June), IFS on every date; full evaluation jobs 29284267–76, plots/summary 29284277–79 chained (afterok); 100-date results moved to `S2S/results/eval/_superseded/`.** **IFS done; the AWGen evaluations ran out of memory in MABS (RPSS of the first run saved). Cause (2026-11-30): MABS averages every variable and level of all 10 members (~4.3 GB per worker; IFS files 0.89 GB for all members), and the worker count follows the job's CPUs, which Slurm couples to memory (MaxMemPerCPU 3940 MB: 256G node → 64 workers, `--mem=500G` → 130 workers, both out of memory). Fix: `NWORKERS` in `S2S/eval_levante.sh` caps the workers; reruns without RPSS with `--mem=500G NWORKERS=64` (~275 GB): jobs 29384004–09, plots 29384010/11, summary 29384012.** Downloads complete (2020-05…2025-06 subset, 2006–2014 SST/OLR, SST climatology 2006–2014). `S2S/reduce_ifs_files.py` / `submit_ifs_reduce.sh` (job 29136318): full IFS files (2006, 2015–2020/05; 4.3 TB) → evaluation subset (t2m, slp, pr, sst, olr, u/v 200+850, z500, t850; zlib, verified), `-sfc` compressed, truncated `output_2006-12-01` re-downloaded. 2020+ subset files have no v (VPM MJO needs v200, user: skip for now). Matched set `S2S/rollouts/eval_sets/ft1418_matched` (100 inits 2020-01-07…2021-09-07 at build time; rebuild with link_eval_set.py and re-run as rollouts progress); configs `forecasts/m-*`, plots `plot_ft1418_matched[_sst].yaml`; jobs in `S2S/logs/matched_eval_jobs.txt`.
- [ ] **IFS reforecast download (2026-11-19).** The public store (planette-ifs-46-day) covers 2006-01-03 … 2025-06-01 (185 inits/year), locally only up to 2020-05-11. `S2S/submit_ifs_download.sh` (extended `S2S/download_ifs_hindcast.py`: --pressure, --start_date, --compress): SET=recent 2020-05-12…2025-06-01 into `data/ifs-s2s-hindcast` (t2m, slp, pr, sst, olr, u200/850, z500, t850; ~230 MB/date, job 29125819); SET=sst0614 SST+OLR 2006–2014 into `data/ifs-s2s-hindcast-sst-olr` (job 29125820) → out-of-sample SST climatology `data/ifs-s2s-hindcast-sst-clim-2006-2014` (job 29125824). Then: full matched evaluation 2020–2025 (as the S2S rollouts complete) with IFS on every date; IFS SST debiased with the 2006–2014 climatology.
- [ ] S2S vs IFS follow-ups (first comparison 2026-11-19, RUNS.md): (1) debias AWGen SST/T2m with a lead-dependent leave-one-out climatology like IFS (needs out-of-sample model climatology, e.g. 2021–2025 rollouts once done, leave-one-year-out); (2) IFS SST climatology from 2006–2014 (download SST for the -sfc files) so 2015–19 can be debiased out of sample; (3) ~~more 2020 dates impossible vs IFS~~ IFS store goes to 2025-06, downloaded → matched set; (4) week 4–6 RPSS depends strongly on the dates (v1 vs v2 gap, RUNS.md): report per season/year with `S2S/rpss_subsets.py` and only ΔRPSS on identical dates.
- [ ] Depth-1 OOS version: deferred until depth 2 shows a gain (no clean 1° depth-1 1-day model here; `archesW-s2s-2x2-doy-gen` checkpoints are on JUPITER).

---

## A. Variable-dependent lead / lagged correction (main new direction)

Idea: one gen model correcting at a common valid time t. Fast variables use state/prev at t−1d/t−2d and the d1 prediction. SST uses state/prev at t−5d (or 3d) and the d5 prediction.

- [ ] **A1 (P1, cheap check).**
  - Measure SST RMSE vs rollout day from the existing 1-day gen rollouts (2015–2019) and det rollouts.
  - Is the error at day 3/5 clearly above what d3/d5 + correction gives (0.31 / 0.37 K)?
  - If not, the lagged SST path has little to gain.
- [ ] **A2 (P1, inference only, no training).**
  - Composite rollout: atmosphere from the 1-day model cycle, SST at t from the 5-day model on a det strand started at t−5 (reuse the `LaggedForecast` strands).
  - Compare SST and T2m RMSE/CRPS vs day against the pure 1-day rollout.
- [ ] **A3 (P2, only if A1/A2 are positive). Joint model.** Dataloader changes:
  - Per-variable input offsets: state_v at t−L_v, prev_v at t−L_v−24h.
  - Helper `_load_per_variable(i, offsets, ...)` that loads each unique offset once and gathers channels per variable.
  - pred_state from two stores (step01 + step05), gathered per variable.
  - Generalize the `forecast_lag` check in `era5pred.py` to per variable.
  - Window bookkeeping (`__getitem__` shift, `__len__`, `compute_timestamp_bounds`, `select_from_nptime`, `iteration_hook`) via `max_past_hours` / `max_future_hours`.
- [ ] A3 normalization: per-channel diffusion target scaler mixing step01 (atmosphere) and step05 (SST) residual stats. Otherwise the SST target is scaled ~2.4× wrong.
- [ ] A3 training: keep the timestamp/day of year at t−24h, channels unchanged, so you can **fine-tune from `awgen-s2s-2x2-doy-depth2`**.
- [ ] A3 inference: rollout with 5 lagged det strands for SST plus a 1-day det step for the atmosphere. 1 gen sample + 6 det steps per day.
- [ ] A3 conditioning: only needed if the lags are randomized in training (e.g. SST lag ∈ {1,3,5}). With fixed lags a lead embedding is a constant and carries no information. Design if needed: `LeadTimeEmbedder` (TimestepEmbedder(lead) + per-variable embedding, pooled into cond_emb).

## B. Cycled / lagged inference for the n-day models
- [ ] **B1 (P1).** Evaluate the existing lagged (lead3d/5d, 2015) and cycled (lead3d/5d, 2015–2019) rollouts against the 1-day gen and det seeds:
  - RMSE/CRPS/spread-skill vs lead (weekly means)
  - RMSE by day within a cycle
  - lag-1 autocorrelation and tendency spectra vs ERA5 (incoherence between strands)
- [ ] B2 (P2). prev_source ablation: `shifted` vs `neighbour` (equal compute).
- [ ] B3 (P2). Re-run lagged/cycled with **earlier 5-day checkpoints (20–40k)**, which are better calibrated per the checkpoint dynamics.
- [ ] B4 (P3). `ClimateRollout` is not cycled yet.
- [ ] B5 (P3). `convert_trajectory_to_xarray` hardcodes `timedelta(days=i)`; fix it for non-daily or direct outputs.
- [ ] **Commit** `CycledForecast` / `LaggedForecast` / residual_path (rollout.py, configs) and the analysis scripts. They are currently uncommitted.

## C. Under-dispersion / out-of-sample residuals
- [ ] C1 (**P1**, raised 2026-11-16: in-sample det residuals carry only 0.4–0.5 of the out-of-sample large-scale (k1–9) error power, see RUNS.md item 7). Train the gen model on **out-of-sample det predictions** (k-fold det models, each trained without the years it predicts) to remove the in-sample residual gap. This is the biggest known cause.
- [ ] C2 (P2). OOD fine-tuning for the full 3/5-day models (only the 1-day and two-variable versions are done). Needs step03/05 stores for 2016.
- [ ] C3 (P3). Fine-tuning with 1978: needs a gap-safe dataset (Era5Forecast pairs by index, so a file gap gives silent wrong pairs) and a full-1978 encode domain.
- [ ] C4 (P3). Inflation as a cheap baseline.

## D. Checkpoint dynamics follow-ups
- [ ] D1 (P2). Add early checkpoints (5k, 10k) to resolve the early phase of the 5-day model. Check which checkpoints exist; they are saved every 20k, so a short re-training with denser saving may be needed.
- [ ] D2 (P3). Same analysis for the out-of-sample / FT models, and for the 2.8° gen models later.
- [ ] D3 (P3). Investigate why planetary-scale power (k < 10) is suppressed at 3/5 d. At 1 d the 2010 vs 2014 large-scale power ratio is 1.2 vs 0.4: are the det in-sample errors largest at planetary scales?

## E. Pending evaluations
- [ ] E1 (P2). Heatwave rollouts (Russia 2010, PNW 2021; ft1415, 10 members): evaluate.
- [ ] E2 (P3). Equatorial E-Pacific precipitation stripe in the correction RMS: artifact?

## F. Data fixes
- [ ] **F1 (P2).** Re-encode step07 year 1987 (corrupt), delete `step07_index.json`, recompute step07 residual stats. lead7d models trained on it are affected.

## G. Known bugs / cleanup
- [ ] G1. `lightning_modules/forecast.py` `apply_relu`: surface uses `self.apply_relu["level"]`, and `.bool` is missing its parentheses.
- [ ] G2. `era5.apply/invert_log_transform`: batch-dim detection via `shape[0] != len(mask)` is wrong if batch size == number of variables (6/7).
- [ ] G3. The loss NaN mask is dead code (the target is already `nan_to_num`'d in training_step; land SST is trained towards 0).
- [ ] G4. DataLoader worker segfaults (l50018 repeatedly, others occasionally): find the cause (netCDF/HDF5 thread safety? LRU cache in the netcdf dataset?).
- [ ] G5. Identical seeds in `checkpoint_dynamics.py` / `DiffusionModule.sample` gave two different initial-noise families across processes (shift test 2026-11-30: s1_n25/s3_n25/s3_n50 vs s6_n25/s1_n50/earlier run). State key order is deterministic; cause open. Check paired comparisons across processes via member-0 correlation until fixed.

## H. Inference σ grid (shift) follow-up (2026-12-01)
- [x] H1 (done 2026-12-01, results in RUNS.md). Shift 3 / 50 steps vs shift 1 / 25 steps for all six 1 deg models (lead 1/3/5 d, base + ft1418), 24 dates of 2019, member 1 now saved too (`checkpoint_dynamics.py`), `submit_ft1418_dynamics_shift.sh` with `MODELS` → `evalstore/shift_test_leads/{base,ft}/{s1_n25,s3_n50}/<n>-days/`: jobs 29404238 (1 d), 29404239 (3 d), 29404240 (5 d). Then: band power ratios / skill per lead and model (does the gain shrink at 1 d, where large scales are decided at lower σ?), maps with `scripts/plot_shift_maps.py` (two members), noise-family check.
- [ ] H2. S2S rollouts with shift 3 / 50 steps, ft1418 3 d + 5 d, 2020–2021. Lagged runs (29408055–82) stopped 2026-12-02 after 18 / 14 inits; replaced by the **cycled** scheme (jobs 29428413–22, TAG `s2s2020-awgen-1deg-lead{3,5}d-ft1418-cycled-s3n50`, see RUNS.md). Then: matched set (`S2S/link_eval_set.py`, IFS + 1 d ft1418 + cycled 3/5 d on the same 2020–21 dates), eval incl. RPSS (`eval_levante.sh`, `--mem=500G NWORKERS=64`), RPSS weeks 3–4 / spread-skill vs 1 d and IFS. Unshifted cycled 3/5 d baseline queued 2026-12-02 (jobs 29428459, 29428461–64, TAG `s2s2020-awgen-1deg-lead{3,5}d-ft1418-cycled`) to separate shift from lead; include it in the matched set.
