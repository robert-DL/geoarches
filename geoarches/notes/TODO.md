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
- [ ] C1 (P2). Train the gen model on **out-of-sample det predictions** (k-fold det models, each trained without the years it predicts) to remove the in-sample residual gap. This is the biggest known cause.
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
