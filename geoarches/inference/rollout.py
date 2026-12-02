"""
Code to produce long-term rollouts with ArchesWeather and ArchesWeatherGen
"""

import csv
import os
import time
from typing import Union

import hydra
import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
import xarray as xr
from omegaconf import ListConfig

from geoarches.dataloaders import era5, era5_constants, nan_util
from geoarches.lightning_modules.base_module import AvgModule, load_module
from geoarches.lightning_modules.diffusion import DiffusionModule
from geoarches.lightning_modules.forecast import ForecastModuleWithCond
from geoarches.main_hydra import collate_fn
from geoarches.utils.tensordict_utils import tensordict_apply


def _to_netcdf_atomic(xrdataset, path):
    """Writes under <path>.tmp and renames, so a file at `path` is always complete
    (e.g. for a process that regrids and deletes finished outputs while the rollout runs,
    or a rerun that skips existing ones)."""
    tmp = path + ".tmp"
    xrdataset.to_netcdf(tmp)
    os.replace(tmp, path)


class Rollout:
    """
    This class is the base class to produce rollouts with the
    geoarches suite, either forced or unforced.
    Rollouts are started at a user specified date.
    The start_date is passed to the rollout and the (derived) class
    implements the rollout methodology.

    """

    def __init__(self, dataset: era5.Era5Forecast, output_path):
        self.dataset = dataset
        self.lt = self.dataset.lead_time_hours
        self.output_path = output_path
        # True NaN mask (e.g. land for an ocean-only variable), captured once from the
        # raw initial batch before any interpolation. Model predictions never contain
        # real NaNs, so this persistent mask is what apply_nan_mask uses to reset/fill
        # those positions on every rollout step. Set in rollout() once the batch is built.
        self.nan_mask = None

        os.makedirs(output_path, exist_ok=True)

    def call_model(self, batch, init_timestamp, step):
        """Runs one forecast step, dispatching to the right calling convention
        depending on whether the underlying module is a diffusion model.

        For diffusion models, the sampling seed is derived from (member_idx,
        init_timestamp, step), so the initial noise is independent across
        members, forecast steps and initial dates, while staying reproducible
        and independent of how the dates are split across jobs.
        """
        if self.is_diffusion:
            seed = np.random.SeedSequence(
                [self.member_idx, int(init_timestamp), step]
            ).generate_state(1, dtype=np.uint64)[0]
            self.module: DiffusionModule
            return self.module.sample(
                batch,
                seed=int(seed),
                scale_input_noise=self.scale_input_noise,
                num_steps=self.num_steps,
                s_churn=self.s_churn,
            )
        return self.module(batch)

    def process_output(self, output):
        """Denormalizes model output, clips physically non-negative variables,
        and fills any remaining NaNs, in preparation for saving to disk."""

        output = self.dataset.denormalize(output)
        output = self.dataset.invert_log_transform(output)
        output = self.truncate_non_negative(output)
        output = self.apply_nan_mask(output, fill_nans=True, nan_mask=self.nan_mask)
        return output

    def apply_nan_mask(self, x, fill_nans=False, nan_mask=None):
        if fill_nans:
            x = nan_util.post_norm_interpolate_nans(x, "reset_nans", nan_mask=nan_mask)
        else:
            x = nan_util.post_norm_interpolate_nans(
                x, self.dataset.interpolate_input, nan_mask=nan_mask
            )
        return x

    def _tic(self):
        """Starts a wall-clock timer, synchronizing CUDA first so the elapsed time
        (see _toc) reflects actual GPU work rather than async kernel queuing."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.time()

    def _toc(self, start):
        """Stops a timer started with _tic() and returns the elapsed seconds."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.time() - start

    def _write_timings(self, timings, filename="timings.csv"):
        """Writes accumulated (label, duration_seconds) rollout timings to a CSV
        file in output_path, overwriting it with the full list on every call so
        a killed/crashed run still leaves the timings measured so far on disk."""
        path = os.path.join(self.output_path, filename)
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["label", "duration_seconds"])
            writer.writerows(timings)

    def truncate_non_negative(self, tdict):
        """
        Clip variables that are physically constrained to be zero or positive
        (e.g. specific humidity).

        Expects `tdict` to be in physical units (i.e. after denormalization),
        holding "surface" and/or "level" tensors with the variable dimension
        4th from last, matching the layout produced by convert_to_tensordict().
        """
        for key in ("surface", "level"):
            if key not in tdict:
                continue
            x = tdict[key]
            variables = self.dataset.variables[key]
            mask = torch.tensor(
                [v in era5_constants.non_negative_variables for v in variables],
                dtype=torch.bool,
                device=x.device,
            )
            if not mask.any():
                continue
            shape = [1] * x.dim()
            shape[-4] = mask.numel()
            tdict[key] = torch.where(mask.reshape(shape), x.clamp(min=0), x)
        return tdict

    def postprocess_state(self, output):
        """Round-trips a normalized model output through physical space
        (denormalize -> invert log -> truncate -> log -> normalize) and fills
        masked points, so it can be fed back as a model input."""
        cout = torch.clone(output)
        cout = self.dataset.invert_log_transform(self.dataset.denormalize(cout))
        cout = self.truncate_non_negative(cout)
        cout = self.dataset.apply_log_transform(cout)
        cout = self.dataset.normalize(cout)
        return self.apply_nan_mask(cout, False, nan_mask=self.nan_mask)

    def advance_batch(self, batch, output, hours=None):
        """Makes `output` the new state, valid `hours` after the current one.

        `hours` defaults to batch["lead_time_hours"], which is the *target*
        lead (e.g. 72h for a direct 3-day model), not the 24h input stride.
        """
        device = batch["state"]["level"].device
        if hours is None:
            hours = batch["lead_time_hours"].cpu().item()

        new_timestamp = batch["timestamp"].detach().cpu()[0].item() + 3600 * hours
        new_datetime = pd.to_datetime(new_timestamp, unit="s")

        # Update time to reflect the state produced by the model (output).
        batch["hour_of_day"] = torch.tensor([new_datetime.hour]).to(device)
        batch["day_of_month"] = torch.tensor([new_datetime.day]).to(device)
        batch["day_of_year"] = torch.tensor([new_datetime.dayofyear]).to(device)
        batch["month"] = torch.tensor([new_datetime.month]).to(device)
        batch["timestamp"] = torch.tensor([new_timestamp]).to(device)

        # Update conditioning
        batch["prev_state"] = torch.clone(batch["state"])
        batch["state"] = self.postprocess_state(output)

        # Forcings if applicable. load_forcings() internally looks up forcings for
        # (timestamp + lead_time_hours), so we must query it with the timestamp of
        # the state that was just produced (new_datetime) to get forcings for the
        # following step, not the ones already used as input this step.
        if "forcings" in batch.keys():
            new_forcings = self.dataset.load_forcings(new_datetime.to_numpy())
            new_forcings = self.dataset.normalize({"forcings": new_forcings})["forcings"]
            new_forcings = self.apply_nan_mask(new_forcings, False)
            new_forcings = new_forcings.unsqueeze(0).to(device)
            batch["forcings"] = new_forcings

        return batch

    def _to_nptime(self, datestring: str):
        return np.datetime64(datestring)

    @torch.no_grad()
    def rollout(self, start_datestring, end_datestring=None, freq=None, periods=None):
        """
        Method to invoke the rollout.
        args:
            start_datestring (str): Expects the start date as a string of
            the form yyyy-mm-ddThh. The str is converted into an npdatetime
            to obtain the index of the initial condition in the dataloader

        """
        assert isinstance(start_datestring, str), "start date must be provided as a string"

        start_nptime = self._to_nptime(start_datestring)
        initial_batch = self.dataset.select_from_nptime(start_nptime)

        assert (end_datestring is not None and freq is not None) or (
            freq is not None and periods is not None
        ), "Either end_datestring and freq must provided or freq and periods"

        if end_datestring is not None:
            dates = pd.date_range(start_nptime, self._to_nptime(end_datestring), freq=freq)
        elif periods is not None:
            dates = pd.date_range(start=start_nptime, periods=periods, freq=freq)

        return dates, initial_batch


class Forecast(Rollout):
    def __init__(
        self,
        module: Union[AvgModule, ForecastModuleWithCond, DiffusionModule],
        dataset: era5.Era5Forecast,
        forecast_steps: int,
        output_path,
        member_idx=0,
        scale_input_noise=1.0,
        num_steps=25,
        s_churn=0.0,
    ):
        super().__init__(dataset, output_path=output_path)
        self.module = module
        self.is_diffusion = isinstance(module, DiffusionModule)
        self.forecast_steps = forecast_steps
        self.member_idx = member_idx
        self.scale_input_noise = scale_input_noise
        self.num_steps = num_steps
        self.s_churn = s_churn

    def load_batch(self, nptime):
        """Loads the batch whose state is valid at `nptime`, on the module's device."""
        batch = collate_fn([self.dataset.select_from_nptime(nptime)])
        return {k: v.to(self.module.device) for k, v in batch.items()}

    def forecast_init(self, batch, init_timestamp):
        """Runs the forecast from `batch` and returns forecast_steps
        (normalized output, valid timestamp) pairs, one per lead_time_hours."""
        outputs = []
        while len(outputs) < self.forecast_steps:
            step = len(outputs)
            if step % 5 == 0:
                print(f"[{step}/{self.forecast_steps}]")
            batch, block = self.forecast_block(batch, init_timestamp, step)
            outputs.extend(block)
        # A block may overshoot forecast_steps (e.g. a 3-day cycle).
        return outputs[: self.forecast_steps]

    def forecast_block(self, batch, init_timestamp, step):
        """Advances the forecast by one model call.

        Returns the advanced batch and a list of (normalized output, valid
        timestamp) pairs, one per lead_time_hours. Subclasses may return
        several days per call (see CycledForecast).
        """
        output = self.call_model(batch, init_timestamp, step)
        batch = self.advance_batch(batch, output)
        return batch, [(output, batch["timestamp"])]

    def dump_preds(self, preds, init_timestamp):
        xrdataset = xr.concat(preds, dim="time")

        xrdataset = xrdataset.rename({"time": "lead_time"})

        xrdataset = xrdataset.assign_coords(
            {"lead_time": self.lt * np.arange(1, xrdataset.lead_time.size + 1)}
        )
        xrdataset = xrdataset.expand_dims(
            dim={"time": pd.to_datetime(init_timestamp.unsqueeze(0), unit="s")}, axis=0
        )

        init_datestring = pd.to_datetime(init_timestamp, unit="s").strftime("%Y-%m-%dT%H")
        _to_netcdf_atomic(xrdataset, self.output_path + f"/output_{init_datestring}.nc")

    @torch.no_grad()
    def rollout(
        self,
        start_datestring,
        end_datestring=None,
        freq=None,
        periods=None,
        days_of_month=None,
        inference_time=False,
    ):
        dates, _ = super().rollout(start_datestring, end_datestring, freq, periods)

        if days_of_month is None:
            dates = dates
        else:
            dates = dates[dates.day.isin(days_of_month)]

        preds = []
        timings = []
        for date in dates:
            batch = self.load_batch(date.to_numpy())
            self.nan_mask = batch.get("nan_mask")

            init_timestamp = batch["timestamp"].detach().cpu()[0]
            print(pd.to_datetime(init_timestamp, unit="s").strftime("%Y-%m-%dT%H"))
            print("------------------------------")
            start = self._tic() if inference_time else None
            for output, timestamp in self.forecast_init(batch, init_timestamp.item()):
                output = self.process_output(output)
                preds.append(
                    self.dataset.convert_to_xarray(output, timestamp=timestamp.detach().cpu())
                )

            # Dump and reset accumulated predictions whenever we cross a year boundary,
            # so that each output file only ever holds a single calendar year.
            self.dump_preds(
                preds,
                init_timestamp,
            )

            if inference_time:
                init_datestring = pd.to_datetime(init_timestamp, unit="s").strftime("%Y-%m-%dT%H")
                duration = self._toc(start)
                timings.append((init_datestring, duration))
                print(f"Forecast dump for {init_datestring} took {duration:.2f}s")
                self._write_timings(timings)

            preds = []

            print("------------------------------\n")

        return timings if inference_time else None


class CycledForecast(Forecast):
    """
    Forecast with a direct n-day generative model (learn_residual="pred",
    dataset.target_lead_hours = n * dataset.lead_time_hours), e.g. the
    awgen-*-lead3d models.

    Such a model is trained on (prev_state at t-24h, state at t,
    pred_state = n-step det rollout valid at t+n) -> state at t+n, so one
    rollout cycle reproduces exactly that:
        1. roll the module's det_model n steps of lead_time_hours from
           (prev_state, state) -> d_1, ..., d_n
        2. sample the generative model with pred_state=d_n -> x_n
        3. emit the n daily outputs and restart the next cycle from x_n.

    Args (on top of Forecast):
        prev_source: prev_state for the next cycle (valid at t+n-1), which
            the generative model never predicts.
            "shifted": d_{n-1} + (x_n - d_n), i.e. the det path shifted by
                the generative correction, so state - prev keeps the det
                1-day tendency (default).
            "raw": d_{n-1}, so state - prev also contains the correction jump.
        intermediate: Outputs for days 1..n-1 of a cycle.
            "det": the det rollout d_k as is.
            "ramp": d_k + k/n * (x_n - d_n), blending in the correction.
        residual_path: If set, also store the generative model's own
            output, i.e. the residual x_n - d_n of every correction (see
            residual()), to
            <residual_path>/<n>-days/member_<member_idx>/residual_<init>.nc
            with one lead_time entry per correction.
    """

    prev_sources = ("shifted", "raw")

    def __init__(
        self, *args, prev_source="shifted", intermediate="det", residual_path=None, **kwargs
    ):
        super().__init__(*args, **kwargs)
        if prev_source not in self.prev_sources:
            raise ValueError(f"Unknown prev_source: {prev_source!r}")
        if intermediate not in ("det", "ramp"):
            raise ValueError(f"Unknown intermediate: {intermediate!r}")
        if not (
            self.is_diffusion
            and self.module.learn_residual == "pred"
            and self.module.det_model is not None
        ):
            raise ValueError(
                "CycledForecast needs a DiffusionModule with learn_residual='pred' "
                "and a loaded det_model."
            )
        target_lead_hours = getattr(self.dataset, "target_lead_hours", self.lt)
        if target_lead_hours % self.lt:
            raise ValueError(
                f"target_lead_hours ({target_lead_hours}) must be a multiple of "
                f"lead_time_hours ({self.lt})."
            )
        self.n = target_lead_hours // self.lt
        self.prev_source = prev_source
        self.intermediate = intermediate
        self.residual_path = residual_path
        if residual_path is not None:
            self.residual_path = os.path.join(
                residual_path, f"{self.n}-days", f"member_{self.member_idx}"
            )
            os.makedirs(self.residual_path, exist_ok=True)
        # (residual, valid timestamp) pairs of the current init, see dump_preds().
        self.residuals = []

    def to_physical(self, x):
        """Normalized state -> physical units (denormalize, invert log), without
        the truncation/NaN filling of process_output."""
        return self.dataset.invert_log_transform(self.dataset.denormalize(torch.clone(x)))

    def residual(self, output, pred_state):
        """The generative model's output alone: its sample minus the pred_state
        it was conditioned on (sample() adds pred_state to the denoised
        residual), in physical units and with land etc. reset to NaN."""
        residual = tensordict_apply(
            torch.sub, self.to_physical(output), self.to_physical(pred_state)
        )
        return self.apply_nan_mask(residual, fill_nans=True, nan_mask=self.nan_mask)

    def forecast_block(self, batch, init_timestamp, step):
        # 1. det rollout. advance_batch() only re-assigns keys, so the shallow
        # copy leaves the cycle-start batch intact for the generative model.
        det_batch = dict(batch)
        det_states = [batch["state"]]  # d_0, d_1, ..., d_n
        for _ in range(self.n):
            output = self.module.det_model(det_batch)
            det_batch = self.advance_batch(det_batch, output, hours=self.lt)
            det_states.append(det_batch["state"])
        timestamps = [batch["timestamp"] + 3600 * self.lt * k for k in range(1, self.n + 1)]

        # 2. generative correction, conditioned on the cycle-start batch
        # (prev_state, state, day_of_year at t) exactly as in training.
        output = self.call_model(dict(batch, pred_state=det_states[-1]), init_timestamp, step)
        if self.residual_path is not None:
            self.residuals.append((self.residual(output, det_states[-1]), timestamps[-1]))
        next_batch = self.advance_batch(dict(batch), output, hours=self.n * self.lt)
        # tensordict_apply, not TensorDict arithmetic (see diffusion.py for why).
        correction = tensordict_apply(torch.sub, next_batch["state"], det_states[-1])

        # prev_state for the next cycle, valid at t + (n-1) * lead_time_hours.
        # For n=1 that is the cycle-start state itself, which is never shifted.
        if self.prev_source == "shifted" and self.n > 1:
            prev = self.postprocess_state(tensordict_apply(torch.add, det_states[-2], correction))
        else:
            prev = det_states[-2]
        next_batch["prev_state"] = prev

        # 3. daily outputs.
        outputs = []
        for k in range(1, self.n):
            state = det_states[k]
            if self.intermediate == "ramp":
                state = self.postprocess_state(
                    tensordict_apply(lambda d, c: d + c * (k / self.n), state, correction)
                )
            outputs.append((state, timestamps[k - 1]))
        outputs.append((next_batch["state"], timestamps[-1]))
        return next_batch, outputs

    def dump_preds(self, preds, init_timestamp):
        super().dump_preds(preds, init_timestamp)
        if self.residual_path is not None:
            self.dump_residuals(init_timestamp)

    def dump_residuals(self, init_timestamp):
        """Writes the residuals of the current init valid within forecast_steps
        (the last cycle may overshoot) and resets them."""
        init_timestamp = int(init_timestamp)
        residuals = [
            (residual, int(timestamp[0]))
            for residual, timestamp in self.residuals
            if int(timestamp[0]) - init_timestamp <= 3600 * self.lt * self.forecast_steps
        ]
        self.residuals = []
        if not residuals:
            return

        xrdataset = xr.concat(
            [
                self.dataset.convert_to_xarray(residual, timestamp=torch.tensor([timestamp]))
                for residual, timestamp in residuals
            ],
            dim="time",
        )
        xrdataset = xrdataset.rename({"time": "lead_time"})
        xrdataset = xrdataset.assign_coords(
            {"lead_time": [(t - init_timestamp) // 3600 for _, t in residuals]}
        )
        xrdataset = xrdataset.expand_dims(
            dim={"time": pd.to_datetime([init_timestamp], unit="s")}, axis=0
        )
        xrdataset.attrs.update(
            description="Generative correction x_n - d_n (sample minus the det "
            "pred_state it was conditioned on), physical units.",
            target_lead_hours=self.n * self.lt,
            member_idx=self.member_idx,
        )

        init_datestring = pd.to_datetime(init_timestamp, unit="s").strftime("%Y-%m-%dT%H")
        _to_netcdf_atomic(
            xrdataset, os.path.join(self.residual_path, f"residual_{init_datestring}.nc")
        )


class LaggedForecast(CycledForecast):
    """
    Lagged (staggered) version of CycledForecast, so that every forecast
    day gets a fresh generative correction instead of every n-th day.

    For an init time t0, n strands run CycledForecast cycles, strand j
    starting from the analysis at t0 - j * lead_time_hours. Strand j's
    corrections then land on days d with (d + j) % n == 0, so exactly
    one strand is corrected on each day d = 1, 2, ..., and the output
    series takes day d from that strand. Cycles are run in order of the
    day they end on, which is the same as always advancing the strand
    that is furthest behind.

    Per forecast day this costs 1 generative sample and n det steps
    (CycledForecast: 1/n samples and 1 det step).

    Args (on top of CycledForecast):
        prev_source: additionally accepts "neighbour": the next cycle's
            prev_state is the output series' previous day, i.e. the
            neighbouring strand's correction (or the analysis at t0),
            instead of the strand's own shifted det path. The two strands
            are independent samples, so state - prev is noisier.
    """

    prev_sources = ("shifted", "raw", "neighbour")

    def forecast_init(self, batch, init_timestamp):
        lt_seconds = 3600 * self.lt
        # Strand j starts from the analysis at t0 - j days.
        strands = [batch] + [
            self.load_batch(np.datetime64(int(init_timestamp) - j * lt_seconds, "s"))
            for j in range(1, self.n)
        ]
        # Latest output state by valid timestamp, used for prev_source="neighbour".
        # Seeded with the analyses, so day 1's strand gets the analysis at t0.
        latest = {int(b["timestamp"][0]): b["state"] for b in strands}

        outputs = []
        while len(outputs) < self.forecast_steps:
            j = min(range(self.n), key=lambda j: int(strands[j]["timestamp"][0]))
            # Day (relative to t0) on which this cycle's correction lands.
            # Unique across strands, so it also serves as the seed step.
            step = (int(strands[j]["timestamp"][0]) - int(init_timestamp)) // lt_seconds + self.n
            if (step - 1) % 5 == 0:
                print(f"[{step - 1}/{self.forecast_steps}]")

            next_batch, _ = self.forecast_block(strands[j], init_timestamp, step)
            valid = int(next_batch["timestamp"][0])
            if self.prev_source == "neighbour":
                next_batch["prev_state"] = latest[valid - lt_seconds]
            latest[valid] = next_batch["state"]
            latest.pop(valid - 2 * lt_seconds, None)

            strands[j] = next_batch
            outputs.append((next_batch["state"], next_batch["timestamp"]))
        return outputs


class ClimateRollout(Rollout):
    """
    Rollout class for both ArchesWeather (deterministic) and ArchesWeatherGen
    (diffusion) modules. The model calling convention differs between the two
    (a plain forward pass vs. iterative diffusion sampling), and is dispatched
    in call_model() based on the type of the passed module. Diffusion-only
    arguments (member_idx, scale_input_noise, num_steps) are ignored when
    module is not a DiffusionModule.
    """

    def __init__(
        self,
        module: Union[AvgModule, ForecastModuleWithCond, DiffusionModule],
        dataset: era5.Era5Forecast,
        output_path,
        member_idx=0,
        scale_input_noise=1.0,
        num_steps=25,
    ):
        super().__init__(dataset, output_path=output_path)
        self.module = module
        self.is_diffusion = isinstance(module, DiffusionModule)

        self.member_idx = member_idx
        self.scale_input_noise = scale_input_noise
        self.num_steps = num_steps

    def dump_preds(self, preds, year):
        print(f"Dumping data for year {year}")
        xrdataset = xr.concat(preds, dim="time")
        xrdataset.to_netcdf(self.output_path + f"/output_{year}.nc")

    @torch.no_grad()
    def rollout(
        self, start_datestring, end_datestring=None, freq=None, periods=None, inference_time=False
    ):
        dates, initial_batch = super().rollout(start_datestring, end_datestring, freq, periods)

        # Add batch dim
        initial_batch = collate_fn([initial_batch])

        # Move to correct device
        batch = {k: v.to(self.module.device) for k, v in initial_batch.items()}
        self.nan_mask = batch.get("nan_mask")

        preds = []
        preds_year = None
        timings = []
        year_start = self._tic() if inference_time else None
        init_timestamp = batch["timestamp"].detach().cpu()[0].item()
        for step, _ in enumerate(dates):
            output = self.call_model(batch, init_timestamp, step)
            batch = self.advance_batch(batch, output)

            output = self.process_output(output)
            timestamp = batch["timestamp"].detach().cpu()
            year = pd.to_datetime(timestamp[0].item(), unit="s").year

            # Dump and reset accumulated predictions whenever we cross a year boundary,
            # so that each output file only ever holds a single calendar year.
            if preds_year is not None and year != preds_year and len(preds) > 0:
                self.dump_preds(preds, preds_year)
                if inference_time:
                    duration = self._toc(year_start)
                    timings.append((preds_year, duration))
                    print(f"Year {preds_year} rollout took {duration:.2f}s")
                    self._write_timings(timings)
                    year_start = self._tic()
                preds = []

            preds_year = year
            preds.append(
                self.dataset.convert_to_xarray(
                    self.apply_nan_mask(output, True, nan_mask=self.nan_mask), timestamp=timestamp
                )
            )

        if len(preds) > 0:
            self.dump_preds(preds, preds_year)
            if inference_time:
                duration = self._toc(year_start)
                timings.append((preds_year, duration))
                print(f"Year {preds_year} rollout took {duration:.2f}s")
                self._write_timings(timings)

        return timings if inference_time else None


def _setup(cfg, modelpath, device="auto"):
    # Load model(s)
    # Optional cfg.ckpt_fname picks a checkpoint under checkpoints/ (default: the newest).
    module, mod_cfg = load_module(
        modelpath, device=device, return_config=True, ckpt_fname=cfg.get("ckpt_fname")
    )
    # Optional cfg.sampler_shift: shift s of the inference sigma grid of a diffusion model
    # (diffusers FlowMatchEulerDiscreteScheduler: logit sigma -> logit sigma + ln s, i.e.
    # more Euler steps at high noise). Set via register_to_config, not a new scheduler, so
    # sigma_min is not shifted as well; the training noise_scheduler is untouched.
    shift = cfg.get("sampler_shift")
    if shift is not None and hasattr(module, "inference_scheduler"):
        module.inference_scheduler.register_to_config(shift=float(shift))
        sched = module.inference_scheduler
        sched.set_timesteps(cfg.rollout.get("num_steps") or module.cfg.inference.num_steps)
        print(
            f"sampler shift {sched.config.shift}: sigmas {np.round(sched.sigmas.numpy(), 4).tolist()}"
        )

    # Generative models are trained on precomputed deterministic predictions
    # (pred_path), but those only exist for the training period and are never
    # advanced by advance_batch(). Drop them so the module computes pred_state
    # with its own det_model at every rollout step.
    dataset_kwargs = {}
    if "pred_path" in mod_cfg.dataloader.dataset:
        dataset_kwargs["pred_path"] = None
    # A training filename_filter (e.g. an OOD fine-tune on 2014-2015) would
    # override rollout_domain; select the files by rollout_domain only.
    if mod_cfg.dataloader.dataset.get("filename_filter") is not None:
        dataset_kwargs["filename_filter"] = None

    dataset = hydra.utils.instantiate(
        mod_cfg.dataloader.dataset,
        mod_cfg.stats,
        domain=cfg.rollout_domain,
        **dataset_kwargs,
    )

    return module, dataset


def _as_list(modelpaths):
    if isinstance(modelpaths, (list, ListConfig)):
        return list(modelpaths)
    return [modelpaths]


def _rollout_members(cfg, module, dataset, modelpath, rank, world_size):
    """Runs the rollout(s) assigned to this process/rank.

    If "cfg.modelpaths" holds several paths, `modelpath` is one of several
    independently trained models and this runs a single rollout for it
    ("member_idx" is irrelevant here since it isn't the same model sampled
    with different seeds).

    Otherwise "modelpath" is a single model. For a diffusion model, the
    ensemble size is "cfg.num_members", generated by sampling the same model
    with different seeds and not by GPU count (see Rollout.call_model for how
    the seed is derived from the member index). Members are spread round-robin
    across the "world_size" processes: this process handles members "rank",
    "rank + world_size", "rank + 2*world_size", ..., so "num_members" need
    not equal, or be a multiple of, the number of processes/GPUs in use.
    "cfg.first_member" (default 0) offsets all member indices, so an
    existing ensemble can be extended later, e.g. first_member=4 with
    num_members=4 produces members 4-7.
    """
    is_ensemble = len(_as_list(cfg.modelpaths)) > 1

    if is_ensemble:
        suffix = os.path.basename(str(modelpath).rstrip("/"))
        member_suffix_pairs = [(rank, suffix)]
    else:
        num_members = cfg.get("num_members", 1)
        first_member = cfg.get("first_member", 0)
        member_suffix_pairs = [
            (member_idx, f"member_{member_idx}" if num_members > 1 else None)
            for member_idx in range(first_member + rank, first_member + num_members, world_size)
        ]

    for member_idx, suffix in member_suffix_pairs:
        # Keep each process' outputs separate so parallel/sequential runs
        # don't overwrite each other: one output dir per model when running
        # distinct models, one per member when sampling the same (diffusion)
        # model repeatedly.
        output_path = (
            os.path.join(os.path.dirname(cfg.rollout.output_path.rstrip("/")), suffix)
            if suffix is not None
            else cfg.rollout.output_path
        )

        rollout_op = hydra.utils.instantiate(
            cfg.rollout, module, dataset, output_path=output_path, member_idx=member_idx
        )
        rollout_op.rollout(**cfg.rollout_kwargs)


def multiprocess(rank, world_size, cfg):
    """Runs the rollout(s) assigned to this process, pinned to a single GPU (`rank`)."""
    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"

    modelpaths = _as_list(cfg.modelpaths)
    modelpath = modelpaths[rank] if len(modelpaths) > 1 else modelpaths[0]

    module, dataset = _setup(cfg, modelpath, device=device)
    _rollout_members(cfg, module, dataset, modelpath, rank, world_size)


@hydra.main(config_path="../configs", config_name="rollout_archesweathergen")
def main(cfg):
    ngpus = torch.cuda.device_count()
    modelpaths = _as_list(cfg.modelpaths)
    num_members = cfg.get("num_members", 1)

    if len(modelpaths) > 1:
        # One distinct model per GPU.
        nprocs = len(modelpaths)
    elif ngpus > 1:
        # Single (e.g. diffusion) model: spread cfg.num_members seeded
        # ensemble members across as many GPUs as are useful.
        nprocs = min(num_members, ngpus)
    else:
        nprocs = 1

    if nprocs > 1:
        assert nprocs <= ngpus, (
            f"Requested {nprocs} process(es) but only {ngpus} GPU(s) are visible."
        )
        mp.spawn(multiprocess, args=(nprocs, cfg), nprocs=nprocs)
        return

    module, dataset = _setup(cfg, modelpaths[0])
    _rollout_members(cfg, module, dataset, modelpaths[0], rank=0, world_size=1)


if __name__ == "__main__":
    main()
