"""ERA5 + deterministic predictions with a lead time per variable.

Each variable v has its own lead L_v. Its diffusion target is ERA5 minus the
deterministic prediction from the store "step{L_v / lead_time_hours}", so slow
variables (SST, sea ice) can be corrected from a 5-day prediction while the
atmosphere is corrected from the 1-day prediction.

Time layout relative to the sample timestamp t_s (batch["timestamp"]), with
D = lead_time_hours and P = prev_offset_hours:

time_anchor="valid" (default): one common valid time T = t_s + D.
    next_state_v   at T
    state_v        at T - L_v
    prev_state_v   at T - L_v - P
    pred_state_v   at T, from step(L_v / D), i.e. the det run started at T - L_v
  The output is a full state at T, so the model still fits a daily rollout. A
  variable with the base lead (L_v = D) is laid out as in Era5ForecastWithPrediction,
  and t_s is its state time, so day_of_year conditioning means the same as there.

time_anchor="init": one common initial time t_s.
    state_v, prev_state_v   at t_s, t_s - P
    next_state_v            at t_s + L_v
    pred_state_v            at t_s + L_v, from step(L_v / D)
  The output mixes valid times, so it can't be rolled out autoregressively.

future_states[k] (k = 0 .. multistep - 1) is next_state shifted by k * D.

Times are looked up by timestamp, not by index offset, so a sample is only kept
if every time it needs exists in the ERA5 files and in each prediction store.
"""

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr

from geoarches.dataloaders import era5, nan_util, netcdf
from geoarches.utils import variable_lead as vl
from geoarches.utils.tensordict_utils import tensordict_apply

_HOUR = 3600


def _to_seconds(t) -> int:
    return int(np.datetime64(t, "s").astype(np.int64))


class _SubsetReadMixin:
    """Lets a dataset read only some variables at an index.

    xarray reads lazily, so replacing the unneeded variables by zeros before
    convert_to_tensordict skips their disk reads (a lagged SST time then reads one
    2-D field instead of the full ~20 MB state). The result keeps the full variable
    layout and goes through the unchanged pipeline; the skipped variables are zero
    and must not be used.
    """

    _read_only = None

    def read(self, i, names, **kwargs):
        all_names = {v for vs in self.variables.values() for v in vs}
        self._read_only = None if all_names <= set(names) else set(names)
        try:
            return netcdf.XarrayDataset.__getitem__(self, i, **kwargs)
        finally:
            self._read_only = None

    def convert_to_tensordict(self, xr_dataset, debug=False):
        if self._read_only is not None:
            skipped = [v for vs in self.variables.values() for v in vs if v not in self._read_only]
            # Built from shape/dims only: xr.zeros_like would load the variable.
            xr_dataset = xr_dataset.assign(
                {
                    v: xr.DataArray(
                        np.zeros(xr_dataset[v].shape, dtype=np.float32),
                        dims=xr_dataset[v].dims,
                        coords=xr_dataset[v].coords,
                    )
                    for v in skipped
                }
            )
        return super().convert_to_tensordict(xr_dataset, debug=debug)


class _PredStore(_SubsetReadMixin, era5.Era5Dataset):
    pass


class Era5ForecastVariableLead(_SubsetReadMixin, era5.Era5Forecast):
    def __init__(
        self,
        stats_cfg,
        path: str = "data/era5_240/full/",
        pred_path: str | None = None,
        domain: str = "train",
        filename_filter=None,
        lead_time_hours: int = 24,
        variable_lead_hours: dict | None = None,
        lead_sampling: str = "joint",
        time_anchor: str = "valid",
        prev_offset_hours: int | None = None,
        load_prev: bool = True,
        multistep: int = 1,
        variables=None,
        dimension_indexers=era5.default_dimension_indexers,
        pred_dimension_indexers=None,
        interpolate_input: nan_util.NanInterpolationMethod | None = None,
        interpolate_target: nan_util.NanInterpolationMethod | None = None,
        timedelta_hours: int | None = None,
        load_clim: bool = False,
        switch_recent_data_after_steps: int | None = None,
        load_hard_neg: bool = False,  # unused, accepted so era5pred configs can be reused
        **kwargs,
    ):
        """
        Args:
            pred_path: Prediction store, with a "{step}" field when variables use
                different leads, e.g. ".../awm-s2s-2x2-doy/step{step:02d}". step is
                lead / lead_time_hours. A plain path must end in the matching stepNN.
            lead_time_hours: Base lead D: the lead of every variable not listed in
                variable_lead_hours, the rollout stride, and the stride of future_states.
            variable_lead_hours: {variable name: lead hours or list of candidate leads},
                see geoarches.utils.variable_lead. Candidates are drawn per sample.
            lead_sampling: "joint" (one draw shared by all variables with candidate
                lists, which must have equal length) or "independent".
            time_anchor: "valid" or "init", see the module docstring.
            prev_offset_hours: Time between state_v and prev_state_v. Defaults to
                lead_time_hours, which matches the det model's prev input.
            Other args: see Era5Forecast and Era5ForecastWithPrediction.
        """
        if time_anchor not in ("valid", "init"):
            raise ValueError(f"time_anchor must be 'valid' or 'init', got {time_anchor}.")
        if load_clim or switch_recent_data_after_steps is not None:
            raise NotImplementedError(
                "load_clim and switch_recent_data_after_steps are not supported."
            )
        if "target_lead_hours" in kwargs:
            raise ValueError(
                "Set per-variable leads with variable_lead_hours, not target_lead_hours."
            )
        if pred_path is None:
            raise ValueError("pred_path is required: the residual target needs det predictions.")

        timedelta_hours = timedelta_hours or era5.domain_time_info[domain].timedelta
        super().__init__(
            stats_cfg=stats_cfg,
            path=path,
            domain=domain,
            filename_filter=filename_filter,
            timedelta_hours=timedelta_hours,
            variables=variables,
            dimension_indexers=dimension_indexers,
            lead_time_hours=lead_time_hours,
            multistep=multistep,
            load_prev=load_prev,
            interpolate_input=interpolate_input,
            interpolate_target=interpolate_target,
            set_timestamp_bounds=False,  # set below, from the per-variable offsets
            **kwargs,
        )
        self.variables = {k: list(v) for k, v in self.variables.items()}
        self.time_anchor = time_anchor
        self.prev_offset_hours = (
            lead_time_hours if prev_offset_hours is None else prev_offset_hours
        )
        self.lead_sampling = lead_sampling
        self.lead_candidates = vl.parse_variable_lead_hours(
            variable_lead_hours, self.variables, lead_time_hours
        )
        vl.check_lead_sampling(self.lead_candidates, lead_sampling)

        # Every time any sample may need, over all candidate leads.
        era5_offsets, pred_keys = set(), set()
        for candidates in self.lead_candidates:
            for lead in candidates:
                state, prev, target = self.time_offsets(lead)
                era5_offsets.add(state)
                if self.load_prev:
                    era5_offsets.add(prev)
                era5_offsets.update(target + k * lead_time_hours for k in range(self.multistep))
                pred_keys.add((lead // lead_time_hours, target))
        all_offsets = era5_offsets | {o for _, o in pred_keys} | {0}
        bad = sorted(o for o in all_offsets if o % self.timedelta)
        if bad:
            raise ValueError(f"Offsets {bad}h are not multiples of timedelta ({self.timedelta}h).")
        self.era5_offsets = sorted(era5_offsets)
        self.pred_keys = sorted(pred_keys)

        # Domain bounds as in compute_timestamp_bounds: with allow_overflow the domain
        # bounds the sample time t_s and the window may reach past them.
        info = era5.domain_time_info[domain]
        start, end = np.datetime64(info.start_time), np.datetime64(info.end_time)
        if info.allow_overflow:
            start += np.timedelta64(min(all_offsets), "h")
            end += np.timedelta64(max(all_offsets), "h")
        self.set_timestamp_bounds(start, end + np.timedelta64(1, "s"))
        self.filter_timestamps_by_hour()
        if not self.timestamps:
            raise ValueError(f"No ERA5 timestamps under {path} for domain {domain}.")

        # One store per step, synchronized with the ERA5 bounds.
        first = min(x[-1] for x in self.timestamps)
        last = max(x[-1] for x in self.timestamps)
        self.pred_stores = {}
        for step in sorted({s for s, _ in pred_keys}):
            store = _PredStore(
                path=self.pred_store_path(pred_path, step),
                domain="all",
                dimension_indexers={**dimension_indexers, **(pred_dimension_indexers or {})},
                filename_filter=self.filename_filter,
                variables=self.variables,
                interpolate_nans=interpolate_input,
            )
            store.set_timestamp_bounds(first, last + np.timedelta64(1, "s"))
            self.pred_stores[step] = store

        self._era5_index = {_to_seconds(t): i for i, (_, _, t) in enumerate(self.timestamps)}
        self._pred_index = {
            step: {_to_seconds(t): i for i, (_, _, t) in enumerate(store.timestamps)}
            for step, store in self.pred_stores.items()
        }
        self.sample_times = [
            ts
            for ts in sorted(self._era5_index)
            if all(ts + o * _HOUR in self._era5_index for o in self.era5_offsets)
            and all(ts + o * _HOUR in self._pred_index[s] for s, o in self.pred_keys)
        ]
        if not self.sample_times:
            raise ValueError(
                f"No sample of domain {domain} has all ERA5 times {self.era5_offsets}h and "
                f"predictions {self.pred_keys} (step, offset h) available."
            )
        self._sample_pos = {ts: i for i, ts in enumerate(self.sample_times)}
        self._flat_names = [name for _, _, name in vl.flat_variables(self.variables)]

    @staticmethod
    def pred_store_path(pred_path: str, step: int) -> str:
        if "{step" in pred_path:
            return pred_path.format(step=step)
        match = re.fullmatch(r"step(\d+)", Path(pred_path).name)
        if match is None or int(match.group(1)) != step:
            raise ValueError(
                f"pred_path {pred_path} has no {{step}} field and does not hold step{step:02d} "
                "predictions. Use a template like '.../step{step:02d}' for per-variable leads."
            )
        return pred_path

    def time_offsets(self, lead: int) -> tuple[int, int, int]:
        """(state, prev, target) offsets in hours from t_s for a variable with this lead."""
        if self.time_anchor == "valid":
            target = self.lead_time_hours
            state = target - lead
        else:
            target, state = lead, 0
        return state, state - self.prev_offset_hours, target

    def __len__(self):
        return len(self.sample_times)

    def select_from_nptime(self, nptime, shift_back=True):
        """Sample whose t_s is nptime (or nptime + D with shift_back=False), as in Era5Forecast."""
        ts = _to_seconds(nptime)
        if not shift_back:
            ts += self.load_prev * self.lead_time_hours * _HOUR
        if ts not in self._sample_pos:
            raise ValueError(f"No sample at {np.datetime64(ts, 's')} in dataset.")
        return self[self._sample_pos[ts]]

    def __getitem__(self, i, normalize=True):
        ts = self.sample_times[i]
        leads = vl.draw_leads(self.lead_candidates, self.lead_sampling)
        offsets = [self.time_offsets(lead) for lead in leads]

        def read_per_variable(keys, read_fn):
            """Reads each key once with only the variables taken from it."""
            names = defaultdict(set)
            for name, key in zip(self._flat_names, keys):
                names[key].add(name)
            return {key: read_fn(key, key_names) for key, key_names in names.items()}

        def era5_reader(interpolate, nan_mask=False):
            def read_fn(offset, names):
                return self.read(
                    self._era5_index[ts + offset * _HOUR],
                    names,
                    return_nan_mask=nan_mask,
                    interpolate_nans=interpolate,
                )

            return read_fn

        def gather(keys, interpolate):
            loaded = read_per_variable(keys, era5_reader(interpolate))
            return vl.select_per_variable(loaded, keys, self.variables)

        out = {}
        timestamp = pd.Timestamp(ts, unit="s")
        out["timestamp"] = torch.tensor(ts, dtype=torch.int64)
        out["hour_of_day"] = torch.tensor(timestamp.hour)
        out["day_of_month"] = torch.tensor(timestamp.day)
        out["day_of_year"] = torch.tensor(timestamp.dayofyear)
        out["month"] = torch.tensor(timestamp.month)
        out["lead_time_hours"] = torch.tensor(self.lead_time_hours).int()
        out["variable_lead_hours"] = torch.tensor(leads, dtype=torch.int64)

        state_keys = [state for state, _, _ in offsets]
        with_mask = read_per_variable(
            state_keys, era5_reader(self.interpolate_input, nan_mask=True)
        )
        out["state"] = vl.select_per_variable(
            {o: v[0] for o, v in with_mask.items()}, state_keys, self.variables
        )
        out["nan_mask"] = vl.select_per_variable(
            {o: v[1] for o, v in with_mask.items()}, state_keys, self.variables
        )

        if self.multistep > 0:
            futures = [
                gather(
                    [t + k * self.lead_time_hours for _, _, t in offsets], self.interpolate_target
                )
                for k in range(self.multistep)
            ]
            out["next_state"] = futures[0]
            if self.multistep > 1:
                out["future_states"] = tensordict_apply(
                    lambda *arrs, dim: torch.stack(arrs, dim=dim), *futures, dim=0
                )

        if self.load_prev:
            out["prev_state"] = gather([prev for _, prev, _ in offsets], self.interpolate_input)

        if self.forcings_ds:
            out["forcings"] = self.load_forcings(np.datetime64(ts, "s"))
            if self.multistep > 1:
                out["future_forcings"] = self.load_future_forcings(np.datetime64(ts, "s"))

        if normalize and (self.data_mean is not None or self.forcings_mean is not None):
            out = self.normalize(out)

        for key in ["prev_state", "state", "forcings"]:
            if key in out:
                out[key] = nan_util.post_norm_interpolate_nans(out[key], self.interpolate_input)
        for key in ["next_state", "future_states"]:
            if key in out:
                out[key] = nan_util.post_norm_interpolate_nans(out[key], self.interpolate_target)

        # pred_state_v: step L_v / D prediction valid at the target time of v.
        pred_keys = [(lead // self.lead_time_hours, t) for lead, (_, _, t) in zip(leads, offsets)]
        pred_state = vl.select_per_variable(
            read_per_variable(
                pred_keys,
                lambda key, names: self.pred_stores[key[0]].read(
                    self._pred_index[key[0]][ts + key[1] * _HOUR], names
                ),
            ),
            pred_keys,
            self.variables,
        )
        # Stores hold physical units; the norm stats of log_variables are in log space
        # (see Era5ForecastWithPrediction).
        pred_state = self.apply_log_transform(pred_state)
        if normalize and self.data_mean is not None:
            pred_state = self.normalize(pred_state)
        out["pred_state"] = nan_util.post_norm_interpolate_nans(pred_state, self.interpolate_input)

        return out
