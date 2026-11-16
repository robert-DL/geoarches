"""Checks Era5ForecastVariableLead and the per-variable DiffusionModule scaler on real data.

Compares every sample of the per-variable-lead loader against the existing
single-lead loader (Era5ForecastWithPrediction), variable by variable:
a variable with lead L must equal the single-lead loader with target_lead_hours=L
and the stepNN store of that lead, sampled at the variable's own state time.
That covers times, stores, log transform and normalization in one go.

Then builds the DiffusionModule from the varlead configs and checks that each
variable's diffusion target scaler comes from the residual stats of its own step,
and reports the std of the scaled target per variable (should be ~ the value of the
matching single-lead model, not off by the step01/step05 residual ratio).

Usage (from geoarches/geoarches, GEOARCHES set as in the submit scripts):
    python scripts/check_variable_lead.py [--samples 8] [--domain aimip_val]
        [--override dataloader.dataset.variable_lead_hours.sea_surface_temperature=72]
"""

import argparse
import os
import time
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from geoarches.dataloaders.era5pred import Era5ForecastWithPrediction
from geoarches.dataloaders.era5pred_varlead import Era5ForecastVariableLead
from geoarches.main_hydra import collate_fn
from geoarches.utils import variable_lead as vl

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def compose(overrides):
    with hydra.initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = hydra.compose(
            config_name="config",
            overrides=[
                "dataloader=era5pred-s2s-varlead-overwrite",
                "module=archesweathergen-s2s-2x2-doy-varlead-overwrite",
                "stats=daily_average_stats",
                "++name=check_variable_lead",
                # pred_state comes from the stores, the det models are not needed.
                "module.module.load_deterministic_model=null",
                *overrides,
            ],
        )
    OmegaConf.resolve(cfg)
    return cfg


def reference_loader(cfg, domain, lead):
    """The existing single-lead loader for one lead, as used for the lead{n}d models."""
    ds_cfg = OmegaConf.to_container(cfg.dataloader.dataset)
    for key in ("_target_", "variable_lead_hours", "lead_sampling", "time_anchor"):
        ds_cfg.pop(key, None)
    step = lead // ds_cfg["lead_time_hours"]
    ds_cfg["pred_path"] = ds_cfg["pred_path"].format(step=step)
    return Era5ForecastWithPrediction(
        cfg.stats, **{**ds_cfg, "domain": domain, "target_lead_hours": lead}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--domain", default="aimip_val")
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    cfg = compose(args.override)
    print("variable_lead_hours:", cfg.dataloader.dataset.variable_lead_hours)
    print("time_anchor:", cfg.dataloader.dataset.time_anchor)

    t0 = time.perf_counter()
    ds: Era5ForecastVariableLead = instantiate(
        cfg.dataloader.dataset, cfg.stats, domain=args.domain
    )
    print(f"dataset: {len(ds)} samples, built in {time.perf_counter() - t0:.1f}s")
    print(f"ERA5 offsets {ds.era5_offsets} h, pred (step, offset h) {ds.pred_keys}")
    flat = vl.flat_variables(ds.variables)
    leads_all = sorted({lead for c in ds.lead_candidates for lead in c})
    refs = {lead: reference_loader(cfg, args.domain, lead) for lead in leads_all}

    # 1. Per-variable comparison against the single-lead loader.
    rng = np.random.default_rng(args.seed)
    idxs = rng.choice(len(ds), size=min(args.samples, len(ds)), replace=False)
    timings, examples, n_checked = [], [], 0
    for i in idxs:
        t0 = time.perf_counter()
        ex = ds[int(i)]
        timings.append(time.perf_counter() - t0)
        examples.append(ex)
        ts = np.datetime64(int(ex["timestamp"]), "s")
        for (g, j, name), lead in zip(flat, ex["variable_lead_hours"].tolist()):
            state_off = ds.time_offsets(lead)[0]
            ref = refs[lead].select_from_nptime(
                np.datetime64(ts + np.timedelta64(state_off, "h"), "ns")
            )
            for key in ("state", "prev_state", "next_state", "pred_state"):
                a, b = ex[key][g][j], ref[key][g][j]
                if not torch.equal(torch.nan_to_num(a, 1e9), torch.nan_to_num(b, 1e9)):
                    raise AssertionError(
                        f"{key} {name} (lead {lead}h) at {ts} differs from the single-lead loader "
                        f"(max abs diff {(a - b).abs().nanmax():.3g})"
                    )
                n_checked += 1
    print(f"OK: {n_checked} (sample, variable, key) fields equal to the single-lead loader")

    t_ref = []
    for i in idxs[:4]:
        t0 = time.perf_counter()
        refs[min(leads_all)][int(i)]
        t_ref.append(time.perf_counter() - t0)
    print(
        f"__getitem__: {np.mean(timings):.2f}s per sample (single-lead loader {np.mean(t_ref):.2f}s)"
    )

    # 2. Module scaler: per variable from the residual stats of its own step.
    module = instantiate(cfg.module.module, cfg.module, cfg.stats)
    stats = instantiate(cfg.stats.module)
    scaler_args = dict(cfg.stats.compute_state_scaler_args)
    batch = collate_fn(examples)
    scaler = module.state_scaler_for(batch)
    leads = batch["variable_lead_hours"]
    rows = []
    for v, (g, j, name) in enumerate(flat):
        per_step = {
            lead: stats.compute_state_scaler(**scaler_args, step=lead // ds.lead_time_hours)[g][j]
            for lead in leads_all
        }
        for b in range(len(examples)):
            expected = per_step[int(leads[b, v])]
            if not torch.allclose(scaler[g][b, j], expected):
                raise AssertionError(f"scaler of {name}, sample {b}, lead {int(leads[b, v])}h")
        # Scaled diffusion target, area-weighted std over the samples (NaN = land).
        target = (batch["next_state"][g][:, j] - batch["pred_state"][g][:, j]) * scaler[g][:, j]
        lat = np.deg2rad(np.linspace(90, -90, target.shape[-2]))
        w = torch.tensor(np.cos(lat), dtype=torch.float32)[:, None].expand(target.shape[-2:])
        valid = ~torch.isnan(target)
        t, ww = torch.nan_to_num(target), w.expand_as(target) * valid
        std = torch.sqrt((ww * t**2).sum() / ww.sum()).item()
        step01 = stats.compute_state_scaler(**scaler_args, step=1)[g][j]
        ratio = (per_step[leads_all[-1]] / step01).flatten()[0].item()
        rows.append(
            dict(
                variable=name,
                leads=sorted(set(leads[:, v].tolist())),
                target_std=round(std, 3),
                scaler_maxlead_vs_step01=round(ratio, 3),
            )
        )
    print("OK: module.state_scaler_for() picks each variable's own step")
    print(pd.DataFrame(rows).to_string(index=False))

    out = Path(os.environ.get("GEOARCHES", ".")) / "evalstore" / "variable_lead"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"check_{args.domain}.csv", index=False)
    print(f"wrote {out / f'check_{args.domain}.csv'}")


if __name__ == "__main__":
    main()
