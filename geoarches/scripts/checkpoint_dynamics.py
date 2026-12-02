#!/usr/bin/env python3
"""
Learning dynamics of a generative lead-n-day correction model across checkpoints.

For each checkpoint and each init date (training and validation set), draws
--members samples of the correction at the target lead from the stored
deterministic prediction d_n (pred_path store, as in training) and compares the
generated correction g = x_gen - d_n with the truth residual r = ERA5(t+n) - d_n,
in physical units on the native 1 deg grid.

Outputs under <out>/<n>-days/ (file names get a _<tag> suffix with --tag):
  scores.csv   per (step, set, init, variable), cos(lat)-weighted over the globe:
                 rmse_det       RMS(r), error of the det prediction alone
                 rmse_ensmean   RMS(r - mean_m g_m)
                 rmse_member    mean_m RMS(r - g_m)
                 msss           1 - rmse_ensmean^2 / rmse_det^2 (> 0: the ensemble
                                mean correction removes part of the det error)
                 corr_member    mean_m pattern corr(g_m, r) (anomalies w.r.t. the
                                weighted global mean, as in eval_corrections.py)
                 corr_ensmean   pattern corr(mean_m g_m, r)
                 amp_member     mean_m RMS(g_m) / RMS(r)
                 amp_ensmean    RMS(mean_m g_m) / RMS(r)
                 spread_skill   sqrt((M+1)/M * mean var_m(g)) / rmse_ensmean
  spectra.csv  per (step, set, variable, zonal wavenumber k), summed over inits and
               latitudes 25-65 deg N/S (cos weights): power of r, of members and of
               the ensemble mean, and the cross spectra of r with members and with
               the ensemble mean, giving a scale-dependent correlation.
  fields.nc    truth residual, ensemble-mean, member-0 and member-1 corrections and the
               ensemble spread per (step, set, init, variable) for maps.

Usage:
    python checkpoint_dynamics.py MODEL --days N --steps 20000 40000 ... \
        --train-dates 2010-01-15 ... --val-dates 2015-01-15 ... --out DIR
"""

import argparse
import os
import time

import hydra
import numpy as np
import pandas as pd
import torch
import xarray as xr
from omegaconf import OmegaConf

from geoarches.lightning_modules.base_module import load_module
from geoarches.main_hydra import collate_fn

# label -> (group, variable, level, scale to plotting units)
VARIABLES = {
    "Z500": ("level", "geopotential", 500, 1 / 9.80665),  # m
    "T850": ("level", "temperature", 850, 1.0),
    "U850": ("level", "u_component_of_wind", 850, 1.0),
    "V850": ("level", "v_component_of_wind", 850, 1.0),
    "Q700": ("level", "specific_humidity", 700, 1000.0),  # g/kg
    "T2m": ("surface", "2m_temperature", None, 1.0),
    "MSLP": ("surface", "mean_sea_level_pressure", None, 1.0),
    "SST": ("surface", "sea_surface_temperature", None, 1.0),
}
KMAX = 60
SPEC_LAT = (25.0, 65.0)


def channel_index(cfg):
    variables = cfg.stats.module.variables
    levels = list(cfg.stats.module.levels)
    out = {}
    for label, (group, var, level, scale) in VARIABLES.items():
        if var not in variables[group]:
            continue
        vi = list(variables[group]).index(var)
        li = levels.index(level) if level is not None else 0
        out[label] = (group, vi, li, scale)
    return out


def extract(td, idx):
    """Physical TensorDict (B, var, lev, lat, lon) -> {label: np (B, lat, lon)}."""
    return {k: td[g][:, vi, li].float().cpu().numpy() * s for k, (g, vi, li, s) in idx.items()}


def wmean(x, w):
    """cos-weighted mean over (lat, lon), ignoring NaNs; x (..., lat, lon)."""
    m = np.isfinite(x)
    ww = w[:, None] * m
    return (np.where(m, x, 0) * ww).sum((-2, -1)) / ww.sum((-2, -1))


def pattern_corr(a, b, w):
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = np.where(mask, a, np.nan), np.where(mask, b, np.nan)
    a = a - wmean(a, w)[..., None, None]
    b = b - wmean(b, w)[..., None, None]
    return wmean(a * b, w) / np.sqrt(wmean(a**2, w) * wmean(b**2, w))


def rms(x, w):
    return np.sqrt(wmean(x**2, w))


def zonal_fft(x):
    """(..., lat, lon) -> (..., lat, k) complex, NaNs set to 0 (SST: land)."""
    return np.fft.rfft(np.nan_to_num(x), axis=-1)[..., : KMAX + 1]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", help="Run name under modelstore/.")
    parser.add_argument("--days", type=int, required=True)
    parser.add_argument("--steps", type=int, nargs="+", required=True)
    parser.add_argument("--train-dates", nargs="*", default=[])
    parser.add_argument("--val-dates", nargs="*", default=[])
    parser.add_argument(
        "--tag", default="", help="Suffix for the output files, to run date chunks in parallel."
    )
    parser.add_argument(
        "--set-names",
        nargs=2,
        default=["train", "val"],
        help="Labels of the --train-dates and --val-dates sets in the outputs.",
    )
    parser.add_argument("--members", type=int, default=8)
    parser.add_argument("--chunk", type=int, default=4, help="Members sampled per forward batch.")
    parser.add_argument(
        "--num-steps", type=int, default=None, help="Sampling steps (default: the model's config)."
    )
    parser.add_argument("--shift", default=None, type=float, help="Shift of the noise schedule")
    parser.add_argument(
        "--domain", default="aimip_trainval", help="Dataset domain covering all dates."
    )

    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    out_dir = os.path.join(args.out, f"{args.days}-days")
    sfx = f"_{args.tag}" if args.tag else ""
    os.makedirs(out_dir, exist_ok=True)
    first = f"checkpoint_global_step={args.steps[0]}.ckpt"
    module, cfg = load_module(args.model, return_config=True, ckpt_fname=first)
    if args.shift is not None:
        # register_to_config, not a new FlowMatchEulerDiscreteScheduler(shift=...): the
        # constructor would also shift sigma_min (last sigma 0.035 instead of 0.006 at shift 6).
        module.inference_scheduler.register_to_config(shift=args.shift)
    sched = module.inference_scheduler
    sched.set_timesteps(args.num_steps or module.cfg.inference.num_steps)
    print(f"shift {sched.config.shift}, sigmas {np.round(sched.sigmas.numpy(), 4).tolist()}")
    device = module.device
    # Keep pred_path: the analysis uses the same stored det predictions as training.
    # Drop the training filename_filter (e.g. fine-tuning configs keep only 2014-15) so
    # any date in --domain can be analysed; filename_filter=False accepts all files.
    ds_cfg = OmegaConf.to_container(cfg.dataloader.dataset, resolve=True)
    ds_cfg.pop("filename_filter", None)
    dataset = hydra.utils.instantiate(ds_cfg, cfg.stats, domain=args.domain, filename_filter=False)
    target_hours = int(
        cfg.dataloader.dataset.get("target_lead_hours") or cfg.dataloader.dataset.lead_time_hours
    )
    assert target_hours == 24 * args.days, (target_hours, args.days)
    idx = channel_index(cfg)
    phys = lambda td: dataset.invert_log_transform(dataset.denormalize(td))

    # Load batches once, with the state valid at the init date.
    tr_name, va_name = args.set_names
    dates = [(tr_name, d) for d in args.train_dates] + [(va_name, d) for d in args.val_dates]
    batches = []
    for split, d in dates:
        nptime = np.datetime64(pd.Timestamp(d), "ns")
        b = collate_fn([dataset.select_from_nptime(nptime)])
        ts = pd.Timestamp(int(b["timestamp"][0]), unit="s")
        assert ts == pd.Timestamp(d), (ts, d)
        b = {k: v.to(device) for k, v in b.items()}
        pred = extract(phys(b["pred_state"].clone()), idx)
        truth = extract(phys(b["next_state"].clone()), idx)
        resid = {k: truth[k][0] - pred[k][0] for k in idx}
        batches.append((split, d, b, pred, resid))

    n_lat = next(iter(batches[0][4].values())).shape[0]
    lat = np.linspace(90, -90, n_lat)  # ERA5 files run from 90N to 90S
    w = np.cos(np.deg2rad(lat))
    band = (np.abs(lat) >= SPEC_LAT[0]) & (np.abs(lat) <= SPEC_LAT[1])
    wb = w[band][:, None]

    rows, spec_rows, fields = [], [], []
    for step in args.steps:
        if step != args.steps[0]:
            module.init_from_ckpt(
                os.path.join("modelstore", args.model),
                ckpt_fname=f"checkpoint_global_step={step}.ckpt",
                missing_warning=False,
            )
            module.eval()
        spec = {}
        for split, d, b, pred, resid in batches:
            t0 = time.time()
            gens = {k: [] for k in idx}
            for c0 in range(0, args.members, args.chunk):
                n = min(args.chunk, args.members - c0)
                bb = {k: torch.cat([v] * n) for k, v in b.items()}
                seed = int(
                    np.random.SeedSequence(
                        [step, int(pd.Timestamp(d).value // 10**9), c0]
                    ).generate_state(1)[0]
                )
                with torch.no_grad():
                    sample = module.sample(
                        bb, seed=seed, num_steps=args.num_steps, disable_tqdm=True
                    )
                x = extract(phys(sample), idx)
                for k in idx:
                    gens[k].append(x[k] - pred[k][0][None])
            for k in idx:
                g = np.concatenate(gens[k])  # (M, lat, lon)
                r = resid[k]
                gm = g.mean(0)
                M = g.shape[0]
                rmse_det = rms(r, w)
                rmse_ens = rms(r - gm, w)
                spread = np.sqrt(wmean(g.var(0, ddof=1), w) * (M + 1) / M)
                rows.append(
                    dict(
                        step=step,
                        set=split,
                        init=d,
                        variable=k,
                        rmse_det=rmse_det,
                        rmse_ensmean=rmse_ens,
                        rmse_member=np.mean(rms(r[None] - g, w)),
                        msss=1 - rmse_ens**2 / rmse_det**2,
                        corr_member=np.mean(pattern_corr(g, r[None], w)),
                        corr_ensmean=float(pattern_corr(gm, r, w)),
                        amp_member=np.mean(rms(g, w)) / rmse_det,
                        amp_ensmean=rms(gm, w) / rmse_det,
                        spread_skill=spread / rmse_ens,
                    )
                )
                R, G, GM = zonal_fft(r[band]), zonal_fft(g[:, band]), zonal_fft(gm[band])
                acc = spec.setdefault(
                    (split, k),
                    dict(
                        pow_truth=0, pow_member=0, pow_ensmean=0, cross_member=0, cross_ensmean=0
                    ),
                )
                acc["pow_truth"] = acc["pow_truth"] + (wb * np.abs(R) ** 2).sum(0)
                acc["pow_member"] = acc["pow_member"] + (wb * np.abs(G) ** 2).sum(1).mean(0)
                acc["pow_ensmean"] = acc["pow_ensmean"] + (wb * np.abs(GM) ** 2).sum(0)
                acc["cross_member"] = acc["cross_member"] + (wb * (np.conj(R)[None] * G).real).sum(
                    1
                ).mean(0)
                acc["cross_ensmean"] = acc["cross_ensmean"] + (wb * (np.conj(R) * GM).real).sum(0)
                fields.append(((step, split, d, k), r, gm, g[0], g[1], np.sqrt(g.var(0, ddof=1))))
            print(f"step {step} {split} {d}: {time.time() - t0:.1f}s", flush=True)
        for (split, k), acc in spec.items():
            for kk in range(KMAX + 1):
                spec_rows.append(
                    dict(
                        step=step,
                        set=split,
                        variable=k,
                        wavenumber=kk,
                        **{name: float(v[kk]) for name, v in acc.items()},
                    )
                )
        # Write after every checkpoint so partial results survive a timeout.
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"scores{sfx}.csv"), index=False)
        pd.DataFrame(spec_rows).to_csv(os.path.join(out_dir, f"spectra{sfx}.csv"), index=False)

    steps = list(args.steps)
    inits = [d for _, d in dates]
    sets = [s for s, _ in dates]
    shape = (len(steps), len(inits), len(idx), *batches[0][4]["Z500"].shape)
    arrays = {
        name: np.full(shape, np.nan, np.float32)
        for name in ("truth", "ensmean", "member0", "member1", "spread")
    }
    keys = list(idx)
    for (step, split, d, k), *vals in fields:
        i = (steps.index(step), inits.index(d), keys.index(k))
        for name, v in zip(("truth", "ensmean", "member0", "member1", "spread"), vals):
            arrays[name][i] = v
    # Era5Dataset.convert_to_tensordict rolls longitude by half the grid ("focus on
    # Europe"), so tensor column j is at j * 360 / n - 180 degrees east.
    lon = np.arange(shape[-1]) * 360.0 / shape[-1] - 180.0
    ds = xr.Dataset(
        {
            name: (("step", "init", "variable", "latitude", "longitude"), a)
            for name, a in arrays.items()
        },
        coords=dict(
            step=steps, init=inits, set=("init", sets), variable=keys, latitude=lat, longitude=lon
        ),
    )
    ds.to_netcdf(os.path.join(out_dir, f"fields{sfx}.nc"))
    print("done", out_dir)


if __name__ == "__main__":
    main()
