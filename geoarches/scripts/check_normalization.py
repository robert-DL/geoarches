#!/usr/bin/env python3
"""
Checks the normalization of the data and of the diffusion target for generative
models trained with learn_residual="pred", using each model's saved config
(modelstore/<model>/config.yaml), i.e. exactly the dataset and stats it was
trained with.

For random samples of the training years (the config's domain) and of the
held-out years 2014-2015 (unseen by the det models), it reports per variable
and pressure level:

1. Input normalization: mean/std of the normalized state, next_state and
   pred_state over valid (non-NaN) points. Should be about 0/1; pred_state must
   land in the same space as next_state.
2. Round trip: normalized -> denormalized -> log-inverted state and pred_state
   against the raw ERA5 / pred-store files (max abs error, should be ~float32
   rounding).
3. Diffusion target: (next_state - pred_state) * state_scaler, the quantity
   DiffusionModule learns. Std over valid points and "as trained" (NaNs set to
   0, as in training_step). A well-scaled target has std ~1; the noise level
   where signal and noise are equal is sigma* = s / (1 + s) (0.5 for s = 1).
4. Loss balance: each variable's share of the loss at zero skill, i.e. of
   loss_coeff * E[target^2]. DiffusionModule.loss() averages the surface and
   the level TensorDict entries separately (TensorDict.sum() reduces per key)
   and adds the two means, so each channel's contribution is divided by the
   number of channels of its key.

Writes <out>/normalization_stats.csv, <out>/roundtrip.csv and plots.

Usage:
    python check_normalization.py [--models M ...] [--n-samples 120] [--out DIR]
"""

import argparse
import os

import hydra
import matplotlib
import numpy as np
import pandas as pd
import torch
import xarray as xr
from omegaconf import OmegaConf

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GEOARCHES = os.environ.get("GEOARCHES", "/work/bk1450/b383170/repositories/geoarches/geoarches")
MODELS = {
    1: "awgen-s2s-2x2-doy-depth2",
    3: "awgen-s2s-2x2-doy-depth2-lead3d",
    5: "awgen-s2s-2x2-doy-depth2-lead5d",
}
OOD_YEARS = "era5(_pred)?_201[45]"
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
QUANTITIES = ["state", "next_state", "pred_state", "target"]


def load_model_setup(model, held_out):
    """Dataset (training years or held-out years) and stats from a saved config."""
    cfg = OmegaConf.load(os.path.join(GEOARCHES, "modelstore", model, "config.yaml"))
    kwargs = {}
    if held_out:
        kwargs = dict(
            domain="aimip_trainval_24",
            filename_filter={
                "_target_": "functools.partial",
                "_args_": [{"_target_": "hydra.utils.get_method", "path": "re.search"}, OOD_YEARS],
            },
        )
    ds = hydra.utils.instantiate(cfg.dataloader.dataset, cfg.stats, **kwargs)
    stats = hydra.utils.instantiate(cfg.stats.module)
    scaler = stats.compute_state_scaler(**cfg.stats.compute_state_scaler_args)
    loss_coeffs = stats.compute_loss_coeffs(**cfg.stats.compute_loss_coeffs_args)
    paths = (cfg.dataloader.dataset.path, cfg.dataloader.dataset.pred_path)
    return ds, scaler, loss_coeffs, list(stats.levels), paths


def channel_names(ds, levels):
    return [(v, None) for v in ds.variables["surface"]] + [
        (v, int(lvl)) for v in ds.variables["level"] for lvl in levels
    ]


def flat(td):
    """TensorDict (unbatched) -> (n_channels, lat, lon) in channel_names order."""
    s, lv = td["surface"], td["level"]
    return torch.cat(
        [s.reshape(s.shape[0], *s.shape[-2:]), lv.reshape(-1, *lv.shape[-2:])]
    ).double()


class Accumulator:
    """Running per-channel (and per channel x latitude) moments."""

    def __init__(self):
        self.n = self.s = self.ss = self.lat_ss = self.lat_n = None

    def add(self, x, valid):
        x = torch.where(valid, x, torch.zeros_like(x))
        v = valid.double()
        upd = lambda a, b: b if a is None else a + b
        self.n = upd(self.n, v.sum((1, 2)))
        self.s = upd(self.s, x.sum((1, 2)))
        self.ss = upd(self.ss, (x**2).sum((1, 2)))
        self.lat_ss = upd(self.lat_ss, (x**2).sum(2))
        self.lat_n = upd(self.lat_n, v.sum(2))

    def mean(self):
        return (self.s / self.n).numpy()

    def std(self):
        m = self.s / self.n
        return torch.sqrt(self.ss / self.n - m**2).numpy()

    def lat_ms(self):
        return (self.lat_ss / self.lat_n.clamp(min=1)).numpy()


def raw_field(path, year_pattern, timestamp, var, level):
    """Raw value of one variable at one valid time from a yearly netCDF store."""
    t = pd.Timestamp(int(timestamp), unit="s")
    f = os.path.join(path, year_pattern.format(year=t.year))
    with xr.open_dataset(f) as raw:
        time_dim = "valid_time" if "valid_time" in raw.dims else "time"
        da = raw[var].sel({time_dim: t})
        if level is not None:
            da = da.sel({"pressure_level" if "pressure_level" in da.dims else "level": level})
        return da.load()


def roundtrip(ds, x, model, period, paths):
    """Max abs error of denormalize/invert-log against the raw files."""
    rows = []
    checks = [
        ("temperature", 850),
        ("geopotential", 500),
        ("total_precipitation", None),
        ("sea_surface_temperature", None),
    ]
    # (key, valid time, store dir, file pattern)
    targets = [
        ("state", x["timestamp"], paths[0], "era5_{year}_valid.nc"),
        (
            "pred_state",
            x["timestamp"] + 3600 * int(x["lead_time_hours"]),
            paths[1],
            "era5_pred_{year}.nc",
        ),
    ]
    for key, ts, root, pattern in targets:
        phys = ds.invert_log_transform(ds.denormalize(x[key].clone()))
        pred = ds.convert_to_xarray(phys.unsqueeze(0), timestamp=torch.tensor([int(ts)]))
        for var, level in checks:
            if var not in pred:
                continue
            ours = pred[var].isel(time=0)
            if level is not None:
                ours = ours.sel(level=level)
            raw = raw_field(root, pattern, ts, var, level)
            ours = ours.assign_coords(latitude=raw.latitude, longitude=raw.longitude)
            valid = np.isfinite(raw.values)
            err = np.abs(ours.values - raw.values)[valid]
            rows.append(
                dict(
                    model=model,
                    period=period,
                    quantity=key,
                    variable=var,
                    level=level,
                    max_abs_err=float(err.max()),
                    raw_std=float(np.nanstd(raw.values)),
                )
            )
    return rows


def analyze(lead, model, held_out, n_samples, seed):
    period = "2014-2015" if held_out else "train years"
    ds, scaler, loss_coeffs, levels, paths = load_model_setup(model, held_out)
    names = channel_names(ds, levels)
    scale = flat({k: scaler[k].expand(*scaler[k].shape[:-2], 1, 1) for k in ("surface", "level")})[
        :, 0, 0
    ]
    acc = {q: Accumulator() for q in QUANTITIES}
    acc["target_as_trained"] = Accumulator()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=min(n_samples, len(ds)), replace=False)
    rt_rows = []
    for k, i in enumerate(idx):
        x = ds[int(i)]
        tensors = {q: flat(x[q]) for q in ("state", "next_state", "pred_state")}
        nan_mask = (
            flat(x["nan_mask"]).bool()
            if "nan_mask" in x
            else torch.zeros_like(tensors["state"], dtype=torch.bool)
        )
        for q, t in tensors.items():
            acc[q].add(t, torch.isfinite(t) & ~nan_mask)
        residual = tensors["next_state"] - tensors["pred_state"]
        target = residual * scale[:, None, None]
        valid = torch.isfinite(target) & ~nan_mask
        acc["target"].add(target, valid)
        trained = torch.nan_to_num(target, nan=0.0)  # as in DiffusionModule.training_step
        acc["target_as_trained"].add(trained, torch.ones_like(valid))
        if k < 2:
            rt_rows += roundtrip(ds, x, model, period, paths)
        if (k + 1) % 40 == 0:
            print(f"  {model} {period}: {k + 1}/{len(idx)}", flush=True)

    rows = []
    lat_ms = acc["target_as_trained"].lat_ms()  # (channel, lat)
    coeffs = flat(
        {k: loss_coeffs[k].expand(*loss_coeffs[k].shape[:-1], 1) for k in ("surface", "level")}
    )[:, :, 0].numpy()
    # Per-key mean as in DiffusionModule.loss(): divide by the key's channel count.
    n_key = np.array(
        [
            len(ds.variables["surface"])
            if level is None
            else len(ds.variables["level"]) * len(levels)
            for _, level in names
        ]
    )
    loss = (coeffs * lat_ms).sum(1) / n_key
    for c, (var, level) in enumerate(names):
        row = dict(
            lead_days=lead,
            model=model,
            period=period,
            variable=var,
            level=level,
            scaler=float(scale[c]),
            loss_contrib=float(loss[c]),
        )
        for q, a in acc.items():
            row[f"{q}_mean"] = float(a.mean()[c])
            row[f"{q}_std"] = float(a.std()[c])
        s = row["target_as_trained_std"]
        row["sigma_star"] = s / (1 + s)
        rows.append(row)
    return rows, rt_rows


def plot_inputs(df, out):
    d = df[(df.period == "train years") & (df.lead_days == df.lead_days.min())]
    level_vars = [v for v in d.variable.unique() if d[d.variable == v].level.notna().any()]
    surf = d[d.level.isna()]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, q in zip(axes, ["state", "next_state", "pred_state"]):
        for color, var in zip(SERIES_COLORS, level_vars):
            v = d[d.variable == var]
            ax.plot(v[f"{q}_std"], v.level, color=color, lw=2, label=var)
        ax.scatter(
            surf[f"{q}_std"],
            [1050] * len(surf),
            color="#52514e",
            s=14,
            label="surface vars (at 1050)",
        )
        ax.axvline(1, color="#52514e", lw=0.8)
        ax.set_ylim(1075, 25)
        ax.set_title(f"normalized {q}: std", fontsize=10)
        ax.set_xlabel("std")
        ax.grid(color="#e5e4e0", lw=0.6)
    axes[0].set_ylabel("pressure level (hPa)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names), frameon=False)
    fig.suptitle("Input normalization (training years): std of normalized fields, should be ~1")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(out, "input_std.png"), dpi=110)
    plt.close(fig)


def plot_target(df, out):
    level_vars = [v for v in df.variable.unique() if df[df.variable == v].level.notna().any()]
    surf_vars = df[df.level.isna()].variable.unique()
    leads = sorted(df.lead_days.unique())
    fig, axes = plt.subplots(1, len(level_vars) + 1, figsize=(3.2 * (len(level_vars) + 1), 4.4))
    for ax, var in zip(axes, level_vars):
        for color, lead in zip(SERIES_COLORS, leads):
            for period, ls in (("train years", "-"), ("2014-2015", "--")):
                v = df[(df.variable == var) & (df.lead_days == lead) & (df.period == period)]
                ax.plot(
                    v.target_std, v.level, color=color, ls=ls, lw=2, label=f"{lead}-day, {period}"
                )
        ax.axvline(1, color="#52514e", lw=0.8)
        ax.set_ylim(1025, 25)
        ax.set_title(var, fontsize=10)
        ax.set_xlabel("target std")
        ax.grid(color="#e5e4e0", lw=0.6)
    axes[0].set_ylabel("pressure level (hPa)")
    ax = axes[-1]
    x = np.arange(len(surf_vars))
    width = 0.8 / (2 * len(leads))
    for k, (lead, color) in enumerate(zip(leads, SERIES_COLORS)):
        for j, (period, alpha) in enumerate((("train years", 1.0), ("2014-2015", 0.45))):
            v = (
                df[(df.lead_days == lead) & (df.period == period) & df.level.isna()]
                .set_index("variable")
                .loc[surf_vars]
            )
            ax.bar(
                x + (2 * k + j - len(leads)) * width + width / 2,
                v.target_std,
                width,
                color=color,
                alpha=alpha,
            )
    ax.axhline(1, color="#52514e", lw=0.8)
    ax.set_xticks(x, [s.replace("_", " ")[:14] for s in surf_vars], rotation=60, fontsize=8)
    ax.set_title("surface (light: 2014-2015)", fontsize=10)
    ax.set_ylabel("target std")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names), frameon=False)
    fig.suptitle(
        "Diffusion target (next_state - pred_state) * state_scaler: std over valid points, should be ~1"
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(out, "target_std.png"), dpi=110)
    plt.close(fig)


def plot_loss_share(df, out):
    d = df[df.period == "train years"]
    share = d.groupby(["lead_days", "variable"]).loss_contrib.sum()
    share = share / share.groupby("lead_days").transform("sum") * 100
    table = share.unstack("lead_days")
    table = table.loc[table.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(table))
    width = 0.8 / len(table.columns)
    for k, (lead, color) in enumerate(zip(table.columns, SERIES_COLORS)):
        ax.bar(
            x + (k - (len(table.columns) - 1) / 2) * width,
            table[lead],
            width,
            color=color,
            label=f"{lead}-day",
        )
    ax.set_xticks(x, table.index, rotation=40, ha="right", fontsize=9)
    ax.set_ylabel("share of loss at zero skill (%)")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#e5e4e0", lw=0.6)
    ax.set_title(
        "Loss balance: loss_coeff x E[target^2] per variable (training years)", fontsize=10
    )
    fig.tight_layout()
    fig.savefig(os.path.join(out, "loss_share.png"), dpi=110)
    plt.close(fig)
    return table


KEY_CHANNELS = [
    ("geopotential", 500, "Z500"),
    ("temperature", 850, "T850"),
    ("u_component_of_wind", 850, "U850"),
    ("2m_temperature", None, "T2m"),
    ("sea_surface_temperature", None, "SST"),
    ("total_precipitation", None, "TP"),
]


def key_rows(df):
    out = []
    for var, level, label in KEY_CHANNELS:
        sel = df[(df.variable == var) & (df.level.isna() if level is None else df.level == level)]
        out.append(sel.assign(channel=label))
    return pd.concat(out)


def grouped_bars(ax, table, colors, alphas=None, width_total=0.8):
    """table: index = x groups, columns = series."""
    x = np.arange(len(table))
    width = width_total / len(table.columns)
    for k, col in enumerate(table.columns):
        ax.bar(
            x + (k - (len(table.columns) - 1) / 2) * width,
            table[col],
            width,
            color=colors[k],
            alpha=(alphas[k] if alphas else 1.0),
            label=str(col),
        )
    ax.set_xticks(x, table.index)


def plot_summary(df, rt, out):
    k = key_rows(df)
    leads = sorted(k.lead_days.unique())
    order = [c[2] for c in KEY_CHANNELS]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    # (a) target std, training years (solid) vs 2014-2015 (light)
    ax = axes[0, 0]
    cols, colors, alphas = [], [], []
    for lead, color in zip(leads, SERIES_COLORS):
        for period, alpha in (("train years", 1.0), ("2014-2015", 0.45)):
            cols.append((lead, period))
            colors.append(color)
            alphas.append(alpha)
    table = k.pivot_table(
        index="channel", columns=["lead_days", "period"], values="target_std"
    ).reindex(order)[cols]
    table.columns = [f"{lead}-day, {period}" for lead, period in cols]
    grouped_bars(ax, table, colors, alphas)
    ax.axhline(1, color="#52514e", lw=0.8)
    ax.set_ylabel("std of (next - pred) x scaler")
    ax.set_title("(a) Diffusion target std (light: 2014-2015), ideal ~1", fontsize=10)
    ax.legend(frameon=False, fontsize=7, ncol=3)

    # (b) held-out / train ratio
    ax = axes[0, 1]
    ratio = k.pivot_table(
        index="channel", columns=["lead_days", "period"], values="target_std"
    ).reindex(order)
    ratio = pd.DataFrame(
        {
            f"{lead}-day": ratio[(lead, "2014-2015")] / ratio[(lead, "train years")]
            for lead in leads
        }
    )
    grouped_bars(ax, ratio, SERIES_COLORS)
    ax.axhline(1, color="#52514e", lw=0.8)
    ax.set_ylabel("target std 2014-2015 / training years")
    ax.set_title("(b) Out-of-sample vs in-sample residual size (1 = no gap)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)

    # (c) round trip
    ax = axes[1, 0]
    r = rt.assign(rel=rt.max_abs_err / rt.raw_std)
    r["check"] = [
        v.replace("_", " ")
        .replace("sea surface temperature", "SST")
        .replace("total precipitation", "TP")
        + ("" if pd.isna(lvl) else f" {int(lvl)}")
        for v, lvl in zip(r.variable, r.level)
    ]
    table = r.pivot_table(index="check", columns="quantity", values="rel", aggfunc="max").clip(
        lower=1e-9
    )
    grouped_bars(ax, table, SERIES_COLORS[3:])
    ax.set_yscale("log")
    ax.set_ylim(1e-9, 1)
    width = 0.8 / len(table.columns)
    for i, check in enumerate(table.index):
        for j, col in enumerate(table.columns):
            if table.loc[check, col] <= 1e-9:  # exactly reproduced, below the log axis
                ax.text(
                    i + (j - (len(table.columns) - 1) / 2) * width,
                    2e-9,
                    "exact",
                    rotation=90,
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="#52514e",
                )
    ax.axhline(1e-3, color="#52514e", lw=0.8, ls="--")
    ax.set_ylabel("max |error| / std of raw field")
    ax.set_title("(c) Round trip vs raw files (below dashed line = float rounding)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)

    # (d) sigma*
    ax = axes[1, 1]
    sig = (
        k[k.period == "train years"]
        .pivot_table(index="channel", columns="lead_days", values="sigma_star")
        .reindex(order)
    )
    sig.columns = [f"{c}-day" for c in sig.columns]
    grouped_bars(ax, sig, SERIES_COLORS)
    ax.axhline(0.5, color="#52514e", lw=0.8)
    ax.set_ylim(0, 0.7)
    ax.set_ylabel("sigma* = s / (1 + s)")
    ax.set_title(
        "(d) Noise level where signal = noise (training years; 0.5 for s = 1)", fontsize=10
    )
    ax.legend(frameon=False, fontsize=8)

    for ax in axes.flat:
        ax.grid(axis="y", color="#e5e4e0", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle("Normalization check summary", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "summary.png"), dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--leads", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--n-samples", type=int, default=120)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=os.path.join(GEOARCHES, "evalstore/normalization"))
    parser.add_argument(
        "--replot", action="store_true", help="Only redraw the plots from the CSVs in --out."
    )
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.replot:
        df = pd.read_csv(os.path.join(args.out, "normalization_stats.csv"))
        rt = pd.read_csv(os.path.join(args.out, "roundtrip.csv"))
    else:
        rows, rt_rows = [], []
        for lead in args.leads:
            for held_out in (False, True):
                r, rt = analyze(lead, MODELS[lead], held_out, args.n_samples, args.seed)
                rows += r
                rt_rows += rt
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(args.out, "normalization_stats.csv"), index=False)
        rt = pd.DataFrame(rt_rows)
        rt.to_csv(os.path.join(args.out, "roundtrip.csv"), index=False)

    plot_inputs(df, args.out)
    plot_target(df, args.out)
    share = plot_loss_share(df, args.out)
    plot_summary(df, rt, args.out)

    pd.set_option("display.width", 200)
    print("\n== Round trip vs raw files (max abs error / raw std)")
    rt["rel"] = rt.max_abs_err / rt.raw_std
    print(rt.groupby(["quantity", "variable", "level"], dropna=False).rel.max().to_string())
    print("\n== Normalized inputs, training years (mean / std over channels)")
    d = df[df.period == "train years"]
    for q in ("state", "next_state", "pred_state"):
        print(
            f"{q:11s} mean in [{d[f'{q}_mean'].min():+.2f}, {d[f'{q}_mean'].max():+.2f}], "
            f"std in [{d[f'{q}_std'].min():.2f}, {d[f'{q}_std'].max():.2f}]"
        )
    print("\n== Diffusion target std (valid points) | as trained (NaN->0) | sigma*")
    key = df[
        df.variable.isin(["sea_surface_temperature", "2m_temperature", "total_precipitation"])
        | ((df.variable == "geopotential") & (df.level == 500))
        | ((df.variable == "temperature") & (df.level == 850))
    ]
    key = key.assign(
        channel=[
            v if pd.isna(lvl) else f"{v}@{int(lvl)}" for v, lvl in zip(key.variable, key.level)
        ]
    )
    for value in ("target_std", "target_as_trained_std", "sigma_star"):
        print(f"\n{value}:")
        print(
            key.pivot_table(index="channel", columns=["lead_days", "period"], values=value)
            .round(2)
            .to_string()
        )
    print("\n== Loss share at zero skill (%), training years")
    print(share.round(1).to_string())
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
