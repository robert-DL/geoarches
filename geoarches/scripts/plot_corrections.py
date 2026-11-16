#!/usr/bin/env python3
"""
Plots the generative corrections x_n - d_n stored by
geoarches.inference.rollout.CycledForecast(residual_path=...), i.e. what the
direct n-day generative model adds to the det n-day rollout it is conditioned
on, for files laid out as
    <root>/<n>-days/member_<i>/residual_<init>.nc
with dims (time=init, lead_time [h], latitude, longitude[, level]).

Per <n>-days directory, written to <root>/<n>-days/plots/:
    maps.png     per field: mean correction (systematic part, over members,
                 inits and cycles), its member spread (stochastic part) and RMS.
    example.png  per field: the first correction of the first init, per member.
    bias_by_lead_<field>.png  signed mean correction (bias, over members and
                 inits) per lead.
    cases_<field>.png  signed correction values, not averaged: the first
                 correction of every init (rows) and member (columns).
Across all <n>-days directories, written to <root>/plots/:
    rms_vs_lead.png  global area-weighted RMS of the correction vs lead day,
                 total (solid) and of the member mean (dashed).
    mean_vs_lead.png  global area-weighted signed mean of the correction vs
                 lead day (line: mean over inits and members, band: their range).
All values are in physical units (denormalized, log transform inverted).

Usage:
    python plot_corrections.py <root> [--days 3 5]
"""

import argparse
import glob
import os

import cartopy.crs as ccrs
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

# (label, variable, level, scale to display units, display units)
FIELDS = [
    ("T2m", "2m_temperature", None, 1.0, "K"),
    ("SST", "sea_surface_temperature", None, 1.0, "K"),
    ("MSLP", "mean_sea_level_pressure", None, 0.01, "hPa"),
    ("Precip", "total_precipitation", None, 1000.0, "mm"),
    ("Z500", "geopotential", 500, 1 / 9.80665, "gpm"),
    ("T850", "temperature", 850, 1.0, "K"),
    ("U850", "u_component_of_wind", 850, 1.0, "mps"),
]
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def load(days_dir):
    """Lazily opens all members/inits of one <n>-days dir as
    {label: DataArray(member, time, lead_time, latitude, longitude)}."""
    members = sorted(glob.glob(os.path.join(days_dir, "member_*")))
    ds = xr.concat(
        [
            xr.open_mfdataset(
                sorted(glob.glob(os.path.join(m, "residual_*.nc"))),
                combine="nested",
                concat_dim="time",
            )
            for m in members
        ],
        dim="member",
    )
    fields = {}
    for label, var, level, scale, _ in FIELDS:
        if var not in ds:
            continue
        da = ds[var] if level is None else ds[var].sel(level=level)
        fields[label] = (da * scale).load()
    return fields


def global_rms(da):
    w = np.cos(np.deg2rad(da.latitude))
    return np.sqrt((da**2).weighted(w).mean(("latitude", "longitude")))


def draw_map(ax, da, cmap, vmin, vmax):
    im = ax.pcolormesh(
        da.longitude,
        da.latitude,
        da,
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        shading="auto",
        rasterized=True,
    )
    ax.coastlines(linewidth=0.4, color="#52514e")
    return im


def robust_max(da, q=0.99):
    return float(np.nanquantile(np.abs(da.values), q)) or 1.0


def plot_maps(fields, n, out):
    cols = ["Mean correction", "Member spread", "RMS"]
    fig, axes = plt.subplots(
        len(fields),
        3,
        figsize=(15, 2.6 * len(fields)),
        subplot_kw={"projection": ccrs.Robinson()},
        squeeze=False,
    )
    for row, (label, da) in enumerate(fields.items()):
        units = next(f[4] for f in FIELDS if f[0] == label)
        mean = da.mean(("member", "time", "lead_time"))
        spread = da.std("member").mean(("time", "lead_time"))
        rms = np.sqrt((da**2).mean(("member", "time", "lead_time")))
        vmax = robust_max(mean)
        smax = robust_max(rms)
        panels = [
            (mean, "RdBu_r", -vmax, vmax),
            (spread, "viridis", 0, smax),
            (rms, "viridis", 0, smax),
        ]
        for col, (field, cmap, lo, hi) in enumerate(panels):
            ax = axes[row, col]
            im = draw_map(ax, field, cmap, lo, hi)
            fig.colorbar(im, ax=ax, shrink=0.75, label=units)
            ax.set_title(f"{label}: {cols[col]}", fontsize=10)
    n_members, n_inits, n_leads = (
        fields[next(iter(fields))].sizes[d] for d in ("member", "time", "lead_time")
    )
    fig.suptitle(
        f"{n}-day generative correction x_n − d_n "
        f"({n_members} members × {n_inits} inits × {n_leads} cycles)"
    )
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_example(fields, n, out):
    labels = [name for name in ("T2m", "Z500", "Precip") if name in fields]
    first = fields[labels[0]]
    n_members = first.sizes["member"]
    init = first.time.values[0]
    lead = int(first.lead_time.values[0])
    fig, axes = plt.subplots(
        len(labels),
        n_members,
        figsize=(4.2 * n_members, 2.6 * len(labels)),
        subplot_kw={"projection": ccrs.Robinson()},
        squeeze=False,
    )
    for row, label in enumerate(labels):
        units = next(f[4] for f in FIELDS if f[0] == label)
        da = fields[label].isel(time=0, lead_time=0)
        vmax = robust_max(da)
        for m in range(n_members):
            im = draw_map(axes[row, m], da.isel(member=m), "RdBu_r", -vmax, vmax)
            axes[row, m].set_title(f"{label}, member {m}", fontsize=10)
        fig.colorbar(im, ax=axes[row, :].tolist(), shrink=0.75, label=units)
    fig.suptitle(
        f"{n}-day correction, init {np.datetime_as_string(init, unit='D')}, lead {lead // 24} d"
    )
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def field_units(label):
    return next(f[4] for f in FIELDS if f[0] == label)


def map_grid(nrows, ncols):
    return plt.subplots(
        nrows,
        ncols,
        figsize=(4.2 * ncols, 2.4 * nrows),
        subplot_kw={"projection": ccrs.Robinson()},
        squeeze=False,
    )


def plot_bias_by_lead(fields, n, plot_dir):
    for label, da in fields.items():
        bias = da.mean(("member", "time"))
        leads = bias.lead_time.values
        ncols = 4
        nrows = int(np.ceil(len(leads) / ncols))
        fig, axes = map_grid(nrows, ncols)
        vmax = robust_max(bias)
        for ax, lead in zip(axes.flat, leads):
            im = draw_map(ax, bias.sel(lead_time=lead), "RdBu_r", -vmax, vmax)
            ax.set_title(f"lead {int(lead) // 24} d", fontsize=10)
        for ax in axes.flat[len(leads) :]:
            ax.set_visible(False)
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label=field_units(label))
        fig.suptitle(
            f"{n}-day {label} correction bias per cycle "
            f"(mean over {da.sizes['member']} members × {da.sizes['time']} inits)"
        )
        fig.savefig(
            os.path.join(plot_dir, f"bias_by_lead_{label}.png"), dpi=110, bbox_inches="tight"
        )
        plt.close(fig)


def plot_cases(fields, n, plot_dir):
    for label, da in fields.items():
        da = da.isel(lead_time=0)
        lead = int(da.lead_time) // 24
        fig, axes = map_grid(da.sizes["time"], da.sizes["member"])
        vmax = robust_max(da)
        for row, init in enumerate(da.time.values):
            for m in range(da.sizes["member"]):
                im = draw_map(axes[row, m], da.isel(time=row, member=m), "RdBu_r", -vmax, vmax)
                axes[row, m].set_title(
                    f"{np.datetime_as_string(init, unit='D')}, member {m}", fontsize=9
                )
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.5, label=field_units(label))
        fig.suptitle(f"{n}-day {label} correction at lead {lead} d, per init and member")
        fig.savefig(os.path.join(plot_dir, f"cases_{label}.png"), dpi=100, bbox_inches="tight")
        plt.close(fig)


def global_mean(da):
    w = np.cos(np.deg2rad(da.latitude))
    return da.weighted(w).mean(("latitude", "longitude"))


def plot_mean_vs_lead(all_fields, out):
    labels = [f[0] for f in FIELDS if any(f[0] in fields for fields in all_fields.values())]
    ncols = 3
    nrows = int(np.ceil(len(labels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.2 * nrows), squeeze=False)
    for ax, label in zip(axes.flat, labels):
        for color, (n, fields) in zip(SERIES_COLORS, all_fields.items()):
            if label not in fields:
                continue
            gm = global_mean(fields[label]).stack(sample=("member", "time"))
            days = gm.lead_time.values / 24
            ax.fill_between(days, gm.min("sample"), gm.max("sample"), color=color, alpha=0.2, lw=0)
            ax.plot(days, gm.mean("sample"), color=color, lw=2, marker="o", ms=4, label=f"{n}-day")
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("lead (days)")
        ax.set_ylabel(f"global mean ({field_units(label)})")
        ax.grid(color="#e5e4e0", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes.flat[len(labels) :]:
        ax.set_visible(False)
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names), frameon=False)
    fig.suptitle(
        "Global mean of the generative correction per cycle (band: range over inits × members)"
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_rms_vs_lead(all_fields, out):
    labels = [f[0] for f in FIELDS if any(f[0] in fields for fields in all_fields.values())]
    ncols = 3
    nrows = int(np.ceil(len(labels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.2 * nrows), squeeze=False)
    for ax, label in zip(axes.flat, labels):
        units = next(f[4] for f in FIELDS if f[0] == label)
        for color, (n, fields) in zip(SERIES_COLORS, all_fields.items()):
            if label not in fields:
                continue
            da = fields[label]
            days = da.lead_time.values / 24
            total = global_rms(da).mean(("member", "time"))
            systematic = global_rms(da.mean("member")).mean("time")
            ax.plot(days, total, color=color, lw=2, marker="o", ms=4, label=f"{n}-day total")
            ax.plot(days, systematic, color=color, lw=2, ls="--", label=f"{n}-day member mean")
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("lead (days)")
        ax.set_ylabel(f"global RMS ({units})")
        ax.set_ylim(bottom=0)
        ax.grid(color="#e5e4e0", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes.flat[len(labels) :]:
        ax.set_visible(False)
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names), frameon=False)
    fig.suptitle("Size of the generative correction per cycle")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("root")
    parser.add_argument("--days", type=int, nargs="+", default=[3, 5])
    args = parser.parse_args()

    all_fields = {}
    for n in args.days:
        days_dir = os.path.join(args.root, f"{n}-days")
        if not glob.glob(os.path.join(days_dir, "member_*", "residual_*.nc")):
            print(f"No residuals in {days_dir}, skipping")
            continue
        fields = load(days_dir)
        all_fields[n] = fields
        plot_dir = os.path.join(days_dir, "plots")
        os.makedirs(plot_dir, exist_ok=True)
        plot_maps(fields, n, os.path.join(plot_dir, "maps.png"))
        plot_example(fields, n, os.path.join(plot_dir, "example.png"))
        plot_bias_by_lead(fields, n, plot_dir)
        plot_cases(fields, n, plot_dir)
        print(f"Wrote {plot_dir}")

    if all_fields:
        plot_dir = os.path.join(args.root, "plots")
        os.makedirs(plot_dir, exist_ok=True)
        plot_rms_vs_lead(all_fields, os.path.join(plot_dir, "rms_vs_lead.png"))
        plot_mean_vs_lead(all_fields, os.path.join(plot_dir, "mean_vs_lead.png"))
        print(f"Wrote {plot_dir}")


if __name__ == "__main__":
    main()
