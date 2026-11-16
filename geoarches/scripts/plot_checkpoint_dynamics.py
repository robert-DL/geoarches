#!/usr/bin/env python3
"""
Plots the outputs of checkpoint_dynamics.py (<root>/<n>-days/{scores,spectra}.csv,
fields.nc) for all leads found under <root>, into <root>/plots/:

  scores_vs_step.png   metrics vs training step, mean over inits; color = lead,
                       solid = validation dates, dashed = training dates.
  spectra_<VAR>.png    per lead (columns): scale-dependent correlation of the
                       ensemble-mean correction with the truth residual and power
                       ratio member/truth vs zonal wavenumber (25-65 deg N/S);
                       color = checkpoint (light = early), solid = val, dashed = train.
  maps_<VAR>_<set>.png per-gridpoint scores over the inits of one set: MSE skill of
                       the ensemble mean vs the det prediction (1 - MSE_ens/MSE_det)
                       and amplitude ratio RMS(member) / RMS(truth residual);
                       rows = lead, columns = checkpoint.

Usage:
    python plot_checkpoint_dynamics.py <root> [--variables Z500 T850 ...]
"""

import argparse
import glob
import os
import sys

import cartopy.crs as ccrs
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

LEAD_COLORS = {1: "#2a78d6", 3: "#eb6834", 5: "#1baf7a", 7: "#6250d6"}
SET_STYLES = {"val": "-", "train": "--"}
METRICS = [
    ("corr_member", "corr(member, truth)", 0.0),
    ("corr_ensmean", "corr(ens. mean, truth)", 0.0),
    ("msss", "MSE skill ens. mean vs det", 0.0),
    ("amp_member", "RMS(member) / RMS(truth)", 1.0),
    ("spread_skill", "spread / skill", 1.0),
]


def leads(root):
    out = {}
    for d in sorted(glob.glob(os.path.join(root, "*-days"))):
        n = int(os.path.basename(d).split("-")[0])
        if glob.glob(os.path.join(d, "scores*.csv")):
            out[n] = d
    return out


def read_csvs(d, name):
    """Concatenates <name>.csv and the per-chunk <name>_<tag>.csv files of a lead."""
    return pd.concat(
        [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, f"{name}*.csv")))],
        ignore_index=True,
    )


def style_ax(ax):
    ax.grid(color="#e5e4e0", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_scores(dirs, variables, out):
    fig, axes = plt.subplots(
        len(METRICS),
        len(variables),
        figsize=(3.3 * len(variables), 2.5 * len(METRICS)),
        squeeze=False,
        sharex=True,
    )
    n_init = {}
    for n, d in dirs.items():
        df = read_csvs(d, "scores")
        n_init[n] = df.groupby("set").init.nunique().to_dict()
        mean = df.groupby(["set", "variable", "step"]).mean(numeric_only=True).reset_index()
        for col, var in enumerate(variables):
            for row, (m, label, ref) in enumerate(METRICS):
                ax = axes[row, col]
                for s, ls in SET_STYLES.items():
                    sub = mean[(mean.variable == var) & (mean.set == s)]
                    if len(sub):
                        ax.plot(
                            sub.step / 1000,
                            sub[m],
                            color=LEAD_COLORS.get(n, "k"),
                            ls=ls,
                            marker="o",
                            ms=3,
                            lw=1.6,
                            label=f"{n}-day {s}",
                        )
                if ref is not None:
                    ax.axhline(ref, color="#52514e", lw=0.8)
                ax.set_title(f"{var}: {label}", fontsize=9)
                style_ax(ax)
    for ax in axes[-1]:
        ax.set_xlabel("training step (k)")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names), frameon=False)
    counts = ", ".join(f"{n}-day {c}" for n, c in n_init.items())
    fig.suptitle(
        f"First correction step vs checkpoint (mean over inits: {counts}; solid: val 2014, dashed: train 2010)",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    fig.savefig(out, dpi=100)
    plt.close(fig)


def plot_spectra(dirs, var, out):
    fig, axes = plt.subplots(2, len(dirs), figsize=(4.2 * len(dirs), 6.4), squeeze=False)
    for col, (n, d) in enumerate(dirs.items()):
        sp = read_csvs(d, "spectra")
        # Chunks hold sums over their own inits; add them up per (step, set, variable, k).
        sp = sp.groupby(["step", "set", "variable", "wavenumber"], as_index=False).sum(
            numeric_only=True
        )
        sp = sp[(sp.variable == var) & (sp.wavenumber >= 1)]
        steps = sorted(sp.step.unique())
        cmap = plt.get_cmap("viridis_r")
        for i, step in enumerate(steps):
            color = cmap(0.15 + 0.85 * i / max(len(steps) - 1, 1))
            for s, ls in SET_STYLES.items():
                q = sp[(sp.step == step) & (sp.set == s)]
                if not len(q):
                    continue
                corr = q.cross_ensmean / np.sqrt(q.pow_truth * q.pow_ensmean)
                axes[0, col].plot(
                    q.wavenumber, corr, color=color, ls=ls, lw=1.4, label=f"{step // 1000}k {s}"
                )
                axes[1, col].plot(
                    q.wavenumber, q.pow_member / q.pow_truth, color=color, ls=ls, lw=1.4
                )
        axes[0, col].axhline(0, color="#52514e", lw=0.8)
        axes[1, col].axhline(1, color="#52514e", lw=0.8)
        axes[1, col].set_yscale("log")
        axes[0, col].set_title(f"{n}-day: corr(ens. mean, truth) per wavenumber", fontsize=9)
        axes[1, col].set_title(f"{n}-day: power member / power truth", fontsize=9)
        for ax in axes[:, col]:
            ax.set_xscale("log")
            ax.set_xlabel("zonal wavenumber")
            style_ax(ax)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, names, loc="lower center", ncol=min(len(names), 10), frameon=False, fontsize=8
    )
    fig.suptitle(
        f"{var} correction, 25-65 deg N/S (light: early checkpoint; solid: val 2014, dashed: train 2010)"
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(out, dpi=100)
    plt.close(fig)


def plot_maps(dirs, var, split, out):
    data = {}
    for n, d in dirs.items():
        paths = sorted(glob.glob(os.path.join(d, "fields*.nc")))
        if not paths:
            continue
        ds = xr.concat([xr.open_dataset(p).sel(variable=var) for p in paths], dim="init")
        ds = ds.isel(init=np.where(ds.set.values == split)[0])
        mse_det = (ds.truth**2).mean("init")
        mse_ens = ((ds.truth - ds.ensmean) ** 2).mean("init")
        skill = 1 - mse_ens / mse_det
        amp = np.sqrt((ds.member0**2).mean("init") / mse_det)
        data[n] = (skill, amp)
    if not data:
        return
    steps = list(next(iter(data.values()))[0].step.values)
    fig, axes = plt.subplots(
        2 * len(data),
        len(steps),
        figsize=(3.0 * len(steps), 1.75 * 2 * len(data)),
        squeeze=False,
        subplot_kw={"projection": ccrs.Robinson()},
    )
    for r, (n, (skill, amp)) in enumerate(data.items()):
        for c, step in enumerate(steps):
            ax = axes[2 * r, c]
            im1 = ax.pcolormesh(
                skill.longitude,
                skill.latitude,
                skill.sel(step=step),
                cmap="RdBu_r",
                vmin=-1,
                vmax=1,
                shading="auto",
                rasterized=True,
                transform=ccrs.PlateCarree(),
            )
            ax.set_title(f"{n}-day {step // 1000}k: MSE skill", fontsize=8)
            ax = axes[2 * r + 1, c]
            im2 = ax.pcolormesh(
                amp.longitude,
                amp.latitude,
                amp.sel(step=step),
                cmap="magma",
                vmin=0,
                vmax=1.5,
                shading="auto",
                rasterized=True,
                transform=ccrs.PlateCarree(),
            )
            ax.set_title(f"{n}-day {step // 1000}k: amplitude ratio", fontsize=8)
    for ax in axes.ravel():
        ax.set_global()
        ax.coastlines(linewidth=0.4, color="#52514e")
    fig.subplots_adjust(right=0.86, hspace=0.35, wspace=0.08)
    fig.colorbar(im1, cax=fig.add_axes([0.88, 0.53, 0.015, 0.35]), label="1 - MSE ens / MSE det")
    fig.colorbar(im2, cax=fig.add_axes([0.88, 0.1, 0.015, 0.35]), label="RMS member / RMS truth")
    n_inits = int((ds.set.values == split).sum())
    fig.suptitle(f"{var}, per grid point over the {n_inits} {split} inits")
    fig.savefig(out, dpi=90)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("root")
    parser.add_argument(
        "--variables", nargs="+", default=["Z500", "T850", "T2m", "U850", "Q700", "SST"]
    )
    parser.add_argument(
        "--maps-only", action="store_true", help="Only redraw the per-grid-point maps."
    )
    args = parser.parse_args()
    dirs = leads(args.root)
    if not dirs:
        sys.exit(
            f"no <n>-days/scores*.csv under {args.root}; did checkpoint_dynamics.py fail? (see logs/)"
        )
    out = os.path.join(args.root, "plots")
    os.makedirs(out, exist_ok=True)
    if not args.maps_only:
        plot_scores(dirs, args.variables, os.path.join(out, "scores_vs_step.png"))
    for var in args.variables:
        if not args.maps_only:
            plot_spectra(dirs, var, os.path.join(out, f"spectra_{var}.png"))
        for split in ("val", "train"):
            plot_maps(dirs, var, split, os.path.join(out, f"maps_{var}_{split}.png"))
    print("wrote", out)


if __name__ == "__main__":
    main()
