#!/usr/bin/env python3
"""
Compares the diffusion target under two state scalers (utils/normalization.py,
compute_state_scaler with state_normalization="pred"):

    current:      state_scaler = data_std / diff_std
    alternative:  state_scaler = data_std / std

where std and diff_std come from the residual stats file of the model's lead
(data/output/preds/awm-s2s-2x2-doy/stats/awm-s2s-2x2-doy_stepNN_residual_stats_1979-2013.nc):
std is the std of the det error (pred - era5), diff_std the std of its
day-to-day change. The vertical-velocity downweighting (/3) applies to both.

The target is linear in the scaler, so everything under the alternative follows
from the measured statistics of check_normalization.py (normalization_stats.csv):
target std scales by diff_std / std, the loss contributions by its square, and
sigma* = s / (1 + s) is recomputed.

Writes <dir>/scaler_comparison.csv and <dir>/scaler_comparison.png.

Usage:
    python compare_state_scaler.py [--dir evalstore/normalization]
"""

import argparse
import os

import matplotlib
import numpy as np
import pandas as pd
import xarray as xr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GEOARCHES = os.environ.get("GEOARCHES", "/work/bk1450/b383170/repositories/geoarches/geoarches")
STATS = os.path.join(
    GEOARCHES,
    "data/output/preds/awm-s2s-2x2-doy/stats/awm-s2s-2x2-doy_step{step:02d}_residual_stats_1979-2013.nc",
)
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
KEY_CHANNELS = [
    ("geopotential", 500, "Z500"),
    ("temperature", 850, "T850"),
    ("u_component_of_wind", 850, "U850"),
    ("2m_temperature", None, "T2m"),
    ("sea_surface_temperature", None, "SST"),
    ("total_precipitation", None, "TP"),
]


def residual_ratio(lead, variable, level):
    """diff_std / std of the det error for one channel."""
    with xr.open_dataset(STATS.format(step=lead)) as st:
        da = st[variable]
        if level is not None and not np.isnan(level):
            da = da.sel(level=level)
        return float(da.sel(statistic="diff_std") / da.sel(statistic="std"))


def build(df):
    ratios = {}
    for lead, var, level in (
        df[["lead_days", "variable", "level"]].drop_duplicates().itertuples(index=False)
    ):
        ratios[(lead, var, level if not pd.isna(level) else None)] = residual_ratio(
            lead, var, None if pd.isna(level) else level
        )
    df = df.copy()
    df["diff_over_std"] = [
        ratios[(ld, v, None if pd.isna(lv) else lv)]
        for ld, v, lv in zip(df.lead_days, df.variable, df.level)
    ]
    for col in ("target_std", "target_as_trained_std"):
        df[f"{col}_stdscaler"] = df[col] * df.diff_over_std
    df["loss_contrib_stdscaler"] = df.loss_contrib * df.diff_over_std**2
    s = df.target_as_trained_std_stdscaler
    df["sigma_star_stdscaler"] = s / (1 + s)
    return df


def key(df):
    out = []
    for var, level, label in KEY_CHANNELS:
        sel = df[(df.variable == var) & (df.level.isna() if level is None else df.level == level)]
        out.append(sel.assign(channel=label))
    return pd.concat(out)


def bars(ax, table, colors, alphas=None, hatches=None):
    x = np.arange(len(table))
    width = 0.8 / len(table.columns)
    for k, col in enumerate(table.columns):
        ax.bar(
            x + (k - (len(table.columns) - 1) / 2) * width,
            table[col],
            width,
            color=colors[k],
            alpha=alphas[k] if alphas else 1.0,
            hatch=hatches[k] if hatches else None,
            edgecolor="white",
            lw=0,
            label=str(col),
        )
    ax.set_xticks(x, table.index)


def plot(df, out):
    leads = sorted(df.lead_days.unique())
    k = key(df)
    order = [c[2] for c in KEY_CHANNELS]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))

    # (a) std / diff_std per pressure level = factor by which the current target is off
    ax = axes[0, 0]
    t = df[(df.period == "train years") & df.level.notna()]
    for color, var in zip(SERIES_COLORS, t.variable.unique()):
        for lead, ls in zip(leads, ("-", "--", ":")):
            v = t[(t.variable == var) & (t.lead_days == lead)]
            ax.plot(
                1 / v.diff_over_std,
                v.level,
                color=color,
                ls=ls,
                lw=1.8,
                label=var if lead == leads[0] else None,
            )
    ax.axvline(1, color="#52514e", lw=0.8)
    ax.set_ylim(1025, 25)
    ax.set_xlabel("std / diff_std  (= current target std / std-scaled target std)")
    ax.set_ylabel("pressure level (hPa)")
    ax.set_title(
        "(a) Error std over std of its daily change (solid 1-day, dashed 3-day, dotted 5-day)",
        fontsize=9,
    )
    ax.legend(frameon=False, fontsize=7)

    # (b) target std, current vs std scaler, training years
    for ax, period, letter in ((axes[0, 1], "train years", "b"), (axes[1, 0], "2014-2015", "c")):
        p = k[k.period == period]
        colors, alphas = [], []
        table = {}
        for lead, color in zip(leads, SERIES_COLORS):
            v = p[p.lead_days == lead].set_index("channel").reindex(order)
            table[f"{lead}-day, diff_std (current)"] = v.target_std
            table[f"{lead}-day, std"] = v.target_std_stdscaler
            colors += [color, color]
            alphas += [0.45, 1.0]
        bars(ax, pd.DataFrame(table), colors, alphas)
        ax.axhline(1, color="#52514e", lw=0.8)
        ax.set_ylabel("target std (valid points)")
        ax.set_title(
            f"({letter}) Target std, {period} (light: current diff_std scaler)", fontsize=9
        )
        ax.legend(frameon=False, fontsize=7, ncol=3)

    # (d) loss share by variable, current vs std scaler (3-day)
    ax = axes[1, 1]
    t = df[df.period == "train years"]
    share = {}
    for lead in leads:
        v = t[t.lead_days == lead]
        for col, name in (("loss_contrib", "diff_std"), ("loss_contrib_stdscaler", "std")):
            g = v.groupby("variable")[col].sum()
            share[f"{lead}-day, {name}"] = g / g.sum() * 100
    share = pd.DataFrame(share)
    share = share.loc[share.mean(axis=1).sort_values(ascending=False).index[:8]]
    colors = [c for c in SERIES_COLORS[: len(leads)] for _ in range(2)]
    bars(ax, share, colors, [0.45, 1.0] * len(leads))
    ax.set_xticks(
        np.arange(len(share)),
        [s.replace("_component_of_wind", "").replace("_", " ") for s in share.index],
        rotation=30,
        ha="right",
        fontsize=8,
    )
    ax.set_ylabel("share of loss at zero skill (%)")
    ax.set_title(
        "(d) Loss share per variable, training years (light: current diff_std scaler)", fontsize=9
    )
    ax.legend(frameon=False, fontsize=7, ncol=3)

    for ax in axes.flat:
        ax.grid(color="#e5e4e0", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(
        "State scaler: data_std / diff_std (current) vs data_std / std of the det error",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(out, "scaler_comparison.png"), dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dir", default=os.path.join(GEOARCHES, "evalstore/normalization"))
    args = parser.parse_args()

    df = build(pd.read_csv(os.path.join(args.dir, "normalization_stats.csv")))
    df.to_csv(os.path.join(args.dir, "scaler_comparison.csv"), index=False)
    plot(df, args.dir)

    pd.set_option("display.width", 200)
    k = key(df)
    for value in ("target_std", "target_std_stdscaler", "sigma_star", "sigma_star_stdscaler"):
        print(f"\n{value}:")
        print(
            k.pivot_table(index="channel", columns=["lead_days", "period"], values=value)
            .reindex([c[2] for c in KEY_CHANNELS])
            .round(2)
            .to_string()
        )
    t = df[df.period == "train years"]
    print(
        "\ntraining years, all channels (vertical velocity excluded, it is downweighted /3 in both):"
    )
    nv = t[t.variable != "vertical_velocity"]
    for col in ("target_std", "target_std_stdscaler"):
        print(
            f"  {col:22s} median {nv[col].median():.2f}, range [{nv[col].min():.2f}, {nv[col].max():.2f}]"
        )
    print(f"\nWrote {args.dir}/scaler_comparison.{{csv,png}}")


if __name__ == "__main__":
    main()
