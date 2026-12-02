#!/usr/bin/env python3
"""
Maps: true residual vs generated corrections of one model sampled with different inference
sigma grids (checkpoint_dynamics.py --shift/--num-steps; submit_ft1418_dynamics_shift.sh).

Runs whose processes drew the same initial noise show the same member, so the columns
compare the sampler alone (check: member patterns correlate ~1; see notes/RUNS.md on the two
noise families). One figure per field, a row per init date, the columns
    true residual r | <config>:<member0|member1|ensmean> ...
One colour scale per row (98th percentile of |r|). Panel titles: pattern correlation with r
and RMS(g) / RMS(r) (cos-lat weighted; rows at lat <= -88 with the decoder's pole artifact
masked).

Usage:
    python scripts/plot_shift_maps.py evalstore/shift_test --days 5 \\
        --columns s1_n25:member0 s3_n25:member0 s3_n50:member0 s1_n25:ensmean s3_n50:ensmean
Output: <root>/plots/maps_<field>.png
"""

import argparse
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

UNITS = {
    "Z500": "m",
    "T850": "K",
    "U850": "m/s",
    "V850": "m/s",
    "Q700": "g/kg",
    "T2m": "K",
    "MSLP": "hPa",
    "SST": "K",
}
SCALE = {"MSLP": 0.01}  # Pa -> hPa
KIND = {"member0": "member 0", "member1": "member 1", "ensmean": "mean of 8 members"}
INK, INK2 = "#191919", "#666666"


def label(cfg):
    m = re.fullmatch(r"s(\d+)_n(\d+)", cfg)
    return f"shift {m[1]}, {m[2]} steps" if m else cfg


def load(root, cfg, days, step):
    files = sorted(glob.glob(f"{root}/{cfg}/{days}-days/fields_c*.nc"))
    ds = xr.open_mfdataset(files, combine="nested", concat_dim="init")
    if step is not None:
        ds = ds.sel(step=step)
    else:
        ds = ds.isel(step=-1)
    return ds


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("root")
    p.add_argument("--days", type=int, default=5)
    p.add_argument(
        "--step", type=int, default=None, help="Checkpoint step (default: last in the file)."
    )
    p.add_argument(
        "--columns",
        nargs="+",
        default=[
            "s1_n25:member0",
            "s3_n25:member0",
            "s3_n50:member0",
            "s1_n25:ensmean",
            "s3_n50:ensmean",
        ],
    )
    p.add_argument("--fields", nargs="+", default=["Z500", "MSLP", "T850", "T2m"])
    p.add_argument(
        "--dates", nargs="+", default=["2019-01-15", "2019-04-15", "2019-07-15", "2019-10-15"]
    )
    p.add_argument("--title", default="5 d ft1418")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    cols = [c.split(":") for c in args.columns]
    data = {
        cfg: load(args.root, cfg, args.days, args.step)
        for cfg in dict.fromkeys(c for c, _ in cols)
    }
    ref = next(iter(data.values()))
    lat, lon = ref.latitude.values, ref.longitude.values
    keep = (lat > -88)[:, None]
    w = np.cos(np.deg2rad(lat))[:, None] * keep
    out = args.out or os.path.join(args.root, "plots")
    os.makedirs(out, exist_ok=True)

    for f_lab in args.fields:
        sc = SCALE.get(f_lab, 1.0)
        n_rows, n_cols = len(args.dates), len(cols) + 1
        fig = plt.figure(figsize=(3.0 * n_cols + 0.8, 1.9 * n_rows + 1.1))
        gs = fig.add_gridspec(
            n_rows,
            n_cols + 1,
            width_ratios=[1] * n_cols + [0.04],
            left=0.07,
            right=0.955,
            top=1 - 1.0 / (1.9 * n_rows + 1.1),
            bottom=0.03,
            wspace=0.04,
            hspace=0.3,
        )
        for i, date in enumerate(args.dates):
            sel = {cfg: ds.sel(variable=f_lab, init=date) for cfg, ds in data.items()}
            r = np.where(keep, sel[cols[0][0]].truth.values * sc, np.nan)
            lim = np.nanpercentile(np.abs(r), 98)
            panels = [("true residual r", None, r)] + [
                (f"{KIND[k]}\n{label(c)}", (c, k), sel[c][k].values * sc) for c, k in cols
            ]
            for j, (title, key, val) in enumerate(panels):
                val = np.where(keep, val, np.nan)
                ax = fig.add_subplot(gs[i, j], projection=ccrs.Robinson())
                im = ax.pcolormesh(
                    lon,
                    lat,
                    val,
                    cmap="RdBu_r",
                    vmin=-lim,
                    vmax=lim,
                    transform=ccrs.PlateCarree(),
                    shading="auto",
                    rasterized=True,
                )
                ax.coastlines(lw=0.35, color="#52514e")
                ax.set_global()
                ax.spines["geo"].set_edgecolor("#b0b0b0")
                if key is None:
                    ax.set_title(
                        f"valid {np.datetime64(date) + np.timedelta64(args.days, 'D')}",
                        fontsize=8,
                        color=INK2,
                    )
                    ax.text(
                        -0.06,
                        0.5,
                        f"init {date}",
                        transform=ax.transAxes,
                        rotation=90,
                        ha="right",
                        va="center",
                        fontsize=9.5,
                        fontweight="bold",
                    )
                else:
                    ok = np.isfinite(val) & np.isfinite(r)
                    ww = w * ok
                    a, b = np.nan_to_num(val), np.nan_to_num(r)
                    corr = (ww * a * b).sum() / np.sqrt((ww * a * a).sum() * (ww * b * b).sum())
                    amp = np.sqrt((ww * a * a).sum() / (ww * b * b).sum())
                    ax.set_title(f"corr {corr:+.2f}   RMS ratio {amp:.2f}", fontsize=8, color=INK)
                if i == 0:
                    ax.text(
                        0.5,
                        1.22,
                        title,
                        transform=ax.transAxes,
                        ha="center",
                        va="bottom",
                        fontsize=9,
                        fontweight="bold" if key is None else "normal",
                    )
            cax = fig.add_subplot(gs[i, n_cols])
            fig.colorbar(im, cax=cax, label=UNITS.get(f_lab, ""))
            cax.tick_params(labelsize=7.5)
        fig.suptitle(
            f"{f_lab}, {args.title}, lead {args.days} d: the same members sampled with different σ grids "
            f"(same initial noise)",
            x=0.01,
            ha="left",
            y=0.995,
            fontsize=11,
        )
        fig.text(
            0.01,
            1 - 0.42 / (1.9 * n_rows + 1.1),
            "Colour scale per row: ±98th percentile of |r|. "
            "RMS ratio = RMS(g) / RMS(r), 1 = as energetic as the truth.",
            fontsize=8.5,
            color=INK2,
        )
        fn = os.path.join(out, f"maps_{f_lab}.png")
        fig.savefig(fn, dpi=110)
        plt.close(fig)
        print("wrote", fn, flush=True)


if __name__ == "__main__":
    main()
