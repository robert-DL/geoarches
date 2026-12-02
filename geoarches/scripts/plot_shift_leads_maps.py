#!/usr/bin/env python3
"""
True vs generated residual maps of the 1 deg lead 1 / 3 / 5 d models, base vs ft1418, for one
inference sigma grid (checkpoint_dynamics.py output of submit_ft1418_dynamics_shift.sh with
MODELS, root/<base|ft>/<config>/<n>-days/fields_c*.nc, which hold members 0 and 1).

One figure per field, init date and config, a row per lead model:
    true residual r | base member 0 | base member 1 | base mean of 8 | ft member 0 | ft member 1 | ft mean of 8
One colour scale per row (98th percentile of |r|). Panel titles: pattern correlation with r and
RMS(g) / RMS(r) (cos-lat weighted; rows at lat <= -88 with the decoder's pole artifact masked).
Files of different configs share the name stem, so they can be flipped through.

Usage: python scripts/plot_shift_leads_maps.py [evalstore/shift_test_leads] --configs s1_n25 s3_n50
Output: <root>/plots/maps/<field>_<init>_<config>.png
"""

import argparse
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_shift_maps import INK, INK2, SCALE, UNITS, label  # noqa: E402

MODELS = {"base": "not fine-tuned (base)", "ft": "fine-tuned (ft1418)"}
COLS = [("member0", "member 0"), ("member1", "member 1"), ("ensmean", "mean of 8 members")]


def load(root, model, cfg, days):
    files = sorted(glob.glob(f"{root}/{model}/{cfg}/{days}-days/fields_c*.nc"))
    return xr.open_mfdataset(files, combine="nested", concat_dim="init").isel(step=-1)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("root", nargs="?", default="evalstore/shift_test_leads")
    p.add_argument("--configs", nargs="+", default=["s1_n25", "s3_n50"])
    p.add_argument("--leads", nargs="+", type=int, default=[1, 3, 5])
    p.add_argument("--fields", nargs="+", default=["Z500", "MSLP", "T850", "U850", "T2m", "SST"])
    p.add_argument(
        "--dates", nargs="+", default=["2019-01-15", "2019-04-15", "2019-07-15", "2019-10-15"]
    )
    args = p.parse_args()
    out = os.path.join(args.root, "plots", "maps")
    os.makedirs(out, exist_ok=True)

    for cfg in args.configs:
        data = {(d, m): load(args.root, m, cfg, d) for d in args.leads for m in MODELS}
        ref = next(iter(data.values()))
        lat, lon = ref.latitude.values, ref.longitude.values
        keep = (lat > -88)[:, None]
        w = np.cos(np.deg2rad(lat))[:, None] * keep
        for f_lab in args.fields:
            sc = SCALE.get(f_lab, 1.0)
            for date in args.dates:
                n_rows, n_cols = len(args.leads), 1 + len(MODELS) * len(COLS)
                fig = plt.figure(figsize=(20, 2.15 * n_rows + 1.0))
                gs = fig.add_gridspec(
                    n_rows,
                    n_cols + 1,
                    width_ratios=[1] * n_cols + [0.04],
                    left=0.065,
                    right=0.965,
                    top=0.83,
                    bottom=0.05,
                    wspace=0.04,
                    hspace=0.32,
                )
                for i, d in enumerate(args.leads):
                    sel = {m: data[(d, m)].sel(variable=f_lab, init=date).load() for m in MODELS}
                    r = np.where(keep, sel["base"].truth.values * sc, np.nan)
                    lim = np.nanpercentile(np.abs(r), 98)
                    panels = [("true residual r", None, r)]
                    for m in MODELS:
                        panels += [(title, m, sel[m][k].values * sc) for k, title in COLS]
                    for j, (title, m, val) in enumerate(panels):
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
                        if m is None:
                            valid = np.datetime64(date) + np.timedelta64(d, "D")
                            ax.set_title(f"valid {valid}", fontsize=8, color=INK2)
                            ax.text(
                                -0.06,
                                0.5,
                                f"lead {d} d model",
                                transform=ax.transAxes,
                                rotation=90,
                                ha="right",
                                va="center",
                                fontsize=10,
                                fontweight="bold",
                            )
                        else:
                            ok = np.isfinite(val) & np.isfinite(r)
                            ww = w * ok
                            a, b = np.nan_to_num(val), np.nan_to_num(r)
                            corr = (ww * a * b).sum() / np.sqrt(
                                (ww * a * a).sum() * (ww * b * b).sum()
                            )
                            amp = np.sqrt((ww * a * a).sum() / (ww * b * b).sum())
                            ax.set_title(
                                f"corr {corr:+.2f}   RMS ratio {amp:.2f}", fontsize=8, color=INK
                            )
                        if i == 0:
                            ax.text(
                                0.5,
                                1.28,
                                title,
                                transform=ax.transAxes,
                                ha="center",
                                va="bottom",
                                fontsize=9.5,
                                fontweight="bold" if m is None else "normal",
                            )
                    cax = fig.add_subplot(gs[i, n_cols])
                    fig.colorbar(im, cax=cax, label=UNITS.get(f_lab, ""))
                    cax.tick_params(labelsize=7.5)
                for k, m in enumerate(MODELS):
                    x0 = gs[0, 1 + 3 * k].get_position(fig).x0
                    x1 = gs[0, 3 + 3 * k].get_position(fig).x1
                    fig.add_artist(
                        plt.Line2D([x0 + 0.005, x1 - 0.005], [0.893] * 2, color=INK2, lw=0.8)
                    )
                    fig.text(
                        (x0 + x1) / 2, 0.905, MODELS[m], ha="center", va="bottom", fontsize=10.5
                    )
                fig.suptitle(
                    f"{f_lab} ({UNITS.get(f_lab, '')}): generated correction g vs true residual r, "
                    f"init {date}, sampler {label(cfg)}",
                    x=0.01,
                    ha="left",
                    y=0.985,
                    fontsize=11.5,
                )
                fig.text(
                    0.01,
                    0.945,
                    "Colour scale per row: ±98th percentile of |r|. corr = pattern correlation "
                    "with r; RMS ratio = RMS(g) / RMS(r) (1 = as energetic as the truth).",
                    ha="left",
                    fontsize=8.5,
                    color=INK2,
                )
                fn = os.path.join(out, f"{f_lab}_{date}_{cfg}.png")
                fig.savefig(fn, dpi=110)
                plt.close(fig)
                print("wrote", fn, flush=True)


if __name__ == "__main__":
    main()
