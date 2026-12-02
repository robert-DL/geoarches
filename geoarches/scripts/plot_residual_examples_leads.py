#!/usr/bin/env python3
"""
True vs generated residual maps across the 1 deg lead 1 / 3 / 5 d models, base vs ft1418.

Data: the 2019 evaluation rollouts with stored corrections (submit_rollout_eval.sh,
evalstore/rollout_eval_2019/corrections/<tag>/<n>-days/member_*/); see
plot_residual_examples.py, whose loader is reused. At the first correction day n all
members share the det state d, so the true residual r = ERA5(t+n) - d is shared too (and is
the same for base and ft, which use the same det predictions).

One figure per field and init date, a row per lead model:
    true residual r | base member 0 | base member 1 | base mean of M | ft member 0 | ft member 1 | ft mean of M
One colour scale per row (98th percentile of |r|), so amplitudes compare directly within a
lead. Panel titles: pattern correlation with r and RMS(g) / RMS(r) (cos-lat weighted, the
two southernmost rows with the decoder's pole artifact excluded and masked).

Output: evalstore/rollout_eval_2019/compare_leads/maps/<field>_<init>.png

Usage: python scripts/plot_residual_examples_leads.py [--fields Z500 T850 ...] [--dates 2019-01-15 ...]
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_rollouts import FAMILIES, FIELDS, GEOARCHES, ROOT  # noqa: E402
from plot_residual_examples import DATES, SHOW, field, load_run  # noqa: E402

LEADS = ["1deg", "1deg-lead3d", "1deg-lead5d"]
RUN_LABEL = {"base": "not fine-tuned (base)", "ft1418": "fine-tuned (ft1418)"}
INK, INK2 = "#191919", "#666666"


def scores(val, r, w):
    ok = np.isfinite(val) & np.isfinite(r)
    ww = w * ok
    a, b = np.nan_to_num(val), np.nan_to_num(r)
    corr = (ww * a * b).sum() / np.sqrt((ww * a * a).sum() * (ww * b * b).sum())
    amp = np.sqrt((ww * a * a).sum() / (ww * b * b).sum())
    return corr, amp


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--fields", nargs="+", default=SHOW)
    p.add_argument("--dates", nargs="+", default=DATES)
    p.add_argument("--families", nargs="+", default=LEADS)
    args = p.parse_args()
    specs = {f[0]: f for f in FIELDS}
    out = os.path.join(ROOT, "compare_leads", "maps")
    os.makedirs(out, exist_ok=True)
    era5 = {}
    for fam in args.families:
        path = os.path.join(GEOARCHES, FAMILIES[fam]["era5"], "era5_2019_valid.nc")
        if path not in era5:
            era5[path] = xr.open_dataset(path).rename({"valid_time": "time"})
    ds0 = next(iter(era5.values()))
    lat, lon = ds0.latitude.values, ds0.longitude.values
    keep = (np.arange(len(lat)) < len(lat) - 2)[:, None]
    w = np.cos(np.deg2rad(lat))[:, None] * keep

    for f_lab in args.fields:
        spec = specs[f_lab]
        _, var, lev, sc, unit = spec
        for date in args.dates:
            init = pd.Timestamp(date)
            n_rows, n_cols = len(args.families), 7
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
            for i, fam in enumerate(args.families):
                cfg = FAMILIES[fam]
                n = cfg["n"]
                y = field(
                    era5[os.path.join(GEOARCHES, cfg["era5"], "era5_2019_valid.nc")].sel(
                        time=init + pd.Timedelta(days=n)
                    ),
                    var,
                    lev,
                    sc,
                    "pressure_level",
                )
                runs = {name: load_run(tag, n, init, spec) for name, tag in cfg["runs"].items()}
                r = np.where(keep, y - runs["base"][1], np.nan)
                lim = np.nanpercentile(np.abs(r), 98)
                panels = [("true residual r", r, None)]
                for name, (g, _) in runs.items():
                    panels += [
                        ("member 0", g[0], name),
                        ("member 1", g[1], name),
                        (f"mean of {len(g)} members", g.mean(0), name),
                    ]
                for j, (title, val, run) in enumerate(panels):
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
                    if run is None:
                        ax.set_title(
                            f"valid {init + pd.Timedelta(days=n):%Y-%m-%d}", fontsize=8, color=INK2
                        )
                    else:
                        corr, amp = scores(val, r, w)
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
                            fontweight="bold" if run is None else "normal",
                        )
                    if j == 0:
                        ax.text(
                            -0.06,
                            0.5,
                            f"lead {n} d model",
                            transform=ax.transAxes,
                            rotation=90,
                            ha="right",
                            va="center",
                            fontsize=10,
                            fontweight="bold",
                        )
                cax = fig.add_subplot(gs[i, n_cols])
                fig.colorbar(im, cax=cax, label=unit)
                cax.tick_params(labelsize=7.5)
            # group headers over the base and ft blocks
            for k, name in enumerate(["base", "ft1418"]):
                x0 = gs[0, 1 + 3 * k].get_position(fig).x0
                x1 = gs[0, 3 + 3 * k].get_position(fig).x1
                yy = 0.905
                fig.add_artist(
                    plt.Line2D([x0 + 0.005, x1 - 0.005], [yy - 0.012] * 2, color=INK2, lw=0.8)
                )
                fig.text(
                    (x0 + x1) / 2, yy, RUN_LABEL[name], ha="center", va="bottom", fontsize=10.5
                )
            fig.suptitle(
                f"{f_lab} ({unit}): generated correction g vs true residual r = ERA5 − det at the first "
                f"correction (day n), init {init:%Y-%m-%d}",
                x=0.01,
                ha="left",
                y=0.985,
                fontsize=11.5,
            )
            fig.text(
                0.01,
                0.945,
                "Colour scale per row: ±98th percentile of |r|. corr = pattern correlation "
                "with r; RMS ratio = RMS(g) / RMS(r) (1 = as energetic as the truth). Sampler: shift 1, "
                "25 Euler steps.",
                ha="left",
                fontsize=8.5,
                color=INK2,
            )
            fn = os.path.join(out, f"{f_lab}_{init:%Y-%m-%d}.png")
            fig.savefig(fn, dpi=110)
            plt.close(fig)
            print("wrote", fn, flush=True)


if __name__ == "__main__":
    main()
