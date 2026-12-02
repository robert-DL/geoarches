#!/usr/bin/env python3
"""
Maps of predicted vs true residuals for a few dates, from the 2019 evaluation rollouts
(submit_rollout_eval.sh / CycledForecast with stored corrections).

At the first correction day n (n = the model lead) all members start from the same det
state d = x_m - g_m, so the true residual r = ERA5(t+n) - d is shared. Per family and
field, one figure with a row per date and the columns
    true residual r | base member 0 | base member mean | ft member 0 | ft member mean
(member mean over all members). Each panel title gives the pattern correlation with r
and the RMS ratio RMS(g)/RMS(r) (cos-lat weighted, pole rows excluded). One colour scale
per row (98th percentile of |r|).

Output: evalstore/rollout_eval_2019/<family>/plots/examples_<field>.png

Usage:
    python scripts/plot_residual_examples.py --family 1deg 2p8-lead1d 2p8-lead3d 2p8-lead5d
"""

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from eval_rollouts import FAMILIES, FIELDS, GEOARCHES, ROOT, S2S  # noqa: E402

DATES = ["2019-01-15", "2019-04-15", "2019-07-15", "2019-10-15"]
SHOW = ["Z500", "T850", "U850", "T2m", "MSLP", "SST"]


def field(ds, var, level, scale, level_dim):
    x = ds[var]
    if level is not None:
        x = x.sel({level_dim: level})
    return x.values.astype(np.float64) * scale


def load_run(tag, n, init, spec):
    """Member corrections g (M, lat, lon) at the first correction day and member 0's det state."""
    pat = f"output_{init:%Y-%m-%d}T00.nc"
    files = sorted(
        glob.glob(os.path.join(S2S, tag, "member_*", pat))
        + glob.glob(os.path.join(S2S, tag, "rollout", "member_*", pat))
    )
    _, var, lev, sc, _ = spec
    g, d = [], None
    for f in files:
        m = os.path.basename(os.path.dirname(f))
        res = xr.open_dataset(
            os.path.join(
                ROOT, "corrections", tag, f"{n}-days", m, f"residual_{init:%Y-%m-%d}T00.nc"
            )
        )
        gi = field(res.isel(time=0, lead_time=0), var, lev, sc, "level")
        g.append(gi)
        if d is None:
            st = xr.open_dataset(f)
            i = int(np.where(st.lead_time.values // 24 == n)[0][0])
            d = field(st.isel(time=0, lead_time=i), var, lev, sc, "level") - gi
            st.close()
        res.close()
    return np.stack(g), d


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--family", nargs="+", default=["1deg", "2p8-lead1d", "2p8-lead3d", "2p8-lead5d"]
    )
    p.add_argument("--fields", nargs="+", default=SHOW)
    args = p.parse_args()
    specs = {f[0]: f for f in FIELDS}
    for fam in args.family:
        cfg = FAMILIES[fam]
        n = cfg["n"]
        era5 = xr.open_dataset(os.path.join(GEOARCHES, cfg["era5"], "era5_2019_valid.nc")).rename(
            {"valid_time": "time"}
        )
        lat, lon = era5.latitude.values, era5.longitude.values
        keep = (np.arange(len(lat)) < len(lat) - 2)[:, None]
        w = np.cos(np.deg2rad(lat))[:, None] * keep
        out = os.path.join(ROOT, fam, "plots")
        os.makedirs(out, exist_ok=True)
        for f_lab in args.fields:
            spec = specs[f_lab]
            _, var, lev, sc, unit = spec
            fig = plt.figure(figsize=(19, 2.55 * len(DATES)))
            for i, ds in enumerate(DATES):
                init = pd.Timestamp(ds)
                y = field(
                    era5.sel(time=init + pd.Timedelta(days=n)), var, lev, sc, "pressure_level"
                )
                runs = {name: load_run(tag, n, init, spec) for name, tag in cfg["runs"].items()}
                r = (
                    y - runs["base"][1]
                )  # shared at the first correction (same det state for all members)
                r = np.where(keep, r, np.nan)
                lim = np.nanpercentile(np.abs(r), 98)
                panels = [("true residual r", r)]
                for name, (g, _) in runs.items():
                    panels += [
                        (f"{name}: member 0", g[0]),
                        (f"{name}: mean of {len(g)}", g.mean(0)),
                    ]
                for j, (title, val) in enumerate(panels):
                    val = np.where(keep, val, np.nan)
                    ax = fig.add_subplot(
                        len(DATES),
                        len(panels),
                        i * len(panels) + j + 1,
                        projection=ccrs.Robinson(),
                    )
                    im = ax.pcolormesh(
                        lon,
                        lat,
                        val,
                        cmap="RdBu_r",
                        vmin=-lim,
                        vmax=lim,
                        transform=ccrs.PlateCarree(),
                        shading="auto",
                    )
                    ax.coastlines(lw=0.35, color="#52514e")
                    ax.set_global()
                    if j == 0:
                        ax.set_title(f"{init:%Y-%m-%d} +{n}d: {title}", fontsize=8)
                    else:
                        ok = np.isfinite(val) & np.isfinite(r)
                        ww = w * ok
                        a, b = np.nan_to_num(val), np.nan_to_num(r)
                        corr = (ww * a * b).sum() / np.sqrt(
                            (ww * a * a).sum() * (ww * b * b).sum()
                        )
                        amp = np.sqrt((ww * a * a).sum() / (ww * b * b).sum())
                        ax.set_title(f"{title}\ncorr {corr:+.2f}, RMS ratio {amp:.2f}", fontsize=8)
                    if j == len(panels) - 1:
                        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label=unit)
            fig.suptitle(
                f"{fam}: {f_lab} correction g vs true residual r = ERA5 - det at the first correction (day {n}), 2019",
                fontsize=11,
            )
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            fig.savefig(os.path.join(out, f"examples_{f_lab}.png"), dpi=100)
            plt.close(fig)
            print(f"{fam}: wrote examples_{f_lab}.png", flush=True)


if __name__ == "__main__":
    main()
