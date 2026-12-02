#!/usr/bin/env python3
"""
Animated maps (GIF) of the residuals the generative models are trained to predict,
r_n(t) = ERA5(t) - d_n(t), with d_n(t) the n-day deterministic forecast valid at t
(AvgModule of archesW-s2s-2x2-doy-0..3, prediction store data/output/preds/awm-s2s-2x2-doy/
stepNN, the training pred_state), for n = 1, 3, 5 days (the 1 d, 3 d and 5 d models).

One GIF per (variable, window) of consecutive valid days, 2 x 2 panels per frame:
    ERA5 state | r_1 | r_3 | r_5
Colour scales are fixed per (variable, lead) over all windows (+-99th percentile of |r_n|
pooled over the windows), so windows can be compared directly, e.g. a year the det model
was trained on (in sample, residuals too small at large scales) with a later year (out of
sample, what the fine-tuned models were trained on). Panel titles give the cos-lat
weighted RMS (two southernmost rows excluded, decoder pole-row artifact).

Usage:
    python scripts/make_target_residual_videos.py \
        --windows 2016-01-01 2016-07-01 2010-01-01 --days 42 --workers 12
"""

import argparse
import os
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.colors import BoundaryNorm  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

GEOARCHES = os.environ.get("GEOARCHES", "/work/bk1450/b383170/repositories/geoarches/geoarches")
ERA5 = os.path.join(GEOARCHES, "data/era5_1x1_daily/full")
PRED = os.path.join(GEOARCHES, "data/output/preds/awm-s2s-2x2-doy")
LEADS = [1, 3, 5]
G = 9.80665
# label: (variable, pressure level, scale, unit, state colormap, state is signed)
FIELDS = {
    "SST": ("sea_surface_temperature", None, 1.0, "K", "viridis", False),
    "U850": ("u_component_of_wind", 850, 1.0, "m/s", "RdBu_r", True),
    "Z500": ("geopotential", 500, 1.0 / G, "gpm", "viridis", False),
    "T850": ("temperature", 850, 1.0, "K", "viridis", False),
}
# Det model training years (det_trained) vs later years.
DET_TRAIN = range(1979, 2014)
FT_TRAIN = range(2014, 2019)
INK = "#1f1f1e"


def describe(year):
    if year in DET_TRAIN:
        return "in sample for the det model (base gen training years)"
    if year in FT_TRAIN:
        return "out of sample for the det model (ft1418 training years)"
    return "held out for the det and gen models"


def select(ds, var, lev, level_dim):
    x = ds[var]
    return x.sel({level_dim: lev}) if lev is not None else x


def load_window(field, start, ndays):
    var, lev, sc, *_ = FIELDS[field]
    valid = pd.date_range(start, periods=ndays, freq="D")
    years = sorted({v.year for v in valid})
    era = xr.open_mfdataset([os.path.join(ERA5, f"era5_{y}_valid.nc") for y in years])
    obs = (
        select(era, var, lev, "pressure_level")
        .sel(valid_time=valid.values)
        .values.astype(np.float64)
        * sc
    )
    res = {}
    for n in LEADS:
        pred = xr.open_mfdataset(
            [os.path.join(PRED, f"step{n:02d}", f"era5_pred_{y}.nc") for y in years]
        )
        d = select(pred, var, lev, "level").sel(time=valid.values).values.astype(np.float64) * sc
        res[n] = obs - d
    lat, lon = era.latitude.values, era.longitude.values
    return obs, res, lat, lon, valid


def wrms(x, w):
    m = np.isfinite(x) & (w > 0)
    return np.sqrt(np.sum(w * m * np.nan_to_num(x) ** 2) / np.sum(w * m))


def norm(cmap, vmin, vmax, n):
    return plt.get_cmap(cmap).resampled(n), BoundaryNorm(np.linspace(vmin, vmax, n + 1), n)


def make(job):
    field, start, ndays, scales, out, fps = job
    var, lev, sc, unit, cmap_state, signed = FIELDS[field]
    obs, res, lat, lon, valid = load_window(field, start, ndays)
    w = (
        np.cos(np.deg2rad(lat))[:, None]
        * (np.arange(len(lat)) < len(lat) - 2)[:, None]
        * np.ones((1, len(lon)))
    )
    lo, hi = scales["state"]

    fig = plt.figure(figsize=(14, 8.2))
    proj = ccrs.Robinson(central_longitude=180)
    gs = fig.add_gridspec(
        2, 2, left=0.02, right=0.93, top=0.88, bottom=0.04, wspace=0.16, hspace=0.18
    )
    axes = [fig.add_subplot(gs[r, c], projection=proj) for r in range(2) for c in range(2)]
    specs = [("ERA5 state", obs, *norm(cmap_state, lo, hi, 20))]
    for n in LEADS:
        specs.append(
            (
                f"residual r_{n} = ERA5 - det {n}-day forecast",
                res[n],
                *norm("RdBu_r", -scales[n], scales[n], 20),
            )
        )
    meshes = []
    for ax, (title, data, cmap, nrm) in zip(axes, specs):
        mesh = ax.pcolormesh(
            lon, lat, data[0], cmap=cmap, norm=nrm, transform=ccrs.PlateCarree(), shading="auto"
        )
        ax.coastlines(lw=0.4, color="#52514e")
        ax.set_global()
        cb = fig.colorbar(mesh, ax=ax, fraction=0.03, pad=0.02)
        cb.formatter = FuncFormatter(lambda x, _: f"{x:.0f}" if abs(x) >= 100 else f"{x:.3g}")
        cb.update_ticks()
        cb.set_label(unit)
        meshes.append(mesh)
    sup = fig.suptitle("", fontsize=12, color=INK)
    year = pd.Timestamp(start).year

    def update(i):
        for mesh, (_, data, *_r) in zip(meshes, specs):
            mesh.set_array(data[i])
        axes[0].set_title(specs[0][0], fontsize=10, color=INK)
        for ax, n, (title, *_r) in zip(axes[1:], LEADS, specs[1:]):
            ax.set_title(f"{title}\nRMS {wrms(res[n][i], w):.2f} {unit}", fontsize=10, color=INK)
        sup.set_text(
            f"Generative training target, {field}: valid {valid[i]:%Y-%m-%d} (day {i + 1}/{len(valid)})\n"
            f"{year}: {describe(year)}"
        )
        return meshes

    frames = list(range(len(valid))) + [len(valid) - 1] * (3 * fps)
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"target_{field}_{pd.Timestamp(start):%Y-%m-%d}.gif")
    anim.save(path, writer=PillowWriter(fps=fps), dpi=100)
    plt.close(fig)
    return path


def scales_for(field, windows, ndays):
    """Fixed colour limits per (field, lead) pooled over all windows, and the state range."""
    pooled = {n: [] for n in LEADS}
    states = []
    for start in windows:
        obs, res, *_ = load_window(field, start, ndays)
        states.append(obs)
        for n in LEADS:
            pooled[n].append(np.abs(res[n][:, :-2]).ravel())
    out = {n: float(np.nanpercentile(np.concatenate(pooled[n]), 99)) for n in LEADS}
    lo, hi = np.nanpercentile(np.concatenate([s.ravel() for s in states]), [1, 99])
    if FIELDS[field][5]:
        hi = max(abs(lo), abs(hi))
        lo = -hi
    out["state"] = (float(lo), float(hi))
    return out


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--windows", nargs="+", default=["2016-01-01", "2016-07-01", "2010-01-01"])
    p.add_argument("--fields", nargs="+", default=list(FIELDS))
    p.add_argument("--days", type=int, default=42)
    p.add_argument("--fps", type=int, default=1)
    p.add_argument("--out", default=os.path.join(GEOARCHES, "evalstore/videos/training_targets"))
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    with Pool(min(args.workers, len(args.fields))) as pool:
        scales = dict(
            zip(
                args.fields,
                pool.starmap(scales_for, [(f, args.windows, args.days) for f in args.fields]),
            )
        )
    for f, s in scales.items():
        print(
            f,
            {
                k: (round(v, 3) if not isinstance(v, tuple) else tuple(round(x, 1) for x in v))
                for k, v in s.items()
            },
            flush=True,
        )
    jobs = [
        (f, w, args.days, scales[f], args.out, args.fps) for f in args.fields for w in args.windows
    ]
    with Pool(min(args.workers, len(jobs))) as pool:
        for path in pool.imap_unordered(make, jobs):
            print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
