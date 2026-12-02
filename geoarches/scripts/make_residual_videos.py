#!/usr/bin/env python3
"""
Animated maps (GIF) of how the forecast state and its residual evolve over a 42-day S2S
rollout, one file per (variable, init date).

Every frame is one lead day, 2 x 3 panels:
    top:    ERA5 state | member 0 state | ensemble-mean state
    bottom: residual of member 0 | residual of the ensemble mean | ensemble spread
with residual r = ERA5 - forecast (the convention of the generative training target) and
spread = standard deviation over the members. Colour scales are fixed over all lead days
(states: 1st-99th percentile of ERA5; residuals: +-99th percentile of |member-0 residual|;
spread: 0 .. that value), so the growth of the error is visible. Panel titles give the
cos-lat weighted RMS of the residuals and the mean spread (valid cells only).

Data: the 1.5 deg regridded rollouts (data/output/s2s/<tag>_1p5/member_<m>/) and 1.5 deg
ERA5 (data/era5_1p5x1p5_daily/full). GIF (Pillow), since no ffmpeg is available.

Usage:
    python scripts/make_residual_videos.py --tag s2s2020-awgen-1deg-ft1418 \
        --dates 2020-01-07 2020-04-01 2020-07-01 2020-10-01 --workers 16
"""

import argparse
import glob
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
S2S = os.path.join(GEOARCHES, "data/output/s2s")
ERA5 = os.path.join(GEOARCHES, "data/era5_1p5x1p5_daily/full")
G = 9.80665
# label: (variable, pressure level, scale, unit, state colormap, state is signed)
FIELDS = {
    "SST": ("sea_surface_temperature", None, 1.0, "K", "viridis", False),
    "U850": ("u_component_of_wind", 850, 1.0, "m/s", "RdBu_r", True),
    "Z500": ("geopotential", 500, 1.0 / G, "gpm", "viridis", False),
    "T850": ("temperature", 850, 1.0, "K", "viridis", False),
}
INK = "#1f1f1e"


def load(tag, init, field, days):
    var, lev, sc, *_ = FIELDS[field]
    files = sorted(
        glob.glob(os.path.join(S2S, f"{tag}_1p5", "member_*", f"output_{init:%Y-%m-%d}T00.nc")),
        key=lambda f: int(f.split("member_")[1].split("/")[0]),
    )
    fc = []
    for f in files:
        with xr.open_dataset(f) as ds:
            x = ds[var].isel(time=0)
            if lev is not None:
                x = x.sel(level=lev)
            fc.append(x.sel(lead_time=[24 * d for d in days]).values.astype(np.float64) * sc)
    fc = np.stack(fc)  # (member, day, lat, lon)
    valid = [init + pd.Timedelta(days=d) for d in days]
    years = sorted({v.year for v in valid})
    era = xr.open_mfdataset([os.path.join(ERA5, f"era5_{y}_valid.nc") for y in years])[var]
    if lev is not None:
        era = era.sel(pressure_level=lev)
    obs = era.sel(valid_time=[np.datetime64(v) for v in valid]).values.astype(np.float64) * sc
    lat = xr.open_dataset(files[0]).latitude.values
    lon = xr.open_dataset(files[0]).longitude.values
    return fc, obs, lat, lon, valid, len(files)


def wrms(x, w):
    m = np.isfinite(x)
    return np.sqrt(np.sum(w * m * np.nan_to_num(x) ** 2) / np.sum(w * m))


def wmean(x, w):
    m = np.isfinite(x)
    return np.sum(w * m * np.nan_to_num(x)) / np.sum(w * m)


def make(job):
    tag, init, field, days, out, fps = job
    init = pd.Timestamp(init)
    var, lev, sc, unit, cmap_state, signed = FIELDS[field]
    fc, obs, lat, lon, valid, n_mem = load(tag, init, field, days)
    mean = fc.mean(0)
    spread = fc.std(0, ddof=1)
    res_m0 = obs - fc[0]
    res_mean = obs - mean
    w = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], obs.shape[1:])

    lo, hi = np.nanpercentile(obs, [1, 99])
    if signed:
        hi = max(abs(lo), abs(hi))
        lo = -hi
    rlim = np.nanpercentile(np.abs(res_m0), 99)

    fig = plt.figure(figsize=(16, 7.4))
    proj = ccrs.Robinson(central_longitude=180)
    # Map columns plus thin colorbar columns: [map, map, map, cbar] per row.
    gs = fig.add_gridspec(
        2,
        4,
        width_ratios=[1, 1, 1, 0.035],
        left=0.01,
        right=0.95,
        top=0.88,
        bottom=0.08,
        wspace=0.04,
        hspace=0.2,
    )
    axes = [fig.add_subplot(gs[r, c], projection=proj) for r in range(2) for c in range(3)]

    # Discrete levels: easier to follow over time and they fit the 256-colour GIF palette
    # (continuous maps of three colormaps get quantised into grey bands).
    def norm(cmap, vmin, vmax, n):
        bounds = np.linspace(vmin, vmax, n + 1)
        return plt.get_cmap(cmap).resampled(n), BoundaryNorm(bounds, n)

    specs = [
        ("ERA5", obs, *norm(cmap_state, lo, hi, 20)),
        ("member 0", fc[0], *norm(cmap_state, lo, hi, 20)),
        (f"ensemble mean ({n_mem})", mean, *norm(cmap_state, lo, hi, 20)),
        ("residual ERA5 - member 0", res_m0, *norm("RdBu_r", -rlim, rlim, 20)),
        ("residual ERA5 - ensemble mean", res_mean, *norm("RdBu_r", -rlim, rlim, 20)),
        ("ensemble spread (std)", spread, *norm("Purples", 0, rlim, 10)),
    ]
    meshes = []
    for ax, (title, data, cmap, nrm) in zip(axes, specs):
        mesh = ax.pcolormesh(
            lon, lat, data[0], cmap=cmap, norm=nrm, transform=ccrs.PlateCarree(), shading="auto"
        )
        ax.coastlines(lw=0.4, color="#52514e")
        ax.set_global()
        meshes.append(mesh)
    cb_state = fig.colorbar(meshes[2], cax=fig.add_subplot(gs[0, 3]))
    cb_state.set_label(f"{field} [{unit}]")
    cb_res = fig.colorbar(meshes[4], cax=fig.add_subplot(gs[1, 3]))
    cb_res.set_label(f"residual ERA5 - forecast [{unit}]")
    cax_sp = axes[5].inset_axes([0.2, -0.06, 0.6, 0.04])
    cb_sp = fig.colorbar(meshes[5], cax=cax_sp, orientation="horizontal")
    cb_sp.set_label(f"spread [{unit}]", fontsize=8)
    cb_sp.ax.tick_params(labelsize=7)
    for cb in (cb_state, cb_res, cb_sp):
        cb.formatter = FuncFormatter(lambda x, _: f"{x:.0f}" if abs(x) >= 100 else f"{x:.3g}")
        cb.update_ticks()
    sup = fig.suptitle("", fontsize=13, color=INK)

    def update(i):
        for mesh, (_, data, *_r) in zip(meshes, specs):
            mesh.set_array(data[i])
        stats = [
            "",
            "",
            "",
            f"RMS {wrms(res_m0[i], w):.2f} {unit}",
            f"RMS {wrms(res_mean[i], w):.2f} {unit}",
            f"mean {wmean(spread[i], w):.2f} {unit}",
        ]
        for ax, (title, *_r), st in zip(axes, specs, stats):
            ax.set_title(f"{title}\n{st}" if st else title, fontsize=10, color=INK)
        sup.set_text(
            f"{tag}: {field}, init {init:%Y-%m-%d}, lead day {days[i]:2d} "
            f"(valid {valid[i]:%Y-%m-%d})"
        )
        return meshes

    # Hold the last frame for 3 extra seconds.
    frames = list(range(len(days))) + [len(days) - 1] * (3 * fps)
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"{field}_{init:%Y-%m-%d}.gif")
    anim.save(path, writer=PillowWriter(fps=fps), dpi=100)
    plt.close(fig)
    return path


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--tag", default="s2s2020-awgen-1deg-ft1418")
    p.add_argument(
        "--dates", nargs="+", default=["2020-01-07", "2020-04-01", "2020-07-01", "2020-10-01"]
    )
    p.add_argument("--fields", nargs="+", default=list(FIELDS))
    p.add_argument("--days", type=int, default=42)
    p.add_argument("--fps", type=int, default=1, help="lead days per second")
    p.add_argument("--out", default=None, help="default evalstore/videos/<tag>")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    out = args.out or os.path.join(GEOARCHES, "evalstore/videos", args.tag)
    days = list(range(1, args.days + 1))
    jobs = [(args.tag, d, f, days, out, args.fps) for d in args.dates for f in args.fields]
    with Pool(min(args.workers, len(jobs))) as pool:
        for path in pool.imap_unordered(make, jobs):
            print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
