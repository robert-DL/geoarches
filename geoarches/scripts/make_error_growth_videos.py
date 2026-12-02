#!/usr/bin/env python3
"""
Animated maps (GIF) of how the error of a deterministic rollout grows over 42 days, next
to the generative ensemble started from the same analysis. One file per (variable, init).

Each frame is one lead day:
    row 1: ERA5 state | det forecast | gen member 0
    row 2: residual ERA5 - det | residual ERA5 - gen member 0 | residual ERA5 - gen ensemble mean
    row 3: cos-lat weighted RMS of the three residuals vs lead day (two southernmost rows
           excluded), drawn up to the current day
One fixed residual colour scale for all residual panels and lead days (+-99th percentile of
|ERA5 - det| over the 42 days), so the error growth is visible and det/gen are comparable.

Inputs at 1.5 deg: det rollout <det_dir>/[member_0/]output_<init>T00.nc (e.g. the AvgModule
rollout of scripts/det_rollout.py, or a single seed archesW-s2s-2x2-doy-0_1p5), gen rollout
data/output/s2s/<gen>/member_<m>/output_<init>T00.nc, ERA5 data/era5_1p5x1p5_daily/full.

Usage:
    python scripts/make_error_growth_videos.py --det data/output/s2s/det-avg-s2s-2x2-doy_1p5 \
        --gen s2s2020-awgen-1deg-ft1418_1p5 --dates 2020-01-07 2020-04-01 --label 2020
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
FIELDS = {
    "SST": ("sea_surface_temperature", None, 1.0, "K", "viridis", False),
    "U850": ("u_component_of_wind", 850, 1.0, "m/s", "RdBu_r", True),
    "Z500": ("geopotential", 500, 1.0 / G, "gpm", "viridis", False),
    "T850": ("temperature", 850, 1.0, "K", "viridis", False),
}
INK, MUTED, GRID = "#1f1f1e", "#8a8a86", "#e5e4e0"
# Line colours (reference categorical palette, fixed order): det, gen member 0, gen mean.
LINE = {"det": "#2a78d6", "gen member 0": "#eb6834", "gen ensemble mean": "#1baf7a"}


def read(path, var, lev, sc, days):
    with xr.open_dataset(path) as ds:
        x = ds[var].isel(time=0)
        if lev is not None:
            x = x.sel(level=lev)
        return x.sel(lead_time=[24 * d for d in days]).values.astype(np.float64) * sc


def load(det_dir, gen, init, field, days):
    var, lev, sc, *_ = FIELDS[field]
    name = f"output_{init:%Y-%m-%d}T00.nc"
    det_path = next(
        p
        for p in (os.path.join(det_dir, "member_0", name), os.path.join(det_dir, name))
        if os.path.exists(p)
    )
    det = read(det_path, var, lev, sc, days)
    files = sorted(
        glob.glob(os.path.join(S2S, gen, "member_*", name)),
        key=lambda f: int(f.split("member_")[1].split("/")[0]),
    )
    ens = np.stack([read(f, var, lev, sc, days) for f in files])
    valid = [init + pd.Timedelta(days=d) for d in days]
    era = xr.open_mfdataset(
        [os.path.join(ERA5, f"era5_{y}_valid.nc") for y in sorted({v.year for v in valid})]
    )[var]
    if lev is not None:
        era = era.sel(pressure_level=lev)
    obs = era.sel(valid_time=[np.datetime64(v) for v in valid]).values.astype(np.float64) * sc
    with xr.open_dataset(det_path) as ds:
        lat, lon = ds.latitude.values, ds.longitude.values
    return obs, det, ens, lat, lon, valid


def rms_series(res, w):
    m = np.isfinite(res)
    return np.sqrt(
        np.sum(w * m * np.nan_to_num(res) ** 2, axis=(-2, -1)) / np.sum(w * m, axis=(-2, -1))
    )


def norm(cmap, vmin, vmax, n):
    return plt.get_cmap(cmap).resampled(n), BoundaryNorm(np.linspace(vmin, vmax, n + 1), n)


def make(job):
    det_dir, gen, label, init, field, days, out, fps = job
    init = pd.Timestamp(init)
    var, lev, sc, unit, cmap_state, signed = FIELDS[field]
    obs, det, ens, lat, lon, valid = load(det_dir, gen, init, field, days)
    res = {"det": obs - det, "gen member 0": obs - ens[0], "gen ensemble mean": obs - ens.mean(0)}
    w = (np.cos(np.deg2rad(lat)) * (np.arange(len(lat)) < len(lat) - 2))[:, None] * np.ones(
        (1, len(lon))
    )
    rms = {k: rms_series(v, w) for k, v in res.items()}

    lo, hi = np.nanpercentile(obs, [1, 99])
    if signed:
        hi = max(abs(lo), abs(hi))
        lo = -hi
    rlim = np.nanpercentile(np.abs(res["det"]), 99)

    fig = plt.figure(figsize=(16, 10.2))
    proj = ccrs.Robinson(central_longitude=180)
    gs = fig.add_gridspec(
        3,
        4,
        width_ratios=[1, 1, 1, 0.035],
        height_ratios=[1, 1, 0.62],
        left=0.05,
        right=0.95,
        top=0.92,
        bottom=0.06,
        wspace=0.04,
        hspace=0.22,
    )
    axes = [fig.add_subplot(gs[r, c], projection=proj) for r in range(2) for c in range(3)]
    specs = [
        ("ERA5", obs, *norm(cmap_state, lo, hi, 20)),
        ("det forecast", det, *norm(cmap_state, lo, hi, 20)),
        ("gen member 0", ens[0], *norm(cmap_state, lo, hi, 20)),
        ("residual ERA5 - det", res["det"], *norm("RdBu_r", -rlim, rlim, 20)),
        ("residual ERA5 - gen member 0", res["gen member 0"], *norm("RdBu_r", -rlim, rlim, 20)),
        (
            f"residual ERA5 - gen ensemble mean ({len(ens)})",
            res["gen ensemble mean"],
            *norm("RdBu_r", -rlim, rlim, 20),
        ),
    ]
    meshes = []
    for ax, (title, data, cmap, nrm) in zip(axes, specs):
        meshes.append(
            ax.pcolormesh(
                lon,
                lat,
                data[0],
                cmap=cmap,
                norm=nrm,
                transform=ccrs.PlateCarree(),
                shading="auto",
            )
        )
        ax.coastlines(lw=0.4, color="#52514e")
        ax.set_global()
    fmt = FuncFormatter(lambda x, _: f"{x:.0f}" if abs(x) >= 100 else f"{x:.3g}")
    for row, mesh, lab in (
        (0, meshes[0], f"{field} [{unit}]"),
        (1, meshes[3], f"residual [{unit}]"),
    ):
        cb = fig.colorbar(mesh, cax=fig.add_subplot(gs[row, 3]))
        cb.formatter = fmt
        cb.update_ticks()
        cb.set_label(lab)

    axl = fig.add_subplot(gs[2, :3])
    lines, dots = {}, {}
    for k in res:
        axl.plot(days, rms[k], color=LINE[k], lw=1, alpha=0.25)  # full curve, faint
        (lines[k],) = axl.plot([], [], color=LINE[k], lw=2, label=k)
        (dots[k],) = axl.plot([], [], "o", color=LINE[k], ms=6)
    axl.set_xlim(0.5, days[-1] + 0.5)
    axl.set_ylim(0, 1.08 * max(np.nanmax(v) for v in rms.values()))
    axl.set_xlabel("lead day", color=INK)
    axl.set_ylabel(f"RMS residual [{unit}]", color=INK)
    axl.grid(color=GRID, lw=0.6)
    for s in ("top", "right"):
        axl.spines[s].set_visible(False)
    axl.legend(frameon=False, loc="upper left", fontsize=9)
    sup = fig.suptitle("", fontsize=13, color=INK)

    def update(i):
        for mesh, (_, data, *_r) in zip(meshes, specs):
            mesh.set_array(data[i])
        stats = ["", "", ""] + [f"RMS {rms[k][i]:.2f} {unit}" for k in res]
        for ax, (title, *_r), st in zip(axes, specs, stats):
            ax.set_title(f"{title}\n{st}" if st else title, fontsize=10, color=INK)
        for k in res:
            lines[k].set_data(days[: i + 1], rms[k][: i + 1])
            dots[k].set_data([days[i]], [rms[k][i]])
        sup.set_text(
            f"{field}: init {init:%Y-%m-%d}, lead day {days[i]:2d} (valid {valid[i]:%Y-%m-%d})   "
            f"det: {os.path.basename(det_dir.rstrip('/'))}, gen: {gen}"
        )
        return meshes

    frames = list(range(len(days))) + [len(days) - 1] * (3 * fps)
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"error_growth_{field}_{init:%Y-%m-%d}.gif")
    anim.save(path, writer=PillowWriter(fps=fps), dpi=90)
    plt.close(fig)
    return path


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--det", required=True, help="det rollout dir (1.5 deg)")
    p.add_argument(
        "--gen", required=True, help="gen rollout tag under data/output/s2s (1.5 deg, member_*)"
    )
    p.add_argument("--dates", nargs="+", required=True)
    p.add_argument("--fields", nargs="+", default=list(FIELDS))
    p.add_argument("--days", type=int, default=42)
    p.add_argument("--fps", type=int, default=1)
    p.add_argument("--label", default=None, help="output subdir, default <det>_vs_<gen>")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    label = args.label or f"{os.path.basename(args.det.rstrip('/'))}_vs_{args.gen}"
    out = os.path.join(GEOARCHES, "evalstore/videos/error_growth", label)
    days = list(range(1, args.days + 1))
    jobs = [
        (args.det, args.gen, label, d, f, days, out, args.fps)
        for d in args.dates
        for f in args.fields
    ]
    with Pool(min(args.workers, len(jobs))) as pool:
        for path in pool.imap_unordered(make, jobs):
            print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
