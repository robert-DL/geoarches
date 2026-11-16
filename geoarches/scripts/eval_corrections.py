#!/usr/bin/env python3
"""
Compares the generative corrections stored by
geoarches.inference.rollout.CycledForecast(residual_path=...) against ERA5,
and plots the RMSE of the cycled forecasts against baselines.

1. First correction step only (lead n days), native 1 deg grid:
   the det pred_state is recovered as d_n = x_n - r_n from the stored state
   x_n (<rollout_dir>/member_<i>/output_<init>.nc) and correction r_n
   (<root>/<n>-days/member_<i>/residual_<init>.nc). This is exact for the
   fields below, which are not truncated by process_output, except Q700
   (clipped at 0, rare at 700 hPa). The ground-truth
   residual is ERA5(t+n) - d_n, i.e. the correction the generative model
   should have added. Written to <root>/vs_truth/:
       <n>-days/vs_truth_<field>.png  for one init per season (rows, see
                 MAP_MONTHS): truth residual and the corrections of members
                 0 and 1 (the ensemble mean is not a physical realization,
                 so it is not shown).
       first_step_scores.png  per init: RMSE of d_n (= RMS of the truth
                 residual), of the corrected ensemble mean and of single
                 members, and the pattern correlation of each member's
                 correction with the truth residual (mean and range).
       first_step_scores.csv  the same numbers.

2. RMSE vs lead day on the 1.5 deg evaluation grid (era5_1p5x1p5_daily),
   for the same inits, written to <root>/plots/rmse_vs_lead.png. Ensemble
   models: RMSE of the ensemble mean (solid) and mean RMSE of single members
   (dashed). The det baseline is scored the same way, as the ensemble of
   the 4 det seeds.

Rollouts are read from data/output/s2s/<MODELS[n]>-corrections<tag>[_1p5]
(tag e.g. "-2010", empty for 2015), the det baseline from --det-glob.

Usage:
    python eval_corrections.py <root> [--days 1 3 5] [--tag -2010 --det-glob ...]
"""

import argparse
import glob
import os

import cartopy.crs as ccrs
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

GEOARCHES = os.environ.get("GEOARCHES", "/work/bk1450/b383170/repositories/geoarches/geoarches")
S2S = os.path.join(GEOARCHES, "data/output/s2s")
ERA5_1X1 = os.path.join(GEOARCHES, "data/era5_1x1_daily/full")
ERA5_1P5 = os.path.join(GEOARCHES, "data/era5_1p5x1p5_daily/full")

# (label, variable, level, scale to display units, display units)
FIELDS = [
    ("T850", "temperature", 850, 1.0, "K"),
    ("Z500", "geopotential", 500, 1 / 9.80665, "gpm"),
    ("SST", "sea_surface_temperature", None, 1.0, "K"),
    ("U850", "u_component_of_wind", 850, 1.0, "m/s"),
    ("V850", "v_component_of_wind", 850, 1.0, "m/s"),
    ("Q700", "specific_humidity", 700, 1000.0, "g/kg"),
]
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
# Init months shown in the vs_truth maps, one per season.
MAP_MONTHS = [1, 4, 7, 10]


# Generative model per target lead in days.
MODELS = {
    1: "awgen-s2s-2x2-doy-depth2",
    3: "awgen-s2s-2x2-doy-depth2-lead3d",
    5: "awgen-s2s-2x2-doy-depth2-lead5d",
    7: "awgen-s2s-2x2-doy-depth2-lead7d",
}
# Other model families, selected with --family.
FAMILIES = {
    "depth2": dict(MODELS),
    "stdnorm": {n: f"awgen-s2s-2x2-doy-stdnorm-lead{n}d" for n in (1, 3, 5)},
    "z500t850": {n: f"awgen-s2s-2x2-doy-z500t850-lead{n}d" for n in (3, 5)},
    "z500t850-ft1415": {n: f"awgen-s2s-2x2-doy-z500t850-lead{n}d-ft1415" for n in (3, 5)},
    "zsnorm": {3: "awgen-s2s-2x2-doy-zsnorm-lead3d"},
    "zsnorm-prio": {n: f"awgen-s2s-2x2-doy-zsnorm-prio-lead{n}d" for n in (3, 5)},
}
DET_GLOB = os.path.join(S2S, "archesW-s2s-2x2-doy-[0-3]_1p5")


def rollout_dir(n, tag="", grid=""):
    return os.path.join(S2S, f"{MODELS[n]}-corrections{tag}{grid}")


# label -> list of member dirs holding output_<init>.nc on the 1.5 deg grid.
def rmse_models(days, tag, det_glob):
    models = {"det 4 seeds": sorted(glob.glob(det_glob))}
    for n in sorted(days):
        label = "1-day gen" if n == 1 else f"{n}-day gen cycled"
        members = sorted(glob.glob(os.path.join(rollout_dir(n, tag, "_1p5"), "member_*")))
        if n == 1 and not members and not tag:
            # The standard 1-day rollout, same model and seeds.
            members = [os.path.join(S2S, f"{MODELS[1]}_1p5/member_{m}") for m in range(4)]
        models[label] = members
    return models


def select(ds, var, level, scale):
    da = ds[var]
    level_dim = "pressure_level" if "pressure_level" in da.dims else "level"
    if level is not None:
        da = da.sel({level_dim: level})
    return da * scale


def open_era5(path, year):
    """ERA5 for `year` and the next one (42-day leads from December inits)."""
    return xr.open_mfdataset([os.path.join(path, f"era5_{y}_valid.nc") for y in (year, year + 1)])


def weights(da):
    return np.cos(np.deg2rad(da.latitude))


def rms(da):
    return float(np.sqrt((da**2).weighted(weights(da)).mean(("latitude", "longitude"))))


def pattern_corr(a, b):
    w = weights(a)
    mask = a.notnull() & b.notnull()
    a, b = a.where(mask), b.where(mask)
    a = a - a.weighted(w).mean(("latitude", "longitude"))
    b = b - b.weighted(w).mean(("latitude", "longitude"))
    cov = (a * b).weighted(w).mean(("latitude", "longitude"))
    return float(
        cov
        / np.sqrt(
            (a**2).weighted(w).mean(("latitude", "longitude"))
            * (b**2).weighted(w).mean(("latitude", "longitude"))
        )
    )


def init_strings(days_dir):
    files = sorted(glob.glob(os.path.join(days_dir, "member_0", "residual_*.nc")))
    return [os.path.basename(f)[len("residual_") : -len(".nc")] for f in files]


def first_step(root, n, era5, tag):
    """Returns {label: (truth residual (init, lat, lon), corrections (init, member, lat, lon))}
    at lead n days, plus the init strings."""
    days_dir = os.path.join(root, f"{n}-days")
    inits = init_strings(days_dir)
    members = sorted(glob.glob(os.path.join(days_dir, "member_*")))
    lead = 24 * n
    out = {label: ([], []) for label, *_ in FIELDS}
    for init in inits:
        res = [
            xr.open_dataset(os.path.join(m, f"residual_{init}.nc"))
            .sel(lead_time=lead)
            .isel(time=0)
            for m in members
        ]
        states = [
            xr.open_dataset(
                os.path.join(rollout_dir(n, tag), os.path.basename(m), f"output_{init}.nc")
            )
            .sel(lead_time=lead)
            .isel(time=0)
            for m in members
        ]
        valid = pd.Timestamp(init) + pd.Timedelta(hours=lead)
        truth_ds = era5.sel(valid_time=valid)
        for label, var, level, scale, _ in FIELDS:
            r = xr.concat([select(ds, var, level, scale) for ds in res], dim="member").load()
            x = xr.concat([select(ds, var, level, scale) for ds in states], dim="member").load()
            d_members = x - r
            # The det rollout is the same for all members up to float rounding.
            spread = float(np.nanmax(np.abs(d_members - d_members.isel(member=0))))
            if spread > 1e-2 * float(np.nanstd(r)):
                print(f"WARNING {n}d {init} {label}: d_n differs across members by {spread:.3g}")
            d = d_members.mean("member")
            truth = select(truth_ds, var, level, scale).load() - d
            out[label][0].append(truth)
            out[label][1].append(r)
    times = pd.to_datetime(inits)
    fields = {
        label: (
            xr.concat(truth, dim=pd.Index(times, name="time")),
            xr.concat(corr, dim=pd.Index(times, name="time")),
        )
        for label, (truth, corr) in out.items()
    }
    return fields


def draw_map(ax, da, vmax):
    im = ax.pcolormesh(
        da.longitude,
        da.latitude,
        da,
        transform=ccrs.PlateCarree(),
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        shading="auto",
        rasterized=True,
    )
    ax.coastlines(linewidth=0.4, color="#52514e")
    return im


def plot_vs_truth(fields, n, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for label, (truth, corr) in fields.items():
        units = next(f[4] for f in FIELDS if f[0] == label)
        # One init per season, and two single members (the ensemble mean is
        # smoothed, not a realization).
        seasonal = truth.time.dt.month.isin(MAP_MONTHS)
        truth, corr = truth.sel(time=seasonal), corr.sel(time=seasonal)
        panels = [("ERA5 − d_n (truth)", lambda i: truth.isel(time=i))] + [
            (f"member {m}", lambda i, m=m: corr.isel(time=i, member=m)) for m in (0, 1)
        ]
        ntimes = truth.sizes["time"]
        fig, axes = plt.subplots(
            ntimes,
            len(panels),
            figsize=(4.2 * len(panels), 2.3 * ntimes),
            subplot_kw={"projection": ccrs.Robinson()},
            squeeze=False,
        )
        vmax = float(np.nanquantile(np.abs(truth.values), 0.99))
        for i in range(ntimes):
            date = pd.Timestamp(truth.time.values[i]).strftime("%Y-%m-%d")
            for j, (name, get) in enumerate(panels):
                im = draw_map(axes[i, j], get(i), vmax)
                axes[i, j].set_title(f"{date}: {name}", fontsize=9)
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.4, label=units)
        fig.suptitle(
            f"{n}-day model, {label} residual at lead {n} d: truth vs generative correction"
        )
        fig.savefig(os.path.join(out_dir, f"vs_truth_{label}.png"), dpi=90, bbox_inches="tight")
        plt.close(fig)


def first_step_scores(all_fields):
    rows = []
    for n, fields in all_fields.items():
        for label, (truth, corr) in fields.items():
            for i, t in enumerate(truth.time.values):
                tr, c = truth.isel(time=i), corr.isel(time=i)
                members = range(c.sizes["member"])
                corrs = [pattern_corr(c.isel(member=m), tr) for m in members]
                rows.append(
                    dict(
                        days=n,
                        field=label,
                        init=pd.Timestamp(t),
                        rmse_det=rms(tr),
                        rmse_gen_ensmean=rms(tr - c.mean("member")),
                        rmse_gen_member=np.mean([rms(tr - c.isel(member=m)) for m in members]),
                        # Calibrated: a member's correction is as large as the truth residual.
                        amplitude_ratio=np.mean([rms(c.isel(member=m)) for m in members])
                        / rms(tr),
                        corr_member=np.mean(corrs),
                        corr_member_min=np.min(corrs),
                        corr_member_max=np.max(corrs),
                    )
                )
    return pd.DataFrame(rows)


def plot_first_step_scores(scores, out):
    labels = [f[0] for f in FIELDS]
    fig, axes = plt.subplots(3, len(labels), figsize=(3.6 * len(labels), 9.6), squeeze=False)
    for col, label in enumerate(labels):
        ax_rmse, ax_corr, ax_amp = axes[0, col], axes[1, col], axes[2, col]
        units = next(f[4] for f in FIELDS if f[0] == label)
        for color, (n, df) in zip(SERIES_COLORS, scores[scores.field == label].groupby("days")):
            ax_rmse.plot(
                df.init, df.rmse_det, color=color, lw=2, ls=":", label=f"{n}-day: det d_n"
            )
            ax_rmse.plot(
                df.init,
                df.rmse_gen_ensmean,
                color=color,
                lw=2,
                marker="o",
                ms=4,
                label=f"{n}-day: gen ens. mean",
            )
            ax_rmse.plot(
                df.init,
                df.rmse_gen_member,
                color=color,
                lw=2,
                ls="--",
                label=f"{n}-day: gen member",
            )
            ax_corr.fill_between(
                df.init, df.corr_member_min, df.corr_member_max, color=color, alpha=0.2, lw=0
            )
            ax_corr.plot(
                df.init, df.corr_member, color=color, lw=2, marker="o", ms=4, label=f"{n}-day"
            )
            ax_amp.plot(
                df.init, df.amplitude_ratio, color=color, lw=2, marker="o", ms=4, label=f"{n}-day"
            )
        ax_rmse.set_title(f"{label}: RMSE at lead n", fontsize=10)
        ax_rmse.set_ylabel(units)
        ax_rmse.set_ylim(bottom=0)
        ax_corr.set_title(f"{label}: corr(member correction, truth)", fontsize=10)
        ax_corr.axhline(0, color="#52514e", lw=0.8)
        ax_amp.set_title(f"{label}: RMS(member correction) / RMS(truth)", fontsize=10)
        ax_amp.axhline(1, color="#52514e", lw=0.8)
        ax_amp.set_ylim(bottom=0)
        for ax in (ax_rmse, ax_corr, ax_amp):
            ax.tick_params(axis="x", labelrotation=45, labelsize=8)
            ax.grid(color="#e5e4e0", lw=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(
        "First correction step (lead n days), per init (correlation: mean over members, band: member range)"
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=120)
    plt.close(fig)


def rmse_vs_lead(models, inits, era5):
    """Returns {model: {label: (ensemble-mean RMSE, member RMSE)}} as DataArrays over lead_time,
    with the MSE averaged over inits before the square root."""
    result = {}
    for model, member_dirs in models.items():
        mse_mean = {label: [] for label, *_ in FIELDS}
        mse_member = {label: [] for label, *_ in FIELDS}
        for init in inits:
            files = [os.path.join(d, f"output_{init}.nc") for d in member_dirs]
            missing = [f for f in files if not os.path.exists(f)]
            if missing:
                raise FileNotFoundError(f"{model}: {missing}")
            dss = [xr.open_dataset(f).isel(time=0) for f in files]
            valid = pd.Timestamp(init) + pd.to_timedelta(dss[0].lead_time.values, unit="h")
            truth_ds = era5.sel(valid_time=valid)
            for label, var, level, scale, _ in FIELDS:
                fc = xr.concat([select(ds, var, level, scale) for ds in dss], dim="member").load()
                truth = select(truth_ds, var, level, scale).load()
                truth = truth.rename(valid_time="lead_time").assign_coords(lead_time=fc.lead_time)
                w = weights(truth)
                sq = lambda e: (e**2).weighted(w).mean(("latitude", "longitude"))
                mse_mean[label].append(sq(fc.mean("member") - truth))
                mse_member[label].append(sq(fc - truth).mean("member"))
        result[model] = {
            label: (
                np.sqrt(xr.concat(mse_mean[label], "init").mean("init")),
                np.sqrt(xr.concat(mse_member[label], "init").mean("init")),
            )
            for label in mse_mean
        }
        print(f"RMSE done: {model}")
    return result


def plot_rmse_vs_lead(result, n_inits, year, out):
    labels = [f[0] for f in FIELDS]
    ncols = 3
    nrows = int(np.ceil(len(labels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 3.4 * nrows), squeeze=False)
    for ax, label in zip(axes.flat, labels):
        units = next(f[4] for f in FIELDS if f[0] == label)
        for color, (model, scores) in zip(SERIES_COLORS, result.items()):
            ens, member = scores[label]
            days = ens.lead_time.values / 24
            ax.plot(days, ens, color=color, lw=2, label=f"{model}: ens. mean")
            ax.plot(days, member, color=color, lw=1.5, ls="--", label=f"{model}: member")
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("lead (days)")
        ax.set_ylabel(f"RMSE ({units})")
        ax.set_ylim(bottom=0)
        ax.grid(color="#e5e4e0", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes.flat[len(labels) :]:
        ax.set_visible(False)
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles, names, loc="lower right", bbox_to_anchor=(0.98, 0.08), frameon=False, fontsize=9
    )
    fig.suptitle(f"RMSE vs ERA5 on the 1.5° grid ({n_inits} inits, 1st of each month {year})")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("root")
    parser.add_argument("--days", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--tag", default="", help='Rollout dir suffix, e.g. "-2010".')
    parser.add_argument(
        "--family",
        default="depth2",
        choices=sorted(FAMILIES),
        help="Generative model family (rollout dir names).",
    )
    parser.add_argument("--det-glob", default=DET_GLOB, help="Det baseline dirs (1.5 deg).")
    parser.add_argument("--skip-first-step", action="store_true")
    parser.add_argument("--skip-rmse", action="store_true")
    args = parser.parse_args()
    MODELS.clear()
    MODELS.update(FAMILIES[args.family])

    out_dir = os.path.join(args.root, "vs_truth")
    os.makedirs(out_dir, exist_ok=True)

    inits = init_strings(os.path.join(args.root, f"{args.days[0]}-days"))
    year = pd.Timestamp(inits[0]).year

    if not args.skip_first_step:
        era5 = open_era5(ERA5_1X1, year)
        all_fields = {}
        for n in args.days:
            all_fields[n] = first_step(args.root, n, era5, args.tag)
            plot_vs_truth(all_fields[n], n, os.path.join(out_dir, f"{n}-days"))
            print(f"First step done: {n}-days")
        scores = first_step_scores(all_fields)
        scores.to_csv(os.path.join(out_dir, "first_step_scores.csv"), index=False)
        plot_first_step_scores(scores, os.path.join(out_dir, "first_step_scores.png"))
        print(
            scores.groupby(["days", "field"])[
                [
                    "rmse_det",
                    "rmse_gen_ensmean",
                    "rmse_gen_member",
                    "corr_member",
                    "amplitude_ratio",
                ]
            ].mean()
        )

    if not args.skip_rmse:
        result = rmse_vs_lead(
            rmse_models(args.days, args.tag, args.det_glob), inits, open_era5(ERA5_1P5, year)
        )
        os.makedirs(os.path.join(args.root, "plots"), exist_ok=True)
        plot_rmse_vs_lead(
            result, len(inits), year, os.path.join(args.root, "plots", "rmse_vs_lead.png")
        )
        rows = [
            dict(
                model=model,
                field=label,
                lead_days=int(lt) // 24,
                rmse_ensmean=float(e),
                rmse_member=float(m),
            )
            for model, scores in result.items()
            for label, (ens, member) in scores.items()
            for lt, e, m in zip(ens.lead_time.values, ens.values, member.values)
        ]
        pd.DataFrame(rows).to_csv(
            os.path.join(args.root, "plots", "rmse_vs_lead.csv"), index=False
        )


if __name__ == "__main__":
    main()
