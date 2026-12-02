#!/usr/bin/env python3
"""
Cumulative zonal power spectra: which fraction of the energy of the generative training
residual r = ERA5(t+n) - d_n(t+n) (n-day det forecast d_n) sits in zonal wavenumbers <= k.

    F(k) = sum_{k' <= k} c_k' P(k') / sum_{k'=0}^{N/2} c_k' P(k')
    P(k) = sum_inits sum_{25 <= |lat| <= 65} cos(lat) |X(k)|^2,  X = rfft over longitude,
    c_0 = c_{N/2} = 1, c_k = 2 otherwise (one-sided spectrum, Parseval: total = variance).

Computed on the full 1 deg grid (k = 0..180) from the fields*.nc of scripts/checkpoint_dynamics.py
(the spectra*.csv there stop at k = 60 and have no one-sided factor 2), for
    r                     the residual (target of the gen model)
    gen member            member-0 correction g of the gen model (base and last fine-tune step)
    gen ensemble mean     mean correction over the members
    ERA5 n-day change     ERA5(t+n) - ERA5(t), a smooth-weather reference of the same type
SST: land is set to 0 before the FFT (as in checkpoint_dynamics.py), which adds some power at
high k from the coastlines.

Outputs <root>/plots/cumulative_spectra.{png,csv} and cumulative_spectra_summary.csv
(F at k = 0, 3, 9, 20, 40, 60 and the k where F reaches 50 % / 90 %).

Usage:
    python scripts/plot_cumulative_spectra.py evalstore/checkpoint_dynamics_ft1418 --set 2019
"""

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

GEOARCHES = os.environ.get("GEOARCHES", "/work/bk1450/b383170/repositories/geoarches/geoarches")
ERA5 = os.path.join(GEOARCHES, "data/era5_1x1_daily/full")
# label -> (ERA5 variable, pressure level, scale as in checkpoint_dynamics.py)
ERA5_VARS = {
    "Z500": ("geopotential", 500, 1 / 9.80665),
    "T850": ("temperature", 850, 1.0),
    "U850": ("u_component_of_wind", 850, 1.0),
    "V850": ("v_component_of_wind", 850, 1.0),
    "Q700": ("specific_humidity", 700, 1000.0),
    "T2m": ("2m_temperature", None, 1.0),
    "MSLP": ("mean_sea_level_pressure", None, 1.0),
    "SST": ("sea_surface_temperature", None, 1.0),
}
LAT_BAND = (25.0, 65.0)
KS = [0, 3, 9, 20, 40, 60]
# Reference categorical palette, fixed order; the ERA5 reference is a recessive grey dashed line.
STYLE = {
    "residual r": dict(color="#2a78d6", lw=2.0, ls="-"),
    "gen member (ft)": dict(color="#eb6834", lw=1.5, ls="-"),
    "gen ensemble mean (ft)": dict(color="#1baf7a", lw=1.5, ls="-"),
    "ERA5 n-day change": dict(color="#8a8a86", lw=1.5, ls="--"),
}
INK, MUTED, GRID = "#1f1f1e", "#8a8a86", "#e5e4e0"


def power(x, lat):
    """x (init, lat, lon) -> one-sided, cos-lat weighted zonal power P(k) summed over inits and the band."""
    band = (np.abs(lat) >= LAT_BAND[0]) & (np.abs(lat) <= LAT_BAND[1])
    X = np.fft.rfft(np.nan_to_num(x[:, band, :].astype(np.float64)), axis=-1)
    n = x.shape[-1]
    c = np.full(X.shape[-1], 2.0)
    c[0] = 1.0
    if n % 2 == 0:
        c[-1] = 1.0
    w = np.cos(np.deg2rad(lat[band]))[None, :, None]
    return (w * c * np.abs(X) ** 2).sum(axis=(0, 1))


def era5_change(inits, n, var):
    name, lev, sc = ERA5_VARS[var]
    t0 = pd.to_datetime(inits)
    t1 = t0 + pd.Timedelta(days=n)
    years = sorted({t.year for t in t0} | {t.year for t in t1})
    ds = xr.open_mfdataset([os.path.join(ERA5, f"era5_{y}_valid.nc") for y in years])[name]
    if lev is not None:
        ds = ds.sel(pressure_level=lev)
    a = ds.sel(valid_time=t1.values).values * sc
    b = ds.sel(valid_time=t0.values).values * sc
    return a - b, ds.latitude.values


def load_fields(root, name, n, set_name):
    files = sorted(glob.glob(os.path.join(root, name, f"{n}-days", "fields*.nc")))
    f = xr.concat([xr.open_dataset(p) for p in files], dim="init")
    f = f.assign_coords(set=("init", f.set.values.astype(str)))
    return f.isel(step=-1).isel(init=np.where(f.set.values == set_name)[0])


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("root")
    p.add_argument("--set", default="2019")
    p.add_argument("--vars", nargs="+", default=list(ERA5_VARS))
    args = p.parse_args()
    out = os.path.join(args.root, "plots")
    os.makedirs(out, exist_ok=True)
    leads = sorted(
        int(os.path.basename(d).split("-")[0])
        for d in glob.glob(os.path.join(args.root, "base", "*-days"))
    )

    rows = []
    for n in leads:
        base = load_fields(args.root, "base", n, args.set)
        ft = (
            load_fields(args.root, "ft", n, args.set)
            if os.path.isdir(os.path.join(args.root, "ft"))
            else None
        )
        lat = base.latitude.values
        inits = base.init.values
        for v in args.vars:
            spectra = {
                "residual r": power(base.truth.sel(variable=v).values, lat),
                "gen member (base)": power(base.member0.sel(variable=v).values, lat),
                "gen ensemble mean (base)": power(base.ensmean.sel(variable=v).values, lat),
            }
            if ft is not None:
                spectra["gen member (ft)"] = power(ft.member0.sel(variable=v).values, lat)
                spectra["gen ensemble mean (ft)"] = power(ft.ensmean.sel(variable=v).values, lat)
            dx, elat = era5_change(inits, n, v)
            spectra["ERA5 n-day change"] = power(dx, elat)
            for field, P in spectra.items():
                F = np.cumsum(P) / P.sum()
                for k, val in enumerate(F):
                    rows.append(
                        dict(
                            lead=n,
                            set=args.set,
                            variable=v,
                            field=field,
                            wavenumber=k,
                            cum_frac=val,
                        )
                    )
            print(f"lead {n} {v} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "cumulative_spectra.csv"), index=False)

    summ = []
    for (n, v, field), d in df.groupby(["lead", "variable", "field"], sort=False):
        F = d.sort_values("wavenumber").cum_frac.values
        rec = dict(lead=n, variable=v, field=field)
        rec.update({f"F({k})": F[k] for k in KS})
        rec["k50"] = int(np.argmax(F >= 0.5))
        rec["k90"] = int(np.argmax(F >= 0.9))
        summ.append(rec)
    summ = pd.DataFrame(summ)
    summ.to_csv(
        os.path.join(out, "cumulative_spectra_summary.csv"), index=False, float_format="%.3f"
    )

    fig, axes = plt.subplots(
        len(args.vars),
        len(leads),
        figsize=(3.6 * len(leads), 2.0 * len(args.vars) + 0.8),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for j, n in enumerate(leads):
        for i, v in enumerate(args.vars):
            ax = axes[i, j]
            for field, st in STYLE.items():
                d = df[
                    (df.lead == n)
                    & (df.variable == v)
                    & (df.field == field)
                    & (df.wavenumber >= 1)
                ]
                if not d.empty:
                    ax.plot(d.wavenumber, d.cum_frac, label=field, **st)
            for y in (0.5, 0.9):
                ax.axhline(y, color=MUTED, lw=0.6, ls=":")
            ax.set_xscale("log")
            ax.set_xlim(1, 180)
            ax.set_ylim(0, 1.02)
            ax.grid(color=GRID, lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_title(f"{v}, lead {n} d", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel("F(k)", color=INK)
    for ax in axes[-1]:
        ax.set_xlabel("zonal wavenumber k", color=INK)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False)
    fig.suptitle(
        f"Cumulative zonal power F(k) = power at wavenumbers 0..k / total, {args.set}, "
        f"{LAT_BAND[0]:.0f}-{LAT_BAND[1]:.0f} N/S",
        fontsize=10,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0.45 / fig.get_figheight(), 1, 1 - 0.3 / fig.get_figheight()))
    fig.savefig(os.path.join(out, "cumulative_spectra.png"), dpi=110)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
