#!/usr/bin/env python3
"""
Plots the single-step comparison of base vs fine-tuned generative models written by
submit_ft1418_dynamics{,_2p8}.sh (scripts/checkpoint_dynamics.py with --set-names 2014 2019):
<root>/{base,ft}/<n>-days/{fields,spectra}_c*.nc/csv.

Written to <root>/plots/:
  scores.png   per variable and lead: skill with an infinite ensemble
               1 - (MSE(r - g) - mean s^2 / M) / MSE(r), pattern corr(g, r) of the ensemble
               mean, amplitude sqrt(mean(g^2 + (M-1)/M s^2)) / RMS(r) and spread/skill,
               for base and each fine-tune checkpoint; solid = 2019 (held out),
               dotted = 2014 (fine-tuning year).
  spectra.png  per variable and lead, 2019: coherence of the ensemble-mean correction
               with the residual and the power ratio P(member)/P(residual) vs zonal
               wavenumber (25-65 N/S).
  maps.png     2019 skill (M=inf) of the ensemble-mean correction (per grid point, over inits)
               for the base, the last fine-tune checkpoint and their difference.
  scores.csv   the numbers behind scores.png.
The two southernmost latitude rows are excluded (pole-row artifact, notes/RUNS.md item 7).

--vars restricts every plot to some variables (e.g. Z500 T850 for the models that only
correct those). --ref ROOT overlays the base and the last fine-tune checkpoint of another
single-step output (same dates, leads present in both) as dashed lines in spectra.png.

Usage:
    python scripts/plot_ft_singlestep.py evalstore/checkpoint_dynamics_ft1418_2p8
    python scripts/plot_ft_singlestep.py evalstore/checkpoint_dynamics_z500t850 --vars Z500 T850 \
        --ref evalstore/checkpoint_dynamics_ft1418 --ref-label "all variables"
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

VARS = ["Z500", "T850", "U850", "Q700", "T2m", "MSLP", "SST"]
SETS = ["2019", "2014"]
M = 8


def load(root):
    out = {}
    for name in ("base", "ft"):
        for d in sorted(glob.glob(os.path.join(root, name, "*-days"))):
            n = int(os.path.basename(d).split("-")[0])
            f = xr.concat(
                [xr.open_dataset(p) for p in sorted(glob.glob(os.path.join(d, "fields*.nc")))],
                dim="init",
            )
            f = f.assign_coords(set=("init", f.set.values.astype(str)))
            s = pd.concat(
                [
                    pd.read_csv(p, dtype={"set": str})
                    for p in glob.glob(os.path.join(d, "spectra*.csv"))
                ]
            )
            s = (
                s.groupby(["step", "set", "variable", "wavenumber"])
                .sum(numeric_only=True)
                .reset_index()
            )
            out[(name, n)] = (f, s)
    return out


def label(name, step):
    return "base" if name == "base" else f"ft@{int(step) // 1000}k"


# base first, then the fine-tune checkpoints in step order (reference categorical palette).
PALETTE = ["#2a6fb0", "#e0a020", "#c0392b", "#1baf7a", "#7d4ea8"]
REF_COLORS = ["#8a8a86", "#1f1f1e"]


def model_colors(data):
    keys = sorted(
        {(name != "base", int(st)) for (name, _), (f, _s) in data.items() for st in f.step.values}
    )
    labels = list(dict.fromkeys(label("ft" if is_ft else "base", st) for is_ft, st in keys))
    return {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(labels)}


def scores(data, variables=VARS):
    rows = []
    for (name, n), (f, _) in data.items():
        lat = f.latitude.values
        keep = np.arange(len(lat)) < len(lat) - 2
        w = (np.cos(np.deg2rad(lat)) * keep)[:, None]
        for step in f.step.values:
            for v in variables:
                if v not in f.variable.values:
                    continue
                x = f.sel(step=step, variable=v)
                for st in SETS:
                    m = x.set.values == st
                    if not m.any():
                        continue
                    r, g, s = x.truth.values[m], x.ensmean.values[m], x.spread.values[m]
                    W = w[None] * np.isfinite(r) * np.isfinite(g)
                    r, g, s = np.nan_to_num(r), np.nan_to_num(g), np.nan_to_num(s)
                    wm = lambda a: (W * a).sum() / W.sum()  # noqa: E731
                    mse_r = wm(r**2)
                    mse_e = wm((r - g) ** 2)
                    rows.append(
                        dict(
                            lead=n,
                            model=label(name, step),
                            step=int(step),
                            set=st,
                            variable=v,
                            skill_inf=1 - (mse_e - wm(s**2) / M) / mse_r,
                            corr=wm(r * g) / np.sqrt(mse_r * wm(g**2)),
                            amp=np.sqrt(wm(g**2 + (M - 1) / M * s**2) / mse_r),
                            spread_skill=np.sqrt((M + 1) / M * wm(s**2)) / np.sqrt(mse_e),
                        )
                    )
    return pd.DataFrame(rows)


def style(ax):
    ax.grid(color="#e5e4e0", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_scores(df, out, colors, variables=VARS):
    metrics = [
        ("skill_inf", "skill (M=inf)", 0),
        ("corr", "corr(ens mean, r)", 0),
        ("amp", "amplitude", 1),
        ("spread_skill", "spread/skill", 1),
    ]
    leads = sorted(df.lead.unique())
    models = [m for m in colors if m in df.model.unique()]
    fig, axes = plt.subplots(
        len(variables),
        len(metrics),
        figsize=(3.6 * len(metrics), 2.0 * len(variables)),
        sharex=True,
        squeeze=False,
    )
    for i, v in enumerate(variables):
        for j, (col, title, ref) in enumerate(metrics):
            ax = axes[i, j]
            for mo in models:
                for st, ls in (("2019", "-"), ("2014", ":")):
                    d = df[(df.variable == v) & (df.model == mo) & (df.set == st)].sort_values(
                        "lead"
                    )
                    if not d.empty:
                        ax.plot(
                            d.lead,
                            d[col],
                            ls=ls,
                            marker="o",
                            ms=3,
                            lw=1.3,
                            color=colors[mo],
                            label=mo if st == "2019" else None,
                        )
            ax.axhline(ref, color="#888", lw=0.6)
            ax.set_title(f"{v}: {title}", fontsize=8)
            ax.set_xticks(leads)
            style(ax)
    for ax in axes[-1]:
        ax.set_xlabel("model lead (days)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.suptitle(
        "Single correction step: base vs fine-tune (solid 2019 held out, dotted 2014 FT year; pole rows excluded)",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    fig.savefig(os.path.join(out, "scores.png"), dpi=120)
    plt.close(fig)


def plot_spectra(data, out, colors, variables=VARS, ref=None, ref_label="reference"):
    leads = sorted({n for _, n in data})
    fig, axes = plt.subplots(
        len(variables),
        2 * len(leads),
        figsize=(3.0 * 2 * len(leads), 1.9 * len(variables) + 0.6),
        sharex=True,
        squeeze=False,
    )
    curves = []  # (lead, spectra, step, label, colour, linestyle)
    for (name, n), (_, s) in data.items():
        for step in sorted(s.step.unique()):
            mo = label(name, step)
            curves.append((n, s, step, mo, colors[mo], "-"))
    if ref is not None:
        # Reference: its base and its last fine-tune checkpoint, dashed.
        for k, name in enumerate(("base", "ft")):
            for (rn, n), (_, s) in ref.items():
                if rn != name or n not in leads:
                    continue
                step = s.step.max()
                curves.append(
                    (n, s, step, f"{ref_label}: {label(name, step)}", REF_COLORS[k], "--")
                )
    for n, s, step, mo, color, ls in curves:
        j = leads.index(n)
        for i, v in enumerate(variables):
            d = s[(s.step == step) & (s.set == "2019") & (s.variable == v) & (s.wavenumber > 0)]
            if d.empty:
                continue
            coh = d.cross_ensmean / np.sqrt(d.pow_truth * d.pow_ensmean)
            axes[i, 2 * j].plot(
                d.wavenumber,
                coh.rolling(3, center=True, min_periods=1).mean(),
                color=color,
                ls=ls,
                lw=1.2,
                label=mo,
            )
            axes[i, 2 * j + 1].plot(
                d.wavenumber, d.pow_member / d.pow_truth, color=color, ls=ls, lw=1.2, label=mo
            )
            axes[i, 2 * j].set_title(f"{v} {n}d: coherence", fontsize=8)
            axes[i, 2 * j + 1].set_title(f"{v} {n}d: P(member)/P(r)", fontsize=8)
    for ax in axes.flat:
        style(ax)
    for ax in axes[:, 1::2].flat:
        ax.set_yscale("log")
        ax.axhline(1, color="#888", lw=0.6)
    for ax in axes[-1]:
        ax.set_xlabel("zonal wavenumber")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 5), frameon=False)
    fig.suptitle("Single correction step, 2019: spectra (25-65 N/S)", fontsize=10)
    fig.tight_layout(rect=(0, 0.45 / fig.get_figheight(), 1, 1 - 0.25 / fig.get_figheight()))
    fig.savefig(os.path.join(out, "spectra.png"), dpi=110)
    plt.close(fig)


def plot_maps(data, out, variables=VARS):
    leads = sorted({n for _, n in data})
    show = [v for v in ["Z500", "T850", "T2m", "SST"] if v in variables]
    fig = plt.figure(figsize=(13, 2.3 * len(leads) * len(show)))
    row = 0
    for n in leads:
        fb, ff = data[("base", n)][0], data[("ft", n)][0]
        fb = fb.isel(step=-1)
        ff = ff.isel(step=-1)
        lat, lon = fb.latitude.values, fb.longitude.values
        keep = (np.arange(len(lat)) < len(lat) - 2)[:, None]
        sk = {}
        for v in show:
            for name, f in (("base", fb), ("ft", ff)):
                x = f.sel(variable=v)
                m = x.set.values == "2019"
                r, g, s = x.truth.values[m], x.ensmean.values[m], x.spread.values[m]
                with np.errstate(invalid="ignore", divide="ignore"):
                    mse_inf = (
                        np.nanmean((r - g) ** 2, 0) - np.nanmean(s**2, 0) / M
                    )  # infinite-ensemble MSE
                    sk[(name, v)] = np.where(keep, 1 - mse_inf / np.nanmean(r**2, 0), np.nan)
        for v in show:
            panels = [
                ("base", sk[("base", v)], "RdBu_r", 0.6),
                (f"ft@{int(ff.step) // 1000}k", sk[("ft", v)], "RdBu_r", 0.6),
                ("ft - base", sk[("ft", v)] - sk[("base", v)], "PuOr_r", 0.4),
            ]
            for j, (title, val, cmap, lim) in enumerate(panels):
                ax = fig.add_subplot(
                    len(leads) * len(show), 3, 3 * row + j + 1, projection=ccrs.Robinson()
                )
                im = ax.pcolormesh(
                    lon,
                    lat,
                    val,
                    cmap=cmap,
                    vmin=-lim,
                    vmax=lim,
                    transform=ccrs.PlateCarree(),
                    shading="auto",
                )
                ax.coastlines(lw=0.4, color="#52514e")
                ax.set_global()
                ax.set_title(f"{v} {n}d: {title}", fontsize=8)
                fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
            row += 1
    fig.suptitle(
        "Skill (M=inf) of the ensemble-mean correction per grid point, 2019 (24 inits)",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(out, "maps.png"), dpi=100)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("root")
    p.add_argument("--vars", nargs="+", default=VARS, choices=VARS)
    p.add_argument(
        "--ref", default=None, help="other single-step output to overlay (dashed) in spectra.png"
    )
    p.add_argument("--ref-label", default="reference")
    args = p.parse_args()
    out = os.path.join(args.root, "plots")
    os.makedirs(out, exist_ok=True)
    data = load(args.root)
    colors = model_colors(data)
    df = scores(data, args.vars)
    df.to_csv(os.path.join(out, "scores.csv"), index=False)
    plot_scores(df, out, colors, args.vars)
    plot_spectra(
        data,
        out,
        colors,
        args.vars,
        ref=load(args.ref) if args.ref else None,
        ref_label=args.ref_label,
    )
    plot_maps(data, out, args.vars)
    print("wrote", out)


if __name__ == "__main__":
    main()
