"""Orography-dependent scores of the checkpoint-dynamics corrections.

Reads the fields*.nc of scripts/checkpoint_dynamics.py (truth residual r, ensemble-mean
correction g, ensemble spread s per checkpoint step, init and variable) and splits the
scores by where a grid point sits relative to the ground at the valid date
(init + lead):

  pclass (pressure-level variables only), from ERA5 surface pressure p_s at the valid date:
      below  100 p >  p_s
      near   p_s - dp < 100 p <= p_s
      above  100 p <= p_s - dp
  zbin (all variables), from the orography height z_s and the land-sea mask:
      ocean, land < 500 m, 500-1500 m, 1500-3000 m, > 3000 m

Outputs in OUT (default <root>/orography):
  class_scores.csv  per (lead, step, set, variable, grouping, group), cos-lat weighted
                    and pooled over the inits of a set and the grid points of a group:
                      frac       share of the weight in this group
                      rms_resid  RMS(r), the det error the correction should remove
                      mean_resid mean(r)
                      bias_share mean(rbar^2) / mean(r^2), rbar = mean of r over the
                                 inits of the set at each grid point (fixed-bias part)
                      skill_inf  1 - MSE_inf / mean(r^2), MSE_inf = mean((r - g)^2) - mean(s^2) / M
                      corr       uncentered corr(g, r)
                      amp        sqrt(mean(g^2 + (M-1)/M s^2)) / RMS(r)
  regression.csv    T850/U850/V850, per (lead, set, class): r and g regressed on the
                    below-ground inconsistency of the det prediction d
                      T: f = T_d(p) - T2m_d (p / p_s,d)^(R_d Gamma / g)
                      U/V: f = U_d(p) - U_d(lowest level above p_s,d - dp)
                    with p_s,d reconstructed from the det MSLP, T2m and z_s.
                    slope_r, corr_r: r on f; corr_g_<step>: g on f; corr_rg_<step>.
  class_agreement.csv  share of points where the class from p_s,d equals the ERA5 class.
  plots/skill_by_class.png, plots/skill_by_zbin.png, plots/below_ground_freq.png

Usage:
    python scripts/orography_scores.py evalstore/checkpoint_dynamics_24d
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

G = 9.80665
R_D = 287.05
GAMMA = 0.0065
LAPSE_EXP = R_D * GAMMA / G  # 0.190

LEVEL = {"Z500": 500, "T850": 850, "U850": 850, "V850": 850, "Q700": 700}
CLASSES = ["above", "near", "below"]
ZBINS = ["ocean", "land <500 m", "500-1500 m", "1500-3000 m", ">3000 m"]
ZEDGES = [500.0, 1500.0, 3000.0]
REGRESS = {"T850": "temperature", "U850": "u_component_of_wind", "V850": "v_component_of_wind"}
COLORS = ["#2a6fb0", "#e0a020", "#c0392b", "#5b8c3a", "#7d4ea8"]


def load_fields(d):
    paths = sorted(glob.glob(os.path.join(d, "fields*.nc")))
    ds = xr.concat([xr.open_dataset(p) for p in paths], dim="init").load()
    # checkpoint_dynamics.py stores the dataloader's rolled grid (-180..179); the ERA5
    # files, pred stores and orography run 0..359.
    return ds.assign_coords(longitude=ds.longitude % 360).sortby("longitude")


def on_grid(da, ref):
    return da.reindex(
        latitude=ref.latitude, longitude=ref.longitude, method="nearest", tolerance=1e-3
    )


def surface_pressure(mslp, t2m, z_s):
    """Hypsometric reduction with the mean column temperature T2m + Gamma z_s / 2 (Pa)."""
    return mslp * np.exp(-G * z_s / (R_D * (t2m + GAMMA * z_s / 2)))


def classify(p_hpa, p_s, dp):
    """0 above, 1 near, 2 below ground (numpy, p_s in Pa)."""
    p = 100.0 * p_hpa
    return np.where(p > p_s, 2, np.where(p > p_s - dp, 1, 0)).astype(np.int8)


def open_years(pattern, years):
    paths = [pattern.format(year=y) for y in years]
    missing = [p for p in paths if not os.path.exists(p)]
    assert not missing, missing
    ds = xr.open_mfdataset(paths)
    return ds.rename(
        {
            k: v
            for k, v in {"valid_time": "time", "pressure_level": "level"}.items()
            if k in ds.dims
        }
    )


def scores(r, g, s, W, rbar, M):  # noqa: N803 (W, M as in the formulas)
    """Pooled cos-lat weighted scores over the points where W > 0 (all arrays broadcastable)."""
    W = W * np.isfinite(r) * np.isfinite(g)
    sw = W.sum()
    if sw == 0:
        return None
    r, g, s, rbar = (np.nan_to_num(x) for x in (r, g, s, rbar))
    wm = lambda x: float((W * x).sum() / sw)  # noqa: E731
    mse_r = wm(r**2)
    mse_inf = wm((r - g) ** 2) - wm(s**2) / M
    return dict(
        weight=float(sw),
        rms_resid=np.sqrt(mse_r),
        mean_resid=wm(r),
        bias_share=wm(rbar**2) / mse_r,
        skill_inf=1 - mse_inf / mse_r,
        corr=wm(r * g) / np.sqrt(mse_r * wm(g**2)),
        amp=np.sqrt(wm(g**2 + (M - 1) / M * s**2) / mse_r),
    )


def wcorr(a, b, W):  # noqa: N803
    W = W * np.isfinite(a) * np.isfinite(b)
    a, b = np.nan_to_num(a), np.nan_to_num(b)
    sw = W.sum()
    ma, mb = (W * a).sum() / sw, (W * b).sum() / sw
    cov = (W * (a - ma) * (b - mb)).sum() / sw
    va, vb = (W * (a - ma) ** 2).sum() / sw, (W * (b - mb) ** 2).sum() / sw
    return cov / np.sqrt(va * vb), cov / vb  # corr(a, b), slope of a on b


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("root", help="checkpoint_dynamics output root with <n>-days/fields*.nc")
    parser.add_argument("--out", default=None)
    parser.add_argument("--era5", default="data/era5_1x1_daily/full/era5_{year}_valid.nc")
    parser.add_argument(
        "--preds", default="data/output/preds/awm-s2s-2x2-doy/step{days:02d}/era5_pred_{{year}}.nc"
    )
    parser.add_argument(
        "--orography",
        default="/home/b/b383170/repositories/geoarches_evaluation/evaluation/orography.nc",
    )
    parser.add_argument("--dp", type=float, default=5000.0, help="Width of the 'near' class (Pa).")
    parser.add_argument("--members", type=int, default=8)
    parser.add_argument(
        "--min-frac", type=float, default=1e-3, help="Skip groups with less weight than this."
    )
    args = parser.parse_args()
    out = args.out or os.path.join(args.root, "orography")
    os.makedirs(os.path.join(out, "plots"), exist_ok=True)
    M = args.members

    leads = {}
    for d in sorted(glob.glob(os.path.join(args.root, "*-days"))):
        if glob.glob(os.path.join(d, "fields*.nc")):
            leads[int(os.path.basename(d).split("-")[0])] = d
    assert leads, f"no <n>-days/fields*.nc under {args.root}"

    rows, reg_rows, agree_rows, freq = [], [], [], {}
    for days, d in sorted(leads.items()):
        f = load_fields(d)
        inits = pd.to_datetime(f.init.values)
        valid = inits + pd.Timedelta(days=days)
        years = sorted(set(valid.year))
        print(f"{days}d: {len(inits)} inits, valid years {years}", flush=True)

        orog = xr.open_dataset(args.orography)["z"].rename({"lat": "latitude", "lon": "longitude"})
        orog = orog.drop_vars("number", errors="ignore").squeeze()
        if orog.sizes["latitude"] == f.sizes["latitude"]:
            orog = on_grid(orog, f).values  # m
        else:  # e.g. the 1x1 orography on the 2.8125 deg grid (all target points inside)
            orog = orog.interp(latitude=f.latitude, longitude=f.longitude).values
        era5 = open_years(args.era5, years)
        sp = on_grid(era5["surface_pressure"].sel(time=valid), f).values  # (init, lat, lon) Pa
        lsm = on_grid(era5["land_sea_mask"].isel(time=0), f).values
        det = open_years(args.preds.format(days=days), years).sel(time=valid)
        det = on_grid(
            det[["2m_temperature", "mean_sea_level_pressure", *REGRESS.values()]], f
        ).load()
        ps_det = surface_pressure(
            det["mean_sea_level_pressure"].values, det["2m_temperature"].values, orog
        )
        levels = det.level.values

        lat = f.latitude.values
        w = np.broadcast_to(np.cos(np.deg2rad(lat))[None, :, None], sp.shape)
        zbin = np.where(lsm < 0.5, 0, 1 + np.digitize(orog, ZEDGES))  # (lat, lon)
        cls = {v: classify(p, sp, args.dp) for v, p in LEVEL.items() if v in f.variable.values}
        for v, c in cls.items():
            agree_rows.append(
                dict(
                    lead=days,
                    variable=v,
                    agreement=float(
                        (w * (classify(LEVEL[v], ps_det, args.dp) == c)).sum() / w.sum()
                    ),
                    **{
                        f"frac_{n}": float((w * (c == i)).sum() / w.sum())
                        for i, n in enumerate(CLASSES)
                    },
                )
            )
        freq[days] = {v: (cls[v] == 2).mean(0) for v in ("T850", "Q700") if v in cls}

        sets = f.set.values
        for step in f.step.values:
            fs = f.sel(step=step)
            for var in f.variable.values:
                r = fs.truth.sel(variable=var).values
                g = fs.ensmean.sel(variable=var).values
                s = fs.spread.sel(variable=var).values
                for split in np.unique(sets):
                    m = sets == split
                    rr, gg, ss, ww = r[m], g[m], s[m], w[m]
                    rbar = np.nanmean(rr, 0, keepdims=True)
                    total = (ww * np.isfinite(rr)).sum()
                    groups = [("zbin", n, zbin[None] == i) for i, n in enumerate(ZBINS)]
                    if var in cls:
                        groups += [("pclass", n, cls[var][m] == i) for i, n in enumerate(CLASSES)]
                    for grouping, name, msk in groups:
                        sc = scores(rr, gg, ss, ww * msk, rbar, M)
                        if sc is None:
                            continue
                        sc["frac"] = sc.pop("weight") / total
                        if sc["frac"] < args.min_frac:  # e.g. Z500 below ground: a few points
                            continue
                        rows.append(
                            dict(
                                lead=days,
                                step=int(step),
                                set=split,
                                variable=var,
                                grouping=grouping,
                                group=name,
                                **sc,
                            )
                        )
            print(f"  step {step} done", flush=True)

        # Below-ground inconsistency of the det prediction.
        t2m = det["2m_temperature"].values
        for var, name in REGRESS.items():
            if var not in f.variable.values:
                continue
            p = LEVEL[var]
            x = det[name].transpose("time", "level", "latitude", "longitude").values
            xp = x[:, list(levels).index(p)]
            if var.startswith("T"):
                feat = xp - t2m * (p / (ps_det / 100.0)) ** LAPSE_EXP
            else:
                above = 100.0 * levels[None, :, None, None] <= ps_det[:, None] - args.dp
                k = np.where(above, np.arange(len(levels))[None, :, None, None], -1).max(1)
                low = np.take_along_axis(x, np.maximum(k, 0)[:, None], 1)[:, 0]
                feat = np.where(k >= 0, xp - low, np.nan)
            r = f.truth.isel(step=0).sel(variable=var).values
            for split in np.unique(sets):
                m = sets == split
                for i, cname in enumerate(CLASSES):
                    W = w[m] * (cls[var][m] == i)
                    if W.sum() == 0:
                        continue
                    corr_r, slope_r = wcorr(r[m], feat[m], W)
                    row = dict(
                        lead=days,
                        set=split,
                        variable=var,
                        group=cname,
                        frac=float(W.sum() / w[m].sum()),
                        rms_feat=float(np.sqrt(np.nansum(W * feat[m] ** 2) / W.sum())),
                        slope_r=slope_r,
                        corr_r=corr_r,
                    )
                    for step in f.step.values:
                        g = f.ensmean.sel(step=step, variable=var).values[m]
                        row[f"corr_g_{int(step)}"] = wcorr(g, feat[m], W)[0]
                        row[f"corr_rg_{int(step)}"] = wcorr(g, r[m], W)[0]
                    reg_rows.append(row)

        pd.DataFrame(rows).to_csv(os.path.join(out, "class_scores.csv"), index=False)
        pd.DataFrame(reg_rows).to_csv(os.path.join(out, "regression.csv"), index=False)
        pd.DataFrame(agree_rows).to_csv(os.path.join(out, "class_agreement.csv"), index=False)

    plot(pd.DataFrame(rows), freq, f.latitude.values, f.longitude.values, out)
    print("wrote", out)


def plot(df, freq, lat, lon, out):
    for grouping, groups, fname in (
        ("pclass", CLASSES, "skill_by_class.png"),
        ("zbin", ZBINS, "skill_by_zbin.png"),
    ):
        sub = df[df.grouping == grouping]
        variables = list(dict.fromkeys(sub.variable))
        leads = sorted(sub.lead.unique())
        fig, axes = plt.subplots(
            len(variables),
            len(leads),
            figsize=(3.6 * len(leads), 2.4 * len(variables)),
            sharex=True,
            squeeze=False,
        )
        for i, var in enumerate(variables):
            for j, lead in enumerate(leads):
                ax = axes[i, j]
                for c, grp in enumerate(groups):
                    for split, ls in (("val", "-"), ("train", ":")):
                        s = sub[
                            (sub.variable == var)
                            & (sub.lead == lead)
                            & (sub.group == grp)
                            & (sub.set == split)
                        ]
                        if len(s):
                            frac = s.frac.mean()
                            ax.plot(
                                s.step / 1000,
                                s.skill_inf,
                                ls,
                                color=COLORS[c],
                                marker="o",
                                ms=2.5,
                                lw=1.2,
                                label=f"{grp} ({frac:.0%})" if split == "val" else None,
                            )
                ax.axhline(0, color="#888", lw=0.6)
                ax.set_title(f"{var}, {lead}-day", fontsize=9)
                ax.grid(color="#e5e4e0", lw=0.6)
                ax.legend(fontsize=6, frameon=False)
                if j == 0:
                    ax.set_ylabel("MSE skill (M=inf)")
                if i == len(variables) - 1:
                    ax.set_xlabel("training step (k)")
        fig.suptitle(
            f"Correction skill by {grouping}: val solid, train dotted; legend = val weight share",
            fontsize=10,
        )
        fig.tight_layout()
        fig.savefig(os.path.join(out, "plots", fname), dpi=130)
        plt.close(fig)

    import cartopy.crs as ccrs

    leads = sorted(freq)
    variables = list(freq[leads[0]])
    fig, axes = plt.subplots(
        1,
        len(variables),
        figsize=(5 * len(variables), 3),
        subplot_kw=dict(projection=ccrs.Robinson()),
        squeeze=False,
    )
    for j, var in enumerate(variables):
        ax = axes[0, j]
        fr = np.mean([freq[n][var] for n in leads], 0)
        im = ax.pcolormesh(
            lon,
            lat,
            np.where(fr > 0, fr, np.nan),
            cmap="viridis",
            vmin=0,
            vmax=1,
            transform=ccrs.PlateCarree(),
            shading="auto",
        )
        ax.coastlines(lw=0.4, color="#52514e")
        ax.set_global()
        ax.set_title(f"{LEVEL[var]} hPa below ground (ERA5 p_s), share of valid dates", fontsize=9)
        fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.04)
    fig.savefig(os.path.join(out, "plots", "below_ground_freq.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
