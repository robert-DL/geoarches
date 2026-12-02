#!/usr/bin/env python3
"""
Scores 7-day evaluation rollouts of base vs fine-tuned generative models
(submit_rollout_eval.sh, CycledForecast with stored corrections) against ERA5 on the
model's native grid, with the det rollout from the ERA5 init as baseline.

Per family (one resolution and model lead, e.g. "2p8-lead3d"), for every run (base, ft):

1. Rollout scores per lead day 1..7 (cos-lat weighted, global):
   RMSE of the ensemble mean, mean RMSE of single members, fair CRPS, spread/skill
   (sqrt((M+1)/M * mean var) / RMSE of the ensemble mean). Baseline: RMSE of the det
   rollout from the ERA5 init (data/output/preds/awm-s2s-<res>-doy-eval2019/stepNN).
2. Corrections vs true residuals at every correction day c (c = n, 2n, ... <= 7):
   member m's correction g_m (stored) and its det state d_m = x_m - g_m give the true
   residual r_m = ERA5 - d_m (the correction m should have added). After the first cycle
   every member has its own d_m and r_m.
     members      skill 1 - MSE(r_m - g_m) / MSE(r_m), uncentered pattern corr(g_m, r_m),
                  amplitude RMS(g_m) / RMS(r_m), averaged over members
     member mean  the same for the member means g = mean_m g_m and r = mean_m r_m
     rms_resid    RMS(r_m), the det error the correction faces (it changes along the
                  rollout because the det model starts from corrected states)
3. Spectra (zonal wavenumber k, latitudes 25-65 N/S, summed over inits):
     correction coherence  cross(g_m, r_m) / sqrt(P(g_m) P(r_m)) per k, members pooled
     correction power ratio  P(g_m) / P(r_m) per k
     state power ratio    P(x_m) / P(ERA5) per k at lead days 1, 3, 7
4. Maps of the member-mean correction skill at the first correction (base, ft, ft - base).

The two southernmost latitude rows are left out everywhere: the decoder fills the -90
row with a copy of its neighbour and the generative model learns an artifact there
(notes/RUNS.md item 7).

Outputs in <out>/<family>/: rollout_scores.csv, corrections.csv, spectra.csv and
plots/{rollout_scores,corrections_vs_lead,correction_spectra,state_spectra,correction_maps}.png

Usage:
    python scripts/eval_rollouts.py --family 1deg 2p8-lead1d 2p8-lead3d 2p8-lead5d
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

GEOARCHES = os.environ.get("GEOARCHES", "/work/bk1450/b383170/repositories/geoarches/geoarches")
S2S = os.path.join(GEOARCHES, "data/output/s2s")
ROOT = os.path.join(GEOARCHES, "evalstore/rollout_eval_2019")
YEAR = 2019
LEADS = range(1, 8)

FAMILIES = {
    "1deg": dict(
        n=1,
        era5="data/era5_1x1_daily/full",
        det="awm-s2s-2x2-doy-eval2019",
        runs={"base": "eval2019-awgen-1deg-base", "ft1418": "eval2019-awgen-1deg-ft1418"},
    ),
    **{
        f"1deg-lead{d}d": dict(
            n=d,
            era5="data/era5_1x1_daily/full",
            det="awm-s2s-2x2-doy-eval2019",
            runs={
                "base": f"eval2019-awgen-1deg-lead{d}d-base",
                "ft1418": f"eval2019-awgen-1deg-lead{d}d-ft1418",
            },
        )
        for d in (3, 5)
    },
    # 5 d model fine-tuned from its 40k checkpoint (best calibrated before the collapse); base = 40k
    "1deg-lead5d-40k": dict(
        n=5,
        era5="data/era5_1x1_daily/full",
        det="awm-s2s-2x2-doy-eval2019",
        runs={
            "base": "eval2019-awgen-1deg-lead5d-base40k",
            "ft1418": "eval2019-awgen-1deg-lead5d-from40k-ft1418",
        },
    ),
    **{
        f"2p8-lead{d}d": dict(
            n=d,
            era5="data/era5_2p8x2p8/full_128",
            det="awm-s2s-2p8-doy-eval2019",
            runs={
                "base": f"eval2019-awgen-2p8-lead{d}d-base",
                "ft1418": f"eval2019-awgen-2p8-lead{d}d-ft1418",
            },
        )
        for d in (1, 3, 5)
    },
}

# (label, variable, level or None, scale, units)
FIELDS = [
    ("Z500", "geopotential", 500, 1 / 9.80665, "gpm"),
    ("T850", "temperature", 850, 1.0, "K"),
    ("U850", "u_component_of_wind", 850, 1.0, "m/s"),
    ("Q700", "specific_humidity", 700, 1000.0, "g/kg"),
    ("T2m", "2m_temperature", None, 1.0, "K"),
    ("MSLP", "mean_sea_level_pressure", None, 0.01, "hPa"),
    ("SST", "sea_surface_temperature", None, 1.0, "K"),
    ("TP", "total_precipitation", None, 1000.0, "mm/d"),
]
SPEC_LAT = (25.0, 65.0)
RUN_STYLE = {
    "det": dict(color="#7a7a78", ls="--"),
    "base": dict(color="#2a6fb0"),
    "ft1418": dict(color="#c0392b"),
}


def field(ds, var, level, scale, level_dim):
    x = ds[var]
    if level is not None:
        x = x.sel({level_dim: level})
    return x.values.astype(np.float64) * scale


def inits():
    return [pd.Timestamp(f"{YEAR}-{m:02d}-{d:02d}") for m in range(1, 13) for d in (1, 15)]


def member_files(tag, init):
    pat = f"output_{init:%Y-%m-%d}T00.nc"
    files = sorted(
        glob.glob(os.path.join(S2S, tag, "member_*", pat))
        + glob.glob(os.path.join(S2S, tag, "rollout", "member_*", pat))
    )
    return files


def residual_file(tag, n, member_dir, init):
    m = os.path.basename(member_dir)
    return os.path.join(
        ROOT, "corrections", tag, f"{n}-days", m, f"residual_{init:%Y-%m-%d}T00.nc"
    )


class Acc:
    """Weighted sums keyed by tuples, finalized into ratios."""

    def __init__(self):
        self.s = {}

    def add(self, key, **vals):
        d = self.s.setdefault(key, {})
        for k, v in vals.items():
            d[k] = d.get(k, 0.0) + v


def zonal_power(x, band):
    """x (..., lat, lon) -> |FFT_lon|^2 summed over the band latitudes, (..., k)."""
    f = np.fft.rfft(np.nan_to_num(x[..., band, :]), axis=-1) / x.shape[-1]
    return f


def evaluate_family(name, cfg, out):
    era5_path = os.path.join(GEOARCHES, cfg["era5"], f"era5_{YEAR}_valid.nc")
    era5 = xr.open_dataset(era5_path).rename({"valid_time": "time"})
    det_paths = {
        k: os.path.join(
            GEOARCHES, "data/output/preds", cfg["det"], f"step{k:02d}", f"era5_pred_{YEAR}.nc"
        )
        for k in LEADS
    }
    det = {k: xr.open_dataset(p) for k, p in det_paths.items() if os.path.exists(p)}
    lat = era5.latitude.values
    nlat = len(lat)
    keep = np.arange(nlat) < nlat - 2  # drop the two southernmost rows (pole-row artifact)
    w = (np.cos(np.deg2rad(lat)) * keep)[:, None]
    band = (np.abs(lat) >= SPEC_LAT[0]) & (np.abs(lat) <= SPEC_LAT[1])
    wb = np.cos(np.deg2rad(lat[band]))[:, None]
    kmax = min(60, era5.sizes["longitude"] // 2)
    n = cfg["n"]
    corr_days = [c for c in LEADS if c % n == 0]

    # Only inits that every run has complete (all members with states and corrections),
    # so base and fine-tune are compared on the same dates while rollouts are running.
    use = []
    for init in inits():
        counts = []
        for tag in cfg["runs"].values():
            files = member_files(tag, init)
            ok = all(
                os.path.exists(residual_file(tag, n, os.path.dirname(f), init)) for f in files
            )
            counts.append(len(files) if ok else 0)
        if min(counts) > 0 and len(set(counts)) == 1:
            use.append(init)
    print(f"{name}: {len(use)} complete inits: {[f'{i:%m-%d}' for i in use]}", flush=True)
    if not use:
        return
    if any(k not in det for k in LEADS):
        print(
            f"{name}: det baseline missing for leads {[k for k in LEADS if k not in det]}",
            flush=True,
        )

    roll, corr, spec = Acc(), Acc(), Acc()
    maps = {}
    for init in use:
        valid = {k: init + pd.Timedelta(days=k) for k in LEADS}
        truth = {k: era5.sel(time=valid[k]) for k in LEADS}
        for f_lab, var, lev, sc, _ in FIELDS:
            y = {k: field(truth[k], var, lev, sc, "pressure_level") for k in LEADS}
            ok = {k: np.isfinite(y[k]) for k in LEADS}
            for k in LEADS:
                if k in det:
                    dk = field(det[k].sel(time=valid[k]), var, lev, sc, "level")
                    e = dk - y[k]
                    m = ok[k] & np.isfinite(dk)
                    roll.add(("det", f_lab, k), se=np.nansum(w * m * e**2), w=np.sum(w * m))
        for run, tag in cfg["runs"].items():
            files = member_files(tag, init)
            if not files:
                continue
            M = len(files)
            states = [xr.open_dataset(f) for f in files]
            res = {}
            for f, ds in zip(files, states):
                rf = residual_file(tag, n, os.path.dirname(f), init)
                res[f] = xr.open_dataset(rf) if os.path.exists(rf) else None
            for f_lab, var, lev, sc, _ in FIELDS:
                lt = states[0].lead_time.values // 24
                x = np.stack(
                    [field(ds.isel(time=0), var, lev, sc, "level") for ds in states]
                )  # (M, lead, lat, lon)
                for k in LEADS:
                    i = int(np.where(lt == k)[0][0])
                    y = field(truth_at(era5, init, k), var, lev, sc, "pressure_level")
                    xk = x[:, i]
                    m = np.isfinite(y) & np.isfinite(xk).all(0)
                    W = w * m
                    em = xk.mean(0)
                    var_m = xk.var(0, ddof=1)
                    s = np.sort(xk, axis=0)
                    coef = (2 * np.arange(1, M + 1) - M - 1)[:, None, None]
                    pair = (
                        2 * np.nansum(coef * s, 0) / (M * (M - 1))
                    )  # mean |x_i - x_j| over i != j
                    crps = np.nanmean(np.abs(xk - y), 0) - 0.5 * pair
                    roll.add(
                        (run, f_lab, k),
                        se=np.nansum(W * (em - y) ** 2),
                        sem=np.nansum(W * ((xk - y) ** 2).mean(0)),
                        var=np.nansum(W * var_m),
                        crps=np.nansum(W * crps),
                        w=np.sum(W),
                        M=M * np.sum(W),
                    )
                    if k in (1, 3, 7):
                        px = (np.abs(zonal_power(xk, band)) ** 2 * wb).sum(-2).mean(0)
                        py = (np.abs(zonal_power(y[None], band)) ** 2 * wb).sum(-2)[0]
                        spec.add(("state", run, f_lab, k), px=px[: kmax + 1], py=py[: kmax + 1])
                if all(r is not None for r in res.values()):
                    g_all = np.stack(
                        [field(res[f].isel(time=0), var, lev, sc, "level") for f in files]
                    )  # (M, ncorr, lat, lon)
                    clt = res[files[0]].lead_time.values // 24
                    for j, c in enumerate(clt):
                        if c not in corr_days:
                            continue
                        i = int(np.where(lt == c)[0][0])
                        y = field(truth_at(era5, init, c), var, lev, sc, "pressure_level")
                        g = g_all[:, j]
                        r = y[None] - (x[:, i] - g)
                        m = np.isfinite(r).all(0) & np.isfinite(g).all(0)
                        W = w * m
                        gm, rm = g.mean(0), r.mean(0)
                        corr.add(
                            (run, f_lab, int(c)),
                            r2=np.nansum(W * (r**2).mean(0)),
                            g2=np.nansum(W * (g**2).mean(0)),
                            rg=np.nansum(W * (r * g).mean(0)),
                            e2=np.nansum(W * ((r - g) ** 2).mean(0)),
                            R2=np.nansum(W * rm**2),
                            G2=np.nansum(W * gm**2),
                            RG=np.nansum(W * rm * gm),
                            E2=np.nansum(W * (rm - gm) ** 2),
                            w=np.sum(W),
                            S2=np.nansum(W * g.var(0, ddof=1)),
                            Msum=M,
                            r2_m=np.array([np.nansum(W * r[q] ** 2) for q in range(M)]).mean(),
                            skill_m=np.mean(
                                [
                                    1
                                    - np.nansum(W * (r[q] - g[q]) ** 2) / np.nansum(W * r[q] ** 2)
                                    for q in range(M)
                                ]
                            ),
                            corr_m=np.mean(
                                [
                                    np.nansum(W * r[q] * g[q])
                                    / np.sqrt(np.nansum(W * r[q] ** 2) * np.nansum(W * g[q] ** 2))
                                    for q in range(M)
                                ]
                            ),
                            amp_m=np.mean(
                                [
                                    np.sqrt(np.nansum(W * g[q] ** 2) / np.nansum(W * r[q] ** 2))
                                    for q in range(M)
                                ]
                            ),
                            cnt=1,
                        )
                        R, G = (
                            zonal_power(np.where(np.isfinite(r), r, 0), band),
                            zonal_power(np.where(np.isfinite(g), g, 0), band),
                        )
                        spec.add(
                            ("corr", run, f_lab, int(c)),
                            pr=((np.abs(R) ** 2) * wb).sum(-2).mean(0)[: kmax + 1],
                            pg=((np.abs(G) ** 2) * wb).sum(-2).mean(0)[: kmax + 1],
                            cx=((np.conj(R) * G).real * wb).sum(-2).mean(0)[: kmax + 1],
                        )
                        if j == 0:
                            mp = maps.setdefault((run, f_lab), dict(e=0.0, r=0.0))
                            mp["e"] = mp["e"] + np.where(m, (rm - gm) ** 2, 0)
                            mp["r"] = mp["r"] + np.where(m, rm**2, 0)
            for ds in states:
                ds.close()
            for r in res.values():
                if r is not None:
                    r.close()
        print(f"{name}: {init:%Y-%m-%d} done", flush=True)

    # ---- finalize
    rows = []
    for (run, f_lab, k), d in roll.s.items():
        row = dict(run=run, field=f_lab, lead=k, rmse_ensmean=np.sqrt(d["se"] / d["w"]))
        if run != "det":
            M = d["M"] / d["w"]
            row.update(
                rmse_member=np.sqrt(d["sem"] / d["w"]),
                crps=d["crps"] / d["w"],
                spread_skill=np.sqrt((M + 1) / M * d["var"] / d["w"]) / row["rmse_ensmean"],
                members=M,
            )
        rows.append(row)
    rs = pd.DataFrame(rows).sort_values(["field", "run", "lead"])
    crow = []
    for (run, f_lab, c), d in corr.s.items():
        crow.append(
            dict(
                run=run,
                field=f_lab,
                lead=c,
                inits=d["cnt"],
                rms_resid=np.sqrt(d["r2"] / d["w"]),
                skill_member=d["skill_m"] / d["cnt"],
                corr_member=d["corr_m"] / d["cnt"],
                amp_member=d["amp_m"] / d["cnt"],
                skill_mean=1 - d["E2"] / d["R2"],
                corr_mean=d["RG"] / np.sqrt(d["R2"] * d["G2"]),
                amp_mean=np.sqrt(d["G2"] / d["R2"]),
                skill_mean_inf=1 - (d["E2"] - d["S2"] / (d["Msum"] / d["cnt"])) / d["R2"],
                members=d["Msum"] / d["cnt"],
            )
        )
    cs = pd.DataFrame(crow).sort_values(["field", "run", "lead"])
    srow = []
    for key, d in spec.s.items():
        kind, run, f_lab, k = key
        for kk in range(kmax + 1):
            if kind == "state":
                srow.append(
                    dict(
                        kind=kind,
                        run=run,
                        field=f_lab,
                        lead=k,
                        wavenumber=kk,
                        ratio=d["px"][kk] / d["py"][kk],
                    )
                )
            else:
                srow.append(
                    dict(
                        kind=kind,
                        run=run,
                        field=f_lab,
                        lead=k,
                        wavenumber=kk,
                        coherence=d["cx"][kk] / np.sqrt(d["pr"][kk] * d["pg"][kk]),
                        ratio=d["pg"][kk] / d["pr"][kk],
                    )
                )
    ss = pd.DataFrame(srow)
    os.makedirs(os.path.join(out, "plots"), exist_ok=True)
    rs.to_csv(os.path.join(out, "rollout_scores.csv"), index=False)
    cs.to_csv(os.path.join(out, "corrections.csv"), index=False)
    ss.to_csv(os.path.join(out, "spectra.csv"), index=False)
    plot_family(name, cfg, rs, cs, ss, maps, lat, era5.longitude.values, keep, out, len(use))


def truth_at(era5, init, k):
    return era5.sel(time=init + pd.Timedelta(days=k))


def style(ax):
    ax.grid(color="#e5e4e0", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def legend(fig, axes):
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)


def plot_family(name, cfg, rs, cs, ss, maps, lat, lon, keep, out, ninit):
    labels = [f[0] for f in FIELDS]
    units = {f[0]: f[4] for f in FIELDS}
    runs = ["det"] + list(cfg["runs"])
    nmem = int(round(rs.members.dropna().mean())) if "members" in rs else 0
    # 1. rollout scores
    cols = [
        ("rmse_ensmean", "RMSE ens. mean (dashed: member)"),
        ("crps", "fair CRPS"),
        ("spread_skill", "spread / skill"),
    ]
    fig, axes = plt.subplots(
        len(labels),
        len(cols),
        figsize=(4.2 * len(cols), 2.2 * len(labels)),
        sharex=True,
        squeeze=False,
    )
    for i, f_lab in enumerate(labels):
        for j, (col, title) in enumerate(cols):
            ax = axes[i, j]
            for run in runs:
                d = rs[(rs.field == f_lab) & (rs.run == run)]
                if d.empty or col not in d or d[col].isna().all():
                    continue
                ax.plot(d.lead, d[col], marker="o", ms=3, lw=1.4, label=run, **RUN_STYLE[run])
                if col == "rmse_ensmean" and run != "det":
                    ax.plot(d.lead, d.rmse_member, lw=1, ls=":", color=RUN_STYLE[run]["color"])
            if col == "spread_skill":
                ax.axhline(1, color="#888", lw=0.6)
            ax.set_title(
                f"{f_lab}: {title}" + (f" [{units[f_lab]}]" if col != "spread_skill" else ""),
                fontsize=8,
            )
            style(ax)
        axes[i, 0].set_ylabel(f_lab)
    for ax in axes[-1]:
        ax.set_xlabel("lead (days)")
    legend(fig, axes)
    fig.suptitle(
        f"{name}: 7-day rollouts, {YEAR}, {ninit} inits x {nmem} members (pole rows excluded)",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    fig.savefig(os.path.join(out, "plots", "rollout_scores.png"), dpi=120)
    plt.close(fig)

    # 2. corrections vs lead
    cols = [
        ("skill_mean_inf", "skill, member mean (M=inf)"),
        ("skill_mean", f"skill, {nmem}-member mean"),
        ("corr_member", "corr(g, r), members"),
        ("amp_member", "RMS(g)/RMS(r), members"),
        ("rms_resid", "RMS true residual"),
    ]
    fig, axes = plt.subplots(
        len(labels),
        len(cols),
        figsize=(3.4 * len(cols), 2.1 * len(labels)),
        sharex=True,
        squeeze=False,
    )
    for i, f_lab in enumerate(labels):
        for j, (col, title) in enumerate(cols):
            ax = axes[i, j]
            for run in cfg["runs"]:
                d = cs[(cs.field == f_lab) & (cs.run == run)]
                if not d.empty:
                    ax.plot(d.lead, d[col], marker="o", ms=3, lw=1.4, label=run, **RUN_STYLE[run])
            if col.startswith("skill"):
                ax.axhline(0, color="#888", lw=0.6)
            if col.startswith("amp"):
                ax.axhline(1, color="#888", lw=0.6)
            ax.set_title(f"{f_lab}: {title}", fontsize=8)
            style(ax)
    for ax in axes[-1]:
        ax.set_xlabel("correction lead (days)")
    legend(fig, axes)
    fig.suptitle(
        f"{name}: corrections g vs true residuals r = ERA5 - (x - g), per correction day ({ninit} inits)",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    fig.savefig(os.path.join(out, "plots", "corrections_vs_lead.png"), dpi=120)
    plt.close(fig)

    # 3. correction spectra (first and last correction)
    cdays = sorted(cs.lead.unique())
    first, last = cdays[0], cdays[-1]
    sub = ss[ss.kind == "corr"]
    fig, axes = plt.subplots(
        len(labels), 2, figsize=(9, 2.1 * len(labels)), sharex=True, squeeze=False
    )
    for i, f_lab in enumerate(labels):
        for run in cfg["runs"]:
            for c, ls in ((first, "-"), (last, ":")):
                d = sub[
                    (sub.field == f_lab)
                    & (sub.run == run)
                    & (sub.lead == c)
                    & (sub.wavenumber > 0)
                ]
                if d.empty:
                    continue
                kw = dict(color=RUN_STYLE[run]["color"], ls=ls, lw=1.3, label=f"{run} day {c}")
                axes[i, 0].plot(d.wavenumber, d.coherence, **kw)
                axes[i, 1].plot(d.wavenumber, d.ratio, **kw)
        axes[i, 0].set_title(f"{f_lab}: coherence(g, r)", fontsize=8)
        axes[i, 1].set_title(f"{f_lab}: power P(g)/P(r)", fontsize=8)
        axes[i, 1].set_yscale("log")
        axes[i, 1].axhline(1, color="#888", lw=0.6)
        axes[i, 0].axhline(0, color="#888", lw=0.6)
        for ax in axes[i]:
            style(ax)
    for ax in axes[-1]:
        ax.set_xlabel("zonal wavenumber (25-65 N/S)")
    legend(fig, axes)
    fig.suptitle(
        f"{name}: correction spectra, members (solid: first correction, dotted: last)", fontsize=10
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    fig.savefig(os.path.join(out, "plots", "correction_spectra.png"), dpi=120)
    plt.close(fig)

    # 4. state spectra
    sub = ss[ss.kind == "state"]
    fig, axes = plt.subplots(
        2, (len(labels) + 1) // 2, figsize=(3.4 * ((len(labels) + 1) // 2), 6), squeeze=False
    )
    for ax, f_lab in zip(axes.flat, labels):
        for run in cfg["runs"]:
            for k, ls in ((1, "-"), (3, "--"), (7, ":")):
                d = sub[
                    (sub.field == f_lab)
                    & (sub.run == run)
                    & (sub.lead == k)
                    & (sub.wavenumber > 0)
                ]
                if not d.empty:
                    ax.plot(
                        d.wavenumber,
                        d.ratio,
                        color=RUN_STYLE[run]["color"],
                        ls=ls,
                        lw=1.2,
                        label=f"{run} day {k}",
                    )
        ax.axhline(1, color="#888", lw=0.6)
        ax.set_yscale("log")
        ax.set_title(f"{f_lab}: P(member)/P(ERA5)", fontsize=8)
        ax.set_xlabel("zonal wavenumber")
        style(ax)
    legend(fig, axes)
    fig.suptitle(f"{name}: forecast power spectra relative to ERA5", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(os.path.join(out, "plots", "state_spectra.png"), dpi=120)
    plt.close(fig)

    # 5. maps of member-mean correction skill at the first correction
    runs_m = [r for r in cfg["runs"] if (r, labels[0]) in maps]
    if len(runs_m) == 2:
        proj = ccrs.Robinson()
        fig = plt.figure(figsize=(13, 2.3 * len(labels)))
        for i, f_lab in enumerate(labels):
            sk = {}
            for run in runs_m:
                mp = maps[(run, f_lab)]
                sk[run] = np.where(
                    (mp["r"] > 0) & keep[:, None],
                    1 - mp["e"] / np.where(mp["r"] > 0, mp["r"], 1),
                    np.nan,
                )
            panels = [
                (runs_m[0], sk[runs_m[0]], "RdBu_r", (-0.6, 0.6)),
                (runs_m[1], sk[runs_m[1]], "RdBu_r", (-0.6, 0.6)),
                (
                    f"{runs_m[1]} - {runs_m[0]}",
                    sk[runs_m[1]] - sk[runs_m[0]],
                    "PuOr_r",
                    (-0.4, 0.4),
                ),
            ]
            for j, (title, val, cmap, (lo, hi)) in enumerate(panels):
                ax = fig.add_subplot(len(labels), 3, 3 * i + j + 1, projection=proj)
                im = ax.pcolormesh(
                    lon,
                    lat,
                    val,
                    cmap=cmap,
                    vmin=lo,
                    vmax=hi,
                    transform=ccrs.PlateCarree(),
                    shading="auto",
                )
                ax.coastlines(lw=0.4, color="#52514e")
                ax.set_global()
                ax.set_title(f"{f_lab}: {title}", fontsize=8)
                fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        fig.suptitle(
            f"{name}: skill of the member-mean correction at day {first} ({ninit} inits)",
            fontsize=10,
        )
        fig.tight_layout()
        fig.savefig(os.path.join(out, "plots", "correction_maps.png"), dpi=110)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--family", nargs="+", default=list(FAMILIES))
    p.add_argument("--out", default=ROOT)
    args = p.parse_args()
    for name in args.family:
        evaluate_family(name, FAMILIES[name], os.path.join(args.out, name))
        print("wrote", os.path.join(args.out, name), flush=True)


if __name__ == "__main__":
    main()
