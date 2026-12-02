#!/usr/bin/env python3
"""
At which noise level does the generative model decide each variable and spatial scale?

Single-call denoising test (no sampling loop): for each init date the true target residual x
(normalised exactly as in DiffusionModule.training_step) is noised to
    x_s = (1 - s) x + s eps            (one eps per date and draw, reused for every s)
and the network is called once at timestep s * num_train_timesteps. With
prediction_type == "sample" it returns xhat(s) ~ E[x | x_s, conditioning]. Per variable and
zonal wavenumber band (25-65 deg N/S, cos-lat weights, one-sided spectrum, k = 0..N/2):
    R2(B, s) = 1 - sum_B P(xhat - x) / sum_B P(x)
goes from ~1 at s -> 0 to the skill of the deterministic part at s = 1. The band is
"decided" where R2 is halfway between those (sigma*).

compute:  GPU, writes <out>/<label>/bands_<step>[_<tag>].csv with the band sums
          (P_x, P_err, P_xhat, cross) per (step, draw-summed, s, variable, band).
plot:     CPU, reads every <out>/*/bands*.csv and writes <out>/plots/:
          r2_vs_sigma.png (R2 vs logit s per variable and band, one figure row per model
          group, training density of s shaded), sigma_star.csv / sigma_star.png
          (sigma* per model, variable and band, and the share of training samples above it).

Usage:
    python scripts/denoise_bands.py compute awgen-s2s-2x2-doy-depth2 --label 1d-base --days 1 \
        --steps 220000 --dates 2019-01-01 2019-01-15 ... --out evalstore/denoise_bands
    python scripts/denoise_bands.py plot evalstore/denoise_bands
All 13 pressure levels of Z, U, T, Q (one figure per model and variable, r2_levels_<label>_<var>.png):
    python scripts/denoise_bands.py compute ... --channels levels --out evalstore/denoise_bands_levels
    python scripts/denoise_bands.py plot-levels evalstore/denoise_bands_levels
"""

import argparse
import glob
import os

import numpy as np
import numpy.fft as npfft
import pandas as pd
from scipy.special import expit

VARIABLES = {  # label -> (group, variable, level)
    "Z500": ("level", "geopotential", 500),
    "T850": ("level", "temperature", 850),
    "U850": ("level", "u_component_of_wind", 850),
    "V850": ("level", "v_component_of_wind", 850),
    "Q700": ("level", "specific_humidity", 700),
    "T2m": ("surface", "2m_temperature", None),
    "MSLP": ("surface", "mean_sea_level_pressure", None),
    "SST": ("surface", "sea_surface_temperature", None),
}
# --channels levels: these variables at every pressure level, labelled e.g. "Z500", "Q1000".
LEVEL_VARS = {
    "Z": "geopotential",
    "U": "u_component_of_wind",
    "T": "temperature",
    "Q": "specific_humidity",
}
LEVEL_NAMES = {"Z": "Geopotential", "U": "U wind", "T": "Temperature", "Q": "Specific humidity"}
LEVEL_LABEL = r"^(?P<var>[ZUTQ])(?P<level>\d+)$"
BANDS = {
    "k0": (0, 0),
    "k1-3": (1, 3),
    "k4-9": (4, 9),
    "k10-20": (10, 20),
    "k21-60": (21, 60),
    "k61+": (61, 10**6),
}
BAND_COLORS = [
    "#0d366b",
    "#2a78d6",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
]  # k1-3 ... k61+, large -> small scales
SIGMAS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.88, 0.93, 0.96, 0.98, 0.99, 0.995, 1.0]
SPEC_LAT = (25.0, 65.0)


def channel_index(cfg, channels="standard"):
    variables, levels = cfg.stats.module.variables, list(cfg.stats.module.levels)
    out = {}
    if channels == "levels":
        for short, var in LEVEL_VARS.items():
            if var in variables["level"]:
                vi = list(variables["level"]).index(var)
                out.update({f"{short}{lev}": ("level", vi, li) for li, lev in enumerate(levels)})
        return out
    for label, (group, var, level) in VARIABLES.items():
        if var in variables[group]:
            out[label] = (
                group,
                list(variables[group]).index(var),
                levels.index(level) if level is not None else 0,
            )
    return out


def band_sums(a, b, mask, lat):
    """a = target, b = estimate, (B, lat, lon) numpy; mask: valid points. -> {band: (Px, Perr, Pb, cross)}."""

    sel = (np.abs(lat) >= SPEC_LAT[0]) & (np.abs(lat) <= SPEC_LAT[1])
    a, b, m = a[:, sel], b[:, sel], mask[:, sel]
    a, b = np.where(m, a, 0.0), np.where(m, b, 0.0)
    A, E, Bh = npfft.rfft(a, axis=-1), npfft.rfft(b - a, axis=-1), npfft.rfft(b, axis=-1)
    n = a.shape[-1]
    c = np.full(A.shape[-1], 2.0)
    c[0] = 1.0
    if n % 2 == 0:
        c[-1] = 1.0
    w = np.cos(np.deg2rad(lat[sel]))[None, :, None] * c
    spec = {
        "P_x": (w * np.abs(A) ** 2).sum((0, 1)),
        "P_err": (w * np.abs(E) ** 2).sum((0, 1)),
        "P_xhat": (w * np.abs(Bh) ** 2).sum((0, 1)),
        "cross": (w * (np.conj(A) * Bh).real).sum((0, 1)),
    }
    k = np.arange(A.shape[-1])
    return {
        name: {q: float(v[(k >= lo) & (k <= hi)].sum()) for q, v in spec.items()}
        for name, (lo, hi) in BANDS.items()
    }


def noise_power(n_lat, n_lon, n_samples):
    lat = np.linspace(90, -90, n_lat)
    sel = (np.abs(lat) >= SPEC_LAT[0]) & (np.abs(lat) <= SPEC_LAT[1])

    pb_eps = {}
    c = 2 * np.ones(n_lon // 2 + 1)
    c[0] = 1
    if n_lon % 2 == 0:
        c[-1] = 1
    lat_weight = np.cos(np.deg2rad(lat[sel])).sum()
    for band, (bmin, bmax) in BANDS.items():
        ck = c[bmin : bmax + 1]
        power = n_samples * n_lon * lat_weight * ck.sum()
        pb_eps[band] = power

    return pb_eps


def compute(args):
    import hydra
    import torch
    from omegaconf import OmegaConf

    from geoarches.lightning_modules.base_module import load_module
    from geoarches.main_hydra import collate_fn
    from geoarches.utils.tensordict_utils import tensordict_apply

    out_dir = os.path.join(args.out, args.label)
    os.makedirs(out_dir, exist_ok=True)
    module, cfg = load_module(
        args.model, return_config=True, ckpt_fname=f"checkpoint_global_step={args.steps[0]}.ckpt"
    )
    assert module.prediction_type == "sample", module.prediction_type
    assert module.learn_residual == "pred", module.learn_residual
    ds_cfg = OmegaConf.to_container(cfg.dataloader.dataset, resolve=True)
    ds_cfg.pop("filename_filter", None)
    dataset = hydra.utils.instantiate(ds_cfg, cfg.stats, domain=args.domain, filename_filter=False)
    target_hours = int(
        cfg.dataloader.dataset.get("target_lead_hours") or cfg.dataloader.dataset.lead_time_hours
    )
    assert target_hours == 24 * args.days, (target_hours, args.days)
    idx = channel_index(cfg, args.channels)
    T = module.noise_scheduler.config.num_train_timesteps
    shift = getattr(module.noise_scheduler.config, "shift", 1.0)
    assert shift == 1.0, f"scheduler shift {shift}: timestep = sigma * T only holds without shift"
    dev = module.device

    def to_np(td, label):
        g, vi, li = idx[label]
        return td[g][:, vi, li].float().cpu().numpy()

    batches = []
    for d in args.dates:
        b = collate_fn([dataset.select_from_nptime(np.datetime64(pd.Timestamp(d), "ns"))])
        assert pd.Timestamp(int(b["timestamp"][0]), unit="s") == pd.Timestamp(d)
        batches.append((d, {k: v.to(dev) for k, v in b.items()}))
    lat = np.linspace(90, -90, next(iter(batches[0][1]["next_state"].values())).shape[-2])

    for si, step in enumerate(args.steps):
        if si > 0:
            module.init_from_ckpt(
                os.path.join("modelstore", args.model),
                ckpt_fname=f"checkpoint_global_step={step}.ckpt",
                missing_warning=False,
            )
            module.eval()
        acc = {}
        for d, b in batches:
            # Target exactly as in training_step.
            raw = b["next_state"] - b["pred_state"]
            valid = tensordict_apply(lambda t: ~torch.isnan(t), raw)
            x = tensordict_apply(lambda t: torch.nan_to_num(t, nan=0.0), raw)
            x = tensordict_apply(torch.mul, x, module.state_scaler_for(b))
            if module.var_mask is not None:
                x = tensordict_apply(torch.mul, x, module.var_mask.to(dev))
            x_np = {k: to_np(x, k) for k in idx}
            m_np = {k: to_np(valid, k) > 0.5 for k in idx}
            for draw in range(args.draws):
                g = torch.Generator(device=dev).manual_seed(
                    int(pd.Timestamp(d).value // 10**9) * 10 + draw
                )
                eps = tensordict_apply(
                    lambda t: torch.randn(t.shape, generator=g, device=dev, dtype=t.dtype), x
                )
                for c0 in range(0, len(SIGMAS), args.chunk):
                    sig = SIGMAS[c0 : c0 + args.chunk]
                    n = len(sig)
                    bb = {k: torch.cat([v] * n) for k, v in b.items()}
                    s = torch.tensor(sig, device=dev, dtype=torch.float32)
                    s5 = s[:, None, None, None, None]
                    xs = tensordict_apply(
                        lambda a, e: (1 - s5) * torch.cat([a] * n) + s5 * torch.cat([e] * n),
                        x,
                        eps,
                    )
                    with torch.no_grad():
                        xhat = module.forward(bb, xs, s * T, pred_state=bb["pred_state"])
                    for k in idx:
                        xh = to_np(xhat, k)
                        for j, sv in enumerate(sig):
                            res = band_sums(x_np[k], xh[j : j + 1], m_np[k], lat)
                            for band, q in res.items():
                                key = (step, sv, k, band)
                                a = acc.setdefault(
                                    key, {"P_x": 0.0, "P_err": 0.0, "P_xhat": 0.0, "cross": 0.0}
                                )
                                for name, val in q.items():
                                    a[name] += val
            print(f"{args.label} step {step} {d} done", flush=True)
        rows = [
            dict(
                model=args.model,
                label=args.label,
                lead=args.days,
                step=st,
                sigma=sv,
                variable=k,
                band=bd,
                **v,
            )
            for (st, sv, k, bd), v in acc.items()
        ]
        sfx = f"_{args.tag}" if args.tag else ""
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"bands_{step}{sfx}.csv"), index=False)


def sigma_star(d, level=None):
    """d: rows of one (label, step, variable, band) sorted by sigma -> (sigma*, R2 at s=1)."""

    s = d.sigma.values
    r2 = 1 - d.P_err.values / d.P_x.values
    r1 = r2[s == 1.0][0] if (s == 1.0).any() else r2[-1]
    half = 0.5 * (1 + r1) if level is None else level
    z = np.log(s / np.clip(1 - s, 1e-6, None))
    above = np.where(r2 < half)[0]
    if len(above) == 0:
        return np.nan, r1
    i = above[0]
    if i == 0:
        return s[0], r1
    # interpolate in logit(sigma)
    f = (r2[i - 1] - half) / (r2[i - 1] - r2[i])
    zs = z[i - 1] + f * (z[i] - z[i - 1])
    return float(1 / (1 + np.exp(-zs))), r1


def load_bands(root, n_samples=48):
    """Band sums of every <root>/*/bands*.csv, summed over files (extra dates / tags add up), plus R2."""
    files = glob.glob(os.path.join(root, "*", "bands_*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files])
    df = df.groupby(["label", "lead", "step", "sigma", "variable", "band"], as_index=False)[
        ["P_x", "P_err", "P_xhat", "cross"]
    ].sum()
    df["R2"] = 1 - df.P_err / df.P_x
    Pb_eps = noise_power(181, 360, n_samples)
    df["Pb_eps"] = df.band.map(Pb_eps)
    df["S_B"] = df.P_x / df.Pb_eps
    df["half_ln_S"] = 0.5 * np.log(df["S_B"])
    # Gaussian (Wiener) reference: depends only on the data's S_B and on sigma, not on the network.
    r = (1 - df.sigma) ** 2 * df.S_B / df.sigma**2
    df["R2_Gauss"] = r / (1 + r)
    return df


def star_table(df):
    """sigma* (see sigma_star) per (label, lead, step, variable, band)."""
    from scipy.stats import norm

    star = []
    for (lab, lead, step, v, bd), d in df.groupby(["label", "lead", "step", "variable", "band"]):
        ss, r1 = sigma_star(d.sort_values("sigma"))
        ssl, _ = sigma_star(d.sort_values("sigma"), level=0.5)
        hls = d.half_ln_S.iloc[0]  # same for every sigma of the group
        star.append(
            dict(
                label=lab,
                lead=lead,
                step=step,
                variable=v,
                band=bd,
                sigma_star=ss,
                logit_sigma_star=np.log(ss / (1 - ss)) if 0 < ss < 1 else np.nan,
                logit_sigma_half=np.log(ssl / (1 - ssl)) if 0 < ssl < 1 else np.nan,
                half_ln_S=hls,
                delta=np.log(ssl / (1 - ssl)) - hls if 0 < ssl < 1 else np.nan,
                train_share_above=1 - norm.cdf(np.log(ss / (1 - ss))) if 0 < ss < 1 else np.nan,
                R2_at_sigma1=r1,
            )
        )
    return pd.DataFrame(star)


def model_order(labels):
    return sorted(labels, key=lambda s: (int(s.split("d")[0]) if s[0].isdigit() else 99, s))


def plot(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import norm

    df = load_bands(args.root)
    out = os.path.join(args.root, "plots")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "r2.csv"), index=False)
    star = star_table(df)
    star.to_csv(os.path.join(out, "sigma_star.csv"), index=False, float_format="%.3f")

    variables = [v for v in VARIABLES if v in df.variable.unique()]
    bands = [b for b in BANDS if b != "k0"]
    bcol = dict(zip(bands, BAND_COLORS))
    labels = model_order(df.label.unique())
    zgrid = np.linspace(-3.2, 5.5, 300)
    for lab in labels:
        d0 = df[df.label == lab]
        step = d0.step.max()
        fig, axes = plt.subplots(
            1, len(variables), figsize=(2.6 * len(variables), 2.9), sharey=True, squeeze=False
        )
        for j, v in enumerate(variables):
            ax = axes[0, j]
            dens = norm.pdf(zgrid)
            ax.fill_between(
                zgrid,
                0,
                dens / dens.max(),
                color="#e5e4e0",
                lw=0,
                label="training density of logit σ",
            )
            for bd in bands:
                d = d0[(d0.variable == v) & (d0.band == bd) & (d0.step == step)].sort_values(
                    "sigma"
                )
                if d.empty or d.P_x.sum() == 0:
                    continue
                z = np.log(d.sigma.clip(upper=0.9995) / (1 - d.sigma.clip(upper=0.9995)))
                ax.plot(z, d.R2, color=bcol[bd], lw=1.6, marker="o", ms=2.5, label=bd)
                # Gaussian reference R2_W(z) = sigmoid(ln S_B - 2 z), smooth on zgrid
                S = d.S_B.iloc[0]
                ax.plot(
                    zgrid,
                    expit(np.log(S) - 2.0 * zgrid),
                    ls="--",
                    lw=1.0,
                    color=bcol[bd],
                    label="Gaussian reference" if bd == bands[0] else None,
                )

                ss = star[
                    (star.label == lab)
                    & (star.step == step)
                    & (star.variable == v)
                    & (star.band == bd)
                ].sigma_star
                if len(ss) and np.isfinite(ss.iloc[0]) and 0 < ss.iloc[0] < 1:
                    ax.axvline(
                        np.log(ss.iloc[0] / (1 - ss.iloc[0])), color=bcol[bd], lw=0.6, ls=":"
                    )
            ax.set_title(v, fontsize=9)
            ax.set_xlim(zgrid[0], zgrid[-1])
            ax.set_ylim(-0.05, 1.02)
            ax.set_xlabel("logit σ  (σ=1: pure noise)", fontsize=8)
            ax.grid(color="#e5e4e0", lw=0.5)
            for sd in ("top", "right"):
                ax.spines[sd].set_visible(False)
        axes[0, 0].set_ylabel("R² of x̂ vs target")
        h, lb = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, lb, loc="lower center", ncol=len(lb), frameon=False, fontsize=8)
        fig.suptitle(
            f"{lab} (step {step}): share of each wavenumber band (25-65 N/S) recovered from one denoising call",
            fontsize=10,
        )
        fig.tight_layout(rect=(0, 0.1, 1, 0.93))
        fig.savefig(os.path.join(out, f"r2_vs_sigma_{lab}.png"), dpi=110)
        plt.close(fig)

    # sigma* summary: logit sigma* per band, one panel per variable, one line per model (last step)
    last = star.merge(star.groupby("label").step.max().reset_index(), on=["label", "step"])
    fig, axes = plt.subplots(
        1, len(variables), figsize=(2.6 * len(variables), 3.0), sharey=True, squeeze=False
    )
    pal = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
    for j, v in enumerate(variables):
        ax = axes[0, j]
        for i, lab in enumerate(labels):
            d = last[(last.label == lab) & (last.variable == v)].set_index("band").reindex(bands)
            ax.plot(
                range(len(bands)),
                d.logit_sigma_star,
                marker="o",
                ms=3,
                lw=1.3,
                color=pal[i % len(pal)],
                label=lab,
            )
        for q, ls in ((0.9, ":"), (0.75, "--")):  # logit-normal training density quantiles
            ax.axhline(norm.ppf(q), color="#8a8a86", lw=0.7, ls=ls)
        ax.set_xticks(range(len(bands)))
        ax.set_xticklabels(bands, rotation=45, fontsize=7)
        ax.set_title(v, fontsize=9)
        ax.grid(color="#e5e4e0", lw=0.5)
        for sd in ("top", "right"):
            ax.spines[sd].set_visible(False)
    axes[0, 0].set_ylabel("logit σ*  (band half decided)")
    h, lb = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lb, loc="lower center", ncol=min(len(lb), 6), frameon=False, fontsize=8)
    fig.suptitle(
        "Noise level at which each band is decided; grey: 75 % (dashed) / 90 % (dotted) of training σ lie below",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.14, 1, 0.92))
    fig.savefig(os.path.join(out, "sigma_star.png"), dpi=110)
    plt.close(fig)
    print("wrote", out)


def plot_levels(args):
    """compute --channels levels -> per model and variable (Z, U, T, Q) one figure: R2 vs logit sigma
    per wavenumber band for each of the 13 pressure levels, plus a sigma*-vs-pressure profile."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    from scipy.stats import norm

    df = load_bands(args.root)
    df = pd.concat([df, df.variable.str.extract(LEVEL_LABEL)], axis=1).dropna(subset=["level"])
    df["level"] = df.level.astype(int)
    out = os.path.join(args.root, "plots")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "r2_levels.csv"), index=False)
    star = star_table(df)
    star = pd.concat([star, star.variable.str.extract(LEVEL_LABEL)], axis=1)
    star["level"] = star.level.astype(int)
    star.to_csv(os.path.join(out, "sigma_star_levels.csv"), index=False, float_format="%.3f")

    bands = [b for b in BANDS if b != "k0"]
    bcol = dict(zip(bands, BAND_COLORS))
    grey, muted = "#e5e4e0", "#8a8a86"
    zgrid = np.linspace(-3.2, 5.5, 300)
    dens = norm.pdf(zgrid) / norm.pdf(0)
    ncol = 5
    for lab in model_order(df.label.unique()):
        step = df[df.label == lab].step.max()
        for var in [v for v in LEVEL_VARS if v in df["var"].unique()]:
            d0 = df[(df.label == lab) & (df.step == step) & (df["var"] == var)]
            s0 = star[(star.label == lab) & (star.step == step) & (star["var"] == var)]
            levels = sorted(
                d0[d0.P_x > 0].level.unique()
            )  # var_mask models: masked channels have no target
            if not levels:
                continue
            nrow = int(np.ceil((len(levels) + 2) / ncol))
            fig, axes = plt.subplots(
                nrow, ncol, figsize=(2.7 * ncol, 2.35 * nrow + 0.5), squeeze=False
            )
            axes = axes.ravel()
            for i, lev in enumerate(levels):
                ax = axes[i]
                ax.fill_between(
                    zgrid, 0, dens, color=grey, lw=0, label="training density of logit σ"
                )
                for bd in bands:
                    d = d0[(d0.level == lev) & (d0.band == bd)].sort_values("sigma")
                    if d.empty or d.P_x.sum() == 0:
                        continue
                    sc = d.sigma.clip(upper=0.9995)
                    ax.plot(
                        np.log(sc / (1 - sc)),
                        d.R2,
                        color=bcol[bd],
                        lw=1.5,
                        marker="o",
                        ms=2,
                        label=bd,
                    )
                    ax.plot(
                        zgrid,
                        expit(np.log(d.S_B.iloc[0]) - 2.0 * zgrid),
                        ls="--",
                        lw=1.0,
                        color=bcol[bd],
                        label="Gaussian reference" if bd == bands[0] else None,
                    )
                    ss = s0[(s0.level == lev) & (s0.band == bd)].logit_sigma_star
                    if len(ss) and np.isfinite(ss.iloc[0]):
                        ax.axvline(ss.iloc[0], color=bcol[bd], lw=0.6, ls=":")
                ax.set_xlim(zgrid[0], zgrid[-1])
                ax.set_ylim(-0.05, 1.02)
                ax.set_title(f"{var} {lev} hPa", fontsize=9)
                ax.tick_params(labelsize=7, labelleft=(i % ncol == 0))
                if i % ncol == 0:
                    ax.set_ylabel("R² of x̂ vs target", fontsize=8)
                if i + ncol >= len(levels):  # nothing below this panel
                    ax.set_xlabel("logit σ  (0: σ=0.5, →∞: pure noise)", fontsize=7)
                ax.grid(color=grey, lw=0.5)
                for sd in ("top", "right"):
                    ax.spines[sd].set_visible(False)

            # sigma* profile over pressure, one line per band
            ax = axes[len(levels)]
            for bd in bands:
                d = s0[s0.band == bd].sort_values("level")
                ax.plot(d.logit_sigma_star, d.level, color=bcol[bd], lw=1.5, marker="o", ms=2.5)
            for q, ls in ((0.9, ":"), (0.99, "--")):
                ax.axvline(norm.ppf(q), color=muted, lw=0.8, ls=ls)
            ax.set_yscale("log")
            ax.set_ylim(1050, 45)
            ax.set_yticks([50, 100, 200, 300, 500, 700, 1000])
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_title("σ* per level", fontsize=9)
            ax.set_xlabel("logit σ*  (band half decided)", fontsize=7)
            ax.set_ylabel("hPa", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(color=grey, lw=0.5)
            for sd in ("top", "right"):
                ax.spines[sd].set_visible(False)

            # legend in the next free slot, remaining slots off
            h, lb = axes[0].get_legend_handles_labels()
            h += [
                Line2D([], [], color=BAND_COLORS[0], lw=0.8, ls=":"),
                Line2D([], [], color=muted, lw=0.8, ls=":"),
                Line2D([], [], color=muted, lw=0.8, ls="--"),
            ]
            lb += [
                "σ* of the band (band colour)",
                "profile: 90 % of training σ below",
                "profile: 99 % of training σ below",
            ]
            axes[len(levels) + 1].legend(h, lb, loc="center", frameon=False, fontsize=8)
            for ax in axes[len(levels) + 1 :]:
                ax.axis("off")
            fig.suptitle(
                f"{lab} (step {step}), {LEVEL_NAMES[var]}: share of each zonal wavenumber band "
                f"(25-65 N/S) recovered from one denoising call",
                fontsize=10,
            )
            fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
            fig.savefig(os.path.join(out, f"r2_levels_{lab}_{var}.png"), dpi=110)
            plt.close(fig)
    print("wrote", out)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compute")
    c.add_argument("model")
    c.add_argument("--label", required=True)
    c.add_argument("--days", type=int, required=True)
    c.add_argument("--steps", type=int, nargs="+", required=True)
    c.add_argument("--dates", nargs="+", required=True)
    c.add_argument("--draws", type=int, default=2, help="noise draws per date")
    c.add_argument("--chunk", type=int, default=4, help="noise levels per forward batch")
    c.add_argument("--domain", default="aimip_trainval_24")
    c.add_argument("--tag", default="")
    c.add_argument("--out", required=True)
    c.add_argument(
        "--channels",
        choices=["standard", "levels"],
        default="standard",
        help="standard: Z500 T850 U850 V850 Q700 T2m MSLP SST; levels: Z U T Q at all pressure levels",
    )
    q = sub.add_parser("plot")
    q.add_argument("root")
    ql = sub.add_parser("plot-levels")
    ql.add_argument("root")
    args = p.parse_args()
    {"compute": compute, "plot": plot, "plot-levels": plot_levels}[args.cmd](args)


if __name__ == "__main__":
    main()
