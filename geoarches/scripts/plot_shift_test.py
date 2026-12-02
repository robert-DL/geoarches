#!/usr/bin/env python3
"""
Figures for the shifted-inference-sigma test (submit_ft1418_dynamics_shift.sh).

Reads <root>/<config>/<n>-days/{spectra,scores}_c*.csv (checkpoint_dynamics.py output,
one directory per config "s<shift>_n<steps>") and the band decision levels sigma* of the
denoising diagnostic (evalstore/denoise_bands/plots/sigma_star.csv). Writes <root>/plots/:
  1_sigma_grids.png        where each config places its Euler steps, vs sigma* per band
  2_power_ratio.png        member / truth-residual power per zonal wavenumber, 8 variables
  3_gain_vs_steps.png      band power gain vs the number of Euler steps above sigma 0.95
  4_skill.png              spread/skill, MSSS and ensemble-mean correlation per variable
Colour = shift, filled marker / solid line = 25 steps, open marker / dashed line = 50 steps.

Usage: python scripts/plot_shift_test.py [evalstore/shift_test] [--days 5]
"""

import argparse
import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.special import logit
from scipy.stats import norm

VARS = ["Z500", "MSLP", "T850", "U850", "V850", "Q700", "T2m", "SST"]
BANDS = {"k1–3": (1, 3), "k4–9": (4, 9), "k10–20": (10, 20), "k21–60": (21, 60)}
SHIFT_COLOR = {1: "#257de0", 3: "#f47230", 6: "#00b894"}  # categorical slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
HIGH_SIGMA = 0.95

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.titlesize": 10,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "savefig.dpi": 160,
        "figure.dpi": 100,
    }
)


def parse(name):
    m = re.fullmatch(r"s(\d+)_n(\d+)", name)
    return int(m[1]), int(m[2])


def style(name):
    s, n = parse(name)
    c = SHIFT_COLOR[s]
    filled = n <= 25
    return dict(
        color=c,
        ls="-" if filled else "--",
        marker="o",
        mfc=c if filled else "white",
        mec=c,
        mew=1.6,
        ms=6.5,
    )


def grid_sigmas(shift, steps, sigma_min=0.001):
    """sigma at each Euler step (diffusers 0.29 FlowMatchEulerDiscrete, shift via config)."""
    u = np.linspace(1.0, sigma_min, steps)
    return shift * u / (1 + (shift - 1) * u)


def load(root, days, configs):
    spec, scores = {}, []
    for c in configs:
        d = f"{root}/{c}/{days}-days"
        s = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(f"{d}/spectra_c*.csv")))
        s = s[s.set.astype(str) == "2019"]
        spec[c] = s.groupby(["variable", "wavenumber"]).sum(numeric_only=True)
        sc = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(f"{d}/scores_c*.csv")))
        sc["config"] = c
        scores.append(sc)
    return spec, pd.concat(scores)


def band_ratio(spec_c, var, lo, hi):
    s = spec_c.loc[var].loc[lo:hi]
    return s.pow_member.sum() / s.pow_truth.sum()


def legend_handles(configs):
    return [
        Line2D([], [], label=f"shift {parse(c)[0]}, {parse(c)[1]} steps", **style(c))
        for c in configs
    ]


def title_legend(fig, title, handles, top=0.9):
    """Title first, legend below it, plots below both."""
    fig.suptitle(title, x=0.01, ha="left", y=0.99, fontsize=10)
    fig.legend(handles=handles, loc="upper left", ncol=len(handles), bbox_to_anchor=(0.005, 0.95))
    fig.tight_layout(rect=(0, 0, 1, top))


def spread_labels(y, min_gap):
    """Nudge label positions apart (keeps order), for direct labels at line ends."""
    order = np.argsort(y)
    out = np.array(y, dtype=float)
    for a, b in zip(order[:-1], order[1:]):
        if out[b] - out[a] < min_gap:
            out[b] = out[a] + min_gap
    return out


def fig_sigma_grids(configs, sigma_star, out):
    fig, (ax0, ax) = plt.subplots(2, 1, figsize=(9.5, 4.8), height_ratios=[1, 3.2], sharex=True)
    xlo, xhi, x_one = -7.4, 5.6, 5.1  # sigma = 1 (logit = inf) drawn at x_one
    z = np.linspace(xlo, xhi, 400)
    ax0.fill_between(z, norm.pdf(z), color="#cfcfcf", lw=0)
    ax0.set_yticks([])
    ax0.set_ylim(0, 0.45)
    fig.suptitle(
        "Where the sampler takes its Euler steps, and where each Z500 band is decided (5 d ft1418)",
        x=0.01,
        ha="left",
        y=0.985,
        fontsize=10,
    )
    ax0.text(-7.2, 0.2, "training noise levels\n(logit σ ~ N(0, 1))", color=INK2, fontsize=8)
    ax0.grid(False)
    ax0.spines["left"].set_visible(False)
    for a in (ax0, ax):
        a.axvspan(logit(HIGH_SIGMA), x_one + 0.3, color="#f5f5f5", zorder=0, lw=0)
    # band decision levels sigma* (Z500); label left of the line, k1-20 right of it
    for band, xs in sigma_star.items():
        x = min(logit(xs), x_one - 0.15)
        for a in (ax0, ax):
            a.axvline(x, color=INK2, lw=0.9, ls=":", zorder=1)
        right = band.startswith("k1–")
        ax0.text(
            x + (0.08 if right else -0.08),
            0.3,
            f"σ* {band}",
            ha="left" if right else "right",
            fontsize=7.5,
            color=INK2,
        )
    for i, c in enumerate(configs):
        s, n = parse(c)
        sig = grid_sigmas(s, n)
        x = np.where(sig >= 1, x_one, logit(np.clip(sig, 1e-9, 1 - 1e-9)))
        st = style(c)
        ax.plot(x, np.full_like(x, i), ls="none", marker="|", ms=13, mew=1.8, color=st["color"])
        hi = int((sig > HIGH_SIGMA).sum())
        lo = int((sig < 0.2).sum())
        ax.text(
            1.035,
            i,
            f"{lo}",
            va="center",
            ha="center",
            fontsize=9,
            transform=ax.get_yaxis_transform(),
        )
        ax.text(
            1.125,
            i,
            f"{hi}",
            va="center",
            ha="center",
            fontsize=9,
            fontweight="bold",
            transform=ax.get_yaxis_transform(),
        )
    for xa, lab in [(1.035, "σ < 0.2"), (1.125, f"σ > {HIGH_SIGMA}")]:
        ax.text(
            xa,
            -0.75,
            lab,
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=INK2,
            transform=ax.get_yaxis_transform(),
        )
    ax.set_yticks(
        range(len(configs)), [f"shift {parse(c)[0]}, {parse(c)[1]} steps" for c in configs]
    )
    ax.set_ylim(-0.6, len(configs) - 0.1)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ticks = [-6, -4, -2, 0, 2, 4]
    ax.set_xticks(ticks + [x_one], [f"{t}" for t in ticks] + ["σ=1"])
    ax.set_xlim(xlo, xhi)
    ax.set_xlabel("logit σ  (noise level; right = noisier)")
    sec = ax.secondary_xaxis("top", functions=(lambda v: v, lambda v: v))
    sec.set_xticks(
        [logit(v) for v in [0.01, 0.1, 0.5, 0.9, 0.99]], ["0.01", "0.1", "0.5", "0.9", "0.99"]
    )
    sec.tick_params(labelsize=7.5, colors=INK2)
    fig.text(
        0.99,
        0.01,
        "numbers: Euler steps in the σ range; dotted: σ* (denoising R² half-way to 1) per band",
        ha="right",
        fontsize=7.5,
        color=INK2,
    )
    fig.tight_layout(rect=(0, 0.02, 0.88, 0.97))
    fig.savefig(out)
    plt.close(fig)


def fig_power_ratio(configs, spec, out):
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.6), sharex=True, sharey=True)
    k = np.arange(1, 61)
    for ax, var in zip(axes.flat, VARS):
        ax.axhline(1, color=INK2, lw=0.9, ls=(0, (4, 3)))
        for b in [3.5, 9.5, 20.5]:
            ax.axvline(b, color=GRID, lw=1.0, zorder=0)
        for c in configs:
            s = spec[c].loc[var].loc[1:60]
            st = style(c)
            ax.plot(k, s.pow_member / s.pow_truth, color=st["color"], ls=st["ls"], lw=1.6)
        ax.set_title(var, loc="left", fontweight="bold")
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 10, 20, 60], ["1", "3", "10", "20", "60"])
        ax.set_ylim(0, 1.3)
    for ax in axes[1]:
        ax.set_xlabel("zonal wavenumber k (25–65° N/S)")
    for ax in axes[:, 0]:
        ax.set_ylabel("member power / truth power")
    axes[0, 0].text(1.05, 1.03, "calibrated", fontsize=7.5, color=INK2, va="bottom")
    handles = [
        Line2D(
            [],
            [],
            color=style(c)["color"],
            ls=style(c)["ls"],
            lw=1.8,
            label=f"shift {parse(c)[0]}, {parse(c)[1]} steps",
        )
        for c in configs
    ]
    title_legend(
        fig,
        "Member power relative to the true residual, 5 d ft1418, 2019 (24 dates × 8 members)",
        handles,
    )
    fig.savefig(out)
    plt.close(fig)


def fig_gain(configs, spec, out, base="s1_n25"):
    panels = {"Large scales, k 1–9": (1, 9), "Small scales, k 21–60": (21, 60)}
    hi_steps = {c: int((grid_sigmas(*parse(c)) > HIGH_SIGMA).sum()) for c in configs}
    order = sorted(configs, key=lambda c: hi_steps[c])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    show = ["Z500", "MSLP", "T850", "Q700", "SST"]
    for ax, (title, (lo, hi)) in zip(axes, panels.items()):
        ax.axhline(1, color=INK2, lw=0.9)
        ends = []
        for var in show:
            g = [
                band_ratio(spec[c], var, lo, hi) / band_ratio(spec[base], var, lo, hi)
                for c in order
            ]
            x = [hi_steps[c] for c in order]
            ax.plot(x, g, color="#9a9a9a", lw=1.0, zorder=1)
            for xi, gi, c in zip(x, g, order):
                st = style(c)
                ax.plot(
                    xi,
                    gi,
                    ls="none",
                    marker="o",
                    ms=7,
                    mfc=st["mfc"],
                    mec=st["mec"],
                    mew=1.6,
                    zorder=2,
                )
            ends.append(g[-1])
        for var, yl in zip(show, spread_labels(ends, 0.05)):
            ax.text(x[-1] + 0.3, yl, var, va="center", fontsize=8)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel(f"Euler steps with σ > {HIGH_SIGMA}")
        ax.set_xticks(sorted(set(hi_steps.values())))
        ax.set_xlim(1.5, 8.3)
    axes[0].set_ylabel("member power gain vs shift 1, 25 steps (×)")
    axes[1].text(
        0.02,
        0.97,
        "not a function of high-σ steps alone: shift 6 at 25 steps keeps\n"
        "1 step below σ 0.2 and loses small-scale power to shift 3",
        transform=axes[1].transAxes,
        va="top",
        fontsize=7.5,
        color=INK2,
    )
    title_legend(
        fig,
        "Large-scale power grows with the number of high-noise Euler steps, "
        "whatever the total step count",
        legend_handles(configs),
    )
    fig.savefig(out)
    plt.close(fig)


def fig_skill(configs, scores, pairs, out, base="s1_n25"):
    """Spread/skill as values; MSSS and corr(ensemble mean) as paired per-date changes
    against the run that drew the same initial noise (pairs: config -> scores frame)."""
    agg = scores.groupby(["variable", "config"]).spread_skill.mean()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True)
    off = np.linspace(-0.24, 0.24, len(configs))
    ax = axes[0]
    ax.axvline(1.0, color=INK2, lw=0.9)
    for j, var in enumerate(VARS):
        vals = [agg.loc[(var, c)] for c in configs]
        ax.plot([min(vals), max(vals)], [j, j], color=GRID, lw=3, zorder=1, solid_capstyle="round")
        for o, c, v in zip(off, configs, vals):
            st = style(c)
            ax.plot(
                v,
                j + o,
                ls="none",
                marker="o",
                ms=6.5,
                mfc=st["mfc"],
                mec=st["mec"],
                mew=1.5,
                zorder=2,
            )
    ax.set_title("spread / skill  (1 = calibrated)", loc="left", fontsize=9)
    others = [c for c in configs if c != base]
    off2 = np.linspace(-0.2, 0.2, len(others))
    for ax, (m, title) in zip(
        axes[1:],
        [
            ("msss", "Δ MSSS of the ensemble-mean correction"),
            ("corr_ensmean", "Δ corr(ensemble mean, true residual)"),
        ],
    ):
        ax.axvline(0.0, color=INK2, lw=0.9)
        for o, c in zip(off2, others):
            cur = scores[scores.config == c].set_index(["init", "variable"])[m]
            ref = pairs[c].set_index(["init", "variable"])[m]
            d = (cur - ref).dropna().groupby("variable")
            mean, se = d.mean(), d.std() / np.sqrt(d.count())
            st = style(c)
            y = np.arange(len(VARS)) + o
            ax.errorbar(
                mean.reindex(VARS),
                y,
                xerr=1.96 * se.reindex(VARS),
                ls="none",
                marker="o",
                ms=6.5,
                mfc=st["mfc"],
                mec=st["mec"],
                mew=1.5,
                ecolor=st["color"],
                elinewidth=1.2,
                capsize=0,
            )
        ax.set_title(f"{title}\nvs same-noise shift 1 / 25 steps, ± 95 %", loc="left", fontsize=9)
    for ax in axes:
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(VARS)), VARS)
    axes[0].invert_yaxis()
    title_legend(
        fig,
        "More member amplitude raises spread/skill; ensemble-mean skill does not suffer "
        "(24 dates of 2019)",
        legend_handles(configs),
        top=0.88,
    )
    fig.savefig(out)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("root", nargs="?", default="evalstore/shift_test")
    p.add_argument("--days", type=int, default=5)
    p.add_argument("--sigma-star", default="evalstore/denoise_bands/plots/sigma_star.csv")
    p.add_argument(
        "--star-label",
        default=None,
        help="Model label in sigma_star.csv (default <days>d-ft1418).",
    )
    # Identical seeds gave two initial-noise families across processes (notes/RUNS.md, shift
    # test): s1_n25 / s3_n25 / s3_n50 share one, s6_n25 / s1_n50 share the other with the
    # earlier checkpoint_dynamics_ft1418 run (shift 1, 25 steps). Paired changes use the
    # shift-1/25-step run of the same family.
    p.add_argument(
        "--old",
        default="evalstore/checkpoint_dynamics_ft1418/ft",
        help="Earlier shift-1/25-step run (same model, step --step).",
    )
    p.add_argument("--step", type=int, default=20000)
    p.add_argument("--pair-with-old", nargs="*", default=["s6_n25", "s1_n50"])
    args = p.parse_args()
    configs = sorted((os.path.basename(d) for d in glob.glob(f"{args.root}/s*_n*")), key=parse)
    out = f"{args.root}/plots"
    os.makedirs(out, exist_ok=True)
    spec, scores = load(args.root, args.days, configs)

    ss = pd.read_csv(args.sigma_star)
    ss = ss[(ss.label == (args.star_label or f"{args.days}d-ft1418")) & (ss.variable == "Z500")]
    ss = ss.set_index("band").sigma_star
    sigma_star = {
        "k1–20": ss[["k1-3", "k4-9", "k10-20"]].mean(),
        "k21–60": ss["k21-60"],
        "k61+": ss["k61+"],
    }

    old = pd.concat(
        pd.read_csv(f) for f in glob.glob(f"{args.old}/{args.days}-days/scores_c*.csv")
    )
    old = old[(old.step == args.step) & (old.set.astype(str) == "2019")]
    base = scores[scores.config == "s1_n25"]
    pairs = {c: old if c in args.pair_with_old else base for c in configs}

    fig_sigma_grids(configs, sigma_star, f"{out}/1_sigma_grids.png")
    fig_power_ratio(configs, spec, f"{out}/2_power_ratio.png")
    fig_gain(configs, spec, f"{out}/3_gain_vs_steps.png")
    fig_skill(configs, scores, pairs, f"{out}/4_skill.png")
    print("wrote", out)


if __name__ == "__main__":
    main()
