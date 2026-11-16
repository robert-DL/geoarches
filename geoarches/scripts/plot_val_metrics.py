#!/usr/bin/env python3
"""
Plots validation metrics logged during training (logs/experiments/<run>/metrics.csv)
for several generative runs against training step, one panel per metric (rows)
and variable (columns).

By default the w/o-SST runs are compared to the depth-2 lead runs (color = target
lead, line style = run family). With --runs, the given runs are plotted instead
(one color each), and --refs adds runs drawn as horizontal lines at the mean of
their last 5 validation points, e.g. a lr=0 copy of a fine-tune giving the base model's
score on the same validation set.

The metric columns are named <metric>_<VAR>_24h; the "24h" is the dataset's
lead_time_hours, the score is for the run's target lead (target_lead_hours).

Usage:
    python plot_val_metrics.py <out.png> [--xmax STEPS]
    python plot_val_metrics.py <out.png> --runs RUN[=LABEL] ... [--refs RUN[=LABEL] ...]
"""

import argparse
import os
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

LOGS = os.path.join(
    os.environ.get("GEOARCHES", "/work/bk1450/b383170/repositories/geoarches/geoarches"),
    "logs/experiments",
)

# Default comparison: run -> (lead days, family)
RUNS = {
    "awgen-s2s-2x2-doy-wo-sst-lead1d": (1, "w/o SST, depth 1"),
    "awgen-s2s-2x2-doy-wo-sst-lead3d": (3, "w/o SST, depth 1"),
    "awgen-s2s-2x2-doy-wo-sst-lead5d": (5, "w/o SST, depth 1"),
    "awgen-s2s-2x2-doy-depth2-lead3d": (3, "with SST, depth 2"),
    "awgen-s2s-2x2-doy-depth2-lead5d": (5, "with SST, depth 2"),
}
LEAD_COLORS = {1: "#2a78d6", 3: "#eb6834", 5: "#1baf7a"}
FAMILY_STYLES = {"w/o SST, depth 1": "-", "with SST, depth 2": "--"}
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]

# (column prefix, label, reference line)
METRICS = [
    ("frmse", "fair ens.-mean RMSE", None),
    ("fcrps", "fair CRPS", None),
    ("spskr", "spread/skill", 1.0),
]
VARIABLES = ["Z500", "T850", "U850", "V850", "T2m", "MSLP"]


def load(run):
    df = pd.read_csv(os.path.join(LOGS, run, "metrics.csv"))
    df = df.dropna(subset=[f"{METRICS[0][0]}_{VARIABLES[0]}_24h"])
    # A resumed job re-logs the steps since its last checkpoint; keep the newest.
    return df.drop_duplicates("step", keep="last").sort_values("step")


def parse_runs(specs):
    """RUN[=LABEL] -> {run: label}; "_" in a label is shown as a space."""
    pairs = [(s.split("=", 1) + [s.split("=", 1)[0]])[:2] for s in specs]
    return {
        run: label.replace("_", " ") if "=" in spec else label
        for (run, label), spec in zip(pairs, specs)
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("out")
    parser.add_argument(
        "--xmax",
        type=float,
        default=None,
        help="Limit the step axis, e.g. to compare early training.",
    )
    parser.add_argument(
        "--runs", nargs="+", default=None, help="Runs to plot as curves, RUN[=LABEL]."
    )
    parser.add_argument(
        "--refs", nargs="+", default=[], help="Runs to plot as horizontal lines, RUN[=LABEL]."
    )
    parser.add_argument(
        "--variables", nargs="+", default=VARIABLES, help="Variable columns to plot."
    )
    parser.add_argument(
        "--styles",
        nargs="+",
        default=None,
        help="Per --runs entry COLOR_INDEX:LINESTYLE, e.g. 0:- 0:-- 1:- 1:--.",
    )
    parser.add_argument("--title", default="Validation metrics at the target lead during training")
    args = parser.parse_args()

    # run -> (label, color, line style)
    if args.runs is None:
        styles = {
            run: (f"{lead}-day, {family}", LEAD_COLORS[lead], FAMILY_STYLES[family])
            for run, (lead, family) in RUNS.items()
        }
    else:
        specs = args.styles or [f"{i}:-" for i in range(len(args.runs))]
        styles = {
            run: (
                label,
                SERIES_COLORS[int(spec.split(":")[0]) % len(SERIES_COLORS)],
                spec.split(":", 1)[1],
            )
            for (run, label), spec in zip(parse_runs(args.runs).items(), specs)
        }
    refs = parse_runs(args.refs)
    ref_colors = {
        run: SERIES_COLORS[(len(styles) + i) % len(SERIES_COLORS)] for i, run in enumerate(refs)
    }

    exists = lambda run: os.path.exists(os.path.join(LOGS, run, "metrics.csv"))
    data = {run: load(run) for run in styles if exists(run)}
    ref_data = {run: load(run) for run in refs if exists(run)}
    for run in [*styles, *refs]:
        if not exists(run):
            print(f"No metrics.csv for {run}, skipping")

    fig, axes = plt.subplots(
        len(METRICS),
        len(args.variables),
        figsize=(3.6 * len(args.variables) + 1, 2.8 * len(METRICS)),
        squeeze=False,
    )
    for row, (metric, label, ref) in enumerate(METRICS):
        for col, var in enumerate(args.variables):
            ax = axes[row, col]
            column = f"{metric}_{var}_24h"
            for run, df in data.items():
                name, color, ls = styles[run]
                d = df if args.xmax is None else df[df.step <= args.xmax]
                ax.plot(
                    d.step / 1000,
                    d[column],
                    color=color,
                    ls=ls,
                    lw=1.8,
                    marker="o" if len(d) < 15 else None,
                    ms=3,
                    label=name,
                )
            for run, df in ref_data.items():
                ax.axhline(
                    df[column].tail(5).mean(),
                    color=ref_colors[run],
                    ls="--",
                    lw=1.5,
                    label=refs[run],
                )
            if ref is not None:
                ax.axhline(ref, color="#52514e", lw=0.8)
            ax.set_title(f"{var}: {label}", fontsize=10)
            if row == len(METRICS) - 1:
                ax.set_xlabel("training step (k)")
            ax.grid(color="#e5e4e0", lw=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

    handles, names = axes[0, 0].get_legend_handles_labels()
    ncol = min(len(names), max(2, len(args.variables)))
    fig.legend(handles, names, loc="lower center", ncol=ncol, frameon=False)
    legend_rows = -(-len(names) // ncol)
    steps = ", ".join(f"{styles[run][0]}: {df.step.max() / 1000:.1f}k" for run, df in data.items())
    width = int(fig.get_figwidth() * 11)  # ~characters per line at fontsize 10
    fig.suptitle(args.title + "\n" + textwrap.fill(f"({steps})", width), fontsize=10)
    # Reserve ~0.25 inch per legend row below the panels.
    fig.tight_layout(rect=(0, 0.02 + 0.25 * legend_rows / fig.get_figheight(), 1, 1))
    fig.savefig(args.out, dpi=110)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
