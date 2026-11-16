#!/usr/bin/env python3
"""
Periodically logs training and validation metrics of running generative
(ArchesWeatherGen) runs, next to finished reference runs (e.g. the 1 deg gen
models at the same target lead) for a rough comparison. Gen counterpart of
monitor_det_training.py, whose stop logic it reuses.

Every --interval seconds it reads logs/experiments/<run>/metrics.csv and
  - appends one line per run (latest step, smoothed train loss, last val
    fCRPS and spread/skill for Z500/T850) to <out>/summary.log,
  - redraws <out>/metrics.png: train loss (rolling mean) in the first column,
    then one column per variable with fair CRPS, fair ensemble-mean RMSE and
    spread/skill (rows) against training step. Run i and --refs i share a
    color; refs are dashed.
It exits once every run has its final checkpoint, its metrics reach max_steps,
or no SLURM job named like the runs is left.

Notes:
  - The metric columns are named <metric>_<VAR>_24h; "24h" is the dataset's
    lead_time_hours, the score is for the run's target lead (target_lead_hours).
  - TP/OLR are drawn without refs: runs before the 2026-11-11 fix scored them in
    log space (denormalize without invert_log_transform), so they are not
    comparable.
  - Scores at 2.8 deg vs 1 deg are only roughly comparable (coarser grid is smoother).

Usage:
    python monitor_gen_training.py --runs awgen-s2s-2p8-doy-lead1d=2.8deg_1d \
        awgen-s2s-2p8-doy-lead3d=2.8deg_3d \
        --refs awgen-s2s-2x2-doy-wo-sst-lead1d=1deg_1d awgen-s2s-2x2-doy-zsnorm-lead3d=1deg_3d \
        --out evalstore/val_metrics/gen_2p8 --max-steps 200000
"""

import argparse
import datetime
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from monitor_det_training import LOGS, finished, jobs_left, parse_label  # noqa: E402

VARIABLES = ["Z500", "T850", "T2m", "MSLP", "TP", "OLR"]
LOG_VARIABLES = {"TP", "OLR"}  # no refs, see module docstring
METRICS = [
    ("fcrps", "fair CRPS", None),
    ("frmse", "fair ens.-mean RMSE", None),
    ("spskr", "spread/skill", 1.0),
]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]


def load(run):
    path = os.path.join(LOGS, run, "metrics.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    # A resumed job re-logs the steps since its last checkpoint; keep the newest.
    train = (
        df.dropna(subset=["train_loss"]).drop_duplicates("step", keep="last").sort_values("step")
    )
    col = "fcrps_Z500_24h"
    val = (
        df.dropna(subset=[col]).drop_duplicates("step", keep="last").sort_values("step")
        if col in df
        else df.iloc[0:0]
    )
    return train, val


def plot(series, out_png, smooth):
    ncol = 1 + len(VARIABLES)
    fig, axes = plt.subplots(
        len(METRICS), ncol, figsize=(3.2 * ncol, 2.9 * len(METRICS)), squeeze=False
    )
    for name, (train, _), color, ls, is_ref in series:
        if len(train):
            axes[0, 0].plot(
                train.step / 1000,
                train.train_loss.rolling(smooth, min_periods=1).mean(),
                color=color,
                ls=ls,
                lw=1.4,
                label=name,
            )
    axes[0, 0].set_title("train loss (rolling mean)", fontsize=10)
    axes[0, 0].set_yscale("log")
    for r in range(1, len(METRICS)):
        axes[r, 0].axis("off")

    for c, var in enumerate(VARIABLES, start=1):
        for r, (prefix, label, ref_line) in enumerate(METRICS):
            ax = axes[r, c]
            col = f"{prefix}_{var}_24h"
            for name, (_, val), color, ls, is_ref in series:
                if (is_ref and var in LOG_VARIABLES) or col not in val or not len(val):
                    continue
                ax.plot(
                    val.step / 1000,
                    val[col],
                    color=color,
                    ls=ls,
                    lw=1.4,
                    marker=".",
                    ms=3,
                    label=name,
                )
            if ref_line is not None:
                ax.axhline(ref_line, color="#888784", lw=0.8, ls=":")
            ax.set_title(f"{label} {var}", fontsize=10)
    for ax in axes.ravel():
        if ax.axison:
            ax.set_xlabel("training step (k)", fontsize=8)
            ax.grid(color="#e5e4e0", lw=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names), frameon=False)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    fig.suptitle(
        f"Generative training (val, target lead), updated {stamp}. Refs dashed, none for TP/OLR",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    tmp = out_png + ".tmp.png"
    fig.savefig(tmp, dpi=90)
    plt.close(fig)
    os.replace(tmp, out_png)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", nargs="+", required=True, help="RUN[=LABEL] ...")
    parser.add_argument(
        "--refs", nargs="*", default=[], help="RUN[=LABEL] ..., ref i drawn in run i's color."
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--interval", type=int, default=600, help="Seconds between updates.")
    parser.add_argument("--max-steps", type=int, default=200000)
    parser.add_argument(
        "--smooth", type=int, default=20, help="Rolling window (log points) for train loss."
    )
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "summary.log")
    png = os.path.join(args.out, "metrics.png")

    runs = [parse_label(s) for s in args.runs]
    refs = []
    for i, spec in enumerate(args.refs):
        run, label = parse_label(spec)
        d = load(run)
        if d is not None:
            refs.append((label, d, COLORS[i % len(COLORS)], "--", True))

    while True:
        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        series, lines, trains = [], [], {}
        for i, (run, label) in enumerate(runs):
            d = load(run)
            if d is None:
                lines.append(f"{stamp} {run} not started")
                continue
            train, val = d
            trains[run] = train
            series.append((label, d, COLORS[i % len(COLORS)], "-", False))
            step = int(train.step.max()) if len(train) else 0
            tl = train.train_loss.tail(args.smooth).mean() if len(train) else float("nan")
            v = val.iloc[-1] if len(val) else None
            scores = (
                ""
                if v is None
                else f" val@{int(v.step)} "
                + " ".join(
                    f"{m}_{x}={v.get(f'{m}_{x}_24h', float('nan')):.4g}"
                    for x in ("Z500", "T850")
                    for m in ("fcrps", "spskr")
                )
            )
            lines.append(f"{stamp} {run} step={step} train_loss={tl:.4f}{scores}")
        with open(log_path, "a") as f:
            f.write("\n".join(lines) + "\n")
        if series:
            try:
                plot(series + refs, png, args.smooth)
            except Exception as e:  # keep monitoring if one redraw fails
                with open(log_path, "a") as f:
                    f.write(f"{stamp} plot failed: {e}\n")

        run_names = [r for r, _ in runs]
        done = all(finished(r, args.max_steps, trains.get(r)) for r in run_names)
        if done or not jobs_left(run_names):
            with open(log_path, "a") as f:
                f.write(
                    f"{stamp} stopping: {'all runs reached max_steps' if done else 'no jobs left'}\n"
                )
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
