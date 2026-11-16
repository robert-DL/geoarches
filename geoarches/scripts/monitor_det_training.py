#!/usr/bin/env python3
"""
Periodically logs training and validation metrics of running deterministic runs,
next to a finished reference run (e.g. a 1 deg model) for a rough comparison.

Every --interval seconds it reads logs/experiments/<run>/metrics.csv and
  - appends one line per run (latest step, smoothed train loss, last val scores)
    to <out>/summary.log,
  - redraws <out>/metrics.png: train loss (rolling mean) and val loss in the top
    row, val RMSE per variable below; one color per seed, the reference dashed.
It exits once every run has its final checkpoint
(modelstore/<run>/checkpoints/checkpoint_global_step=<max_steps>.ckpt), its metrics
reach max_steps, or no SLURM job of the runs is left.

Note: losses and RMSEs at 2.8 deg vs 1 deg are only roughly comparable (the
coarser grid is smoother, which lowers RMSE, and losses use different
normalization statistics).

Usage:
    python monitor_det_training.py --runs archesW-s2s-2p8-doy-{0,1,2,3} \
        --ref archesW-s2s-2x2-cp-doy-2=1deg_seed2 --out evalstore/val_metrics/det_2p8
"""

import argparse
import datetime
import os
import subprocess
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO = os.environ.get("GEOARCHES", "/work/bk1450/b383170/repositories/geoarches/geoarches")
LOGS = os.path.join(REPO, "logs/experiments")
MODELS = os.path.join(REPO, "modelstore")
VARIABLES = ["Z500", "T850", "T2m", "U850", "MSLP", "Q700"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
REF_COLOR = "#52514e"


def load(run):
    path = os.path.join(LOGS, run, "metrics.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    train = (
        df.dropna(subset=["train_loss"]).drop_duplicates("step", keep="last").sort_values("step")
    )
    val = df.dropna(subset=["val_loss"]).drop_duplicates("step", keep="last").sort_values("step")
    return train, val


def finished(run, max_steps, train):
    ckpt = os.path.join(MODELS, run, "checkpoints", f"checkpoint_global_step={max_steps}.ckpt")
    return os.path.exists(ckpt) or (
        train is not None and len(train) and train.step.max() >= max_steps - 1
    )


def jobs_left(runs):
    try:
        out = subprocess.run(
            ["squeue", "-h", "-u", os.environ["USER"], "-o", "%j"],
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout.split()
    except Exception:
        return True  # don't stop on a transient squeue failure
    return any(name in runs for name in out)


def plot(data, ref, out_png, smooth):
    ncol = 1 + len(VARIABLES) // 2
    fig, axes = plt.subplots(2, ncol, figsize=(4.0 * ncol, 6.4), squeeze=False)
    panels = [
        ("train_loss", "train loss (rolling mean)", "train"),
        ("val_loss", "val loss", "val"),
    ]
    panels += [(f"val_rmse_{v}_24h", f"val RMSE {v}", "val") for v in VARIABLES]
    series = [(name, d, COLORS[i % len(COLORS)], "-") for i, (name, d) in enumerate(data.items())]
    if ref is not None:
        series.append((ref[0], ref[1], REF_COLOR, "--"))
    for ax, (col, title, kind) in zip(axes.T.ravel(), panels):
        for name, (train, val), color, ls in series:
            d = train if kind == "train" else val
            if col not in d or not len(d):
                continue
            y = d[col].rolling(smooth, min_periods=1).mean() if kind == "train" else d[col]
            ax.plot(d.step / 1000, y, color=color, ls=ls, lw=1.5, label=name)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("training step (k)")
        ax.grid(color="#e5e4e0", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0, 0].set_yscale("log")
    handles, names = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names), frameon=False)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    fig.suptitle(f"Deterministic training, updated {stamp}", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    tmp = out_png + ".tmp.png"
    fig.savefig(tmp, dpi=100)
    plt.close(fig)
    os.replace(tmp, out_png)


def parse_label(spec):
    run, _, label = spec.partition("=")
    return run, (label or run).replace("_", " ")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--ref", default=None, help="Reference run RUN[=LABEL], drawn dashed.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--interval", type=int, default=600, help="Seconds between updates.")
    parser.add_argument("--max-steps", type=int, default=300000)
    parser.add_argument(
        "--smooth", type=int, default=20, help="Rolling window (log points) for train loss."
    )
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "summary.log")
    png = os.path.join(args.out, "metrics.png")

    ref = None
    if args.ref:
        ref_run, ref_label = parse_label(args.ref)
        ref_data = load(ref_run)
        ref = (ref_label, ref_data) if ref_data else None

    while True:
        data = {run: load(run) for run in args.runs}
        data = {run: d for run, d in data.items() if d is not None}
        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        lines = []
        for run, (train, val) in data.items():
            step = int(train.step.max()) if len(train) else 0
            tl = train.train_loss.tail(args.smooth).mean() if len(train) else float("nan")
            vl = val.iloc[-1] if len(val) else None
            vals = (
                ""
                if vl is None
                else " ".join(
                    f"{v}={vl.get(f'val_rmse_{v}_24h', float('nan')):.4g}" for v in VARIABLES
                )
            )
            lines.append(
                f"{stamp} {run} step={step} train_loss={tl:.4f} "
                f"val_loss={'nan' if vl is None else f'{vl.val_loss:.4f}'} {vals}"
            )
        with open(log_path, "a") as f:
            f.write("\n".join(lines) + "\n")
        if data:
            try:
                plot(data, ref, png, args.smooth)
            except Exception as e:  # keep monitoring if one redraw fails
                with open(log_path, "a") as f:
                    f.write(f"{stamp} plot failed: {e}\n")

        done = all(finished(run, args.max_steps, data.get(run, (None,))[0]) for run in args.runs)
        if done or not jobs_left(args.runs):
            with open(log_path, "a") as f:
                f.write(
                    f"{stamp} stopping: {'all runs reached max_steps' if done else 'no jobs left'}\n"
                )
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
