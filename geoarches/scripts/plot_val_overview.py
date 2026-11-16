#!/usr/bin/env python3
"""
Overview of the validation metrics (logs/experiments/<run>/metrics.csv) of the
generative run families, one column per target lead and one row per metric of
the variables every family corrects (Z500, T850). Color = run family, the same
in every panel. Each curve is a running mean over 3 validation points, the raw
points are drawn faintly behind it.

Usage:
    python plot_val_overview.py <out.png> [--xmax STEPS]
"""

import argparse
import os

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOGS = os.path.join(
    os.environ.get("GEOARCHES", "/work/bk1450/b383170/repositories/geoarches/geoarches"),
    "logs/experiments",
)
LEADS = [1, 3, 5]
# family label -> (run name pattern with {n} = lead days, color)
FAMILIES = {
    "all variables, std scaler, depth 1 (new)": ("awgen-s2s-2x2-doy-stdnorm-lead{n}d", "#2a78d6"),
    "all variables, diff_std, depth 2": ("awgen-s2s-2x2-doy-depth2-lead{n}d", "#eb6834"),
    "all but SST, diff_std, depth 1": ("awgen-s2s-2x2-doy-wo-sst-lead{n}d", "#1baf7a"),
    "Z500+T850 only, diff_std, depth 1": ("awgen-s2s-2x2-doy-z500t850-lead{n}d", "#eda100"),
}
# (column, label, reference line)
ROWS = [
    ("spskr_Z500_24h", "Z500 spread/skill", 1.0),
    ("spskr_T850_24h", "T850 spread/skill", 1.0),
    ("fcrps_Z500_24h", "Z500 fair CRPS", None),
    ("fcrps_T850_24h", "T850 fair CRPS", None),
]


def load(run):
    path = os.path.join(LOGS, run, "metrics.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path).dropna(subset=[ROWS[0][0]])
    # A resumed job re-logs the steps since its last checkpoint; keep the newest.
    return df.drop_duplicates("step", keep="last").sort_values("step")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("out")
    parser.add_argument("--xmax", type=float, default=100000)
    args = parser.parse_args()

    fig, axes = plt.subplots(
        len(ROWS),
        len(LEADS),
        figsize=(4.3 * len(LEADS), 2.6 * len(ROWS)),
        sharex=True,
        squeeze=False,
    )
    for col, lead in enumerate(LEADS):
        for family, (pattern, color) in FAMILIES.items():
            df = load(pattern.format(n=lead))
            if df is None:
                continue
            df = df[df.step <= args.xmax]
            for row, (metric, _, _) in enumerate(ROWS):
                ax = axes[row, col]
                x = df.step / 1000
                ax.plot(x, df[metric], color=color, lw=0.8, alpha=0.3)
                ax.plot(
                    x,
                    df[metric].rolling(3, center=True, min_periods=1).mean(),
                    color=color,
                    lw=2,
                    label=family if (row, col) == (0, 0) else None,
                )
        for row, (metric, label, ref) in enumerate(ROWS):
            ax = axes[row, col]
            if ref is not None:
                ax.axhline(ref, color="#52514e", lw=0.8)
            if row == 0:
                ax.set_title(f"{lead}-day lead", fontsize=11)
            if col == 0:
                ax.set_ylabel(label)
            if row == len(ROWS) - 1:
                ax.set_xlabel("training step (k)")
            ax.grid(color="#e5e4e0", lw=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        # The 1-day column has no two-variable or depth-2 run.
    # Same CRPS scale within a lead is natural, but leads differ by a lot: keep per-panel y.
    handles, names = [], []
    for family, (_, color) in FAMILIES.items():
        handles.append(plt.Line2D([], [], color=color, lw=2))
        names.append(family)
    fig.legend(handles, names, loc="lower center", ncol=2, frameon=False)
    fig.suptitle(
        "Validation (2014) by lead: running mean over 3 validation points, raw points faint",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.02 + 0.25 * 2 / fig.get_figheight(), 1, 1))
    fig.savefig(args.out, dpi=110)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
