#!/usr/bin/env python3
"""
Compares the 7-day rollout scores of several models across eval_rollouts.py families
(evalstore/rollout_eval_2019/<family>/rollout_scores.csv), e.g. the fine-tuned 1 deg models
with lead 1, 3 and 5 days.

Columns per field: RMSE of the ensemble mean (with the det rollout), fair CRPS,
spread/skill, and CRPS relative to the reference model (first entry) in percent.
Note that a lead-n model has no correction before day n: its members are identical det
states there (spread 0, CRPS = MAE).

Output: <out>/rollout_scores.png and rollout_scores_table.csv (days 1, 3, 5, 7).

Usage:
    python scripts/compare_rollout_families.py --out evalstore/rollout_eval_2019/compare_1deg_ft \
        --models "1d ft=1deg:ft1418" "3d ft=1deg-lead3d:ft1418" "5d ft=1deg-lead5d:ft1418" \
                 "5d ft from 40k=1deg-lead5d-40k:ft1418" --det 1deg
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.join(
    os.environ.get("GEOARCHES", "/work/bk1450/b383170/repositories/geoarches/geoarches"),
    "evalstore/rollout_eval_2019",
)
FIELDS = ["Z500", "T850", "U850", "Q700", "T2m", "MSLP", "SST", "TP"]
UNITS = {
    "Z500": "gpm",
    "T850": "K",
    "U850": "m/s",
    "Q700": "g/kg",
    "T2m": "K",
    "MSLP": "hPa",
    "SST": "K",
    "TP": "mm/d",
}
COLORS = ["#c0392b", "#e0a020", "#2a6fb0", "#2a6fb0", "#5b8c3a", "#7d4ea8"]
STYLES = ["-", "-", "-", "--", "-", "-"]


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--models", nargs="+", required=True, help='"label=family:run" (first = reference)'
    )
    p.add_argument("--det", help="family whose det rows are drawn as the baseline")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    frames = []
    for spec in args.models:
        label, rest = spec.split("=", 1)
        fam, run = rest.split(":")
        d = pd.read_csv(os.path.join(ROOT, fam, "rollout_scores.csv"))
        d = d[d.run == run].copy()
        d["model"] = label
        frames.append(d)
    df = pd.concat(frames)
    labels = [s.split("=", 1)[0] for s in args.models]
    det = None
    if args.det:
        det = pd.read_csv(os.path.join(ROOT, args.det, "rollout_scores.csv"))
        det = det[det.run == "det"]
    ref = df[df.model == labels[0]].set_index(["field", "lead"]).crps

    cols = [
        ("rmse_ensmean", "RMSE ens. mean"),
        ("crps", "fair CRPS"),
        ("spread_skill", "spread / skill"),
        ("crps_rel", f"CRPS vs {labels[0]} [%]"),
    ]
    fig, axes = plt.subplots(
        len(FIELDS),
        len(cols),
        figsize=(3.9 * len(cols), 2.1 * len(FIELDS)),
        sharex=True,
        squeeze=False,
    )
    for i, f in enumerate(FIELDS):
        for j, (col, title) in enumerate(cols):
            ax = axes[i, j]
            if col == "rmse_ensmean" and det is not None:
                dd = det[det.field == f].sort_values("lead")
                ax.plot(
                    dd.lead,
                    dd.rmse_ensmean,
                    color="#7a7a78",
                    ls="--",
                    marker="o",
                    ms=2.5,
                    lw=1.2,
                    label="det",
                )
            for k, lab in enumerate(labels):
                d = df[(df.model == lab) & (df.field == f)].sort_values("lead")
                if d.empty:
                    continue
                y = (
                    d[col]
                    if col != "crps_rel"
                    else 100 * (d.crps.values / ref.loc[f].reindex(d.lead).values - 1)
                )
                ax.plot(
                    d.lead, y, color=COLORS[k], ls=STYLES[k], marker="o", ms=2.5, lw=1.4, label=lab
                )
            if col == "spread_skill":
                ax.axhline(1, color="#888", lw=0.6)
            if col == "crps_rel":
                ax.axhline(0, color="#888", lw=0.6)
            ax.set_title(
                f"{f}: {title}" + (f" [{UNITS[f]}]" if col in ("rmse_ensmean", "crps") else ""),
                fontsize=8,
            )
            ax.grid(color="#e5e4e0", lw=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("lead (days)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.suptitle(
        "7-day rollouts, 2019, 24 inits x 8 members (pole rows excluded). "
        "Lead-n models are uncorrected det states before day n.",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.025, 1, 0.98))
    fig.savefig(os.path.join(args.out, "rollout_scores.png"), dpi=115)
    plt.close(fig)

    t = df[df.lead.isin([1, 3, 5, 7])].pivot_table(
        index=["field", "lead"], columns="model", values=["rmse_ensmean", "crps", "spread_skill"]
    )
    t = t.reindex(columns=labels, level="model")
    if det is not None:
        t[("rmse_ensmean", "det")] = det.set_index(["field", "lead"]).rmse_ensmean
    t.to_csv(os.path.join(args.out, "rollout_scores_table.csv"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
