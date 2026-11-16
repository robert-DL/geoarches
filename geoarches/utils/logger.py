"""
Custom GeoarchesLogger that circumvents problems with wandb and online logging
when online logging is not available
"""

import argparse
import csv
import logging
import os
import re
from dataclasses import dataclass

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.loggers.csv_logs import ExperimentWriter

############## PLOT SETTINGS ###################
mpl.rcParams["lines.linewidth"] = 1.5

base_colors = [
    [0, 0, 0],
    [0.902, 0.624, 0],
    [0.337, 0.706, 0.914],
    [0, 0.620, 0.451],
    [0.941, 0.894, 0.259],
    [0, 0.447, 0.698],
    [0.835, 0.369, 0],
    [0.8, 0.475, 0.655],
]


def lighten(color, factor=0.5):
    """Blends `color` toward white by `factor` (0 = unchanged, 1 = white)."""
    return [c + (1 - c) * factor for c in color]


# Base colors first, then a lighter tint of each, so cycling past the base palette
# (e.g. more than 8 lines/experiments) still gives visually distinct colors instead
# of repeating.
cycler = mpl.cycler(color=base_colors + [lighten(c) for c in base_colors])

mpl.rcParams["axes.prop_cycle"] = cycler

plt.rc("font", size=8)  # Controls default text sizes
plt.rc("axes", titlesize=10)  # Font size of the axes title
plt.rc("axes", labelsize=8)  # Font size of the x and y labels
plt.rc("xtick", labelsize=7)  # Font size of the tick labels
plt.rc("ytick", labelsize=7)  # Font size of the tick labels
plt.rc("legend", fontsize=8)  # Legend font size
plt.rc("figure", titlesize=12)  # Font size of the figure title

argparse.ArgumentParser()


############## Custom Logging ###################


class AppendExperimentWriter(ExperimentWriter):
    """ExperimentWriter that keeps metrics.csv across resumed training runs.

    Each resume constructs a fresh CSVLogger/ExperimentWriter, and the parent
    class's __init__ calls _check_log_dir_exists(), which deletes any existing
    metrics.csv so the run always starts from an empty file. Skip that so the
    file survives, and rely on ExperimentWriter.save() (unchanged), which
    already appends to metrics.csv when it exists and only rewrites the file
    when new metric columns show up (adding them to the header).
    """

    def __init__(self, log_dir: str) -> None:
        super().__init__(log_dir)
        # save() only rewrites the header to include columns not yet in
        # self.metrics_keys, which starts empty on this fresh instance. Seed
        # it with the existing file's header so columns logged before this
        # resume (e.g. val_* columns not re-logged until the next validation
        # epoch) aren't dropped when the header is next rewritten.
        if self._fs.isfile(self.metrics_file_path):
            with self._fs.open(self.metrics_file_path, "r", newline="") as file:
                reader = csv.DictReader(file)
                if reader.fieldnames:
                    self.metrics_keys = list(reader.fieldnames)

    def _check_log_dir_exists(self) -> None:
        pass


class AppendingCSVLogger(CSVLogger):
    @property
    def experiment(self) -> AppendExperimentWriter:
        if self._experiment is None:
            os.makedirs(self.log_dir, exist_ok=True)
            self._experiment = AppendExperimentWriter(self.log_dir)
        return self._experiment


############## SMOOTHING HELPER ###################
class RunningEMA:
    """
    Recursive Formulation of the Running EMA
    Y(i) = w * X(i) + (1-w) * Y(i-1)

    """

    def __init__(self, weight=0.8, window_size=10):
        self.weight = weight
        self._data = None
        self.window_size = window_size
        self.current_min = 0

    def _rema(self, i):
        if i == self.current_min:
            return self._data[i]
        else:
            self._data[i] = self.weight * self._data[i] + (1 - self.weight) * self._rema(i - 1)

            return self._data[i]

    def compute_rma(self, array):
        self._data = np.copy(array)
        for k in range(1, (len(self._data) - self.window_size) // self.window_size + 1):
            if k * self.window_size > len(self._data):
                i = len(self._data)
            else:
                i = k * self.window_size

            _ = self._rema(i)
            self.current_min = k * self.window_size

        return self._data


############## PLOT LOG DATA ###################
@dataclass(frozen=True)
class MetricSpec:
    """How to plot one logged metric family.

    The key under which a spec is registered in METRIC_SPECS is the column
    prefix in metrics.csv, i.e. columns look like `<key>`, `<key>_<VAR>_<lead>`
    or `<key>_<VAR>_<quantile>_<lead>` (brier scores).
    """

    label: str
    logy: bool = True
    reference: float | None = None  # dashed horizontal line, e.g. spskr = 1
    x: str = "step"
    smooth: bool = True  # EMA smoothing only makes sense for dense (train) curves
    ylim: tuple[float | None, float | None] | None = None  # bounds on the autoscaled range


METRIC_SPECS = {
    # Deterministic models (BaseLightningModule.mylog adds train_/val_ prefix)
    "train_loss": MetricSpec("Train loss"),
    "val_loss": MetricSpec("Validation loss", x="epoch", smooth=False),
    "train_rmse": MetricSpec("Train RMSE"),
    "val_rmse": MetricSpec("Validation RMSE", x="epoch", smooth=False),
    "train_mse": MetricSpec("Train MSE"),
    "val_mse": MetricSpec("Validation MSE", x="epoch", smooth=False),
    # Generative models: validation scores from EnsembleMetrics / BrierSkillScore,
    # logged via log_dict(metric.compute()) and therefore without a val_ prefix.
    "mse": MetricSpec("Ensemble-mean MSE", smooth=False),
    "frmse": MetricSpec("Ensemble-mean RMSE (fair)", smooth=False),
    "var": MetricSpec("Ensemble variance", smooth=False),
    "spskr": MetricSpec("Spread/skill ratio", logy=False, reference=1, smooth=False),
    "crps": MetricSpec("CRPS", smooth=False),
    "fcrps": MetricSpec("Fair CRPS", smooth=False),
    "energyscore": MetricSpec("Energy score", smooth=False),
    "fenergyscore": MetricSpec("Fair energy score", smooth=False),
    "brierscore": MetricSpec("Brier score", smooth=False),
    "fbrierscore": MetricSpec("Fair Brier score", smooth=False),
    "brierclimscore": MetricSpec("Climatological Brier score", smooth=False),
    "brierskillscore": MetricSpec(
        "Brier skill score", logy=False, reference=0, smooth=False, ylim=(-1, 1)
    ),
}

DETERMINISTIC_METRICS = ["train_rmse", "val_rmse"]
GENERATIVE_METRICS = ["train_loss", "frmse", "spskr", "crps", "energyscore", "brierskillscore"]

VAR_LABELS = {
    "Z500": "Geopotential 500 hPa",
    "T850": "Temperature 850 hPa",
    "Q700": "Specific humidity 700 hPa",
    "U850": "Zonal wind 850 hPa",
    "V850": "Meridional wind 850 hPa",
    "T2m": "2m temperature",
    "U10m": "10m zonal wind",
    "V10m": "10m meridional wind",
    "MSLP": "Mean sea level pressure",
    "SST": "Sea surface temperature",
    "TP": "Total precipitation",
    "OLR": "Outgoing longwave radiation",
}


def parse_metric_column(column, metric):
    """Splits `column` into (var, quantile) if it belongs to `metric`, else None.

    Anchored match, so e.g. `rmse` does not pick up `frmse_*` and `train_rmse`
    does not pick up `train_rmsebeforetimeavg_*`. Missing parts are None.
    """
    m = re.fullmatch(
        rf"{re.escape(metric)}(?:_(?P<var>[A-Za-z][A-Za-z0-9]*))?"
        r"(?:_(?P<quantile>[\d.]+%))?(?:_\d+h)?",
        column,
    )
    return None if m is None else (m["var"], m["quantile"])


def var_title(var):
    if var is None:
        return ""
    return f"{VAR_LABELS[var]} ({var})" if var in VAR_LABELS else var


class VisualizeLogs:
    """Plots metrics.csv curves of several experiments against each other.

    Metrics, variables and quantiles are selected by name, e.g.

        VisualizeLogs(exp_dir, ["run-a", "run-b"],
                      metrics=["crps", "spskr", "brierskillscore"],
                      variables=["Z500", "T2m"], quantiles=["99.0%", "1.0%"],
                      labels={"run-a": "Lead 3d", "run-b": "Lead 5d"})

    One figure per (metric, variable) is written to
    `<output_dir>/plots/<metric>/<var>.png`; quantile metrics (brier scores) get
    one panel per quantile in the same figure. Unknown metric names can be added
    via `metric_specs={"name": MetricSpec(...)}`.
    """

    def __init__(
        self,
        exp_dir,
        modelnames,
        metrics: list[str] | None = None,
        variables: list[str] | None = None,
        quantiles: list[str] | None = None,
        labels: list[str] | dict[str, str] | None = None,
        metric_specs: dict[str, MetricSpec] | None = None,
        output_dir=None,
        apply_smoothing=False,
        ema_weight=0.8,
        ema_window=10,
    ):
        super().__init__()

        paths = [exp_dir + f"/{name}" for name in modelnames]
        if output_dir is None:
            self.output_dir = paths[0]
        else:
            self.output_dir = output_dir

        self.data = [self.average_non_unqiue_steps(pd.read_csv(f"{p}/metrics.csv")) for p in paths]

        self.hyparams = []
        for p in paths:
            with open(os.path.join(p, "hparams.yaml")) as stream:
                self.hyparams.append(yaml.safe_load(stream) or {})
        self.labels = self._resolve_labels(modelnames, labels)

        self.metric_specs = {**METRIC_SPECS, **(metric_specs or {})}
        if metrics is None:
            # Generative runs log ensemble scores (crps, ...) but no val_rmse.
            is_generative = any(
                parse_metric_column(c, "crps") for df in self.data for c in df.columns
            )
            metrics = GENERATIVE_METRICS if is_generative else DETERMINISTIC_METRICS
        unknown = [m for m in metrics if m not in self.metric_specs]
        if unknown:
            raise ValueError(f"Unknown metrics {unknown}. Available: {sorted(self.metric_specs)}")
        self.metrics = list(metrics)
        self.variables = variables
        self.quantiles = quantiles

        # Smoothing params
        self.ema_weight = ema_weight
        self.apply_smoothing = apply_smoothing
        self.ema_window = ema_window

    def _resolve_labels(self, modelnames, labels):
        """Legend labels: explicit list/dict > hparams `name` > directory name."""
        if isinstance(labels, (list, tuple)):
            assert len(labels) == len(modelnames), "need one label per model"
            return list(labels)
        labels = labels or {}
        return [
            labels.get(name, cfg.get("name", name)) for name, cfg in zip(modelnames, self.hyparams)
        ]

    def average_non_unqiue_steps(self, df):
        """
        The current logger appends steps that are already in the data
        when the run is resumed from an earlier checkpoint. We can account
        for that by simply averaging the values out
        """

        return df.groupby("step", as_index=False).mean()

    def var_lineplot(self, ax, clmn, spec):
        for i, (df, lbl) in enumerate(zip(self.data, self.labels)):
            if clmn not in df.columns:
                logging.info(f"{clmn} not available for {lbl}, skipping")
                continue

            # Metrics are logged on different rows (e.g. val metrics are only
            # populated on the row logged at the end of the epoch), so most
            # rows have NaN for this column. Drop them, otherwise no two
            # logged points are adjacent and matplotlib draws no line.
            df = df.dropna(subset=[clmn])
            y = self._smooth_data(df[clmn].to_numpy()) if spec.smooth else df[clmn]
            # Fixed color per experiment so it is the same in every panel/figure.
            ax.plot(df[spec.x], y, label=lbl, color=f"C{i}")

        if spec.logy:
            ax.set_yscale("log")
        if spec.reference is not None:
            ax.axhline(spec.reference, color="grey", linestyle="--", linewidth=1)
        if spec.ylim is not None:
            # Clamp the autoscaled range rather than fixing it, so the limits
            # only kick in when outliers would otherwise squash the curves.
            lo, hi = ax.get_ylim()
            bottom, top = spec.ylim
            ax.set_ylim(
                lo if bottom is None else max(lo, bottom),
                hi if top is None else min(hi, top),
            )
        ax.grid(True, which="both", alpha=0.3)
        ax.set_xlabel(spec.x.capitalize())
        return ax

    def _smooth_data(self, x):
        if self.apply_smoothing:
            return RunningEMA(self.ema_weight, self.ema_window).compute_rma(x)
        else:
            return x

    def _collect_columns(self, metric):
        """Maps var -> {quantile: column} over the columns of all experiments."""
        columns = {}
        all_columns = dict.fromkeys(c for df in self.data for c in df.columns)
        for column in all_columns:
            parsed = parse_metric_column(column, metric)
            if parsed is None:
                continue
            var, quantile = parsed
            if self.variables is not None and var is not None and var not in self.variables:
                continue
            if (
                self.quantiles is not None
                and quantile is not None
                and quantile not in self.quantiles
            ):
                continue
            columns.setdefault(var, {})[quantile] = column

        # Low quantiles first, then high: reads left-to-right as 0.01% ... 99.99%.
        return {
            var: dict(sorted(qs.items(), key=lambda kv: float(kv[0][:-1]) if kv[0] else 0))
            for var, qs in columns.items()
        }

    def lineplot(self, metric):
        spec = self.metric_specs[metric]
        columns = self._collect_columns(metric)
        if not columns:
            logging.warning(f"No columns found for metric {metric}, skipping")
            return

        for var, by_quantile in columns.items():
            n = len(by_quantile)
            ncols = min(n, 3)
            nrows = -(-n // ncols)
            fig, axes = plt.subplots(
                nrows,
                ncols,
                dpi=300,
                figsize=(4 * ncols + 2, 3 * nrows + 1),
                squeeze=False,
                sharex=True,
            )
            for ax, (quantile, column) in zip(axes.flat, by_quantile.items()):
                self.var_lineplot(ax, column, spec)
                if quantile is not None:
                    ax.set_title(f"Quantile {quantile}")
            for ax in axes.flat[n:]:
                ax.set_visible(False)
            for ax in axes[:, 0]:
                ax.set_ylabel(spec.label)

            fig.suptitle(f"{spec.label}: {var_title(var)}" if var else spec.label)
            # One shared legend (outside the panels) instead of one per panel.
            handles, lbls = axes.flat[0].get_legend_handles_labels()
            fig.legend(handles, lbls, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
            fig.tight_layout()

            pdir = f"{self.output_dir}/plots/{metric}"
            os.makedirs(pdir, exist_ok=True)
            fig.savefig(f"{pdir}/{var or metric}.png", dpi=300, bbox_inches="tight")
            plt.close(fig)

    def plot_metrics(self):
        for metric in self.metrics:
            self.lineplot(metric)


if __name__ == "__main__":
    exp_dir = "/work/bk1450/b383170/repositories/geoarches/geoarches/logs/experiments"
    vlogs = VisualizeLogs(
        exp_dir=exp_dir,
        modelnames=[
            "awgen-s2s-2x2-doy-depth2-lead3d",
            "awgen-s2s-2x2-doy-depth2-lead5d",
            "awgen-s2s-2x2-doy-depth2-lead7d",
        ],
        labels=["Lead 3d", "Lead 5d", "Lead 7d"],
        metrics=["train_loss", "crps", "spskr", "frmse", "brierskillscore"],
        quantiles=["0.1%", "1.0%", "99.0%", "99.9%"],
        apply_smoothing=True,
        ema_weight=0.7,
    )

    vlogs.plot_metrics()
