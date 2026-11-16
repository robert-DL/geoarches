import re
from pathlib import Path
from typing import Dict, List

import torch
import xarray as xr
from tensordict.tensordict import TensorDict

from geoarches.dataloaders.era5_constants import (
    arches_default_level_variables,
    arches_default_pressure_levels,
    arches_default_surface_variables,
)
from geoarches.metrics.metric_base import compute_lat_weights, compute_lat_weights_weatherbench

# Stats path
# geoarches_stats_path = importlib.resources.files(geoarches_stats)

# Default loss weights used for ArchesWeather
default_var_weights = {
    "surface": [0.1, 0.1, 1.0, 0.1],
    "level": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
}


class NormalizationStatistics:
    def __init__(
        self,
        norm_file: str = "pangu_norm_stats.nc",
        variables: Dict[str, List[str]] = None,
        levels: List[int] | None = arches_default_pressure_levels,
        residual_stats_path: str | None = None,
    ):
        """
        Initializes the normalization module with the specified normalization scheme, variables,
        pressure levels, and loss weights per variable.

        The module supports two normalization schemes: 'graphcast' and 'pangu'.
        Pangu normalization is the scheme used for the models presented in the papers.
        Graphcast normalization scheme allows the use of more variables and pressure levels,
        but it is not the default scheme used in the ArchesWeather models.

        The normalization module will load the mean and standard deviation statistics
        for the specified variables and pressure levels from the precomputed stats files.
        Further, the modules computes the loss coefficients based on the provided variables,
        pressure levels, and loss weights per variable.

        Parameters
        ----------
        norm_file : str
            The path to the normalization statistics file. Can either be a relative path with respect to
            geoarches/stats, or an absolute path.
        variables : dict, optional
            A dictionary containing the variables to be normalized. The keys should be 'surface' and 'level',
            and the values should be lists of variable names. If None, the default surface and level variables
            of archesweather will be used.
        levels : list, optional
            A list of pressure levels to be used for normalization. If None, assumes stats are not by levels.
        residual_stats_path : str, optional
            The path to the statistics file containing the standard deviation of the difference between predicted
            successive states. If None, the normalization of training data (e.g. ERA5) file will be used.
            May contain a "{step}" field (e.g. ".../awm_step{step:02d}_residual_stats.nc") to hold the
            stats of several prediction steps; methods that read it then need `step`.
        """
        if variables is None:
            variables = {
                "surface": arches_default_surface_variables,
                "level": arches_default_level_variables,
            }
        print("##### VARIABLES: ", variables, " #####")
        print("##### LEVELS: ", levels, " #####")

        self.norm_file_path = norm_file
        if not Path(norm_file).is_absolute():
            self.norm_file_path = norm_file
        if not Path(self.norm_file_path).exists():
            raise ValueError(f"Normalization file {self.norm_file_path} does not exist.")

        self.residual_stats_path = residual_stats_path
        if self.residual_stats_path is not None and not self.has_residual_stats_template:
            if not Path(self.residual_stats_path).exists():
                raise ValueError(f"Residual stats file {self.residual_stats_path} does not exist.")

        # If passed through hydra, need to convert from OmegaConf objects to lists.
        self.variables = {k: list(vars) for k, vars in variables.items()}
        self.levels = list(levels) if levels else None

        self.mean = None
        self.residual_mean = None
        self.std = None
        self.diff_std = None
        self.loss_coeffs = None
        self.state_scaler = None

    @property
    def has_residual_stats_template(self) -> bool:
        return self.residual_stats_path is not None and "{step" in self.residual_stats_path

    def residual_stats_file(self, step: int | None = None) -> str:
        """Residual stats file of prediction step `step` (lead / lead_time_hours).

        With a "{step}" template, step is required. With a plain path, step is only
        checked against a "stepNN" in the file name, so that e.g. step05 targets are
        never scaled with step01 stats.
        """
        if self.residual_stats_path is None:
            raise ValueError("No residual_stats_path configured.")
        if self.has_residual_stats_template:
            if step is None:
                raise ValueError(
                    f"residual_stats_path {self.residual_stats_path} is a template: pass step."
                )
            path = self.residual_stats_path.format(step=step)
            if not Path(path).exists():
                raise ValueError(f"Residual stats file {path} (step {step}) does not exist.")
            return path
        if step is not None:
            match = re.search(r"step(\d+)", Path(self.residual_stats_path).name)
            if match is None or int(match.group(1)) != step:
                raise ValueError(
                    f"Asked for step {step} residual stats, but {self.residual_stats_path} is not a "
                    "stepNN file of that step. Use a '{step:02d}' template for per-variable leads."
                )
        return self.residual_stats_path

    def compute_vertical_coeffs(self):
        pressure_levels = torch.tensor(self.levels).float()
        vertical_coeffs = (pressure_levels / pressure_levels.mean()).reshape(-1, 1, 1)

        return vertical_coeffs

    def load_normalization_stats(self):
        """
        Loads the mean and standard deviation statistics for the specified variables and pressure levels
        from the precomputed stats file.
        """
        mean, std = {}, {}
        with xr.open_dataset(self.norm_file_path) as stats_ds:
            for var_type, var_names in self.variables.items():
                # Select by levels if level dimension is present.
                indexers = {}
                has_lev = True if "level" in stats_ds[var_names].dims else False
                if has_lev:
                    if self.levels is None:
                        raise ValueError(
                            "Found level dimension in dataset, but levels are not provided."
                        )
                    indexers = {"level": self.levels}
                mean[var_type] = torch.from_numpy(
                    stats_ds[var_names].sel(statistic="mean", **indexers).to_array().to_numpy()
                )[..., None, None].float()
                std[var_type] = torch.from_numpy(
                    stats_ds[var_names].sel(statistic="std", **indexers).to_array().to_numpy()
                )[..., None, None].float()
                # Add level dimension if not present.
                if not has_lev:
                    mean[var_type] = mean[var_type][..., None]
                    std[var_type] = std[var_type][..., None]

        self.mean = TensorDict(mean)
        self.std = TensorDict(std)

        return self.mean, self.std

    def load_residual_wms(self, statistic="wms", step: int | None = None):
        with xr.open_dataset(self.residual_stats_file(step)) as stats_ds:
            surface_wms = torch.from_numpy(
                stats_ds[self.variables["surface"]].sel(statistic=statistic).to_array().to_numpy()
            )[..., None, None, None].float()
            level_wms = torch.from_numpy(
                stats_ds[self.variables["level"]]
                .sel(statistic=statistic)
                .sel(level=self.levels)
                .to_array()
                .to_numpy()
            )[..., None, None].float()

        return surface_wms, level_wms

    def load_timedelta_stats(self, statistic="diff_std", step: int | None = None):
        """
        Loads the standard deviation of the difference between successive states.
        Depending on self.residual_stats_path, it loads either the delta stats of the model predictions
        or the delta stats of the training data (e.g., ERA5).

        statistic: "diff_std" (default) or, for residual stats, "std", the standard
            deviation of the residual (pred - era5) itself.
        step: prediction step of the residual stats, see residual_stats_file().
        """

        # Default to norm file if no delta path provided
        path = self.residual_stats_file(step) if self.residual_stats_path else self.norm_file_path

        with xr.open_dataset(path) as stats_ds:
            surface_stds = torch.from_numpy(
                stats_ds[self.variables["surface"]].sel(statistic=statistic).to_array().to_numpy()
            )[..., None, None, None].float()
            level_stds = torch.from_numpy(
                stats_ds[self.variables["level"]]
                .sel(statistic=statistic)
                .sel(level=self.levels)
                .to_array()
                .to_numpy()
            )[..., None, None].float()

            return surface_stds, level_stds

    def compute_zero_skill_scaler(self, state_scaler, loss_weight_per_variable, wms=None):
        """wms: optional (surface, level) residual wms, e.g. gathered per variable from
        the stats of different steps. Defaults to load_residual_wms()."""
        # Physical units
        wms_s, wms_l = self.load_residual_wms() if wms is None else wms

        # Get stats to normalize wms
        _, data_std = (
            (self.mean, self.std) if self.std is not None else self.load_normalization_stats()
        )

        # Normalize wms
        e_s = wms_s * (state_scaler["surface"] / data_std["surface"]) ** 2
        e_l = wms_l * (state_scaler["level"] / data_std["level"]) ** 2

        e_l = (e_l * self.compute_vertical_coeffs()).mean(dim=1, keepdim=True)

        w_s = torch.tensor(loss_weight_per_variable["surface"]).reshape(-1, 1, 1, 1)
        w_l = torch.tensor(loss_weight_per_variable["level"]).reshape(-1, 1, 1, 1)
        C = ((w_s * e_s).sum() + (w_l * e_l).sum()) / (w_s.sum() + w_l.sum())

        return TensorDict(surface=C / e_s, level=C / e_l)

    def compute_state_scaler(
        self,
        state_normalization="delta",
        downweight_vertical_velocity=False,
        residual_statistic="diff_std",
        step: int | None = None,
    ):
        """
        Computes the delta scalers for normalizing the model predictions based on the specified
        state normalization scheme.
        Parameters
        ----------
        state_normalization : str
            The state normalization scheme to be used. Can be either 'delta' or 'pred'.
            'delta' normalization uses the standard deviation of the difference between successive states.
            'pred' normalization uses the standard deviation of deltas of the model predictions.
        downweight_vertical_velocity : bool
            Whether to downweight the vertical velocity variable in the level variables.
            This is useful when the vertical velocity is not as important as other variables.
        residual_statistic : str
            For 'pred' normalization, which residual statistic to scale by: 'diff_std' (the
            std of the residual's day-to-day change, the historical default) or 'std' (the
            std of the residual itself, which gives the learned residual unit variance).
            'delta' normalization learns next_state - state, for which 'diff_std' is right.
        step : int, optional
            Prediction step whose residual stats to use (needed if residual_stats_path is a
            "{step}" template), see residual_stats_file().
        normalize_zero_skill: bool
            Used for the training of ArchesWeatherGen
            For false (default) nothing changes compared to ArchesWeatherGen default config.
            If true, the squared mean of the target residual is used, counterbalancing
            the fact that due to latitude weighting, variables with higher error
            over the tropics (precipitation, humidity) are getting more signal
            than variables where the higher error lies in the extratropical
            regions (e.g. z500 with higher error over the midlatitudes but lower
            weight due to the latitude-weighting)
        Returns
        -------
        delta_scaler : TensorDict
            A TensorDict containing the delta scalers for surface and level variables.
        """

        # Handle assertions for state normalization
        if state_normalization == "pred":
            assert self.residual_stats_path is not None, (
                "residual_stats_path must be provided for 'pred' normalization."
            )
        elif state_normalization == "delta":
            assert self.residual_stats_path is None, (
                "residual_stats_path must be None for 'delta' normalization."
            )
        else:
            raise ValueError(
                f"Invalid state_normalization: {state_normalization}. Must be 'delta' or 'pred'."
            )

        if residual_statistic not in ("diff_std", "std"):
            raise ValueError(f"Invalid residual_statistic: {residual_statistic}.")
        if state_normalization == "delta" and residual_statistic != "diff_std":
            raise ValueError(
                "'delta' normalization learns state deltas and needs residual_statistic='diff_std'."
            )

        # Load delta stats
        delta_surface_stds, delta_level_stds = self.load_timedelta_stats(residual_statistic, step)

        # Get standard deviation for as we scale with state data std
        if self.std is not None:
            data_std = self.std
        else:
            _, data_std = self.load_normalization_stats()
            self.std = data_std

        # Check shapes
        if data_std["surface"].shape[0] != delta_surface_stds.shape[0]:
            raise ValueError(
                f"Surface stds shape mismatch: {data_std['surface'].shape} vs {delta_surface_stds.shape}"
            )
        if data_std["level"].shape[0] != delta_level_stds.shape[0]:
            raise ValueError(
                f"Level stds shape mismatch: {data_std['level'].shape} vs {delta_level_stds.shape}"
            )

        # Compute delta scalers
        state_scaler = TensorDict(
            surface=data_std["surface"] / delta_surface_stds,
            level=data_std["level"] / delta_level_stds,
        )

        # Downweight vertical velocity if specified
        if downweight_vertical_velocity:
            # Downweight vertical velocity (assumed to be the last level variable)
            vv_index = self.variables["level"].index("vertical_velocity")
            state_scaler["level"][vv_index] /= 3.0  # Downweight by a factor of 3

        self.state_scaler = state_scaler

        return state_scaler

    def compute_loss_coeffs(
        self,
        loss_weight_per_variable: Dict[str, List[float]] = default_var_weights,
        latitude: int = 121,
        use_weatherbench_lat_coeffs: bool = False,
        **kwargs,
    ):
        """Computes loss coefficients per variable, level, and latitude.

        Args:
            loss_weight_per_variable : A dictionary containing the loss weights for each variable.
                The keys match keys of the variables, i.e. 'surface' and 'level',
                and the values should be lists of corresponding weights (in the same order as the variable lists).
                If None, the default weights defined in `default_var_weights` will be used.
            latitude : Number of latitude points in the data (Needed to compute latitude weighting).
            use_weatherbench_lat_coeffs : bool
                Whether to use the WeatherBench latitude coefficients for area weighting.
        """
        compute_weights_fn = (
            compute_lat_weights_weatherbench
            if use_weatherbench_lat_coeffs
            else compute_lat_weights
        )

        area_weights = compute_weights_fn(latitude)

        vertical_coeffs = self.compute_vertical_coeffs()

        n_surface_vars = len(self.variables["surface"])
        n_level_vars = len(self.variables["level"])

        surf_weights = torch.tensor([loss_weight_per_variable["surface"]]).reshape(-1, 1, 1, 1)
        level_weights = torch.tensor([loss_weight_per_variable["level"]]).reshape(-1, 1, 1, 1)

        total_coeff = sum(surf_weights) + sum(level_weights)

        surface_coeffs = n_surface_vars * surf_weights
        level_coeffs = n_level_vars * level_weights

        loss_coeffs = TensorDict(
            surface=area_weights * surface_coeffs / total_coeff,
            level=area_weights * level_coeffs * vertical_coeffs / total_coeff,
        )

        self.loss_coeffs = loss_coeffs

        return loss_coeffs
