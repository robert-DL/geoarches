"""Tests for Era5ForecastVariableLead and the per-variable residual stats.

The synthetic files encode where each value came from: ERA5 holds the day number d
(days since 2024-01-01) and prediction store stepNN holds 100 * NN + d at valid day
d. So every loaded variable tells which time and which store it was read from.
"""

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

from geoarches.dataloaders.era5pred_varlead import Era5ForecastVariableLead
from geoarches.utils import variable_lead as vl
from geoarches.utils.normalization import NormalizationStatistics

LAT, LON = 2, 4
LEVELS = [500, 850]
SURFACE = ["2m_temperature", "sea_surface_temperature", "sea_ice_cover"]
LEVEL = ["geopotential", "temperature"]
VARIABLES = {"surface": SURFACE, "level": LEVEL}
N_DAYS = 30
START = pd.Timestamp("2024-01-01")
MISSING_STEP05_DAY = 20  # a gap in the step05 store


def _write_store(path, days, value_fn):
    path.mkdir(parents=True)
    times = START + pd.to_timedelta(days, unit="D")
    for f in range(0, len(days), 10):
        t, d = times[f : f + 10], days[f : f + 10]
        vals = np.array([value_fn(x) for x in d], dtype=np.float32)
        level = np.broadcast_to(vals[:, None, None, None], (len(d), len(LEVELS), LAT, LON))
        surface = np.broadcast_to(vals[:, None, None], (len(d), LAT, LON))
        xr.Dataset(
            {
                **{v: (["time", "level", "latitude", "longitude"], level.copy()) for v in LEVEL},
                **{v: (["time", "latitude", "longitude"], surface.copy()) for v in SURFACE},
            },
            coords={
                "time": t,
                "latitude": np.arange(LAT, dtype=float),
                "longitude": np.arange(LON, dtype=float),
                "level": LEVELS,
            },
        ).to_netcdf(path / f"data_2024_{f:02d}.nc")


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("varlead")
    days = np.arange(N_DAYS)
    _write_store(root / "era5", days, lambda d: d)
    for step in (1, 3, 5):
        # A step-s prediction needs state and prev, so it starts at day s + 1.
        valid = [d for d in days if d >= step + 1]
        if step == 5:
            valid = [d for d in valid if d != MISSING_STEP05_DAY]
        _write_store(
            root / "pred" / f"step{step:02d}", np.array(valid), lambda d, s=step: 100 * s + d
        )
    return root


def make_ds(root, **kwargs):
    kwargs.setdefault("pred_path", str(root / "pred" / "step{step:02d}"))
    return Era5ForecastVariableLead(
        stats_cfg=None,
        path=str(root / "era5"),
        domain="all",
        timedelta_hours=24,
        variables=VARIABLES,
        dimension_indexers={"level": LEVELS},
        **kwargs,
    )


def values(tdict):
    """One value per variable (surface then level), checking each field is constant."""
    out = []
    for group in ("surface", "level"):
        for x in tdict[group]:
            assert torch.all(x == x.flatten()[0])
            out.append(x.flatten()[0].item())
    return out


def day(example):
    return int((pd.Timestamp(example["timestamp"].item(), unit="s") - START).days)


def test_valid_anchor_layout(data_dir):
    ds = make_ds(
        data_dir,
        variable_lead_hours={"sea_surface_temperature": 120, "sea_ice_cover": 72},
        multistep=2,
    )
    # Variables: t2m (24h), sst (120h), sic (72h), z (24h), t (24h).
    leads = np.array([1, 5, 3, 1, 1])
    for i in range(len(ds)):
        ex = ds[i]
        T = day(ex) + 1  # common valid time
        assert ex["variable_lead_hours"].tolist() == [24, 120, 72, 24, 24]
        assert ex["lead_time_hours"].item() == 24
        assert values(ex["state"]) == list(T - leads)
        assert values(ex["prev_state"]) == list(T - leads - 1)
        assert values(ex["next_state"]) == [T] * 5
        assert values(ex["future_states"][1]) == [T + 1] * 5
        assert values(ex["pred_state"]) == list(100 * leads + T)

    # First T: sst prev at T - 6 >= day 0. Last T: future_states[1] at T + 1 <= 29.
    # The step05 gap removes T = 20.
    expected = [T - 1 for T in range(6, N_DAYS - 1) if T != MISSING_STEP05_DAY]
    assert [day(ds[i]) for i in range(len(ds))] == expected


def test_init_anchor_layout(data_dir):
    ds = make_ds(
        data_dir, variable_lead_hours={"sea_surface_temperature": 120}, time_anchor="init"
    )
    ex = ds[0]
    t0 = day(ex)
    assert values(ex["state"]) == [t0] * 5
    assert values(ex["prev_state"]) == [t0 - 1] * 5
    assert values(ex["next_state"]) == [t0 + 1, t0 + 5, t0 + 1, t0 + 1, t0 + 1]
    assert values(ex["pred_state"]) == [101 + t0, 505 + t0, 101 + t0, 101 + t0, 101 + t0]


def test_base_lead_matches_single_store(data_dir):
    # Without per-variable leads the layout is the 1-day layout of
    # Era5ForecastWithPrediction: state t, prev t-1, next and pred at t+1.
    ds = make_ds(data_dir, pred_path=str(data_dir / "pred" / "step01"))
    ex = ds[0]
    t = day(ex)
    assert values(ex["state"]) == [t] * 5
    assert values(ex["prev_state"]) == [t - 1] * 5
    assert values(ex["next_state"]) == [t + 1] * 5
    assert values(ex["pred_state"]) == [101 + t] * 5


def test_joint_sampling(data_dir):
    ds = make_ds(
        data_dir,
        variable_lead_hours={"sea_surface_temperature": [72, 120], "sea_ice_cover": [72, 120]},
    )
    torch.manual_seed(0)
    seen = set()
    for _ in range(20):
        ex = ds[3]
        T = day(ex) + 1
        lead_sst, lead_sic = ex["variable_lead_hours"][1:3].tolist()
        assert lead_sst == lead_sic
        seen.add(lead_sst)
        n = lead_sst // 24
        assert values(ex["state"])[1:3] == [T - n] * 2
        assert values(ex["pred_state"])[1:3] == [100 * n + T] * 2
    assert seen == {72, 120}


def test_independent_sampling(data_dir):
    ds = make_ds(
        data_dir,
        variable_lead_hours={"sea_surface_temperature": [72, 120], "sea_ice_cover": [24, 72, 120]},
        lead_sampling="independent",
    )
    torch.manual_seed(0)
    pairs = {tuple(ds[0]["variable_lead_hours"][1:3].tolist()) for _ in range(40)}
    assert len(pairs) > 3


def test_select_from_nptime(data_dir):
    ds = make_ds(data_dir, variable_lead_hours={"sea_surface_temperature": 120})
    t = np.datetime64("2024-01-10")
    assert day(ds.select_from_nptime(t)) == 9
    assert day(ds.select_from_nptime(t, shift_back=False)) == 10


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(variable_lead_hours={"sst": 120}), "unknown variables"),
        (dict(variable_lead_hours={"sea_surface_temperature": 36}), "multiple of lead_time_hours"),
        (
            dict(
                variable_lead_hours={"sea_surface_temperature": [72, 120], "sea_ice_cover": [72]}
            ),
            None,  # a single candidate is a fixed lead, fine with joint sampling
        ),
        (
            dict(
                variable_lead_hours={
                    "sea_surface_temperature": [72, 120],
                    "sea_ice_cover": [24, 72, 120],
                }
            ),
            "same length",
        ),
        (dict(time_anchor="target"), "time_anchor"),
    ],
)
def test_config_errors(data_dir, kwargs, match):
    if match is None:
        make_ds(data_dir, **kwargs)
        return
    with pytest.raises(ValueError, match=match):
        make_ds(data_dir, **kwargs)


def test_plain_pred_path_needs_matching_step(data_dir):
    with pytest.raises(ValueError, match="no \\{step\\} field"):
        make_ds(
            data_dir,
            pred_path=str(data_dir / "pred" / "step01"),
            variable_lead_hours={"sea_surface_temperature": 120},
        )


def test_select_per_variable():
    a = {"surface": torch.zeros(3, 1, 2, 2), "level": torch.zeros(2, 2, 2, 2)}
    b = {"surface": torch.ones(3, 1, 2, 2), "level": torch.ones(2, 2, 2, 2)}
    sources = {"a": a, "b": b}
    out = vl.select_per_variable(sources, ["a", "b", "a", "b", "b"], VARIABLES)
    assert values(out) == [0, 1, 0, 1, 1]
    assert vl.select_per_variable(sources, ["a"] * 5, VARIABLES) is a


def _write_stats(path, statistics, value_fn):
    xr.Dataset(
        {
            **{v: (["statistic"], [value_fn(s, v) for s in statistics]) for v in SURFACE},
            **{
                v: (["statistic", "level"], [[value_fn(s, v)] * len(LEVELS) for s in statistics])
                for v in LEVEL
            },
        },
        coords={"statistic": statistics, "level": LEVELS},
    ).to_netcdf(path)


def test_residual_stats_per_step(tmp_path):
    norm = tmp_path / "norm.nc"
    _write_stats(norm, ["mean", "std"], lambda s, v: 10.0 if s == "std" else 0.0)
    for step in (1, 5):
        _write_stats(
            tmp_path / f"res_step{step:02d}.nc",
            ["mean", "std", "diff_std", "wms"],
            lambda s, v, step=step: float(step),
        )

    stats = NormalizationStatistics(
        norm_file=str(norm),
        variables=VARIABLES,
        levels=LEVELS,
        residual_stats_path=str(tmp_path / "res_step{step:02d}.nc"),
    )
    assert stats.has_residual_stats_template
    for step in (1, 5):
        scaler = stats.compute_state_scaler(state_normalization="pred", step=step)
        assert torch.allclose(scaler["surface"], torch.tensor(10.0 / step))
    with pytest.raises(ValueError, match="pass step"):
        stats.compute_state_scaler(state_normalization="pred")

    plain = NormalizationStatistics(
        norm_file=str(norm),
        variables=VARIABLES,
        levels=LEVELS,
        residual_stats_path=str(tmp_path / "res_step01.nc"),
    )
    plain.compute_state_scaler(state_normalization="pred", step=1)
    with pytest.raises(ValueError, match="not a stepNN file of that step"):
        plain.compute_state_scaler(state_normalization="pred", step=5)
