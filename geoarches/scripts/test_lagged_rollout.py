#!/usr/bin/env python3
"""
Checks LaggedForecast (inference/rollout.py) for a direct n-day generative model.

1. Bookkeeping against independent CycledForecast runs. With (almost) no sampling noise
   (scale_input_noise=1e-30; 0 would fall back to the module default) a generative sample
   is a deterministic function of its inputs, so lagged day d must equal the corrected day
   d + j of the cycled rollout started at t0 - j days, j = (n - d mod n) mod n. This covers
   which analysis each strand starts from, the restarts from corrected states (prev_source
   "shifted"), the order of the strands and the output time axis.
2. Det part against the det prediction store (the training pred_state): for d <= n,
   lagged x_d - g_d must be the n-day det forecast from t0 + d - n, i.e. step<n> at t0 + d.
3. Sampling: two members with the real noise must differ on every day (independent seeds
   per member and day), and their det part on days 1..n must still equal the store.
4. Domain: an init on 2020-01-01 needs analyses from late December 2019 (rollout_domain).

Usage (GPU): python scripts/test_lagged_rollout.py awgen-s2s-2x2-doy-depth2-lead3d-ft1418 \
                 --ckpt checkpoint_global_step=20000.ckpt --out evalstore/tests/lagged
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr
from hydra import compose, initialize_config_dir

import geoarches  # noqa: E402 - from PYTHONPATH, e.g. a frozen code snapshot
from geoarches.inference.rollout import CycledForecast, LaggedForecast, _setup  # noqa: E402

GEOARCHES = os.environ["GEOARCHES"]  # data and modelstore
CONFIGS = os.path.join(os.path.dirname(geoarches.__file__), "configs")  # code (snapshot)

STORE = os.path.join(GEOARCHES, "data/output/preds/awm-s2s-2x2-doy-eval2019")


def rel_diff(a, b):
    """max |a - b| / std(b) over all variables (NaN-aware), and the worst variable."""
    worst, name = 0.0, None
    common = [v for v in b.data_vars if v in a.data_vars]
    if len(common) < len(a.data_vars):
        return np.inf, f"variables missing: {set(a.data_vars) - set(common)}"
    for v in common:
        x, y = a[v].values.astype(np.float64), b[v].values.astype(np.float64)
        m = np.isfinite(x) & np.isfinite(y)
        if (np.isfinite(x) != np.isfinite(y)).any():
            return np.inf, f"{v} (NaN pattern differs)"
        d = np.abs(x - y)[m].max() / (y[m].std() or 1.0)
        if d > worst:
            worst, name = d, v
    return worst, name


def run(cls, module, dataset, out, init, steps, member=0, noise=1e-30, residual_path=None, **kw):
    r = cls(
        module,
        dataset,
        forecast_steps=steps,
        output_path=out,
        member_idx=member,
        scale_input_noise=noise,
        num_steps=25,
        s_churn=0.0,
        prev_source="shifted",
        residual_path=residual_path,
        **kw,
    )
    r.rollout(start_datestring=init, end_datestring=init, freq="1D")
    return xr.open_dataset(os.path.join(out, f"output_{init}T00.nc")).isel(time=0)


CLIPPED = [
    "total_precipitation",
    "specific_humidity",
]  # x = max(d + g, 0), so x - g != d where clipped


def det_part(states, res_root, init, d, n, member=0):
    """x_d - g_d of a lagged run (its residual file holds one lead_time per correction)."""
    res = xr.open_dataset(
        os.path.join(res_root, f"{n}-days", f"member_{member}", f"residual_{init}T00.nc")
    )
    g = res.isel(time=0).sel(lead_time=24 * d)
    return (states.sel(lead_time=24 * d) - g.fillna(0.0)).drop_vars(CLIPPED), res


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("model")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--init", default="2019-03-01")
    p.add_argument(
        "--days", type=int, default=None, help="default: 3 cycles per strand, capped at 10"
    )
    args = p.parse_args()

    with initialize_config_dir(config_dir=CONFIGS, version_base=None):
        cfg = compose(
            config_name="rollout_awgen_lead_lagged",
            overrides=[
                f"++modelpaths={GEOARCHES}/modelstore/{args.model}",
                f"++ckpt_fname='{args.ckpt}'",
                "rollout_domain=s2s_eval",
            ],
        )
    print("code:", geoarches.__file__, flush=True)
    module, dataset = _setup(cfg, cfg.modelpaths, device="cuda:0")
    n = dataset.target_lead_hours // dataset.lead_time_hours
    days = args.days or min(3 * n, 10)
    out = os.path.join(args.out, args.model)
    t0 = pd.Timestamp(args.init)
    results = []

    def report(name, ok, detail):
        results.append((name, ok))
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)

    # 1. lagged vs cycled, near-zero noise
    lag = run(
        LaggedForecast,
        module,
        dataset,
        f"{out}/lagged",
        args.init,
        days,
        residual_path=f"{out}/lagged_res",
    )
    report(
        "output time axis",
        list(lag.lead_time.values) == [24 * k for k in range(1, days + 1)],
        f"lead_time {lag.lead_time.values.tolist()}",
    )
    cyc = {}
    for j in range(n):
        init_j = f"{t0 - pd.Timedelta(days=j):%Y-%m-%d}"
        cyc[j] = run(
            CycledForecast,
            module,
            dataset,
            f"{out}/cycled_{j}",
            init_j,
            days + j,
            intermediate="det",
        )
    worst = 0.0
    for d in range(1, days + 1):
        j = (n - d % n) % n
        diff, var = rel_diff(lag.sel(lead_time=24 * d), cyc[j].sel(lead_time=24 * (d + j)))
        print(
            f"   day {d:2d} <- strand {j} (init t0-{j}d, its day {d + j}): max rel diff {diff:.2e} ({var})"
        )
        worst = max(worst, diff)
    report("lagged == cycled strands", worst < 1e-4, f"max rel diff {worst:.2e}")

    # 2. det part vs the det store
    worst = 0.0
    for d in range(1, n + 1):
        store = xr.open_dataset(f"{STORE}/step{n:02d}/era5_pred_2019.nc").sel(
            time=t0 + pd.Timedelta(days=d)
        )
        dp, res = det_part(lag, f"{out}/lagged_res", args.init, d, n)
        diff, var = rel_diff(dp, store.drop_vars(CLIPPED))
        print(f"   day {d}: det part vs step{n:02d} at t0+{d}: {diff:.2e} ({var})")
        worst = max(worst, diff)
    report(
        "det part == det store",
        worst < 1e-5,
        f"max rel diff {worst:.2e} (q, tp excluded: clipped at 0)",
    )
    report(
        "one correction per day",
        list(res.lead_time.values) == [24 * k for k in range(1, days + 1)],
        f"residual lead_time {res.lead_time.values.tolist()}",
    )

    # 3. real noise, two members
    mem = [
        run(
            LaggedForecast,
            module,
            dataset,
            f"{out}/noise_m{m}",
            args.init,
            n + 2,
            member=m,
            noise=1.0,
            residual_path=f"{out}/noise_res_m{m}",
        )
        for m in (0, 1)
    ]
    spread = [
        rel_diff(mem[0].sel(lead_time=24 * d), mem[1].sel(lead_time=24 * d))[0]
        for d in range(1, n + 3)
    ]
    report(
        "members differ every day",
        min(spread) > 1e-3,
        "max rel member difference per day " + " ".join(f"{s:.2f}" for s in spread),
    )
    worst = 0.0
    for d in range(1, n + 1):
        store = xr.open_dataset(f"{STORE}/step{n:02d}/era5_pred_2019.nc").sel(
            time=t0 + pd.Timedelta(days=d)
        )
        dp, _ = det_part(mem[1], f"{out}/noise_res_m1", args.init, d, n, member=1)
        worst = max(worst, rel_diff(dp, store.drop_vars(CLIPPED))[0])
    report("member 1 det part == det store", worst < 1e-5, f"max rel diff {worst:.2e}")

    # 4. year boundary
    try:
        b = run(LaggedForecast, module, dataset, f"{out}/boundary", "2020-01-01", 1)
        report(
            "init 2020-01-01",
            bool(np.isfinite(b["geopotential"].values).all()),
            "strands from 2019-12-27..31 loaded",
        )
    except Exception as e:  # noqa: BLE001
        report("init 2020-01-01", False, repr(e))

    bad = [name for name, ok in results if not ok]
    print("ALL PASS" if not bad else f"FAILED: {bad}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
