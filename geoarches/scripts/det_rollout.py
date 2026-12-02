#!/usr/bin/env python3
"""
Deterministic rollout of the det model the generative models are built on: the AvgModule
of archesW-s2s-2x2-doy-0..3 (each step is the average of the 4 seeds), i.e. the det path of
CycledForecast / the training pred_state stores (days 1-7 equal awm-s2s-2x2-doy/stepNN), but
for 42 days from the ERA5 analysis.

The module and dataset are taken from a generative model (its det_model and dataloader),
run with geoarches.inference.rollout.Forecast. Output (1 deg) under <out>/member_0/ so that
scripts/regrid_watch.py can regrid it to <out>_1p5/member_0/.

Usage (GPU):
    python scripts/det_rollout.py --dates 2020-01-07 2020-04-01 --out data/output/s2s/det-avg-s2s-2x2-doy
"""

import argparse
import os

from hydra import compose, initialize_config_dir

import geoarches
from geoarches.inference.rollout import Forecast, _setup

GEOARCHES = os.environ["GEOARCHES"]
CONFIGS = os.path.join(os.path.dirname(geoarches.__file__), "configs")


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--dates", nargs="+", required=True)
    p.add_argument("--out", default=os.path.join(GEOARCHES, "data/output/s2s/det-avg-s2s-2x2-doy"))
    p.add_argument(
        "--gen-model",
        default="awgen-s2s-2x2-doy-depth2-ft1418",
        help="any 1-day gen model whose det_model is the AvgModule (only the det part is used)",
    )
    p.add_argument("--ckpt", default="checkpoint_global_step=20000.ckpt")
    p.add_argument("--steps", type=int, default=42)
    args = p.parse_args()

    with initialize_config_dir(config_dir=CONFIGS, version_base=None):
        cfg = compose(
            config_name="rollout_awgen_lead_cycled",
            overrides=[
                f"++modelpaths={GEOARCHES}/modelstore/{args.gen_model}",
                f"++ckpt_fname='{args.ckpt}'",
                "rollout_domain=s2s_eval",
            ],
        )
    module, dataset = _setup(cfg, cfg.modelpaths, device="cuda:0")
    assert dataset.target_lead_hours == 24, "use a 1-day model's dataset (24 h steps)"
    det = module.det_model
    print(
        "det model:",
        type(det).__name__,
        [type(m).__name__ for m in getattr(det, "core", [])],
        flush=True,
    )
    rollout = Forecast(
        det, dataset, forecast_steps=args.steps, output_path=os.path.join(args.out, "member_0")
    )
    for d in args.dates:
        rollout.rollout(start_datestring=d, end_datestring=d, freq="1D")


if __name__ == "__main__":
    main()
