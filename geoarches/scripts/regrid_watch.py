#!/usr/bin/env python3
"""
Regrids finished rollout outputs to 1.5 deg while the rollout is still running, verifies
each file and deletes its 1 deg source, so only a few 1 deg files exist at any time.

    <root>/member_*/output_*.nc  ->  <root>_1p5/member_*/output_*.nc

Regridding: S2S/utils.conservative_regrid (first-order conservative, NaN-aware), as for
the existing *_1p5 rollouts (S2S/regrid_rollouts.py), but written with lossless zlib
compression (level 1, shuffle; about 0.72 of the uncompressed size).
Check before deleting the source: S2S/check_regrid.check_pair (same variables, non-spatial
coordinates, dtypes and attributes; grid identical to ERA5 1.5 deg; no NaNs introduced;
area-weighted global means conserved; values within the source range). A file failing the
check is kept at 1 deg and listed in <root>_1p5/regrid_failed.txt.

Rollout files are written under a temporary name and renamed (rollout.py), so every
output_*.nc found is complete. Runs until --stop-file exists, then does a final pass.

Usage:
    python scripts/regrid_watch.py data/output/s2s/<TAG> --stop-file <file> --workers 8
"""

import argparse
import glob
import multiprocessing
import os
import sys
import time

import numpy as np
import xarray as xr

S2S = os.environ.get("S2S_REPO", "/work/bk1450/b383170/repositories/S2S")
sys.path.insert(0, S2S)
from check_regrid import check_pair  # noqa: E402
from utils import conservative_regrid  # noqa: E402

OBS = os.path.join(S2S, "data/era5_1p5x1p5_daily/full/era5_2015_valid.nc")


def _claim(path, stale_seconds=3600):
    """Exclusive claim, so watchers of several jobs on one rollout never regrid the same
    file; a claim older than stale_seconds (killed watcher) is taken over."""
    try:
        if time.time() - os.path.getmtime(path) > stale_seconds:
            os.remove(path)
    except FileNotFoundError:
        pass
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def regrid_one(args):
    """Returns (src, status, problems, stats), status in ok / skip / failed."""
    src, dst, resolution, obs_lat, obs_lon = args
    claim = dst + ".claim"
    if not _claim(claim):
        return src, "skip", [], {}
    try:
        if not os.path.exists(src):  # done by another watcher meanwhile
            return src, "skip", [], {}
        with xr.open_dataset(src) as ds:
            out = conservative_regrid(ds.load(), resolution)
            enc = {
                v: {"dtype": ds[v].dtype, "zlib": True, "complevel": 1, "shuffle": True}
                for v in out.data_vars
                if v in ds
            }
        out.attrs.update(
            regridded_from=os.path.abspath(src),
            regridding=f"first-order conservative to {resolution} deg (regrid_watch.py)",
        )
        tmp = dst + ".tmp"
        out.to_netcdf(tmp, encoding=enc)
        os.replace(tmp, dst)
        _, problems, stats = check_pair((src, dst, obs_lat, obs_lon, 1e-5, False))
        if problems:
            os.replace(dst, dst + ".failed")
            return src, "failed", problems, stats
        os.remove(src)
        return src, "ok", [], stats
    except Exception as e:  # noqa: BLE001 - keep the source, report, go on
        return src, "failed", [f"exception: {e!r}"], {}
    finally:
        if os.path.exists(claim):
            os.remove(claim)


def find(root, out_root):
    tasks = []
    for src in sorted(glob.glob(os.path.join(root, "member_*", "output_*.nc"))):
        member = os.path.basename(os.path.dirname(src))
        os.makedirs(os.path.join(out_root, member), exist_ok=True)
        tasks.append((src, os.path.join(out_root, member, os.path.basename(src))))
    return tasks


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("roots", nargs="+", help="rollout directories holding member_*/")
    p.add_argument("--stop-file", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--poll", type=float, default=30.0)
    p.add_argument("--resolution", type=float, default=1.5)
    args = p.parse_args()

    with xr.open_dataset(OBS) as o:
        obs_lat, obs_lon = o.latitude.values, o.longitude.values
    suffix = "_" + str(args.resolution).replace(".", "p")
    failed = set()
    n_done = 0
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        while True:
            final = os.path.exists(args.stop_file)
            tasks = []
            for root in args.roots:
                root = os.path.normpath(root)
                tasks += [
                    (s, d, args.resolution, obs_lat, obs_lon)
                    for s, d in find(root, root + suffix)
                    if s not in failed
                ]
            t0 = time.time()
            for src, status, problems, stats in pool.imap_unordered(regrid_one, tasks):
                if status == "skip":
                    continue
                if status == "failed":
                    failed.add(src)
                    msg = f"{src}: " + "; ".join(problems)
                    print("FAILED", msg, flush=True)
                    root = os.path.dirname(os.path.dirname(src))
                    with open(root + suffix + "/regrid_failed.txt", "a") as f:
                        f.write(msg + "\n")
                else:
                    n_done += 1
                    err = stats.get("max_rel_conservation_error", np.nan)
                    print(f"ok {src} (cons. err {err:.1e}; {n_done} done)", flush=True)
            if tasks:
                print(f"pass: {len(tasks)} files in {time.time() - t0:.0f}s", flush=True)
            if final:
                break
            time.sleep(args.poll)
    print(f"regrid_watch finished: {n_done} regridded, {len(failed)} failed", flush=True)


if __name__ == "__main__":
    main()
