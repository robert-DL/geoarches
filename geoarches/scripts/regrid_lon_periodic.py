#!/usr/bin/env python3
"""
Re-interpolates yearly ERA5 files in longitude onto a uniform periodic grid.

The era5_2p8x2p8 files have 129 longitudes at 2.8 deg spacing (0 ... 358.4), so the
gap across 0 deg is only 1.6 deg, and the ArchesWeather encoder needs an even number
of longitudes. This writes copies on N_LON points at 360/N_LON spacing (default 128,
2.8125 deg, the WeatherBench grid), interpolating linearly with the 0 deg column
repeated at 360 deg. Latitude is left unchanged. NaNs (e.g. sea_surface_temperature
over land) propagate to every target point with a NaN neighbour.

Usage:
    python regrid_lon_periodic.py SRC_DIR DST_DIR [--n-lon 128] [--workers 8]
"""

import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import xarray as xr


def regrid(src, dst, n_lon):
    with xr.open_dataset(src) as ds:
        ds = ds.load()
    lon = ds.longitude
    wrap = ds.isel(longitude=[0]).assign_coords(longitude=[float(lon[0]) + 360.0])
    ext = xr.concat(
        [ds, wrap], dim="longitude", data_vars="minimal", coords="minimal", compat="override"
    )
    target = np.arange(n_lon) * 360.0 / n_lon + float(lon[0])
    out = ext.interp(longitude=target, method="linear")
    for v in out.data_vars:
        out[v] = out[v].astype(ds[v].dtype)
        out[v].attrs = ds[v].attrs
    out.longitude.attrs = lon.attrs
    out.attrs = dict(
        ds.attrs,
        history=ds.attrs.get("history", "")
        + f"\nregrid_lon_periodic.py: {lon.size} -> {n_lon} longitudes",
    )
    tmp = dst + ".tmp"
    out.to_netcdf(tmp)
    os.replace(tmp, dst)
    return dst


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("src")
    parser.add_argument("dst")
    parser.add_argument("--n-lon", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    os.makedirs(args.dst, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.src, "*.nc")))
    todo = [(f, os.path.join(args.dst, os.path.basename(f))) for f in files]
    todo = [(s, d) for s, d in todo if not os.path.exists(d)]
    print(f"{len(files)} files, {len(todo)} to do")
    with ProcessPoolExecutor(args.workers) as ex:
        for d in ex.map(regrid, *zip(*todo), [args.n_lon] * len(todo)):
            print("wrote", d, flush=True)


if __name__ == "__main__":
    main()
