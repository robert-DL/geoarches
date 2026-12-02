"""Rebuilds <store>_index.json (prediction store or ERA5 directory) after new years were
added, and checks that each requested year is complete (one timestamp per day, valid
times contiguous). A year can be given as YEAR:NDAYS for a partial year (e.g. 2026:304
for January-October).

The index is built under a temporary name and renamed, so a job that starts reading the
dataset meanwhile sees either the old or the new index, never a half-written one.

Usage: python scripts/rebuild_pred_index.py data/output/preds/awm-s2s-2x2-doy/step01 2017 2018 2019
       python scripts/rebuild_pred_index.py data/era5_1x1_daily/full 2025 2026:304
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from geoarches.dataloaders.netcdf import XarrayDataset


class _TmpIndexDataset(XarrayDataset):
    """XarrayDataset that writes and reads its index under <index>.tmp."""

    @property
    def index_path(self) -> Path:
        return self.path.parent / (self.path.name + "_index.json.tmp")


def main():
    path = Path(sys.argv[1])
    years = []
    for a in sys.argv[2:]:
        y, _, n = a.partition(":")
        years.append((int(y), int(n) if n else None))
    index = path.parent / (path.name + "_index.json")
    tmp = path.parent / (path.name + "_index.json.tmp")
    tmp.unlink(missing_ok=True)
    _TmpIndexDataset(str(path), variables={"surface": [], "level": []}, force_rebuild_index=True)
    stamps = pd.to_datetime([t for _, _, t in json.load(tmp.open())])
    bad = []
    for y, n in years:
        got = stamps[stamps.year == y]
        expected = n or (366 if pd.Timestamp(year=y, month=12, day=31).dayofyear == 366 else 365)
        gaps = np.diff(got.values).astype("timedelta64[h]").astype(int) if len(got) > 1 else []
        print(f"{y}: {len(got)} days (expected {expected}), first {got.min()}, last {got.max()}")
        if len(got) < expected - (0 if n else 2) or (len(gaps) and set(gaps) != {24}):
            bad.append(y)
    if bad:
        sys.exit(f"incomplete years: {bad}; index left at {tmp}, {index} unchanged")
    os.replace(tmp, index)
    print("index ok:", index)


if __name__ == "__main__":
    main()
