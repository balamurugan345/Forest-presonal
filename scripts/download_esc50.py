#!/usr/bin/env python
"""ESC-50 environmental sounds -> reference/noise/<category>/ (the noise library).

    python scripts/download_esc50.py                    # default categories, all 40 clips each
    python scripts/download_esc50.py --per-class 10

Source: https://github.com/karolpiczak/ESC-50 (CC BY-NC 3.0). ~600 MB zip download.
"""
import argparse
import csv
import io
import shutil
import zipfile
from pathlib import Path

from _common import REAL, fetch

NOISE = ["rain", "wind", "thunderstorm", "water_drops", "pouring_water", "sea_waves", "crackling_fire", "chainsaw",
         "engine", "car_horn", "train", "airplane", "helicopter", "hand_saw", "footsteps", "insects", "crickets"]

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(REAL))
ap.add_argument("--per-class", type=int, default=40)
ap.add_argument("--categories", nargs="*", default=NOISE,
                help="ESC-50 categories to treat as noise. Note: insects/crickets are biological; drop them if you want them as signals.")
a = ap.parse_args()
cache = Path(a.out) / "_downloads" / "ESC-50-master.zip"
print("Downloading ESC-50 (about 600 MB)...")
fetch("https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip", cache)
z = zipfile.ZipFile(cache)
meta = list(csv.DictReader(io.TextIOWrapper(z.open("ESC-50-master/meta/esc50.csv"))))
count = {}
for row in meta:
    cat = row["category"]
    if cat not in a.categories or count.get(cat, 0) >= a.per_class:
        continue
    dest = Path(a.out) / "reference" / "noise" / cat / row["filename"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with z.open(f"ESC-50-master/audio/{row['filename']}") as src, open(dest, "wb") as f:
        shutil.copyfileobj(src, f)
    count[cat] = count.get(cat, 0) + 1
print("noise library:", count)
