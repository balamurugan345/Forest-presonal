#!/usr/bin/env python
"""A small camera-trap subset from LILA (https://lila.science) -> reference/images and field/images.

Uses LILA's combined image list (one CSV for every LILA camera-trap dataset, ~1 GB zip, downloaded once).

    python scripts/download_lila_subset.py --dataset "Caltech Camera Traps" --classes bobcat coyote opossum --per-class 30
    python scripts/download_lila_subset.py --dataset "WCS Camera Traps" --per-class 25 --field 150 --hold-out 1

--field N copies N additional images (including empty frames) into field/images with an observations.csv,
--hold-out K keeps K classes OUT of the reference library so you can test new-lead detection (hidden-species protocol).
Reference images are full frames; the pipeline crops them with its saliency detector, or use MegaDetector crops.
"""
import argparse
import random
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from _common import REAL, fetch, slug

INDEX = "https://lila.science/public/lila_image_urls_and_labels.csv.zip"
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(REAL))
ap.add_argument("--dataset", default="Caltech Camera Traps")
ap.add_argument("--classes", nargs="*", default=None, help="common names; default = the 6 most frequent")
ap.add_argument("--per-class", type=int, default=30)
ap.add_argument("--field", type=int, default=120)
ap.add_argument("--hold-out", type=int, default=0)
ap.add_argument("--cloud", default="gcp", choices=["gcp", "aws", "azure"])
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
random.seed(a.seed)
out = Path(a.out)
z = fetch(INDEX, out / "_downloads" / "lila_image_urls_and_labels.csv.zip")
print("Reading LILA index (this takes a minute)...", flush=True)
url_col = f"url_{a.cloud}"
cols = ["dataset_name", url_col, "location_id", "common_name", "original_label", "datetime"]
with zipfile.ZipFile(z) as zz:
    name = zz.namelist()[0]
    chunks = []
    for ch in pd.read_csv(zz.open(name), chunksize=500_000, usecols=cols, low_memory=False):
        chunks.append(ch[ch.dataset_name == a.dataset])
df = pd.concat(chunks)
if df.empty:
    raise SystemExit(f"No rows for dataset {a.dataset!r}. See https://lila.science/datasets for names.")
animals = df[(df.common_name.notna()) & (~df.common_name.isin(["empty", "human", "vehicle"]))]
classes = a.classes or animals.common_name.value_counts().head(6).index.tolist()
hidden = classes[-a.hold_out:] if a.hold_out else []
known = [c for c in classes if c not in hidden]
print("known:", known, "| hidden from reference:", hidden, flush=True)
used = set()
tasks = []
for c in known:
    sub = animals[animals.common_name == c].sample(frac=1, random_state=a.seed).head(a.per_class)
    for r in sub.itertuples():
        u = getattr(r, url_col)
        tasks.append((u, out / "reference" / "images" / slug(c) / Path(u).name))
        used.add(u)
empties = df[(df.common_name == "empty") | (df.original_label == "empty")].sample(frac=1, random_state=a.seed)
for r in empties.head(max(10, a.per_class)).itertuples():
    u = getattr(r, url_col)
    tasks.append((u, out / "reference" / "images" / "_background" / Path(u).name))
    used.add(u)
# field set
pool = pd.concat([animals[animals.common_name.isin(classes)], empties.iloc[a.per_class:]])
pool = pool[~pool[url_col].isin(used)].sample(frac=1, random_state=a.seed + 1).head(a.field)
field_items = []
for r in pool.itertuples():
    u = getattr(r, url_col)
    fn = f"lila_{Path(u).name}"
    tasks.append((u, out / "field" / "images" / fn))
    field_items.append((r, fn))

print(f"Downloading {len(tasks)} images...", flush=True)


def _pull(item):
    u, dest = item
    try:
        fetch(u, dest, quiet=True)
        return True
    except Exception as e:
        print(f"  skip {u}: {e}", flush=True)
        return False


with ThreadPoolExecutor(max_workers=8) as ex:
    ok_list = list(ex.map(_pull, tasks))
field_ok = ok_list[len(tasks) - len(field_items):]

rows, truth = [], []
for (r, fn), ok in zip(field_items, field_ok):
    if not ok:
        continue
    rows.append({"file": f"images/{fn}", "site": str(getattr(r, "location_id", "L0")), "timestamp": getattr(r, "datetime", ""),
                 "modality": "image", "device": str(getattr(r, "location_id", "cam"))})
    lab = "" if (pd.isna(r.common_name) or r.common_name == "empty") else slug(r.common_name)
    truth.append({"file": f"images/{fn}", "true_labels": lab,
                  "category": "empty" if not lab else ("unknown" if r.common_name in hidden else "known")})
obs = out / "field" / "observations.csv"
new = pd.DataFrame(rows)
if obs.exists():
    new = pd.concat([pd.read_csv(obs), new], ignore_index=True)
new.to_csv(obs, index=False)
gt = out / "field" / "ground_truth.csv"
t = pd.DataFrame(truth)
if gt.exists():
    t = pd.concat([pd.read_csv(gt), t], ignore_index=True)
t.to_csv(gt, index=False)
print(f"{len(rows)} field images. Add these camera locations to sites.csv (site_id = LILA location_id) for habitat checks.")
