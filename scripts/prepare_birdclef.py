#!/usr/bin/env python
"""Turn a BirdCLEF 2024 (Western Ghats) download into the Forest Detective layout.

1. Accept the competition rules at https://www.kaggle.com/competitions/birdclef-2024/rules
2. pip install kaggle, put kaggle.json in ~/.kaggle/, then:
       kaggle competitions download -c birdclef-2024 -p data/_downloads
   (about 20 GB; or download single files with  kaggle competitions download -c birdclef-2024 -f train_metadata.csv)
3. python scripts/prepare_birdclef.py --zip data/_downloads/birdclef-2024.zip --species 8 --per-species 20 --hold-out 2

Known species -> reference/audio/<label>/ ; held-out species + soundscapes -> field/audio with observations.csv
and ground_truth.csv, so you can measure new-lead detection on real Western Ghats birds.
"""
import argparse
import zipfile
from pathlib import Path

import pandas as pd

from _common import REAL

ap = argparse.ArgumentParser()
ap.add_argument("--zip", required=True)
ap.add_argument("--out", default=str(REAL))
ap.add_argument("--species", type=int, default=8, help="how many of the best-recorded species to use")
ap.add_argument("--per-species", type=int, default=20)
ap.add_argument("--hold-out", type=int, default=2)
ap.add_argument("--field-per-species", type=int, default=6)
ap.add_argument("--soundscapes", type=int, default=20, help="unlabelled soundscapes to add to the field set")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
out = Path(a.out)
z = zipfile.ZipFile(a.zip)
meta = pd.read_csv(z.open("train_metadata.csv"))
meta = meta[meta.rating >= 3.5] if "rating" in meta else meta
top = meta.primary_label.value_counts().head(a.species).index.tolist()
hidden = top[-a.hold_out:] if a.hold_out else []
known = [s for s in top if s not in hidden]
print("known:", known, "hidden:", hidden)


def extract(member: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        dest.write_bytes(z.read(member))


rows, truth, sp_rows = [], [], []
for s in top:
    m = meta[meta.primary_label == s].sample(frac=1, random_state=a.seed)
    sp_rows.append({"species_id": s, "common_name": m.common_name.iloc[0], "scientific_name": m.scientific_name.iloc[0],
                    "taxon": "bird", "modalities": "audio", "elev_min_m": 0, "elev_max_m": 3000, "habitats": "",
                    "activity": "diurnal", "active_months": "1-12", "iucn": "NE", "in_reference_library": s in known, "aliases": ""})
    ref = m.head(a.per_species) if s in known else m.head(0)
    for f in ref.filename:
        extract(f"train_audio/{f}", out / "reference" / "audio" / s / Path(f).name)
    for r in m.iloc[len(ref):len(ref) + a.field_per_species].itertuples():
        fn = f"bc_{Path(r.filename).name}"
        extract(f"train_audio/{r.filename}", out / "field" / "audio" / fn)
        rows.append({"file": f"audio/{fn}", "site": "WG", "timestamp": "", "lat": r.latitude, "lon": r.longitude, "modality": "audio"})
        truth.append({"file": f"audio/{fn}", "true_labels": s, "category": "unknown" if s in hidden else "known"})
scs = [n for n in z.namelist() if n.startswith("unlabeled_soundscapes/")][: a.soundscapes]
for n in scs:
    fn = f"sc_{Path(n).name}"
    extract(n, out / "field" / "audio" / fn)
    rows.append({"file": f"audio/{fn}", "site": "WG", "timestamp": "", "modality": "audio"})
(out / "field").mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out / "field" / "observations.csv", index=False)
pd.DataFrame(truth).to_csv(out / "field" / "ground_truth.csv", index=False)
spf = out / "species_reference.csv"
if not spf.exists():
    pd.DataFrame(sp_rows).to_csv(spf, index=False)
    print("Wrote a minimal species_reference.csv; fill in elevation/habitat/activity for real plausibility checks.")
if not (out / "sites.csv").exists():
    pd.DataFrame([{"site_id": "WG", "site_name": "Western Ghats (BirdCLEF)", "lat": 11.4, "lon": 76.7,
                   "elevation_m": 1500, "habitat": "shola"}]).to_csv(out / "sites.csv", index=False)
print("BirdCLEF files are .ogg; long files are analysed in 5 s windows (first 60 s).")
