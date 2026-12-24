#!/usr/bin/env python
"""Xeno-canto recordings -> reference/audio/<species_id>/ (the known-species library).

Xeno-canto API v3 needs a free API key: log in at https://xeno-canto.org, open your account page,
copy the key, then:

    export XC_API_KEY=...            (Windows: set XC_API_KEY=...)
    python scripts/download_xenocanto.py --per-species 15
    python scripts/download_xenocanto.py --species "Montecincla cachinnans" "Eumyias albicaudatus"

Species default to the audio species in data/real/species_reference.csv (or the demo table).
Recordings are CC-licensed; keep the attribution in the generated _xenocanto_credits.csv.
"""
import argparse
import os
import urllib.parse
from pathlib import Path

import pandas as pd

from _common import REAL, ROOT, die, fetch, get_json, slug

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(REAL))
ap.add_argument("--species", nargs="*", help="scientific names")
ap.add_argument("--per-species", type=int, default=15)
ap.add_argument("--country", default="India")
ap.add_argument("--quality", default="A", help="minimum xeno-canto quality grade, A-E")
ap.add_argument("--key", default=os.environ.get("XC_API_KEY", ""))
a = ap.parse_args()
if not a.key:
    die("Set XC_API_KEY (free key from your xeno-canto account page).")

table = Path(a.out) / "species_reference.csv"
if not table.exists():
    table = ROOT / "data" / "demo" / "species_reference.csv"
if a.species:
    targets = {slug(s): s for s in a.species}
elif table.exists():
    sp = pd.read_csv(table)
    sp = sp[sp.modalities.str.contains("audio") & sp.in_reference_library.astype(bool)]
    targets = dict(zip(sp.species_id, sp.scientific_name))
else:
    die("No species given and no species_reference.csv found.")

credits = []
for sid, sci in targets.items():
    base = f'sp:"{sci}"' + (f' q:">{chr(ord(a.quality) + 1)}"' if a.quality != "E" else "")

    def search(q):
        url = "https://xeno-canto.org/api/3/recordings?" + urllib.parse.urlencode({"query": q, "key": a.key, "per_page": 100})
        return get_json(url).get("recordings", [])

    try:
        recs = search(base + (f' cnt:"{a.country}"' if a.country else ""))
        if not recs and a.country:  # widen to worldwide
            recs = search(base)
    except Exception as e:
        print(f"{sci}: query failed ({e})")
        continue
    print(f"{sci}: {len(recs)} recordings, taking {min(len(recs), a.per_species)}")
    for r in recs[: a.per_species]:
        f = r.get("file", "")
        if f.startswith("//"):
            f = "https:" + f
        ext = Path(r.get("file-name", "x.mp3")).suffix or ".mp3"
        try:
            fetch(f, Path(a.out) / "reference" / "audio" / sid / f"XC{r['id']}{ext}", quiet=True)
            credits.append({"species_id": sid, "xc_id": r["id"], "recordist": r.get("rec"), "license": r.get("lic"),
                            "url": r.get("url"), "lat": r.get("lat"), "lon": r.get("lon", r.get("lng"))})
        except Exception as e:
            print("   skip", r.get("id"), e)
pd.DataFrame(credits).to_csv(Path(a.out) / "reference" / "_xenocanto_credits.csv", index=False)
print("Note: mp3 needs libsndfile >= 1.1 (pip soundfile wheels include it). Convert with ffmpeg if loading fails.")
