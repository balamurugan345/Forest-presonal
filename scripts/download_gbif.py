#!/usr/bin/env python
"""GBIF occurrence records -> occurrences.csv (used by the ecological plausibility check).

    python scripts/download_gbif.py                          # species from species_reference.csv, Nilgiris bounding box
    python scripts/download_gbif.py --country IN --limit 1000

API docs: https://techdocs.gbif.org/en/openapi/v1/occurrence
"""
import argparse
import urllib.parse
from pathlib import Path

import pandas as pd

from _common import REAL, ROOT, get_json

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(REAL))
ap.add_argument("--bbox", default="10.9,11.9,76.2,77.2", help="lat_min,lat_max,lon_min,lon_max (default: Nilgiris)")
ap.add_argument("--country", default=None, help="ISO country code instead of bbox, e.g. IN")
ap.add_argument("--limit", type=int, default=600, help="max records per species")
a = ap.parse_args()

table = Path(a.out) / "species_reference.csv"
if not table.exists():
    table = ROOT / "data" / "demo" / "species_reference.csv"
sp = pd.read_csv(table)
rows = []
for r in sp.itertuples():
    params = {"scientificName": r.scientific_name, "hasCoordinate": "true", "hasGeospatialIssue": "false", "limit": 300}
    if a.country:
        params["country"] = a.country
    else:
        la0, la1, lo0, lo1 = a.bbox.split(",")
        params["decimalLatitude"] = f"{la0},{la1}"
        params["decimalLongitude"] = f"{lo0},{lo1}"
    got, offset = 0, 0
    while got < a.limit:
        params["limit"] = min(300, a.limit - got)
        params["offset"] = offset
        res = get_json("https://api.gbif.org/v1/occurrence/search?" + urllib.parse.urlencode(params))
        for o in res.get("results", []):
            rows.append({"species_id": r.species_id, "scientificName": o.get("scientificName"),
                         "decimalLatitude": o.get("decimalLatitude"), "decimalLongitude": o.get("decimalLongitude"),
                         "eventDate": o.get("eventDate"), "basisOfRecord": o.get("basisOfRecord"),
                         "elevation": o.get("elevation"), "source": "GBIF", "gbifID": o.get("key")})
        got += len(res.get("results", []))
        offset += 300
        if res.get("endOfRecords", True):
            break
    print(f"{r.scientific_name}: {got} records")
pd.DataFrame(rows).to_csv(Path(a.out) / "occurrences.csv", index=False)
print("->", Path(a.out) / "occurrences.csv", "(cite the GBIF download DOI if you publish results)")
