"""Ecological plausibility: does this species make sense here, now?

Each check returns a score in [0, 1] and a sentence the explainer can quote.
Checks: elevation range, habitat type, time of day vs activity pattern,
season, and distance to the nearest known occurrence record (GBIF/iNaturalist).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .metadata import haversine_km
from .taxonomy import taxon_to_category

ACTIVITY_HOURS = {
    "diurnal": set(range(6, 19)),
    "nocturnal": set(range(18, 24)) | set(range(0, 7)),
    "crepuscular": {5, 6, 7, 8, 16, 17, 18, 19},
    "cathemeral": set(range(24)),
}


def _months(spec: str) -> set[int]:
    out = set()
    for part in str(spec).split(","):
        if "-" in part:
            a, b = map(int, part.split("-"))
            out |= set(range(a, b + 1)) if a <= b else set(range(a, 13)) | set(range(1, b + 1))
        elif part.strip():
            out.add(int(part))
    return out or set(range(1, 13))


@dataclass
class Plausibility:
    score: float | None
    checks: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    metadata_provided: bool = True

    @property
    def anomalous(self) -> bool:
        return self.metadata_provided and self.score is not None and self.score < 0.35


NON_NILGIRI_AMERICAS = {
    "bobcat", "coyote", "raccoon", "virginia_opossum", "deer", "rabbits_and_hares", "striped_skunk",
}


class HabitatModel:
    def __init__(self, species: pd.DataFrame, occurrences: pd.DataFrame | None = None):
        self.sp = species.set_index("species_id")
        self.occ = occurrences
        if occurrences is not None and "species_id" not in occurrences.columns and "scientificName" in occurrences.columns:
            lut = {r.scientific_name.lower(): sid for sid, r in self.sp.iterrows()}
            occurrences["species_id"] = occurrences["scientificName"].str.lower().str.split().str[:2].str.join(" ").map(lut)

    @classmethod
    def from_dir(cls, data_dir: Path) -> "HabitatModel":
        sp = pd.read_csv(data_dir / "species_reference.csv")
        occ_path = data_dir / "occurrences.csv"
        occ = pd.read_csv(occ_path) if occ_path.exists() else None
        return cls(sp, occ)

    def assess(self, species_id: str, elevation: float | None, habitat: str | None,
               when: pd.Timestamp | None, lat: float | None = None, lon: float | None = None) -> Plausibility:
        is_nilgiri = lat is not None and lon is not None and not pd.isna(lat) and not pd.isna(lon) and (10.5 <= float(lat) <= 12.2) and (75.8 <= float(lon) <= 77.5)
        if species_id not in self.sp.index:
            if is_nilgiri and species_id in NON_NILGIRI_AMERICAS:
                return Plausibility(
                    0.25,
                    {"geography": 0.25},
                    [f"Geographic check: {species_id.replace('_', ' ').title()} is native to the Americas and ecologically unexpected in the Nilgiris (Western Ghats) — soft outlier warning only."],
                    metadata_provided=True,
                )
            if elevation is None and not habitat and when is None and lat is None:
                return Plausibility(None, {}, ["No site, habitat, or timestamp provided; verdict relies strictly on visual/acoustic evidence."], metadata_provided=False)
            return Plausibility(0.5, {}, ["No local ecological profile for this taxon; visual evidence prioritized."], metadata_provided=True)
        r = self.sp.loc[species_id]
        checks, notes = {}, []
        name = r.common_name
        if is_nilgiri and species_id in NON_NILGIRI_AMERICAS:
            checks["geography"] = 0.25
            notes.append(f"Geographic check: {name} is native to North America and unexpected in the Nilgiris.")
        if elevation is not None and not pd.isna(elevation):
            lo, hi = float(r.elev_min_m), float(r.elev_max_m)
            if lo <= elevation <= hi:
                checks["elevation"] = 1.0
                notes.append(f"{name} occurs at {lo:.0f}-{hi:.0f} m; this site is {elevation:.0f} m (inside range).")
            else:
                gap = lo - elevation if elevation < lo else elevation - hi
                checks["elevation"] = float(np.exp(-gap / 250))
                notes.append(f"{name} is known from {lo:.0f}-{hi:.0f} m but this site is {elevation:.0f} m ({gap:.0f} m outside range).")
        if habitat:
            habs = str(r.habitats).split(";")
            ok = habitat in habs
            checks["habitat"] = 1.0 if ok else 0.35
            notes.append(f"Habitat '{habitat}' {'matches' if ok else 'is not among'} its typical habitats ({', '.join(habs)}).")
        if when is not None and not pd.isna(when):
            act = str(r.activity)
            ok = when.hour in ACTIVITY_HOURS.get(act, set(range(24)))
            checks["time_of_day"] = 1.0 if ok else 0.4
            notes.append(f"Recorded at {when:%H:%M}; species is {act}" + ("." if ok else " - unusual time of activity."))
            mo = _months(r.active_months)
            ok_m = when.month in mo
            checks["season"] = 1.0 if ok_m else 0.6
            if not ok_m:
                notes.append(f"Month {when:%b} is outside its usual calling/active season.")
        if self.occ is not None and lat is not None and not pd.isna(lat):
            o = self.occ[self.occ.species_id == species_id]
            if len(o):
                d = float(haversine_km(lat, lon, o.decimalLatitude.values, o.decimalLongitude.values).min())
                checks["occurrence_records"] = float(np.clip(np.exp(-max(0, d - 5) / 40), 0.2, 1))
                notes.append(f"Nearest occurrence record is {d:.1f} km away ({len(o)} records in reference set).")
            else:
                checks["occurrence_records"] = 0.5
                notes.append("No occurrence records for this species in the reference set.")
        if not checks:
            return Plausibility(None, {}, ["No site, habitat, or timestamp provided; verdict relies strictly on visual/acoustic evidence."], metadata_provided=False)
        w = {"elevation": 1.5, "habitat": 1.0, "time_of_day": 0.8, "season": 0.5, "occurrence_records": 1.0}
        score = float(np.exp(sum(w[k] * np.log(max(v, 1e-3)) for k, v in checks.items()) / sum(w[k] for k in checks)))
        return Plausibility(score, checks, notes, metadata_provided=True)

    def species_categories(self) -> dict[str, str]:
        return {str(sid): taxon_to_category(r.get("taxon")) for sid, r in self.sp.iterrows()}

    def candidates_without_reference(self, elevation, habitat, when, modality: str) -> list[dict]:
        """Species plausible here but missing from the reference library: suspects for new leads."""
        out = []
        for sid, r in self.sp.iterrows():
            if bool(r.get("in_reference_library", True)) or modality not in str(r.modalities):
                continue
            p = self.assess(sid, elevation, habitat, when)
            if p.score > 0.5:
                out.append({"species_id": sid, "common_name": r.common_name, "scientific_name": r.scientific_name,
                            "plausibility": round(p.score, 2), "iucn": r.iucn})
        return sorted(out, key=lambda d: -d["plausibility"])

    def iucn(self, species_id: str) -> str:
        return str(self.sp.loc[species_id, "iucn"]) if species_id in self.sp.index else "NE"

    def common(self, species_id: str) -> str:
        return str(self.sp.loc[species_id, "common_name"]) if species_id in self.sp.index else species_id

    def scientific(self, species_id: str) -> str:
        return str(self.sp.loc[species_id, "scientific_name"]) if species_id in self.sp.index else ""
