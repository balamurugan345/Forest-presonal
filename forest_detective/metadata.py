"""Metadata cleaning and integration across independent sources.

Handles the usual field-data problems: inconsistent column names, mixed timestamp
formats, site-name variants, missing GPS, temperatures with units, duplicate
uploads, missing modality and inconsistent species annotations. Every fix is
counted in a cleaning report shown on the dashboard.
"""
from __future__ import annotations

import re
from difflib import get_close_matches

import numpy as np
import pandas as pd

COLUMN_ALIASES = {
    "file": ["file", "file_name", "filename", "path", "filepath", "media", "recording"],
    "site": ["site", "site_id", "location", "station", "deployment"],
    "timestamp": ["timestamp", "recorded_at", "datetime", "date_time", "time", "date"],
    "lat": ["lat", "latitude", "decimallatitude", "y"],
    "lon": ["lon", "lng", "long", "longitude", "decimallongitude", "x"],
    "temp_c": ["temp", "temperature", "temp_c", "air_temp"],
    "modality": ["modality", "type", "media_type"],
    "annotator_label": ["annotator_label", "label", "species", "annotation", "observer_label"],
    "device": ["device", "device_id", "recorder", "camera"],
}


def _snake(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).strip().lower()).strip("_")


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    ren = {}
    for col in df.columns:
        sc = _snake(col)
        for canon, al in COLUMN_ALIASES.items():
            if sc in al and canon not in ren.values():
                ren[col] = canon
                break
    return df.rename(columns=ren)


def parse_temp(v) -> float:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    s = str(v).strip().lower().replace("°", "")
    m = re.match(r"^(-?\d+(?:\.\d+)?)\s*([cf])?$", s)
    if not m:
        return np.nan
    x = float(m.group(1))
    if m.group(2) == "f" or (m.group(2) is None and x > 45):
        x = (x - 32) * 5 / 9
    return round(x, 1)


def resolve_site(raw, sites: pd.DataFrame) -> str | None:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    s = _snake(raw).replace("_", "")
    ids = {_snake(i).replace("_", ""): i for i in sites.site_id}
    if s in ids:
        return ids[s]
    names = {_snake(n).replace("_", ""): i for n, i in zip(sites.site_name, sites.site_id)}
    for key, sid in names.items():
        if s and (s in key or key.startswith(s) or s.startswith(key.split("np")[0][:6])):
            return sid
    m = get_close_matches(s, list(names), n=1, cutoff=0.6)
    return names[m[0]] if m else None


def nearest_site(lat, lon, sites: pd.DataFrame, max_km=5.0) -> str | None:
    if pd.isna(lat) or pd.isna(lon):
        return None
    d = haversine_km(lat, lon, sites.lat.values, sites.lon.values)
    i = int(np.argmin(d))
    return sites.site_id.iloc[i] if d[i] <= max_km else None


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def species_lookup(species: pd.DataFrame) -> dict[str, str]:
    """Map every known spelling (id, common, scientific, aliases) to a canonical id."""
    lut = {}
    for _, r in species.iterrows():
        names = [r.species_id, r.common_name, r.scientific_name] + str(r.get("aliases", "") or "").split(";")
        for n in names:
            if n and str(n) != "nan":
                lut[_snake(n)] = r.species_id
    return lut


UNCERTAIN = {"unknown_call", "unidentified", "unknown", "insect", "noise", "empty", "nothing", "false_trigger"}


def normalise_label(raw, lut: dict[str, str]) -> tuple[str | None, bool]:
    """Return (canonical species id or tag, was_uncertain)."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)) or str(raw).strip() == "":
        return None, False
    s = str(raw)
    uncertain = "?" in s
    k = _snake(s)
    if not k:
        return "uncertain", True
    if k in lut:
        return lut[k], uncertain
    if k in UNCERTAIN:
        return k, True
    m = get_close_matches(k, list(lut), n=1, cutoff=0.8)
    return (lut[m[0]], True) if m else (k, True)


def parse_timestamps(raw: pd.Series) -> pd.Series:
    """ISO-like strings (YYYY-MM-DD...) are parsed year-first; everything else day-first (Indian convention)."""
    s = raw.astype(str).str.strip()
    iso = s.str.match(r"^\d{4}-\d{2}-\d{2}")
    out = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns]")
    if iso.any():
        out[iso] = pd.to_datetime(s[iso].str.replace("T", " "), format="mixed", errors="coerce")
    if (~iso).any():
        out[~iso] = pd.to_datetime(s[~iso], format="mixed", dayfirst=True, errors="coerce")
    return out


def clean_observations(raw: pd.DataFrame, sites: pd.DataFrame, species: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    report: dict[str, int | str] = {"rows_in": int(len(raw))}
    df = standardise_columns(raw.copy())
    for c in COLUMN_ALIASES:
        if c not in df.columns:
            df[c] = np.nan

    n0 = len(df)
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset=["file"], keep="first")
    report["duplicates_removed"] = int(n0 - len(df))

    ts = parse_timestamps(df["timestamp"])
    report["timestamps_unparseable"] = int(ts.isna().sum())
    df["timestamp"] = ts

    resolved = df["site"].map(lambda v: resolve_site(v, sites))
    report["site_names_normalised"] = int((resolved.notna() & (resolved != df["site"])).sum())
    dev = df["device"].astype(str).str.extract(r"(S\d+)", expand=False)
    resolved = resolved.fillna(dev)
    by_gps = df.apply(lambda r: nearest_site(r.lat, r.lon, sites), axis=1)
    report["sites_from_gps_or_device"] = int(df["site"].isna().sum())
    df["site"] = resolved.fillna(by_gps)

    sl = sites.set_index("site_id")
    miss = df["lat"].isna() | df["lon"].isna()
    report["gps_imputed_from_site"] = int(miss.sum())
    df.loc[miss, "lat"] = df.loc[miss, "site"].map(sl["lat"])
    df.loc[miss, "lon"] = df.loc[miss, "site"].map(sl["lon"])


    df["temp_c"] = df["temp_c"].map(parse_temp)
    report["temperature_missing"] = int(df["temp_c"].isna().sum())
    df["hour"] = df["timestamp"].dt.hour
    df["night"] = (df["hour"] >= 19) | (df["hour"] < 6)
    df["temp_c"] = df.groupby(["site", "night"])["temp_c"].transform(lambda s: s.fillna(s.median()))
    df["temp_c"] = df["temp_c"].fillna(df["temp_c"].median())


    ext = df["file"].astype(str).str.lower().str.extract(r"\.([a-z0-9]+)$", expand=False)
    inferred = np.where(ext.isin(["wav", "flac", "ogg", "mp3"]), "audio", np.where(ext.isin(["jpg", "jpeg", "png"]), "image", None))
    report["modality_inferred"] = int((df["modality"].fillna("") != inferred).sum())
    df["modality"] = inferred

    lut = species_lookup(species)
    norm = df["annotator_label"].map(lambda v: normalise_label(v, lut))
    df["annotator_species"] = norm.map(lambda t: t[0])
    df["annotator_uncertain"] = norm.map(lambda t: t[1])
    has = df["annotator_label"].notna() & (df["annotator_label"].astype(str).str.strip() != "")
    report["annotations_present"] = int(has.sum())
    report["annotations_normalised"] = int((has & (df["annotator_species"] != df["annotator_label"])).sum())

    df["elevation_m"] = df["site"].map(sl["elevation_m"])
    df["habitat"] = df["site"].map(sl["habitat"])
    df["date"] = df["timestamp"].dt.date
    df["obs_id"] = df["file"].astype(str).str.replace(r"[^A-Za-z0-9]+", "_", regex=True)
    df = df.dropna(subset=["file"]).sort_values("timestamp").reset_index(drop=True)
    report["rows_out"] = int(len(df))
    return df, report


def group_cases(df: pd.DataFrame, window_minutes: float) -> pd.Series:
    """Observations at the same site within ``window_minutes`` form one case."""
    case_ids = pd.Series(index=df.index, dtype=object)
    n = 0
    for site, g in df.sort_values("timestamp").groupby("site", dropna=False):
        last = None
        cur = None
        for idx, t in g["timestamp"].items():
            if last is None or pd.isna(t) or pd.isna(last) or (t - last).total_seconds() > window_minutes * 60:
                n += 1
                cur = f"CASE-{n:04d}"
            case_ids[idx] = cur
            last = t
    return case_ids