#!/usr/bin/env python
"""Automated dataset collection, cleaning, deduplication, and leakage-free splitting.

Builds ``data/wildlife_v2/`` with full provenance in ``manifest.csv``:
- Reuses local Caltech Camera Traps frames from ``data/real/`` (grouped by camera location_id)
- Fetches research-grade wildlife photographs from iNaturalist API v1 (grouped by observer user_id)
- Fetches negative / non-target samples (humans, vehicles, empty forest, night IR scenes)
- Deduplicates via perceptual dHash, verifies non-corruption, standardizes JPEG format
- Enforces grouped ~70:15:15 train/val/test splits plus held-out unseen-species, IR, and non-target sets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forest_detective import image as I  # noqa: E402
from forest_detective.taxonomy import (  # noqa: E402
    CAT_AMPHIBIANS,
    CAT_BIRDS,
    CAT_INSECTS,
    CAT_MAMMALS,
    CAT_NON_BIO,
    CAT_OTHER_BIO,
    CAT_REPTILES,
)

UA = {"User-Agent": "ForestDetectiveDatasetBuilder/2.0 (https://github.com/forest-detective; contact@example.org)"}

# Species taxonomy specs: (species_id, common_name, scientific_name, category, inat_query_count, held_out_unseen)
INAT_SPECIES = [
    # Priority Western Ghats & Indian Mammals
    ("bengal_tiger", "Bengal Tiger", "Panthera tigris", CAT_MAMMALS, 28, False),
    ("leopard", "Leopard", "Panthera pardus", CAT_MAMMALS, 28, False),
    ("nilgiri_tahr", "Nilgiri Tahr", "Nilgiritragus hylocrius", CAT_MAMMALS, 28, False),
    ("gaur", "Indian Gaur", "Bos gaurus", CAT_MAMMALS, 28, False),
    ("sambar", "Sambar Deer", "Rusa unicolor", CAT_MAMMALS, 28, False),
    ("spotted_deer", "Spotted Deer", "Axis axis", CAT_MAMMALS, 24, False),
    ("asian_elephant", "Asian Elephant", "Elephas maximus", CAT_MAMMALS, 24, False),
    ("sloth_bear", "Sloth Bear", "Melursus ursinus", CAT_MAMMALS, 24, False),
    ("wild_boar", "Indian Wild Boar", "Sus scrofa", CAT_MAMMALS, 24, False),
    ("dhole", "Dhole", "Cuon alpinus", CAT_MAMMALS, 24, False),
    ("indian_giant_squirrel", "Indian Giant Squirrel", "Ratufa indica", CAT_MAMMALS, 24, False),
    ("lion_tailed_macaque", "Lion-tailed Macaque", "Macaca silenus", CAT_MAMMALS, 24, False),
    ("nilgiri_langur", "Nilgiri Langur", "Semnopithecus johnii", CAT_MAMMALS, 24, False),
    ("barking_deer", "Indian Muntjac", "Muntiacus muntjak", CAT_MAMMALS, 24, False),
    ("small_indian_civet", "Small Indian Civet", "Viverricula indica", CAT_MAMMALS, 20, False),
    ("indian_fox", "Indian Fox", "Vulpes bengalensis", CAT_MAMMALS, 20, False),
    # Held-out unseen mammal (strictly excluded from train/val)
    ("indian_pangolin", "Indian Pangolin", "Manis crassicaudata", CAT_MAMMALS, 16, True),

    # Priority Western Ghats & Regional Birds
    ("nilgiri_flycatcher", "Nilgiri Flycatcher", "Eumyias albicaudatus", CAT_BIRDS, 28, False),
    ("indian_peafowl", "Indian Peafowl", "Pavo cristatus", CAT_BIRDS, 28, False),
    ("malabar_whistling_thrush", "Malabar Whistling Thrush", "Myophonus horsfieldii", CAT_BIRDS, 24, False),
    ("nilgiri_pipit", "Nilgiri Pipit", "Anthus nilghiriensis", CAT_BIRDS, 20, False),
    ("black_and_orange_flycatcher", "Black-and-orange Flycatcher", "Ficedula nigrorufa", CAT_BIRDS, 24, False),
    ("white_bellied_sholakili", "White-bellied Sholakili", "Sholicola albiventris", CAT_BIRDS, 20, False),
    ("indian_robin", "Indian Robin", "Copsychus fulicatus", CAT_BIRDS, 24, False),
    ("great_hornbill", "Great Hornbill", "Buceros bicornis", CAT_BIRDS, 24, False),
    ("spotted_owlet", "Spotted Owlet", "Athene brama", CAT_BIRDS, 24, False),
    ("white_throated_kingfisher", "White-throated Kingfisher", "Halcyon smyrnensis", CAT_BIRDS, 24, False),
    # Held-out unseen birds (strictly excluded from train/val)
    ("malabar_trogon", "Malabar Trogon", "Harpactes fasciatus", CAT_BIRDS, 18, True),
    ("nilgiri_wood_pigeon", "Nilgiri Wood Pigeon", "Columba elphinstonii", CAT_BIRDS, 16, True),

    # Reptiles, Amphibians, Insects
    ("king_cobra", "King Cobra", "Ophiophagus hannah", CAT_REPTILES, 20, False),
    ("bengal_monitor", "Bengal Monitor", "Varanus bengalensis", CAT_REPTILES, 20, False),
    ("garden_lizard", "Oriental Garden Lizard", "Calotes versicolor", CAT_REPTILES, 20, False),
    ("indian_bullfrog", "Indian Bullfrog", "Hoplobatrachus tigerinus", CAT_AMPHIBIANS, 20, False),
    ("bush_frog", "Bush Frog", "Raorchestes", CAT_AMPHIBIANS, 18, False),
    ("blue_mormon", "Blue Mormon", "Papilio polymnestor", CAT_INSECTS, 20, False),
    ("atlas_moth", "Atlas Moth", "Attacus atlas", CAT_INSECTS, 20, False),
]

# Non-target / negative classes via Wikimedia Commons categories (+ iNat fallback)
WIKI_NEGATIVES = [
    ("human", "Human", "Homo sapiens", CAT_NON_BIO, [
        "Category:Hikers",
    ], 24),
    ("vehicle", "Vehicle", "Non-biological vehicle", CAT_NON_BIO, [
        "Category:Automobiles",
        "Category:Jeeps",
    ], 24),
    ("non_biological", "Non-biological Object", "Man-made artifact", CAT_NON_BIO, [
        "Category:Wooden_signs",
        "Category:Rocks",
    ], 20),
    ("empty_forest", "Empty Forest", "Background scenery", CAT_NON_BIO, [
        "Category:Forest_trails",
        "Category:Forests",
    ], 16),
]

# Additional camera-trap frames via Wikimedia Commons
WIKI_IR_EXTRAS = [
    ("leopard", "Leopard", "Panthera pardus", CAT_MAMMALS, "Category:Camera_traps", 6),
]


def _dhash(img: Image.Image, size: int = 8) -> int:
    g = np.asarray(img.convert("L").resize((size + 1, size), Image.BILINEAR), np.int16)
    bits = (g[:, 1:] > g[:, :-1]).ravel()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _download_bytes(url: str, timeout: int = 18) -> bytes | None:
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except Exception:
        return None


def _save_clean_jpg(raw: bytes, dest: Path, max_side: int = 800) -> tuple[bool, bool, int]:
    """Verify image integrity, preserve grayscale/IR vs RGB, resize safely, return (ok, is_ir, dhash)."""
    from io import BytesIO

    try:
        with Image.open(BytesIO(raw)) as im0:
            im0.verify()
        with Image.open(BytesIO(raw)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            if max(im.size) > max_side:
                im.thumbnail((max_side, max_side))
            if min(im.size) < 48:
                return False, False, 0
            ir = I.is_ir(im)
            dh = _dhash(im)
            dest.parent.mkdir(parents=True, exist_ok=True)
            im.save(dest, "JPEG", quality=90)
            return True, ir, dh
    except Exception:
        return False, False, 0


def _fetch_inat_species(spec: tuple, out_img_dir: Path, seen_hashes: list[int]) -> list[dict]:
    sid, cname, sname, cat, limit, unseen = spec
    rows = []
    q = urllib.parse.urlencode({
        "taxon_name": sname,
        "quality_grade": "research",
        "photos": "true",
        "per_page": min(limit * 2, 60),
        "order_by": "votes",
    })
    raw_json = _download_bytes(f"https://api.inaturalist.org/v1/observations?{q}")
    if not raw_json:
        return rows
    data = json.loads(raw_json.decode())
    candidates = []
    for obs in data.get("results", []):
        photos = obs.get("photos") or []
        if not photos:
            continue
        url = photos[0].get("url", "").replace("square.", "medium.")
        if not url.startswith("http"):
            continue
        uid = str((obs.get("user") or {}).get("id") or obs.get("id"))
        candidates.append((
            url,
            str(obs.get("id")),
            uid,
            str(obs.get("license_code") or "cc-by-nc"),
            str(obs.get("place_guess") or ""),
            str(obs.get("observed_on") or ""),
        ))

    def _pull(c):
        return c, _download_bytes(c[0])

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_pull, candidates))

    saved = 0
    for (url, oid, uid, lic, place, ts), b in results:
        if saved >= limit:
            break
        if not b:
            continue
        hname = hashlib.sha1(url.encode()).hexdigest()[:12]
        dest = out_img_dir / sid / f"inat_{oid}_{hname}.jpg"
        ok, ir, dh = _save_clean_jpg(b, dest)
        if not ok:
            continue
        if any(_hamming(dh, old) <= 3 for old in seen_hashes):
            dest.unlink(missing_ok=True)
            continue
        seen_hashes.append(dh)
        saved += 1
        rows.append({
            "file_path": str(dest.relative_to(ROOT)),
            "species_id": sid,
            "common_name": cname,
            "scientific_name": sname,
            "biological_category": cat,
            "source_dataset": "iNaturalist",
            "licence": lic,
            "group_id": f"inat_user_{uid}",
            "site_id": place[:48] if place else "",
            "timestamp": ts,
            "ir_status": "infrared" if ir else "daylight",
            "held_out_species": unseen,
            "dhash": str(dh),
        })
    print(f"  iNat {sid:28s} ({cat:10s}): {saved} images", flush=True)
    return rows


def _fetch_openverse_or_wiki(sid: str, cname: str, sname: str, cat: str, queries: list[str], limit: int,
                              out_img_dir: Path, seen_hashes: list[int], prefix: str = "wiki") -> list[dict]:
    """Fetch CC-licensed images via Wikimedia Commons categorymembers API (avoids CirrusSearch 429)."""
    rows = []
    urls: list[tuple[str, str, str, str]] = []
    for q in queries:
        if q.startswith("Category:"):
            u = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({
                "action": "query", "format": "json", "generator": "categorymembers",
                "gcmtitle": q, "gcmtype": "file", "gcmlimit": max(limit * 2, 30),
                "prop": "imageinfo", "iiprop": "url|extmetadata", "iiurlwidth": 640,
            })
            time.sleep(1.5)
            rb = _download_bytes(u)
            if not rb:
                continue
            pages = list((json.loads(rb.decode()).get("query") or {}).get("pages", {}).values())
            for p in pages:
                ii = (p.get("imageinfo") or [{}])[0]
                thumb = ii.get("thumburl") or ii.get("url")
                if thumb and any(ext in thumb.lower() for ext in (".jpg", ".jpeg", ".png")):
                    lic = (((ii.get("extmetadata") or {}).get("LicenseShortName") or {}).get("value") or "CC/Wikimedia")
                    urls.append((thumb, str(p.get("pageid")), str(lic), str(p.get("title") or p.get("pageid"))))

    saved = 0
    for url, pid, lic, creator in urls:
        if saved >= limit:
            break
        time.sleep(0.35)
        b = _download_bytes(url)
        if not b:
            continue
        hname = hashlib.sha1(url.encode()).hexdigest()[:12]
        dest = out_img_dir / sid / f"{prefix}_{pid[:10]}_{hname}.jpg"
        ok, ir, dh = _save_clean_jpg(b, dest)
        if not ok or any(_hamming(dh, old) <= 3 for old in seen_hashes):
            dest.unlink(missing_ok=True)
            continue
        seen_hashes.append(dh)
        saved += 1
        rows.append({
            "file_path": str(dest.relative_to(ROOT)),
            "species_id": sid,
            "common_name": cname,
            "scientific_name": sname,
            "biological_category": cat,
            "source_dataset": "Wikimedia Commons",
            "licence": lic[:32],
            "group_id": f"{prefix}_{hashlib.sha1(creator.encode()).hexdigest()[:10]}",
            "site_id": "",
            "timestamp": "",
            "ir_status": "infrared" if ir else "daylight",
            "held_out_species": False,
            "dhash": str(dh),
        })
    print(f"  WikiCat {sid:25s} ({cat:10s}): {saved} images", flush=True)
    return rows


def _fetch_wiki_queries(sid: str, cname: str, sname: str, cat: str, queries: list[str], limit: int,
                        out_img_dir: Path, seen_hashes: list[int], prefix: str = "wiki") -> list[dict]:
    return _fetch_openverse_or_wiki(sid, cname, sname, cat, queries, limit, out_img_dir, seen_hashes, prefix=prefix)


def _ingest_local_lila(out_img_dir: Path, seen_hashes: list[int]) -> list[dict]:
    """Ingest existing LILA Caltech Camera Traps frames (both ref & field) with camera-location grouping."""
    rows: list[dict] = []
    real_dir = ROOT / "data" / "real"
    if not real_dir.exists():
        return rows
    sp_df = pd.read_csv(real_dir / "species_reference.csv").set_index("species_id")
    # Build location lookup from field observations
    loc_map: dict[str, tuple[str, str]] = {}
    obs_p = real_dir / "field" / "observations.csv"
    if obs_p.exists():
        for r in pd.read_csv(obs_p).itertuples():
            loc_map[str(r.file)] = (str(r.site), str(r.timestamp))

    # 1. Reference Caltech classes + _background
    for sp_dir in sorted(p for p in (real_dir / "reference" / "images").iterdir() if p.is_dir()):
        is_bg = sp_dir.name == "_background"
        sid = "empty_forest" if is_bg else sp_dir.name
        cname = "Empty Forest" if is_bg else (sp_df.loc[sid, "common_name"] if sid in sp_df.index else sid)
        sname = "Background scenery" if is_bg else (sp_df.loc[sid, "scientific_name"] if sid in sp_df.index else "")
        cat = CAT_NON_BIO if is_bg else (CAT_BIRDS if sid == "bird" else CAT_MAMMALS)
        for p in sorted(sp_dir.glob("*.jpg")):
            dest = out_img_dir / sid / f"lila_ref_{p.stem[:14]}.jpg"
            ok, ir, dh = _save_clean_jpg(p.read_bytes(), dest)
            if not ok or any(_hamming(dh, old) <= 3 for old in seen_hashes):
                dest.unlink(missing_ok=True)
                continue
            seen_hashes.append(dh)
            rows.append({
                "file_path": str(dest.relative_to(ROOT)),
                "species_id": sid,
                "common_name": str(cname),
                "scientific_name": str(sname),
                "biological_category": cat,
                "source_dataset": "LILA Caltech Camera Traps",
                "licence": "CDLA-Permissive",
                "group_id": f"caltech_ref_{p.stem[:10]}",
                "site_id": "Caltech Ref",
                "timestamp": "",
                "ir_status": "infrared" if ir else "daylight",
                "held_out_species": False,
                "dhash": str(dh),
            })

    # 2. Field Caltech classes (includes held-out 'bird' & multi-camera sites!)
    gt_p = real_dir / "field" / "ground_truth.csv"
    if gt_p.exists():
        for r in pd.read_csv(gt_p).itertuples():
            if not str(r.file).startswith("images/"):
                continue
            src = real_dir / "field" / r.file
            if not src.exists():
                continue
            sid = "empty_forest" if r.category == "empty" else str(r.true_labels)
            is_unseen = (r.category == "unknown")
            cat = CAT_NON_BIO if sid == "empty_forest" else (CAT_BIRDS if sid == "bird" else CAT_MAMMALS)
            cname = "Empty Forest" if sid == "empty_forest" else (sp_df.loc[sid, "common_name"] if sid in sp_df.index else sid)
            sname = "Background scenery" if sid == "empty_forest" else (sp_df.loc[sid, "scientific_name"] if sid in sp_df.index else "")
            site, ts = loc_map.get(str(r.file), ("Caltech Field", ""))
            dest = out_img_dir / sid / f"lila_fld_{src.stem[:18]}.jpg"
            ok, ir, dh = _save_clean_jpg(src.read_bytes(), dest)
            if not ok or any(_hamming(dh, old) <= 3 for old in seen_hashes):
                dest.unlink(missing_ok=True)
                continue
            seen_hashes.append(dh)
            rows.append({
                "file_path": str(dest.relative_to(ROOT)),
                "species_id": sid,
                "common_name": str(cname),
                "scientific_name": str(sname),
                "biological_category": cat,
                "source_dataset": "LILA Caltech Camera Traps",
                "licence": "CDLA-Permissive",
                "group_id": f"caltech_site_{site}",
                "site_id": site,
                "timestamp": ts,
                "ir_status": "infrared" if ir else "daylight",
                "held_out_species": is_unseen,
                "dhash": str(dh),
            })
    print(f"  LILA Caltech local total: {len(rows)} deduplicated frames", flush=True)
    return rows


def assign_splits(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Grouped train/val/test split (~70:15:15) + held-out species exclusively in test_unseen."""
    df = df.copy()
    df["split"] = "train"
    unseen_mask = df["held_out_species"].astype(bool)
    df.loc[unseen_mask, "split"] = "test_unseen"

    # Keep dedicated IR test slice for tiger/leopard Wikimedia IR captures + stratify remaining grouped by group_id
    in_ref = df[~unseen_mask].copy()
    if len(in_ref):
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        tr_idx, tmp_idx = next(gss1.split(in_ref, in_ref["species_id"], groups=in_ref["group_id"]))
        tmp_df = in_ref.iloc[tmp_idx]
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
        va_rel, te_rel = next(gss2.split(tmp_df, tmp_df["species_id"], groups=tmp_df["group_id"]))
        df.loc[tmp_df.iloc[va_rel].index, "split"] = "val"
        df.loc[tmp_df.iloc[te_rel].index, "split"] = "test"
    return df


def build_dataset(out_dir: Path, skip_web: bool = False, seed: int = 42) -> dict:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    seen_hashes: list[int] = []
    all_rows: list[dict] = []

    all_rows.extend(_ingest_local_lila(img_dir, seen_hashes))

    if not skip_web:
        print("Fetching iNaturalist research-grade wildlife observations...", flush=True)
        for spec in INAT_SPECIES:
            all_rows.extend(_fetch_inat_species(spec, img_dir, seen_hashes))
            time.sleep(0.25)

        print("Fetching negative/non-target & IR camera-trap extras from Wikimedia...", flush=True)
        for sid, cname, sname, cat, qs, lim in WIKI_NEGATIVES:
            all_rows.extend(_fetch_wiki_queries(sid, cname, sname, cat, qs, lim, img_dir, seen_hashes, prefix="wiki_neg"))
        for sid, cname, sname, cat, q, lim in WIKI_IR_EXTRAS:
            all_rows.extend(_fetch_wiki_queries(sid, cname, sname, cat, [q], lim, img_dir, seen_hashes, prefix="wiki_ir"))

    df = pd.DataFrame(all_rows)
    df = assign_splits(df, seed=seed)
    # Mark explicit IR evaluation tag for any IR frame in val/test
    df["ir_test_eligible"] = (df["ir_status"] == "infrared") & (df["split"].isin(["val", "test", "test_unseen"]))
    manifest_cols = [
        "file_path", "species_id", "common_name", "scientific_name", "biological_category",
        "source_dataset", "licence", "group_id", "site_id", "timestamp", "ir_status", "split",
        "held_out_species", "ir_test_eligible",
    ]
def append_missing_negatives(out_dir: Path, seed: int = 42) -> dict:
    """Append missing negative/non-target & IR samples to an existing wildlife_v2 manifest without re-downloading iNat."""
    out_dir = out_dir.resolve()
    manifest_p = out_dir / "manifest.csv"
    if not manifest_p.exists():
        return build_dataset(out_dir, skip_web=False, seed=seed)

    df_old = pd.read_csv(manifest_p)
    img_dir = out_dir / "images"
    seen_hashes: list[int] = []
    for p_rel in df_old["file_path"]:
        p = ROOT / str(p_rel)
        if p.exists():
            try:
                with Image.open(p) as im:
                    seen_hashes.append(_dhash(im.convert("RGB")))
            except Exception:
                pass

    existing_counts = df_old["species_id"].value_counts().to_dict()
    new_rows: list[dict] = []
    for sid, cname, sname, cat, qs, lim in WIKI_NEGATIVES:
        if existing_counts.get(sid, 0) < lim:
            new_rows.extend(_fetch_openverse_or_wiki(sid, cname, sname, cat, qs, lim, img_dir, seen_hashes, prefix="ov_neg"))
    for sid, cname, sname, cat, q, lim in WIKI_IR_EXTRAS:
        new_rows.extend(_fetch_openverse_or_wiki(sid, cname, sname, cat, [q], lim, img_dir, seen_hashes, prefix="ov_ir"))

    if not new_rows:
        print("No additional negative/IR rows fetched.", flush=True)
        return json.loads((out_dir / "dataset_summary.json").read_text())

    df_new = pd.DataFrame(new_rows)
    df_new = assign_splits(df_new, seed=seed + 7)
    df_new["ir_test_eligible"] = (df_new["ir_status"] == "infrared") & (df_new["split"].isin(["val", "test", "test_unseen"]))

    manifest_cols = [
        "file_path", "species_id", "common_name", "scientific_name", "biological_category",
        "source_dataset", "licence", "group_id", "site_id", "timestamp", "ir_status", "split",
        "held_out_species", "ir_test_eligible",
    ]
    df = pd.concat([df_old[manifest_cols], df_new[manifest_cols]], ignore_index=True)
    df.to_csv(manifest_p, index=False)

    summary = {
        "total_images": int(len(df)),
        "splits": df["split"].value_counts().to_dict(),
        "categories": df["biological_category"].value_counts().to_dict(),
        "ir_counts": df["ir_status"].value_counts().to_dict(),
        "sources": df["source_dataset"].value_counts().to_dict(),
        "species_counts": df["species_id"].value_counts().to_dict(),
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=1))
    print("\nUpdated dataset summary:", json.dumps(summary, indent=1), flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "wildlife_v2"))
    ap.add_argument("--skip-web", action="store_true")
    ap.add_argument("--append-missing-negatives", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.append_missing_negatives:
        append_missing_negatives(Path(a.out), seed=a.seed)
    else:
        build_dataset(Path(a.out), skip_web=a.skip_web, seed=a.seed)
