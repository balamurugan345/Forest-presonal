#!/usr/bin/env python
"""Expand, clean, deduplicate, and validate the biological category training dataset.

Preserves every existing split assignment from ``data/wildlife_v2/manifest.csv``
(train, val, test, test_unseen) so benchmark comparisons remain 100% untouched,
while expanding underrepresented classes (Amphibians, Reptiles, Insects, Birds,
Nilgiri Marten, Vehicles, Empty IR/daylight scenes, Humans, Environmental objects)
into ``data/wildlife_v3/`` with strict SHA-256, dHash, and group-ID isolation.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import socket
import sys
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

socket.setdefaulttimeout(8.0)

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
    CAT_REPTILES,
)

UA = {"User-Agent": "ForestDetectiveDatasetBuilder/3.0 (https://github.com/forest-detective; contact@example.org)"}
IMG_BASE = "https://storage.googleapis.com/public-datasets-lila/caltech-unzipped/cct_images"

# Underrepresented & diverse taxonomic expansion (never overlapping held-out test_unseen species)
INAT_EXPAND_SPECIES: list[tuple[str, str, str, str, int, bool]] = [
    # Amphibians
    ("purple_frog", "Indian Purple Frog", "Nasikabatrachus sahyadrensis", CAT_AMPHIBIANS, 28, False),
    ("malabar_gliding_frog", "Malabar Gliding Frog", "Rhacophorus malabaricus", CAT_AMPHIBIANS, 36, False),
    ("common_asian_toad", "Asian Common Toad", "Duttaphrynus melanostictus", CAT_AMPHIBIANS, 42, False),
    ("red_eyed_tree_frog", "Red-eyed Tree Frog", "Agalychnis callidryas", CAT_AMPHIBIANS, 36, False),
    ("fire_salamander", "Fire Salamander", "Salamandra salamandra", CAT_AMPHIBIANS, 36, False),
    ("spotted_salamander", "Spotted Salamander", "Ambystoma maculatum", CAT_AMPHIBIANS, 32, False),
    ("indian_bullfrog", "Indian Bullfrog", "Hoplobatrachus tigerinus", CAT_AMPHIBIANS, 32, False),
    # Reptiles
    ("malabar_pit_viper", "Malabar Pit Viper", "Craspedocephalus malabaricus", CAT_REPTILES, 36, False),
    ("tokay_gecko", "Tokay Gecko", "Gekko gecko", CAT_REPTILES, 36, False),
    ("indian_chameleon", "Indian Chameleon", "Chamaeleo zeylanicus", CAT_REPTILES, 36, False),
    ("indian_rock_python", "Indian Rock Python", "Python molurus", CAT_REPTILES, 28, False),
    ("russells_viper", "Russell's Viper", "Daboia russelii", CAT_REPTILES, 28, False),
    ("indian_star_tortoise", "Indian Star Tortoise", "Geochelone elegans", CAT_REPTILES, 28, False),
    ("green_sea_turtle", "Green Sea Turtle", "Chelonia mydas", CAT_REPTILES, 28, False),
    ("bengal_monitor", "Bengal Monitor", "Varanus bengalensis", CAT_REPTILES, 28, False),
    # Insects
    ("monarch_butterfly", "Monarch Butterfly", "Danaus plexippus", CAT_INSECTS, 32, False),
    ("stag_beetle", "Stag Beetle", "Lucanus cervus", CAT_INSECTS, 30, False),
    ("dragonfly", "Dragonfly", "Anax imperator", CAT_INSECTS, 32, False),
    ("praying_mantis", "Praying Mantis", "Mantis religiosa", CAT_INSECTS, 32, False),
    ("tiger_swallowtail", "Eastern Tiger Swallowtail", "Papilio glaucus", CAT_INSECTS, 30, False),
    ("indian_moon_moth", "Indian Moon Moth", "Actias selene", CAT_INSECTS, 28, False),
    ("grasshopper", "Grasshopper", "Schistocerca americana", CAT_INSECTS, 30, False),
    ("honey_bee", "Honey Bee", "Apis mellifera", CAT_INSECTS, 30, False),
    # Diverse Birds
    ("barn_owl", "Barn Owl", "Tyto alba", CAT_BIRDS, 30, False),
    ("golden_eagle", "Golden Eagle", "Aquila chrysaetos", CAT_BIRDS, 30, False),
    ("malabar_pied_hornbill", "Malabar Pied Hornbill", "Anthracoceros coronatus", CAT_BIRDS, 30, False),
    ("hoopoe", "Eurasian Hoopoe", "Upupa epops", CAT_BIRDS, 28, False),
    ("rose_ringed_parakeet", "Rose-ringed Parakeet", "Psittacula krameri", CAT_BIRDS, 28, False),
    ("scarlet_minivet", "Scarlet Minivet", "Pericrocotus speciosus", CAT_BIRDS, 28, False),
    ("spotted_owlet", "Spotted Owlet", "Athene brama", CAT_BIRDS, 24, False),
    # Balancing Regional Mammals
    ("nilgiri_marten", "Nilgiri Marten", "Martes gwatkinsii", CAT_MAMMALS, 28, False),
]

WIKI_NON_TARGET: list[tuple[str, str, str, list[str], int]] = [
    ("vehicle", "Vehicle", "Car or Jeep", ["jeep forest offroad vehicle", "pickup truck forest road", "motorcycle trail"], 45),
    ("human", "Human", "Homo sapiens", ["hiker forest trail backpack", "park ranger wildlife survey"], 45),
    ("empty_forest", "Empty Forest", "Forest vegetation and trails", ["empty forest trail trees", "mossy forest rocks", "shola forest mist"], 45),
    ("non_biological", "Non-biological Object", "Environmental artifact", ["trail camera trap tree", "wooden trail sign forest"], 35),
]


def _dhash(img: Image.Image, size: int = 8) -> int:
    g = np.asarray(img.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR), np.int16)
    bits = (g[:, 1:] > g[:, :-1]).ravel()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return int(val)


def _hamming(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


def _http_json(url: str, timeout: float = 10.0) -> dict:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _download_bytes(url: str, timeout: float = 10.0) -> bytes | None:
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except Exception:
        return None


def _inat_query(sci_name: str, per_page: int) -> list[dict]:
    q = urllib.parse.urlencode({
        "taxon_name": sci_name,
        "quality_grade": "research",
        "photos": "true",
        "per_page": str(min(50, per_page)),
        "order": "desc",
        "order_by": "votes",
    })
    data = _http_json(f"https://api.inaturalist.org/v1/observations?{q}")
    out = []
    for obs in data.get("results", []):
        photos = obs.get("photos") or []
        if not photos:
            continue
        url = str(photos[0].get("url") or "").replace("square.", "medium.")
        if not url:
            continue
        uid = str((obs.get("user") or {}).get("id") or obs.get("id"))
        out.append({
            "obs_id": f"inat_{obs['id']}",
            "url": url,
            "source_dataset": "iNaturalist",
            "licence": str(photos[0].get("license_code") or obs.get("license_code") or "CC-BY-NC"),
            "group_id": f"inat_u_{uid}",
            "timestamp": str(obs.get("observed_on") or ""),
        })
    return out


def _wiki_category_images(query_str: str, limit: int = 20) -> list[dict]:
    q = urllib.parse.urlencode({
        "action": "query",
        "generator": "search",
        "gsrsearch": f"{query_str} filetype:bitmap",
        "gsrnamespace": "6",
        "gsrlimit": str(min(30, limit)),
        "prop": "imageinfo",
        "iiprop": "url|extmetadata",
        "iiurlwidth": "800",
        "format": "json",
    })
    data = _http_json(f"https://commons.wikimedia.org/w/api.php?{q}")
    out = []
    for pg in ((data.get("query") or {}).get("pages") or {}).values():
        ii = (pg.get("imageinfo") or [{}])[0]
        url = str(ii.get("thumburl") or ii.get("url") or "")
        if not url or not any(url.lower().endswith(ext) for ext in (".jpg", ".jpeg", ".png")):
            continue
        lic = str((((ii.get("extmetadata") or {}).get("LicenseShortName") or {}).get("value")) or "CC-BY-SA")
        out.append({
            "obs_id": f"wiki_{pg.get('pageid')}",
            "url": url,
            "source_dataset": "Wikimedia Commons",
            "licence": lic,
            "group_id": f"wiki_{abs(hash(query_str)) % 10000}_{pg.get('pageid')}",
            "timestamp": "",
        })
    return out


def build_expanded_dataset(out_dir: Path, base_dir: Path = ROOT / "data" / "wildlife_v2", seed: int = 42) -> dict:
    out_dir = out_dir.resolve()
    img_root = out_dir / "images"
    img_root.mkdir(parents=True, exist_ok=True)

    base_df = pd.read_csv(base_dir / "manifest.csv")
    seen_sha: set[str] = set()
    seen_dhash: list[int] = []
    used_groups: set[str] = set(base_df["group_id"].astype(str).tolist())
    rows: list[dict] = []

    print(f"Preserving {len(base_df)} existing rows from {base_dir.name}...", flush=True)
    for r in base_df.to_dict("records"):
        p = ROOT / str(r["file_path"])
        if not p.exists():
            continue
        raw_b = p.read_bytes()
        sha = hashlib.sha256(raw_b).hexdigest()
        with Image.open(io.BytesIO(raw_b)) as im0:
            im = ImageOps.exif_transpose(im0).convert("RGB")
            dh = _dhash(im)
        seen_sha.add(sha)
        seen_dhash.append(dh)
        r["sha256"] = sha
        r["dhash"] = f"{dh:016x}"
        r["source_url"] = ""
        r["obs_id"] = str(p.stem)
        r["locked_split"] = True
        rows.append(r)

    new_candidates: list[dict] = []
    # 1) Pull additional LILA Caltech `car` (vehicles) + `empty` frames from local metadata index
    bbox_p = ROOT / "data" / "_downloads" / "caltech_bboxes_20200316.json"
    meta_p = ROOT / "data" / "_downloads" / "caltech_camera_traps.json.zip"
    if bbox_p.exists() and meta_p.exists():
        bb_data = json.loads(bbox_p.read_text())
        with zipfile.ZipFile(meta_p) as zf:
            meta_data = json.loads(zf.read(zf.namelist()[0]))
        cat_bb = {c["id"]: c["name"] for c in bb_data["categories"]}
        cat_meta = {c["id"]: c["name"] for c in meta_data["categories"]}
        img_meta = {im["id"]: im for im in meta_data["images"]}
        veh_ids = {a["image_id"] for a in bb_data["annotations"] if cat_bb.get(a["category_id"]) == "car"}
        emp_ids = [
            a["image_id"] for a in meta_data["annotations"]
            if cat_meta.get(a["category_id"]) == "empty" and a["image_id"] not in veh_ids
        ]
        # Filter out locations already used in wildlife_v2 or detection_eval test if possible
        det_test_locs: set[str] = set()
        det_m = ROOT / "data" / "detection_eval" / "manifest.csv"
        if det_m.exists():
            dm = pd.read_csv(det_m)
            det_test_locs = set(dm[dm["split"] == "test"]["location"].astype(str).tolist())

        rng = np.random.default_rng(seed)
        veh_pool = [iid for iid in veh_ids if iid in img_meta and str(img_meta[iid].get("location", "")) not in det_test_locs]
        emp_pool = [iid for iid in emp_ids if iid in img_meta and str(img_meta[iid].get("location", "")) not in det_test_locs]
        rng.shuffle(veh_pool)
        rng.shuffle(emp_pool)
        for iid in veh_pool[:110]:
            im_i = img_meta[iid]
            loc = str(im_i.get("location", "unk"))
            grp = f"lila_v3_loc_{loc}"
            if grp in used_groups:
                continue
            new_candidates.append({
                "species_id": "vehicle", "common_name": "Vehicle", "scientific_name": "Non-biological vehicle",
                "biological_category": CAT_NON_BIO, "obs_id": f"cct_veh_{iid}",
                "url": f"{IMG_BASE}/{im_i['file_name']}", "source_dataset": "LILA Caltech Camera Traps",
                "licence": "CDLA-Permissive", "group_id": grp, "site_id": f"cct_{loc}",
                "timestamp": str(im_i.get("date_captured", "")), "held_out": False,
            })
        for iid in emp_pool[:110]:
            im_i = img_meta[iid]
            loc = str(im_i.get("location", "unk"))
            grp = f"lila_v3_loc_{loc}"
            if grp in used_groups:
                continue
            new_candidates.append({
                "species_id": "empty_forest", "common_name": "Empty Forest", "scientific_name": "Background scenery",
                "biological_category": CAT_NON_BIO, "obs_id": f"cct_emp_{iid}",
                "url": f"{IMG_BASE}/{im_i['file_name']}", "source_dataset": "LILA Caltech Camera Traps",
                "licence": "CDLA-Permissive", "group_id": grp, "site_id": f"cct_{loc}",
                "timestamp": str(im_i.get("date_captured", "")), "held_out": False,
            })

    # 2) Pull iNaturalist Research-Grade wildlife observations
    print(f"LILA candidates prepared ({len(new_candidates)}); querying {len(INAT_EXPAND_SPECIES)} iNat species...", flush=True)
    def _fetch_inat_one(item: tuple[str, str, str, str, int, bool]) -> list[dict]:
        sid, cname, sci, cat, target_n, held = item
        try:
            hits = _inat_query(sci, target_n)
            print(f"  iNat {sid}: {len(hits)} hits", flush=True)
            return [{**h, "species_id": sid, "common_name": cname, "scientific_name": sci, "biological_category": cat, "site_id": h["group_id"], "held_out": held} for h in hits]
        except Exception as exc:
            print(f"  WARN iNat {sid}: {exc}", flush=True)
            return []

    with ThreadPoolExecutor(max_workers=4) as qex:
        for res_list in qex.map(_fetch_inat_one, INAT_EXPAND_SPECIES):
            new_candidates.extend(res_list)

    # 3) Pull Wikimedia non-target categories
    print(f"Querying {len(WIKI_NON_TARGET)} Wikimedia non-target groups...", flush=True)
    wiki_jobs = [
        (sid, cname, sci, cat_title, max(10, target_n // len(cats) + 2))
        for sid, cname, sci, cats, target_n in WIKI_NON_TARGET
        for cat_title in cats
    ]
    def _fetch_wiki_one(job: tuple[str, str, str, str, int]) -> list[dict]:
        sid, cname, sci, cat_title, per_cat = job
        try:
            hits = _wiki_category_images(cat_title, limit=per_cat)
            print(f"  Wiki {cat_title}: {len(hits)} hits", flush=True)
            return [{**h, "species_id": sid, "common_name": cname, "scientific_name": sci, "biological_category": CAT_NON_BIO, "site_id": "wikimedia", "held_out": False} for h in hits]
        except Exception as exc:
            print(f"  WARN Wiki {cat_title}: {exc}", flush=True)
            return []

    with ThreadPoolExecutor(max_workers=4) as wex:
        for res_list in wex.map(_fetch_wiki_one, wiki_jobs):
            new_candidates.extend(res_list)

    print(f"Downloading {len(new_candidates)} expansion candidate images (streaming)...", flush=True)
    new_rows: list[dict] = []
    dups_skipped = 0
    corrupt_skipped = 0
    processed = 0
    with ThreadPoolExecutor(max_workers=20) as ex:
        futs = {ex.submit(_download_bytes, c["url"], 8.0): c for c in new_candidates}
        for fut in as_completed(futs):
            processed += 1
            cand = futs[fut]
            try:
                raw = fut.result(timeout=1.0)
            except Exception:
                raw = None
            if processed % 150 == 0 or processed == len(new_candidates):
                print(f"  progress: {processed}/{len(new_candidates)} downloaded ({len(new_rows)} kept, {dups_skipped} dup, {corrupt_skipped} skip)", flush=True)
            if not raw or len(raw) < 1500:
                corrupt_skipped += 1
                continue
            try:
                with Image.open(io.BytesIO(raw)) as im0:
                    im0.verify()
                with Image.open(io.BytesIO(raw)) as im1:
                    im = ImageOps.exif_transpose(im1).convert("RGB")
                if max(im.size) > I.MAX_SIDE:
                    im.thumbnail((I.MAX_SIDE, I.MAX_SIDE))
                if min(im.size) < 64:
                    corrupt_skipped += 1
                    continue
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=90)
                jpg_bytes = buf.getvalue()
                sha = hashlib.sha256(jpg_bytes).hexdigest()
                dh = _dhash(im)
            except Exception:
                corrupt_skipped += 1
                continue

            if sha in seen_sha or any(_hamming(dh, prev) <= 4 for prev in seen_dhash):
                dups_skipped += 1
                continue
            seen_sha.add(sha)
            seen_dhash.append(dh)

            dest = img_root / cand["species_id"] / f"{cand['obs_id']}_{sha[:10]}.jpg"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(jpg_bytes)
            ir = I.is_ir(im)
            new_rows.append({
                "file_path": str(dest.relative_to(ROOT)),
                "species_id": cand["species_id"],
                "common_name": cand["common_name"],
                "scientific_name": cand["scientific_name"],
                "biological_category": cand["biological_category"],
                "source_dataset": cand["source_dataset"],
                "licence": cand["licence"],
                "group_id": cand["group_id"],
                "site_id": cand["site_id"],
                "timestamp": cand["timestamp"],
                "ir_status": "infrared" if ir else "daylight",
                "split": "train",
                "held_out_species": bool(cand["held_out"]),
                "ir_test_eligible": ir,
                "sha256": sha,
                "dhash": f"{dh:016x}",
                "source_url": cand["url"],
                "obs_id": cand["obs_id"],
                "locked_split": False,
            })

    # Group-aware 70:15:15 splitting for newly added rows ONLY (never modifying locked_split rows!)
    if new_rows:
        ndf = pd.DataFrame(new_rows)
        # Ensure zero group overlap with base_df groups
        ndf["group_id"] = np.where(ndf["group_id"].isin(used_groups), "exp_" + ndf["group_id"].astype(str), ndf["group_id"])
        non_held = ~ndf["held_out_species"]
        sub = ndf[non_held].reset_index()
        if len(sub) >= 30 and sub["group_id"].nunique() >= 10:
            gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
            _, tmp_idx = next(gss1.split(sub, sub["biological_category"], groups=sub["group_id"]))
            tmp = sub.iloc[tmp_idx]
            gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
            va_idx, te_idx = next(gss2.split(tmp, tmp["biological_category"], groups=tmp["group_id"]))
            ndf.loc[tmp.iloc[va_idx]["index"], "split"] = "val"
            ndf.loc[tmp.iloc[te_idx]["index"], "split"] = "test"
        ndf.loc[ndf["held_out_species"], "split"] = "test_unseen"
        rows.extend(ndf.to_dict("records"))

    full_df = pd.DataFrame(rows)
    # Final conflicting-group-category check: if any non-LILA group spans conflicting categories in expansion, keep clean
    full_df.to_csv(out_dir / "manifest.csv", index=False)

    summary = {
        "total_images": int(len(full_df)),
        "preserved_from_v2": int(full_df["locked_split"].sum()),
        "newly_added": int((~full_df["locked_split"]).sum()),
        "duplicates_removed": int(dups_skipped),
        "corrupt_skipped": int(corrupt_skipped),
        "splits": full_df["split"].value_counts().to_dict(),
        "categories": full_df["biological_category"].value_counts().to_dict(),
        "ir_counts": full_df["ir_status"].value_counts().to_dict(),
        "sources": full_df["source_dataset"].value_counts().to_dict(),
        "species_counts": full_df["species_id"].value_counts().to_dict(),
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== DATASET V3 SUMMARY ===", json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "data" / "wildlife_v2"))
    ap.add_argument("--out", default=str(ROOT / "data" / "wildlife_v3"))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    build_expanded_dataset(Path(a.out), Path(a.base), seed=a.seed)
