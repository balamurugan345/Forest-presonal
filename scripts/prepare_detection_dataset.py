#!/usr/bin/env python
"""Prepare a real camera-trap object-detection benchmark dataset with ground-truth bounding boxes.

Sources (CDLA-Permissive / CC):
- LILA BC Caltech Camera Traps (`caltech_bboxes_20200316.json` + `caltech_images_20210113.json`):
  genuine human-annotated bounding boxes for `animal`, `car` (vehicle), multi-animal bursts,
  plus verified `empty` camera-trap scenes across both daylight and night infrared frames.
- Existing `data/wildlife_v2` non-target `human` test/val frames (grouped separately from species train).

Enforces strict camera-location + burst (`seq_id`) grouped splitting (~70:15:15) so no burst or
camera location leaks across splits.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forest_detective import detector as D  # noqa: E402
from forest_detective import image as I  # noqa: E402

BBOX_URL = "https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/labels/caltech_bboxes_20200316.json"
META_URL = "https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/labels/caltech_camera_traps.json.zip"
IMG_BASE = "https://storage.googleapis.com/public-datasets-lila/caltech-unzipped/cct_images"


def _download_cached(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    print(f"Downloading {url} -> {dest}...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "ForestDetective/2.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        dest.write_bytes(r.read())
    return dest


def _download_jpg(url: str) -> bytes | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ForestDetective/2.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.read()
    except Exception:
        return None


def build_detection_dataset(out_dir: Path, seed: int = 42) -> dict:
    out_dir = out_dir.resolve()
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    dl_dir = ROOT / "data" / "_downloads"

    bbox_p = _download_cached(BBOX_URL, dl_dir / "caltech_bboxes_20200316.json")
    meta_p = _download_cached(META_URL, dl_dir / "caltech_camera_traps.json.zip")

    bb_data = json.loads(bbox_p.read_text())
    with zipfile.ZipFile(meta_p) as zf:
        meta_data = json.loads(zf.read(zf.namelist()[0]))

    cat_map_bb = {c["id"]: c["name"] for c in bb_data["categories"]}
    cat_map_meta = {c["id"]: c["name"] for c in meta_data["categories"]}
    img_meta = {im["id"]: im for im in meta_data["images"]}
    img_bb = {im["id"]: im for im in bb_data["images"]}

    # Group bboxes by image_id
    anns_by_img: dict[str, list[dict]] = {}
    for a in bb_data["annotations"]:
        if "bbox" not in a:
            continue
        cname = cat_map_bb.get(a["category_id"], "")
        if cname == "empty":
            continue
        cls_std = "vehicle" if cname == "car" else ("person" if cname in ("person", "human") else "animal")
        anns_by_img.setdefault(a["image_id"], []).append({
            "class": cls_std,
            "orig_cat": cname,
            "bbox_xywh": [float(v) for v in a["bbox"]],
        })

    # Find empty frames & vehicles from meta_data
    meta_cat_by_img: dict[str, str] = {}
    for a in meta_data["annotations"]:
        meta_cat_by_img[a["image_id"]] = cat_map_meta.get(a["category_id"], "")

    rng = np.random.default_rng(seed)

    # Select balanced camera-trap frames with real ground-truth bboxes:
    # 1) Vehicles (`car` with real bboxes, prioritizing night/IR + diverse locations)
    veh_ids = [iid for iid, boxes in anns_by_img.items() if any(b["class"] == "vehicle" for b in boxes) and iid in img_meta]
    # 2) Multi-animal frames (>= 2 animal bboxes)
    multi_ids = [iid for iid, boxes in anns_by_img.items() if sum(1 for b in boxes if b["class"] == "animal") >= 2 and iid in img_meta]
    # 3) Single-animal frames across diverse locations & night hours
    an_ids = [iid for iid, boxes in anns_by_img.items() if len(boxes) == 1 and boxes[0]["class"] == "animal" and iid in img_meta]
    # 4) Empty frames (no bboxes in bb_data & labeled empty in meta_data)
    emp_ids = [iid for iid, cn in meta_cat_by_img.items() if cn == "empty" and iid not in anns_by_img and iid in img_meta]

    # Sample diversely by camera location & night/daylight
    def _sample_diverse(ids: list[str], target_n: int) -> list[str]:
        by_loc: dict[str, list[str]] = {}
        for iid in ids:
            loc = str(img_meta[iid].get("location", "unk"))
            by_loc.setdefault(loc, []).append(iid)
        picked: list[str] = []
        locs = list(by_loc.keys())
        rng.shuffle(locs)
        # Prefer night captures first inside each location cycle to ensure strong IR representation
        for loc in locs:
            by_loc[loc].sort(key=lambda i_: (0 if (str(img_meta[i_].get("date_captured", ""))[11:13] in {"19","20","21","22","23","00","01","02","03","04","05"}) else 1, rng.random()))
        idx_l = 0
        while len(picked) < target_n and any(by_loc.values()):
            loc = locs[idx_l % len(locs)]
            if by_loc[loc]:
                picked.append(by_loc[loc].pop(0))
            idx_l += 1
            if idx_l > target_n * 10:
                break
        return picked

    sel_veh = _sample_diverse(veh_ids, 45)
    sel_multi = _sample_diverse(multi_ids, 35)
    sel_an = _sample_diverse([i_ for i_ in an_ids if i_ not in set(sel_multi)], 85)
    sel_emp = _sample_diverse(emp_ids, 45)
    all_cal_ids = sel_veh + sel_multi + sel_an + sel_emp

    print(f"Downloading {len(all_cal_ids)} LILA Caltech frames (veh={len(sel_veh)}, multi={len(sel_multi)}, an={len(sel_an)}, empty={len(sel_emp)})...", flush=True)

    def _pull(iid: str):
        fn = img_meta[iid]["file_name"]
        return iid, _download_jpg(f"{IMG_BASE}/{fn}")

    with ThreadPoolExecutor(max_workers=10) as ex:
        fetched = list(ex.map(_pull, all_cal_ids))

    rows: list[dict] = []
    seen_seq_split_groups: set[str] = set()
    for iid, raw in fetched:
        if not raw:
            continue
        try:
            with Image.open(io.BytesIO(raw)) as im0:
                im = ImageOps.exif_transpose(im0).convert("RGB")
            orig_w, orig_h = im.size
            if max(im.size) > I.MAX_SIDE:
                im.thumbnail((I.MAX_SIDE, I.MAX_SIDE))
            W, H = im.size
            ir = I.is_ir(im)
            dest = img_dir / f"cct_{iid}.jpg"
            im.save(dest, "JPEG", quality=90)
        except Exception:
            continue

        # Convert LILA COCO [x, y, w, h] relative to original im size -> resized (W, H) XYXY
        bb_im = img_bb.get(iid) or img_meta[iid]
        src_w = float(bb_im.get("width") or orig_w)
        src_h = float(bb_im.get("height") or orig_h)
        sx, sy = W / max(1.0, src_w), H / max(1.0, src_h)

        gt_boxes = []
        for b in anns_by_img.get(iid, []):
            bx, by, bw, bh = b["bbox_xywh"]
            xyxy = D.xywh_to_xyxy((bx * sx, by * sy, bw * sx, bh * sy), W, H)
            if (xyxy[2] - xyxy[0]) >= 6 and (xyxy[3] - xyxy[1]) >= 6:
                gt_boxes.append({"class": b["class"], "orig_cat": b["orig_cat"], "bbox": list(xyxy)})

        if iid in set(sel_emp):
            scene_type = "empty"
            gt_boxes = []
        elif any(g["class"] == "vehicle" for g in gt_boxes):
            scene_type = "vehicle"
        elif len(gt_boxes) >= 2:
            scene_type = "multi_animal"
        else:
            scene_type = "animal"

        loc = str(img_meta[iid].get("location", "unk"))
        seq = str(img_meta[iid].get("seq_id", iid))
        rows.append({
            "file_path": str(dest.relative_to(ROOT)),
            "scene_type": scene_type,
            "source_dataset": "LILA Caltech Camera Traps",
            "licence": "CDLA-Permissive",
            "location": loc,
            "seq_id": seq,
            "group_id": f"cct_loc_{loc}",
            "timestamp": str(img_meta[iid].get("date_captured", "")),
            "ir_status": "infrared" if ir else "daylight",
            "width": W,
            "height": H,
            "n_gt": len(gt_boxes),
            "gt_boxes": json.dumps(gt_boxes),
        })

    # Include non-overlapping held-out human frames from wildlife_v2 (`val`/`test`) with MegaDetector-verified or manual person status
    v2_m = ROOT / "data" / "wildlife_v2" / "manifest.csv"
    if v2_m.exists():
        v2_df = pd.read_csv(v2_m)
        hum_df = v2_df[(v2_df["species_id"] == "human") & (v2_df["split"].isin(["val", "test"]))].copy()
        for r in hum_df.itertuples():
            p = ROOT / r.file_path
            if not p.exists():
                continue
            im = I.load_image(p)
            W, H = im.size
            rows.append({
                "file_path": r.file_path,
                "scene_type": "person",
                "source_dataset": r.source_dataset,
                "licence": r.licence,
                "location": str(r.site_id or "wiki"),
                "seq_id": r.group_id,
                "group_id": str(r.group_id),
                "timestamp": str(r.timestamp or ""),
                "ir_status": str(r.ir_status),
                "width": W,
                "height": H,
                "n_gt": 1,
                "gt_boxes": json.dumps([{"class": "person", "orig_cat": "human", "bbox": [0, 0, W, H], "image_level_only": True}]),
            })

    df = pd.DataFrame(rows)
    # Leakage-free location-grouped ~70:15:15 split (vehicle/empty/animal/person balanced by group)
    df["split"] = "train"
    if len(df) >= 20:
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.35, random_state=seed)
        _, tmp_i = next(gss1.split(df, df["scene_type"], groups=df["group_id"]))
        tmp = df.iloc[tmp_i]
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.55, random_state=seed + 1)
        va_i, te_i = next(gss2.split(tmp, tmp["scene_type"], groups=tmp["group_id"]))
        df.loc[tmp.iloc[va_i].index, "split"] = "val"
        df.loc[tmp.iloc[te_i].index, "split"] = "test"

    df.to_csv(out_dir / "manifest.csv", index=False)
    summary = {
        "total_images": int(len(df)),
        "splits": df["split"].value_counts().to_dict(),
        "scene_types": df["scene_type"].value_counts().to_dict(),
        "ir_counts": df["ir_status"].value_counts().to_dict(),
        "test_scene_types": df[df["split"] == "test"]["scene_type"].value_counts().to_dict(),
        "sources": df["source_dataset"].value_counts().to_dict(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print("Detection dataset built:", json.dumps(summary, indent=1), flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "detection_eval"))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    build_detection_dataset(Path(a.out), seed=a.seed)
