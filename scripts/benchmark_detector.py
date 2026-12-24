#!/usr/bin/env python
"""Rigorous offline object-detection & end-to-end routing benchmark (Before vs After).

Evaluates `forest_detective/detector.py` (MegaDetector v6 MDV6b-yolov9c) against
the legacy grid/saliency fallback on annotated LILA Caltech Camera Traps frames
(`data/detection_eval/manifest.csv`) plus `wildlife_v2` human/empty splits:
- Precision, Recall, F1, mAP@0.50, mAP@0.50:0.95, Mean IoU, FPR, FNR
- Per-class confusion matrix (animal / vehicle / empty)
- Non-target routing & rejection rates (vehicle, human, empty)
- Infrared vs daylight breakdown
- Model load time, inference latency, memory RSS, and artifact sizes.
"""
from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forest_detective import VERDICT_KNOWN, VERDICT_NOISE, detector as D  # noqa: E402
from forest_detective import image as I  # noqa: E402
from forest_detective.pipeline import Investigator  # noqa: E402


def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def eval_bbox_detection(df: pd.DataFrame, mode: str = "megadetector") -> dict:
    """Evaluate bounding-box Precision, Recall, F1, mAP@0.50, mAP@0.50:0.95, IoU, and confusion."""
    classes = ("animal", "vehicle")
    gt_by_cls: dict[str, list[tuple[int, list[int]]]] = {c: [] for c in classes}
    preds_by_cls: dict[str, list[tuple[int, float, list[int]]]] = {c: [] for c in classes}

    n_empty = 0
    empty_fp = 0
    latencies: list[float] = []
    matched_ious: list[float] = []

    # Per-image confusion for dominant scene (animal, vehicle, empty)
    cm_lbls = ["animal", "vehicle", "empty"]
    cm = np.zeros((3, 3), dtype=int)

    bc = I._bioclip() if mode == "legacy_grid" else None

    for img_idx, r in enumerate(df.itertuples()):
        p = ROOT / r.file_path
        im, orig_sz = I.load_image_with_meta(p)
        gt_raw = [g for g in json.loads(r.gt_boxes) if not g.get("image_level_only") and g["class"] in classes]
        for g in gt_raw:
            gt_by_cls[g["class"]].append((img_idx, g["bbox"]))

        t0 = time.perf_counter()
        if mode == "megadetector":
            res = D.detect_objects(im, orig_size=orig_sz)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            objs = res.objects
        else:
            assert bc is not None
            boxes = bc.detect_animals(im, max_dets=3)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            objs = [
                D.DetectedObject(
                    object_id=f"leg{j}", object_class="animal", confidence=float(cf),
                    bbox=b, bbox_norm=D.xyxy_to_norm(b, im.size[0], im.size[1]),
                    area_frac=0.5, touches_edge=False, routing="ANIMAL",
                    detector_model="legacy_grid", detector_version="v1",
                )
                for j, (b, cf) in enumerate(boxes)
            ]

        for o in objs:
            if o.object_class in preds_by_cls:
                preds_by_cls[o.object_class].append((img_idx, float(o.confidence), list(o.bbox)))

        if r.scene_type == "empty":
            n_empty += 1
            if any(o.routing in ("ANIMAL", "PERSON", "VEHICLE", "AMBIGUOUS_OBJECT") for o in objs):
                empty_fp += 1

        # Image-level confusion mapping
        if r.scene_type in ("animal", "multi_animal", "vehicle", "empty"):
            t_lbl = "animal" if r.scene_type in ("animal", "multi_animal") else r.scene_type
            if any(o.object_class == "vehicle" and o.routing == "VEHICLE" for o in objs):
                p_lbl = "vehicle"
            elif any(o.object_class == "animal" and o.routing in ("ANIMAL", "AMBIGUOUS_OBJECT") for o in objs):
                p_lbl = "animal"
            else:
                p_lbl = "empty"
            cm[cm_lbls.index(t_lbl), cm_lbls.index(p_lbl)] += 1

    # Compute AP at IoU thresholds 0.50 .. 0.95
    iou_thrs = [round(0.50 + 0.05 * i, 2) for i in range(10)]
    ap_per_cls_thr: dict[str, dict[float, float]] = {c: {} for c in classes}

    tp50_total, fp50_total, fn50_total = 0, 0, 0
    per_cls_pr: dict[str, dict] = {}
    for c in classes:
        gts = gt_by_cls[c]
        preds = sorted(preds_by_cls[c], key=lambda x: -x[1])
        gt_map: dict[int, list[list[int]]] = {}
        for idx_i, bx in gts:
            gt_map.setdefault(idx_i, []).append(bx)

        for thr in iou_thrs:
            used = {k: np.zeros(len(v), dtype=bool) for k, v in gt_map.items()}
            tps = np.zeros(len(preds), dtype=float)
            fps = np.zeros(len(preds), dtype=float)
            for pi, (idx_i, _, pbox) in enumerate(preds):
                cands = gt_map.get(idx_i, [])
                best_iou, best_j = 0.0, -1
                for j, gbox in enumerate(cands):
                    iou = D.bbox_iou(tuple(pbox), tuple(gbox))
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_iou >= thr and best_j >= 0 and not used[idx_i][best_j]:
                    tps[pi] = 1.0
                    used[idx_i][best_j] = True
                    if thr == 0.50:
                        matched_ious.append(best_iou)
                else:
                    fps[pi] = 1.0
            n_gt = max(1, len(gts))
            cum_tp = np.cumsum(tps)
            cum_fp = np.cumsum(fps)
            rec = cum_tp / n_gt
            prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-8)
            ap_per_cls_thr[c][thr] = _compute_ap(rec, prec) if gts else 0.0
            if thr == 0.50:
                tp_c = int(tps.sum())
                fp_c = int(fps.sum())
                fn_c = max(0, len(gts) - tp_c)
                tp50_total += tp_c
                fp50_total += fp_c
                fn50_total += fn_c
                p_c = tp_c / max(1, tp_c + fp_c)
                r_c = tp_c / max(1, len(gts))
                per_cls_pr[c] = {
                    "gt_boxes": len(gts), "pred_boxes": len(preds),
                    "precision": round(p_c, 4), "recall": round(r_c, 4),
                    "f1": round(2 * p_c * r_c / max(1e-8, p_c + r_c), 4),
                    "ap50": round(ap_per_cls_thr[c][0.50], 4),
                    "map_50_95": round(float(np.mean(list(ap_per_cls_thr[c].values()))), 4),
                }

    prec_all = tp50_total / max(1, tp50_total + fp50_total)
    rec_all = tp50_total / max(1, tp50_total + fn50_total)
    f1_all = 2 * prec_all * rec_all / max(1e-8, prec_all + rec_all)
    map50 = float(np.mean([ap_per_cls_thr[c][0.50] for c in classes if gt_by_cls[c]]))
    map50_95 = float(np.mean([np.mean(list(ap_per_cls_thr[c].values())) for c in classes if gt_by_cls[c]]))

    return {
        "n_images": int(len(df)),
        "precision": round(prec_all, 4),
        "recall": round(rec_all, 4),
        "f1": round(f1_all, 4),
        "mAP@0.50": round(map50, 4),
        "mAP@0.50:0.95": round(map50_95, 4),
        "mean_iou": round(float(np.mean(matched_ious)) if matched_ious else 0.0, 4),
        "empty_fpr": round(empty_fp / max(1, n_empty), 4),
        "empty_rejection_rate": round(1.0 - (empty_fp / max(1, n_empty)), 4),
        "fnr": round(1.0 - rec_all, 4),
        "per_class": per_cls_pr,
        "confusion_labels": cm_lbls,
        "confusion_matrix": cm.tolist(),
        "mean_latency_ms": round(float(np.mean(latencies)), 1),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 1),
    }


def eval_routing_rejection(inv: Investigator, det_df: pd.DataFrame) -> dict:
    """Evaluate non-target rejection (vehicle, empty, human) through Investigator.investigate()."""
    test_det = det_df[det_df["split"] == "test"]
    veh_rows = test_det[test_det["scene_type"] == "vehicle"]
    emp_rows = test_det[test_det["scene_type"] == "empty"]
    an_rows = test_det[test_det["scene_type"].isin(["animal", "multi_animal"])]

    # Collect held-out human images (wildlife_v2 val/test humans)
    v2_df = pd.read_csv(ROOT / "data" / "wildlife_v2" / "manifest.csv")
    hum_rows = v2_df[(v2_df["species_id"] == "human") & (v2_df["split"].isin(["val", "test"]))]

    def _run(rows_df):
        out = []
        for r in rows_df.itertuples():
            c = inv.investigate(ROOT / r.file_path, site=None, when=None, metadata_source="not_provided")
            out.append(c)
        return out

    veh_cases = _run(veh_rows)
    emp_cases = _run(emp_rows)
    hum_cases = _run(hum_rows)
    an_cases = _run(an_rows)

    veh_rej = float(np.mean([c["verdict"] == VERDICT_NOISE and c.get("n_animals", 0) == 0 for c in veh_cases])) if veh_cases else 0.0
    veh_to_wild = float(np.mean([c["verdict"] == VERDICT_KNOWN or (c.get("n_animals", 0) > 0) for c in veh_cases])) if veh_cases else 0.0
    emp_rej = float(np.mean([c["verdict"] == VERDICT_NOISE and c.get("n_animals", 0) == 0 for c in emp_cases])) if emp_cases else 0.0
    emp_to_wild = float(np.mean([c["verdict"] == VERDICT_KNOWN or any(d.get("bbox") for d in c["detections"]) for c in emp_cases])) if emp_cases else 0.0
    hum_rej = float(np.mean([c.get("n_humans", 0) > 0 and c.get("n_animals", 0) == 0 for c in hum_cases])) if hum_cases else 0.0
    hum_to_wild = float(np.mean([c["verdict"] == VERDICT_KNOWN or c.get("n_animals", 0) > 0 for c in hum_cases])) if hum_cases else 0.0
    an_det_rec = float(np.mean([c.get("n_animals", 0) > 0 for c in an_cases])) if an_cases else 0.0
    ir_an = [c for r, c in zip(an_rows.itertuples(), an_cases) if r.ir_status == "infrared"]
    ir_an_rec = float(np.mean([c.get("n_animals", 0) > 0 for c in ir_an])) if ir_an else 0.0

    return {
        "counts": {"vehicles": len(veh_cases), "empty": len(emp_cases), "humans": len(hum_cases), "animals": len(an_cases), "ir_animals": len(ir_an)},
        "vehicle_rejection_rate": round(veh_rej, 4),
        "vehicle_to_wildlife_rate": round(veh_to_wild, 4),
        "empty_rejection_rate": round(emp_rej, 4),
        "empty_to_wildlife_rate": round(emp_to_wild, 4),
        "human_rejection_rate": round(hum_rej, 4),
        "human_to_wildlife_rate": round(hum_to_wild, 4),
        "animal_detection_recall": round(an_det_rec, 4),
        "ir_animal_detection_recall": round(ir_an_rec, 4),
    }


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "detection_eval" / "manifest.csv")
    test_bbox_df = df[(df["split"] == "test") & (df["scene_type"].isin(["animal", "multi_animal", "vehicle", "empty"]))].copy()

    # Clear detector cache so load_ms reflects genuine cold load
    D._load_megadetector.cache_clear()
    st = D.detector_status()
    after_det = eval_bbox_detection(test_bbox_df, mode="megadetector")
    before_det = eval_bbox_detection(test_bbox_df, mode="legacy_grid")

    inv = Investigator(ROOT / "outputs", ROOT / "data" / "demo")
    routing_m = eval_routing_rejection(inv, df)

    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1)
    md_size_mb = round(D.DEFAULT_MD_WEIGHTS.stat().st_size / (1024 * 1024), 2) if D.DEFAULT_MD_WEIGHTS.exists() else 0.0
    v2_path = ROOT / "outputs" / "trained" / "models_v2.joblib"
    v2_size_mb = round(v2_path.stat().st_size / (1024 * 1024), 2) if v2_path.exists() else 0.0

    report = {
        "detector": st.__dict__,
        "dataset": {
            "total_images": int(len(df)),
            "test_bbox_images": int(len(test_bbox_df)),
            "test_ir_images": int((test_bbox_df["ir_status"] == "infrared").sum()),
            "test_daylight_images": int((test_bbox_df["ir_status"] == "daylight").sum()),
        },
        "before_legacy_grid": before_det,
        "after_megadetector_v6": after_det,
        "end_to_end_routing": routing_m,
        "operational": {
            "detector_load_ms": st.load_ms,
            "detector_infer_mean_ms": after_det["mean_latency_ms"],
            "detector_infer_p95_ms": after_det["p95_latency_ms"],
            "peak_rss_mb": rss_mb,
            "offline_verified": os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("YOLO_OFFLINE") == "1",
            "mdv6_weights_mb": md_size_mb,
            "models_v2_mb": v2_size_mb,
        },
    }
    out_p = ROOT / "outputs" / "trained" / "detector_benchmark.json"
    out_p.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
