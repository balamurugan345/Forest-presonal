#!/usr/bin/env python
"""Repeatable independent Real-Audio benchmark (Xeno-canto + ESC-50).

Splits strictly by original recording file (never sharing windows between train
and test), holds out one entire species (Eumyias albicaudatus) as unknown, holds
out ESC-50 noise clips, freezes model calibration on the training split only,
and runs clean, low-SNR, overlapping-call, and multi-seed clustering tests.

Outputs (in outputs/real_audio_eval/ by default):
  - split_manifest.json
  - per_case_predictions.csv
  - confusion_matrix.csv
  - metrics.json & metrics_summary.csv
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forest_detective import VERDICT_KNOWN, VERDICT_NEW, VERDICT_NOISE, VERDICT_UNSURE  # noqa: E402
from forest_detective import audio as A  # noqa: E402
from forest_detective.config import AudioConfig, get_config  # noqa: E402
from forest_detective.discovery import discover  # noqa: E402
from forest_detective.evaluation import evaluate  # noqa: E402
from forest_detective.pipeline import audio_detections, build_models  # noqa: E402
from forest_detective.ssl import SelfSupervisedEncoder  # noqa: E402

MODEL_VERSION = "fd-audio-nmf-openset-v1"


def _load_clip(path: Path, sr: int, sec: float) -> np.ndarray:
    y, s0 = sf.read(str(path), always_2d=True, dtype="float32")
    y = y.mean(axis=1)
    if s0 != sr:
        g = np.gcd(int(s0), int(sr))
        y = signal.resample_poly(y, sr // g, int(s0) // g).astype(np.float32)
    n = int(sr * sec)
    # Pick the highest-energy 5 s window from the original recording without mutating source
    if len(y) > n:
        step = max(1, sr)
        starts = range(0, len(y) - n + 1, step)
        best = max(starts, key=lambda i: float(np.mean(y[i : i + n] ** 2)))
        y = y[best : best + n]
    else:
        y = np.pad(y, (0, n - len(y)))
    peak = float(np.max(np.abs(y)))
    return (y / (peak + 1e-8) * 0.7).astype(np.float32)


def _mix_snr(sig: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    p_s = float(np.mean(sig ** 2)) + 1e-12
    p_n = float(np.mean(noise ** 2)) + 1e-12
    scale = np.sqrt(p_s / (p_n * (10 ** (snr_db / 10.0))))
    mix = sig + noise * scale
    peak = float(np.max(np.abs(mix)))
    return (mix / max(1.0, peak / 0.9)).astype(np.float32)


def build_split(real_dir: Path, bench_dir: Path, held_out_species: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    if bench_dir.exists():
        shutil.rmtree(bench_dir)
    (bench_dir / "reference" / "audio").mkdir(parents=True)
    (bench_dir / "reference" / "noise").mkdir(parents=True)
    (bench_dir / "reference" / "images" / "placeholder_a").mkdir(parents=True)
    (bench_dir / "reference" / "images" / "placeholder_b").mkdir(parents=True)
    (bench_dir / "reference" / "images" / "placeholder_c").mkdir(parents=True)
    (bench_dir / "reference" / "images" / "_background").mkdir(parents=True)
    (bench_dir / "field" / "audio").mkdir(parents=True)

    # Minimal dummy image reference so build_models runs cleanly alongside audio
    from PIL import Image

    for idx_i in range(4):
        Image.new("RGB", (64, 64), (40 + idx_i * 20, 120, 50)).save(
            bench_dir / "reference" / "images" / "placeholder_a" / f"pa_{idx_i}.jpg"
        )
        Image.new("RGB", (64, 64), (160, 60 + idx_i * 20, 40)).save(
            bench_dir / "reference" / "images" / "placeholder_b" / f"pb_{idx_i}.jpg"
        )
        Image.new("RGB", (64, 64), (50, 60, 170 + idx_i * 15)).save(
            bench_dir / "reference" / "images" / "placeholder_c" / f"pc_{idx_i}.jpg"
        )
        Image.new("RGB", (64, 64), (20, 30, 20)).save(
            bench_dir / "reference" / "images" / "_background" / f"b_{idx_i}.jpg"
        )

    shutil.copy(ROOT / "data" / "demo" / "sites.csv", bench_dir / "sites.csv")
    sp_df = pd.read_csv(ROOT / "data" / "demo" / "species_reference.csv")
    sp_df.loc[sp_df.species_id == held_out_species, "in_reference_library"] = False
    sp_df.to_csv(bench_dir / "species_reference.csv", index=False)

    manifest = {
        "seed": seed,
        "model_version": MODEL_VERSION,
        "held_out_species": held_out_species,
        "train_audio_files": {},
        "test_audio_files": [],
        "train_noise_count": 0,
        "test_noise_count": 0,
    }
    obs_rows, gt_rows = [], []
    sr = 22050

    # 1. Recording-level split of Xeno-canto audio
    test_known_pool: list[tuple[str, Path]] = []
    for sp_dir in sorted((real_dir / "reference" / "audio").iterdir()):
        if not sp_dir.is_dir():
            continue
        files = sorted(p for p in sp_dir.iterdir() if p.is_file())
        idx = rng.permutation(len(files))
        files = [files[i] for i in idx]
        if sp_dir.name == held_out_species:
            train_files, test_files = [], files
        else:
            n_test = max(1, len(files) // 3)
            test_files, train_files = files[:n_test], files[n_test:]
        manifest["train_audio_files"][sp_dir.name] = [f.name for f in train_files]
        for f in train_files:
            dest = bench_dir / "reference" / "audio" / sp_dir.name / f.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, dest)
        for k, f in enumerate(test_files):
            cat = "unknown" if sp_dir.name == held_out_species else "known"
            fn = f"xc_{sp_dir.name}_{f.stem}.wav"
            sf.write(bench_dir / "field" / "audio" / fn, _load_clip(f, sr, 5.0), sr)
            obs_rows.append({"file": f"audio/{fn}", "site": "S1", "timestamp": f"2026-11-0{1 + (k % 6)} 06:{10 + k:02d}:00", "modality": "audio"})
            gt_rows.append({"file": f"audio/{fn}", "true_labels": sp_dir.name, "category": cat})
            manifest["test_audio_files"].append({"file": f"audio/{fn}", "source_recording": f.name, "species": sp_dir.name, "category": cat})
            if cat == "known":
                test_known_pool.append((sp_dir.name, f))

    # 2. File-level split of ESC-50 noise
    test_noise_pool: list[Path] = []
    for nd in sorted((real_dir / "reference" / "noise").iterdir()):
        if not nd.is_dir():
            continue
        files = sorted(p for p in nd.iterdir() if p.is_file())
        idx = rng.permutation(len(files))
        files = [files[i] for i in idx]
        n_test = 3
        test_n, train_n = files[:n_test], files[n_test:]
        manifest["train_noise_count"] += len(train_n)
        for f in train_n:
            dest = bench_dir / "reference" / "noise" / nd.name / f.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, dest)
        for k, f in enumerate(test_n):
            fn = f"noise_{nd.name}_{f.stem}.wav"
            sf.write(bench_dir / "field" / "audio" / fn, _load_clip(f, sr, 5.0), sr)
            obs_rows.append({"file": f"audio/{fn}", "site": "S2", "timestamp": f"2026-11-0{1 + (k % 6)} 14:{10 + k:02d}:00", "modality": "audio"})
            gt_rows.append({"file": f"audio/{fn}", "true_labels": "", "category": "noise"})
            test_noise_pool.append(f)
            manifest["test_noise_count"] += 1

    # 3. Robustness: Low-SNR real mixes (6 dB) and overlapping real species pairs (originals preserved)
    for k in range(min(8, len(test_known_pool))):
        sp_k, f_k = test_known_pool[k]
        f_n = test_noise_pool[k % len(test_noise_pool)]
        mixed = _mix_snr(_load_clip(f_k, sr, 5.0), _load_clip(f_n, sr, 5.0), snr_db=6.0)
        fn = f"lowsnr_{sp_k}_{k}.wav"
        sf.write(bench_dir / "field" / "audio" / fn, mixed, sr)
        obs_rows.append({"file": f"audio/{fn}", "site": "S3", "timestamp": f"2026-11-0{1 + (k % 6)} 07:{20 + k:02d}:00", "modality": "audio"})
        gt_rows.append({"file": f"audio/{fn}", "true_labels": sp_k, "category": "known_lowsnr"})

    diff_pairs = [
        (test_known_pool[i], test_known_pool[j])
        for i in range(len(test_known_pool))
        for j in range(i + 1, len(test_known_pool))
        if test_known_pool[i][0] != test_known_pool[j][0]
    ][:8]
    for k, ((sp_a, fa), (sp_b, fb)) in enumerate(diff_pairs):
        mix = 0.5 * _load_clip(fa, sr, 5.0) + 0.5 * _load_clip(fb, sr, 5.0)
        fn = f"overlap_{sp_a}_{sp_b}_{k}.wav"
        sf.write(bench_dir / "field" / "audio" / fn, mix, sr)
        obs_rows.append({"file": f"audio/{fn}", "site": "S4", "timestamp": f"2026-11-0{1 + (k % 6)} 08:{10 + k:02d}:00", "modality": "audio"})
        gt_rows.append({"file": f"audio/{fn}", "true_labels": f"{sp_a};{sp_b}", "category": "known_overlap"})

    pd.DataFrame(obs_rows).to_csv(bench_dir / "field" / "observations.csv", index=False)
    pd.DataFrame(gt_rows).to_csv(bench_dir / "field" / "ground_truth.csv", index=False)
    return manifest


def run_eval(bench_dir: Path, out_dir: Path, manifest: dict, seed: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = get_config(data_dir=bench_dir, out_dir=out_dir)
    # Freeze calibration on train split only
    models = build_models(cfg, verbose=False)

    obs = pd.read_csv(bench_dir / "field" / "observations.csv")
    gt = pd.read_csv(bench_dir / "field" / "ground_truth.csv")
    dets, items, latencies = [], [], []
    for idx_r, r in obs.iterrows():
        t0 = time.perf_counter()
        o = {"obs_id": f"OBS-{idx_r:03d}", "file": r.file, "modality": "audio"}
        ds, its = audio_detections(bench_dir / "field" / r.file, o, models, cfg)
        dt_ms = round((time.perf_counter() - t0) * 1000, 1)
        for d in ds:
            d.update({"site": r.site, "timestamp": str(r.timestamp), "date": str(r.timestamp)[:10], "hour": int(str(r.timestamp)[11:13]), "latency_ms": dt_ms})
        dets += ds
        items += its
        latencies.append(dt_ms)

    # Multi-seed clustering check in normalized SSL space
    a_idx = [i for i, d in enumerate(dets) if items[i] is not None]
    fa = lambda S: A.source_features(S, cfg.audio)[0]
    a_items = [items[i] for i in a_idx] + models["ref_audio_mels"]
    a_feats = np.vstack([np.stack([fa(items[i]) for i in a_idx]), models["ref_audio_feats"]])
    enc_a = SelfSupervisedEncoder(seed=seed).fit(a_items, fa, lambda S, g: A.augment_mel(S, g), a_feats)
    emb = {i: e for i, e in zip(a_idx, enc_a.transform(a_feats[: len(a_idx)]))}
    unk_idx = [i for i in emb if dets[i]["verdict"] in (VERDICT_NEW, VERDICT_UNSURE) and dets[i]["bio_prob"] >= cfg.openset.noise_max_bio_prob]
    cluster_seeds = []
    if len(unk_idx) >= 3:
        meta = pd.DataFrame([{k: dets[i].get(k) for k in ("date", "site", "hour", "bio_prob", "novelty", "verdict", "top")} for i in unk_idx])
        X_unk = np.stack([emb[i] for i in unk_idx])
        for s_cl in (seed, seed + 1, seed + 2):
            labels, _, table = discover(X_unk, meta, min_cluster_size=3, prefix="A", seed=s_cl)
            cluster_seeds.append({"seed": s_cl, "n_clusters": int(len(table)), "unclustered_frac": round(float((labels < 0).mean()), 3)})
            if s_cl == seed:
                for i, lab in zip(unk_idx, labels):
                    dets[i]["cluster_id"] = f"A{lab + 1}" if lab >= 0 else None

    det_df = pd.DataFrame(dets)
    metrics = evaluate(det_df, [], gt, obs)
    fv = pd.DataFrame(metrics["file_level"])

    # Ablation: compare low-SNR accuracy WITHOUT spectral gating (gate_db=-100)
    cfg_raw = get_config(data_dir=bench_dir, out_dir=out_dir)
    cfg_raw.audio = AudioConfig(gate_db=-100.0)
    models_raw = build_models(cfg_raw, verbose=False)
    lowsnr_files = gt[gt.category == "known_lowsnr"].merge(obs, on="file")
    raw_ok = 0
    for idx_r, r in lowsnr_files.iterrows():
        ds_r, _ = audio_detections(bench_dir / "field" / r.file, {"obs_id": f"RAW-{idx_r}", "file": r.file, "modality": "audio"}, models_raw, cfg_raw)
        known_preds = [d["top"] for d in ds_r if d["verdict"] == VERDICT_KNOWN]
        if r.true_labels in known_preds:
            raw_ok += 1
    ablation = {
        "gated_lowsnr_accuracy": metrics["audio"].get("known_lowsnr_accuracy"),
        "ungated_lowsnr_accuracy": round(raw_ok / max(1, len(lowsnr_files)), 3),
        "n_lowsnr": int(len(lowsnr_files)),
    }

    # Confusion matrix & per-case export
    cm = pd.crosstab(fv.category, fv.pred_verdict)
    cm.to_csv(out_dir / "confusion_matrix.csv")

    per_case = det_df.groupby("file").agg(
        pred_verdict=("verdict", lambda s: VERDICT_NEW if (s == VERDICT_NEW).any() else (VERDICT_KNOWN if (s == VERDICT_KNOWN).any() else (VERDICT_UNSURE if (s == VERDICT_UNSURE).any() else VERDICT_NOISE))),
        pred_best=("top", "first"),
        confidence=("confidence", "max"),
        novelty=("novelty", "max"),
        bio_prob=("bio_prob", "max"),
        cluster_id=("cluster_id", "first") if "cluster_id" in det_df else ("verdict", lambda _: None),
        latency_ms=("latency_ms", "first"),
    ).reset_index().merge(gt, on="file", how="inner")
    per_case.to_csv(out_dir / "per_case_predictions.csv", index=False)

    manifest["frozen_thresholds"] = {
        "known_max_novelty": cfg.openset.known_max_novelty,
        "new_min_novelty": cfg.openset.new_min_novelty,
        "known_min_prob": cfg.openset.known_min_prob,
        "noise_max_bio_prob": cfg.openset.noise_max_bio_prob,
        "gate_db": cfg.audio.gate_db,
    }
    manifest["counts"] = {
        "n_known_clean": int((gt.category == "known").sum()),
        "n_known_lowsnr": int((gt.category == "known_lowsnr").sum()),
        "n_known_overlap": int((gt.category == "known_overlap").sum()),
        "n_unknown": int((gt.category == "unknown").sum()),
        "n_noise": int((gt.category == "noise").sum()),
        "total_test_files": int(len(gt)),
    }
    (out_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=1))

    report = {
        "model_version": MODEL_VERSION,
        "dataset": "Real Xeno-canto (5 Nilgiris species, 56 recordings) + ESC-50 (17 noise classes)",
        "disclosure": "Recording-level split; zero segments shared between train and test. Eumyias albicaudatus held out completely. Handcrafted DSP+NMF features (no pretrained audio backbone).",
        "counts": manifest["counts"],
        "audio": metrics["audio"],
        "ablation_spectral_gating": ablation,
        "clustering_multi_seed": cluster_seeds,
        "mean_latency_ms": round(float(np.mean(latencies)), 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=1))
    pd.DataFrame([{"metric": k, "value": v} for k, v in metrics["audio"].items()]).to_csv(out_dir / "metrics_summary.csv", index=False)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-dir", default=str(ROOT / "data" / "real"))
    ap.add_argument("--bench-dir", default=str(ROOT / "data" / "real_audio_bench"))
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "real_audio_eval"))
    ap.add_argument("--hold-out", default="nilgiri_flycatcher")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    manifest = build_split(Path(a.real_dir), Path(a.bench_dir), a.hold_out, a.seed)
    report = run_eval(Path(a.bench_dir), Path(a.out_dir), manifest, a.seed)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
