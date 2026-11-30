#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Raspberry Pi 5 — six CNN architectures, three independent training seeds,
fixed held-out 70/15/15 split of 12,469 SHA256-unique images.

Run with --seeds 1, then --seeds 2 3 to reproduce the original two-stage
execution. By default all three seeds run in order. --save-plots is optional.
Use HAR_DIR to select the prepared dataset. New results are written separately
from the archived measurements. The original experiment protocol identifier
is retained; this reorganized script has a new source-code fingerprint.

Input: SHA256-DEDUPLICATED images on Raspberry Pi 5 Desktop/har_sci_final
  ~/Desktop/har_sci_final/train/<class>/*       8,742 labeled images
  ~/Desktop/har_sci_final/validation/<class>/*  1,866 images
  ~/Desktop/har_sci_final/test/<class>/*        1,861 images
  ~/Desktop/har_sci_final/train_labels.csv       integrity cross-check
  ~/Desktop/har_sci_final/validation_labels.csv  integrity cross-check
  ~/Desktop/har_sci_final/test_labels.csv        integrity cross-check

Output: ~/Desktop/har_sci_final/benchmark_results/   ONLY outputs; DATA IS NEVER CHANGED

These scripts do NOT perform splitting, shuffling between partitions,
copying, renaming, deleting, or moving of the user's images.

This file does not establish that distinct image files come from distinct
people/videos. See protocol_notes.txt and visual_similarity_audit.csv.
No electricity/power measurements and no real-time camera measurements
are fabricated. TensorFlow CPU and genuine FP32 TFLite CPU performance
are reported separately, and a converted model must pass prediction checks.
"""
import os
# Set environment variables BEFORE TensorFlow is imported.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import argparse
import gc
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
import threading
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import re

import numpy as np
import pandas as pd
import psutil
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve, auc,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =========================== CONFIGURATION ===========================
SPLIT_SEED = 42
TRAINING_SEEDS = [1, 2, 3]
MODEL_NAMES = [
    "MobileNetV2", "MobileNetV3Small", "MobileNetV3Large",
    "EfficientNetB0", "EfficientNetV2B0", "NASNetMobile",
]
EXPECTED_IMAGES = 12469
CLASS_NAMES = [
    "calling", "clapping", "cycling", "dancing", "drinking", "eating",
    "fighting", "hugging", "laughing", "listening_to_music", "running",
    "sitting", "sleeping", "texting", "using_laptop",
]
EXPECTED_CLASSES = len(CLASS_NAMES)
IMAGE_SIZE = (224, 224)
TRAIN_BATCH_SIZE = 32
MAX_EPOCHS = 50
PATIENCE = 10
LEARNING_RATE = 1e-4
CPU_INTRA_THREADS = 4
CPU_INTER_THREADS = 2

# Explicit operational threshold only; not a camera-FPS claim.
APPLICATION_FPS_TARGET = 25.0
BENCHMARK_SAMPLES = 150       # fixed, class-balanced subset of held-out image test
BENCHMARK_REPEATS = 3
BENCHMARK_WARMUPS = 25
SUSTAINED_SECONDS = 120      # sustained CPU-only inference, each model/seed
MONITOR_INTERVAL_S = 1.0
# Same thermal starting target before CPU inference. If not reached,
# document that confound rather than claiming matched conditions.
INFERENCE_START_TARGET_C = 60.0
COOLDOWN_MAX_SECONDS = 600
SAVE_BEST_MODELS = True
TFLITE_ENABLED = True
TFLITE_THREADS = 4
TFLITE_VERIFY_IMAGES = 30
TFLITE_PROBABILITY_ATOL = 0.01
TFLITE_REQUIRE_ARGMAX_PARITY = True
RETRY_TFLITE_FAILED = False
SEED2_TO_SEED3_REST_SECONDS = 60
PROTOCOL_VERSION = "RP5_STATIC_ACTION_VISUAL_DEDUP_3SEED_TFLITE_FP32_2026_11_v5"
RUN_SEEDS = [1, 2, 3]
SAVE_PLOTS = False
RESULTS_FOLDER = "benchmark_results"

# Enter values from your actual experiment; leave None if not measured.
COOLING_CONFIGURATION = None  # e.g. "Official Raspberry Pi Active Cooler"
AMBIENT_TEMPERATURE_C = None # measured room temperature, not Pi temperature
POWER_METER = None           # no direct electrical-power measurement in this code

# Stop for exactly identical files (regardless of name), rather than leak
# duplicates between splits. Perceptual matches are reported for manual audit.
STOP_ON_EXACT_DUPLICATES = True
PERCEPTUAL_HAMMING_THRESHOLD = 3
MAX_REPORTED_VISUAL_PAIRS = 2000

GROUP_CANDIDATES = (
    "source_video_id", "video_id", "source_id", "subject_id",
    "person_id", "recording_id", "session_id", "group_id",
)
# =====================================================================



def normalized_script_hash():
    # Normalize the default seed list for protocol fingerprinting.
    source = Path(__file__).read_text(encoding="utf-8")
    source = re.sub(r"^RUN_SEEDS\s*=.*$", "RUN_SEEDS = [COMMON]",
                    source, flags=re.MULTILINE)
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def protocol_fingerprint():
    config = {
        "version": PROTOCOL_VERSION, "split_seed": SPLIT_SEED,
        "input_layout": "immutable_pre_existing_subfolders_and_optional_csv",
        "class_names": CLASS_NAMES,
        "training_seeds": TRAINING_SEEDS, "models": MODEL_NAMES,
        "image_size": IMAGE_SIZE, "train_batch_size": TRAIN_BATCH_SIZE,
        "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
        "learning_rate": LEARNING_RATE, "thread_intra": CPU_INTRA_THREADS,
        "thread_inter": CPU_INTER_THREADS, "benchmark_samples": BENCHMARK_SAMPLES,
        "benchmark_repeats": BENCHMARK_REPEATS, "benchmark_warmups": BENCHMARK_WARMUPS,
        "sustained_seconds": SUSTAINED_SECONDS, "monitor_interval": MONITOR_INTERVAL_S,
        "thermal_start_target": INFERENCE_START_TARGET_C,
        "app_fps_target": APPLICATION_FPS_TARGET,
        "perceptual_hamming_threshold": PERCEPTUAL_HAMMING_THRESHOLD,
        "augment": "RandomRotation20deg+Translation0.2+HorizontalFlip",
        "base_weights": "imagenet_frozen", "head": "GAP+Dropout0.2+Softmax",
        "precision": "float32", "framework": "tf.keras",
        "tflite_enabled": TFLITE_ENABLED, "tflite_threads": TFLITE_THREADS,
        "tflite_verify_images": TFLITE_VERIFY_IMAGES,
        "tflite_probability_atol": TFLITE_PROBABILITY_ATOL,
        "tflite_builtin_only": True, "tflite_quantization": "none_fp32",
        "code_digest": normalized_script_hash(),
    }
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def data_fingerprint(results):
    manifest = results / "split_manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(manifest)
    return sha256_file(manifest)


def verify_completed_run(run_metrics, model_name, seed, results, tf):
    expected = {"model": model_name, "seed": seed,
        "protocol_fingerprint": protocol_fingerprint(),
        "data_fingerprint": data_fingerprint(results),
        "tensorflow_version": tf.__version__}
    differences = {k: (run_metrics.get(k), v) for k, v in expected.items()
                   if run_metrics.get(k) != v}
    if differences:
        raise RuntimeError("Existing metrics incompatible with current experiment: "
                           f"{differences}. Move aside OLD results directory "
                           "rather than mixing protocols or seeds.")

def root_dir():
    override = os.environ.get("HAR_DIR")
    if override:
        folder = Path(override).expanduser().resolve()
        if not folder.is_dir():
            raise FileNotFoundError(f"HAR_DIR is not a directory: {folder}")
        return folder
    for desktop in ("Desktop", "Masaüstü", "Masaustu"):
        folder = Path.home() / desktop / "har_sci_final"
        if folder.is_dir():
            return folder.resolve()
    raise FileNotFoundError(
        "Cannot find har_sci_final. Run restore_dataset.py or prepare_dataset.py followed by remove_near_duplicates.py; or set HAR_DIR explicitly."
    )


def json_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"Not JSON serializable: {type(obj)}")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=convert,
                  allow_nan=False)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_and_verify_label_csv(root, split, records):
    """Check the user's existing split-specific labels; never change them.

    The deduplication script writes filename,label CSVs in har_sci_final.
    Folder names are the training labels and CSVs are an integrity cross-check.
    """
    file = root / f"{split}_labels.csv"
    if not file.is_file():
        print(f"[LABEL CSV] {file.name} not found; folder labels used instead")
        return None
    import csv
    with file.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"filename", "label"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{file.name} must contain filename,label columns")
        rows = list(reader)
    expected = {(r["filename"], r["label"]) for r in records}
    supplied = [(str(r["filename"]).strip(), str(r["label"]).strip()) for r in rows]
    if len(supplied) != len(expected) or len(set(supplied)) != len(supplied) or set(supplied) != expected:
        missing = sorted(expected - set(supplied))[:5]
        extra = sorted(set(supplied) - expected)[:5]
        raise ValueError(
            f"{file.name}: CSV rows do not match class-folder images "
            f"(rows={len(supplied)}, images={len(expected)}; "
            f"missing examples={missing}, extra examples={extra}). "
            "Correct your label CSV or class folders BEFORE training."
        )
    print(f"[LABEL CSV] {file.name}: {len(supplied)} entries matched")
    return rows


def verify_provenance_metadata(label_csv_rows, results):
    """Fail on KNOWN person/video/session overlap; absence is not proof of disjointness."""
    usable = []
    collisions = []
    for col in GROUP_CANDIDATES:
        if not all(label_csv_rows.get(part) and
                   all(col in r and str(r[col]).strip() for r in label_csv_rows[part])
                   for part in ("train", "validation", "test")):
            continue
        usable.append(col)
        locations = defaultdict(set)
        for part, rows in label_csv_rows.items():
            for r in rows:
                locations[str(r[col]).strip()].add(part)
        for value, parts in locations.items():
            if len(parts) > 1:
                collisions.append({"metadata_column": col, "group_value": value,
                                   "partitions": ",".join(sorted(parts))})
    pd.DataFrame(collisions, columns=["metadata_column", "group_value", "partitions"]).to_csv(
        results / "cross_split_provenance_conflicts.csv", index=False)
    if collisions:
        raise RuntimeError(f"Found {len(collisions)} verified cross-split provenance conflicts; "
                           "the existing data partition is not group-disjoint. "
                           "See cross_split_provenance_conflicts.csv. "
                           "No images were modified.")
    return usable


def prepare_data(root, results):
    """READ ONLY: audit existing Desktop/har_sci_final/{train,validation,test}/<class>/ images.

    NEVER reshuffle, copy, move or delete the already prepared user images.
    The same saved manifest is required for every training seed.
    """
    results.mkdir(parents=True, exist_ok=True)
    expected_splits = {"train": 8742, "validation": 1866, "test": 1861}
    allowed = {".jpg", ".jpeg", ".png", ".bmp"}  # TensorFlow decode_image supports these
    all_image_extensions = allowed | {".webp", ".tif", ".tiff", ".gif"}
    existing_csvs = {}
    records = []
    count_rows = []
    for split in ("train", "validation", "test"):
        base = root / split
        if not base.is_dir():
            raise FileNotFoundError(f"Missing prepared folder: {base}. "
                                    "Copy your existing 70/15/15 dataset; do not resplit it.")
        actual_classes = {p.name for p in base.iterdir() if p.is_dir()}
        if actual_classes != set(CLASS_NAMES):
            raise ValueError(f"{split}/: expected exactly 15 class folders. "
                             f"Missing={sorted(set(CLASS_NAMES)-actual_classes)}; "
                             f"unexpected={sorted(actual_classes-set(CLASS_NAMES))}")
        split_records = []
        for label in CLASS_NAMES:
            folder = base / label
            all_files = sorted((p for p in folder.iterdir() if p.is_file()),
                               key=lambda p: p.name)
            files = [p for p in all_files if p.suffix.lower() in all_image_extensions]
            unsupported = [p.name for p in files if p.suffix.lower() not in allowed]
            if unsupported:
                raise ValueError(f"Unsupported file formats in {folder}: {unsupported[:5]}. "
                                 "TensorFlow decode_image expects jpg/jpeg/png/bmp; "
                                 "convert unsupported images before training using "
                                 "a separately documented process.")
            nested_images = [p for p in folder.rglob("*") if p.is_file() and
                             p.parent != folder and p.suffix.lower() in all_image_extensions]
            if nested_images:
                raise ValueError(f"Images unexpectedly nested beneath {folder}: "
                                 f"{nested_images[0]}")
            for image in files:
                relative = image.relative_to(root).as_posix()
                split_records.append({
                    "relative_path": relative, "split": split, "label": label,
                    "filename": image.name, "size_bytes": image.stat().st_size,
                    "sha256": sha256_file(image),
                })
            count_rows.append({"class": label, "split": split, "count": len(files)})
        if len(split_records) != expected_splits[split]:
            raise ValueError(f"{split}/ contains {len(split_records)} images; expected "
                             f"{expected_splits[split]} for 70/15/15 of 12469 unique images. "
                             "No clean images were moved or deleted.")
        records.extend(split_records)
        existing_csvs[split] = load_and_verify_label_csv(root, split, split_records)
        print(f"[PRESPLIT] Existing {split}: {len(split_records)} verified image entries")

    manifest = pd.DataFrame(records).sort_values(
        ["split", "label", "filename"], kind="stable").reset_index(drop=True)
    if len(manifest) != EXPECTED_IMAGES or manifest["label"].nunique() != EXPECTED_CLASSES:
        raise ValueError("Clean dataset must contain 12,469 SHA256-unique images and 15 classes")
    if manifest["relative_path"].duplicated().any():
        raise ValueError("Duplicate file paths found in the existing partition")
    # Match the EXACT per-class round(70%)/round(15%) logic of the user's split script.
    class_counts = (pd.DataFrame(count_rows).pivot(index="class", columns="split",
                        values="count").fillna(0).astype(int)
                    [["train", "validation", "test"]])
    class_counts["total"] = class_counts.sum(axis=1)
    for label, row in class_counts.iterrows():
        n = int(row["total"])
        if n == 0:
            raise ValueError(f"Empty class: {label}")
        for split, target in (("train", .70), ("validation", .15), ("test", .15)):
            actual = int(row[split]) / n
            if abs(actual - target) > .03:
                raise ValueError(f"Class {label}/{split}: actual proportion "
                                 f"{actual:.4f} differs from {target:.2f} by >3 points")
    class_counts.to_csv(results / "class_distribution.csv")
    (results / "class_distribution.txt").write_text(
        "Existing, untouched 70/15/15 partition (per-class counts)\n" +
        class_counts.to_string() + "\n", encoding="utf-8")

    # Reject byte-for-byte identical images across partitions (a definitive leakage).
    dupes = manifest[manifest.duplicated("sha256", keep=False)].copy()
    dupes.to_csv(results / "exact_duplicate_images.csv", index=False)
    cross = dupes.groupby("sha256")["split"].nunique() if len(dupes) else pd.Series(dtype=int)
    cross_ids = set(cross[cross > 1].index)
    if cross_ids:
        dupes[dupes["sha256"].isin(cross_ids)].to_csv(
            results / "EXACT_DUPLICATES_ACROSS_SPLITS.csv", index=False)
        raise RuntimeError(f"{len(cross_ids)} cross-partition exact-duplicate groups "
                           "detected. Training stopped to prevent leakage. "
                           "Review EXACT_DUPLICATES_ACROSS_SPLITS.csv; images untouched.")
    if len(dupes):
        print(f"[WARNING] {len(dupes)} duplicate-image rows within partitions; "
              "see exact_duplicate_images.csv")

    available_provenance = verify_provenance_metadata(existing_csvs, results)
    manifest_file = results / "split_manifest.csv"
    if manifest_file.is_file():
        previous = pd.read_csv(manifest_file, keep_default_na=False)
        fields = ["relative_path", "split", "label", "filename", "size_bytes", "sha256"]
        if not set(fields).issubset(previous):
            raise RuntimeError("Previous split_manifest.csv comes from an older or "
                               "different protocol. Archive results_3seed_sci_tflite_v3 before "
                               "running these new scripts. Your images are untouched.")
        old = previous[fields].sort_values("relative_path").reset_index(drop=True)
        new = manifest[fields].sort_values("relative_path").reset_index(drop=True)
        old["size_bytes"] = pd.to_numeric(old["size_bytes"], errors="raise").astype("int64")
        new["size_bytes"] = new["size_bytes"].astype("int64")
        if not old.equals(new):
            raise RuntimeError("Files in pre-split dataset have changed since the first "
                               "seed. Training stopped to prevent incomparable runs. "
                               "Restore dataset or archive old results; no files changed.")
        print("[PRESPLIT] Existing manifest has not changed; same images across seeds")
    else:
        manifest.to_csv(manifest_file, index=False)
        print("[PRESPLIT] Fixed manifest written; images NOT moved/copied/re-split")

    json_write(results / "split_info.json", {
        "source": "SHA256 deduplicated source dataset; clean class-stratified split seeded 42",
        "data_directories_immutable": True,
        "resplit_by_training_scripts": False,
        "split_seed_used_by_clean_dedup_split_script": SPLIT_SEED,
        "split_counts": expected_splits,
        "class_count": len(CLASS_NAMES),
        "csv_labels_verified": {k: existing_csvs[k] is not None for k in existing_csvs},
        "cross_partition_sha256_duplicates": 0,
        "provenance_columns_checked": available_provenance,
        "source_video_subject_disjoint_proven": False if not available_provenance else None,
        "note": "SHA256 exact de-duplication was completed BEFORE clean image-level splitting; this does NOT prove subject/video separation. "
                "dHash near duplicates are audited separately and require human assessment."
    })
    print("[PRESPLIT] Dataset checked, no copying/renaming/moving/deleting")
    return manifest


def dhash(image_path):
    # Perceptual similarity indicator, NOT proof of a common subject/video.
    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im).convert("L").resize((9, 8))
        arr = np.asarray(im, dtype=np.uint8)
    bits = arr[:, :-1] > arr[:, 1:]
    h = 0
    for bit in bits.flat:
        h = (h << 1) | int(bit)
    return h


def visual_similarity_audit(root, manifest, results):
    # A limited, deterministic, cross-split audit. High similarity must be
    # inspected by a human; a small Hamming distance is not proof of leakage.
    out_file = results / "visual_similarity_audit.csv"
    if out_file.exists():
        return
    print("[AUDIT] Creating perceptual near-duplicate candidate report...")
    paths = manifest["relative_path"].tolist()
    splits = manifest["split"].tolist()
    hashes = []
    for rel in paths:
        hashes.append(dhash(root / rel))
    buckets = defaultdict(list)
    pairs = []
    seen = set()
    overloaded_buckets = 0
    report_truncated = False
    for i, h in enumerate(hashes):
        for chunk in range(4):
            key = (chunk, (h >> (16 * chunk)) & 65535)
            candidates = buckets[key]
            if len(candidates) > 150:
                overloaded_buckets += 1
                candidates = candidates[-150:]
            for j in candidates:
                if splits[i] == splits[j]:
                    continue
                distance = (h ^ hashes[j]).bit_count()
                if distance > PERCEPTUAL_HAMMING_THRESHOLD:
                    continue
                pair = (j, i)
                if pair in seen:
                    continue
                seen.add(pair)
                pairs.append({
                    "image_a": paths[j], "split_a": splits[j],
                    "image_b": paths[i], "split_b": splits[i],
                    "dhash_distance": distance,
                })
                if len(pairs) >= MAX_REPORTED_VISUAL_PAIRS:
                    report_truncated = True
                    break
            buckets[key].append(i)
            if report_truncated:
                break
        if report_truncated:
            break
    pd.DataFrame(pairs, columns=["image_a", "split_a", "image_b",
                                 "split_b", "dhash_distance"]).to_csv(
                                     out_file, index=False)
    json_write(results / "visual_audit_info.json", {
        "candidate_pairs_reported": len(pairs),
        "max_reported_pairs": MAX_REPORTED_VISUAL_PAIRS,
        "audit_truncated_after_pair_limit": report_truncated,
        "dhash_threshold": PERCEPTUAL_HAMMING_THRESHOLD,
        "overloaded_bucket_events": overloaded_buckets,
        "note": "Screening is NOT exhaustive and NOT subject/video provenance proof. "
                "Review flagged pairs manually; a high-similarity match "
                "may reflect visual similarity rather than a duplicate.",
    })
    if pairs:
        print(f"[WARNING] {len(pairs)} near-duplicate candidates: {out_file}")
        print("[WARNING] Inspect possible leakage before using results for publication.")


def command_output(*args):
    try:
        output = subprocess.run(args, check=False, capture_output=True,
                                text=True, timeout=3)
        return output.stdout.strip() if output.returncode == 0 else None
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None


def measure_temperature():
    f = Path("/sys/class/thermal/thermal_zone0/temp")
    try:
        return float(f.read_text().strip()) / 1000.0
    except (OSError, ValueError):
        return None


def measure_arm_mhz():
    v = command_output("vcgencmd", "measure_clock", "arm")
    if v and "=" in v:
        try:
            return float(v.split("=", 1)[1]) / 1e6
        except ValueError:
            pass
    return None


def throttled_code():
    v = command_output("vcgencmd", "get_throttled")
    if v and "=" in v:
        try:
            return int(v.split("=", 1)[1].strip(), 16)
        except ValueError:
            pass
    return None


class HardwareMonitor(threading.Thread):
    def __init__(self, interval=1.0):
        super().__init__(daemon=True)
        self.interval = interval
        self.stopping = threading.Event()
        self.rows = []
        self.baseline_throttled = throttled_code()
        psutil.cpu_percent(interval=None)

    def run(self):
        while not self.stopping.is_set():
            self.rows.append({
                "utc_time": datetime.now(timezone.utc).isoformat(),
                "monotonic_s": time.perf_counter(),
                "temperature_c": measure_temperature(),
                "cpu_percent": psutil.cpu_percent(interval=None),
                "ram_percent": psutil.virtual_memory().percent,
                "arm_mhz": measure_arm_mhz(),
                "get_throttled_hex": (
                    hex(t) if (t := throttled_code()) is not None else None
                ),
            })
            self.stopping.wait(self.interval)

    def finish(self, csv_path):
        self.stopping.set()
        if self.is_alive():
            self.join(timeout=10)
        pd.DataFrame(self.rows).to_csv(csv_path, index=False)
        temps = [x["temperature_c"] for x in self.rows
                 if x["temperature_c"] is not None]
        clocks = [x["arm_mhz"] for x in self.rows
                  if x["arm_mhz"] is not None]
        codes = [int(x["get_throttled_hex"], 16) for x in self.rows
                 if x["get_throttled_hex"]]
        final_throttle = throttled_code()
        flag_names = {
            "undervoltage": 0,
            "frequency_capped": 1,
            "throttled": 2,
            "soft_temperature_limit": 3,
        }
        current_flags = {
            name: (bool(any(code & (1 << bit) for code in codes))
                   if codes else None)
            for name, bit in flag_names.items()
        }
        # Historical bits may predate the current workload.
        new_history_bits = None
        if self.baseline_throttled is not None and final_throttle is not None:
            new_history_bits = (final_throttle & ~self.baseline_throttled) & 0xF0000
        return {
            "samples": len(self.rows),
            "temp_min_c": min(temps) if temps else None,
            "temp_mean_c": float(np.mean(temps)) if temps else None,
            "temp_max_c": max(temps) if temps else None,
            "arm_mhz_min": min(clocks) if clocks else None,
            "arm_mhz_mean": float(np.mean(clocks)) if clocks else None,
            "arm_mhz_max": max(clocks) if clocks else None,
            "observed_current_undervoltage": current_flags["undervoltage"],
            "observed_current_frequency_capped": current_flags["frequency_capped"],
            "observed_current_throttling": current_flags["throttled"],
            "observed_current_soft_temperature_limit": current_flags["soft_temperature_limit"],
            "baseline_get_throttled_hex": (hex(self.baseline_throttled)
                                            if self.baseline_throttled is not None else None),
            "final_get_throttled_hex": (hex(final_throttle)
                                         if final_throttle is not None else None),
            "new_historical_throttling_bits_hex": (hex(new_history_bits)
                                                    if new_history_bits is not None else None),
            "throttling_evaluation_note": "get_throttled has historical latch bits; "
                                            "inspect samples, baseline, and clock frequency",
        }


def cooldown_before_inference():
    """Attempt to standardize inference start temperature across runs."""
    initial = measure_temperature()
    if initial is None or INFERENCE_START_TARGET_C is None:
        return {"initial_temp_c": initial, "start_temp_c": initial,
                "target_c": INFERENCE_START_TARGET_C, "target_met": None,
                "wait_s": 0.0}
    start = time.perf_counter()
    current = initial
    while current is not None and current > INFERENCE_START_TARGET_C:
        if time.perf_counter() - start >= COOLDOWN_MAX_SECONDS:
            break
        time.sleep(10)
        current = measure_temperature()
    elapsed = time.perf_counter() - start
    achieved = current is not None and current <= INFERENCE_START_TARGET_C
    if not achieved:
        print("[WARN] Inference thermal start target not reached; "
              "do not compare temperatures as controlled differences.")
    return {"initial_temp_c": initial, "start_temp_c": current,
            "target_c": INFERENCE_START_TARGET_C,
            "target_met": achieved, "wait_s": elapsed}


def setup_tensorflow():
    import tensorflow as tf
    try:
        tf.config.threading.set_intra_op_parallelism_threads(CPU_INTRA_THREADS)
        tf.config.threading.set_inter_op_parallelism_threads(CPU_INTER_THREADS)
    except RuntimeError as err:
        print("[WARN] Could not set TensorFlow threading:", err)
    tf.keras.mixed_precision.set_global_policy("float32")
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception as err:
        print("[WARN] Determinism not fully enabled:", err)
    return tf


def make_dataset(tf, root, data, class_names, training, seed):
    label_to_index = {name: i for i, name in enumerate(class_names)}
    paths = [str(root / rel) for rel in data["relative_path"]]
    labels = np.array([label_to_index[l] for l in data["label"]],
                      dtype=np.int32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(buffer_size=min(len(paths), EXPECTED_IMAGES), seed=seed,
                        reshuffle_each_iteration=True)

    def decode(filename, label):
        raw = tf.io.read_file(filename)
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        img = tf.ensure_shape(img, (None, None, 3))
        img = tf.image.resize(tf.cast(img, tf.float32), IMAGE_SIZE)
        # Keep range 0..255. Model's preprocessing is architecture-specific.
        return img, label

    ds = ds.map(decode, num_parallel_calls=2, deterministic=True)
    ds = ds.batch(TRAIN_BATCH_SIZE, drop_remainder=False)
    if training:
        # ONLY training images are augmented. Inference graph remains clean for
        # Keras and TFLite export, with identical behavior at prediction time.
        aug = tf.keras.Sequential([
            tf.keras.layers.RandomRotation(20.0/360.0, fill_mode="nearest", seed=seed),
            tf.keras.layers.RandomTranslation(0.2, 0.2, fill_mode="nearest",
                                              seed=seed + 1),
            tf.keras.layers.RandomFlip("horizontal", seed=seed + 2),
        ], name="train_dataset_augmentation")
        ds = ds.map(lambda images, labels: (aug(images, training=True), labels),
                    num_parallel_calls=1, deterministic=True)
    ds = ds.prefetch(1)
    options = tf.data.Options()
    options.experimental_deterministic = True
    ds = ds.with_options(options)
    return ds, labels


def build_model(tf, model_name, n_classes, seed):
    applications = tf.keras.applications
    constructors = {
        "MobileNetV2": applications.MobileNetV2,
        "MobileNetV3Small": applications.MobileNetV3Small,
        "MobileNetV3Large": applications.MobileNetV3Large,
        "EfficientNetB0": applications.EfficientNetB0,
        "EfficientNetV2B0": applications.EfficientNetV2B0,
        "NASNetMobile": applications.NASNetMobile,
    }
    if model_name not in constructors:
        raise ValueError(f"Unsupported model: {model_name}")
    base = constructors[model_name](
        include_top=False, weights="imagenet", input_shape=IMAGE_SIZE + (3,)
    )
    base.trainable = False
    layers = tf.keras.layers
    inputs = layers.Input(shape=IMAGE_SIZE + (3,), name="rgb_0_to_255")
    # Augmentation is applied to the TRAIN tf.data pipeline, not here.
    # This keeps the exported inference graph free of random augmentation ops.
    x = inputs
    if model_name in ("MobileNetV2", "NASNetMobile"):
        # These two models expect [-1, 1] rather than raw [0, 255].
        x = layers.Rescaling(1.0 / 127.5, offset=-1.0,
                             name="external_preprocessing")(x)
    # All other selected models include preprocessing with their default args.
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2, seed=seed)(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name=model_name)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_learning(history, output_dir, name):
    if not SAVE_PLOTS:
        return
    for metric in ("accuracy", "loss"):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(history.history[metric], label=f"Training {metric}")
        ax.plot(history.history["val_" + metric], label=f"Validation {metric}")
        ax.set(xlabel="Epoch", ylabel=metric.title(), title=f"{name}: {metric}")
        ax.grid(alpha=0.2)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"learning_{metric}.png", dpi=180)
        plt.close(fig)


def plot_confusion(y_true, y_pred, classes, output_dir):
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(classes)))
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(
        output_dir / "confusion_matrix.csv")
    if not SAVE_PLOTS:
        return
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, cmap="Blues")
    ax.set(xticks=np.arange(len(classes)), yticks=np.arange(len(classes)),
           xticklabels=classes, yticklabels=classes,
           xlabel="Predicted class", ylabel="True class",
           title="Held-out TEST confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=55, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.045)
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, str(value), ha="center", va="center", fontsize=7,
                color="white" if value > cm.max()/2 else "black")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)


def plot_roc(y_true, probs, classes, output_dir):
    if SAVE_PLOTS:
        fig, ax = plt.subplots(figsize=(9, 8))
    per_class_auc = {}
    for i, name in enumerate(classes):
        truth = (np.asarray(y_true) == i).astype(int)
        fpr, tpr, _ = roc_curve(truth, probs[:, i])
        score = float(auc(fpr, tpr))
        per_class_auc[name] = score
        if SAVE_PLOTS:
            ax.plot(fpr, tpr, linewidth=1.3, label=f"{name}: {score:.4f}")
    if SAVE_PLOTS:
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
        ax.set(xlabel="False positive rate", ylabel="True positive rate",
               title="One-vs-rest ROC curves — held-out TEST")
        ax.legend(fontsize=7, loc="lower right")
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(output_dir / "roc_ovr.png", dpi=180)
        plt.close(fig)
    return per_class_auc


def compute_test_metrics(y_true, probs, classes, output_dir):
    predicted = np.argmax(probs, axis=1)
    labels = np.arange(len(classes))
    results = {
        "test_accuracy": float(accuracy_score(y_true, predicted)),
        "test_precision_macro": float(precision_score(
            y_true, predicted, average="macro", zero_division=0)),
        "test_precision_weighted": float(precision_score(
            y_true, predicted, average="weighted", zero_division=0)),
        "test_recall_macro": float(recall_score(
            y_true, predicted, average="macro", zero_division=0)),
        "test_recall_weighted": float(recall_score(
            y_true, predicted, average="weighted", zero_division=0)),
        "test_f1_macro": float(f1_score(
            y_true, predicted, average="macro", zero_division=0)),
        "test_f1_weighted": float(f1_score(
            y_true, predicted, average="weighted", zero_division=0)),
        "test_roc_auc_ovr_macro": float(roc_auc_score(
            y_true, probs, labels=labels, multi_class="ovr", average="macro")),
        "test_roc_auc_ovr_weighted": float(roc_auc_score(
            y_true, probs, labels=labels, multi_class="ovr", average="weighted")),
    }
    report = classification_report(y_true, predicted, labels=labels,
                                   target_names=classes, zero_division=0,
                                   output_dict=True)
    pd.DataFrame(report).transpose().to_csv(output_dir / "classification_report.csv")
    plot_confusion(y_true, predicted, classes, output_dir)
    per_class_auc = plot_roc(y_true, probs, classes, output_dir)
    json_write(output_dir / "roc_auc_per_class.json", per_class_auc)
    return results


def load_single_image(tf, path):
    data = tf.io.read_file(str(path))
    img = tf.io.decode_image(data, channels=3, expand_animations=False)
    img = tf.ensure_shape(img, (None, None, 3))
    img = tf.image.resize(tf.cast(img, tf.float32), IMAGE_SIZE)
    return tf.expand_dims(img, axis=0)


def balanced_benchmark_sample(test_data, classes):
    per_class = max(1, BENCHMARK_SAMPLES // len(classes))
    samples = []
    for i, name in enumerate(classes):
        sub = test_data[test_data["label"] == name]
        samples.append(sub.sample(n=min(per_class, len(sub)),
                                  random_state=98765 + i))
    return pd.concat(samples, ignore_index=True).sort_values(
        "relative_path").reset_index(drop=True)


def batch1_benchmark(tf, model, root, test_data, classes, run_dir):
    benchmark_data = balanced_benchmark_sample(test_data, classes)
    paths = [root / p for p in benchmark_data["relative_path"]]

    @tf.function(input_signature=[tf.TensorSpec((1, 224, 224, 3), tf.float32)])
    def infer(x):
        return model(x, training=False)

    example = load_single_image(tf, paths[0])
    for _ in range(BENCHMARK_WARMUPS):
        _ = infer(example).numpy()  # synchronizes device computation
    rows = []
    total_frames = 0
    total_model_s = 0.0
    total_e2e_s = 0.0
    for rep in range(BENCHMARK_REPEATS):
        rep_model_s, rep_e2e_s = 0.0, 0.0
        for path in paths:
            start = time.perf_counter()
            img = load_single_image(tf, path)  # file I/O + decode + resize
            after_preprocess = time.perf_counter()
            _ = infer(img).numpy()
            end = time.perf_counter()
            preprocessing_s = after_preprocess - start
            model_s = end - after_preprocess
            e2e_s = end - start
            rows.append({
                "repeat": rep + 1,
                "filename": path.name,
                "preprocess_ms": preprocessing_s * 1000,
                "model_only_ms": model_s * 1000,
                "stored_image_e2e_ms": e2e_s * 1000,
            })
            rep_model_s += model_s
            rep_e2e_s += e2e_s
        total_frames += len(paths)
        total_model_s += rep_model_s
        total_e2e_s += rep_e2e_s
    pd.DataFrame(rows).to_csv(run_dir / "inference_batch1_measurements.csv",
                              index=False)
    model_ms = [r["model_only_ms"] for r in rows]
    e2e_ms = [r["stored_image_e2e_ms"] for r in rows]
    # Throughput = images / summed measured latencies, not video-camera FPS.
    return {
        "benchmark_images_per_repeat": len(paths),
        "benchmark_repeats": BENCHMARK_REPEATS,
        "batch1_model_latency_mean_ms": float(np.mean(model_ms)),
        "batch1_model_latency_median_ms": float(np.median(model_ms)),
        "batch1_model_latency_p95_ms": float(np.percentile(model_ms, 95)),
        "batch1_model_fps": total_frames / total_model_s,
        "batch1_stored_image_e2e_mean_ms": float(np.mean(e2e_ms)),
        "batch1_stored_image_e2e_p95_ms": float(np.percentile(e2e_ms, 95)),
        "batch1_stored_image_e2e_fps": total_frames / total_e2e_s,
        "batch1_meets_model_only_25fps_target": (
            total_frames / total_model_s >= APPLICATION_FPS_TARGET
        ),
        "timing_note": "CPU TensorFlow FP32; batch=1; no camera, display or "
                       "video capture. Model-only excludes decode/resize; "
                       "stored-image E2E includes filesystem read, decode, resize, infer.",
    }


def convert_and_benchmark_tflite(tf, model, root, test_df, classes, run_dir):
    """Built-in-only TFLite FP32. Verification, real interpretation & speed.

    A conversion failing on a specific TF/Pi version is explicitly reported.
    The TensorFlow/Keras model's primary test/throughput results remain valid;
    no missing .tflite value is invented or silently replaced with a Flex model.
    """
    tflite_file = run_dir / "best_model_fp32.tflite"
    state_file = run_dir / "tflite_conversion_status.json"
    output = {
        "tflite_status": "not_started",
        "tflite_file_mb": None,
        "tflite_probability_max_abs_diff": None,
        "tflite_prediction_agreement": None,
        "tflite_test_sample_n": None,
        "tflite_model_fps": None,
        "tflite_stored_image_e2e_fps": None,
        "tflite_latency_mean_ms": None,
        "tflite_latency_p95_ms": None,
        "tflite_inference_temp_max_c": None,
        "tflite_current_throttling_observed": None,
    }
    try:
        # Do not save optimizer/training metadata in TFLite. No quantization,
        # no TF Select/Flex/custom ops: genuine builtin FP32 deployable model.
        inference_only = tf.keras.Model(inputs=model.inputs, outputs=model.outputs,
                                        name=model.name + "_inference_only")
        converter = tf.lite.TFLiteConverter.from_keras_model(inference_only)
        converter.optimizations = []
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        converter.allow_custom_ops = False
        try:
            flatbuffer = converter.convert()
            route = "keras_direct"
        except Exception as first_error:
            # Official alternate conversion path: SavedModel. This can help
            # where a particular TF/Keras version cannot convert Keras directly.
            import tempfile
            print("[TFLITE] Direct conversion failed; trying SavedModel fallback:",
                  str(first_error)[:200], flush=True)
            with tempfile.TemporaryDirectory(prefix="tflite_savedmodel_",
                                             dir=run_dir) as temp_parent:
                saved_model_dir = str(Path(temp_parent) / "export")
                if hasattr(inference_only, "export"):
                    inference_only.export(saved_model_dir)
                else:
                    tf.saved_model.save(inference_only, saved_model_dir)
                converter2 = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
                converter2.optimizations = []
                converter2.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
                converter2.allow_custom_ops = False
                flatbuffer = converter2.convert()
                route = "saved_model_fallback"
        output["tflite_conversion_route"] = route
        if not flatbuffer:
            raise RuntimeError("TFLite converter returned an empty FlatBuffer")
        temporary_file = run_dir / "best_model_fp32.partial"
        temporary_file.write_bytes(flatbuffer)
        os.replace(temporary_file, tflite_file)
        del flatbuffer
        # A valid file size is not enough: MUST load and actually run it.
        interpreter = tf.lite.Interpreter(model_path=str(tflite_file),
                                          num_threads=TFLITE_THREADS)
        interpreter.allocate_tensors()
        inputs = interpreter.get_input_details()
        outputs = interpreter.get_output_details()
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError("TFLite must have one input and one output")
        xdetail, ydetail = inputs[0], outputs[0]
        if xdetail["dtype"] != np.float32 or ydetail["dtype"] != np.float32:
            raise RuntimeError("Converted model not float32 in/out; protocol violation")
        xshape = [int(v) for v in xdetail["shape"]]
        if xshape != [1, 224, 224, 3]:
            # Support dynamic batch where fixed batch1 was not preserved.
            if all(v in (-1, 1) for v in xshape[:1]) and xshape[1:] == [224,224,3]:
                interpreter.resize_tensor_input(xdetail["index"], [1,224,224,3])
                interpreter.allocate_tensors()
                xdetail = interpreter.get_input_details()[0]
                ydetail = interpreter.get_output_details()[0]
            else:
                raise RuntimeError(f"Unexpected TFLite input shape: {xshape}")
        benchmark = balanced_benchmark_sample(test_df, classes)
        paths = [root / r for r in benchmark["relative_path"]]
        if not paths:
            raise RuntimeError("No TFLite verification images")

        def tflite_predict(batch):
            array = np.asarray(batch, dtype=np.float32)
            interpreter.set_tensor(xdetail["index"], array)
            interpreter.invoke()
            return interpreter.get_tensor(ydetail["index"])

        verified = []
        for path in paths[:min(TFLITE_VERIFY_IMAGES, len(paths))]:
            image_tensor = load_single_image(tf, path)
            reference = np.asarray(model(image_tensor, training=False).numpy(),
                                   dtype=np.float32)
            candidate = tflite_predict(image_tensor.numpy())
            if reference.shape != candidate.shape or reference.shape != (1,len(classes)):
                raise RuntimeError(f"Keras/TFLite output shapes differ: "
                                   f"{reference.shape}, {candidate.shape}")
            if not np.all(np.isfinite(candidate)):
                raise RuntimeError("TFLite generated non-finite predictions")
            verified.append({
                "relative_path": path.relative_to(root).as_posix(),
                "keras_argmax": classes[int(np.argmax(reference))],
                "tflite_argmax": classes[int(np.argmax(candidate))],
                "argmax_match": bool(np.argmax(reference) == np.argmax(candidate)),
                "max_probability_abs_difference": float(np.max(np.abs(reference-candidate))),
            })
        pd.DataFrame(verified).to_csv(run_dir / "tflite_keras_equivalence.csv", index=False)
        max_diff = max(row["max_probability_abs_difference"] for row in verified)
        accuracy_agreement = sum(x["argmax_match"] for x in verified) / len(verified)
        output.update({
            "tflite_test_sample_n": len(verified),
            "tflite_probability_max_abs_diff": max_diff,
            "tflite_prediction_agreement": accuracy_agreement,
        })
        if max_diff > TFLITE_PROBABILITY_ATOL:
            raise RuntimeError(f"TFLite/Keras max probability difference {max_diff:.6g} "
                               f"exceeds registered threshold {TFLITE_PROBABILITY_ATOL}")
        if TFLITE_REQUIRE_ARGMAX_PARITY and accuracy_agreement < 1.0:
            raise RuntimeError("Keras and TFLite predict different classes on the "
                               "verification subset; inspect equivalence.csv")

        # TFLite benchmark is kept SEPARATE from TensorFlow/Keras FPS.
        # Cool after converter, so benchmark is not run immediately while hot.
        tflite_cooldown = cooldown_before_inference()
        json_write(run_dir / "tflite_thermal_start.json", tflite_cooldown)
        example = load_single_image(tf, paths[0]).numpy()
        for _ in range(BENCHMARK_WARMUPS):
            tflite_predict(example)
        rows = []
        monitor = HardwareMonitor(interval=MONITOR_INTERVAL_S)
        monitor.start()
        try:
            for repetition in range(1, BENCHMARK_REPEATS + 1):
                for path in paths:
                    begin = time.perf_counter()
                    image = load_single_image(tf, path).numpy()
                    preproc_end = time.perf_counter()
                    _ = tflite_predict(image)
                    end = time.perf_counter()
                    rows.append({"repeat": repetition,
                                 "file": path.relative_to(root).as_posix(),
                                 "preprocess_ms": (preproc_end-begin)*1000,
                                 "tflite_model_ms": (end-preproc_end)*1000,
                                 "tflite_stored_image_e2e_ms": (end-begin)*1000})
        finally:
            tflite_hw = monitor.finish(run_dir / "hardware_tflite_inference.csv")
        json_write(run_dir / "tflite_monitor_summary.json", tflite_hw)
        pd.DataFrame(rows).to_csv(run_dir / "tflite_inference_batch1_measurements.csv",
                                  index=False)
        model_ms = np.array([r["tflite_model_ms"] for r in rows], dtype=float)
        e2e_ms = np.array([r["tflite_stored_image_e2e_ms"] for r in rows], dtype=float)
        output.update({
            "tflite_status": "verified",
            "tflite_file_mb": tflite_file.stat().st_size/1e6,
            "tflite_model_fps": 1000.0/float(model_ms.mean()),
            "tflite_stored_image_e2e_fps": 1000.0/float(e2e_ms.mean()),
            "tflite_latency_mean_ms": float(model_ms.mean()),
            "tflite_latency_p95_ms": float(np.percentile(model_ms, 95)),
            "tflite_inference_temp_max_c": tflite_hw["temp_max_c"],
            "tflite_current_throttling_observed": tflite_hw["observed_current_throttling"],
        })
        json_write(state_file, output)
        return output
    except Exception as exc:
        output["tflite_status"] = "failed_conversion_or_validation_or_benchmark"
        output["tflite_failure_reason"] = f"{type(exc).__name__}: {exc}"
        output["tflite_file_mb"] = None  # cannot claim validated deployment size
        output["tflite_model_fps"] = None
        output["tflite_stored_image_e2e_fps"] = None
        output["tflite_latency_mean_ms"] = None
        output["tflite_latency_p95_ms"] = None
        # Don't leave behind a misleading file if validation failed.
        if tflite_file.exists():
            tflite_file.rename(run_dir / "TFLITE_UNVERIFIED_DO_NOT_REPORT.binary")
        json_write(state_file, output)
        (run_dir / "tflite_error_traceback.txt").write_text(traceback.format_exc(),
                                                               encoding="utf-8")
        print("[TFLITE WARNING] Conversion/verification failed. "
              f"Keras test metrics remain valid; {output['tflite_failure_reason']}",
              flush=True)
        return output


def sustained_inference(tf, model, root, test_data, classes, run_dir):
    """Track throughput and per-image latency in consecutive 10-second bins.

    Uses already decoded CPU tensors (NO camera, NO filesystem in the loop).
    """
    subset = balanced_benchmark_sample(test_data, classes).head(8)
    inputs = [load_single_image(tf, root / rel)
              for rel in subset["relative_path"]]

    @tf.function(input_signature=[tf.TensorSpec((1, 224, 224, 3), tf.float32)])
    def infer(x):
        return model(x, training=False)

    for _ in range(BENCHMARK_WARMUPS):
        _ = infer(inputs[0]).numpy()
    t0 = time.perf_counter()
    count = 0
    durations = defaultdict(list)
    end_target = t0 + SUSTAINED_SECONDS
    while True:
        a = time.perf_counter()
        if a >= end_target:
            break
        _ = infer(inputs[count % len(inputs)]).numpy()
        b = time.perf_counter()
        durations[int((a - t0) // 10)].append((b - a) * 1000)
        count += 1
    elapsed = time.perf_counter() - t0
    n_bins = int(math.ceil(SUSTAINED_SECONDS / 10))
    rows = []
    for i in range(n_bins):
        samples = np.array(durations.get(i, []), dtype=float)
        # For 10-sec scheduled windows, use actual schedule length, not number of calls.
        window_s = min(10, SUSTAINED_SECONDS - 10 * i)
        rows.append({
            "interval_index": i,
            "interval_start_s": i * 10,
            "interval_end_s": i * 10 + window_s,
            "inferences": len(samples),
            "inferences_per_s": len(samples) / window_s,
            "latency_mean_ms": float(samples.mean()) if len(samples) else None,
            "latency_p95_ms": float(np.percentile(samples, 95)) if len(samples) else None,
        })
    pd.DataFrame(rows).to_csv(run_dir / "sustained_10s_fps_latency.csv", index=False)
    first = [r["inferences_per_s"] for r in rows[:min(3,len(rows))]]
    last = [r["inferences_per_s"] for r in rows[-min(3,len(rows)):]]
    return {
        "sustained_inference_s": elapsed,
        "sustained_inferences": count,
        "sustained_model_fps": count / elapsed,
        "sustained_first_30s_fps": float(np.mean(first)),
        "sustained_last_30s_fps": float(np.mean(last)),
        "sustained_last_to_first_ratio": (float(np.mean(last)/np.mean(first))
            if np.mean(first) > 0 else None),
        "sustained_start_monotonic_s": t0,
        "sustained_end_monotonic_s": t0 + elapsed,
        "sustained_note": "Pre-decoded tensors, model-only CPU inference. "
                          "Neither camera acquisition nor video processing measured.",
    }


def align_sustained_thermal_trace(run_dir, sustained):
    """Join periodic temperature/clock observations to 10-s throughput bins."""
    timeline = pd.read_csv(run_dir / "sustained_10s_fps_latency.csv")
    hardware = pd.read_csv(run_dir / "hardware_inference.csv")
    t0, t1 = sustained["sustained_start_monotonic_s"], sustained["sustained_end_monotonic_s"]
    if len(hardware):
        hardware = hardware[(hardware["monotonic_s"] >= t0) &
                            (hardware["monotonic_s"] <= t1)].copy()
        hardware["interval_index"] = np.floor(
            (hardware["monotonic_s"] - t0) / 10).astype(int)
        group = hardware.groupby("interval_index")
        for column in ("temperature_c", "arm_mhz", "cpu_percent", "ram_percent"):
            if column in hardware.columns:
                means = group[column].mean()
                timeline[column + "_mean"] = timeline["interval_index"].map(means)
        if "temperature_c" in hardware.columns:
            maximum = group["temperature_c"].max()
            timeline["temperature_c_max"] = timeline["interval_index"].map(maximum)
    timeline.to_csv(run_dir / "sustained_10s_fps_temperature_clock.csv", index=False)
    if SAVE_PLOTS and len(timeline):
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(timeline["interval_end_s"], timeline["inferences_per_s"],
                marker="o", label="Model-only inference/s")
        ax.set(xlabel="Elapsed sustained inference (s)",
               ylabel="Model-only inferences/s", title="Sustained inference trajectory")
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(run_dir / "sustained_fps_trajectory.png", dpi=180)
        plt.close(fig)

def system_metadata(tf, results):
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": sys.version,
        "tensorflow": tf.__version__,
        "keras": getattr(tf.keras, "__version__", "not separately reported"),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "logical_cpus": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total/1e9, 3),
        "visible_gpu_devices": [str(x) for x in tf.config.list_physical_devices("GPU")],
        "cpu_intra_threads": CPU_INTRA_THREADS,
        "cpu_inter_threads": CPU_INTER_THREADS,
        "input_shape": [224, 224, 3],
        "input_layout": "existing_Desktop_har_train_validation_test_15_class_folders",
        "image_dtype": "float32",
        "seed_values": TRAINING_SEEDS,
        "cooling_configuration_reported": COOLING_CONFIGURATION,
        "ambient_temperature_c_measured": AMBIENT_TEMPERATURE_C,
        "power_meter": POWER_METER,
        "protocol_fingerprint": protocol_fingerprint(),
        "data_fingerprint": data_fingerprint(results),
        "workload": "CPU-only TF float32 static image classification",
        "vcgencmd_version": command_output("vcgencmd", "version"),
        "lscpu": command_output("lscpu"),
    }
    json_write(results / "system_and_protocol.json", metadata)


def write_protocol_notes(results):
    note = f"""REPRODUCIBILITY AND INTERPRETATION NOTES
========================================
Dataset: Kaggle meetnagadia/human-action-recognition-har-dataset
Task: STATIC IMAGE-BASED action classification, 15 classes.
Data: original 12,600 labeled images; 111 extra SHA256 copies omitted.
      20 visually confirmed near-duplicate images excluded after the split.
      12,469 unique images in the CLEAN derived split. Kaggle's 5,400 unlabeled
      competition test images must NOT be treated as labeled ground truth.
Split: clean split performed by prepare_dataset.py, random.Random({SPLIT_SEED}) and
       per-class shuffle. The scripts DO NOT RE-SPLIT any images.
       PREEXISTING CLEAN train/validation/test = 8742/1866/1861, image-level.
       Exact split sizes and class labels are verified. Optional separate
       label CSVs are cross-checked against folder labels.
       Byte-identical images across splits cause an error and halt.
       Image-level random splits do NOT prove source-video/subject independence.
Training seeds: {TRAINING_SEEDS}, all use exactly the same held-out test set.
Execution: train_models.py --seeds 1; then train_models.py --seeds 2 3.
Seed 2 -> seed 3: at least {SEED2_TO_SEED3_REST_SECONDS} sec of experiment-controlled pause,
then additional passive cooldown attempt to <= {INFERENCE_START_TARGET_C} C.
Only 3 fixed training seeds are repeated: not independent datasets.
Early stopping: validation loss, patience={PATIENCE}, best validation-loss
                weights restored and independently evaluated on TEST.
Base models: ImageNet, frozen. Shared head: GAP + Dropout(0.2) + Softmax.
Optimizer: Adam {LEARNING_RATE}; batch size: {TRAIN_BATCH_SIZE};
maximum epochs: {MAX_EPOCHS}. Training-only random flip, rotation and shift.
Preprocessing: MobileNetV2/NASNet -> [-1,1]; EfficientNet B0/V2B0 and
MobileNetV3 variants include their own default input preprocessing.
Metrics: held-out accuracy, per-class scores, macro/weighted precision,
recall, F1, one-vs-rest macro/weighted ROC-AUC. Report mean and SD across
3 training seeds, NOT across independently sampled subjects/datasets.
Benchmark: CPU TensorFlow, batch=1, 224x224, warmups={BENCHMARK_WARMUPS},
{BENCHMARK_REPEATS} repetitions, class-balanced {BENCHMARK_SAMPLES} test images.
Model-only latency excludes image loading/decoding/resizing; stored-image
E2E includes them. Camera acquisition/display is NOT measured. The operational
{APPLICATION_FPS_TARGET:g} FPS threshold is illustrative and does NOT certify live-video HAR.
Sustained loop: {SUSTAINED_SECONDS} seconds per model x seed; 10-s FPS bins; inference-only
CPU/RAM/temp/ARM-frequency/get_throttled logs are separate from training logs.
Thermal start target: <= {INFERENCE_START_TARGET_C} C, up to
{COOLDOWN_MAX_SECONDS} s passive cooldown; unsuccessful stabilization is logged
and should limit the interpretation of inter-model temperature differences.
Cooler: {COOLING_CONFIGURATION or 'NOT RECORDED — enter actual cooler above'}
Ambient: {AMBIENT_TEMPERATURE_C if AMBIENT_TEMPERATURE_C is not None else 'NOT MEASURED'}
Electrical power or energy: NOT MEASURED. No energy-efficiency claims.
Model size comparison: serialized full Keras (.keras) and separately converted,
verified builtin-only non-quantized FLOAT32 TFLite (.tflite), MB=10^6 bytes.
TFLite equivalence uses {TFLITE_VERIFY_IMAGES} fixed test images, max probability
abs difference <= {TFLITE_PROBABILITY_ATOL}; require identical predicted labels.
Failed TFLite conversions/verification are explicitly marked missing, NEVER estimated.
TFLite batch-1 inference FPS uses {TFLITE_THREADS} CPU threads, same {BENCHMARK_WARMUPS}
warmups and {BENCHMARK_REPEATS} x {BENCHMARK_SAMPLES} stored-image test samples;
it is distinct from TensorFlow/Keras CPU FP32 inference FPS.
No quantization, GPU, external accelerator, Select TF Ops or custom Flex ops.
Augmentation is performed in TRAIN data pipeline only; no augmentation
operations appear in the Keras inference graph exported to TFLite.
A frozen ImageNet backbone with newly trained classification head is transfer learning,
NOT end-to-end fine-tuning of all convolutional layers.
Temporal dynamics/video-level action recognition: NOT EVALUATED.
Different recording subjects/scenes/videos cannot be asserted independent
unless the original dataset includes verifiable group identifiers.
Visual similarity screening is indicative, can miss near-duplicates and
needs human review; a false positive does not establish video overlap.
No model tuning should use the independent test split. Model choice based
on test ranking can introduce selection bias if the chosen winner is later
reported as an unbiased final selected-model estimate.
Three seeds quantify training stochasticity on ONE fixed dataset split; this
is not generalization evidence over new subjects, sources or independent data.
These scripts do NOT author the literature comparison, justify dataset origin,
measure electrical power, or demonstrate live-camera/video throughput.
"""
    (results / "protocol_notes.txt").write_text(note, encoding="utf-8")


def run_one(tf, root, results, manifest, classes, model_name, seed):
    run_dir = results / model_name / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    final_json = run_dir / "run_metrics.json"
    if final_json.is_file():
        existing = json.loads(final_json.read_text(encoding="utf-8"))
        verify_completed_run(existing, model_name, seed, results, tf)
        if RETRY_TFLITE_FAILED and existing.get("tflite_status") != "verified":
            saved_keras = run_dir / "best_model.keras"
            if not saved_keras.exists():
                raise FileNotFoundError(f"Cannot retry conversion, missing {saved_keras}")
            print(f"[TFLITE RETRY] Loading previously trained {model_name} seed={seed}")
            saved_model = tf.keras.models.load_model(saved_keras, compile=False)
            test_df = manifest[manifest["split"] == "test"].reset_index(drop=True)
            new_result = convert_and_benchmark_tflite(
                tf, saved_model, root, test_df, classes, run_dir)
            existing.update(new_result)
            json_write(final_json, existing)
            del saved_model
            tf.keras.backend.clear_session()
            gc.collect()
        else:
            print(f"[SKIP] Verified existing complete run: {model_name}, seed={seed}")
        return existing

    print(f"\n[RUN] {model_name} seed={seed}", flush=True)
    training_thermal_start = cooldown_before_inference()
    tf.keras.backend.clear_session()
    gc.collect()
    tf.keras.utils.set_random_seed(seed)

    train_df = manifest[manifest["split"] == "train"].reset_index(drop=True)
    val_df = manifest[manifest["split"] == "validation"].reset_index(drop=True)
    test_df = manifest[manifest["split"] == "test"].reset_index(drop=True)
    train_ds, _ = make_dataset(tf, root, train_df, classes, training=True,
                               seed=seed)
    val_ds, _ = make_dataset(tf, root, val_df, classes, training=False,
                             seed=seed)
    test_ds, y_test = make_dataset(tf, root, test_df, classes, training=False,
                                   seed=seed)
    model = build_model(tf, model_name, len(classes), seed)
    params = int(model.count_params())
    trainable_params = int(sum(np.prod(tuple(w.shape)) for w
                               in model.trainable_weights))

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", mode="min", patience=PATIENCE,
            restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(run_dir / "best.weights.h5"),
            monitor="val_loss", mode="min", save_best_only=True,
            save_weights_only=True),
        tf.keras.callbacks.CSVLogger(str(run_dir / "epoch_history.csv")),
        tf.keras.callbacks.TerminateOnNaN(),
    ]
    mon_train = HardwareMonitor(interval=MONITOR_INTERVAL_S)
    mon_train.start()
    train_start = time.perf_counter()
    try:
        history = model.fit(train_ds, validation_data=val_ds,
                            epochs=MAX_EPOCHS, callbacks=callbacks,
                            verbose=2)
    finally:
        train_seconds = time.perf_counter() - train_start
        train_hw = mon_train.finish(run_dir / "hardware_training.csv")

    # Explicitly load best val_loss checkpoint for consistency across versions.
    model.load_weights(str(run_dir / "best.weights.h5"))
    plot_learning(history, run_dir, model_name)
    val_stats = model.evaluate(val_ds, verbose=0, return_dict=True)
    # Report comparable train/validation accuracy on non-augmented images.
    # This gap is DESCRIPTIVE and does not establish generalization.
    train_eval_ds, _ = make_dataset(tf, root, train_df, classes, training=False,
                                    seed=seed)
    train_eval_stats = model.evaluate(train_eval_ds, verbose=0, return_dict=True)
    del train_eval_ds

    # Independent TEST used only after training/selection is finalized.
    test_probs = model.predict(test_ds, verbose=0)
    if len(test_probs) != len(test_df):
        raise RuntimeError("Incorrect number of test predictions")
    class_to_idx = {label: i for i, label in enumerate(classes)}
    prediction_table = test_df[["relative_path", "label"]].copy()
    prediction_table["predicted_label"] = [classes[i]
        for i in np.argmax(test_probs, axis=1)]
    prediction_table["true_index"] = [class_to_idx[x]
        for x in prediction_table["label"]]
    prediction_table["confidence"] = np.max(test_probs, axis=1)
    prediction_table.to_csv(run_dir / "heldout_test_predictions.csv", index=False)
    test_metrics = compute_test_metrics(y_test, test_probs, classes, run_dir)
    del test_probs
    gc.collect()

    # Attempt standardized thermal starting point after training; log failure.
    thermal_start = cooldown_before_inference()
    # Standardized batch-1 benchmark + sustained inference thermal trace.
    mon_inf = HardwareMonitor(interval=MONITOR_INTERVAL_S)
    mon_inf.start()
    try:
        bench = batch1_benchmark(tf, model, root, test_df, classes, run_dir)
        sustained = sustained_inference(tf, model, root, test_df, classes, run_dir)
    finally:
        inference_hw = mon_inf.finish(run_dir / "hardware_inference.csv")
    align_sustained_thermal_trace(run_dir, sustained)

    model_bytes = None
    if SAVE_BEST_MODELS:
        saved = run_dir / "best_model.keras"
        model.save(saved)
        model_bytes = saved.stat().st_size

    tflite = (convert_and_benchmark_tflite(tf, model, root, test_df, classes, run_dir)
              if TFLITE_ENABLED else {"tflite_status":"not_enabled", "tflite_file_mb":None})

    hist = history.history
    best_val_epoch = int(np.argmin(hist["val_loss"])) + 1
    result = {
        "model": model_name,
        "seed": seed,
        "protocol_fingerprint": protocol_fingerprint(),
        "data_fingerprint": data_fingerprint(results),
        "tensorflow_version": tf.__version__,
        "cooling_configuration": COOLING_CONFIGURATION,
        "measured_ambient_temperature_c": AMBIENT_TEMPERATURE_C,
        "training_seconds": train_seconds,
        "training_start_temp_c": training_thermal_start["start_temp_c"],
        "training_start_target_met": training_thermal_start["target_met"],
        "epochs_completed": len(hist["loss"]),
        "best_validation_loss_epoch": best_val_epoch,
        "peak_validation_accuracy": float(max(hist["val_accuracy"])),
        "validation_accuracy_at_best_loss": float(
            hist["val_accuracy"][best_val_epoch - 1]),
        "training_accuracy_at_best_loss": float(train_eval_stats["accuracy"]),
        "train_minus_val_accuracy_gap_at_best_loss": (
            float(train_eval_stats["accuracy"]) - float(val_stats["accuracy"])),
        "restored_validation_accuracy": float(val_stats["accuracy"]),
        "restored_validation_loss": float(val_stats["loss"]),
        "total_parameters": params,
        "total_parameters_m": params / 1e6,
        "trainable_parameters": trainable_params,
        "saved_model_mb": model_bytes / 1e6 if model_bytes else None,
        "keras_model_size_mb": model_bytes / 1e6 if model_bytes else None,
        **tflite,
        "max_training_temp_c": train_hw["temp_max_c"],
        "inference_start_temp_c": thermal_start["start_temp_c"],
        "thermal_start_target_met": thermal_start["target_met"],
        "inference_cooldown_wait_s": thermal_start["wait_s"],
        "max_inference_temp_c": inference_hw["temp_max_c"],
        "inference_min_arm_mhz": inference_hw["arm_mhz_min"],
        "inference_current_throttling_observed": inference_hw[
            "observed_current_throttling"],
        "inference_current_undervoltage_observed": inference_hw[
            "observed_current_undervoltage"],
        "inference_frequency_capped_observed": inference_hw[
            "observed_current_frequency_capped"],
        "inference_new_historical_throttling_bits": inference_hw[
            "new_historical_throttling_bits_hex"],
        **test_metrics,
        **bench,
        **sustained,
    }
    json_write(run_dir / "training_monitor_summary.json", train_hw)
    json_write(run_dir / "inference_monitor_summary.json", inference_hw)
    json_write(final_json, result) # marks run fully complete for resumption
    print(f"[RESULT] {model_name}, seed={seed}: test acc="
          f"{100*result['test_accuracy']:.2f}%, batch1 model-only "
          f"FPS={result['batch1_model_fps']:.2f}")
    del model, train_ds, val_ds, test_ds
    tf.keras.backend.clear_session()
    gc.collect()
    return result


def summarize(results, all_results):
    """Incremental model/seed comparison. Never fabricate missing runs or SD."""
    if not all_results:
        return
    df = pd.DataFrame(all_results)
    if df.duplicated(["model", "seed"]).any():
        raise RuntimeError("Duplicate seed/model metrics detected")
    if not set(df["seed"]).issubset(set(TRAINING_SEEDS)):
        raise RuntimeError("Unexpected training seed in results; only 1,2,3 allowed")
    if df["protocol_fingerprint"].nunique() != 1 or df["data_fingerprint"].nunique() != 1:
        raise RuntimeError("Cannot compare metrics from differing protocols/datasets")
    if df["tensorflow_version"].nunique() != 1:
        raise RuntimeError("Do not mix TensorFlow versions across seeds")
    df.sort_values(["model", "seed"]).to_csv(results / "ALL_SEEDS_PER_RUN.csv", index=False)
    columns = [
        "test_accuracy", "test_precision_macro", "test_precision_weighted",
        "test_recall_macro", "test_recall_weighted", "test_f1_macro",
        "test_f1_weighted", "test_roc_auc_ovr_macro", "test_roc_auc_ovr_weighted",
        "peak_validation_accuracy", "validation_accuracy_at_best_loss",
        "training_accuracy_at_best_loss", "train_minus_val_accuracy_gap_at_best_loss",
        "batch1_model_latency_mean_ms", "batch1_model_latency_p95_ms",
        "batch1_stored_image_e2e_mean_ms", "batch1_model_fps",
        "batch1_stored_image_e2e_fps", "sustained_model_fps",
        "sustained_first_30s_fps", "sustained_last_30s_fps",
        "sustained_last_to_first_ratio", "max_training_temp_c",
        "max_inference_temp_c", "training_seconds", "total_parameters",
        "trainable_parameters", "total_parameters_m", "saved_model_mb",
        "keras_model_size_mb", "tflite_file_mb", "tflite_model_fps",
        "tflite_stored_image_e2e_fps", "tflite_latency_mean_ms",
        "tflite_latency_p95_ms", "tflite_inference_temp_max_c",
        "tflite_probability_max_abs_diff", "tflite_prediction_agreement",
        "inference_min_arm_mhz",
    ]
    rows = []
    for model in MODEL_NAMES:
        group = df[df["model"] == model]
        if group.empty:
            continue
        row = {"model": model, "n_seeds": int(group["seed"].nunique()),
               "seeds": ",".join(str(x) for x in sorted(group["seed"])),
               "all_3_seeds_complete": set(group["seed"]) == {1,2,3},
               "any_current_throttling": (
                   bool(group["inference_current_throttling_observed"].eq(True).any())
                   if group["inference_current_throttling_observed"].notna().all()
                   else None),
               "all_tflite_verified": bool(group["tflite_status"].eq("verified").all()),
               "all_thermal_starts_met": (
                   bool(group["thermal_start_target_met"].eq(True).all())
                   if group["thermal_start_target_met"].notna().all() else None)}
        for col in columns:
            vals = pd.to_numeric(group[col], errors="coerce").dropna()
            row[f"{col}_mean"] = float(vals.mean()) if len(vals) else None
            row[f"{col}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else None
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(results / "SCIENTIFIC_COMPARISON_MEAN_SD.csv", index=False)
    def fmt(mean, sd, multiply=1, digits=2):
        if pd.isna(mean):
            return "NR"
        a = f"{mean * multiply:.{digits}f}"
        return a if pd.isna(sd) else f"{a} +/- {sd * multiply:.{digits}f}"
    compact = []
    for row in rows:
        compact.append({
            "Model": row["model"], "N_seeds": row["n_seeds"],
            "Test_accuracy_pct_mean_SD": fmt(row["test_accuracy_mean"],row["test_accuracy_sd"],100),
            "Macro_F1_mean_SD": fmt(row["test_f1_macro_mean"],row["test_f1_macro_sd"],1,4),
            "OvR_macro_AUC_mean_SD": fmt(row["test_roc_auc_ovr_macro_mean"],row["test_roc_auc_ovr_macro_sd"],1,4),
            "Model_only_FPS_mean_SD": fmt(row["batch1_model_fps_mean"],row["batch1_model_fps_sd"]),
            "Stored_image_E2E_FPS_mean_SD": fmt(row["batch1_stored_image_e2e_fps_mean"],row["batch1_stored_image_e2e_fps_sd"]),
            "Model_only_latency_ms_mean_SD": fmt(row["batch1_model_latency_mean_ms_mean"],row["batch1_model_latency_mean_ms_sd"]),
            "Sustained_FPS_mean_SD": fmt(row["sustained_model_fps_mean"],row["sustained_model_fps_sd"]),
            "Max_inference_temp_C_mean_SD": fmt(row["max_inference_temp_c_mean"],row["max_inference_temp_c_sd"]),
            "Keras_file_size_MB_mean_SD": fmt(row["saved_model_mb_mean"],row["saved_model_mb_sd"]),
            "TFLite_FP32_file_size_MB_mean_SD": fmt(row["tflite_file_mb_mean"],row["tflite_file_mb_sd"]),
            "TFLite_model_only_FPS_mean_SD": fmt(row["tflite_model_fps_mean"],row["tflite_model_fps_sd"]),
            "TFLite_E2E_FPS_mean_SD": fmt(row["tflite_stored_image_e2e_fps_mean"],row["tflite_stored_image_e2e_fps_sd"]),
            "Total_parameters": int(round(row["total_parameters_mean"])),
            "Total_parameters_M": round(row["total_parameters_m_mean"],4),
            "All_TFLite_conversions_verified": row["all_tflite_verified"],
            "Thermal_starts_met": row["all_thermal_starts_met"],
            "Current_throttling_observed": row["any_current_throttling"],
        })
    table = pd.DataFrame(compact)
    table.to_csv(results / "SCI_TABLE_COMPARISON.csv", index=False)
    size_table = pd.DataFrame([{
        "Model": r["model"],
        "N_seeds": r["n_seeds"],
        "Number_of_Parameters_M": round(r["total_parameters_m_mean"], 5),
        "Model_Size_Keras_MB_mean_SD": fmt(r["keras_model_size_mb_mean"],
                                           r["keras_model_size_mb_sd"],digits=3),
        "Model_Size_TFLite_FP32_MB_mean_SD": fmt(r["tflite_file_mb_mean"],
                                                 r["tflite_file_mb_sd"],digits=3),
        "All_TFLite_verified": r["all_tflite_verified"],
        "Complete_3_seed": r["all_3_seeds_complete"],
    } for r in rows])
    size_table.to_csv(results / "SCI_MODEL_SIZES_PARAMETERS.csv",index=False)
    (results / "SCI_MODEL_SIZES_PARAMETERS.txt").write_text(
        "MODEL SIZE SCI TABLE (MB=1e6 bytes, FP32 builtin-only TFLite, N=seed count)\n"
        "SD is across 3 fixed seeds when available; NR=not verified/available.\n\n"
        + size_table.to_string(index=False) + "\n",encoding="utf-8")
    txt = ["Raspberry Pi 5 - SCI-ready DESCRIPTIVE comparison (3 fixed training seeds)",
           "Task: single-image action classification, NOT video HAR.",
           "Independent 15% held-out test; early stopping on separate 15% validation.",
           "Reported +/- denotes SAMPLE standard deviation over completed training seeds.",
           "N<3 is incomplete; N=1 has no SD. No subject/video independence assertion without metadata.",
           "Model-only FPS excludes file I/O; E2E FPS includes stored-image load/decode/resize.",
           "No camera FPS, electrical power, joules, or energy efficiency measured.",
           "MB = 1,000,000 bytes, N seeds fixed; TFLite is FP32, no quantization.",
           "TFLite size and FPS only shown after actual conversion+prediction validation.",
           "Keras CPU and TFLite CPU throughputs are different runtimes; do not pool.",
           "Thermal comparisons are descriptive; no direct power/energy measurement.",
           "", table.to_string(index=False, na_rep="NR"), "",
           "Detailed decimal metrics: SCIENTIFIC_COMPARISON_MEAN_SD.csv",
           "Full runs: ALL_SEEDS_PER_RUN.csv",
           "Confusion, ROC, per-class metrics: MODEL/seed_N/ files.",
           "CAUTION: comparing models on one common test set is descriptive; no independent replication of new data."]
    (results / "SCI_TABLE_COMPARISON.txt").write_text("\n".join(txt)+"\n",encoding="utf8")
    report = []
    for row in rows:
        report.append({"Model":row["model"], "N":row["n_seeds"],
            "TestAccuracy_pct":round(row["test_accuracy_mean"]*100,3),
            "TestAccuracy_SD_pct": (round(row["test_accuracy_sd"]*100,3)
                if pd.notna(row["test_accuracy_sd"]) else None),
            "ModelOnlyFPS":round(row["batch1_model_fps_mean"],3),
            "E2E_FPS":round(row["batch1_stored_image_e2e_fps_mean"],3),
            "MacroF1":round(row["test_f1_macro_mean"],4)})
    pd.DataFrame(report).to_csv(results / "SCI_BRIEF_RESULTS.csv",index=False)
    print("\n[SCI RESULTS] (N<3 = preliminary)\n", table.to_string(index=False))
    # Mean/SD per class, preserving precision/recall/F1 definitions.
    class_metrics = []
    for rec in all_results:
        file = results / rec["model"] / f"seed_{rec['seed']}" / "classification_report.csv"
        if not file.is_file():
            continue
        per_class = pd.read_csv(file, index_col=0)
        for class_name in sorted(set(per_class.index) -
            {"accuracy","macro avg","weighted avg","micro avg"}):
            item = per_class.loc[class_name]
            class_metrics.append({"model":rec["model"],"seed":rec["seed"],
                "class":str(class_name),"precision":item["precision"],
                "recall":item["recall"],"f1":item["f1-score"],"support":item["support"]})
    if class_metrics:
        class_df = pd.DataFrame(class_metrics)
        class_df.to_csv(results / "SCI_PER_CLASS_ALL_SEEDS.csv", index=False)
        agg = class_df.groupby(["model","class"],sort=True).agg(
            N=("seed","count"),precision_mean=("precision","mean"),
            precision_sd=("precision","std"),recall_mean=("recall","mean"),
            recall_sd=("recall","std"),f1_mean=("f1","mean"),
            f1_sd=("f1","std"),test_support_per_seed=("support","first"))
        agg.reset_index().to_csv(results / "SCI_PER_CLASS_MEAN_SD.csv",index=False)
    # Exploratory pairwise differences are descriptive, NOT significance tests.
    pairs = []
    for ia,a in enumerate(rows):
        for b in rows[ia+1:]:
            pairs.append({"model_A":a["model"],"model_B":b["model"],
                "A_minus_B_accuracy_percentage_points":
                    100*(a["test_accuracy_mean"] - b["test_accuracy_mean"]),
                "A_minus_B_model_only_images_per_s":
                    a["batch1_model_fps_mean"] - b["batch1_model_fps_mean"],
                "note":"Descriptive, no hypothesis test; same test partition"})
    pd.DataFrame(pairs,columns=["model_A","model_B",
        "A_minus_B_accuracy_percentage_points",
        "A_minus_B_model_only_images_per_s","note"]).to_csv(
            results / "SCI_EXPLORATORY_PAIRWISE_DIFFERENCES.csv",index=False)
    if SAVE_PLOTS and len(rows) >= 2:
        fig, ax = plt.subplots(figsize=(9,6))
        for row in rows:
            x, y = row["batch1_model_fps_mean"], row["test_accuracy_mean"] * 100
            xe = row["batch1_model_fps_sd"] if pd.notna(row["batch1_model_fps_sd"]) else 0
            ye = row["test_accuracy_sd"] * 100 if pd.notna(row["test_accuracy_sd"]) else 0
            ax.errorbar(x,y,xerr=xe,yerr=ye,fmt="o",capsize=3)
            ax.annotate(row["model"],(x,y),xytext=(5,5),textcoords="offset points",fontsize=8)
        ax.set(xlabel="CPU TensorFlow model-only batch-1 throughput (images/s)",
               ylabel="Held-out test accuracy (%)",
               title="Test accuracy vs CPU inference throughput (mean +/- seed SD)")
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(results / "accuracy_vs_batch1_fps.png", dpi=190)
        plt.close(fig)

def collect_completed_runs(results):
    """Load complete results from all model/seed folders, including prior runs."""
    records = []
    for name in MODEL_NAMES:
        for runfile in sorted((results / name).glob("seed_*/run_metrics.json")):
            records.append(json.loads(runfile.read_text(encoding="utf-8")))
    return records



def enforced_rest_between_seed2_seed3(results):
    """Recorded inter-seed cooldown: >=60 s sleep + attempted thermal target."""
    start_c = measure_temperature()
    print(f"[COOLDOWN] Seed 2 ended. Mandatory {SEED2_TO_SEED3_REST_SECONDS}s idle rest...",flush=True)
    t0 = time.perf_counter()
    time.sleep(SEED2_TO_SEED3_REST_SECONDS)
    fixed_wait_s = time.perf_counter()-t0
    after_fixed_c = measure_temperature()
    thermal = cooldown_before_inference()
    report = {"between_seeds": "2->3", "fixed_idle_wait_s": fixed_wait_s,
              "temperature_before_rest_c": start_c,
              "temperature_after_fixed_rest_c": after_fixed_c,
              "cooldown_check": thermal,
              "notes": "No intentional TensorFlow training/inference during sleep interval. "
                       "Additional passive cooling attempted if >60C; "
                       "inference is separately temperature-standardized per model."}
    json_write(results / "SEED2_TO_SEED3_COOLDOWN.json", report)
    print("[COOLDOWN] Rest finished:", report, flush=True)

def main():
    parser = argparse.ArgumentParser(description=
        "Raspberry Pi 5 3-seed SCI static-image action benchmark; standalone script")
    parser.add_argument("--retry-tflite", action="store_true",
        help="Retry failed TFLite conversion using already trained saved .keras models")
    parser.add_argument("--prepare-only", action="store_true",
        help="Verify existing train/validation/test folders (NO repartition) and audit duplicates")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES,
        default=MODEL_NAMES, help="Optional smoke-test subset; SCI table needs all 6 models")
    parser.add_argument("--accept-nearduplicate-risk",action="store_true",
        help="Proceed after YOU manually inspected visual_similarity_audit.csv; "
             "does not prove source independence")
    parser.add_argument("--seeds", nargs="+", type=int, choices=TRAINING_SEEDS,
        default=TRAINING_SEEDS, help="Training seeds, in order (default: 1 2 3)")
    parser.add_argument("--save-plots", action="store_true",
        help="Optionally generate plots; numerical results are always saved")
    args = parser.parse_args()
    if args.seeds != sorted(set(args.seeds)):
        parser.error("Seeds must be unique and in ascending order")
    global RETRY_TFLITE_FAILED, RUN_SEEDS, SAVE_PLOTS
    RETRY_TFLITE_FAILED = args.retry_tflite
    RUN_SEEDS = args.seeds
    SAVE_PLOTS = args.save_plots
    root = root_dir()
    results = root / RESULTS_FOLDER
    results.mkdir(parents=True,exist_ok=True)
    print("[ROOT]",root, "[SCRIPT SEEDS]",RUN_SEEDS,flush=True)
    manifest = prepare_data(root,results)
    visual_similarity_audit(root,manifest,results)
    write_protocol_notes(results)
    audit_path = results / "visual_similarity_audit.csv"
    audit = pd.read_csv(audit_path)
    if args.prepare_only:
        print("[PREPARE ONLY] Review cross-split visual candidates:", len(audit))
        return
    if len(audit) and not args.accept_nearduplicate_risk:
        raise RuntimeError(f"{len(audit)} near-duplicate candidates cross dataset "
            "partitions. Inspect visual_similarity_audit.csv, ensure no leakage, "
            "then rerun with --accept-nearduplicate-risk ONLY if defensible. "
            "Ideally rebuild a truly source/group-disjoint split.")
    print("[DATA] Labels read from prepared 15 class folders and checked against "
          "split-specific label CSVs when present. Training_set.csv not required.")
    tf = setup_tensorflow()
    previous_meta = results / "system_and_protocol.json"
    if previous_meta.exists():
        earlier = json.loads(previous_meta.read_text(encoding="utf8"))
        if earlier.get("tensorflow") != tf.__version__:
            raise RuntimeError("TensorFlow version differs from previous seed runs; "
                               "do not mix results from different runtimes")
        if earlier.get("protocol_fingerprint") != protocol_fingerprint():
            raise RuntimeError("Protocol changed; do not mix old and new results")
        if earlier.get("data_fingerprint") != data_fingerprint(results):
            raise RuntimeError("Manifest changed; do not mix old and new results")
    system_metadata(tf,results)
    classes = sorted(manifest["label"].unique().tolist())
    json_write(results / "class_index.json", {v:i for i,v in enumerate(classes)})
    failures=[]
    for seed in RUN_SEEDS:
        if seed == 3 and 2 in RUN_SEEDS:
            seed2_runs = {r["model"] for r in collect_completed_runs(results)
                          if r["seed"] == 2}
            if set(args.models) - seed2_runs:
                raise RuntimeError("Seed 2 has unfinished models. Seed 3 will not "
                                   "start until every requested seed-2 model "
                                   "has finished successfully.")
            enforced_rest_between_seed2_seed3(results)
        else:
            # Do not launch a new training seed from a substantially hotter state.
            phase_cooldown = cooldown_before_inference()
            json_write(results / f"SEED{seed}_START_THERMAL.json",phase_cooldown)
            print(f"[SEED {seed}] thermal start:",phase_cooldown,flush=True)
        for model_name in args.models:
            try:
                run_one(tf,root,results,manifest,classes,model_name,seed)
                summarize(results,collect_completed_runs(results))
            except (KeyboardInterrupt,SystemExit):
                raise
            except Exception as e:
                issue={"model":model_name,"seed":seed,
                       "error":str(e),"traceback":traceback.format_exc()}
                failures.append(issue)
                json_write(results / "FAILED_RUNS.json", failures)
                print("[FAILED]",model_name,seed,e,flush=True)
                tf.keras.backend.clear_session()
                gc.collect()
        if failures:
            print("[STOP] At least one model failed in this seed; "
                  "stopping before the next seed to preserve the protocol.")
            break
    all_runs = collect_completed_runs(results)
    if all_runs:
        summarize(results,all_runs)
    if failures:
        raise RuntimeError(f"{len(failures)} model/seed runs FAILED. See FAILED_RUNS.json. "
                           "Never report SCI summary as complete with missing runs.")
    if {(r["model"],r["seed"]) for r in all_runs} == {
            (m,s) for m in MODEL_NAMES for s in TRAINING_SEEDS}:
        stale = results / "FAILED_RUNS.json"
        if stale.exists():
            stale.unlink()
    print("[COMPLETE] Script seeds",RUN_SEEDS,"results:",results,flush=True)

if __name__ == "__main__":
    main()
