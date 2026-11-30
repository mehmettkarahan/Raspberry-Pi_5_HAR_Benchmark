# Lightweight Human Action Recognition on Raspberry Pi 5

CPU-only training and inference benchmark of six lightweight CNN architectures using TensorFlow and TensorFlow Lite (FP32). Experiments use training seeds 1, 2 and 3 on a fixed image-level split (split seed 42).

## Dataset

[Human Action Recognition (HAR) Dataset — Meet Nagadia, Kaggle](https://www.kaggle.com/datasets/meetnagadia/human-action-recognition-har-dataset)

Of the 12,600 labeled images, 111 exact duplicates and 20 visually confirmed near-duplicates were excluded. The final dataset contains 12,469 images (8,742 training, 1,866 validation and 1,861 held-out test) across 15 classes. Subject- and source-level independence is not guaranteed.

## Repository structure

| Path | Description |
|---|---|
| `code/prepare_dataset.py` | SHA-256 deduplication and class-stratified splitting |
| `code/remove_near_duplicates.py` | Exclusion of manually confirmed near-duplicates |
| `code/restore_dataset.py` | Reconstruct the exact recorded split from source images |
| `code/train_models.py` | Model training and TF/TFLite inference benchmarks |
| `code/calculate_results.py` | Recompute manuscript metrics, means and sample SDs |
| `models/` | Six model folders, each containing `seed_1/`, `seed_2/`, `seed_3/` and `summary/` |
| `dataset/` | Split manifest, class distribution and duplicate-review records |
| `comparison/` | Cross-model results; `manuscript/` contains the revised train–test generalization gap |
| `experiment_metadata/` | Hardware and experimental protocol records |

## Run

Download and extract the dataset from Kaggle. On a compatible Raspberry Pi 5 ARM64 environment, run from the repository root (replace the source path with your extracted dataset location):

```bash
pip install -r requirements.txt
python code/restore_dataset.py /path/to/extracted/dataset ~/Desktop/har_sci_final
export HAR_DIR="$HOME/Desktop/har_sci_final"
python code/train_models.py --prepare-only
```

Review `$HAR_DIR/benchmark_results/visual_similarity_audit.csv` before proceeding. After confirming the flagged pairs are acceptable, run:

```bash
python code/train_models.py --seeds 1 2 3 --accept-nearduplicate-risk
```

New runs are saved in `$HAR_DIR/benchmark_results/`. To recalculate the included numerical results without retraining:

```bash
python code/calculate_results.py
```

Raw images, plots and trained weights are not included. The supplied CSV and JSON files contain the recorded numerical results.
