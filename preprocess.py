"""Convert raw SMD annotations to YOLO format with class merging and data split.

Raw SMD format (per sequence):
    VIS/Onboard/MVI_XXXX_VIS/
    ├── img/       # 000001.jpg, 000002.jpg, ...
    └── gt/        # MVI_XXXX_VIS_gt.mat

MAT file structure (simplified):
    gt = {
        'img': ['000001.jpg', '000002.jpg', ...],   # frame filenames
        'box': [np.array([[x,y,w,h], ...]), ...],    # one array per frame
        'class': [np.array(['Ferry', 'Boat', ...]), ...],
        'imgsz': [1920, 1080],
    }

Output (YOLO format):
    labels/{split}/<frame_name>.txt
    Each line: <class_id> <x_center> <y_center> <width> <height>  (normalized 0-1)
"""

import os
import sys
import shutil
import random
import argparse
from pathlib import Path
from collections import defaultdict

import yaml
import numpy as np
from scipy.io import loadmat
from tqdm import tqdm


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_class_index(class_mapping: dict) -> dict:
    """Build a lookup from SMD label string -> (class_id, class_name)."""
    return {k.lower(): (v["id"], v["name"]) for k, v in class_mapping.items()}


def xywh_to_yolo(box, img_w, img_h):
    """Convert [x, y, w, h] absolute to YOLO normalized [cx, cy, w, h]."""
    x, y, w, h = box
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    nw = w / img_w
    nh = h / img_h
    return cx, cy, nw, nh


def process_sequence(seq_dir, dataset_dir, class_index, split):
    """Convert one sequence's MAT annotations to YOLO txt files.

    Returns: [(split, img_path, label_path), ...] for train/val/test assignment
    """
    seq_dir = Path(seq_dir)
    img_dir = seq_dir / "img"
    gt_dir = seq_dir / "gt"

    if not img_dir.exists() or not gt_dir.exists():
        print(f"  SKIP {seq_dir.name}: missing img/ or gt/")
        return []

    # Find the MAT file
    mat_files = list(gt_dir.glob("*.mat"))
    if not mat_files:
        print(f"  SKIP {seq_dir.name}: no .mat file in gt/")
        return []

    try:
        data = loadmat(str(mat_files[0]))
    except Exception as e:
        print(f"  ERROR {seq_dir.name}: failed to load {mat_files[0].name}: {e}")
        return []

    # SMD MAT structure: the ground truth is in a struct array
    # Look for the main gt variable (name varies: 'gt', 'ground_truth', etc.)
    gt = None
    for key in data:
        if key.startswith("__"):
            continue
        val = data[key]
        if isinstance(val, np.ndarray) and val.dtype.names is not None:
            gt = val
            break

    if gt is None:
        print(f"  SKIP {seq_dir.name}: no struct gt array found in MAT")
        return []

    # Extract fields from struct array (0-th element for single-sequence mats)
    try:
        gt = gt[0, 0]
    except (IndexError, TypeError):
        pass

    records = []

    # The struct has fields: 'img', 'box', 'class', 'imgsz'
    img_names = _extract_cell_array(gt, "img")
    boxes_all = _extract_cell_array(gt, "box")
    classes_all = _extract_cell_array(gt, "class")

    if "imgsz" in gt.dtype.names:
        imgsz = gt["imgsz"][0, 0]
        img_w, img_h = int(imgsz[0, 0]), int(imgsz[0, 1])
    else:
        # fallback: try to read first image
        img_w, img_h = 1920, 1080

    skipped_count = 0
    total_boxes = 0

    for i, img_name in enumerate(img_names):
        if isinstance(img_name, (list, np.ndarray)):
            img_name = str(img_name[0]) if len(img_name) > 0 else ""
        img_name = str(img_name).strip()

        if not img_name:
            continue

        # Copy image to dataset
        src_img = img_dir / img_name
        if not src_img.exists():
            # Try with leading zeros variations
            found = False
            for pattern in [img_name, img_name.zfill(6), img_name.lstrip("0") or "0"]:
                candidate = img_dir / (pattern + ".jpg") if not pattern.endswith(".jpg") else img_dir / pattern
                if candidate.exists():
                    src_img = candidate
                    found = True
                    break
            if not found:
                continue

        dst_img = dataset_dir / "images" / split / img_name
        shutil.copy2(src_img, dst_img)

        # Process boxes for this frame
        boxes = boxes_all[i] if i < len(boxes_all) else np.array([])
        classes = classes_all[i] if i < len(classes_all) else np.array([])

        if boxes is None or len(boxes) == 0:
            # Frame with no annotations - create empty label file
            dst_label = dataset_dir / "labels" / split / (Path(img_name).stem + ".txt")
            dst_label.parent.mkdir(parents=True, exist_ok=True)
            dst_label.write_text("")
            records.append((split, dst_img, dst_label))
            continue

        # Normalize shape handling
        boxes = np.atleast_2d(boxes)
        if classes.ndim == 0:
            classes = np.array([str(classes)])

        label_lines = []
        for j in range(len(boxes)):
            total_boxes += 1
            box = boxes[j]
            cls_raw = str(classes[j]).strip() if j < len(classes) else ""

            # Lookup mapped class
            cls_lower = cls_raw.lower()
            if cls_lower not in class_index:
                skipped_count += 1
                continue

            cls_id, _ = class_index[cls_lower]
            cx, cy, nw, nh = xywh_to_yolo(box, img_w, img_h)
            label_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        dst_label = dataset_dir / "labels" / split / (Path(img_name).stem + ".txt")
        dst_label.parent.mkdir(parents=True, exist_ok=True)
        dst_label.write_text("\n".join(label_lines) + "\n" if label_lines else "")
        records.append((split, dst_img, dst_label))

    if skipped_count > 0:
        print(f"  Skipped {skipped_count} boxes with unknown classes in {seq_dir.name}")
    if total_boxes > 0:
        print(f"  {seq_dir.name}: {len(records)} frames, {total_boxes} boxes -> {split}")
    return records


def _extract_cell_array(gt, field_name):
    """Extract a cell array field from SMD MAT struct."""
    if field_name not in gt.dtype.names:
        return []
    field_data = gt[field_name]
    if isinstance(field_data, np.ndarray) and field_data.dtype == np.dtype("O"):
        # It's a cell array in MATLAB (object array in numpy)
        result = []
        for item in field_data.ravel():
            if isinstance(item, np.ndarray):
                result.append(item)
            else:
                result.append(item)
        return result
    return field_data


def split_sequences(raw_dir, ratios, seed):
    """Assign VIS sequences to train/val/test splits."""
    vis_dir = Path(raw_dir) / "VIS"
    sequences = sorted(p for p in vis_dir.rglob("img") if p.is_dir())
    seq_names = [s.parent.name for s in sequences]  # MVI_XXXX_VIS
    seq_paths = [s.parent for s in sequences]

    # deduplicate
    unique = list(dict(zip(seq_names, seq_paths)).items())
    unique.sort()
    seq_names = [u[0] for u in unique]
    seq_paths = [u[1] for u in unique]

    if not seq_names:
        print("No VIS sequences found!")
        return [], [], []

    random.seed(seed)
    indices = list(range(len(seq_names)))
    random.shuffle(indices)

    n = len(indices)
    n_train = max(1, int(n * ratios["train"]))
    n_val = max(1, int(n * ratios["val"]))
    # n_test gets the remainder

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    train_seqs = [(seq_names[i], seq_paths[i]) for i in train_idx]
    val_seqs = [(seq_names[i], seq_paths[i]) for i in val_idx]
    test_seqs = [(seq_names[i], seq_paths[i]) for i in test_idx]

    print(f"Split: {len(train_seqs)} train / {len(val_seqs)} val / {len(test_seqs)} test sequences")
    return train_seqs, val_seqs, test_seqs


def main():
    parser = argparse.ArgumentParser(description="Convert SMD raw data to YOLO format")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--vis-only", action="store_true", default=True,
                        help="Process VIS sequences only (default)")
    args = parser.parse_args()

    config = load_config(args.config)
    raw_dir = Path(config["paths"]["raw_data"])
    dataset_dir = Path(config["paths"]["dataset"])
    ratios = config["split"]
    class_mapping = config["class_mapping"]
    class_index = build_class_index(class_mapping)

    print(f"Class mapping: {len(class_index)} labels -> {config['nc']} classes")
    for k, (cid, cname) in class_index.items():
        print(f"  {k:20s} -> id={cid}, {cname}")

    # Ensure output directories
    for split_name in ["train", "val", "test"]:
        (dataset_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    # Split sequences
    train_seqs, val_seqs, test_seqs = split_sequences(raw_dir, ratios, config["split"]["random_seed"])

    split_map = {}
    for name, path in train_seqs:
        split_map[name] = ("train", path)
    for name, path in val_seqs:
        split_map[name] = ("val", path)
    for name, path in test_seqs:
        split_map[name] = ("test", path)

    # Process all sequences
    all_records = []
    for seq_name, (split, seq_path) in tqdm(split_map.items(), desc="Processing sequences"):
        records = process_sequence(seq_path, dataset_dir, class_index, split)
        all_records.extend(records)

    # Print summary
    counts = defaultdict(int)
    for split, _, _ in all_records:
        counts[split] += 1
    print(f"\nDone. Total frames: {len(all_records)}")
    for split in ["train", "val", "test"]:
        label_count = len(list((dataset_dir / "labels" / split).glob("*.txt")))
        img_count = len(list((dataset_dir / "images" / split).glob("*")))
        print(f"  {split}: {img_count} images, {label_count} labels")

    # Write data.yaml for YOLOv8 training
    data_yaml = {
        "path": str(dataset_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": config["nc"],
        "names": config["class_names"],
    }
    data_yaml_path = dataset_dir / "data.yaml"
    with open(data_yaml_path, "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    print(f"\nDataset config written to {data_yaml_path}")


if __name__ == "__main__":
    main()
