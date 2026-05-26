"""Prepare SMD-Plus dataset: extract frames from AVI videos and convert to YOLO format.

SMD-Plus data (github.com/kjunhwa/SMD-Plus):
    VIS_Onboard.zip:  11 AVI videos + 11 MAT annotations (onboard camera)
    VIS_Onshore.zip:  40 AVI videos + 40 MAT annotations (onshore camera)

MAT format (structXML):
    BB:          [x, y, w, h] absolute pixel coordinates, shape (N, 4)
    ObjectType:  cell array of class strings, shape (N, 1)

Usage:
    python prepare_smd_plus.py --config config.yaml
"""

import os
import sys
import shutil
import zipfile
import argparse
import random
from pathlib import Path
from collections import defaultdict

import yaml
import cv2
import numpy as np
from scipy.io import loadmat
from tqdm import tqdm


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_class_index(class_mapping: dict) -> dict:
    return {k.lower(): (v["id"], v["name"]) for k, v in class_mapping.items()}


def match_sequences(video_dir: Path, mat_dir: Path) -> list[tuple[str, Path, Path]]:
    """Match AVI videos with their MAT annotation files.

    Naming conventions:
        Video:  MVI_XXXX_VIS_OB.avi  or  MVI_XXXX_VIS.avi or MVI_XXXX_VIS_Haze.avi
        MAT:    MVI_XXXX_VIS_ObjectGT.mat  or  MVI_XXXX_VIS_Haze_ObjectGT.mat

    Returns: [(seq_name, video_path, mat_path), ...]
    """
    videos = {p.stem: p for p in video_dir.glob("*.avi")}
    mats = {p.stem: p for p in mat_dir.glob("*.mat")}

    pairs = []
    for v_stem, v_path in videos.items():
        # Derive base name: strip _OB suffix from onboard videos
        base = v_stem
        if base.endswith("_OB"):
            base = base[:-3]

        # Find matching MAT: base + _ObjectGT
        mat_stem = base + "_ObjectGT"
        if mat_stem in mats:
            pairs.append((base, v_path, mats[mat_stem]))
        else:
            print(f"  WARNING: No MAT found for video {v_stem}.avi (looked for {mat_stem}.mat)")

    return pairs


def extract_frames(video_path: Path, out_img_dir: Path, fps: float) -> int:
    """Extract frames from video at given fps. Returns frame count."""
    out_img_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  ERROR: Cannot open video {video_path}")
        return 0

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        video_fps = 30.0

    frame_interval = max(1, int(round(video_fps / fps)))
    count = 0
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            out_name = f"{count + 1:06d}.jpg"
            cv2.imwrite(str(out_img_dir / out_name), frame)
            count += 1

        frame_idx += 1

    cap.release()
    return count


def _extract_nested_string(val) -> str:
    """Recursively extract string from deeply nested numpy cell arrays."""
    if isinstance(val, np.ndarray):
        if val.size == 0:
            return ""
        if val.dtype.kind in ("U", "S"):
            return str(val.ravel()[0])
        for item in val.ravel():
            if item is not None:
                return _extract_nested_string(item)
        return ""
    if isinstance(val, (list, tuple)):
        for item in val:
            if item is not None:
                return _extract_nested_string(item)
        return ""
    s = str(val).strip()
    for quote in ["['", "']", '["', '"]', "'", '"']:
        s = s.replace(quote, "")
    return s.strip()


def parse_mat_boxes(mat_path: Path, class_index: dict) -> list:
    """Parse SMD-Plus structXML MAT file.

    Returns [(class_id, x, y, w, h), ...] with absolute pixel coords.
    """
    try:
        data = loadmat(str(mat_path))
    except Exception as e:
        print(f"  ERROR loading {mat_path.name}: {e}")
        return []

    if "structXML" not in data:
        return []

    gt = data["structXML"]
    try:
        gt = gt[0, 0]
    except (IndexError, TypeError):
        pass

    boxes_raw = gt["BB"]
    obj_types = gt["ObjectType"]

    if boxes_raw is None or len(boxes_raw) == 0:
        return []

    boxes_raw = np.atleast_2d(boxes_raw)
    results = []

    for i in range(len(boxes_raw)):
        cls_lower = _extract_nested_string(obj_types[i]).lower()
        if cls_lower not in class_index:
            continue

        cls_id, _ = class_index[cls_lower]
        x, y, w, h = boxes_raw[i]
        results.append((cls_id, float(x), float(y), float(w), float(h)))

    return results


def main():
    parser = argparse.ArgumentParser(description="Prepare SMD-Plus dataset for YOLO training")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    parser.add_argument("--fps", type=float, default=None, help="Frame extraction rate (override config)")
    parser.add_argument("--extract-zips", action="store_true", default=True,
                        help="Extract zips from SMD_Plus directory")
    parser.add_argument("--no-extract-zips", dest="extract_zips", action="store_false",
                        help="Skip zip extraction (already extracted)")
    args = parser.parse_args()

    config = load_config(args.config)
    raw_dir = Path(config["paths"]["raw_data"]).resolve()
    dataset_dir = Path(config["paths"]["dataset"]).resolve()
    class_mapping = config["class_mapping"]
    class_index = build_class_index(class_mapping)
    ratios = config["split"]
    seed = config["split"]["random_seed"]

    # Frame extraction fps (from config or CLI)
    prepare_cfg = config.get("prepare", {})
    fps = args.fps or prepare_cfg.get("fps", 2)
    smd_plus_dir = Path(prepare_cfg.get("smd_plus_dir", r"C:\Users\cj\Desktop\SMD_Plus"))

    if not smd_plus_dir.exists():
        print(f"ERROR: SMD_Plus directory not found: {smd_plus_dir}")
        print("Set prepare.smd_plus_dir in config.yaml to the correct path.")
        sys.exit(1)

    print(f"SMD_Plus dir: {smd_plus_dir}")
    print(f"Raw data dir: {raw_dir}")
    print(f"Dataset dir:  {dataset_dir}")
    print(f"Frame rate:   {fps} fps")
    print(f"Classes:      {config['nc']} ({config['class_names']})")
    print()

    # ── Step 1: Extract zips ──────────────────────────────────────────
    if args.extract_zips:
        print("=" * 60)
        print("STEP 1: Extract zip archives")
        print("=" * 60)
        raw_dir.mkdir(parents=True, exist_ok=True)

        for zip_name in ["VIS_Onboard.zip", "VIS_Onshore.zip"]:
            zip_path = smd_plus_dir / zip_name
            if not zip_path.exists():
                print(f"  SKIP: {zip_path} not found")
                continue

            sentinel = raw_dir / f".extracted_{zip_name.replace('.zip', '')}"
            if sentinel.exists():
                print(f"  SKIP: {zip_name} already extracted (sentinel found)")
                continue

            print(f"  Extracting {zip_name} ({zip_path.stat().st_size / 1024**3:.1f} GB)...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                members = [m for m in zf.infolist() if not m.is_dir()]
                for member in tqdm(members, desc=f"    {zip_name}"):
                    zf.extract(member, raw_dir)
            sentinel.touch()
            print(f"  Done: {zip_name}")
        print()

    # ── Step 2 & 3: Extract frames and match MATs ─────────────────────
    print("=" * 60)
    print("STEP 2: Extract frames & match annotations")
    print("=" * 60)

    video_dir = raw_dir / "Videos"
    mat_dir = raw_dir / "ObjectGT"

    if not video_dir.exists():
        print(f"ERROR: Videos/ not found in {raw_dir}")
        print(f"Contents: {list(raw_dir.iterdir())[:10]}")
        sys.exit(1)
    if not mat_dir.exists():
        print(f"ERROR: ObjectGT/ not found in {raw_dir}")
        sys.exit(1)

    pairs = match_sequences(video_dir, mat_dir)
    print(f"Found {len(pairs)} video/MAT pairs")

    if not pairs:
        print("ERROR: No video/MAT pairs found. Check file naming.")
        sys.exit(1)

    # Determine sensor type: Onboard or Onshore from video filename
    def sensor_type(seq_name: str) -> str:
        # Onboard videos have _OB suffix stripped, but the MAT has no such marker.
        # Check corresponding video file for _OB.
        return "Onboard" if "_OB" in seq_name or seq_name.endswith("_OB") else "Onshore"

    # Actually, seq_name already has _OB stripped. Let's check differently:
    # Look at the video file names.
    seq_info = []
    for seq_name, v_path, m_path in pairs:
        # Determine sensor from the raw video filename
        if v_path.stem.endswith("_OB"):
            sensor = "Onboard"
        else:
            sensor = "Onshore"
        seq_info.append((seq_name, sensor, v_path, m_path))

    onboard_count = sum(1 for _, s, _, _ in seq_info if s == "Onboard")
    onshore_count = sum(1 for _, s, _, _ in seq_info if s == "Onshore")
    print(f"  Onboard: {onboard_count}, Onshore: {onshore_count}")

    # Extract frames per sequence
    total_frames = 0
    total_boxes = 0
    skipped_boxes = 0

    for seq_name, sensor, v_path, m_path in tqdm(seq_info, desc="Processing videos"):
        # Output: data/raw/VIS/{Onboard,Onshore}/{seq_name}/
        seq_out = raw_dir / "VIS" / sensor / seq_name
        img_out = seq_out / "img"
        gt_out = seq_out / "gt"
        gt_out.mkdir(parents=True, exist_ok=True)

        # Extract frames
        n_frames = extract_frames(v_path, img_out, fps)
        total_frames += n_frames

        # Copy MAT to gt/
        shutil.copy2(m_path, gt_out / m_path.name)

        # Parse MAT for logging
        boxes = parse_mat_boxes(m_path, class_index)
        n_boxes = len(boxes)
        total_boxes += n_boxes

        # Count skipped (all box types including unknown)
        try:
            data = loadmat(str(m_path))
            gt = data["structXML"][0, 0]
            raw_boxes = gt["BB"]
            raw_count = len(np.atleast_2d(raw_boxes)) if raw_boxes is not None else 0
            skipped_boxes += raw_count - n_boxes
        except Exception:
            pass

    print(f"\nFrames extracted: {total_frames}")
    print(f"Total boxes: {total_boxes}")
    if skipped_boxes > 0:
        print(f"Skipped boxes (unknown class): {skipped_boxes}")

    # ── Step 4: Split sequences & write YOLO labels ───────────────────
    print()
    print("=" * 60)
    print("STEP 3: Split dataset & write YOLO labels")
    print("=" * 60)

    # Gather all sequences under VIS/
    vis_dir = raw_dir / "VIS"
    sequences = sorted(vis_dir.rglob("gt"))
    sequences = [s.parent for s in sequences if s.parent.parent.name in ("Onboard", "Onshore")]

    if not sequences:
        print("ERROR: No sequences found under VIS/")
        sys.exit(1)

    # Shuffle by sequence
    random.seed(seed)
    indices = list(range(len(sequences)))
    random.shuffle(indices)

    n = len(indices)
    n_train = max(1, int(n * ratios["train"]))
    n_val = max(1, int(n * ratios["val"]))

    train_seqs = [sequences[i] for i in indices[:n_train]]
    val_seqs = [sequences[i] for i in indices[n_train:n_train + n_val]]
    test_seqs = [sequences[i] for i in indices[n_train + n_val:]]

    print(f"Split: {len(train_seqs)} train / {len(val_seqs)} val / {len(test_seqs)} test")

    # Create output directories
    for split_name in ["train", "val", "test"]:
        (dataset_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    split_map = {}
    for seq in train_seqs:
        split_map[seq] = "train"
    for seq in val_seqs:
        split_map[seq] = "val"
    for seq in test_seqs:
        split_map[seq] = "test"

    # Process each sequence
    all_records = defaultdict(int)
    total_labeled = 0
    empty_frames = 0

    for seq_path, split_name in tqdm(split_map.items(), desc="Writing YOLO labels"):
        img_dir = seq_path / "img"
        gt_dir = seq_path / "gt"
        mat_files = list(gt_dir.glob("*.mat"))
        if not mat_files:
            continue

        # Parse MAT once per sequence (static annotations for all frames)
        boxes = parse_mat_boxes(mat_files[0], class_index)

        # Read first image to get dimensions
        images = sorted(img_dir.glob("*.jpg"))
        if not images:
            continue

        first_img = cv2.imread(str(images[0]))
        if first_img is None:
            continue
        img_h, img_w = first_img.shape[:2]

        for img_path in images:
            stem = img_path.stem
            uniq_name = f"{seq_path.name}_{img_path.name}"
            dst_img = dataset_dir / "images" / split_name / uniq_name
            dst_label = dataset_dir / "labels" / split_name / (seq_path.name + "_" + stem + ".txt")

            shutil.copy2(img_path, dst_img)
            all_records[split_name] += 1

            if not boxes:
                dst_label.write_text("")
                empty_frames += 1
                continue

            lines = []
            for cls_id, x, y, w, h in boxes:
                # Normalize: [x, y, w, h] absolute → YOLO [cx, cy, w, h] normalized
                cx = (x + w / 2) / img_w
                cy = (y + h / 2) / img_h
                nw = w / img_w
                nh = h / img_h
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            dst_label.write_text("\n".join(lines) + "\n")
            total_labeled += 1

    print(f"\nDone. Total frames: {sum(all_records.values())}")
    for split_name in ["train", "val", "test"]:
        imgs = len(list((dataset_dir / "images" / split_name).glob("*")))
        labels = len(list((dataset_dir / "labels" / split_name).glob("*.txt")))
        print(f"  {split_name}: {imgs} images, {labels} labels")
    if empty_frames > 0:
        print(f"  (empty frames: {empty_frames})")

    # ── Step 5: Write data.yaml ───────────────────────────────────────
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
    print(f"\nDataset config: {data_yaml_path}")


if __name__ == "__main__":
    main()
