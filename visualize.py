"""Run inference on test images and save annotated visualizations.

Reads test images from the dataset, runs YOLOv8 detection,
draws bounding boxes with class labels and confidence scores.
Saves annotated images to results/samples/.
"""

import argparse
import random
from pathlib import Path

import yaml
import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO


# BGR colors for 3 classes
CLASS_COLORS = [
    (46, 204, 113),   # small_craft  — green
    (52, 152, 219),   # medium_vessel — blue
    (231, 76, 60),    # large_ship — red
]


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def draw_boxes(img, results, class_names, conf_threshold, line_width):
    """Draw YOLO detection results on image."""
    if results[0].boxes is None:
        return img

    boxes = results[0].boxes.xyxy.cpu().numpy()
    confs = results[0].boxes.conf.cpu().numpy()
    clss = results[0].boxes.cls.cpu().numpy().astype(int)

    for box, conf, cls_id in zip(boxes, confs, clss):
        if conf < conf_threshold:
            continue

        x1, y1, x2, y2 = map(int, box)
        color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
        label = f"{class_names[cls_id]} {conf:.2f}"

        cv2.rectangle(img, (x1, y1), (x2, y2), color, line_width)

        # Label background
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return img


def main():
    parser = argparse.ArgumentParser(description="Visualize YOLOv8 detections on test images")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--weights", default=None, help="Path to trained weights (.pt)")
    parser.add_argument("--split", default="test", help="Dataset split to visualize")
    parser.add_argument("--num", type=int, default=None, help="Override number of samples")
    args = parser.parse_args()

    config = load_config(args.config)
    cfg = config["visualize"]
    paths = config["paths"]
    class_names = config["class_names"]

    num_samples = args.num or cfg["num_samples"]
    conf_threshold = cfg["conf"]
    line_width = cfg["line_width"]

    # Locate best weights
    if args.weights:
        weights_path = Path(args.weights)
    else:
        train_name = config["train"]["name"]
        weights_path = Path("runs") / "detect" / train_name / "weights" / "best.pt"

    if not weights_path.exists():
        print(f"ERROR: Weights not found at {weights_path}")
        return

    # Gather test images
    img_dir = Path(paths["dataset"]) / "images" / args.split
    if not img_dir.exists():
        print(f"ERROR: Image directory not found: {img_dir}")
        return

    image_paths = sorted(img_dir.glob("*"))
    if not image_paths:
        print(f"ERROR: No images found in {img_dir}")
        return

    # Sample randomly
    if len(image_paths) > num_samples:
        random.seed(42)
        image_paths = random.sample(image_paths, num_samples)

    out_dir = Path("results") / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running inference on {len(image_paths)} images from {args.split} split")
    print(f"Confidence threshold: {conf_threshold}")

    # Load model
    model = YOLO(str(weights_path))

    for img_path in tqdm(image_paths, desc="Visualizing"):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  SKIP: cannot read {img_path.name}")
            continue

        results = model(img, conf=conf_threshold, verbose=False)
        annotated = draw_boxes(img, results, class_names, conf_threshold, line_width)

        out_path = out_dir / img_path.name
        cv2.imwrite(str(out_path), annotated)

    print(f"\nSaved {len(image_paths)} annotated images to {out_dir.resolve()}/")


if __name__ == "__main__":
    main()
