"""Evaluate trained YOLOv8 model on SMD test set.

Produces (saved to results/):
- mAP@50, mAP@50-95 (printed + saved to metrics.txt)
- Per-class AP bar chart (per_class_ap.png)
- Precision-Recall curve (pr_curve.png)
- F1-Confidence curve (f1_curve.png)
- Confusion matrix normalized (confusion_matrix.png)

Uses the Ultralytics YOLO val() API which generates these internally,
plus additional matplotlib charts for per-class breakdown.
"""

import argparse
from pathlib import Path

import yaml
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from ultralytics import YOLO


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def plot_per_class_ap(ap_per_class, class_names, save_path):
    """Bar chart of AP@50 per class."""
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#2ecc71", "#3498db", "#e74c3c"]
    bars = ax.bar(class_names, ap_per_class, color=colors[:len(class_names)])
    ax.set_ylabel("AP@50")
    ax.set_title("Per-Class Average Precision (AP@50)")
    ax.set_ylim(0, 1.05)
    for bar, val in zip(bars, ap_per_class):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved per-class AP chart: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 model on SMD test set")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--weights", default=None, help="Path to trained weights (.pt)")
    parser.add_argument("--split", default="test", help="Dataset split to evaluate (test/val)")
    args = parser.parse_args()

    config = load_config(args.config)
    cfg = config["eval"]
    paths = config["paths"]
    class_names = config["class_names"]

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    # Locate best weights
    if args.weights:
        weights_path = Path(args.weights)
    else:
        train_name = config["train"]["name"]
        weights_path = Path("runs") / "detect" / train_name / "weights" / "best.pt"

    if not weights_path.exists():
        print(f"ERROR: Weights not found at {weights_path}")
        print("Specify path with --weights or run train.py first.")
        return

    data_yaml = Path(paths["dataset"]) / "data.yaml"
    if not data_yaml.exists():
        print(f"ERROR: {data_yaml} not found.")
        return

    print(f"Evaluating {weights_path} on {args.split} set")
    print(f"  conf={cfg['conf']}, iou={cfg['iou']}")

    # Load model and run validation
    model = YOLO(str(weights_path))
    metrics = model.val(
        data=str(data_yaml),
        split=args.split,
        conf=cfg["conf"],
        iou=cfg["iou"],
        max_det=cfg["max_det"],
        plots=True,
        save_json=False,
    )

    # Extract key metrics
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    ap_per_class = metrics.box.ap50.tolist() if metrics.box.ap50 is not None else []

    # Print summary
    print(f"\n{'='*50}")
    print(f"Evaluation Results on {args.split} set")
    print(f"{'='*50}")
    print(f"  mAP@50:      {map50:.4f}")
    print(f"  mAP@50-95:   {map50_95:.4f}")
    if ap_per_class and len(ap_per_class) == len(class_names):
        for i, (name, ap) in enumerate(zip(class_names, ap_per_class)):
            print(f"  AP@50 [{name:15s}]: {ap:.4f}")
    print(f"{'='*50}")

    # Save metrics to text file
    metrics_file = results_dir / "metrics.txt"
    lines = [
        f"Evaluation Results ({args.split} set)",
        f"{'='*40}",
        f"Model: {weights_path}",
        f"mAP@50:    {map50:.4f}",
        f"mAP@50-95: {map50_95:.4f}",
    ]
    if ap_per_class and len(ap_per_class) == len(class_names):
        for i, (name, ap) in enumerate(zip(class_names, ap_per_class)):
            lines.append(f"AP@50 [{name}]: {ap:.4f}")
    metrics_file.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nMetrics saved to {metrics_file}")

    # Generate per-class AP bar chart
    if ap_per_class and len(ap_per_class) == len(class_names):
        plot_per_class_ap(ap_per_class, class_names, results_dir / "per_class_ap.png")

    # Copy YOLO-generated plots from run directory to results/
    import shutil
    run_dir = Path(metrics.save_dir)
    plot_mapping = {
        "P_curve.png": "pr_curve.png",
        "PR_curve.png": "pr_curve_full.png",
        "F1_curve.png": "f1_curve.png",
        "confusion_matrix_normalized.png": "confusion_matrix.png",
    }
    for src_name, dst_name in plot_mapping.items():
        src = run_dir / src_name
        if src.exists():
            shutil.copy2(src, results_dir / dst_name)
            print(f"Copied {src_name} -> {results_dir / dst_name}")

    print(f"\nAll evaluation artifacts in {results_dir.resolve()}/")


if __name__ == "__main__":
    main()
