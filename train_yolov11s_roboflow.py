#!/usr/bin/env python3
"""Train YOLOv11s-seg from a provided dataset YAML."""

from __future__ import annotations

import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLOv11s-seg from a local data.yaml file."
    )
    parser.add_argument(
        "--data-yaml",
        required=True,
        help="Path to YOLO segmentation data.yaml.",
    )
    parser.add_argument(
        "--runs-dir",
        default="artifacts",
        help="Directory where Ultralytics run outputs are saved.",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument(
        "--batch", default=-1, type=int, help="Batch size (-1 lets Ultralytics auto-pick)."
    )
    parser.add_argument(
        "--device",
        default="mps",
        help="Training device, e.g. mps, cpu, 0. Default uses Apple Silicon MPS.",
    )
    parser.add_argument(
        "--run-name", default="yolo11s_seg", help="Ultralytics run name."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_yaml = Path(args.data_yaml).resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")

    runs_dir = Path(args.runs_dir).resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)
    print("Using dataset config:", data_yaml)

    model = YOLO("yolo11s-seg.pt")
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(runs_dir),
        name=args.run_name,
        exist_ok=True,
        seed=42,
        deterministic=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    print("\nTraining complete.")
    print("Run directory:", results.save_dir)
    print("Best checkpoint:", best_pt.resolve())


if __name__ == "__main__":
    main()
