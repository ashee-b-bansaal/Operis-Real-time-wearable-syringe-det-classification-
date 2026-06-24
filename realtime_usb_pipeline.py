#!/usr/bin/env python3
"""Run realtime segmentation/detection from a USB camera using YOLO .pt weights."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Realtime USB camera inference with a YOLO .pt model."
    )
    parser.add_argument(
        "--model",
        default="best.pt",
        help="Path to YOLO model weights (.pt).",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera source index (e.g. 0/1) or video stream URL/path.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold.",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="IoU threshold for NMS.",
    )
    parser.add_argument(
        "--device",
        default="mps",
        help="Inference device: mps, cpu, 0, etc.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Requested capture width.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Requested capture height.",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Record annotated output video.",
    )
    parser.add_argument(
        "--record-path",
        default="artifacts/realtime_output.mp4",
        help="Output path when --record is enabled.",
    )
    return parser.parse_args()


def resolve_source(source: str):
    if source.isdigit():
        return int(source)
    return source


def main() -> None:
    args = parse_args()
    model_path = Path(args.model).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    source = resolve_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera source: {args.source}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    model = YOLO(str(model_path))

    writer = None
    if args.record:
        record_path = Path(args.record_path).resolve()
        record_path.parent.mkdir(parents=True, exist_ok=True)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(
            str(record_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (frame_w, frame_h),
        )
        print(f"Recording to: {record_path}")

    print(
        "Realtime inference started. Press 'q' to quit, 's' to save a snapshot."
    )

    last_t = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame read failed; stopping.")
            break

        results = model.predict(
            source=frame,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            verbose=False,
        )
        annotated = results[0].plot()

        now = time.time()
        fps = 1.0 / max(now - last_t, 1e-6)
        last_t = now
        cv2.putText(
            annotated,
            f"FPS: {fps:.1f}",
            (16, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("Syringe Realtime Inference", annotated)
        if writer is not None:
            writer.write(annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            snap_path = Path("artifacts") / f"snapshot_{int(time.time())}.jpg"
            snap_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(snap_path), annotated)
            print(f"Saved snapshot: {snap_path.resolve()}")

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
