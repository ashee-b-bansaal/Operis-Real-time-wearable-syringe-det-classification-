#!/usr/bin/env python3
"""Realtime pipeline for either YOLO .pt (Ultralytics) or Hailo .hef."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import time
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Realtime USB camera inference with YOLO .pt or Hailo .hef."
    )
    parser.add_argument(
        "--backend",
        choices=["pt", "hef"],
        default="pt",
        help="Inference backend: pt (Ultralytics) or hef (Hailo GStreamer).",
    )
    parser.add_argument(
        "--model",
        default="best.pt",
        help="Path to model (.pt for --backend pt, .hef for --backend hef).",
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
        help="Inference device for --backend pt: mps, cpu, 0, etc.",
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
    parser.add_argument(
        "--hef-postprocess-so",
        default="",
        help="Required for --backend hef: path to Hailo postprocess .so.",
    )
    parser.add_argument(
        "--hef-postprocess-fn",
        default="filter",
        help="Required for --backend hef: function name inside postprocess .so.",
    )
    parser.add_argument(
        "--stream-host",
        default="",
        help="Optional for --backend hef: UDP stream destination host (laptop IP).",
    )
    parser.add_argument(
        "--stream-port",
        type=int,
        default=5000,
        help="UDP stream port when --stream-host is set.",
    )
    parser.add_argument(
        "--print-gst-only",
        action="store_true",
        help="Print the gst-launch command and exit (hef backend).",
    )
    return parser.parse_args()


def resolve_source(source: str):
    if source.isdigit():
        return int(source)
    return source


def run_pt_backend(args: argparse.Namespace) -> None:
    from ultralytics import YOLO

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


def build_hef_gst_pipeline(args: argparse.Namespace) -> str:
    model_path = Path(args.model).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"HEF model not found: {model_path}")
    if not args.hef_postprocess_so:
        raise ValueError("--hef-postprocess-so is required for --backend hef.")
    post_so = Path(args.hef_postprocess_so).resolve()
    if not post_so.exists():
        raise FileNotFoundError(f"Postprocess .so not found: {post_so}")
    if not str(args.source).isdigit():
        raise ValueError(
            "For --backend hef, --source must be a camera index (e.g. 0 or 1)."
        )

    device_path = f"/dev/video{int(args.source)}"
    sink_tail = "autovideosink sync=false"
    if args.stream_host:
        sink_tail = (
            "x264enc tune=zerolatency speed-preset=ultrafast bitrate=2500 key-int-max=30 ! "
            f"rtph264pay config-interval=1 pt=96 ! udpsink host={args.stream_host} "
            f"port={args.stream_port} sync=false"
        )

    return (
        f"gst-launch-1.0 -e "
        f"v4l2src device={device_path} ! "
        f"video/x-raw,width={args.width},height={args.height},framerate=30/1 ! "
        f"videoconvert ! videoscale ! video/x-raw,format=RGB,width={args.imgsz},height={args.imgsz} ! "
        f"hailonet hef-path={shlex.quote(str(model_path))} batch-size=1 force-writable=true ! "
        f"hailofilter so-path={shlex.quote(str(post_so))} function-name={shlex.quote(args.hef_postprocess_fn)} ! "
        f"hailooverlay ! videoconvert ! {sink_tail}"
    )


def run_hef_backend(args: argparse.Namespace) -> None:
    cmd = build_hef_gst_pipeline(args)
    print("\nHailo .hef realtime command:\n")
    print(cmd)
    print()
    if args.print_gst_only:
        return

    print("Starting Hailo pipeline. Press Ctrl+C to stop.")
    subprocess.run(cmd, shell=True, check=True)


def main() -> None:
    args = parse_args()
    if args.backend == "pt":
        run_pt_backend(args)
        return
    run_hef_backend(args)


if __name__ == "__main__":
    main()
