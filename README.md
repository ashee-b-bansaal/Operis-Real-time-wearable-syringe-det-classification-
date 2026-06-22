# YOLOv11s Segmentation Training

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install ultralytics
```

## Train

```bash
.venv/bin/python train_yolov11s_roboflow.py \
  --data-yaml /absolute/path/to/data.yaml \
  --epochs 100 --imgsz 640 --batch -1 --device mps
```

The final checkpoint is printed as:

- `artifacts/yolo11s_seg/weights/best.pt`
