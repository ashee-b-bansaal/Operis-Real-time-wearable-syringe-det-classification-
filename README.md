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

## Realtime USB-C Camera Pipeline

Use your trained checkpoint (for example `best.pt`) on a live USB camera feed:

```bash
.venv/bin/python realtime_usb_pipeline.py \
  --model best.pt \
  --source 0 \
  --imgsz 640 \
  --conf 0.25 \
  --device mps
```

Useful options:

- `--source 1` if your USB camera is not index `0`
- `--record --record-path artifacts/realtime_output.mp4` to save annotated video
- Press `q` to quit, `s` to save a snapshot frame

### Run with Hailo `.hef`

On Raspberry Pi with Hailo runtime/plugins installed:

```bash
python3 realtime_usb_pipeline.py \
  --backend hef \
  --model /path/to/model.hef \
  --source 0 \
  --imgsz 640 \
  --width 1280 --height 720 \
  --hef-postprocess-so /path/to/libpostprocess.so \
  --hef-postprocess-fn filter
```

Stream to laptop instead of local display:

```bash
python3 realtime_usb_pipeline.py \
  --backend hef \
  --model /path/to/model.hef \
  --source 0 \
  --imgsz 640 \
  --hef-postprocess-so /path/to/libpostprocess.so \
  --hef-postprocess-fn filter \
  --stream-host <LAPTOP_IP> \
  --stream-port 5000
```

On laptop (receive stream):

```bash
gst-launch-1.0 -v \
udpsrc port=5000 caps="application/x-rtp,media=video,encoding-name=H264,payload=96,clock-rate=90000" ! \
rtph264depay ! avdec_h264 ! videoconvert ! autovideosink sync=false
```

## Dataset2 5-Fold Classification

Restructure `dataset2` into fold pools (no train/val split inside each fold):

```bash
python3 prepare_dataset2_fold_pools.py \
  --dataset-root dataset2 \
  --output-dir dataset2_folds \
  --folds 5 \
  --seed 42
```

Train 5 runs of cross-validation (each run trains on 4 folds, validates on 1 fold):

```bash
python3 train_dataset2_5fold_cv.py \
  --fold-root dataset2_folds \
  --epochs 40 \
  --batch-size 64 \
  --imgsz 224 \
  --output-dir artifacts/classifier_5fold
```
