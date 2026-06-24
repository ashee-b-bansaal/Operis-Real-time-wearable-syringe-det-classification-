#!/usr/bin/env python3
"""Train an image classifier with 5-fold CV using fold pools.

Expected dataset structure:
dataset2_folds/
  fold_1/<class_name>/*.jpg
  fold_2/<class_name>/*.jpg
  ...
  fold_5/<class_name>/*.jpg

For each run:
- 4 folds are used for training
- 1 held-out fold is used for validation
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass
class Sample:
    path: Path
    label: int


class FolderSamplesDataset(Dataset):
    def __init__(self, samples: list[Sample], tfm: transforms.Compose):
        self.samples = samples
        self.tfm = tfm

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        img = Image.open(sample.path).convert("RGB")
        return self.tfm(img), sample.label


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="5-fold CV classifier training on dataset2 folds.")
    parser.add_argument("--fold-root", default="dataset2_folds", help="Path to fold pools root.")
    parser.add_argument("--epochs", type=int, default=40, help="Epochs per fold.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size.")
    parser.add_argument("--imgsz", type=int, default=224, help="Input image size.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay.")
    parser.add_argument("--workers", type=int, default=4, help="Data loader workers.")
    parser.add_argument("--label-smoothing", type=float, default=0.05, help="Label smoothing.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    parser.add_argument("--output-dir", default="artifacts/classifier_5fold", help="Outputs root.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_class_names(fold_dirs: list[Path]) -> list[str]:
    classes = set()
    for fold in fold_dirs:
        for p in fold.iterdir():
            if p.is_dir():
                classes.add(p.name)
    if not classes:
        raise ValueError("No class folders found in fold directories.")
    return sorted(classes)


def collect_fold_samples(fold_dir: Path, class_to_idx: dict[str, int]) -> list[Sample]:
    samples: list[Sample] = []
    for cls_name, cls_idx in class_to_idx.items():
        cls_dir = fold_dir / cls_name
        if not cls_dir.exists():
            continue
        for img_path in cls_dir.iterdir():
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                samples.append(Sample(path=img_path, label=cls_idx))
    return samples


def build_transforms(imgsz: int):
    train_tfm = transforms.Compose(
        [
            transforms.RandomResizedCrop(imgsz, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    val_tfm = transforms.Compose(
        [
            transforms.Resize((imgsz, imgsz)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_tfm, val_tfm


def make_model(num_classes: int) -> nn.Module:
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: AdamW | None,
    device: torch.device,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    correct = 0
    count = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = model(x)
            loss = criterion(logits, y)
            if is_train:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        count += x.size(0)

    return total_loss / max(count, 1), correct / max(count, 1)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = pick_device(args.device)

    fold_root = Path(args.fold_root).resolve()
    fold_dirs = sorted([p for p in fold_root.iterdir() if p.is_dir() and p.name.startswith("fold_")])
    if len(fold_dirs) != 5:
        raise ValueError(f"Expected 5 folds in {fold_root}, found {len(fold_dirs)}")

    class_names = get_class_names(fold_dirs)
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "class_names.json").write_text(
        json.dumps(class_names, indent=2), encoding="utf-8"
    )

    train_tfm, val_tfm = build_transforms(args.imgsz)
    cv_results = []

    for val_idx, val_fold in enumerate(fold_dirs):
        fold_name = f"run_{val_idx + 1}_val_{val_fold.name}"
        fold_out = output_dir / fold_name
        fold_out.mkdir(parents=True, exist_ok=True)

        val_samples = collect_fold_samples(val_fold, class_to_idx)
        train_samples: list[Sample] = []
        for idx, fold in enumerate(fold_dirs):
            if idx == val_idx:
                continue
            train_samples.extend(collect_fold_samples(fold, class_to_idx))

        train_ds = FolderSamplesDataset(train_samples, train_tfm)
        val_ds = FolderSamplesDataset(val_samples, val_tfm)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
        )

        model = make_model(num_classes=len(class_names)).to(device)
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
        optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

        best_val_acc = -1.0
        history = []
        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = run_epoch(
                model, train_loader, criterion, optimizer, device
            )
            val_loss, val_acc = run_epoch(model, val_loader, criterion, None, device)
            scheduler.step()

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
            history.append(row)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "class_names": class_names,
                        "val_fold": val_fold.name,
                        "args": vars(args),
                    },
                    fold_out / "best.pt",
                )

        (fold_out / "history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        fold_summary = {
            "run_name": fold_name,
            "val_fold": val_fold.name,
            "train_samples": len(train_samples),
            "val_samples": len(val_samples),
            "best_val_acc": best_val_acc,
        }
        (fold_out / "summary.json").write_text(
            json.dumps(fold_summary, indent=2), encoding="utf-8"
        )
        cv_results.append(fold_summary)

    mean_best_val_acc = sum(x["best_val_acc"] for x in cv_results) / len(cv_results)
    final_summary = {
        "device": str(device),
        "fold_results": cv_results,
        "mean_best_val_acc": mean_best_val_acc,
    }
    (output_dir / "cv_summary.json").write_text(
        json.dumps(final_summary, indent=2), encoding="utf-8"
    )
    print("Cross-validation finished.")
    print(f"Summary: {output_dir / 'cv_summary.json'}")


if __name__ == "__main__":
    main()
