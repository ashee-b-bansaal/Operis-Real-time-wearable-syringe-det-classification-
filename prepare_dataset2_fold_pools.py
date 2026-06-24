#!/usr/bin/env python3
"""Build fold pools from dataset2 by combining train+val_no_overlap per class."""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create K class-stratified fold pools from dataset2 train+val_no_overlap. "
            "Each fold contains only class folders (no train/val inside fold)."
        )
    )
    parser.add_argument("--dataset-root", default="dataset2")
    parser.add_argument("--train-dir", default="train")
    parser.add_argument("--val-dir", default="val_no_overlap")
    parser.add_argument("--output-dir", default="dataset2_folds")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        dst.hardlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    args = parse_args()
    if args.folds < 2:
        raise ValueError("--folds must be >= 2")

    rng = random.Random(args.seed)
    dataset_root = Path(args.dataset_root).resolve()
    train_root = dataset_root / args.train_dir
    val_root = dataset_root / args.val_dir
    out_root = Path(args.output_dir).resolve()

    if not train_root.exists():
        raise FileNotFoundError(f"Missing train directory: {train_root}")
    if not val_root.exists():
        raise FileNotFoundError(f"Missing val directory: {val_root}")

    classes = sorted(
        {p.name for p in train_root.iterdir() if p.is_dir()}
        | {p.name for p in val_root.iterdir() if p.is_dir()}
    )
    if not classes:
        raise ValueError("No class folders found in dataset2.")

    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    per_class_counts: dict[str, int] = {}
    fold_totals = [0 for _ in range(args.folds)]

    for cls in classes:
        all_imgs = list_images(train_root / cls) + list_images(val_root / cls)
        if not all_imgs:
            print(f"Skipping empty class: {cls}")
            continue
        rng.shuffle(all_imgs)
        per_class_counts[cls] = len(all_imgs)

        for idx, img_path in enumerate(all_imgs):
            fold_idx = idx % args.folds
            dst = out_root / f"fold_{fold_idx + 1}" / cls / img_path.name
            link_or_copy(img_path, dst)
            fold_totals[fold_idx] += 1

    summary_path = out_root / "summary.txt"
    with summary_path.open("w", encoding="utf-8") as fh:
        fh.write("Class totals (train + val_no_overlap):\n")
        for cls in sorted(per_class_counts):
            fh.write(f"{cls}: {per_class_counts[cls]}\n")
        fh.write("\nFold totals:\n")
        for i, total in enumerate(fold_totals, start=1):
            fh.write(f"fold_{i}: {total}\n")

    print(f"Created fold pools at: {out_root}")
    print(f"Summary written to: {summary_path}")
    for i, total in enumerate(fold_totals, start=1):
        print(f"fold_{i}: {total}")


if __name__ == "__main__":
    main()
