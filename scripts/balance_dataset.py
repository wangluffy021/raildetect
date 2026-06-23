#!/usr/bin/env python3
"""Balance a YOLO dataset by oversampling images containing minority classes.

For each image in the training set, inspect the classes present.  If an image
contains at least one minority class whose total instance count falls below
`target_count`, the image (together with its label) is duplicated.

Duplication is capped at `max_copies` to avoid severe overfitting on a handful
of images.

Validation split is copied unchanged.
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from rail_obstacle_detect.constants import CLASS_NAMES, SUPPORTED_IMAGE_SUFFIXES
from rail_obstacle_detect.utils.io import ensure_dir
from rail_obstacle_detect.utils.yolo_labels import parse_label_line

# Classes to balance (minority): landslide=2, wild_boar=3, fallen_tree=4
MINORITY_CLASSES = {2, 3, 4}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Oversample minority-class images to balance a YOLO dataset."
    )
    parser.add_argument(
        "--source-root",
        type=str,
        default="dataset_yolo",
        help="Standard Ultralytics dataset root (contains train/, val/).",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="dataset_yolo_balanced",
        help="Output balanced dataset root.",
    )
    parser.add_argument(
        "--target-ratio",
        type=float,
        default=0.4,
        help="Target ratio of minority class count / majority class count.",
    )
    parser.add_argument(
        "--max-copies",
        type=int,
        default=3,
        help="Maximum number of total copies per image (1 original + 2 dupes).",
    )
    return parser.parse_args()


def image_label_pairs(split_dir: Path) -> list[tuple[Path, Path]]:
    """Return sorted (image_path, label_path) pairs for a YOLO split."""
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
    pairs: list[tuple[Path, Path]] = []

    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
            continue
        label_path = labels_dir / f"{img_path.stem}.txt"
        if label_path.exists():
            pairs.append((img_path, label_path))
    return pairs


def classes_in_label(label_path: Path) -> set[int]:
    """Return the set of class IDs present in a label file."""
    classes: set[int] = set()
    for line in label_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            cls_id, _ = parse_label_line(stripped)
        except ValueError:
            continue
        classes.add(cls_id)
    return classes


def main() -> None:
    args = parse_args()
    source = Path(args.source_root)
    output = Path(args.output_root)

    train_pairs = image_label_pairs(source / "train")
    val_pairs = image_label_pairs(source / "val")

    # Count per-class BOX INSTANCES in training set
    class_box_counts: Counter[int] = Counter()
    image_minority: dict[str, set[int]] = {}  # stem → minority classes present
    image_class_boxes: dict[str, Counter[int]] = {}  # stem → per-class box count

    for img_path, label_path in train_pairs:
        stem = img_path.stem
        per_class: Counter[int] = Counter()
        for line in label_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                cls_id, _ = parse_label_line(stripped)
            except ValueError:
                continue
            per_class[cls_id] += 1
            class_box_counts[cls_id] += 1

        image_class_boxes[stem] = per_class
        classes = set(per_class.keys())
        minority = classes & MINORITY_CLASSES
        if minority:
            image_minority[stem] = minority

    majority_count = max(class_box_counts.values())
    target_count = int(majority_count * args.target_ratio)

    print(f"Per-class box counts: {dict(sorted(class_box_counts.items()))}")
    print(f"Majority count: {majority_count}, target minority count: {target_count}")
    print(f"Images containing minority classes: {len(image_minority)}/{len(train_pairs)}")

    # Compute duplication factors per minority class
    copies_needed: dict[int, int] = {}
    for cls_id in MINORITY_CLASSES:
        current = class_box_counts.get(cls_id, 0)
        if current >= target_count:
            copies_needed[cls_id] = 1
        else:
            factor = target_count / current
            copies_needed[cls_id] = min(args.max_copies, max(1, round(factor)))

    print(f"Copies per minority class: {copies_needed}")

    # Build copy plan per image
    for img_path, label_path in train_pairs:
        stem = img_path.stem
        minority = image_minority.get(stem, set())
        n_copies = 1
        for cls_id in minority:
            n_copies = max(n_copies, copies_needed.get(cls_id, 1))
        image_minority[stem] = {"copies": n_copies} if minority else set()

    # --- Copy ---
    for split, pairs in [("train", train_pairs), ("val", val_pairs)]:
        out_images = ensure_dir(output / split / "images")
        out_labels = ensure_dir(output / split / "labels")

        for img_path, label_path in pairs:
            if split == "val":
                shutil.copy2(img_path, out_images / img_path.name)
                shutil.copy2(label_path, out_labels / label_path.name)
                continue

            stem = img_path.stem
            info = image_minority.get(stem, set())
            n_copies = info.get("copies", 1) if isinstance(info, dict) else 1

            for copy_idx in range(n_copies):
                if copy_idx == 0:
                    img_dst = out_images / img_path.name
                    lbl_dst = out_labels / label_path.name
                else:
                    img_dst = out_images / f"{stem}_dup{copy_idx}{img_path.suffix}"
                    lbl_dst = out_labels / f"{stem}_dup{copy_idx}.txt"

                shutil.copy2(img_path, img_dst)
                shutil.copy2(label_path, lbl_dst)

    # Summary
    total_train = len(list((output / "train" / "images").iterdir()))
    total_val = len(list((output / "val" / "images").iterdir()))
    print(f"\nBalanced dataset: train={total_train} images, val={total_val} images")
    print(f"Saved to: {output}")


if __name__ == "__main__":
    main()
