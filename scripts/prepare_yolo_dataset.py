#!/usr/bin/env python3
"""Prepare a standard Ultralytics-compatible YOLO dataset layout."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from rail_obstacle_detect.constants import DATA_DIR, SUPPORTED_IMAGE_SUFFIXES
from rail_obstacle_detect.utils.io import corresponding_label_path, ensure_dir, iter_image_files
from rail_obstacle_detect.utils.yolo_labels import (
    ConversionStats,
    convert_label_file_to_detection_format,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Convert the raw dataset into standard train/images + train/labels layout."
    )
    parser.add_argument(
        "--source-root",
        type=str,
        default=str(DATA_DIR),
        help="Raw dataset root. Expected subdirs: train/images, train/label, val/images, val/label.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="dataset_yolo",
        help="Output dataset root in Ultralytics standard layout.",
    )
    parser.add_argument(
        "--skip-images",
        action="store_true",
        help="Only generate labels and directory layout, do not copy images.",
    )
    return parser.parse_args()


def copy_image(image_path: Path, target_dir: Path) -> None:
    """Copy one image into the prepared dataset."""
    ensure_dir(target_dir)
    shutil.copy2(image_path, target_dir / image_path.name)


def prepare_split(
    split_name: str,
    source_images_dir: Path,
    source_labels_dir: Path,
    output_root: Path,
    skip_images: bool,
) -> ConversionStats:
    """Prepare one split under the standard YOLO layout."""
    target_images_dir = output_root / split_name / "images"
    target_labels_dir = output_root / split_name / "labels"
    ensure_dir(target_images_dir)
    ensure_dir(target_labels_dir)

    stats = ConversionStats()
    for image_path in iter_image_files(source_images_dir):
        if image_path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
            continue

        if not skip_images:
            copy_image(image_path, target_images_dir)

        source_label_path = corresponding_label_path(image_path, source_labels_dir)
        if not source_label_path.exists():
            continue

        target_label_path = target_labels_dir / f"{image_path.stem}.txt"
        convert_label_file_to_detection_format(source_label_path, target_label_path, stats)

    print(
        f"[{split_name}] files={stats.total_files}, "
        f"valid_box_lines={stats.valid_box_lines}, "
        f"converted_polygon_lines={stats.converted_polygon_lines}, "
        f"skipped_invalid_lines={stats.skipped_invalid_lines}"
    )
    return stats


def main() -> None:
    """Generate the standard dataset layout for training."""
    args = parse_args()
    source_root = Path(args.source_root)
    output_root = Path(args.output_root)

    prepare_split(
        "train",
        source_root / "train" / "images",
        source_root / "train" / "label",
        output_root,
        args.skip_images,
    )
    prepare_split(
        "val",
        source_root / "val" / "images",
        source_root / "val" / "label",
        output_root,
        args.skip_images,
    )
    print(f"Prepared standard YOLO dataset at: {output_root}")


if __name__ == "__main__":
    main()
