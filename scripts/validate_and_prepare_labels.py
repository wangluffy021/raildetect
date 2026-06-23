#!/usr/bin/env python3
"""Validate current labels and optionally convert polygon-like labels to boxes."""

from __future__ import annotations

import argparse
from pathlib import Path

from rail_obstacle_detect.constants import DATA_DIR
from rail_obstacle_detect.utils.io import corresponding_label_path, ensure_dir, iter_image_files
from rail_obstacle_detect.utils.yolo_labels import (
    ConversionStats,
    convert_label_file_to_detection_format,
    validate_label_file,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Validate label files and prepare pure YOLO detection labels."
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=str(DATA_DIR),
        help="Dataset root directory.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="data_clean",
        help="Output root for converted labels and copied image structure.",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Only print validation issues without creating converted labels.",
    )
    return parser.parse_args()


def validate_split(images_dir: Path, labels_dir: Path) -> list[str]:
    """Validate one dataset split and return issue strings."""
    problems: list[str] = []

    for image_path in iter_image_files(images_dir):
        label_path = corresponding_label_path(image_path, labels_dir)
        if not label_path.exists():
            problems.append(f"missing label for image: {image_path}")
            continue

        for issue in validate_label_file(label_path):
            problems.append(f"{issue.file_path}:{issue.line_no}: {issue.message}")

    return problems


def convert_split(
    source_images_dir: Path,
    source_labels_dir: Path,
    target_labels_dir: Path,
) -> ConversionStats:
    """Convert one dataset split into pure detection labels."""
    stats = ConversionStats()
    ensure_dir(target_labels_dir)

    for image_path in iter_image_files(source_images_dir):
        label_path = corresponding_label_path(image_path, source_labels_dir)
        if not label_path.exists():
            continue
        target_path = target_labels_dir / f"{image_path.stem}.txt"
        convert_label_file_to_detection_format(label_path, target_path, stats)

    return stats


def main() -> None:
    """Validate dataset and optionally create cleaned labels."""
    args = parse_args()
    data_root = Path(args.data_root)

    splits = {
        "train": (data_root / "train" / "images", data_root / "train" / "label"),
        "val": (data_root / "val" / "images", data_root / "val" / "label"),
    }

    all_problems: list[str] = []
    for split_name, (images_dir, labels_dir) in splits.items():
        problems = validate_split(images_dir, labels_dir)
        all_problems.extend([f"[{split_name}] {problem}" for problem in problems])

    if all_problems:
        print("Validation issues found:")
        for problem in all_problems:
            print(problem)
    else:
        print("No validation issues found.")

    if args.report_only:
        return

    output_root = Path(args.output_root)
    for split_name, (images_dir, labels_dir) in splits.items():
        target_labels_dir = output_root / split_name / "label"
        stats = convert_split(images_dir, labels_dir, target_labels_dir)
        print(
            f"[{split_name}] files={stats.total_files}, "
            f"valid_box_lines={stats.valid_box_lines}, "
            f"converted_polygon_lines={stats.converted_polygon_lines}, "
            f"skipped_invalid_lines={stats.skipped_invalid_lines}"
        )
        print(
            f"[{split_name}] images remain in-place at {images_dir}, "
            f"converted labels written to {target_labels_dir}"
        )


if __name__ == "__main__":
    main()
