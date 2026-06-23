#!/usr/bin/env python3
"""Convert YOLO-format labels to COCO JSON format."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from rail_obstacle_detect.constants import CLASS_NAMES, SUPPORTED_IMAGE_SUFFIXES
from rail_obstacle_detect.utils.yolo_labels import parse_label_line


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert YOLO label files to COCO JSON format."
    )
    parser.add_argument(
        "--images-dir",
        type=str,
        default="data/test/images",
        help="Directory containing test images.",
    )
    parser.add_argument(
        "--labels-dir",
        type=str,
        default="data/test/labels",
        help="Directory containing YOLO label files.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/test_coco.json",
        help="Output path for COCO JSON file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build COCO categories
    categories = [
        {"id": class_id + 1, "name": name, "supercategory": "obstacle"}
        for class_id, name in CLASS_NAMES.items()
    ]

    coco_images: list[dict] = []
    coco_annotations: list[dict] = []
    annotation_id = 1

    # Sort for deterministic output
    image_files = sorted(
        p for p in images_dir.iterdir()
        if p.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    )

    for image_id, image_path in enumerate(image_files, start=1):
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"[skip] failed to read image: {image_path}")
            continue

        img_height, img_width = image.shape[:2]

        coco_images.append({
            "id": image_id,
            "file_name": image_path.name,
            "width": img_width,
            "height": img_height,
        })

        # Find corresponding label file
        label_path = labels_dir / (image_path.stem + ".txt")
        if not label_path.exists():
            print(f"[warn] no label for: {image_path.name}")
            continue

        for line in label_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue

            try:
                class_id, values = parse_label_line(stripped)
            except ValueError as exc:
                print(f"[warn] {label_path.name}: {exc}")
                continue

            if len(values) != 4:
                print(f"[warn] {label_path.name}: expected 4 bbox values, got {len(values)}")
                continue

            x_center, y_center, box_w, box_h = values

            # YOLO normalized xywh (center) → COCO absolute xywh (top-left)
            x_abs = (x_center - box_w / 2.0) * img_width
            y_abs = (y_center - box_h / 2.0) * img_height
            w_abs = box_w * img_width
            h_abs = box_h * img_height

            coco_annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": class_id + 1,  # COCO categories are 1-indexed
                "bbox": [round(x_abs, 2), round(y_abs, 2), round(w_abs, 2), round(h_abs, 2)],
                "area": round(w_abs * h_abs, 2),
                "iscrowd": 0,
            })
            annotation_id += 1

    coco_dict = {
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": categories,
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(coco_dict, f, indent=2, ensure_ascii=False)

    print(f"Converted {len(coco_images)} images, {len(coco_annotations)} annotations")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
