#!/usr/bin/env python3
"""Analyze detection errors from evaluation CSV outputs."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2

from rail_obstacle_detect.constants import CLASS_NAMES, OUTPUT_DIR, PROJECT_ROOT
from rail_obstacle_detect.utils.io import corresponding_label_path
from rail_obstacle_detect.utils.yolo_labels import parse_label_line


@dataclass
class Box:
    """A detection or ground-truth box in xyxy pixel format."""

    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 1.0


@dataclass
class DetectionRecord:
    """A detection row enriched with error classification."""

    image: str
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    status: str


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Analyze high-FP, high-FN, and confidence-boundary detections."
    )
    parser.add_argument(
        "--metrics-by-image",
        type=str,
        default=str(OUTPUT_DIR / "evaluation" / "metrics_by_image.csv"),
        help="Path to metrics_by_image.csv.",
    )
    parser.add_argument(
        "--detections",
        type=str,
        default=str(OUTPUT_DIR / "batch_validation" / "detections.csv"),
        help="Path to detections.csv.",
    )
    parser.add_argument(
        "--images-dir",
        type=str,
        default=str(PROJECT_ROOT / "dataset_yolo" / "val" / "images"),
        help="Directory of validation images for GT matching.",
    )
    parser.add_argument(
        "--labels-dir",
        type=str,
        default=str(PROJECT_ROOT / "dataset_yolo" / "val" / "labels"),
        help="Directory of validation labels for GT matching.",
    )
    parser.add_argument(
        "--match-iou",
        type=float,
        default=0.5,
        help="IoU threshold used to classify detections as TP or FP.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Number of rows to show for each category.",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default="",
        help="Optional path to export analysis as JSON.",
    )
    return parser.parse_args()


def yolo_to_xyxy(values: list[float], image_width: int, image_height: int) -> tuple[float, float, float, float]:
    """Convert normalized YOLO xywh values to pixel xyxy coordinates."""
    x_center, y_center, width, height = values
    x1 = (x_center - width / 2.0) * image_width
    y1 = (y_center - height / 2.0) * image_height
    x2 = (x_center + width / 2.0) * image_width
    y2 = (y_center + height / 2.0) * image_height
    return x1, y1, x2, y2


def load_ground_truth(label_path: Path, image_width: int, image_height: int) -> list[Box]:
    """Load ground-truth boxes for one image."""
    if not label_path.exists():
        return []

    boxes: list[Box] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        class_id, values = parse_label_line(stripped)
        if len(values) != 4:
            continue
        x1, y1, x2, y2 = yolo_to_xyxy(values, image_width, image_height)
        boxes.append(Box(class_id=class_id, x1=x1, y1=y1, x2=x2, y2=y2))
    return boxes


def box_iou(a: Box, b: Box) -> float:
    """Compute IoU between two boxes."""
    inter_x1 = max(a.x1, b.x1)
    inter_y1 = max(a.y1, b.y1)
    inter_x2 = min(a.x2, b.x2)
    inter_y2 = min(a.y2, b.y2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    union = area_a + area_b - inter_area
    return inter_area / union if union else 0.0


def load_metrics_by_image(csv_path: Path) -> list[dict[str, int | str]]:
    """Load per-image metrics rows."""
    rows: list[dict[str, int | str]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            rows.append(
                {
                    "image": row["image"],
                    "gt_count": int(row["gt_count"]),
                    "pred_count": int(row["pred_count"]),
                    "tp": int(row["tp"]),
                    "fp": int(row["fp"]),
                    "fn": int(row["fn"]),
                }
            )
    return rows


def load_detection_rows(csv_path: Path) -> dict[str, list[DetectionRecord]]:
    """Load detections grouped by image."""
    grouped: dict[str, list[DetectionRecord]] = {}
    with csv_path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            if not row["class_id"]:
                grouped.setdefault(row["image"], [])
                continue

            grouped.setdefault(row["image"], []).append(
                DetectionRecord(
                    image=row["image"],
                    class_id=int(row["class_id"]),
                    class_name=row["class_name"] or CLASS_NAMES.get(int(row["class_id"]), f"class_{row['class_id']}"),
                    confidence=float(row["confidence"]),
                    x1=float(row["x1"]),
                    y1=float(row["y1"]),
                    x2=float(row["x2"]),
                    y2=float(row["y2"]),
                    status="unmatched",
                )
            )
    return grouped


def classify_detections(
    detections_by_image: dict[str, list[DetectionRecord]],
    images_dir: Path,
    labels_dir: Path,
    match_iou: float,
) -> list[DetectionRecord]:
    """Classify detections as TP or FP by matching them to ground truth."""
    classified: list[DetectionRecord] = []

    for image_name, detections in detections_by_image.items():
        image_path = images_dir / image_name
        image = cv2.imread(str(image_path))
        if image is None:
            classified.extend(detections)
            continue

        image_height, image_width = image.shape[:2]
        ground_truth = load_ground_truth(corresponding_label_path(image_path, labels_dir), image_width, image_height)
        matched_gt_indices: set[int] = set()

        for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
            best_gt_index: int | None = None
            best_iou = 0.0
            prediction = Box(
                class_id=detection.class_id,
                x1=detection.x1,
                y1=detection.y1,
                x2=detection.x2,
                y2=detection.y2,
                confidence=detection.confidence,
            )

            for gt_index, gt_box in enumerate(ground_truth):
                if gt_index in matched_gt_indices or gt_box.class_id != detection.class_id:
                    continue
                iou = box_iou(prediction, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_index = gt_index

            detection.status = "tp" if best_gt_index is not None and best_iou >= match_iou else "fp"
            if detection.status == "tp":
                matched_gt_indices.add(best_gt_index)
            classified.append(detection)

    return classified


def print_section(title: str, rows: list[dict[str, object]], columns: list[str]) -> None:
    """Print a simple fixed-width table."""
    print(f"\n{title}")
    if not rows:
        print("  (none)")
        return

    widths = {}
    for column in columns:
        widths[column] = max(len(column), max(len(str(row[column])) for row in rows))

    header = "  " + "  ".join(f"{column:<{widths[column]}}" for column in columns)
    print(header)
    print("  " + "  ".join("-" * widths[column] for column in columns))
    for row in rows:
        print("  " + "  ".join(f"{str(row[column]):<{widths[column]}}" for column in columns))


def main() -> None:
    """Analyze evaluation outputs and print ranked error categories."""
    args = parse_args()
    metrics_rows = load_metrics_by_image(Path(args.metrics_by_image))
    detections_by_image = load_detection_rows(Path(args.detections))
    classified_detections = classify_detections(
        detections_by_image,
        images_dir=Path(args.images_dir),
        labels_dir=Path(args.labels_dir),
        match_iou=args.match_iou,
    )

    high_fp_images = sorted(
        (row for row in metrics_rows if int(row["fp"]) > 0),
        key=lambda row: (int(row["fp"]), int(row["pred_count"])),
        reverse=True,
    )[: args.top_n]
    high_fn_images = sorted(
        (row for row in metrics_rows if int(row["fn"]) > 0),
        key=lambda row: (int(row["fn"]), int(row["gt_count"])),
        reverse=True,
    )[: args.top_n]
    low_conf_tps = sorted(
        (
            {
                "image": record.image,
                "class_name": record.class_name,
                "confidence": f"{record.confidence:.6f}",
                "x1": int(record.x1),
                "y1": int(record.y1),
                "x2": int(record.x2),
                "y2": int(record.y2),
            }
            for record in classified_detections
            if record.status == "tp"
        ),
        key=lambda row: float(row["confidence"]),
    )[: args.top_n]
    high_conf_fps = sorted(
        (
            {
                "image": record.image,
                "class_name": record.class_name,
                "confidence": f"{record.confidence:.6f}",
                "x1": int(record.x1),
                "y1": int(record.y1),
                "x2": int(record.x2),
                "y2": int(record.y2),
            }
            for record in classified_detections
            if record.status == "fp"
        ),
        key=lambda row: float(row["confidence"]),
        reverse=True,
    )[: args.top_n]

    print_section(
        "High FP Images",
        high_fp_images,
        ["image", "fp", "pred_count", "tp", "fn", "gt_count"],
    )
    print_section(
        "High FN Images",
        high_fn_images,
        ["image", "fn", "gt_count", "tp", "fp", "pred_count"],
    )
    print_section(
        "Low-Confidence True Positives",
        low_conf_tps,
        ["image", "class_name", "confidence", "x1", "y1", "x2", "y2"],
    )
    print_section(
        "High-Confidence False Positives",
        high_conf_fps,
        ["image", "class_name", "confidence", "x1", "y1", "x2", "y2"],
    )

    if args.json_out:
        payload = {
            "high_fp_images": high_fp_images,
            "high_fn_images": high_fn_images,
            "low_confidence_true_positives": low_conf_tps,
            "high_confidence_false_positives": high_conf_fps,
            "classified_detections": [asdict(record) for record in classified_detections],
        }
        output_path = Path(args.json_out)
        output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nJSON report saved to: {output_path}")


if __name__ == "__main__":
    main()
