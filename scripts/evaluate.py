#!/usr/bin/env python3
"""Evaluate a trained YOLO model against validation labels."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
from ultralytics import YOLO

from rail_obstacle_detect.constants import CLASS_NAMES, OUTPUT_DIR, PROJECT_ROOT
from rail_obstacle_detect.utils.io import corresponding_label_path, ensure_dir, iter_image_files
from rail_obstacle_detect.utils.yolo_labels import parse_label_line


@dataclass
class Box:
    """A single detection or ground-truth box in xyxy pixel format."""

    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 1.0


@dataclass
class ClassMetrics:
    """Confusion counts for one class."""

    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        denominator = self.tp + self.fp
        return self.tp / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        denominator = self.tp + self.fn
        return self.tp / denominator if denominator else 0.0

    @property
    def f1(self) -> float:
        denominator = self.precision + self.recall
        return 2 * self.precision * self.recall / denominator if denominator else 0.0


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate YOLO predictions with precision, recall, and F1."
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to trained YOLO weights, for example best.pt.",
    )
    parser.add_argument(
        "--images-dir",
        type=str,
        default=str(PROJECT_ROOT / "dataset_yolo" / "val" / "images"),
        help="Directory that contains validation images.",
    )
    parser.add_argument(
        "--labels-dir",
        type=str,
        default=str(PROJECT_ROOT / "dataset_yolo" / "val" / "labels"),
        help="Directory that contains YOLO validation labels.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for model predictions.",
    )
    parser.add_argument(
        "--nms-iou",
        type=float,
        default=0.45,
        help="NMS IoU threshold used during model prediction.",
    )
    parser.add_argument(
        "--match-iou",
        type=float,
        default=0.5,
        help="IoU threshold used to match predictions with ground truth.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Inference device, such as '0' or 'cpu'.",
    )
    parser.add_argument(
        "--tta",
        action="store_true",
        help="Enable test-time augmentation (flip + multi-scale).",
    )
    parser.add_argument(
        "--thresholds-json",
        type=str,
        default="",
        help="Path to optimized_thresholds.json for per-class confidence filters.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(OUTPUT_DIR / "evaluation"),
        help="Directory for metrics CSV files.",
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
    """Load YOLO label boxes for one image."""
    if not label_path.exists():
        return []

    boxes: list[Box] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        class_id, values = parse_label_line(stripped)
        if len(values) != 4:
            raise ValueError(f"expected standard YOLO bbox in {label_path}: {stripped}")
        x1, y1, x2, y2 = yolo_to_xyxy(values, image_width, image_height)
        boxes.append(Box(class_id=class_id, x1=x1, y1=y1, x2=x2, y2=y2))
    return boxes


def box_iou(a: Box, b: Box) -> float:
    """Compute IoU for two xyxy boxes."""
    inter_x1 = max(a.x1, b.x1)
    inter_y1 = max(a.y1, b.y1)
    inter_x2 = min(a.x2, b.x2)
    inter_y2 = min(a.y2, b.y2)
    inter_width = max(0.0, inter_x2 - inter_x1)
    inter_height = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_width * inter_height

    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    union = area_a + area_b - inter_area
    return inter_area / union if union else 0.0


def match_predictions(
    predictions: list[Box],
    ground_truth: list[Box],
    match_iou: float,
    metrics: dict[int, ClassMetrics],
) -> tuple[int, int, int]:
    """Match predictions to ground truth and update class metrics."""
    matched_gt_indices: set[int] = set()
    sorted_predictions = sorted(predictions, key=lambda box: box.confidence, reverse=True)

    image_tp = 0
    image_fp = 0

    for prediction in sorted_predictions:
        best_gt_index: int | None = None
        best_iou = 0.0

        for gt_index, gt_box in enumerate(ground_truth):
            if gt_index in matched_gt_indices:
                continue
            if prediction.class_id != gt_box.class_id:
                continue
            iou = box_iou(prediction, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_index = gt_index

        if best_gt_index is not None and best_iou >= match_iou:
            matched_gt_indices.add(best_gt_index)
            metrics[prediction.class_id].tp += 1
            image_tp += 1
        else:
            metrics[prediction.class_id].fp += 1
            image_fp += 1

    image_fn = 0
    for gt_index, gt_box in enumerate(ground_truth):
        if gt_index not in matched_gt_indices:
            metrics[gt_box.class_id].fn += 1
            image_fn += 1

    return image_tp, image_fp, image_fn


def result_to_boxes(result) -> list[Box]:
    """Convert a Ultralytics prediction result to Box objects."""
    if result.boxes is None or len(result.boxes) == 0:
        return []

    xyxy = result.boxes.xyxy.cpu().numpy().astype(float).tolist()
    class_ids = result.boxes.cls.cpu().numpy().astype(int).tolist()
    confidences = result.boxes.conf.cpu().numpy().astype(float).tolist()

    boxes: list[Box] = []
    for coords, class_id, confidence in zip(xyxy, class_ids, confidences):
        x1, y1, x2, y2 = coords
        boxes.append(
            Box(
                class_id=class_id,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                confidence=confidence,
            )
        )
    return boxes


def write_summary_csv(metrics: dict[int, ClassMetrics], output_path: Path) -> None:
    """Write per-class and overall metrics to CSV."""
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        fieldnames = ["class_id", "class_name", "tp", "fp", "fn", "precision", "recall", "f1"]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        total = ClassMetrics()
        for class_id, class_metrics in metrics.items():
            total.tp += class_metrics.tp
            total.fp += class_metrics.fp
            total.fn += class_metrics.fn
            writer.writerow(
                {
                    "class_id": class_id,
                    "class_name": CLASS_NAMES[class_id],
                    "tp": class_metrics.tp,
                    "fp": class_metrics.fp,
                    "fn": class_metrics.fn,
                    "precision": f"{class_metrics.precision:.6f}",
                    "recall": f"{class_metrics.recall:.6f}",
                    "f1": f"{class_metrics.f1:.6f}",
                }
            )

        writer.writerow(
            {
                "class_id": "all",
                "class_name": "all",
                "tp": total.tp,
                "fp": total.fp,
                "fn": total.fn,
                "precision": f"{total.precision:.6f}",
                "recall": f"{total.recall:.6f}",
                "f1": f"{total.f1:.6f}",
            }
        )


def write_image_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    """Write per-image confusion counts to CSV."""
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        fieldnames = ["image", "gt_count", "pred_count", "tp", "fp", "fn"]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(metrics: dict[int, ClassMetrics]) -> None:
    """Print metrics in a compact table."""
    total = ClassMetrics()
    print("class_id class_name     tp    fp    fn  precision  recall  f1")
    for class_id, class_metrics in metrics.items():
        total.tp += class_metrics.tp
        total.fp += class_metrics.fp
        total.fn += class_metrics.fn
        print(
            f"{class_id:<8} {CLASS_NAMES[class_id]:<12} "
            f"{class_metrics.tp:>4} {class_metrics.fp:>5} {class_metrics.fn:>5} "
            f"{class_metrics.precision:>9.3f} {class_metrics.recall:>7.3f} {class_metrics.f1:>5.3f}"
        )
    print(
        f"{'all':<8} {'all':<12} "
        f"{total.tp:>4} {total.fp:>5} {total.fn:>5} "
        f"{total.precision:>9.3f} {total.recall:>7.3f} {total.f1:>5.3f}"
    )


def main() -> None:
    """Evaluate model predictions against YOLO validation labels."""
    args = parse_args()
    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)
    output_dir = ensure_dir(Path(args.output_dir))
    summary_csv_path = output_dir / "metrics_summary.csv"
    image_csv_path = output_dir / "metrics_by_image.csv"

    # Load per-class thresholds if provided
    per_class_thresholds: dict[int, float] | None = None
    if args.thresholds_json:
        with open(args.thresholds_json, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        per_class_thresholds = {int(k): float(v["optimal_threshold"]) for k, v in data.items()}
        print(f"Per-class thresholds: {per_class_thresholds}")

    predict_conf = min(per_class_thresholds.values()) if per_class_thresholds else args.conf

    image_paths = list(iter_image_files(images_dir))
    if not image_paths:
        raise FileNotFoundError(f"no supported images found in: {images_dir}")

    model = YOLO(args.weights)
    metrics = {class_id: ClassMetrics() for class_id in CLASS_NAMES}
    image_rows: list[dict[str, object]] = []

    for index, image_path in enumerate(image_paths, start=1):
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"[skip] failed to read image: {image_path}")
            continue

        image_height, image_width = image.shape[:2]
        label_path = corresponding_label_path(image_path, labels_dir)
        ground_truth = load_ground_truth(label_path, image_width, image_height)

        result = model.predict(
            source=str(image_path),
            conf=predict_conf,
            iou=args.nms_iou,
            imgsz=args.imgsz,
            device=args.device,
            augment=args.tta,
            verbose=False,
        )[0]
        predictions = result_to_boxes(result)

        # Filter by per-class thresholds
        if per_class_thresholds:
            predictions = [
                b for b in predictions
                if b.confidence >= per_class_thresholds.get(b.class_id, args.conf)
            ]

        image_tp, image_fp, image_fn = match_predictions(
            predictions,
            ground_truth,
            args.match_iou,
            metrics,
        )
        image_rows.append(
            {
                "image": image_path.name,
                "gt_count": len(ground_truth),
                "pred_count": len(predictions),
                "tp": image_tp,
                "fp": image_fp,
                "fn": image_fn,
            }
        )
        print(
            f"[{index}/{len(image_paths)}] {image_path.name}: "
            f"gt={len(ground_truth)} pred={len(predictions)} "
            f"tp={image_tp} fp={image_fp} fn={image_fn}"
        )

    write_summary_csv(metrics, summary_csv_path)
    write_image_csv(image_rows, image_csv_path)
    print_summary(metrics)
    print(f"Summary metrics saved to: {summary_csv_path}")
    print(f"Per-image metrics saved to: {image_csv_path}")


if __name__ == "__main__":
    main()
