#!/usr/bin/env python3
"""Run single-image obstacle detection and save a rendered result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from rail_obstacle_detect.constants import OUTPUT_DIR
from rail_obstacle_detect.utils.io import ensure_dir
from rail_obstacle_detect.utils.visualization import draw_detections


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run YOLO inference on a single image."
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to trained YOLO weights, for example best.pt.",
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Path to the input image.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold.",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="NMS IoU threshold.",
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
        "--output-dir",
        type=str,
        default=str(OUTPUT_DIR / "inference"),
        help="Directory for rendered detection images.",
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
    return parser.parse_args()


def load_per_class_thresholds(json_path: str) -> dict[int, float]:
    """Load per-class confidence thresholds from a JSON file."""
    with open(json_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return {
        int(class_id): float(item["optimal_threshold"])
        for class_id, item in data.items()
    }


def filter_by_per_class_thresholds(boxes, class_ids, confidences, thresholds: dict[int, float]):
    """Keep only detections whose confidence meets the per-class threshold."""
    keep_idx = [
        i for i, (cls_id, conf) in enumerate(zip(class_ids, confidences))
        if conf >= thresholds.get(cls_id, 0.25)
    ]
    if not keep_idx:
        return [], [], []
    return (
        [boxes[i] for i in keep_idx],
        [class_ids[i] for i in keep_idx],
        [confidences[i] for i in keep_idx],
    )


def main() -> None:
    """Run image detection and save a visualization."""
    args = parse_args()
    output_dir = ensure_dir(Path(args.output_dir))
    source_path = Path(args.source)

    per_class_thresholds: dict[int, float] | None = None
    if args.thresholds_json:
        per_class_thresholds = load_per_class_thresholds(args.thresholds_json)
        print(f"Loaded per-class thresholds: {per_class_thresholds}")

    # Use low conf threshold when per-class thresholds are active
    predict_conf = min(per_class_thresholds.values()) if per_class_thresholds else args.conf

    model = YOLO(args.weights)
    result = model.predict(
        source=str(source_path),
        conf=predict_conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        augment=args.tta,
        verbose=False,
    )[0]

    image = cv2.imread(str(source_path))
    if image is None:
        raise FileNotFoundError(f"failed to read image: {source_path}")

    if result.boxes is None or len(result.boxes) == 0:
        rendered = image
    else:
        boxes = result.boxes.xyxy.cpu().numpy().astype(int).tolist()
        class_ids = result.boxes.cls.cpu().numpy().astype(int).tolist()
        confidences = result.boxes.conf.cpu().numpy().astype(float).tolist()

        if per_class_thresholds:
            boxes, class_ids, confidences = filter_by_per_class_thresholds(
                boxes, class_ids, confidences, per_class_thresholds
            )

        if not boxes:
            rendered = image
        else:
            rendered = draw_detections(image, boxes, class_ids, confidences)

    output_path = output_dir / f"{source_path.stem}_detected{source_path.suffix}"
    cv2.imwrite(str(output_path), rendered)
    print(f"Detection result saved to: {output_path}")
    if result.boxes is not None and len(result.boxes) > 0:
        print(f"Detections: {len(boxes) if per_class_thresholds else len(result.boxes)}")


if __name__ == "__main__":
    main()
