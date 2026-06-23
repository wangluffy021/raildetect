#!/usr/bin/env python3
"""Run batch inference on a validation image directory."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from rail_obstacle_detect.constants import CLASS_NAMES, DATA_DIR, OUTPUT_DIR
from rail_obstacle_detect.utils.io import ensure_dir, iter_image_files
from rail_obstacle_detect.utils.visualization import draw_detections


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run batch validation inference and save rendered images plus a CSV report."
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to trained YOLO weights, for example best.pt.",
    )
    parser.add_argument(
        "--source-dir",
        type=str,
        default=str(DATA_DIR / "val" / "images"),
        help="Directory that contains validation images.",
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
        default=str(OUTPUT_DIR / "batch_validation"),
        help="Directory for rendered images and CSV report.",
    )
    parser.add_argument(
        "--save-images",
        action="store_true",
        help="Save rendered images with predicted boxes.",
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


def write_detection_rows(
    writer: csv.DictWriter,
    image_path: Path,
    boxes: list[list[int]],
    class_ids: list[int],
    confidences: list[float],
) -> None:
    """Write one CSV row per detection."""
    if not boxes:
        writer.writerow(
            {
                "image": image_path.name,
                "class_id": "",
                "class_name": "",
                "confidence": "",
                "x1": "",
                "y1": "",
                "x2": "",
                "y2": "",
            }
        )
        return

    for box, class_id, confidence in zip(boxes, class_ids, confidences):
        x1, y1, x2, y2 = box
        writer.writerow(
            {
                "image": image_path.name,
                "class_id": class_id,
                "class_name": CLASS_NAMES.get(class_id, f"class_{class_id}"),
                "confidence": f"{confidence:.6f}",
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
            }
        )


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
    """Run batch inference on a validation image directory."""
    args = parse_args()
    source_dir = Path(args.source_dir)
    output_dir = ensure_dir(Path(args.output_dir))
    rendered_dir = ensure_dir(output_dir / "images")
    csv_path = output_dir / "detections.csv"

    image_paths = list(iter_image_files(source_dir))
    if not image_paths:
        raise FileNotFoundError(f"no supported images found in: {source_dir}")

    per_class_thresholds: dict[int, float] | None = None
    if args.thresholds_json:
        per_class_thresholds = load_per_class_thresholds(args.thresholds_json)
        print(f"Loaded per-class thresholds: {per_class_thresholds}")

    # Use low conf threshold when per-class thresholds are active
    predict_conf = min(per_class_thresholds.values()) if per_class_thresholds else args.conf

    model = YOLO(args.weights)
    class_counts = {class_id: 0 for class_id in CLASS_NAMES}
    images_with_detections = 0

    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        fieldnames = ["image", "class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        for index, image_path in enumerate(image_paths, start=1):
            result = model.predict(
                source=str(image_path),
                conf=predict_conf,
                iou=args.iou,
                imgsz=args.imgsz,
                device=args.device,
                augment=args.tta,
                verbose=False,
            )[0]

            image = cv2.imread(str(image_path))
            if image is None:
                print(f"[skip] failed to read image: {image_path}")
                continue

            if result.boxes is None or len(result.boxes) == 0:
                boxes: list[list[int]] = []
                class_ids: list[int] = []
                confidences: list[float] = []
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
                    images_with_detections += 1
                    for class_id in class_ids:
                        class_counts[class_id] = class_counts.get(class_id, 0) + 1

            write_detection_rows(writer, image_path, boxes, class_ids, confidences)

            if args.save_images:
                output_path = rendered_dir / f"{image_path.stem}_detected{image_path.suffix}"
                cv2.imwrite(str(output_path), rendered)

            print(f"[{index}/{len(image_paths)}] {image_path.name}: {len(boxes)} detections")

    print(f"Images processed: {len(image_paths)}")
    print(f"Images with detections: {images_with_detections}")
    print(f"CSV report saved to: {csv_path}")
    if args.save_images:
        print(f"Rendered images saved to: {rendered_dir}")

    for class_id, count in class_counts.items():
        print(f"{class_id} {CLASS_NAMES[class_id]}: {count}")


if __name__ == "__main__":
    main()
