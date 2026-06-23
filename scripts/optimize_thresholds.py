#!/usr/bin/env python3
"""Find per-class confidence thresholds that maximize F1 on the validation set."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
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
    image_name: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Find per-class optimal confidence thresholds.")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--images-dir", type=str,
                        default=str(PROJECT_ROOT / "dataset_yolo" / "val" / "images"))
    parser.add_argument("--labels-dir", type=str,
                        default=str(PROJECT_ROOT / "dataset_yolo" / "val" / "labels"))
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--output-dir", type=str,
                        default=str(OUTPUT_DIR / "thresholds"))
    parser.add_argument("--min-conf", type=float, default=0.001)
    return parser.parse_args()


def yolo_to_xyxy(values, iw, ih):
    xc, yc, w, h = values
    return (xc - w/2)*iw, (yc - h/2)*ih, (xc + w/2)*iw, (yc + h/2)*ih


def load_ground_truth(label_path, iw, ih):
    if not label_path.exists():
        return []
    boxes = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        cid, vals = parse_label_line(s)
        if len(vals) != 4:
            continue
        x1, y1, x2, y2 = yolo_to_xyxy(vals, iw, ih)
        boxes.append(Box(class_id=cid, x1=x1, y1=y1, x2=x2, y2=y2))
    return boxes


def box_iou(a, b):
    x1 = max(a.x1, b.x1); y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2); y2 = min(a.y2, b.y2)
    iw = max(0.0, x2 - x1); ih = max(0.0, y2 - y1)
    inter = iw * ih
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def compute_f1(p, r):
    return 2 * p * r / (p + r) if (p + r) else 0.0


def main():
    args = parse_args()
    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)
    output_dir = ensure_dir(Path(args.output_dir))
    thresholds_path = output_dir / "optimized_thresholds.json"

    image_paths = list(iter_image_files(images_dir))
    if not image_paths:
        raise FileNotFoundError(f"no images in: {images_dir}")

    print(f"Loading model: {args.weights}")
    model = YOLO(args.weights)
    N = len(image_paths)

    # ---- Phase 1: Collect all predictions at min_conf, and GT per image ----
    print(f"Phase 1: Inference on {N} images...")
    # Per class: list of (confidence, is_tp) after matching
    matches_by_class: dict[int, list[tuple[float, bool]]] = {cid: [] for cid in CLASS_NAMES}
    gt_counts: dict[int, int] = {cid: 0 for cid in CLASS_NAMES}

    for idx, image_path in enumerate(image_paths, start=1):
        img = cv2.imread(str(image_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_boxes = load_ground_truth(corresponding_label_path(image_path, labels_dir), w, h)
        for b in gt_boxes:
            gt_counts[b.class_id] += 1

        result = model.predict(
            source=str(image_path), conf=args.min_conf, iou=args.nms_iou,
            imgsz=args.imgsz, device=args.device, verbose=False,
        )[0]

        preds: list[Box] = []
        if result.boxes is not None and len(result.boxes) > 0:
            xyxy = result.boxes.xyxy.cpu().numpy().astype(float).tolist()
            cls_ids = result.boxes.cls.cpu().numpy().astype(int).tolist()
            confs = result.boxes.conf.cpu().numpy().astype(float).tolist()
            preds = [Box(class_id=c, x1=x[0], y1=x[1], x2=x[2], y2=x[3],
                         confidence=conf, image_name=image_path.name)
                     for x, c, conf in zip(xyxy, cls_ids, confs)]

        # Greedy match: sort predictions by confidence descending
        preds.sort(key=lambda b: b.confidence, reverse=True)
        matched_gt: set[int] = set()

        for pred in preds:
            best_gt_idx = None
            best_iou = 0.0
            for gt_idx, gt_box in enumerate(gt_boxes):
                if gt_idx in matched_gt or gt_box.class_id != pred.class_id:
                    continue
                iou = box_iou(pred, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            if best_gt_idx is not None and best_iou >= args.match_iou:
                matched_gt.add(best_gt_idx)
                matches_by_class[pred.class_id].append((pred.confidence, True))   # TP
            else:
                matches_by_class[pred.class_id].append((pred.confidence, False))  # FP

        if idx % 50 == 0:
            print(f"  [{idx}/{N}] done")

    print("Phase 1 done.\n")

    # ---- Phase 2: For each class, sweep thresholds to find optimal ----
    thresholds_list = list(np.arange(0.01, 0.10, 0.01)) + \
                      list(np.arange(0.10, 0.50, 0.02)) + \
                      list(np.arange(0.50, 0.96, 0.02))

    results: dict[int, dict] = {}

    for class_id in sorted(CLASS_NAMES.keys()):
        gt_total = gt_counts[class_id]
        matches = sorted(matches_by_class[class_id], key=lambda x: x[0], reverse=True)

        if gt_total == 0 or not matches:
            results[class_id] = {"class_name": CLASS_NAMES[class_id],
                                 "optimal_threshold": 0.25, "optimal_f1": 0.0,
                                 "precision": 0.0, "recall": 0.0}
            print(f"  {CLASS_NAMES[class_id]}: no data, skip")
            continue

        best_thr, best_f1, best_p, best_r = 0.25, 0.0, 0.0, 0.0

        for thr in thresholds_list:
            tp = sum(1 for c, is_tp in matches if is_tp and c >= thr)
            fp = sum(1 for c, is_tp in matches if not is_tp and c >= thr)
            fn = gt_total - tp
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / gt_total if gt_total else 0.0
            f1 = compute_f1(prec, rec)
            if f1 > best_f1:
                best_f1, best_thr, best_p, best_r = f1, thr, prec, rec

        results[class_id] = {"class_name": CLASS_NAMES[class_id],
                             "optimal_threshold": round(best_thr, 3),
                             "optimal_f1": round(best_f1, 4),
                             "precision": round(best_p, 4),
                             "recall": round(best_r, 4)}
        print(f"  {CLASS_NAMES[class_id]:<14} thr={best_thr:.3f}  F1={best_f1:.4f}  "
              f"P={best_p:.4f}  R={best_r:.4f}")

    # ---- Output ----
    print(f"\n{'='*60}")
    print(f"Summary")
    print(f"{'='*60}")
    print(f"{'Class':<16} {'Opt.Thr':>8} {'F1':>8} {'Precision':>10} {'Recall':>8}")
    print("-" * 60)
    for cid in sorted(results):
        r = results[cid]
        print(f"{r['class_name']:<16} {r['optimal_threshold']:>8.3f} "
              f"{r['optimal_f1']:>8.4f} {r['precision']:>10.4f} {r['recall']:>8.4f}")

    payload = {str(cid): results[cid] for cid in sorted(results)}
    thresholds_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved to: {thresholds_path}")


if __name__ == "__main__":
    main()
