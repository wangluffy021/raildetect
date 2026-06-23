#!/usr/bin/env python3
"""Simple web demo for rail obstacle detection."""

from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file
from ultralytics import YOLO

from rail_obstacle_detect.constants import CLASS_NAMES, PROJECT_ROOT
from rail_obstacle_detect.utils.visualization import draw_detections

app = Flask(__name__, template_folder=str(Path(__file__).parent / "templates"))

WEIGHTS = PROJECT_ROOT / "outputs/training/rail_obstacle_v3_s_balanced/weights/best.pt"
THRESHOLDS_PATH = PROJECT_ROOT / "outputs/thresholds_v3_s/optimized_thresholds.json"

model = YOLO(str(WEIGHTS))

per_class_thresholds: dict[int, float] = {}
if THRESHOLDS_PATH.exists():
    with open(THRESHOLDS_PATH) as f:
        data = json.load(f)
    per_class_thresholds = {
        int(k): float(v["optimal_threshold"]) for k, v in data.items()
    }

predict_conf = min(per_class_thresholds.values()) if per_class_thresholds else 0.25


@app.route("/")
def index():
    return render_template("index.html", classes=CLASS_NAMES, thresholds=per_class_thresholds)


@app.route("/detect", methods=["POST"])
def detect():
    file = request.files.get("image")
    if not file:
        return jsonify({"error": "no image uploaded"}), 400

    image_bytes = file.read()
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return jsonify({"error": "failed to decode image"}), 400

    result = model.predict(source=image, conf=predict_conf, iou=0.45,
                           imgsz=640, verbose=False)[0]

    detections: list[dict] = []
    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy().astype(int).tolist()
        class_ids = result.boxes.cls.cpu().numpy().astype(int).tolist()
        confidences = result.boxes.conf.cpu().numpy().astype(float).tolist()

        # Per-class filter
        if per_class_thresholds:
            keep = [i for i, (cid, conf) in enumerate(zip(class_ids, confidences))
                    if conf >= per_class_thresholds.get(cid, 0.25)]
            boxes = [boxes[i] for i in keep]
            class_ids = [class_ids[i] for i in keep]
            confidences = [confidences[i] for i in keep]

        rendered = draw_detections(image.copy(), boxes, class_ids, confidences)

        detections = [
            {"class": CLASS_NAMES[cid], "confidence": round(cf, 3), "box": b}
            for cid, cf, b in zip(class_ids, confidences, boxes)
        ]
    else:
        rendered = image

    _, buf = cv2.imencode(".jpg", rendered, [cv2.IMWRITE_JPEG_QUALITY, 92])

    return jsonify({
        "detections": detections,
        "count": len(detections),
        "image_base64": buf.tobytes().hex(),
    })


@app.route("/result.jpg", methods=["POST"])
def result_image():
    file = request.files.get("image")
    if not file:
        return jsonify({"error": "no image"}), 400

    image_bytes = file.read()
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)

    result = model.predict(source=image, conf=predict_conf, iou=0.45,
                           imgsz=640, verbose=False)[0]

    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy().astype(int).tolist()
        class_ids = result.boxes.cls.cpu().numpy().astype(int).tolist()
        confidences = result.boxes.conf.cpu().numpy().astype(float).tolist()

        if per_class_thresholds:
            keep = [i for i, (cid, conf) in enumerate(zip(class_ids, confidences))
                    if conf >= per_class_thresholds.get(cid, 0.25)]
            boxes = [boxes[i] for i in keep]
            class_ids = [class_ids[i] for i in keep]
            confidences = [confidences[i] for i in keep]

        rendered = draw_detections(image.copy(), boxes, class_ids, confidences)
    else:
        rendered = image

    _, buf = cv2.imencode(".jpg", rendered, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return send_file(io.BytesIO(buf.tobytes()), mimetype="image/jpeg")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
