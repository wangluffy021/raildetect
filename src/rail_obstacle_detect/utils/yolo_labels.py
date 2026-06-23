"""Utilities for validating and converting YOLO-style label files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from rail_obstacle_detect.constants import CLASS_NAMES


@dataclass
class LabelIssue:
    """Describes a label problem found during dataset validation."""

    file_path: Path
    line_no: int
    message: str


@dataclass
class ConversionStats:
    """Tracks how many labels were left untouched or converted."""

    total_files: int = 0
    valid_box_lines: int = 0
    converted_polygon_lines: int = 0
    skipped_invalid_lines: int = 0


def _is_float_list(parts: list[str]) -> bool:
    try:
        [float(part) for part in parts]
        return True
    except ValueError:
        return False


def parse_label_line(line: str) -> tuple[int, list[float]]:
    """
    Parse one annotation line.

    Supported inputs:
    1. Standard detection format:
       class_id x_center y_center width height
    2. Polygon-like normalized points:
       class_id x1 y1 x2 y2 ... xn yn

    The caller decides whether the returned points represent a bbox line or
    require conversion into a bbox.
    """
    parts = line.strip().split()
    if len(parts) < 5:
        raise ValueError("line has fewer than 5 values")
    if not _is_float_list(parts[1:]):
        raise ValueError("coordinates contain non-numeric values")

    try:
        class_id = int(parts[0])
    except ValueError as exc:
        raise ValueError("class_id is not an integer") from exc

    if class_id not in CLASS_NAMES:
        raise ValueError(f"class_id {class_id} is outside expected range 0-4")

    values = [float(value) for value in parts[1:]]
    return class_id, values


def is_standard_yolo_box(values: list[float]) -> bool:
    """Return True when values exactly match YOLO bbox format."""
    return len(values) == 4


def validate_normalized_values(values: Iterable[float]) -> bool:
    """Check whether all normalized coordinates are within [0, 1]."""
    return all(0.0 <= value <= 1.0 for value in values)


def polygon_points_to_yolo_box(points: list[float]) -> list[float]:
    """
    Convert normalized polygon points into one normalized bounding box.

    The input must contain an even number of values: x1 y1 x2 y2 ...
    """
    if len(points) < 4 or len(points) % 2 != 0:
        raise ValueError("polygon line must contain pairs of x/y values")

    xs = points[0::2]
    ys = points[1::2]
    if not validate_normalized_values(xs) or not validate_normalized_values(ys):
        raise ValueError("polygon coordinates must be normalized to [0, 1]")

    x_min = min(xs)
    x_max = max(xs)
    y_min = min(ys)
    y_max = max(ys)

    x_center = (x_min + x_max) / 2.0
    y_center = (y_min + y_max) / 2.0
    width = x_max - x_min
    height = y_max - y_min

    return [x_center, y_center, width, height]


def validate_label_file(label_path: Path) -> list[LabelIssue]:
    """Validate one label file and return a list of issues."""
    issues: list[LabelIssue] = []
    lines = label_path.read_text(encoding="utf-8").splitlines()

    if not lines:
        issues.append(LabelIssue(label_path, 0, "empty label file"))
        return issues

    for line_no, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            issues.append(LabelIssue(label_path, line_no, "blank line"))
            continue

        try:
            _, values = parse_label_line(stripped)
        except ValueError as exc:
            issues.append(LabelIssue(label_path, line_no, str(exc)))
            continue

        if is_standard_yolo_box(values):
            if not validate_normalized_values(values):
                issues.append(LabelIssue(label_path, line_no, "bbox values are outside [0, 1]"))
            continue

        if len(values) % 2 != 0:
            issues.append(LabelIssue(label_path, line_no, "polygon line has an odd number of coordinates"))
            continue

        if not validate_normalized_values(values):
            issues.append(LabelIssue(label_path, line_no, "polygon values are outside [0, 1]"))

    return issues


def convert_label_file_to_detection_format(
    source_path: Path,
    target_path: Path,
    stats: ConversionStats,
) -> None:
    """
    Convert mixed-format labels into pure YOLO detection labels.

    Standard 5-column lines are copied as-is. Polygon-like lines are converted
    to the minimal enclosing bounding box.
    """
    converted_lines: list[str] = []
    stats.total_files += 1

    for line in source_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        try:
            class_id, values = parse_label_line(stripped)
        except ValueError:
            stats.skipped_invalid_lines += 1
            continue

        if is_standard_yolo_box(values):
            if not validate_normalized_values(values):
                stats.skipped_invalid_lines += 1
                continue
            bbox = values
            stats.valid_box_lines += 1
        else:
            try:
                bbox = polygon_points_to_yolo_box(values)
            except ValueError:
                stats.skipped_invalid_lines += 1
                continue
            stats.converted_polygon_lines += 1

        converted_lines.append(
            f"{class_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}"
        )

    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text("\n".join(converted_lines) + ("\n" if converted_lines else ""), encoding="utf-8")
