"""File and path helper functions."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from rail_obstacle_detect.constants import SUPPORTED_IMAGE_SUFFIXES


def ensure_dir(path: Path) -> Path:
    """Create a directory when it does not exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def iter_image_files(directory: Path) -> Iterable[Path]:
    """Yield supported image files under a directory in sorted order."""
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES:
            yield path


def corresponding_label_path(image_path: Path, labels_dir: Path) -> Path:
    """Return the label path that matches an image stem."""
    return labels_dir / f"{image_path.stem}.txt"
