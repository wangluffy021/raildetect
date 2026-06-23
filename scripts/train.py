#!/usr/bin/env python3
"""Train a YOLO model for rail obstacle detection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import colorstr
from ultralytics.utils.torch_utils import unwrap_model

from rail_obstacle_detect.constants import CONFIG_DIR, OUTPUT_DIR
from rail_obstacle_detect.utils.augmentation import RailObstacleYOLODataset
from rail_obstacle_detect.utils.io import ensure_dir


VALID_MODEL_SIZES = {"n", "s", "m", "l", "x"}


class RailObstacleDetectionTrainer(DetectionTrainer):
    """Detection trainer that swaps in the custom augmentation dataset."""

    def __init__(self, *args, augmentation_config: dict[str, Any] | None = None, **kwargs):
        self.augmentation_config = augmentation_config or {}
        super().__init__(*args, **kwargs)

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        """Build a YOLO dataset with optional custom augmentation."""
        gs = max(int(unwrap_model(self.model).stride.max()), 32)
        return RailObstacleYOLODataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=self.args,
            rect=self.args.rect or mode == "val",
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            stride=gs,
            pad=0.0 if mode == "train" else 0.5,
            prefix=colorstr(f"{mode}: "),
            task=self.args.task,
            classes=self.args.classes,
            data=self.data,
            fraction=self.args.fraction if mode == "train" else 1.0,
            augmentation_config=self.augmentation_config if mode == "train" else {},
        )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train a YOLO model on the rail obstacle dataset."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="",
        help="Pretrained YOLO model checkpoint or YAML model definition. Overrides --model-size when set.",
    )
    parser.add_argument(
        "--model-size",
        type=str,
        default="n",
        choices=tuple(sorted(VALID_MODEL_SIZES)),
        help="YOLOv8 model size shortcut: n, s, m, l, x.",
    )
    parser.add_argument(
        "--aug-config",
        type=str,
        default="",
        help="Path to a JSON augmentation config. Empty uses Ultralytics default augmentation.",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=str(CONFIG_DIR / "dataset.yaml"),
        help="Dataset YAML configuration file.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Training image size.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="Training device, such as '0', '0,1', or 'cpu'.",
    )
    parser.add_argument(
        "--project",
        type=str,
        default=str(OUTPUT_DIR / "training"),
        help="Directory where Ultralytics saves training runs.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="rail_obstacle_yolo",
        help="Run name under the project directory.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of dataloader workers.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=30,
        help="Early stopping patience.",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="auto",
        choices=("auto", "SGD", "Adam", "AdamW"),
        help="Optimizer selection.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.01,
        help="Initial learning rate.",
    )
    parser.add_argument(
        "--lrf",
        type=float,
        default=0.01,
        help="Final learning-rate factor.",
    )
    parser.add_argument(
        "--cos-lr",
        action="store_true",
        help="Enable cosine learning-rate scheduling.",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="Label smoothing factor.",
    )
    parser.add_argument(
        "--freeze",
        type=int,
        default=0,
        help="Freeze the first N layers of the backbone.",
    )
    parser.add_argument(
        "--mixup",
        type=float,
        default=0.0,
        help="Mixup augmentation probability (0.0 to 1.0).",
    )
    parser.add_argument(
        "--cutmix",
        type=float,
        default=0.0,
        help="Cutmix augmentation probability (0.0 to 1.0).",
    )
    parser.add_argument(
        "--multi-scale",
        type=float,
        default=0.0,
        help="Multi-scale training gain ratio (e.g. 0.5 for +/-50%% image size).",
    )
    parser.add_argument(
        "--close-mosaic",
        type=int,
        default=10,
        help="Epoch to close mosaic augmentation.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0005,
        help="Weight decay for optimizer.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a previous interrupted training run.",
    )
    parser.add_argument(
        "--amp",
        type=str,
        default="false",
        choices=("true", "false"),
        help="Enable or disable Automatic Mixed Precision. Use false to avoid AMP online checks.",
    )
    return parser.parse_args()


def resolve_model_path(args: argparse.Namespace) -> str:
    """Resolve the effective model checkpoint path."""
    if args.model:
        return args.model
    if args.model_size not in VALID_MODEL_SIZES:
        raise ValueError(f"unsupported model size: {args.model_size}")
    return f"yolov8{args.model_size}.pt"


def load_augmentation_config(config_path: str) -> dict[str, Any]:
    """Load JSON augmentation config from disk."""
    if not config_path:
        return {}

    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"augmentation config not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        loaded = json.load(file)
    if not isinstance(loaded, dict):
        raise ValueError("augmentation config must be a JSON object")
    return loaded


def main() -> None:
    """Launch YOLO training."""
    args = parse_args()
    project_dir = ensure_dir(Path(args.project))
    model_path = resolve_model_path(args)
    augmentation_config = load_augmentation_config(args.aug_config)

    model = YOLO(model_path)
    train_kwargs = {
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "project": str(project_dir),
        "name": args.name,
        "workers": args.workers,
        "patience": args.patience,
        "resume": args.resume,
        "amp": args.amp.lower() == "true",
        "optimizer": args.optimizer,
        "lr0": args.lr,
        "lrf": args.lrf,
        "cos_lr": args.cos_lr,
        "label_smoothing": args.label_smoothing,
        "freeze": args.freeze,
        "mixup": args.mixup,
        "cutmix": args.cutmix,
        "multi_scale": args.multi_scale,
        "close_mosaic": args.close_mosaic,
        "weight_decay": args.weight_decay,
    }

    if augmentation_config:
        def trainer_factory(*trainer_args, **trainer_kwargs):
            return RailObstacleDetectionTrainer(
                *trainer_args,
                augmentation_config=augmentation_config,
                **trainer_kwargs,
            )

        model.train(trainer=trainer_factory, **train_kwargs)
        return

    model.train(**train_kwargs)


if __name__ == "__main__":
    main()
