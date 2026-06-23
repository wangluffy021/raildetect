"""Custom augmentation utilities for rail obstacle detection."""

from __future__ import annotations

import random
from copy import deepcopy
from typing import Callable

import cv2
import numpy as np
from ultralytics.data.augment import Compose, Format, LetterBox
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils.instance import Instances


def _as_xyxy_array(boxes: np.ndarray) -> np.ndarray:
    """Return boxes as a float32 Nx4 array in xyxy format."""
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    return boxes.reshape(-1, 4).astype(np.float32, copy=False)


def _clip_and_filter_boxes(
    boxes: np.ndarray,
    labels: np.ndarray,
    width: int,
    height: int,
    min_area: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Clip boxes to image bounds and drop degenerate boxes."""
    boxes = _as_xyxy_array(boxes).copy()
    labels = np.asarray(labels)

    if boxes.size == 0:
        return boxes, labels.reshape(0)

    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = areas >= min_area
    return boxes[keep], labels[keep]


def _resize_image_and_boxes(
    image: np.ndarray,
    boxes: np.ndarray,
    target_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Resize an image and scale its boxes to the target size."""
    src_h, src_w = image.shape[:2]
    dst_h, dst_w = target_size
    if src_h == dst_h and src_w == dst_w:
        return image, _as_xyxy_array(boxes)

    resized = cv2.resize(image, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)
    boxes = _as_xyxy_array(boxes).copy()
    if boxes.size:
        boxes[:, [0, 2]] *= dst_w / max(src_w, 1)
        boxes[:, [1, 3]] *= dst_h / max(src_h, 1)
    return resized, boxes


class RailObstacleAugmentation:
    """Apply custom image and bounding-box augmentations."""

    DEFAULT_CONFIG = {
        "brightness_range": (0.6, 1.4),
        "contrast_range": (0.6, 1.4),
        "noise_prob": 0.3,
        "erase_prob": 0.2,
        "mixup_prob": 0.1,
        "crop_scale_range": (0.5, 1.0),
        "image_size": 640,
        "min_box_area": 4.0,
        "min_visible_ratio": 0.25,
        "brightness_contrast_prob": 0.7,
        "crop_prob": 0.5,
        "mixup_alpha": 0.2,
    }

    def __init__(self, config: dict | None = None):
        """Initialize configurable rail-obstacle augmentations."""
        merged = dict(self.DEFAULT_CONFIG)
        if config:
            merged.update(config)
        self.config = merged
        self.mixup_provider = self.config.get("mixup_provider")

    def __call__(
        self,
        image: np.ndarray,
        boxes: np.ndarray,
        labels: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply configured augmentations and return image, boxes, and labels."""
        image = np.asarray(image).copy()
        boxes = _as_xyxy_array(boxes)
        labels = np.asarray(labels).copy()

        image, boxes, labels = self._resize_to_config(image, boxes, labels)
        image, boxes, labels = self._random_crop_scale(image, boxes, labels)
        image = self._random_brightness_contrast(image)
        image = self._random_gaussian_noise(image)
        image = self._random_erasing(image)

        if self.mixup_provider and random.random() < float(self.config["mixup_prob"]):
            mixed = self.mixup_provider()
            if mixed is not None:
                mix_image, mix_boxes, mix_labels = mixed
                image, boxes, labels = self._apply_mixup(image, boxes, labels, mix_image, mix_boxes, mix_labels)

        height, width = image.shape[:2]
        boxes, labels = _clip_and_filter_boxes(
            boxes,
            labels,
            width=width,
            height=height,
            min_area=float(self.config["min_box_area"]),
        )
        return image, boxes.astype(np.float32), labels

    def _resize_to_config(
        self,
        image: np.ndarray,
        boxes: np.ndarray,
        labels: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        image_size = self.config.get("image_size")
        if image_size in (None, 0):
            return image, boxes, labels
        if isinstance(image_size, int):
            target_size = (image_size, image_size)
        else:
            target_size = tuple(image_size)
        resized_image, resized_boxes = _resize_image_and_boxes(image, boxes, target_size)
        return resized_image, resized_boxes, labels

    def _random_brightness_contrast(self, image: np.ndarray) -> np.ndarray:
        if random.random() >= float(self.config["brightness_contrast_prob"]):
            return image

        brightness_min, brightness_max = self.config["brightness_range"]
        contrast_min, contrast_max = self.config["contrast_range"]
        brightness = random.uniform(brightness_min, brightness_max)
        contrast = random.uniform(contrast_min, contrast_max)

        adjusted = image.astype(np.float32) * contrast
        adjusted += (brightness - 1.0) * 127.5
        return np.clip(adjusted, 0, 255).astype(np.uint8)

    def _random_gaussian_noise(self, image: np.ndarray) -> np.ndarray:
        if random.random() >= float(self.config["noise_prob"]):
            return image

        sigma = random.uniform(5.0, 20.0)
        noise = np.random.normal(0.0, sigma, image.shape).astype(np.float32)
        noised = image.astype(np.float32) + noise
        return np.clip(noised, 0, 255).astype(np.uint8)

    def _random_erasing(self, image: np.ndarray) -> np.ndarray:
        if random.random() >= float(self.config["erase_prob"]):
            return image

        height, width = image.shape[:2]
        erase_h = max(1, int(height * random.uniform(0.1, 0.3)))
        erase_w = max(1, int(width * random.uniform(0.1, 0.3)))
        top = random.randint(0, max(height - erase_h, 0))
        left = random.randint(0, max(width - erase_w, 0))

        erased = image.copy()
        fill = np.random.randint(0, 256, size=(erase_h, erase_w, image.shape[2]), dtype=np.uint8)
        erased[top : top + erase_h, left : left + erase_w] = fill
        return erased

    def _random_crop_scale(
        self,
        image: np.ndarray,
        boxes: np.ndarray,
        labels: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if random.random() >= float(self.config["crop_prob"]):
            return image, boxes, labels

        crop_min, crop_max = self.config["crop_scale_range"]
        crop_scale = random.uniform(crop_min, crop_max)
        if crop_scale >= 0.995:
            return image, boxes, labels

        height, width = image.shape[:2]
        crop_h = max(1, int(height * crop_scale))
        crop_w = max(1, int(width * crop_scale))
        original_areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) if len(boxes) else np.zeros(0)

        for _ in range(10):
            top = random.randint(0, max(height - crop_h, 0))
            left = random.randint(0, max(width - crop_w, 0))

            cropped_boxes = boxes.copy()
            if cropped_boxes.size:
                cropped_boxes[:, [0, 2]] -= left
                cropped_boxes[:, [1, 3]] -= top
                cropped_boxes[:, [0, 2]] = cropped_boxes[:, [0, 2]].clip(0, crop_w)
                cropped_boxes[:, [1, 3]] = cropped_boxes[:, [1, 3]].clip(0, crop_h)
                cropped_areas = (cropped_boxes[:, 2] - cropped_boxes[:, 0]) * (cropped_boxes[:, 3] - cropped_boxes[:, 1])
                visible_ratio = np.divide(
                    cropped_areas,
                    np.maximum(original_areas, 1.0),
                    out=np.zeros_like(cropped_areas),
                    where=np.maximum(original_areas, 1.0) > 0,
                )
                keep = visible_ratio >= float(self.config["min_visible_ratio"])
                cropped_boxes = cropped_boxes[keep]
                cropped_labels = labels[keep]
            else:
                cropped_labels = labels

            if len(boxes) and len(cropped_boxes) == 0:
                continue

            cropped_image = image[top : top + crop_h, left : left + crop_w]
            resized_image, resized_boxes = _resize_image_and_boxes(cropped_image, cropped_boxes, (height, width))
            return resized_image, resized_boxes, cropped_labels

        return image, boxes, labels

    def _apply_mixup(
        self,
        image: np.ndarray,
        boxes: np.ndarray,
        labels: np.ndarray,
        mix_image: np.ndarray,
        mix_boxes: np.ndarray,
        mix_labels: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mix_image, mix_boxes = _resize_image_and_boxes(mix_image, mix_boxes, image.shape[:2])
        alpha = float(self.config["mixup_alpha"])
        lam = np.random.beta(alpha, alpha) if alpha > 0 else 0.5
        mixed_image = cv2.addWeighted(image, lam, mix_image, 1.0 - lam, 0.0)
        mixed_boxes = np.concatenate([_as_xyxy_array(boxes), _as_xyxy_array(mix_boxes)], axis=0)
        mixed_labels = np.concatenate([np.asarray(labels), np.asarray(mix_labels)], axis=0)
        return mixed_image, mixed_boxes, mixed_labels


def get_augmentation_pipeline(
    stage: str,
    config: dict | None = None,
) -> Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build a train or validation augmentation pipeline."""
    normalized_stage = stage.lower()
    if normalized_stage == "train":
        return RailObstacleAugmentation(config=config)
    if normalized_stage == "val":
        augmentation = RailObstacleAugmentation(
            {
                **(config or {}),
                "brightness_contrast_prob": 0.0,
                "noise_prob": 0.0,
                "erase_prob": 0.0,
                "mixup_prob": 0.0,
                "crop_prob": 0.0,
            }
        )
        return augmentation
    raise ValueError(f"unsupported augmentation stage: {stage}")


class RailObstacleLabelTransform:
    """Ultralytics-compatible label transform wrapper."""

    def __init__(self, dataset: YOLODataset, config: dict | None = None):
        self.dataset = dataset
        train_config = dict(config or {})
        train_config["image_size"] = dataset.imgsz
        train_config["mixup_provider"] = self._sample_mixup_pair
        self.pipeline = RailObstacleAugmentation(train_config)

    def __call__(self, labels: dict) -> dict:
        transformed = deepcopy(labels)
        image = transformed["img"]
        instances = transformed["instances"]
        classes = np.asarray(transformed["cls"], dtype=np.float32).reshape(-1)

        instances.convert_bbox(format="xyxy")
        if instances.normalized:
            instances.denormalize(image.shape[1], image.shape[0])

        boxes = instances.bboxes.copy()
        image, boxes, classes = self.pipeline(image, boxes, classes)

        transformed["img"] = image
        transformed["cls"] = classes.astype(np.float32).reshape(-1, 1)
        transformed["instances"] = Instances(
            bboxes=boxes.astype(np.float32),
            segments=None,
            keypoints=None,
            bbox_format="xyxy",
            normalized=False,
        )
        transformed["resized_shape"] = image.shape[:2]
        return transformed

    def _sample_mixup_pair(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if len(self.dataset) <= 1:
            return None

        sample_index = random.randrange(len(self.dataset))
        sample = self.dataset.get_image_and_label(sample_index)
        image = sample["img"]
        instances = sample["instances"]
        instances.convert_bbox(format="xyxy")
        if instances.normalized:
            instances.denormalize(image.shape[1], image.shape[0])

        boxes = instances.bboxes.copy()
        labels = np.asarray(sample["cls"], dtype=np.float32).reshape(-1)
        return image, boxes, labels


class RailObstacleYOLODataset(YOLODataset):
    """YOLO dataset with optional custom rail-obstacle augmentations."""

    def __init__(self, *args, augmentation_config: dict | None = None, **kwargs):
        self.augmentation_config = augmentation_config or {}
        super().__init__(*args, **kwargs)

    def build_transforms(self, hyp: dict | None = None) -> Compose:
        if self.augment:
            transforms = Compose([LetterBox(new_shape=(self.imgsz, self.imgsz), scaleup=True)])
            transforms.append(RailObstacleLabelTransform(self, config=self.augmentation_config))
        else:
            transforms = Compose([LetterBox(new_shape=(self.imgsz, self.imgsz), scaleup=False)])

        transforms.append(
            Format(
                bbox_format="xywh",
                normalize=True,
                return_mask=self.use_segments,
                return_keypoint=self.use_keypoints,
                return_obb=self.use_obb,
                batch_idx=True,
                mask_ratio=hyp.mask_ratio,
                mask_overlap=hyp.overlap_mask,
                bgr=0.0,
            )
        )
        return transforms
