from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class EgoMonoPriorExport:
    camera: str
    frame_count: int
    output_dir: Path
    depth_dir: Path
    confidence_dir: Path
    metadata_path: Path


def restore_center_crop(
    array: np.ndarray,
    *,
    source_shape: tuple[int, int],
    resize_shape: tuple[int, int],
    interpolation: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Undo EgoMono4D's resize-to-cover and center-crop preprocessing.

    Values outside the model's horizontal/vertical field of view are zero.  The
    second return value is a boolean coverage mask in source-image coordinates.
    """
    if array.ndim != 2:
        raise ValueError(f"expected a 2D array, got {array.shape}")
    source_h, source_w = source_shape
    resize_h, resize_w = resize_shape
    if min(source_h, source_w, resize_h, resize_w) < 1:
        raise ValueError("source_shape and resize_shape must be positive")

    scale = max(resize_h / source_h, resize_w / source_w)
    scaled_h = round(source_h * scale)
    scaled_w = round(source_w * scale)
    crop_h, crop_w = array.shape
    if crop_h > scaled_h or crop_w > scaled_w:
        raise ValueError(
            f"model crop {array.shape} does not fit scaled canvas {(scaled_h, scaled_w)}"
        )

    top = (scaled_h - crop_h) // 2
    left = (scaled_w - crop_w) // 2
    canvas = np.zeros((scaled_h, scaled_w), dtype=np.float32)
    coverage = np.zeros((scaled_h, scaled_w), dtype=np.uint8)
    canvas[top:top + crop_h, left:left + crop_w] = array.astype(np.float32)
    coverage[top:top + crop_h, left:left + crop_w] = 1

    restored = cv2.resize(canvas, (source_w, source_h), interpolation=interpolation)
    restored_coverage = cv2.resize(
        coverage, (source_w, source_h), interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    restored[~restored_coverage] = 0.0
    return restored.astype(np.float32), restored_coverage


def _as_frame_maps(value: np.ndarray, name: str) -> np.ndarray:
    result = np.asarray(value)
    while result.ndim > 3 and result.shape[0] == 1:
        result = result[0]
    if result.ndim == 4 and result.shape[1] == 1:
        result = result[:, 0]
    if result.ndim != 3:
        raise ValueError(f"{name} must have shape (frames, height, width), got {result.shape}")
    return result.astype(np.float32)


def _frame_confidences(weights: np.ndarray, frame_count: int) -> np.ndarray:
    weights = _as_frame_maps(weights, "weights")
    if len(weights) == frame_count:
        result = weights
    elif len(weights) == frame_count - 1:
        result = np.concatenate([weights[:1], weights], axis=0)
    else:
        raise ValueError(
            f"weights contain {len(weights)} frames, expected {frame_count - 1} or {frame_count}"
        )
    return np.clip(np.nan_to_num(result), 0.0, 1.0)


def export_egomono_priors(
    *,
    result_path: str | Path,
    image_dir: str | Path,
    output_root: str | Path,
    frame_step: int = 1,
    resize_shape: tuple[int, int] = (300, 400),
    overwrite: bool = False,
) -> EgoMonoPriorExport:
    """Convert EgoMono4D inference output into MonoFusion per-frame priors."""
    if frame_step < 1:
        raise ValueError("frame_step must be positive")
    result_path = Path(result_path).expanduser().resolve()
    image_dir = Path(image_dir).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()
    if not result_path.exists():
        raise FileNotFoundError(f"EgoMono4D result not found: {result_path}")

    image_paths = sorted(
        path for path in image_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not image_paths:
        raise FileNotFoundError(f"no input images found in {image_dir}")

    with result_path.open("rb") as stream:
        result = pickle.load(stream)
    required = {"depths", "flys", "weights"}
    missing = required.difference(result)
    if missing:
        raise KeyError(f"EgoMono4D result is missing keys: {sorted(missing)}")

    depths = _as_frame_maps(result["depths"], "depths")
    flys = _as_frame_maps(result["flys"], "flys")
    if len(depths) != len(flys):
        raise ValueError("depths and flys have different frame counts")
    if len(depths) > len(image_paths):
        raise ValueError(
            f"result contains {len(depths)} frames but only {len(image_paths)} images exist"
        )
    confidences = _frame_confidences(result["weights"], len(depths))

    sample = cv2.imread(str(image_paths[0]), cv2.IMREAD_COLOR)
    if sample is None:
        raise RuntimeError(f"cannot read image: {image_paths[0]}")
    source_shape = sample.shape[:2]
    camera = image_dir.name
    output_dir = output_root / camera
    depth_dir = output_dir / "depth"
    confidence_dir = output_dir / "confidence"
    fly_dir = output_dir / "fly"
    for directory in (depth_dir, confidence_dir, fly_dir):
        directory.mkdir(parents=True, exist_ok=True)

    exported_frames: list[str] = []
    coverage_ratios: list[float] = []
    for index in range(0, len(depths), frame_step):
        frame_name = image_paths[index].stem
        depth_path = depth_dir / f"{frame_name}.npy"
        confidence_path = confidence_dir / f"{frame_name}.npy"
        fly_path = fly_dir / f"{frame_name}.npy"
        if not overwrite and all(path.exists() for path in (depth_path, confidence_path, fly_path)):
            exported_frames.append(frame_name)
            continue

        depth, coverage = restore_center_crop(
            np.nan_to_num(depths[index]),
            source_shape=source_shape,
            resize_shape=resize_shape,
            interpolation=cv2.INTER_LINEAR,
        )
        fly, _ = restore_center_crop(
            np.clip(np.nan_to_num(flys[index]), 0.0, 1.0),
            source_shape=source_shape,
            resize_shape=resize_shape,
            interpolation=cv2.INTER_NEAREST,
        )
        confidence, _ = restore_center_crop(
            confidences[index],
            source_shape=source_shape,
            resize_shape=resize_shape,
            interpolation=cv2.INTER_LINEAR,
        )
        valid = coverage & np.isfinite(depth) & (depth > 0) & (fly < 0.5)
        depth = np.where(valid, depth, 0.0).astype(np.float32)
        confidence = np.where(valid, np.clip(confidence, 0.0, 1.0), 0.0).astype(np.float32)

        np.save(depth_path, depth)
        np.save(confidence_path, confidence)
        np.save(fly_path, (fly >= 0.5).astype(np.uint8))
        exported_frames.append(frame_name)
        coverage_ratios.append(float(coverage.mean()))

    for key in ("intrinsics", "extrinsics"):
        if key in result:
            np.save(output_dir / f"predicted_{key}.npy", np.asarray(result[key]))

    metadata_path = output_dir / "metadata.json"
    metadata = {
        "source": "EgoMono4D",
        "source_result": str(result_path),
        "camera": camera,
        "input_frame_count": len(depths),
        "exported_frame_count": len(exported_frames),
        "frame_step": frame_step,
        "source_image_shape": list(source_shape),
        "model_resize_shape": list(resize_shape),
        "model_output_shape": list(depths.shape[1:]),
        "mean_coverage": float(np.mean(coverage_ratios)) if coverage_ratios else None,
        "frames": exported_frames,
        "pose_usage": "diagnostic_only_official_egoexo_pose_is_used_for_fusion",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return EgoMonoPriorExport(
        camera=camera,
        frame_count=len(exported_frames),
        output_dir=output_dir,
        depth_dir=depth_dir,
        confidence_dir=confidence_dir,
        metadata_path=metadata_path,
    )
