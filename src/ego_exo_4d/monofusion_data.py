from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .datasets import EgoExo4DAdapter


@dataclass(frozen=True)
class MonoFusionPreparedData:
    scene_name: str
    image_root: Path
    raw_scene_root: Path
    metadata_path: Path
    manifest_path: Path
    sequence_names: list[str]
    frame_ids: list[int]


def _center_crop_resize(
    image: np.ndarray,
    intrinsics: np.ndarray,
    output_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Convert a source pinhole image to a shared centered 16:9 canvas."""
    source_h, source_w = image.shape[:2]
    output_w, output_h = output_size
    source_ratio = source_w / source_h
    output_ratio = output_w / output_h
    if source_ratio > output_ratio:
        crop_h = source_h
        crop_w = max(1, int(round(source_h * output_ratio)))
    else:
        crop_w = source_w
        crop_h = max(1, int(round(source_w / output_ratio)))
    x0 = (source_w - crop_w) // 2
    y0 = (source_h - crop_h) // 2
    cropped = image[y0:y0 + crop_h, x0:x0 + crop_w]
    resized = cv2.resize(cropped, (output_w, output_h), interpolation=cv2.INTER_AREA)

    sx, sy = output_w / crop_w, output_h / crop_h
    adjusted = intrinsics.astype(np.float64, copy=True)
    adjusted[0, 0] *= sx
    adjusted[1, 1] *= sy
    adjusted[0, 2] = (adjusted[0, 2] - x0) * sx
    adjusted[1, 2] = (adjusted[1, 2] - y0) * sy
    crop = {"x": x0, "y": y0, "width": crop_w, "height": crop_h}
    return resized, adjusted, crop


def _read_selected_frames(
    video_path: Path,
    frame_ids: list[int],
    intrinsics: np.ndarray,
    output_dir: Path,
    output_size: tuple[int, int],
    overwrite: bool,
) -> tuple[np.ndarray, dict[str, int]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    adjusted_intrinsics: np.ndarray | None = None
    crop: dict[str, int] | None = None
    next_frame = -1
    try:
        for output_index, source_index in enumerate(frame_ids):
            output_path = output_dir / f"{output_index:06d}.jpg"
            if source_index != next_frame:
                capture.set(cv2.CAP_PROP_POS_FRAMES, source_index)
            ok, image = capture.read()
            next_frame = source_index + 1
            if not ok:
                raise RuntimeError(f"cannot decode frame {source_index} from {video_path}")
            resized, current_intrinsics, current_crop = _center_crop_resize(
                image, intrinsics, output_size
            )
            if adjusted_intrinsics is None:
                adjusted_intrinsics, crop = current_intrinsics, current_crop
            if overwrite or not output_path.exists():
                if not cv2.imwrite(str(output_path), resized, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise RuntimeError(f"cannot write image: {output_path}")
    finally:
        capture.release()
    if adjusted_intrinsics is None or crop is None:
        raise RuntimeError(f"no frames decoded from {video_path}")
    return adjusted_intrinsics, crop


def prepare_monofusion_egoexo(
    *,
    dataset_root: str | Path,
    take_name: str,
    capture_name: str | None,
    backend_root: str | Path,
    start: int = 0,
    frame_count: int = 0,
    source_stride: int = 1,
    output_width: int = 512,
    output_height: int = 288,
    video_variant: str = "downscaled/448",
    ego_camera: str = "aria01_214-1",
    overwrite: bool = False,
) -> MonoFusionPreparedData:
    """Prepare four fixed Exo streams plus one moving Ego stream for MonoFusion.

    The upstream metadata key is named ``w2c`` for compatibility, but stores
    camera-to-world matrices because its dataset loader performs the inversion.
    """
    if frame_count < 0 or source_stride < 1:
        raise ValueError("frame_count cannot be negative and source_stride must be positive")
    cameras = ["cam01", "cam02", "cam03", "cam04", ego_camera]
    if frame_count == 0:
        video_root = (
            Path(dataset_root).expanduser().resolve() / "takes" / take_name
            / "frame_aligned_videos" / video_variant
        )
        common_count = min(
            EgoExo4DAdapter._video_info(video_root / f"{camera}.mp4")[0]
            for camera in cameras
        )
        frame_ids = list(range(start, common_count, source_stride))
    else:
        frame_ids = [start + index * source_stride for index in range(frame_count)]
    if not frame_ids:
        raise ValueError("no frames selected")
    frame_count = len(frame_ids)
    adapter = EgoExo4DAdapter(
        root=dataset_root,
        take_name=take_name,
        capture_name=capture_name,
        cameras=cameras,
        frames=frame_ids,
        frame_stride=1,
        video_variant=video_variant,
    )
    records = {record.view_id: record for record in adapter.views()}

    backend_root = Path(backend_root).expanduser().resolve()
    data_root = backend_root / "data"
    raw_scene_root = backend_root / "_raw_data" / take_name
    image_root = data_root / "images"
    scene_token = "basketball" if "basketball" in take_name else take_name.split("_")[0]
    slot_to_camera = {0: ego_camera, 1: "cam01", 2: "cam02", 3: "cam03", 4: "cam04"}
    sequence_names = [f"{scene_token}_undist_cam{slot:02d}" for slot in range(5)]

    intrinsics_by_slot: dict[int, np.ndarray] = {}
    crops: dict[str, dict[str, int]] = {}
    for slot, camera in slot_to_camera.items():
        record = records[camera]
        intrinsics = record.intrinsics.detach().cpu().numpy()
        adjusted, crop = _read_selected_frames(
            Path(record.video_path), frame_ids, intrinsics,
            image_root / sequence_names[slot], (output_width, output_height), overwrite,
        )
        intrinsics_by_slot[slot] = adjusted
        crops[camera] = crop

    k_frames, c2w_frames, file_frames, camera_ids = [], [], [], []
    for time_index in range(frame_count):
        frame_k, frame_c2w, frame_files = [], [], []
        for slot in range(5):
            camera = slot_to_camera[slot]
            record = records[camera]
            frame_k.append(intrinsics_by_slot[slot].tolist())
            frame_c2w.append(record.camera_to_world[time_index].detach().cpu().numpy().tolist())
            frame_files.append(f"images/{sequence_names[slot]}/{time_index:06d}.jpg")
        k_frames.append(frame_k)
        c2w_frames.append(frame_c2w)
        file_frames.append(frame_files)
        camera_ids.append(list(range(5)))

    trajectory_dir = raw_scene_root / "trajectory"
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = trajectory_dir / "Dy_train_meta.json"
    metadata = {
        "schema_version": 2,
        "matrix_convention": "w2c key stores camera_to_world for MonoFusion compatibility",
        "hw": [[output_height, output_width] for _ in range(5)],
        "k": k_frames,
        "w2c": c2w_frames,
        "fn": file_frames,
        "cam_id": camera_ids,
        "camera_names": [slot_to_camera[slot] for slot in range(5)],
        "camera_roles": ["ego", "exo", "exo", "exo", "exo"],
        "source_frame_ids": frame_ids,
    }
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    manifest_path = raw_scene_root / "ego_exo_monofusion_manifest.json"
    manifest = {
        "take_name": take_name,
        "capture_name": adapter.capture_name,
        "dataset_root": str(adapter.root),
        "backend_root": str(backend_root),
        "image_root": str(image_root),
        "metadata": str(metadata_path),
        "frame_ids": frame_ids,
        "output_size": [output_width, output_height],
        "camera_slots": {str(slot): camera for slot, camera in slot_to_camera.items()},
        "sequence_names": sequence_names,
        "center_crops": crops,
        "ego_pose_mode": "per_frame_camera_to_world",
        "exo_pose_mode": "fixed_camera_to_world",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return MonoFusionPreparedData(
        take_name, image_root, raw_scene_root, metadata_path,
        manifest_path, sequence_names, frame_ids,
    )
