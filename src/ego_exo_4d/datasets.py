from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import torch

DEFAULT_CAMERAS = ("cam01", "cam02", "cam03", "cam04", "aria01_214-1")


@dataclass
class ViewRecord:
    """Synchronized calibration and video metadata for one camera."""

    view_id: str
    view_type: Literal["ego", "exo"]
    timestamps: torch.Tensor
    intrinsics: torch.Tensor
    camera_to_world: torch.Tensor
    video_path: Path
    frame_indices: torch.Tensor
    synchronization: dict | None = None
    camera_model: str = "pinhole"
    distortion: torch.Tensor | None = None
    metadata: dict = field(default_factory=dict)


def quaternion_xyzw_to_matrix(quaternion: Sequence[float]) -> np.ndarray:
    """Convert an (x, y, z, w) unit quaternion to a 3x3 rotation matrix."""
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,):
        raise ValueError(f"expected quaternion shape (4,), got {q.shape}")
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        raise ValueError("zero quaternion")
    x, y, z, w = q / norm
    return np.asarray([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _pose(translation: Sequence[float], quaternion_xyzw: Sequence[float]) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = quaternion_xyzw_to_matrix(quaternion_xyzw)
    matrix[:3, 3] = np.asarray(translation, dtype=np.float64)
    return matrix


def _aria_quaternion(value: Sequence) -> list[float]:
    """Project Aria JSON stores UnitQuaternion as [w, [x, y, z]]."""
    if len(value) != 2 or len(value[1]) != 3:
        raise ValueError(f"unexpected Aria UnitQuaternion: {value}")
    return [float(value[1][0]), float(value[1][1]), float(value[1][2]), float(value[0])]


def _normalised_lerp_quaternion(left: np.ndarray, right: np.ndarray, alpha: float) -> np.ndarray:
    if float(np.dot(left, right)) < 0:
        right = -right
    value = (1.0 - alpha) * left + alpha * right
    return value / np.linalg.norm(value)


class EgoExo4DAdapter:
    """Read one downloaded Ego-Exo4D take as synchronized view records.

    The first practical implementation consumes ``frame_aligned_videos``. Those
    files already share a 30 Hz frame index, so their timestamps can be used
    without decoding the raw VRS streams. Metric exo poses come from
    ``gopro_calibs.csv``; the Aria RGB pose is obtained by composing the closed
    loop device trajectory with ``T_Device_Camera`` from online calibration.
    """

    def __init__(
        self,
        root: str | Path,
        take_name: str,
        *,
        capture_name: str | None = None,
        cameras: Sequence[str] = DEFAULT_CAMERAS,
        frames: Sequence[int] | None = None,
        frame_stride: int = 30,
        video_variant: str = "downscaled/448",
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.take_name = take_name
        self.take_dir = self.root / "takes" / take_name
        self.capture_name = capture_name or take_name.rsplit("_", 1)[0]
        self.capture_dir = self.root / "captures" / self.capture_name
        self.cameras = tuple(cameras)
        self.requested_frames = None if frames is None else tuple(sorted(set(int(v) for v in frames)))
        if frame_stride < 1:
            raise ValueError("frame_stride must be positive")
        self.frame_stride = int(frame_stride)
        self.video_root = self.take_dir / "frame_aligned_videos" / video_variant
        self._views: list[ViewRecord] | None = None

    def _validate_layout(self) -> None:
        required = [
            self.take_dir,
            self.capture_dir,
            self.take_dir / "trajectory/gopro_calibs.csv",
            self.take_dir / "trajectory/closed_loop_trajectory.csv",
            self.take_dir / "trajectory/online_calibration.jsonl",
            self.capture_dir / "timesync.csv",
        ]
        required.extend(self.video_root / f"{camera}.mp4" for camera in self.cameras)
        missing = [path for path in required if not path.exists()]
        if missing:
            listing = "\n".join(f"  - {path}" for path in missing)
            raise FileNotFoundError(f"Ego-Exo4D take is incomplete:\n{listing}")

    @staticmethod
    def _video_info(path: Path) -> tuple[int, float, tuple[int, int]]:
        import cv2

        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise RuntimeError(f"cannot open video: {path}")
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        capture.release()
        if count < 1 or fps <= 0 or width < 1 or height < 1:
            raise RuntimeError(f"invalid video metadata: {path}")
        return count, fps, (width, height)

    def _select_frames(self, infos: dict[str, tuple[int, float, tuple[int, int]]]) -> list[int]:
        common_count = min(value[0] for value in infos.values())
        if self.requested_frames is None:
            frames = list(range(0, common_count, self.frame_stride))
        else:
            frames = list(self.requested_frames)
        invalid = [frame for frame in frames if frame < 0 or frame >= common_count]
        if invalid:
            raise ValueError(f"frames outside common video range [0, {common_count - 1}]: {invalid}")
        if not frames:
            raise ValueError("no frames selected")
        return frames

    def _load_exo_calibrations(self) -> dict[str, dict]:
        result: dict[str, dict] = {}
        path = self.take_dir / "trajectory/gopro_calibs.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                camera = row["cam_uid"]
                intrinsics = [float(row[f"intrinsics_{index}"]) for index in range(8)]
                result[camera] = {
                    "camera_to_world": _pose(
                        [float(row[f"{axis}_world_cam"]) for axis in ("tx", "ty", "tz")],
                        [float(row[f"q{axis}_world_cam"]) for axis in ("x", "y", "z", "w")],
                    ),
                    "source_size": (int(row["image_width"]), int(row["image_height"])),
                    "camera_model": row["intrinsics_type"],
                    "intrinsics": intrinsics[:4],
                    "distortion": intrinsics[4:],
                    "quality": float(row["quality"]),
                }
        return result

    def _load_aria_rgb_calibration(self) -> dict:
        path = self.take_dir / "trajectory/online_calibration.jsonl"
        with path.open(encoding="utf-8") as handle:
            first = json.loads(next(handle))
        rgb = next(
            camera for camera in first["CameraCalibrations"]
            if camera.get("Label") == "camera-rgb"
        )
        transform = rgb["T_Device_Camera"]
        params = [float(value) for value in rgb["Projection"]["Params"]]
        return {
            "device_from_camera": _pose(transform["Translation"], _aria_quaternion(transform["UnitQuaternion"])),
            "camera_model": rgb["Projection"]["Name"],
            "intrinsics": [params[0], params[0], params[1], params[2]],
            "distortion": params[3:],
            # Aria RGB calibration is expressed for the native square RGB sensor.
            "source_size": (2880, 2880),
        }

    def _load_aria_device_trajectory(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        timestamps, translations, quaternions = [], [], []
        path = self.take_dir / "trajectory/closed_loop_trajectory.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                timestamps.append(float(row["tracking_timestamp_us"]) * 1e-6)
                translations.append([float(row[f"t{axis}_world_device"]) for axis in ("x", "y", "z")])
                quaternions.append([float(row[f"q{axis}_world_device"]) for axis in ("x", "y", "z", "w")])
        if len(timestamps) < 2:
            raise RuntimeError(f"not enough Aria poses in {path}")
        return np.asarray(timestamps), np.asarray(translations), np.asarray(quaternions)

    def _take_uid(self) -> str | None:
        metadata = self.take_dir / "relations_gt/metadata.json"
        if not metadata.exists():
            return None
        return json.loads(metadata.read_text(encoding="utf-8")).get("take_uid")

    def _load_ego_pose_cameras(self) -> tuple[dict | None, Path | None]:
        take_uid = self._take_uid()
        if not take_uid:
            return None, None
        path = self.root / "annotations/ego_pose/val/camera_pose" / f"{take_uid}.json"
        if not path.exists():
            return None, None
        return json.loads(path.read_text(encoding="utf-8")), path

    @staticmethod
    def _camera_to_world_from_annotation(extrinsics: Sequence[Sequence[float]]) -> np.ndarray:
        world_to_camera = np.eye(4, dtype=np.float64)
        value = np.asarray(extrinsics, dtype=np.float64)
        if value.shape != (3, 4):
            raise ValueError(f"expected 3x4 camera extrinsics, got {value.shape}")
        world_to_camera[:3] = value
        return np.linalg.inv(world_to_camera)

    @staticmethod
    def _scaled_intrinsics(values: Sequence[float], source_size: tuple[int, int],
                           target_size: tuple[int, int]) -> np.ndarray:
        fx, fy, cx, cy = values
        sx, sy = target_size[0] / source_size[0], target_size[1] / source_size[1]
        return np.asarray([[fx * sx, 0.0, cx * sx], [0.0, fy * sy, cy * sy], [0.0, 0.0, 1.0]],
                          dtype=np.float32)

    @staticmethod
    def _interpolate_aria_poses(
        relative_timestamps: np.ndarray,
        trajectory_timestamps: np.ndarray,
        translations: np.ndarray,
        quaternions: np.ndarray,
        device_from_camera: np.ndarray,
    ) -> np.ndarray:
        query = trajectory_timestamps[0] + relative_timestamps
        output = []
        for timestamp in query:
            right = int(np.searchsorted(trajectory_timestamps, timestamp, side="right"))
            right = min(max(right, 1), len(trajectory_timestamps) - 1)
            left = right - 1
            duration = trajectory_timestamps[right] - trajectory_timestamps[left]
            alpha = 0.0 if duration <= 0 else float((timestamp - trajectory_timestamps[left]) / duration)
            alpha = min(max(alpha, 0.0), 1.0)
            translation = (1.0 - alpha) * translations[left] + alpha * translations[right]
            quaternion = _normalised_lerp_quaternion(quaternions[left], quaternions[right], alpha)
            world_from_device = _pose(translation, quaternion)
            output.append(world_from_device @ device_from_camera)
        return np.asarray(output, dtype=np.float32)

    def views(self) -> list[ViewRecord]:
        if self._views is not None:
            return self._views
        self._validate_layout()
        infos = {camera: self._video_info(self.video_root / f"{camera}.mp4") for camera in self.cameras}
        frames = self._select_frames(infos)
        fps_values = [infos[camera][1] for camera in self.cameras]
        if max(fps_values) - min(fps_values) > 1e-4:
            raise RuntimeError(f"frame-aligned videos have inconsistent FPS: {dict(zip(self.cameras, fps_values))}")
        fps = fps_values[0]
        relative_timestamps = np.asarray(frames, dtype=np.float64) / fps
        exo = self._load_exo_calibrations()
        aria_calibration = self._load_aria_rgb_calibration()
        trajectory = self._load_aria_device_trajectory()
        aria_poses = self._interpolate_aria_poses(
            relative_timestamps, *trajectory, aria_calibration["device_from_camera"])
        pose_cameras, pose_camera_path = self._load_ego_pose_cameras()

        records: list[ViewRecord] = []
        for camera in self.cameras:
            count, camera_fps, image_size = infos[camera]
            annotation_key = camera if camera.startswith("cam") else "aria01"
            annotated = None if pose_cameras is None else pose_cameras.get(annotation_key)
            if annotated is not None:
                source_size = (3840, 2160) if camera.startswith("cam") else (512, 512)
                intrinsics = self._scaled_intrinsics(
                    [annotated["camera_intrinsics"][0][0], annotated["camera_intrinsics"][1][1],
                     annotated["camera_intrinsics"][0][2], annotated["camera_intrinsics"][1][2]],
                    source_size, image_size)
                if camera.startswith("cam"):
                    pose = self._camera_to_world_from_annotation(annotated["camera_extrinsics"])
                    camera_to_world = np.repeat(pose[None], len(frames), axis=0)
                    view_type: Literal["ego", "exo"] = "exo"
                else:
                    available = {int(key): value for key, value in annotated["camera_extrinsics"].items()}
                    keys = np.asarray(sorted(available))
                    selected = [int(keys[np.argmin(np.abs(keys - frame))]) for frame in frames]
                    camera_to_world = np.stack([
                        self._camera_to_world_from_annotation(available[frame]) for frame in selected
                    ])
                    view_type = "ego"
                calibration = {
                    "camera_model": "PINHOLE_EGO_POSE",
                    "distortion": annotated.get("distortion_coeffs", []),
                }
                calibration_source = pose_camera_path
            elif camera.startswith("cam"):
                if camera not in exo:
                    raise KeyError(f"missing calibration for {camera}")
                calibration = exo[camera]
                intrinsics = self._scaled_intrinsics(
                    calibration["intrinsics"], calibration["source_size"], image_size)
                camera_to_world = np.repeat(calibration["camera_to_world"][None], len(frames), axis=0)
                view_type = "exo"
                calibration_source = self.take_dir / "trajectory/gopro_calibs.csv"
            else:
                calibration = aria_calibration
                intrinsics = self._scaled_intrinsics(
                    calibration["intrinsics"], calibration["source_size"], image_size)
                camera_to_world = aria_poses
                view_type = "ego"
                calibration_source = self.take_dir / "trajectory/online_calibration.jsonl"
            records.append(ViewRecord(
                view_id=camera,
                view_type=view_type,
                timestamps=torch.from_numpy(relative_timestamps.copy()).to(torch.float32),
                intrinsics=torch.from_numpy(intrinsics).to(torch.float32),
                camera_to_world=torch.from_numpy(camera_to_world).to(torch.float32),
                synchronization={
                    "mode": "frame_aligned_video",
                    "fps": camera_fps,
                    "capture_timesync": str(self.capture_dir / "timesync.csv"),
                },
                video_path=self.video_root / f"{camera}.mp4",
                frame_indices=torch.tensor(frames, dtype=torch.int64),
                camera_model=calibration["camera_model"],
                distortion=torch.tensor(calibration["distortion"], dtype=torch.float32),
                metadata={
                    "image_size": list(image_size),
                    "video_frame_count": count,
                    "calibration_source": str(calibration_source),
                },
            ))
        self._views = records
        return records
