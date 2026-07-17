#!/usr/bin/env python3
"""Export a trained MonoFusion checkpoint as one time-aware fused PLY."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "third_party" / "MonoFusion"
sys.path.insert(0, str(BACKEND))

from flow3d.scene_model import SceneModel  # noqa: E402


VERTEX_DTYPE = np.dtype(
    [
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ("opacity", "<f4"), ("time", "<i4"), ("dynamic", "u1"),
    ]
)


def _vertices(
    xyz: np.ndarray,
    rgb: np.ndarray,
    opacity: np.ndarray,
    time: int,
    dynamic: bool,
) -> np.ndarray:
    result = np.empty(len(xyz), dtype=VERTEX_DTYPE)
    result["x"], result["y"], result["z"] = xyz.T
    rgb8 = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
    result["red"], result["green"], result["blue"] = rgb8.T
    result["opacity"] = opacity.astype(np.float32)
    result["time"] = time
    result["dynamic"] = int(dynamic)
    return result


def _write_binary_ply(path: Path, vertices: np.ndarray) -> None:
    header = "\n".join(
        [
            "ply", "format binary_little_endian 1.0",
            "comment MonoFusion 4-Exo + moving-Ego temporal fusion",
            f"element vertex {len(vertices)}",
            "property float x", "property float y", "property float z",
            "property uchar red", "property uchar green", "property uchar blue",
            "property float opacity", "property int time", "property uchar dynamic",
            "end_header\n",
        ]
    ).encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(header)
        vertices.tofile(stream)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time-stride", type=int, default=1)
    parser.add_argument("--opacity-threshold", type=float, default=0.05)
    parser.add_argument("--max-points", type=int, default=3_000_000)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.time_stride < 1 or args.max_points < 1:
        raise ValueError("time-stride and max-points must be positive")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = SceneModel.init_from_state_dict(checkpoint["model"]).to(args.device).eval()
    rng = np.random.default_rng(42)

    chunks: list[np.ndarray] = []
    bg_count = 0
    if model.bg is not None:
        bg_xyz = model.bg.params["means"].detach().cpu().numpy()
        bg_rgb = model.bg.get_colors().detach().cpu().numpy()
        bg_opacity = model.bg.get_opacities().detach().cpu().numpy()
        valid = np.isfinite(bg_xyz).all(axis=1) & (bg_opacity >= args.opacity_threshold)
        bg_xyz, bg_rgb, bg_opacity = bg_xyz[valid], bg_rgb[valid], bg_opacity[valid]
        if len(bg_xyz) > args.max_points // 3:
            keep = rng.choice(len(bg_xyz), args.max_points // 3, replace=False)
            bg_xyz, bg_rgb, bg_opacity = bg_xyz[keep], bg_rgb[keep], bg_opacity[keep]
        chunks.append(_vertices(bg_xyz, bg_rgb, bg_opacity, -1, False))
        bg_count = len(bg_xyz)

    times = list(range(0, model.num_frames, args.time_stride))
    per_time = max(1, (args.max_points - bg_count) // max(len(times), 1))
    fg_rgb_all = model.fg.get_colors().detach().cpu().numpy()
    fg_opacity_all = model.fg.get_opacities().detach().cpu().numpy()
    for time in times:
        with torch.inference_mode():
            xyz, _ = model.compute_poses_fg(
                torch.tensor([time], device=args.device, dtype=torch.long)
            )
        xyz = xyz[:, 0].detach().cpu().numpy()
        valid = np.isfinite(xyz).all(axis=1) & (fg_opacity_all >= args.opacity_threshold)
        indices = np.flatnonzero(valid)
        if len(indices) > per_time:
            indices = rng.choice(indices, per_time, replace=False)
        chunks.append(
            _vertices(
                xyz[indices], fg_rgb_all[indices], fg_opacity_all[indices], time, True
            )
        )

    vertices = np.concatenate(chunks) if chunks else np.empty(0, dtype=VERTEX_DTYPE)
    _write_binary_ply(args.output.resolve(), vertices)
    print(
        f"Wrote {len(vertices):,} vertices ({bg_count:,} static, "
        f"{len(vertices) - bg_count:,} dynamic samples) to {args.output.resolve()}"
    )


if __name__ == "__main__":
    main()
