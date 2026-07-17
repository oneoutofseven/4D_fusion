#!/usr/bin/env python3
"""Prepare synchronized 4-Exo + moving-Ego inputs for the MonoFusion backend."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ego_exo_4d.monofusion_data import prepare_monofusion_egoexo  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root", type=Path,
        default=ROOT.parent / "dataset" / "Ego-Exo4D",
    )
    parser.add_argument("--take", default="unc_basketball_03-16-23_01_31")
    parser.add_argument("--capture", default="unc_basketball_03-16-23_01")
    parser.add_argument("--backend", type=Path, default=ROOT / "third_party" / "MonoFusion")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument(
        "--frames", type=int, default=0,
        help="Number of source frames; 0 selects the complete common video range",
    )
    parser.add_argument("--source-stride", type=int, default=1)
    parser.add_argument("--ego-camera", default="aria01_214-1")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    result = prepare_monofusion_egoexo(
        dataset_root=args.dataset_root,
        take_name=args.take,
        capture_name=args.capture,
        backend_root=args.backend,
        start=args.start,
        frame_count=args.frames,
        source_stride=args.source_stride,
        ego_camera=args.ego_camera,
        overwrite=args.overwrite,
    )
    print(json.dumps({
        "scene": result.scene_name,
        "image_root": str(result.image_root),
        "raw_scene_root": str(result.raw_scene_root),
        "metadata": str(result.metadata_path),
        "manifest": str(result.manifest_path),
        "sequences": result.sequence_names,
        "frame_count": len(result.frame_ids),
        "source_frame_range": [result.frame_ids[0], result.frame_ids[-1]],
    }, indent=2))


if __name__ == "__main__":
    main()
