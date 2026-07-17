#!/usr/bin/env python3
"""Convert EgoMono4D cam00 output into MonoFusion depth/confidence priors."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ego_exo_4d.egomono_prior import export_egomono_priors  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--frame-step", type=int, default=5)
    parser.add_argument("--resize-height", type=int, default=300)
    parser.add_argument("--resize-width", type=int, default=400)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    exported = export_egomono_priors(
        result_path=args.result,
        image_dir=args.image_dir,
        output_root=args.output_root,
        frame_step=args.frame_step,
        resize_shape=(args.resize_height, args.resize_width),
        overwrite=args.overwrite,
    )
    print(json.dumps({
        "camera": exported.camera,
        "frame_count": exported.frame_count,
        "depth_dir": str(exported.depth_dir),
        "confidence_dir": str(exported.confidence_dir),
        "metadata": str(exported.metadata_path),
    }, indent=2))


if __name__ == "__main__":
    main()
