#!/usr/bin/env python3
"""Run the implemented 4-Exo + moving-Ego MonoFusion pipeline."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "third_party" / "MonoFusion"
PREPROC = BACKEND / "preproc"
EGOMONO_BACKEND = ROOT / "third_party" / "EgoMono4D"
DEFAULT_PYTHON = Path("/mnt/sdb/hsy/miniconda3/envs/monofusion/bin/python")
DEFAULT_EGOMONO_PYTHON = Path("/mnt/sdb/hsy/miniconda3/envs/egomono4d/bin/python")


def _run(command: list[str], *, cwd: Path, env: dict[str, str]) -> None:
    print("\n+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def _preproc_base(
    python: Path,
    image_dirs: list[Path],
    gpus: list[int],
) -> list[str]:
    return [
        str(python), "process_custom.py", "--img-dirs",
        *map(str, image_dirs), "--gpus", *map(str, gpus),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=(
            "prepare", "masks", "appearance", "geometry", "ego", "align",
            "priors", "train", "export", "all",
        ),
        default="all",
    )
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--take", default="unc_basketball_03-16-23_01_31")
    parser.add_argument("--capture", default="unc_basketball_03-16-23_01")
    parser.add_argument(
        "--frames", type=int, default=0,
        help="Source frame count; 0 uses the complete synchronized video",
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--source-stride", type=int, default=1)
    parser.add_argument("--train-frame-stride", type=int, default=5)
    parser.add_argument("--gpus", type=int, nargs="+", default=[3])
    parser.add_argument("--train-gpu", type=int, default=3)
    parser.add_argument("--egomono-python", type=Path, default=DEFAULT_EGOMONO_PYTHON)
    parser.add_argument("--egomono-root", type=Path, default=EGOMONO_BACKEND)
    parser.add_argument(
        "--egomono-model", type=Path,
        default=EGOMONO_BACKEND / "cache" / "models" / "ptr_all_350k",
    )
    parser.add_argument(
        "--egomono-cache", type=Path,
        default=EGOMONO_BACKEND / "cache" / "data_custom",
    )
    parser.add_argument("--egomono-gpu", type=int, default=3)
    parser.add_argument("--ego-confidence-threshold", type=float, default=0.2)
    parser.add_argument("--skip-egomono", action="store_true")
    parser.add_argument("--overwrite-ego", action="store_true")
    parser.add_argument("--exp", default="egoexo5_full")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--init-iters", type=int, default=400)
    parser.add_argument("--dust3r-iters", type=int, default=300)
    parser.add_argument("--overwrite-images", action="store_true")
    args = parser.parse_args()

    if not args.python.exists():
        raise FileNotFoundError(f"MonoFusion Python environment not found: {args.python}")
    scene_token = "basketball" if "basketball" in args.take else args.take.split("_")[0]
    image_dirs = [
        BACKEND / "data" / "images" / f"{scene_token}_undist_cam{slot:02d}"
        for slot in range(5)
    ]
    seq_name = f"_{args.take}"
    work_dir = BACKEND / f"results{seq_name}" / args.exp
    checkpoint = work_dir / "checkpoints" / "last.ckpt"
    output = ROOT / "outputs" / args.exp / "temporal_fused.ply"
    env = os.environ.copy()
    env.update(
        {
            "MONOFUSION_DATA_ROOT": str((BACKEND / "data").resolve()),
            "MONOFUSION_RAW_ROOT": str((BACKEND / "_raw_data").resolve()),
            "WANDB_MODE": "disabled",
            "PYTHONUNBUFFERED": "1",
        }
    )

    stages = {args.stage}
    if args.stage in {"priors", "all"}:
        stages.update({"appearance", "geometry", "ego", "align"})
    if args.stage == "all":
        stages.update({"prepare", "masks", "train", "export"})
    if "prepare" in stages:
        command = [
            str(args.python), str(ROOT / "scripts" / "prepare_monofusion_egoexo.py"),
            "--take", args.take, "--capture", args.capture,
            "--frames", str(args.frames), "--start", str(args.start),
            "--source-stride", str(args.source_stride), "--backend", str(BACKEND),
        ]
        if args.overwrite_images:
            command.append("--overwrite")
        _run(command, cwd=ROOT, env=env)

    frame_count = args.frames
    if frame_count == 0:
        manifest_path = (
            BACKEND / "_raw_data" / args.take / "ego_exo_monofusion_manifest.json"
        )
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Prepared manifest not found: {manifest_path}; run --stage prepare first"
            )
        frame_count = len(json.loads(manifest_path.read_text())["frame_ids"])

    common_off = [
        "--no-run-metric-depth", "--no-run-mono-depth", "--no-run-moge",
    ]
    if "masks" in stages:
        # SAM2 propagation is intentionally serialized.  Running several large
        # video predictors concurrently has caused driver-level failures on the
        # local RTX 5090 host, while one predictor only takes seconds per view.
        command = _preproc_base(args.python, image_dirs, [args.gpus[0]]) + [
            *common_off, "--no-run-tracks", "--no-run-dust3r", "--no-run-features",
            "--no-run-raw-moge-depth", "--no-run-aligned-moge-depth",
            "--automask-prompt", "person. basketball.",
        ]
        _run(command, cwd=PREPROC, env=env)

    if "appearance" in stages:
        stride = str(args.train_frame_stride)
        appearance = _preproc_base(args.python, image_dirs, args.gpus) + [
            *common_off, "--no-run-automask", "--no-run-dust3r",
            "--no-run-raw-moge-depth", "--no-run-aligned-moge-depth",
            "--track-frame-stride", stride,
            "--feature-frame-step", stride, "--feature-max-frames", str(frame_count),
            "--feature-crop-layers", "0", "--feature-num-crops-l0", "1",
            "--feature-samples", "2048", "--no-feature-save-viz",
        ]
        _run(appearance, cwd=PREPROC, env=env)

    if "geometry" in stages:
        stride = str(args.train_frame_stride)
        geometry = _preproc_base(args.python, image_dirs, args.gpus) + [
            *common_off, "--no-run-automask", "--no-run-tracks", "--no-run-features",
            "--dust3r-seq-names", *([args.take] * 5),
            "--dust3r-raw-root", str(BACKEND / "_raw_data"),
            "--dust3r-frame-step", stride, "--dust3r-frame-count", str(frame_count),
            "--dust3r-optimizer-iters", str(args.dust3r_iters),
            "--moge-frame-step", stride, "--moge-max-frames", str(frame_count),
            "--raw-moge-frame-step", stride, "--raw-moge-max-frames", str(frame_count),
            "--no-run-aligned-moge-depth",
        ]
        _run(geometry, cwd=PREPROC, env=env)

    ego_prior_root = BACKEND / "data" / "egomono_priors"
    ego_result_prefix = (
        ROOT / "outputs" / "egomono4d" / f"{image_dirs[0].name}_{frame_count}f"
    )
    ego_result = ego_result_prefix.with_suffix(".pkl")
    if "ego" in stages and not args.skip_egomono:
        if not args.egomono_python.exists():
            raise FileNotFoundError(
                f"EgoMono4D Python environment not found: {args.egomono_python}"
            )
        if not args.egomono_root.exists():
            raise FileNotFoundError(f"EgoMono4D checkout not found: {args.egomono_root}")
        if not args.egomono_model.exists():
            raise FileNotFoundError(
                f"EgoMono4D model not found: {args.egomono_model}; "
                "download ptr_all_350k before running --stage ego"
            )
        if args.overwrite_ego or not ego_result.exists():
            ego_env = env.copy()
            ego_env.update({
                "CUDA_VISIBLE_DEVICES": str(args.egomono_gpu),
                "INFER_MODE": "True",
            })
            command = [
                str(args.egomono_python), "-m", "egomono4d.inference_demo",
                "--model_dir", str(args.egomono_model),
                "--frames_dir", str(image_dirs[0]),
                "--cache_dir", str(args.egomono_cache),
                "--output", str(ego_result_prefix),
                "--max_frames", str(frame_count),
                "--prior_only", "--skip_visualization",
            ]
            if args.overwrite_ego:
                command.append("--overwrite_cache")
            _run(command, cwd=args.egomono_root, env=ego_env)
        else:
            print(f"Reusing EgoMono4D result: {ego_result}")

        export_command = [
            str(args.python), str(ROOT / "scripts" / "export_egomono_priors.py"),
            "--result", str(ego_result), "--image-dir", str(image_dirs[0]),
            "--output-root", str(ego_prior_root),
            "--frame-step", str(args.train_frame_stride),
        ]
        if args.overwrite_ego:
            export_command.append("--overwrite")
        _run(export_command, cwd=ROOT, env=env)

    if "align" in stages:
        align_command = [
            str(args.python), "compute_aligned_moge_depth.py",
            "--seq-name", args.take,
            "--raw-moge-root", str(BACKEND / "data" / "raw_moge_depth"),
            "--dust3r-root", str(BACKEND / "data" / "dust3r"),
            "--mask-root", str(BACKEND / "data" / "sam_v2_dyn_mask"),
            "--image-root", str(BACKEND / "data" / "images"),
            "--output-root", str(BACKEND / "data" / "aligned_moge_depth"),
            "--raw-root", str(BACKEND / "_raw_data"),
            "--ego-confidence-threshold", str(args.ego_confidence_threshold),
            "--store-pointcloud", "False", "--overwrite",
        ]
        if not args.skip_egomono:
            if not (ego_prior_root / image_dirs[0].name / "depth").exists():
                raise FileNotFoundError(
                    f"EgoMono4D priors not found under {ego_prior_root}; run --stage ego first"
                )
            align_command.extend(["--ego-prior-root", str(ego_prior_root)])
        _run(align_command, cwd=PREPROC, env=env)

    if "train" in stages:
        train_env = env.copy()
        train_env["CUDA_VISIBLE_DEVICES"] = str(args.train_gpu)
        command = [
            str(args.python), "dance_glb.py", "--seq_name", seq_name,
            "--exp", args.exp, "--depth_type", "aligned_moge_depth",
            "--camera_slots", "1", "2", "3", "4", "0",
            "--frame_stride", str(args.train_frame_stride),
            "--num_epochs", str(args.epochs), "--init_iters", str(args.init_iters),
            "--batch_size", "2", "--num_workers", "2",
        ]
        _run(command, cwd=BACKEND, env=train_env)

    if "export" in stages:
        _run(
            [
                str(args.python), str(ROOT / "scripts" / "export_monofusion_ply.py"),
                "--checkpoint", str(checkpoint), "--output", str(output),
            ],
            cwd=ROOT,
            env=env,
        )
        print(f"\nFinal fused PLY: {output.resolve()}")


if __name__ == "__main__":
    main()
