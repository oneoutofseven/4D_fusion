import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "MonoFusion" / "preproc"))

from compute_aligned_moge_depth import AlignMoGEConfig, run  # noqa: E402


class EgoMonoAlignmentTest(unittest.TestCase):
    def test_ego_depth_overrides_moge_and_uses_confidence(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            take = "unc_basketball_test"
            camera = "basketball_undist_cam00"
            image_root = root / "images"
            image_dir = image_root / camera
            image_dir.mkdir(parents=True)
            self.assertTrue(cv2.imwrite(
                str(image_dir / "000000.jpg"), np.full((4, 6, 3), 128, dtype=np.uint8)
            ))

            mask_dir = root / "masks" / camera
            mask_dir.mkdir(parents=True)
            np.savez(mask_dir / "dyn_mask_000000.npz", dyn_mask=np.zeros((4, 6), dtype=bool))

            dust_camera = root / "dust3r" / take / camera
            (dust_camera / "conf_bg_depth").mkdir(parents=True)
            (dust_camera / "confidence").mkdir()
            np.save(dust_camera / "conf_bg_depth" / "000000.npy", np.full((4, 6), 4.0))
            np.save(dust_camera / "confidence" / "000000.npy", np.ones((4, 6)))

            moge_depth = root / "raw_moge" / camera / "depth"
            moge_depth.mkdir(parents=True)
            np.save(moge_depth / "000000.npy", np.full((4, 6), 10.0))

            ego_dir = root / "ego" / camera
            (ego_dir / "depth").mkdir(parents=True)
            (ego_dir / "confidence").mkdir()
            np.save(ego_dir / "depth" / "000000.npy", np.full((4, 6), 2.0))
            np.save(ego_dir / "confidence" / "000000.npy", np.full((4, 6), 0.8))

            trajectory = root / "raw" / take / "trajectory"
            trajectory.mkdir(parents=True)
            metadata = {
                "hw": [[4, 6]],
                "k": [[[[1.0, 0.0, 3.0], [0.0, 1.0, 2.0], [0.0, 0.0, 1.0]]]],
                "w2c": [[np.eye(4).tolist()]],
            }
            (trajectory / "Dy_train_meta.json").write_text(json.dumps(metadata))

            output_root = root / "aligned"
            run(AlignMoGEConfig(
                seq_name=take,
                raw_moge_root=root / "raw_moge",
                dust3r_root=root / "dust3r",
                mask_root=root / "masks",
                image_root=image_root,
                output_root=output_root,
                ego_prior_root=root / "ego",
                raw_root=root / "raw",
                min_valid_pixels=1,
                ego_confidence_threshold=0.2,
                store_pointcloud=False,
            ))

            aligned = np.load(output_root / take / camera / "depth" / "000000.npy")
            np.testing.assert_allclose(aligned, 4.0, atol=3e-6)
            result_metadata = json.loads(
                (output_root / take / camera / "metadata.json").read_text()
            )
            self.assertEqual(result_metadata["depth_source"], "EgoMono4D")
            self.assertAlmostEqual(
                result_metadata["scales"]["000000"]["scale"], 2.0, places=5
            )


if __name__ == "__main__":
    unittest.main()
