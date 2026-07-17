import pickle
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from ego_exo_4d.egomono_prior import export_egomono_priors, restore_center_crop


class EgoMonoPriorTest(unittest.TestCase):
    def test_restore_center_crop_preserves_only_observed_region(self) -> None:
        restored, coverage = restore_center_crop(
            np.ones((288, 384), dtype=np.float32),
            source_shape=(288, 512),
            resize_shape=(300, 400),
            interpolation=cv2.INTER_LINEAR,
        )
        self.assertEqual(restored.shape, (288, 512))
        self.assertEqual(coverage.shape, (288, 512))
        self.assertFalse(coverage[:, 0].any())
        self.assertFalse(coverage[:, -1].any())
        self.assertTrue(coverage[144, 256])
        self.assertAlmostEqual(float(restored[144, 256]), 1.0, places=5)

    def test_export_writes_monofusion_depth_and_confidence(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image_dir = root / "basketball_undist_cam00"
            image_dir.mkdir()
            for index in range(2):
                image = np.full((288, 512, 3), 127 + index, dtype=np.uint8)
                self.assertTrue(cv2.imwrite(str(image_dir / f"{index:06d}.jpg"), image))

            result = {
                "depths": np.full((2, 288, 384), 2.0, dtype=np.float32),
                "flys": np.zeros((2, 288, 384), dtype=np.float32),
                "weights": np.full((1, 288, 384), 0.8, dtype=np.float32),
                "intrinsics": np.repeat(np.eye(3, dtype=np.float32)[None], 2, axis=0),
                "extrinsics": np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0),
            }
            result_path = root / "result.pkl"
            with result_path.open("wb") as stream:
                pickle.dump(result, stream)

            exported = export_egomono_priors(
                result_path=result_path,
                image_dir=image_dir,
                output_root=root / "priors",
            )
            self.assertEqual(exported.frame_count, 2)
            depth = np.load(exported.depth_dir / "000000.npy")
            confidence = np.load(exported.confidence_dir / "000000.npy")
            self.assertEqual(depth.shape, (288, 512))
            self.assertEqual(confidence.shape, (288, 512))
            self.assertEqual(float(depth[144, 0]), 0.0)
            self.assertAlmostEqual(float(depth[144, 256]), 2.0, places=5)
            self.assertAlmostEqual(float(confidence[144, 256]), 0.8, places=5)


if __name__ == "__main__":
    unittest.main()
