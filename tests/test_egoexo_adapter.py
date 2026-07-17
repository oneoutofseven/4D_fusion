import unittest
from pathlib import Path

import numpy as np

from ego_exo_4d.datasets import EgoExo4DAdapter, quaternion_xyzw_to_matrix


DATASET = Path("/mnt/sdb/hsy/xcz/dataset/Ego-Exo4D")
TAKE = "unc_basketball_03-16-23_01_31"


class EgoExoAdapterTest(unittest.TestCase):
    def test_quaternion_conversion(self) -> None:
        identity = quaternion_xyzw_to_matrix([0, 0, 0, 1])
        np.testing.assert_allclose(identity, np.eye(3), atol=1e-7)
        quarter_turn = quaternion_xyzw_to_matrix([0, 0, np.sqrt(0.5), np.sqrt(0.5)])
        np.testing.assert_allclose(
            quarter_turn,
            np.asarray([[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
            atol=1e-6,
        )

    @unittest.skipUnless((DATASET / "takes" / TAKE).exists(), "downloaded Ego-Exo4D take unavailable")
    def test_downloaded_take_builds_synchronized_records(self) -> None:
        adapter = EgoExo4DAdapter(
            DATASET,
            TAKE,
            frames=[30, 150],
        )
        records = adapter.views()
        self.assertEqual([record.view_id for record in records],
                         ["cam01", "cam02", "cam03", "cam04", "aria01_214-1"])
        for record in records:
            self.assertEqual(tuple(record.camera_to_world.shape), (2, 4, 4))
            self.assertEqual(tuple(record.intrinsics.shape), (3, 3))
            self.assertEqual(record.timestamps.tolist(), [1.0, 5.0])
            self.assertTrue(np.all(np.diff(record.timestamps.numpy()) > 0))
            rotations = record.camera_to_world[:, :3, :3].numpy()
            np.testing.assert_allclose(
                rotations @ rotations.transpose(0, 2, 1),
                np.repeat(np.eye(3)[None], 2, axis=0),
                atol=2e-5,
            )
        self.assertTrue(all(record.view_type == "exo" for record in records[:4]))
        self.assertEqual(records[-1].view_type, "ego")
        self.assertFalse(np.allclose(records[-1].camera_to_world[0], records[-1].camera_to_world[1]))


if __name__ == "__main__":
    unittest.main()
