"""Exercise the compact plane estimator against the readable implementation."""

from itertools import product
import unittest

import numpy as np

from . import reference, solver


def packet():
    cameras = np.array([[500, -390, 420], [-400, -375, 440], [0, 510, 390]])
    blade = np.column_stack([np.full(16, 3.0), np.linspace(-45, 45, 16), np.full(16, 40)])
    rays = blade - cameras[:, None]
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    # Closed box with outward winding. The last frame is at the cut and must be ignored.
    return dict(
        vertices=np.array(list(product((-34, 34), (-34, 34), (0, 70)))),
        faces=np.array([
            [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],
            [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
            [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
        ]),
        times=[-0.2, -0.1, 0.0],
        motion=np.tile(np.eye(4), (3, 1, 1)),
        hand=np.tile([8.0, -90.0, 40.0], (3, 1)),
        centers=np.tile(cameras, (3, 1, 1)),
        rays=np.tile(rays, (3, 1, 1, 1)),
        scores=np.ones((3, 3)),
        usable=np.ones((3, 3), bool),
    )


class CompactTest(unittest.TestCase):
    def compare(self, obs, **options):
        expected, info = reference.infer(obs, **options)
        actual, diag = solver.infer(obs, **options)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        for key in ("fallback", "stereo_frames"):
            self.assertEqual(diag[key], info[key])
        for key in ("aspect", "stereo_weight"):
            if info[key] is None:
                self.assertIsNone(diag[key])
            else:
                self.assertAlmostEqual(diag[key], info[key], delta=1e-12)
        if not options:
            np.testing.assert_array_equal(solver.predict(obs), actual)
        return diag

    def test_switches(self):
        for roll, fusion, portion in product((True, False), repeat=3):
            with self.subTest(roll=roll, fusion=fusion, portion=portion):
                diag = self.compare(
                    packet(), fit_roll=roll, adaptive_fusion=fusion, use_portion=portion
                )
                self.assertEqual(diag["stereo_frames"], 2)

    def test_single_view_with_missing_rays(self):
        obs = packet()
        del obs["faces"]
        obs["hand"][:] = np.nan
        obs["rays"][:, 0, 7:] = np.nan
        obs["exposure"] = np.tile([-0.1, 0.0, -0.1], (3, 1))
        diag = self.compare(obs)
        self.assertFalse(diag["fallback"])
        self.assertEqual(diag["stereo_frames"], 0)

    def test_no_pre_cut_views(self):
        obs = packet()
        obs["usable"][:2] = False
        self.assertTrue(self.compare(obs)["fallback"])
        obs["hand"][:] = np.nan
        self.assertTrue(self.compare(obs)["fallback"])
        obs["vertices"][:, 0] *= 3
        self.assertTrue(self.compare(obs)["fallback"])
