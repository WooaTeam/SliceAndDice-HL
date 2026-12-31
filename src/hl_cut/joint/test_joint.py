"""Label-free event, solid and feedback tests."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from . import events
from .route import Contact, sweep
from hl_cut.platter import init_mixed
from hl_cut.policy import infer, predict
import world


class TimingTest(unittest.TestCase):
    def propose(self, withdrawal=True, mass=100.0, hand=True, up=1.0, initial=()):
        keys = np.arange(50) + 90
        z = np.minimum(70.0, 6.0 + np.abs(np.arange(50) - 20) * 6.0)
        if not withdrawal:
            z = np.minimum(z, 28.0)
        p = np.column_stack([np.zeros((50, 2)), z])
        blade = dict(par=p, grip_world=p, up=np.tile([0.0, 0.0, up], (50, 1)))
        hands = np.tile(p[:, None, None, :], (1, 2, 24, 1))
        if not hand:
            hands[:, 0] = np.nan
        with (
            patch.object(events, "detect", return_value=list(initial)),
            patch.object(events, "material", return_value=mass),
        ):
            return events.propose(None, dict(hands=hands, keys=keys), blade)[0]

    def test_new_contact_and_deduplication(self):
        single = self.propose()
        self.assertEqual(len(single), 1)
        self.assertEqual(single[0]["peak"], 110)
        self.assertEqual(self.propose(initial=[dict(k=109)]), [dict(k=109)])

    def test_evidence_required(self):
        for kw in [dict(withdrawal=False), dict(mass=0.0), dict(hand=False), dict(up=0.0)]:
            self.assertEqual(self.propose(**kw), [], kw)

    def test_reject_constrained_trajectory(self):
        for hidden, event in [(False, [3]), (True, [])]:
            with patch.object(events.np, "load") as fake:
                fake.return_value.__enter__.return_value = dict(
                    keys=np.arange(5), hidden=np.array([hidden]), event=np.asarray(event)
                )
                with self.assertRaises(ValueError):
                    events.independent("fake", dict(keys=np.arange(5)))


class GeometryTest(unittest.TestCase):
    def setUp(self):
        axis = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        self.blade = dict(
            keys=np.arange(6), R=np.tile(axis, (6, 1, 1)), par=np.tile([0.0, 0.0, 5.0], (6, 1))
        )
        self.motion = np.tile(np.eye(4), (6, 1, 1))
        self.points = np.array([[x, y, 25.0] for x in (-10, 10) for y in (-20, 20)])
        self.contact = Contact(self.blade)

    def test_cut_plane_from_three_views(self):
        cameras = np.array([[500, -390, 420], [-400, -375, 440], [0, 510, 390]])
        blade = np.column_stack([np.zeros(16), np.linspace(-45, 45, 16), np.full(16, 40)])
        rays = blade - cameras[:, None]
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        packet = dict(
            times=[-0.1],
            centers=cameras[None],
            rays=rays[None],
            usable=np.ones((1, 3), bool),
            scores=np.ones((1, 3)),
            motion=np.eye(4)[None],
            hand=np.array([[0, -90, 40]]),
            vertices=np.array([[x, y, z] for x in (-35, 35) for y in (-35, 35) for z in (0, 70)]),
        )
        plane, info = infer(packet)
        self.assertEqual(info["stereo_frames"], 1)
        self.assertFalse(info["fallback"])
        np.testing.assert_allclose(blade @ plane[:3], plane[3], atol=1e-6)
        np.testing.assert_allclose(predict(packet), plane)

    def test_finite_sweep(self):
        plane, check = sweep(self.contact.poses, self.motion, self.points)
        self.assertEqual(check["hits"], 6)
        np.testing.assert_allclose(plane, [1.0, 0.0, 0.0, 0.0])
        for shift in [[0.0, 90.0, 0.0], [50.0, 0.0, 0.0], [0.0, 0.0, -30.0]]:
            self.assertIsNone(sweep(self.contact.poses, self.motion, self.points + shift)[0])

    def test_parent_motion_and_competition(self):
        self.motion[:, 0, 3] = 16.0
        local = dict(motion=self.motion, vertices=self.points + [16.0, 0.0, 0.0])
        far = dict(motion=self.motion, vertices=self.points + [16.0, 100.0, 0.0])
        ranking = self.contact.rank(dict(k=6), [(0.5, "other", far), (0.4, "held", local)])
        self.assertEqual(ranking[0][1], "held")
        self.assertAlmostEqual(self.contact.contacts["held"][0][3], 16.0)

    def test_mixed_geometry_invariant_to_category(self):
        for radii in ([35.0, 37.0, 44.0], [18.0, 20.0, 120.0]):
            found = []
            for name in ("apple", "cucumber", "unseen"):
                value = (
                    name,
                    np.zeros(3),
                    np.asarray(radii),
                    np.array([1.0, 0.0, 0.0]),
                    900.0,
                    np.array([[-110.0, 0.0, 0.0], [110.0, 0.0, 0.0]]),
                )
                with patch.object(init_mixed, "solids", return_value=[value]):
                    model, _ = init_mixed.seed(None, None, geometry=True)[0]
                    model.pop("category")
                    found.append(model)
            self.assertEqual(found[0], found[1])
            self.assertEqual(found[1], found[2])

    def test_no_self_confirmation(self):
        world.hints.cache_clear()
        scene = dict(cuts=[dict(k=13, edge_plane=True)])
        with (
            patch.object(world, "load", return_value=scene),
            patch.object(world, "Timeline") as fake,
        ):
            fake.return_value.loadfit.return_value = SimpleNamespace(lo=10)
            hints, times = world.hints("test")
            self.assertEqual(hints, {})
            np.testing.assert_array_equal(times, [3])
        world.hints.cache_clear()

    def test_unstable_contact(self):
        normal = np.array([1.0, 0.0, 0.0])
        self.assertEqual(world.cap_confidence(self.motion, normal, np.zeros(3)), 1.0)
        self.motion[-1, 0, 3] = 60.0
        self.assertLess(world.cap_confidence(self.motion, normal, np.zeros(3)), 0.1)


if __name__ == "__main__":
    unittest.main()
