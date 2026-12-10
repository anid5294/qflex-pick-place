"""Collider bounds must enclose transformed vertices in the actor frame."""
import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harvest_rl"))
from harvest_rl.mounted_native_telemetry import _batched_collider_extrema


class ColliderBoundsTests(unittest.TestCase):
    def test_bounds_use_actual_vertices_and_openusd_row_vector_convention(self):
        triangle = [(0., 0., 0.), (1., 0., 0.), (0., 1., 0.)]
        transform = np.array([[2., 1., 0., 0.],
                              [-1., 1., 0., 0.],
                              [0., 0., 1., 0.],
                              [3., 4., 5., 1.]])
        low, high = _batched_collider_extrema(triangle, transform, "/Triangle")
        np.testing.assert_array_equal(low, [2., 4., 5.])
        np.testing.assert_array_equal(high, [5., 5., 5.])

    def test_primitive_corner_iterators_and_invalid_points(self):
        low, high = _batched_collider_extrema(
            itertools.product((-1., 1.), repeat=3), np.eye(4), "/Box")
        np.testing.assert_array_equal(low, [-1., -1., -1.])
        np.testing.assert_array_equal(high, [1., 1., 1.])
        for invalid in ([], [[0., 1.]], [[0., 1., float("nan")]]):
            with self.subTest(vertices=invalid):
                with self.assertRaisesRegex(ValueError, "/Invalid"):
                    _batched_collider_extrema(invalid, np.eye(4), "/Invalid")
