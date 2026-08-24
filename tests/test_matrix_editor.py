from __future__ import annotations

import unittest

import numpy as np

from matrix_editor import (flip_matrix_horizontal, flip_matrix_vertical,
                           rank_matrix, rotate_matrix, shuffle_matrix)


class MatrixTransformTests(unittest.TestCase):
    def test_rank_matrix_uses_stable_complete_ranks(self):
        values = np.array([[10, 5], [5, 20]])
        ranked = rank_matrix(values)
        np.testing.assert_array_equal(ranked, [[2, 0], [1, 3]])

    def test_shuffle_is_a_complete_permutation(self):
        values = np.zeros((3, 4))
        shuffled = shuffle_matrix(values, np.random.default_rng(123))
        np.testing.assert_array_equal(
            np.sort(shuffled.ravel()), np.arange(12))
        self.assertEqual(shuffled.shape, values.shape)

    def test_rotate_clockwise_swaps_dimensions(self):
        values = np.array([[0, 1, 2], [3, 4, 5]])
        np.testing.assert_array_equal(
            rotate_matrix(values), [[3, 0], [4, 1], [5, 2]])

    def test_horizontal_and_vertical_flip(self):
        values = np.array([[0, 1, 2], [3, 4, 5]])
        np.testing.assert_array_equal(
            flip_matrix_horizontal(values), [[2, 1, 0], [5, 4, 3]])
        np.testing.assert_array_equal(
            flip_matrix_vertical(values), [[3, 4, 5], [0, 1, 2]])


if __name__ == "__main__":
    unittest.main()
