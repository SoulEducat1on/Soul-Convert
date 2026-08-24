from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from dithering import (BAYER_MATRICES, CROSS_PATTERN_5X5, MATRIX_PRESETS,
                       DitherMode, DitherSettings, PaletteRamp, PatternSet,
                       ThresholdMatrix, generate_bayer_matrix, ordered_dither,
                       ordered_quantize_indices, palette_endpoints,
                       pattern_dither, process_1bit, process_palette_dither)
from palettes import PALETTES


class BayerMatrixTests(unittest.TestCase):
    def test_classic_2x2_matrix(self):
        np.testing.assert_array_equal(
            generate_bayer_matrix(2),
            np.array([[0, 2], [3, 1]], dtype=np.int32),
        )

    def test_recursive_sizes_are_permutations(self):
        for size in (2, 4, 8):
            matrix = generate_bayer_matrix(size)
            self.assertEqual(matrix.shape, (size, size))
            np.testing.assert_array_equal(
                np.sort(matrix.ravel()), np.arange(size * size))

    def test_builtin_bayer_uses_threshold_matrix_model(self):
        for mode in (DitherMode.BAYER_2X2, DitherMode.BAYER_4X4,
                     DitherMode.BAYER_8X8):
            self.assertIsInstance(BAYER_MATRICES[mode], ThresholdMatrix)

    def test_invalid_bayer_size_is_rejected(self):
        for size in (0, 1, 3, 6):
            with self.subTest(size=size), self.assertRaises(ValueError):
                generate_bayer_matrix(size)


class OrderedDitherTests(unittest.TestCase):
    def test_black_and_white_extremes(self):
        matrix = BAYER_MATRICES[DitherMode.BAYER_4X4]
        self.assertFalse(ordered_dither(np.zeros((8, 8)), matrix).any())
        self.assertTrue(ordered_dither(np.ones((8, 8)), matrix).all())

    def test_half_gray_is_stable_regular_pattern(self):
        matrix = BAYER_MATRICES[DitherMode.BAYER_4X4]
        gray = np.full((8, 8), 0.5, dtype=np.float32)
        first = ordered_dither(gray, matrix)
        second = ordered_dither(gray, matrix)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first[:4, :4], first[4:8, 4:8])
        self.assertEqual(int(first.sum()), 32)

    def test_zero_strength_matches_simple_threshold(self):
        luminance = np.array([[0.49, 0.5, 0.75]], dtype=np.float32)
        bits = ordered_dither(
            luminance, BAYER_MATRICES[DitherMode.BAYER_2X2],
            threshold=0.5, strength=0.0)
        np.testing.assert_array_equal(bits, [[False, True, True]])

    def test_non_square_custom_matrix_is_stable(self):
        matrix = ThresholdMatrix("Wide", ((0, 3, 1), (4, 2, 5)))
        gray = np.full((4, 6), 0.5, dtype=np.float32)
        first = ordered_dither(gray, matrix)
        second = ordered_dither(gray, matrix)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first[:2, :3], first[2:4, 3:6])

    def test_matrix_presets_have_unique_names_and_visible_half_gray_patterns(self):
        names = [matrix.name for matrix in MATRIX_PRESETS]
        self.assertEqual(len(names), len(set(names)))
        gray = np.full((16, 16), 0.5, dtype=np.float32)
        for matrix in MATRIX_PRESETS:
            with self.subTest(matrix=matrix.name):
                output = ordered_dither(gray, matrix)
                self.assertTrue(output.any())
                self.assertFalse(output.all())


class PaletteEndpointTests(unittest.TestCase):
    def test_all_project_palettes_have_valid_endpoints(self):
        for name, colors in PALETTES:
            with self.subTest(palette=name):
                dark, light = palette_endpoints(colors)
                self.assertIn(dark, colors)
                self.assertIn(light, colors)
                dark_lum = 0.299 * dark[0] + 0.587 * dark[1] + 0.114 * dark[2]
                light_lum = (0.299 * light[0] + 0.587 * light[1]
                             + 0.114 * light[2])
                self.assertLessEqual(dark_lum, light_lum)

    def test_uses_perceived_luminance_not_channel_sum(self):
        dark, light = palette_endpoints([
            (255, 0, 0),
            (0, 0, 255),
            (0, 255, 0),
        ])
        self.assertEqual(dark, (0, 0, 255))
        self.assertEqual(light, (0, 255, 0))

    def test_palette_endpoints_can_colour_1bit_output(self):
        dark, light = palette_endpoints([
            (7, 16, 19), (120, 80, 40), (215, 213, 197),
        ])
        rgba = np.array([[[0, 0, 0, 255], [255, 255, 255, 255]]])
        image = Image.fromarray(rgba.astype(np.uint8), "RGBA")
        output = process_1bit(
            image, DitherSettings(dark_color=dark, light_color=light))
        np.testing.assert_array_equal(output[0, 0, :3], dark)
        np.testing.assert_array_equal(output[0, 1, :3], light)

    def test_invalid_palette_is_rejected(self):
        for colors in ([], [(0, 0)], [(0, 0, 300)]):
            with self.subTest(colors=colors), self.assertRaises(ValueError):
                palette_endpoints(colors)


class PaletteRampTests(unittest.TestCase):
    def test_two_colour_ramp_matches_existing_endpoints(self):
        for name, colors in PALETTES:
            with self.subTest(palette=name):
                ramp = PaletteRamp.from_palette(name, colors, 2)
                self.assertEqual(ramp.colors, palette_endpoints(colors))

    def test_requested_levels_are_capped_by_palette_size(self):
        colors = [(0, 0, 0), (64, 64, 64), (128, 128, 128),
                  (192, 192, 192), (255, 255, 255)]
        self.assertEqual(PaletteRamp.from_palette("Gray", colors, 4).count, 4)
        self.assertEqual(PaletteRamp.from_palette("Gray", colors, 8).count, 5)
        self.assertEqual(PaletteRamp.from_palette("Gray", colors).count, 5)

    def test_colours_are_sorted_by_perceived_luminance(self):
        ramp = PaletteRamp.from_palette(
            "RGB", [(255, 0, 0), (0, 255, 0), (0, 0, 255)])
        self.assertEqual(
            ramp.colors, ((0, 0, 255), (255, 0, 0), (0, 255, 0)))


class MultiLevelDitherTests(unittest.TestCase):
    def test_two_level_indices_are_pixel_identical_to_ordered_dither(self):
        rng = np.random.default_rng(123)
        luminance = rng.random((17, 19), dtype=np.float32)
        matrix = BAYER_MATRICES[DitherMode.BAYER_4X4]
        for threshold in (0.0, 0.25, 0.5, 0.8, 1.0):
            for strength in (0.0, 0.35, 1.0):
                with self.subTest(threshold=threshold, strength=strength):
                    expected = ordered_dither(
                        luminance, matrix, threshold, strength)
                    actual = ordered_quantize_indices(
                        luminance, matrix, 2, threshold, strength)
                    np.testing.assert_array_equal(actual, expected.astype(int))

    def test_multilevel_indices_stay_in_range(self):
        gradient = np.linspace(0, 1, 256, dtype=np.float32).reshape(16, 16)
        indices = ordered_quantize_indices(
            gradient, BAYER_MATRICES[DitherMode.BAYER_4X4], 8)
        self.assertGreaterEqual(int(indices.min()), 0)
        self.assertLess(int(indices.max()), 8)
        self.assertGreaterEqual(len(np.unique(indices)), 6)

    def test_two_colour_processing_matches_1bit_processing(self):
        rng = np.random.default_rng(8)
        rgba = rng.integers(0, 256, (13, 17, 4), dtype=np.uint8)
        image = Image.fromarray(rgba, "RGBA")
        ramp = PaletteRamp.from_palette(
            "Duo", [(7, 16, 19), (215, 213, 197)], 2)
        for mode in (DitherMode.THRESHOLD, DitherMode.BAYER_4X4,
                     DitherMode.ORDERED_CUSTOM):
            settings = DitherSettings(
                mode=mode,
                dark_color=ramp.colors[0],
                light_color=ramp.colors[1],
                threshold_matrix=(MATRIX_PRESETS[2]
                                  if mode == DitherMode.ORDERED_CUSTOM
                                  else None),
            )
            with self.subTest(mode=mode):
                expected = process_1bit(image, settings)
                actual = process_palette_dither(image, settings, ramp)
                np.testing.assert_array_equal(actual, expected)

    def test_multilevel_output_uses_only_ramp_and_preserves_alpha(self):
        rng = np.random.default_rng(9)
        rgba = rng.integers(0, 256, (19, 23, 4), dtype=np.uint8)
        image = Image.fromarray(rgba, "RGBA")
        ramp = PaletteRamp.from_palette("Sora", PALETTES[0][1], 4)
        output = process_palette_dither(
            image,
            DitherSettings(mode=DitherMode.BAYER_8X8),
            ramp,
        )
        actual = {tuple(color) for color in
                  output[..., :3].reshape(-1, 3)}
        self.assertLessEqual(actual, set(ramp.colors))
        np.testing.assert_array_equal(output[..., 3], rgba[..., 3])

    def test_pattern_mode_rejects_multilevel_output(self):
        rgba = np.zeros((4, 4, 4), dtype=np.uint8)
        ramp = PaletteRamp.from_palette("Gray", [(0, 0, 0),
                                                  (128, 128, 128),
                                                  (255, 255, 255)])
        with self.assertRaises(ValueError):
            process_palette_dither(
                Image.fromarray(rgba, "RGBA"),
                DitherSettings(mode=DitherMode.PATTERN),
                ramp,
            )


class PatternDitherTests(unittest.TestCase):
    def test_cross_levels_grow_with_expected_coverage(self):
        coverage = [int(np.asarray(level).sum())
                    for level in CROSS_PATTERN_5X5.levels]
        self.assertEqual(coverage, [0, 1, 5, 13, 21, 25])

    def test_half_gray_selects_the_middle_cross_level(self):
        gray = np.full((10, 10), 0.5, dtype=np.float32)
        output = pattern_dither(gray, CROSS_PATTERN_5X5)
        self.assertEqual(int(output.sum()), 4 * 13)
        np.testing.assert_array_equal(output[:5, :5], output[5:10, 5:10])

    def test_pattern_is_deterministic(self):
        gradient = np.linspace(0.0, 1.0, 100, dtype=np.float32).reshape(10, 10)
        first = pattern_dither(gradient, CROSS_PATTERN_5X5)
        second = pattern_dither(gradient, CROSS_PATTERN_5X5)
        np.testing.assert_array_equal(first, second)

    def test_zero_strength_is_per_pixel_threshold(self):
        luminance = np.array([[0.25, 0.75], [0.51, 0.49]], dtype=np.float32)
        output = pattern_dither(
            luminance, CROSS_PATTERN_5X5, threshold=0.5, strength=0.0)
        np.testing.assert_array_equal(
            output, [[False, True], [True, False]])

    def test_non_monotonic_pattern_is_rejected(self):
        empty = ((0, 0), (0, 0))
        center = ((1, 0), (0, 0))
        full = ((1, 1), (1, 1))
        with self.assertRaises(ValueError):
            PatternSet("Invalid", (empty, center, empty, full))


class ProcessImageTests(unittest.TestCase):
    @staticmethod
    def image(array: np.ndarray) -> Image.Image:
        return Image.fromarray(array.astype(np.uint8), "RGBA")

    def test_threshold_output_contains_only_two_rgb_colours(self):
        values = np.array([0, 64, 127, 128, 192, 255], dtype=np.uint8)
        rgb = np.repeat(values[None, :, None], 3, axis=2)
        alpha = np.full((1, len(values), 1), 255, dtype=np.uint8)
        output = process_1bit(self.image(np.concatenate((rgb, alpha), axis=2)))
        colours = {tuple(c) for c in output[0, :, :3]}
        self.assertEqual(colours, {(0, 0, 0), (255, 255, 255)})

    def test_pixel_size_one_keeps_original_dimensions(self):
        rgba = np.zeros((13, 17, 4), dtype=np.uint8)
        rgba[..., 3] = 255
        output = process_1bit(self.image(rgba), DitherSettings(pixel_size=1))
        self.assertEqual(output.shape, (13, 17, 4))

    def test_large_input_is_not_limited_to_600_pixels(self):
        rgba = np.zeros((40, 801, 4), dtype=np.uint8)
        rgba[..., 3] = 255
        output = process_1bit(self.image(rgba), DitherSettings(pixel_size=1))
        self.assertEqual(output.shape, (40, 801, 4))

    def test_alpha_is_preserved_exactly(self):
        rgba = np.zeros((4, 4, 4), dtype=np.uint8)
        rgba[..., :3] = 180
        rgba[..., 3] = np.arange(16, dtype=np.uint8).reshape(4, 4) * 17
        output = process_1bit(
            self.image(rgba),
            DitherSettings(mode=DitherMode.BAYER_4X4),
        )
        np.testing.assert_array_equal(output[..., 3], rgba[..., 3])

    def test_pattern_mode_preserves_alpha_and_size(self):
        rgba = np.zeros((11, 13, 4), dtype=np.uint8)
        rgba[..., :3] = 128
        rgba[..., 3] = np.arange(143, dtype=np.uint8).reshape(11, 13)
        output = process_1bit(
            self.image(rgba),
            DitherSettings(mode=DitherMode.PATTERN,
                           pattern_set=CROSS_PATTERN_5X5),
        )
        self.assertEqual(output.shape, rgba.shape)
        np.testing.assert_array_equal(output[..., 3], rgba[..., 3])

    def test_custom_matrix_mode_uses_supplied_matrix(self):
        rgba = np.full((4, 6, 4), 128, dtype=np.uint8)
        rgba[..., 3] = 255
        matrix = ThresholdMatrix("Wide", ((0, 3, 1), (4, 2, 5)))
        settings = DitherSettings(
            mode=DitherMode.ORDERED_CUSTOM,
            threshold_matrix=matrix,
        )
        first = process_1bit(self.image(rgba), settings)
        second = process_1bit(self.image(rgba), settings)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, rgba.shape)

    def test_custom_matrix_mode_requires_matrix(self):
        rgba = np.zeros((2, 2, 4), dtype=np.uint8)
        with self.assertRaises(ValueError):
            process_1bit(
                self.image(rgba),
                DitherSettings(mode=DitherMode.ORDERED_CUSTOM),
            )

    def test_invert_swaps_dark_and_light(self):
        rgba = np.array([[[0, 0, 0, 255], [255, 255, 255, 255]]])
        normal = process_1bit(self.image(rgba))
        inverted = process_1bit(
            self.image(rgba), DitherSettings(invert=True))
        np.testing.assert_array_equal(inverted[..., :3], 255 - normal[..., :3])

    def test_custom_two_colour_output(self):
        rgba = np.array([[[0, 0, 0, 255], [255, 255, 255, 255]]])
        output = process_1bit(
            self.image(rgba),
            DitherSettings(dark_color=(7, 16, 19),
                           light_color=(215, 213, 197)),
        )
        np.testing.assert_array_equal(output[0, 0, :3], (7, 16, 19))
        np.testing.assert_array_equal(output[0, 1, :3], (215, 213, 197))

    def test_pixelation_makes_fixed_size_blocks(self):
        rgba = np.zeros((5, 5, 4), dtype=np.uint8)
        rgba[..., 3] = 255
        rgba[2:, 2:, :3] = 255
        output = process_1bit(
            self.image(rgba), DitherSettings(pixel_size=2))
        for y in (0, 2):
            for x in (0, 2):
                block = output[y:y + 2, x:x + 2, :3]
                self.assertTrue(np.all(block == block[0, 0]))


if __name__ == "__main__":
    unittest.main()
