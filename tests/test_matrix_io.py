from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from dithering import ThresholdMatrix
from matrix_io import (MatrixLoadError, load_threshold_matrix,
                       save_threshold_matrix)


class MatrixFileTests(unittest.TestCase):
    def write_file(self, directory: str, name: str, content: str) -> Path:
        path = Path(directory) / name
        path.write_text(content, encoding="utf-8")
        return path

    def test_loads_valid_non_square_matrix(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_file(
                directory,
                "wide.json",
                json.dumps({
                    "name": "Wide 3x2",
                    "width": 3,
                    "height": 2,
                    "matrix": [[0, 3, 1], [4, 2, 5]],
                }),
            )
            matrix = load_threshold_matrix(path)
            self.assertEqual(matrix.name, "Wide 3x2")
            self.assertEqual((matrix.width, matrix.height), (3, 2))
            self.assertEqual(matrix.values[1], (4.0, 2.0, 5.0))

    def test_name_defaults_to_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_file(
                directory, "checker.json", '{"matrix": [[0, 1], [1, 0]]}')
            self.assertEqual(load_threshold_matrix(path).name, "checker")

    def test_invalid_json_reports_location(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_file(directory, "bad.json", '{"matrix": [}')
            with self.assertRaisesRegex(MatrixLoadError, "line"):
                load_threshold_matrix(path)

    def test_ragged_rows_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_file(
                directory, "ragged.json", '{"matrix": [[0, 1], [2]]}')
            with self.assertRaisesRegex(MatrixLoadError, "equal length"):
                load_threshold_matrix(path)

    def test_non_numeric_values_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_file(
                directory, "text.json", '{"matrix": [[0, "x"]]}')
            with self.assertRaisesRegex(MatrixLoadError, "numbers"):
                load_threshold_matrix(path)

    def test_declared_dimensions_must_match(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_file(
                directory,
                "size.json",
                '{"width": 4, "height": 2, "matrix": [[0, 1], [2, 3]]}',
            )
            with self.assertRaisesRegex(MatrixLoadError, "Declared width"):
                load_threshold_matrix(path)

    def test_root_must_be_object(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_file(directory, "root.json", '[[0, 1]]')
            with self.assertRaisesRegex(MatrixLoadError, "root"):
                load_threshold_matrix(path)

    def test_save_and_load_round_trip_preserves_matrix(self):
        matrix = ThresholdMatrix(
            "十字 Matrix",
            ((0, 2.5, 1), (4, 3, 5)),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "roundtrip.json"
            save_threshold_matrix(path, matrix)
            restored = load_threshold_matrix(path)
            self.assertEqual(restored, matrix)
            document = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(document["width"], 3)
            self.assertEqual(document["height"], 2)
            self.assertEqual(document["name"], "十字 Matrix")


if __name__ == "__main__":
    unittest.main()
