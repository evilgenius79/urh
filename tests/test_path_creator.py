import numpy as np
from PyQt6.QtGui import QPainterPath

from tests.QtTestCase import QtTestCase
from urh.cythonext import path_creator


class TestPathCreator(QtTestCase):
    def setUp(self):
        # No main window needed
        pass

    def __get_elements(self, path: QPainterPath) -> list:
        return [
            (
                path.elementAt(i).type,
                path.elementAt(i).x,
                path.elementAt(i).y,
            )
            for i in range(path.elementCount())
        ]

    def test_array_to_qpath(self):
        x = np.array([10, 11, 12, 13], dtype=np.int64)
        y = np.array([0.5, -0.25, 1, 0], dtype=np.float32)
        path = path_creator.array_to_QPath(x, y)

        move_to = QPainterPath.ElementType.MoveToElement
        line_to = QPainterPath.ElementType.LineToElement
        # A path has to start with a MoveTo element, Qt >= 6.12 rejects it otherwise
        # and nothing gets drawn. The y axis is inverted.
        self.assertEqual(
            self.__get_elements(path),
            [
                (move_to, 10, -0.5),
                (line_to, 11, 0.25),
                (line_to, 12, -1),
                (line_to, 13, 0),
            ],
        )

    def test_empty_path(self):
        path = path_creator.array_to_QPath(
            np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        )
        self.assertEqual(path.elementCount(), 0)

    def test_smallest_integer_value(self):
        # -(-128) is no int8 value
        x = np.arange(3, dtype=np.int64)
        path = path_creator.array_to_QPath(x, np.array([-128, 127, 0], dtype=np.int8))
        self.assertEqual([y for _, _, y in self.__get_elements(path)], [128, -127, 0])

    def test_non_finite_values(self):
        # Qt drops the complete path if a coordinate is not finite
        x = np.arange(4, dtype=np.int64)
        y = np.array([1, np.nan, np.inf, -2], dtype=np.float32)
        path = path_creator.array_to_QPath(x, y)
        self.assertEqual([y for _, _, y in self.__get_elements(path)], [-1, 0, 0, 2])

    def test_create_path(self):
        samples = np.sin(np.linspace(0, 20, 1000)).astype(np.float32)
        paths = path_creator.create_path(samples, 0, len(samples))
        self.assertEqual(len(paths), 1)
        self.assertGreater(paths[0].elementCount(), 0)

        for dtype in (np.int8, np.uint8, np.int16, np.uint16):
            integer_samples = (100 * samples).astype(dtype)
            paths = path_creator.create_path(integer_samples, 0, len(samples))
            self.assertGreater(paths[0].elementCount(), 0, msg=str(dtype))

    def test_create_live_path(self):
        samples = np.sin(np.linspace(0, 20, 1000)).astype(np.float32)
        path = path_creator.create_live_path(samples[100:200], 100, 200)
        self.assertEqual(path.elementCount(), 100)
        self.assertEqual(path.elementAt(0).x, 100)
        self.assertAlmostEqual(path.elementAt(0).y, -samples[100], places=6)
