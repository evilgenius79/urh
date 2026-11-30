import unittest

import numpy as np

from urh.cythonext.path_creator import create_live_path, create_path
from urh.cythonext.signal_functions import afp_demod
from urh.cythonext.util import get_magnitudes, minmax
from urh.signalprocessing.IQArray import IQArray


class TestIQArray(unittest.TestCase):
    def test_index(self):
        iq_array = IQArray(np.array([1, 2, 3, 4, 5, 6], dtype=np.uint8))

        self.assertEqual(iq_array[0][0], 1)
        self.assertEqual(iq_array[0][1], 2)

        self.assertEqual(iq_array[1][0], 3)
        self.assertEqual(iq_array[1][1], 4)

        self.assertEqual(iq_array[2][0], 5)
        self.assertEqual(iq_array[2][1], 6)

        self.assertEqual(iq_array[1:2][0, 0], 3)
        self.assertEqual(iq_array[1:2][0, 1], 4)

        self.assertEqual(iq_array[:2][0, 0], 1)
        self.assertEqual(iq_array[:2][0, 1], 2)
        self.assertEqual(iq_array[:2][1, 0], 3)
        self.assertEqual(iq_array[:2][1, 1], 4)

        iq_array[0] = np.array([13, 37])
        self.assertEqual(iq_array[0][0], 13)
        self.assertEqual(iq_array[0][1], 37)

        iq_array[0:2] = np.array([42, 42, 47, 11])
        self.assertEqual(iq_array[0][0], 42)
        self.assertEqual(iq_array[0][1], 42)
        self.assertEqual(iq_array[1][0], 47)
        self.assertEqual(iq_array[1][1], 11)

    def test_conversion_iq16s(self):
        iq16s = IQArray(np.array([-128, 0, 0, 127], dtype=np.int8))
        self.assertTrue(
            np.array_equal(
                iq16s.convert_to(np.int8).flatten(),
                np.array([-128, 0, 0, 127], dtype=np.int8),
            )
        )
        self.assertTrue(
            np.array_equal(
                iq16s.convert_to(np.uint8).flatten(),
                np.array([0, 128, 128, 255], dtype=np.uint8),
            )
        )

        c32s = iq16s.convert_to(np.int16).flatten()
        self.assertTrue(
            np.array_equal(c32s, np.array([-32768, 0, 0, 32512], dtype=np.int16)),
            msg=c32s,
        )

        c32u = iq16s.convert_to(np.uint16).flatten()
        self.assertTrue(
            np.array_equal(c32u, np.array([0, 32768, 32768, 65280], dtype=np.uint16)),
            msg=c32u,
        )

        c64f = iq16s.convert_to(np.float32).flatten()
        self.assertTrue(
            np.array_equal(c64f, np.array([-1, 0, 0, 0.9921875], dtype=np.float32)),
            msg=c64f,
        )

    def test_conversion_iq16u(self):
        iq16u = IQArray(np.array([0, 128, 128, 255], dtype=np.uint8))
        self.assertTrue(
            np.array_equal(
                iq16u.convert_to(np.uint8).flatten(),
                np.array([0, 128, 128, 255], dtype=np.uint8),
            )
        )
        iq16s = iq16u.convert_to(np.int8).flatten()
        self.assertTrue(
            np.array_equal(iq16s, np.array([-128, 0, 0, 127], dtype=np.int8)), msg=iq16s
        )

        c32s = iq16u.convert_to(np.int16).flatten()
        self.assertTrue(
            np.array_equal(c32s, np.array([-32768, 0, 0, 32512], dtype=np.int16)),
            msg=c32s,
        )

        c32u = iq16u.convert_to(np.uint16).flatten()
        self.assertTrue(
            np.array_equal(c32u, np.array([0, 32768, 32768, 65280], dtype=np.uint16)),
            msg=c32u,
        )

        c64f = iq16u.convert_to(np.float32).flatten()
        self.assertTrue(
            np.array_equal(c64f, np.array([-1, 0, 0, 0.9921875], dtype=np.float32)),
            msg=c64f,
        )

    def test_conversion_iq32s(self):
        iq32s = IQArray(np.array([-32768, 0, 0, 32767], dtype=np.int16))
        self.assertTrue(
            np.array_equal(
                iq32s.convert_to(np.int16).flatten(),
                np.array([-32768, 0, 0, 32767], dtype=np.int16),
            )
        )

        iq32u = iq32s.convert_to(np.uint16).flatten()
        self.assertTrue(
            np.array_equal(iq32u, np.array([0, 32768, 32768, 65535], dtype=np.uint16)),
            msg=iq32u,
        )

        iq16s = iq32s.convert_to(np.int8).flatten()
        self.assertTrue(
            np.array_equal(iq16s, np.array([-128, 0, 0, 127], dtype=np.int8)), msg=iq16s
        )

        iq16u = iq32s.convert_to(np.uint8).flatten()
        self.assertTrue(
            np.array_equal(iq16u, np.array([0, 128, 128, 255], dtype=np.uint8)),
            msg=iq16u,
        )

        iq64f = iq32s.convert_to(np.float32).flatten()
        self.assertTrue(
            np.array_equal(iq64f, np.array([-1, 0, 0, 0.9999695], dtype=np.float32)),
            msg=iq64f,
        )

    def test_conversion_iq32u(self):
        iq32u = IQArray(np.array([0, 32768, 32768, 65535], dtype=np.uint16))
        self.assertTrue(
            np.array_equal(
                iq32u.convert_to(np.uint16).flatten(),
                np.array([0, 32768, 32768, 65535], dtype=np.uint16),
            )
        )

        iq32s = iq32u.convert_to(np.int16).flatten()
        self.assertTrue(
            np.array_equal(iq32s, np.array([-32768, 0, 0, 32767], dtype=np.int16)),
            msg=iq32s,
        )

        iq16s = iq32u.convert_to(np.int8).flatten()
        self.assertTrue(
            np.array_equal(iq16s, np.array([-128, 0, 0, 127], dtype=np.int8)), msg=iq16s
        )

        iq16u = iq32u.convert_to(np.uint8).flatten()
        self.assertTrue(
            np.array_equal(iq16u, np.array([0, 128, 128, 255], dtype=np.uint8)),
            msg=iq16u,
        )

        iq64f = iq32u.convert_to(np.float32).flatten()
        self.assertTrue(
            np.array_equal(iq64f, np.array([-1, 0, 0, 0.9999695], dtype=np.float32)),
            msg=iq64f,
        )

    def test_conversion_iq64f(self):
        iq64f = IQArray(np.array([-1, 0, 0, 1], dtype=np.float32))
        self.assertTrue(
            np.array_equal(
                iq64f.convert_to(np.float32).flatten(),
                np.array([-1, 0, 0, 1], dtype=np.float32),
            )
        )

        iq16u = iq64f.convert_to(np.uint8).flatten()
        self.assertTrue(
            np.array_equal(iq16u, np.array([0, 127, 127, 254], dtype=np.uint8)),
            msg=iq16u,
        )

        iq16s = iq64f.convert_to(np.int8).flatten()
        self.assertTrue(
            np.array_equal(iq16s, np.array([-127, 0, 0, 127], dtype=np.int8)), msg=iq16s
        )

        iq32s = iq64f.convert_to(np.int16).flatten()
        self.assertTrue(
            np.array_equal(iq32s, np.array([-32767, 0, 0, 32767], dtype=np.int16)),
            msg=iq32s,
        )

        iq32u = iq64f.convert_to(np.uint16).flatten()
        self.assertTrue(
            np.array_equal(iq32u, np.array([0, 32767, 32767, 65534], dtype=np.uint16)),
            msg=iq32u,
        )

    def test_magnitudes(self):
        # Negative int8 samples must not be read as unsigned values,
        # see https://github.com/jopohl/urh/issues/1160
        data = np.array([[-128, 127], [-1, 0], [0, -100], [3, -4], [100, 50]])
        expected = np.sqrt(np.sum(data.astype(np.float64) ** 2, axis=1))

        for dtype in (np.int8, np.int16, np.float32):
            magnitudes = IQArray(data.astype(dtype)).magnitudes
            self.assertTrue(np.allclose(magnitudes, expected), msg=magnitudes)

        iq16u = IQArray(np.array([[255, 0], [128, 128], [3, 4]], dtype=np.uint8))
        self.assertTrue(
            np.allclose(iq16u.magnitudes, [255, np.sqrt(2) * 128, 5]),
            msg=iq16u.magnitudes,
        )

    def test_minmax(self):
        self.assertEqual(
            minmax(np.array([-1, 127, 0, -128], dtype=np.int8)), (-128, 127)
        )
        self.assertEqual(minmax(np.array([255, 127, 0, 128], dtype=np.uint8)), (0, 255))
        self.assertEqual(minmax(np.array([-1, 5, 0, -300], dtype=np.int16)), (-300, 5))

    def test_int8_is_signed_in_cython_functions(self):
        # The signedness of a plain C "char" depends on the platform (it is unsigned
        # on ARM Linux), so np.int8 samples must be bound to "signed char" explicitly,
        # see https://github.com/jopohl/urh/issues/1160
        for func in (get_magnitudes, minmax, afp_demod, create_path, create_live_path):
            self.assertIn("signed char", func.__signatures__, msg=func.__name__)
            self.assertNotIn("char", func.__signatures__, msg=func.__name__)
