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

    def test_magnitudes_do_not_overflow(self):
        # The squares of 16 bit samples do not fit into a 32 bit integer
        iq32s = IQArray(np.array([[-32768, -32768], [32767, -32768]], dtype=np.int16))
        np.testing.assert_allclose(
            iq32s.magnitudes, [np.sqrt(2) * 32768, np.hypot(32767, 32768)]
        )

        iq32u = IQArray(np.array([[65535, 65535], [65535, 0]], dtype=np.uint16))
        np.testing.assert_allclose(iq32u.magnitudes, [np.sqrt(2) * 65535, 65535])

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

    def test_from_real_signal_cosine(self):
        # A real cosine must become a complex exponential with constant magnitude
        for n in (1000, 1001):  # even and odd number of samples
            t = np.arange(n)
            for periods in (1, 37, 400):
                phase = 2 * np.pi * periods * t / n + 0.3
                cosine = (0.5 * np.cos(phase)).astype(np.float32)

                iq_array = IQArray.from_real_signal(cosine)
                self.assertEqual(iq_array.dtype, np.float32)
                self.assertEqual(iq_array.num_samples, n)
                self.assertTrue(np.array_equal(iq_array.real, cosine))
                np.testing.assert_allclose(
                    iq_array.as_complex64(), 0.5 * np.exp(1j * phase), atol=1e-5
                )
                np.testing.assert_allclose(iq_array.magnitudes, 0.5, atol=1e-5)

    def test_from_real_signal_definition(self):
        # Analytic signal by definition: Spectrum of the real signal
        # without negative frequencies and with doubled positive frequencies
        for n in (1, 2, 3, 4, 5, 64, 65, 1000, 1001):
            real_signal = np.random.RandomState(n).uniform(-1, 1, n)

            weights = np.zeros(n)
            weights[0] = 1
            weights[1 : (n + 1) // 2] = 2
            if n % 2 == 0:
                weights[n // 2] = 1
            expected = np.fft.ifft(np.fft.fft(real_signal) * weights)
            np.testing.assert_allclose(expected.real, real_signal, atol=1e-12)

            iq_array = IQArray.from_real_signal(real_signal)
            self.assertEqual(iq_array.dtype, np.float32)
            np.testing.assert_allclose(iq_array.as_complex64(), expected, atol=1e-5)

    def test_from_real_signal_edge_cases(self):
        empty = IQArray.from_real_signal(np.zeros(0, dtype=np.float32))
        self.assertEqual(empty.num_samples, 0)
        self.assertEqual(empty.dtype, np.float32)

        # Hilbert transform of a constant is zero
        constant = IQArray.from_real_signal(np.full(11, 0.25, dtype=np.float32))
        self.assertTrue(np.all(constant.real == 0.25))
        np.testing.assert_allclose(constant.imag, 0, atol=1e-7)
