import unittest
import xml.etree.ElementTree as ET

import numpy as np

from tests.QtTestCase import QtTestCase
from urh.cythonext.signal_functions import afp_demod
from urh.signalprocessing.ProtocolAnalyzer import ProtocolAnalyzer
from urh.signalprocessing.Ruleset import Mode, Ruleset
from urh.ui.painting.GridScene import GridScene


class TestMiscFixes(QtTestCase):
    def setUp(self):
        # No main window needed
        pass

    def test_rtlsdr_bytes_to_iq(self):
        try:
            from urh.dev.native.RTLSDR import RTLSDR
        except ImportError:
            self.skipTest("Native RTL-SDR extension is not available")

        buffer = bytes([0, 1, 126, 127, 128, 129, 254, 255])
        result = RTLSDR.bytes_to_iq(buffer)
        self.assertEqual(result.dtype, np.int8)
        # The largest value must not wrap around to the smallest one
        self.assertEqual(result.tolist(), [[-127, -126], [-1, 0], [1, 2], [127, 127]])

    def test_rtl_tcp(self):
        from urh.dev.native.RTLSDRTCP import RTLSDRTCP

        buffer = bytes([0, 1, 126, 127, 128, 129, 254, 255])
        self.assertEqual(
            RTLSDRTCP.bytes_to_iq(buffer).tolist(),
            [[-127, -126], [-1, 0], [1, 2], [127, 127]],
        )

        # The port is only set by the user interface, there must be a default
        device = RTLSDRTCP(433.92e6, 20, 2e6, 2e6, device_number=0)
        self.assertEqual(device.port, 1234)
        self.assertEqual(device.receive_process_arguments[-1], 1234)

    def test_psk_demodulation_starts_with_first_sample(self):
        # Samples below noise get the value for noise, also the first one
        samples = np.zeros((10, 2), dtype=np.float32)
        result = afp_demod(samples, 0.1, "PSK", 2)
        self.assertTrue(np.all(result == -4), msg=str(result))

        samples = np.ones((10, 2), dtype=np.float32)
        for _ in range(3):
            # The first value was not set, so that it changed from call to call
            result = afp_demod(samples, 0.1, "PSK", 2)
            self.assertTrue(np.all(np.isfinite(result)))
            self.assertLessEqual(abs(result[0]), np.pi)

    def test_frequency_of_spectrum_position(self):
        scene = GridScene()
        scene.center_freq = 2.4e9
        scene.frequencies = np.array([-1e6, 123456, 1e6], dtype=np.float32)
        self.assertEqual(scene.get_freq_for_pos(1), 2.4e9 + 123456)
        self.assertIsInstance(scene.get_freq_for_pos(1), float)
        self.assertIsNone(scene.get_freq_for_pos(10))

    def test_ruleset_from_xml(self):
        ruleset = Ruleset.from_xml(ET.fromstring('<ruleset mode="1"/>'))
        self.assertEqual(ruleset.mode, Mode(1))
        self.assertEqual(len(ruleset), 0)

        self.assertEqual(Ruleset.from_xml(None).mode, Mode.all_apply)

        tag = Ruleset(mode=Mode(2)).to_xml()
        self.assertEqual(Ruleset.from_xml(tag).mode, Mode(2))

    def test_protocol_from_empty_xml_tag(self):
        protocol = ProtocolAnalyzer(None)
        self.assertIsNone(protocol.from_xml_tag(None))
        self.assertIsNone(protocol.from_xml_tag(ET.fromstring("<protocol/>")))


if __name__ == "__main__":
    unittest.main()
