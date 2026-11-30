import array
import os
import tempfile
import time
import unittest

import numpy as np
from PyQt6.QtCore import QDir

from urh.cythonext.signal_functions import modulate_c, get_oqpsk_bits
from urh.signalprocessing.Modulator import Modulator
from urh.signalprocessing.ProtocolAnalyzer import ProtocolAnalyzer
from urh.signalprocessing.Signal import Signal


class TestModulator(unittest.TestCase):
    def setUp(self):
        self.modulation_data = array.array(
            "B", [True, False, False, False, True, True, False, True]
        )
        self.samples_per_symbol = 100
        self.pause = 1000

        self.total_samples = (
            len(self.modulation_data) * self.samples_per_symbol + self.pause
        )

    def test_ask_fsk_psk_modulation(self):
        modulations = ["ASK", "FSK", "PSK"]

        for modulation in modulations:
            modulator = Modulator(modulation)
            tmp_dir = QDir.tempPath()
            filename = "{0}_mod.complex".format(modulation)
            filename = os.path.join(tmp_dir, filename)
            modulator.modulation_type = modulation
            modulator.samples_per_symbol = self.samples_per_symbol

            if modulation == "ASK":
                modulator.parameters[0] = 0
                modulator.parameters[1] = 100
            elif modulation == "FSK":
                modulator.parameters[0] = 1000
                modulator.parameters[1] = 2500
            elif modulation == "PSK":
                modulator.parameters[0] = -90
                modulator.parameters[1] = 90

            modulator.modulate(self.modulation_data, self.pause).tofile(filename)

            signal = Signal(filename, modulation)
            signal.modulation_type = modulation
            signal.samples_per_symbol = self.samples_per_symbol
            if modulation == "ASK":
                signal.center = 0.5
            elif modulation == "FSK":
                signal.center = 0.0097
            elif modulation == "PSK":
                signal.center = 0
            self.assertEqual(signal.num_samples, self.total_samples, msg=modulation)
            pa = ProtocolAnalyzer(signal)
            pa.get_protocol_from_signal()
            self.assertEqual(1, len(pa.messages), msg=modulation)
            self.assertEqual(
                self.modulation_data, pa.messages[0].plain_bits, msg=modulation
            )

    def test_gfsk(self):
        target_file = os.path.join(tempfile.gettempdir(), "test.complex")

        modulator = Modulator("gfsk")
        modulator.modulation_type = "GFSK"
        modulator.samples_per_symbol = 100
        modulator.sample_rate = 1e6
        modulator.parameters[1] = 20e3
        modulator.parameters[0] = -10e3
        data1 = modulator.modulate([True, False, False, True, False], 9437)
        data2 = modulator.modulate([True, False, True], 9845)  # , start=len(s))
        data3 = modulator.modulate([True, False, True, False], 8458)  # , start=len(s))
        s = np.concatenate((data1, data2, data3))

        s.tofile(target_file)

        pa = ProtocolAnalyzer(Signal(target_file, "test", modulation="FSK"))
        pa.get_protocol_from_signal()

    def test_performance(self):
        t = time.time()
        modulator = Modulator("Perf")
        modulator.modulation_type = "FSK"
        modulator.modulate([True] * 1000, pause=10000000)
        elapsed = time.time() - t
        self.assertLess(elapsed, 0.5)

    def test_c_modulation_method_ask(self):
        bits = array.array("B", [1, 0, 1, 0, 1, 1, 0, 0, 0, 1])
        parameters = array.array("f", [0, 0.25, 0.5, 1])
        result = modulate_c(bits, 100, "ASK", parameters, 2, 1, 40e3, 0, 1e6, 1000, 0)

        # result.tofile("/tmp/test.complex")

    def test_c_modulation_method_fsk(self):
        bits = array.array("B", [1, 0, 1, 0, 1, 1, 0, 0, 0, 1])
        parameters = array.array("f", [-20e3, -10e3, 10e3, 20e3])
        result = modulate_c(bits, 100, "FSK", parameters, 2, 1, 40e3, 0, 1e6, 1000, 0)

        # result.tofile("/tmp/test_4fsk.complex")

    def test_c_modulation_method_psk(self):
        bits = array.array("B", [0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1])
        parameters = array.array(
            "f", [np.pi / 4, 3 * np.pi / 4, 5 * np.pi / 4, 7 * np.pi / 4]
        )
        result = modulate_c(bits, 100, "PSK", parameters, 2, 1, 40e3, 0, 1e6, 1000, 0)

        # result.tofile("/tmp/test_psk.complex")

    def test_get_oqpsk_bits(self):
        """
        Should delay the Q stream (odd bits) by one bit. So the sequence
        11 01 00 10 01 should become:
        IQ IQ IQ IQ IQ

        1X 01 01 10 00 X1

        whereby the X will set to amplitude zero during modulation so it is not important which bit value gets written

        #TODO: This does not quite work yet. Fix it, when we have a test signal available.

        :return:
        """
        bits = array.array("B", [1, 1, 0, 1, 0, 0, 1, 0, 0, 1])

        oqpsk_bits = get_oqpsk_bits(bits)

        self.assertEqual(len(oqpsk_bits), len(bits) + 2)

        self.assertEqual(oqpsk_bits[0], 1)
        self.assertEqual(oqpsk_bits[-1], 1)
        self.assertEqual(
            array.array("B", [0, 1, 0, 1, 1, 0, 0, 0]),
            array.array("B", oqpsk_bits[2:-2]),
        )

    def test_c_modulation_method_oqpsk(self):
        bits = array.array("B", [0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1])
        parameters = array.array(
            "f", [np.pi / 4, 3 * np.pi / 4, 5 * np.pi / 4, 7 * np.pi / 4]
        )
        result = modulate_c(bits, 100, "OQPSK", parameters, 2, 1, 40e3, 0, 1e6, 1000, 0)

        # result.tofile("/tmp/test_oqpsk.complex")

    def test_c_modulation_method_gfsk(self):
        bits = array.array("B", [1, 0, 1, 0, 1, 1, 0, 0, 0, 1])
        parameters = array.array("f", [-10e3, 10e3])
        result = modulate_c(bits, 100, "GFSK", parameters, 1, 1, 40e3, 0, 1e6, 1000, 0)

        # result.tofile("/tmp/test_gfsk.complex")

    def test_fewer_bits_than_one_symbol(self):
        # Less bits than bits per symbol: there is no symbol to modulate.
        # This used to end in a division by zero or in writing out of bounds.
        parameters = array.array("f", [10e3, 20e3, 30e3, 40e3])
        for modulation_type in ("ASK", "FSK", "PSK", "GFSK", "OQPSK"):
            for bits in ([1], []):
                result = modulate_c(
                    array.array("B", bits),
                    100,
                    modulation_type,
                    parameters,
                    2,
                    1,
                    40e3,
                    0,
                    1e6,
                    50,
                    0,
                )
                self.assertEqual(result.shape, (50, 2), msg=modulation_type)
                self.assertFalse(np.any(result), msg=modulation_type)

    def __get_frequency(self, samples: np.ndarray, sample_rate: float) -> np.ndarray:
        iq = samples[:, 0].astype(np.float64) + 1j * samples[:, 1].astype(np.float64)
        return np.diff(np.unwrap(np.angle(iq))) * sample_rate / (2 * np.pi)

    def test_gfsk_incomplete_symbol(self):
        # Bits that do not fill a symbol are ignored and must not change
        # which bits belong to the symbols before
        parameters = array.array("f", [-20e3, -10e3, 10e3, 20e3])
        for bits in ([1, 1], [1, 0], [0, 1], [0, 1, 1, 0], [1, 1, 0, 0, 1, 0]):
            expected = modulate_c(
                array.array("B", bits), 100, "GFSK", parameters, 2, 1, 0, 0, 1e6, 0, 0
            )
            self.assertEqual(expected.shape, (len(bits) // 2 * 100, 2))
            for incomplete_symbol in ([0], [1]):
                result = modulate_c(
                    array.array("B", bits + incomplete_symbol),
                    100,
                    "GFSK",
                    parameters,
                    2,
                    1,
                    0,
                    0,
                    1e6,
                    0,
                    0,
                )
                self.assertTrue(np.array_equal(result, expected), msg=str(bits))

    def test_precision_of_long_messages(self):
        # The phase of the carrier grows with time, so the last symbols of a long
        # message must be as accurate as the first ones
        sample_rate, samples_per_symbol = 2e6, 2000
        parameters = array.array("f", [95e3, 105e3])
        # GFSK only reaches the frequency of a symbol if its neighbours are equal
        bits_by_modulation = {
            "FSK": array.array("B", [0, 1] * 1000),
            "GFSK": array.array("B", [1] * 2000),
        }
        for modulation_type, bits in bits_by_modulation.items():
            result = modulate_c(
                bits,
                samples_per_symbol,
                modulation_type,
                parameters,
                1,
                1,
                100e3,
                0,
                sample_rate,
                0,
                0,
            )
            self.assertEqual(result.shape, (len(bits) * samples_per_symbol, 2))
            for symbol in (2, 3, len(bits) - 4, len(bits) - 3):
                start = symbol * samples_per_symbol
                # Look at the middle of the symbol, away from the frequency change
                frequency = self.__get_frequency(
                    result[start + 800 : start + 1200], sample_rate
                )
                error = frequency - parameters[bits[symbol]]
                self.assertLess(
                    np.sqrt(np.mean(error**2)),
                    200,
                    msg="{} symbol {}".format(modulation_type, symbol),
                )
