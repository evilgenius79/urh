import unittest
from tests.test_util import get_path_for_data_file
from urh.ainterpretation import AutoInterpretation
import numpy as np

from urh.signalprocessing.Modulator import Modulator


class TestModulationDetection(unittest.TestCase):
    def test_fsk_detection(self):
        fsk_signal = np.fromfile(
            get_path_for_data_file("fsk.complex"), dtype=np.complex64
        )[5:15000]

        mod = AutoInterpretation.detect_modulation(
            fsk_signal, wavelet_scale=4, median_filter_order=7
        )
        self.assertEqual(mod, "FSK")

    def test_ook_detection(self):
        data = np.fromfile(get_path_for_data_file("ask.complex"), dtype=np.complex64)
        mod = AutoInterpretation.detect_modulation(data)
        self.assertEqual(mod, "OOK")

        data = np.fromfile(
            get_path_for_data_file("ASK_mod.complex"), dtype=np.complex64
        )
        mod = AutoInterpretation.detect_modulation(data)
        self.assertEqual(mod, "OOK")

    def test_ask50_detection(self):
        message_indices = [
            (0, 8000),
            (18000, 26000),
            (36000, 44000),
            (54000, 62000),
            (72000, 80000),
        ]
        data = np.fromfile(get_path_for_data_file("ask50.complex"), dtype=np.complex64)

        for start, end in message_indices:
            mod = AutoInterpretation.detect_modulation(data[start:end])
            self.assertEqual(mod, "ASK", msg="{}/{}".format(start, end))

    def test_psk_detection(self):
        modulator = Modulator("")
        modulator.modulation_type = "PSK"
        modulator.parameters[0] = -90
        modulator.parameters[1] = 90

        data = modulator.modulate("10101010111000")
        mod = AutoInterpretation.detect_modulation(data)
        self.assertEqual(mod, "PSK")

    @staticmethod
    def __modulate(
        modulation_type, parameters, sample_rate, bits, noise=0.01, carrier=0.0
    ):
        # 50 microseconds per symbol
        modulator = Modulator("test")
        modulator.modulation_type = modulation_type
        modulator.sample_rate = sample_rate
        modulator.samples_per_symbol = int(50e-6 * sample_rate)
        modulator.carrier_freq_hz = carrier
        modulator.parameters[0], modulator.parameters[1] = parameters
        data = modulator.modulate(bits, 0).as_complex64()

        rng = np.random.RandomState(len(bits))
        noise = rng.normal(0, noise, len(data)) + 1j * rng.normal(0, noise, len(data))
        return data + noise.astype(np.complex64)

    def test_fsk_with_high_sample_rate(self):
        # The frequencies of a FSK signal hardly differ from sample to sample if the
        # sample rate is high, see https://github.com/jopohl/urh/issues/1202
        bits = [int(b) for b in "101011001110001011010011101000111010"]
        for sample_rate in (1e6, 2e6, 4e6, 8e6, 16e6):
            for noise in (0.01, 0.05):
                data = self.__modulate("FSK", (-20e3, 20e3), sample_rate, bits, noise)
                self.assertEqual(
                    AutoInterpretation.detect_modulation(data),
                    "FSK",
                    msg="{} {}".format(sample_rate, noise),
                )

    def test_single_pulse_with_high_sample_rate(self):
        for sample_rate in (1e6, 4e6, 16e6):
            for noise in (0.01, 0.05):
                data = self.__modulate(
                    "ASK", (0, 100), sample_rate, [1] * 30, noise, carrier=20e3
                )
                self.assertEqual(
                    AutoInterpretation.detect_modulation(data),
                    "OOK",
                    msg="{} {}".format(sample_rate, noise),
                )

    def test_ask_with_high_sample_rate(self):
        # Two amplitudes that are not zero must not be taken for two frequencies
        bits = [int(b) for b in "101011001110001011010011101000111010"]
        for sample_rate in (4e6, 8e6, 16e6):
            data = self.__modulate("ASK", (30, 100), sample_rate, bits, carrier=20e3)
            self.assertIn(
                AutoInterpretation.detect_modulation(data),
                ("ASK", "OOK"),
                msg=str(sample_rate),
            )

    def test_ook_is_not_detected_as_fsk(self):
        # A constant offset and the sidebands of a weak amplitude modulation
        # are no second frequency
        bits = [int(b) for b in "101011001110001011010011101000111010"]
        for sample_rate in (1e6, 2e6, 8e6):
            pulse = self.__modulate("ASK", (0, 100), sample_rate, [1] * 30, 0.01, 20e3)
            for offset in (0.1, 0.2):
                self.assertEqual(
                    AutoInterpretation.detect_modulation(pulse + offset),
                    "OOK",
                    msg="pulse with offset {} at {}".format(offset, sample_rate),
                )

            for low_amplitude in (60, 70, 80, 90):
                data = self.__modulate("ASK", (low_amplitude, 100), sample_rate, bits)
                self.assertNotEqual(
                    AutoInterpretation.detect_modulation(data),
                    "FSK",
                    msg="ASK {}% at {}".format(low_amplitude, sample_rate),
                )
