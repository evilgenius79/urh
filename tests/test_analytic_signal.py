import os
import tempfile
import unittest
import wave

import numpy as np
from PyQt6.QtCore import QPoint
from PyQt6.QtWidgets import QApplication

from tests.QtTestCase import QtTestCase
from urh import settings
from urh.signalprocessing.IQArray import IQArray
from urh.signalprocessing.ProtocolAnalyzer import ProtocolAnalyzer
from urh.signalprocessing.Signal import Signal
from urh.util import FileOperator

SAMPLE_RATE = 48000
BITS = "1010101010101010" + "1100101011110000" + "0110100111010011"
ACTION_TEXT = "Create complex signal for demodulation"


def write_wav(filename: str, samples: np.ndarray, num_channels=1):
    """
    Save samples in range -1 ... 1 as 16 bit PCM WAV
    """
    with wave.open(filename, "w") as f:
        f.setnchannels(num_channels)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes(np.round(32767 * samples).astype("<i2").tobytes())


def record(payload: np.ndarray, pause=6000, noise=0.005, seed=42) -> np.ndarray:
    """
    Surround the payload with pauses and add noise like a soundcard recording has it
    """
    samples = np.concatenate([np.zeros(pause), payload, np.zeros(pause)])
    # RandomState generates the same values for every numpy version
    return samples + np.random.RandomState(seed).normal(0, noise, len(samples))


def fsk_audio(bits: str, samples_per_symbol=200, f0=1200, f1=2200) -> np.ndarray:
    """
    Real-valued FSK with continuous phase like audio modems use it (Bell 202 tones)
    """
    freqs = np.repeat([f1 if b == "1" else f0 for b in bits], samples_per_symbol)
    signal = 0.8 * np.cos(2 * np.pi * np.cumsum(freqs) / SAMPLE_RATE)

    # Transmitter ramps up and down in half a symbol
    ramp_len = samples_per_symbol // 2
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(ramp_len) + 0.5) / ramp_len)
    signal[:ramp_len] *= ramp
    signal[-ramp_len:] *= ramp[::-1]
    return signal


def ook_audio(bits: str, samples_per_symbol=100, frequency=3000) -> np.ndarray:
    """
    Real-valued tone that is switched on and off with smoothed edges (no key clicks)
    """
    keying = np.repeat([float(b) for b in bits], samples_per_symbol)
    keying = np.convolve(keying, np.hanning(33) / np.hanning(33).sum(), mode="same")
    t = np.arange(len(keying))
    return 0.8 * keying * np.cos(2 * np.pi * frequency * t / SAMPLE_RATE)


def demodulate(signal: Signal) -> list:
    proto_analyzer = ProtocolAnalyzer(signal)
    proto_analyzer.get_protocol_from_signal()
    return proto_analyzer.plain_bits_str


class TestAnalyticSignal(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.filename = os.path.join(temp_dir.name, "mono.wav")

    def test_fsk(self):
        samples_per_symbol = 200
        write_wav(self.filename, record(fsk_audio(BITS, samples_per_symbol)))

        # Default: A single channel WAV is an already demodulated signal,
        # so the modulated signal inside can not be demodulated
        signal = Signal(self.filename, "FSK mono")
        self.assertTrue(signal.already_demodulated)
        self.assertEqual(signal.sample_rate, SAMPLE_RATE)
        signal.samples_per_symbol = samples_per_symbol
        self.assertNotIn(BITS, "".join(demodulate(signal)))
        original_data = signal.iq_array.data.copy()

        complex_signal = signal.create_analytic_signal()
        self.assertFalse(complex_signal.already_demodulated)
        self.assertEqual(complex_signal.sample_rate, SAMPLE_RATE)
        self.assertEqual(complex_signal.num_samples, signal.num_samples)
        self.assertEqual(complex_signal.name, "FSK mono-complex")
        self.assertEqual(complex_signal.filename, "")
        self.assertTrue(complex_signal.changed)
        self.assertGreater(complex_signal.noise_threshold, 0)
        self.assertTrue(
            np.array_equal(complex_signal.iq_array.real, signal.iq_array.real)
        )
        self.assertGreater(np.max(np.abs(complex_signal.iq_array.imag)), 0.7)

        complex_signal.modulation_type = "FSK"
        complex_signal.samples_per_symbol = samples_per_symbol
        # 1200 Hz -> 0.157 rad/sample and 2200 Hz -> 0.288 rad/sample
        complex_signal.center = 0.22
        self.assertEqual(demodulate(complex_signal), [BITS])

        # Original signal stays untouched
        self.assertTrue(signal.already_demodulated)
        self.assertTrue(np.array_equal(signal.iq_array.data, original_data))
        self.assertTrue(np.all(signal.iq_array.imag == 0))

    def test_fsk_auto_detect(self):
        write_wav(self.filename, record(fsk_audio(BITS, samples_per_symbol=200)))

        complex_signal = Signal(self.filename, "FSK mono").create_analytic_signal()
        self.assertTrue(
            complex_signal.auto_detect(detect_modulation=True, detect_noise=False)
        )
        self.assertEqual(complex_signal.modulation_type, "FSK")
        self.assertEqual(complex_signal.samples_per_symbol, 200)
        self.assertAlmostEqual(complex_signal.center, 0.22, places=1)
        self.assertEqual(demodulate(complex_signal), [BITS])

    def test_ask(self):
        samples_per_symbol = 100
        write_wav(self.filename, record(ook_audio(BITS, samples_per_symbol)))

        signal = Signal(self.filename, "ASK mono")
        self.assertTrue(signal.already_demodulated)
        signal.samples_per_symbol = samples_per_symbol
        self.assertNotIn(BITS, "".join(demodulate(signal)))

        complex_signal = signal.create_analytic_signal()
        self.assertFalse(complex_signal.already_demodulated)
        complex_signal.modulation_type = "ASK"
        complex_signal.samples_per_symbol = samples_per_symbol
        # Tone has an amplitude of 0.8, magnitudes get normalized with sqrt(2)
        complex_signal.center = 0.25
        self.assertEqual(demodulate(complex_signal), [BITS])

    def test_value_range_and_save(self):
        # The Hilbert transform is not limited to the value range of the signal,
        # e.g. for a full scale rectangular signal
        rectangular = np.where(np.arange(4000) % 40 < 20, 1.0, -1.0)
        write_wav(self.filename, record(rectangular, pause=1000, noise=0))

        signal = Signal(self.filename, "full scale")
        hilbert_transform = IQArray.from_real_signal(signal.iq_array.real).imag
        peak = np.max(np.abs(hilbert_transform))
        self.assertGreater(peak, 2)

        # I and Q are scaled down with the same factor to stay in range
        complex_signal = signal.create_analytic_signal()
        self.assertLessEqual(np.max(np.abs(complex_signal.iq_array.data)), 1)
        np.testing.assert_allclose(
            complex_signal.iq_array.real, signal.iq_array.real / peak, atol=1e-6
        )
        np.testing.assert_allclose(
            complex_signal.iq_array.imag, hilbert_transform / peak, atol=1e-6
        )

        # A signal that was created from a WAV is saved as WAV with two channels,
        # so there must be no overflow when converting the samples to 16 bit
        self.assertTrue(complex_signal.wav_mode)
        filename = os.path.join(os.path.dirname(self.filename), "complex.wav")
        FileOperator.save_data(
            complex_signal.iq_array, filename, sample_rate=complex_signal.sample_rate
        )

        loaded_signal = Signal(filename, "loaded")
        self.assertFalse(loaded_signal.already_demodulated)
        self.assertEqual(loaded_signal.sample_rate, SAMPLE_RATE)
        self.assertEqual(loaded_signal.num_samples, complex_signal.num_samples)
        np.testing.assert_allclose(
            loaded_signal.iq_array.data, complex_signal.iq_array.data, atol=1e-4
        )


class TestAnalyticSignalGUI(QtTestCase):
    def setUp(self):
        super().setUp()
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.temp_dir = temp_dir.name

        auto_detect = settings.read("auto_detect_new_signals", True, bool)
        self.addCleanup(settings.write, "auto_detect_new_signals", auto_detect)

    def __get_action(self, frame):
        frame.ui.gvSignal.context_menu_position = QPoint(0, 0)
        menu = frame.ui.gvSignal.create_context_menu()
        return next((a for a in menu.actions() if a.text() == ACTION_TEXT), None)

    def test_create_complex_signal(self):
        filename = os.path.join(self.temp_dir, "fsk_mono.wav")
        write_wav(filename, record(fsk_audio(BITS, samples_per_symbol=200)))
        self.form.add_signalfile(filename)

        frame = self.form.signal_tab_controller.signal_frames[0]
        self.assertEqual(frame.ui.lSignalTyp.text(), "Demodulated (1-channel *.wav)")
        self.assertIn(ACTION_TEXT, frame.ui.lSignalTyp.toolTip())
        self.assertTrue(frame.ui.cbModulationType.isHidden())

        # Without auto detection the parameters of the original signal are used
        settings.write("auto_detect_new_signals", False)
        frame.ui.spinBoxSamplesPerSymbol.setValue(42)
        frame.ui.spinBoxSamplesPerSymbol.editingFinished.emit()
        self.__get_action(frame).trigger()
        QApplication.processEvents()

        self.assertEqual(self.form.signal_tab_controller.num_frames, 2)
        self.assertIs(self.form.signal_tab_controller.signal_frames[0], frame)
        self.assertTrue(frame.signal.already_demodulated)
        self.assertTrue(np.all(frame.signal.iq_array.imag == 0))

        new_frame = self.form.signal_tab_controller.signal_frames[1]
        self.assertFalse(new_frame.signal.already_demodulated)
        self.assertEqual(new_frame.signal.name, "fsk_mono-complex")
        self.assertEqual(new_frame.signal.sample_rate, SAMPLE_RATE)
        self.assertEqual(new_frame.signal.samples_per_symbol, 42)
        self.assertEqual(new_frame.ui.lSignalTyp.text(), "Signal (*.wav)")
        self.assertFalse(new_frame.ui.cbModulationType.isHidden())
        self.assertFalse(new_frame.ui.btnAutoDetect.isHidden())
        self.assertFalse(new_frame.ui.cbSignalView.isHidden())
        self.assertIsNone(self.__get_action(new_frame))

        # With auto detection the new signal gets demodulated right away
        settings.write("auto_detect_new_signals", True)
        self.__get_action(frame).trigger()
        QApplication.processEvents()

        self.assertEqual(self.form.signal_tab_controller.num_frames, 3)
        new_frame = self.form.signal_tab_controller.signal_frames[1]
        self.assertEqual(new_frame.ui.cbModulationType.currentText(), "FSK")
        self.assertEqual(new_frame.ui.spinBoxSamplesPerSymbol.value(), 200)
        new_frame.ui.cbProtoView.setCurrentIndex(0)
        self.assertEqual(new_frame.proto_analyzer.plain_bits_str, [BITS])
        self.assertTrue(new_frame.ui.txtEdProto.toPlainText().startswith(BITS))

    def test_action_only_for_single_channel_wav(self):
        self.add_signal_to_form("demodulated.wav")
        self.assertIsNotNone(
            self.__get_action(self.form.signal_tab_controller.signal_frames[0])
        )

        self.add_signal_to_form("esaver.complex16s")
        self.assertIsNone(
            self.__get_action(self.form.signal_tab_controller.signal_frames[1])
        )

        filename = os.path.join(self.temp_dir, "stereo.wav")
        write_wav(filename, np.linspace(-0.5, 0.5, 200), num_channels=2)
        self.form.add_signalfile(filename)
        frame = self.form.signal_tab_controller.signal_frames[2]
        self.assertEqual(frame.ui.lSignalTyp.text(), "Signal (*.wav)")
        self.assertIsNone(self.__get_action(frame))
