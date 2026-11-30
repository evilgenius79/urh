import os
import tempfile
import wave
from unittest import mock

import numpy as np

from tests.QtTestCase import QtTestCase
from tests.utils_testing import get_path_for_data_file
from urh.signalprocessing.Filter import Filter
from urh.signalprocessing.IQArray import IQArray
from urh.signalprocessing.Signal import Signal
from urh.ui.actions.EditSignalAction import EditAction, EditSignalAction
from urh.util.Errors import Errors


class TestSignalEditing(QtTestCase):
    def __get_fsk_signal(self) -> Signal:
        signal = Signal(get_path_for_data_file("fsk.complex"), "FSK", modulation="FSK")
        signal.noise_threshold = 0.01
        signal.samples_per_symbol = 100
        signal.center = 0
        return signal

    def test_mute_fsk_is_a_pause(self):
        signal = self.__get_fsk_signal()
        self.assertIsNotNone(signal.qad)
        signal.mute_range(4000, 10000)

        # The demodulated signal must be the same as for a fresh demodulation,
        # that is, the muted range is noise (pause) and no data
        fresh_signal = self.__get_fsk_signal()
        fresh_signal.iq_array[4000:10000] = 0
        self.assertTrue(np.all(fresh_signal.qad[4000:10000] == -4))
        self.assertTrue(np.all(signal.qad[4000:10000] == -4))
        # Only the samples right at the borders may differ (differential demodulation)
        self.assertLessEqual(np.count_nonzero(signal.qad != fresh_signal.qad), 2)

    def test_mute_ask(self):
        signal = Signal(get_path_for_data_file("ask.complex"), "ASK", modulation="ASK")
        signal.noise_threshold = 0.01
        self.assertIsNotNone(signal.qad)
        signal.mute_range(100, 2000)
        self.assertTrue(np.all(signal.qad[100:2000] == 0))

    def test_filter_and_crop_without_demodulated_signal(self):
        # There is no cached demodulated signal after undoing a parameter change
        signal = self.__get_fsk_signal()
        original_data = signal.iq_array.data.copy()
        signal._qad = None
        fir_filter = Filter([0.25] * 4)

        filter_action = EditSignalAction(
            signal, EditAction.filter, 0, signal.num_samples, dsp_filter=fir_filter
        )
        filter_action.redo()
        self.assertFalse(np.array_equal(signal.iq_array.data, original_data))
        filter_action.undo()
        self.assertTrue(np.array_equal(signal.iq_array.data, original_data))

        signal._qad = None
        crop_action = EditSignalAction(signal, EditAction.crop, 1000, 5000)
        crop_action.redo()
        self.assertEqual(signal.num_samples, 4000)
        self.assertEqual(len(signal.qad), 4000)
        crop_action.undo()
        self.assertTrue(np.array_equal(signal.iq_array.data, original_data))
        self.assertEqual(len(signal.qad), signal.num_samples)

    def test_undo_edit_without_demodulated_signal(self):
        # There is no demodulated signal when the action is created, e.g. after
        # undoing a parameter change. The one of the edited data must not survive.
        fir_filter = Filter([0.25] * 4)
        for mode in (EditAction.delete, EditAction.mute, EditAction.filter):
            signal = self.__get_fsk_signal()
            expected = signal.qad.copy()
            signal._qad = None

            action = EditSignalAction(signal, mode, 1000, 5000, dsp_filter=fir_filter)
            action.redo()
            self.assertIsNotNone(signal.qad)  # demodulates edited data
            action.undo()
            self.assertEqual(len(signal.qad), signal.num_samples, msg=str(mode))
            self.assertTrue(np.array_equal(signal.qad, expected), msg=str(mode))

    def test_edit_psk_signal(self):
        # The demodulation of PSK depends on the samples before, so it can not be
        # patched for the edited range only
        for edit in ("mute", "filter"):
            signal = Signal(get_path_for_data_file("psk_gen_noisy.complex"), "PSK")
            signal.modulation_type = "PSK"
            self.assertIsNotNone(signal.qad)
            if edit == "mute":
                signal.mute_range(3000, 9000)
            else:
                signal.filter_range(3000, 9000, Filter([0.25] * 4))

            fresh_signal = Signal("", "fresh")
            fresh_signal.iq_array = IQArray(signal.iq_array.data.copy())
            fresh_signal.modulation_type = "PSK"
            fresh_signal.noise_threshold = signal.noise_threshold
            self.assertTrue(np.array_equal(signal.qad, fresh_signal.qad), msg=edit)

    def test_create_new_copies_samples(self):
        signal = self.__get_fsk_signal()
        new_signal = signal.create_new(start=1000, end=5000)
        expected = new_signal.iq_array.data.copy()
        self.assertFalse(
            np.shares_memory(new_signal.iq_array.data, signal.iq_array.data)
        )
        signal.mute_range(0, signal.num_samples)
        self.assertTrue(np.array_equal(new_signal.iq_array.data, expected))

    def test_filter_already_demodulated_signal(self):
        signal = Signal(get_path_for_data_file("demodulated.wav"), "demodulated")
        self.assertTrue(signal.already_demodulated)
        self.assertTrue(np.array_equal(signal.qad, signal.iq_array.real))

        signal.filter_range(0, signal.num_samples, Filter([0.25] * 4))
        # Still the real part and no demodulation of it
        self.assertTrue(np.array_equal(signal.qad, signal.iq_array.real))

    def test_create_new_takes_over_parameters(self):
        signal = Signal(
            get_path_for_data_file("two_participants.complex16s"), "", modulation="ASK"
        )
        self.assertEqual(signal.iq_array.dtype, np.int8)
        signal.noise_threshold_relative = 0.02
        signal.tolerance = 2
        signal.samples_per_symbol = 300
        signal.pause_threshold = 4
        signal.center = 0.25

        # e.g. the result of a bandpass filter has another data type
        new_data = signal.iq_array.as_complex64()
        for new_signal in (
            signal.create_new(new_data=new_data),
            signal.create_new(start=1000, end=50000),
        ):
            self.assertAlmostEqual(new_signal.noise_threshold_relative, 0.02)
            self.assertEqual(new_signal.modulation_type, "ASK")
            self.assertEqual(new_signal.tolerance, 2)
            self.assertEqual(new_signal.samples_per_symbol, 300)
            self.assertEqual(new_signal.pause_threshold, 4)
            self.assertEqual(new_signal.center, 0.25)
            mi, ma = new_signal.noise_min_plot, new_signal.noise_max_plot
            self.assertLess(mi, 0)
            self.assertGreater(ma, 0)
            # The noise area must be inside of the value range of the data type
            self.assertLessEqual(
                ma, IQArray.min_max_for_dtype(new_signal.iq_array.dtype)[1]
            )

        float_signal = signal.create_new(new_data=new_data)
        self.assertEqual(float_signal.iq_array.dtype, np.float32)
        self.assertGreater(float_signal.noise_threshold, 0)
        self.assertLess(float_signal.noise_threshold, 0.05)

    @staticmethod
    def __write_wav(filename: str, data: np.ndarray, num_channels=1, sample_width=2):
        with wave.open(filename, "wb") as f:
            f.setnchannels(num_channels)
            f.setsampwidth(sample_width)
            f.setframerate(48000)
            f.writeframes(data.tobytes())

    def test_truncated_wav(self):
        filename = os.path.join(tempfile.mkdtemp(), "truncated.wav")
        data = (10000 * np.sin(np.arange(1000) / 10)).astype("<i2")
        self.__write_wav(filename, data)

        # e.g. a recording that was interrupted: header promises more than there is
        with open(filename, "rb") as f:
            content = f.read()
        with open(filename, "wb") as f:
            f.write(content[:-500])

        signal = Signal(filename, "truncated")
        self.assertEqual(signal.num_samples, 750)
        np.testing.assert_allclose(
            signal.iq_array.real, (data[:750] + 0.5) / 32767, rtol=1e-6
        )

    def test_wav_truncated_in_frame(self):
        for sample_width, dtype in ((2, "<i2"), (4, "<i4")):
            for num_channels in (1, 2):
                filename = os.path.join(tempfile.mkdtemp(), "truncated.wav")
                data = (1000 * np.arange(200)).astype(dtype)
                self.__write_wav(filename, data, num_channels, sample_width)
                with open(filename, "rb") as f:
                    content = f.read()
                with open(filename, "wb") as f:
                    f.write(content[:-1])  # in the middle of a sample

                signal = Signal(filename, "truncated")
                self.assertEqual(signal.num_samples, 200 // num_channels - 1)

    def test_8_bit_wav_uses_full_range(self):
        filename = os.path.join(tempfile.mkdtemp(), "8bit.wav")
        self.__write_wav(
            filename, np.array([0, 255, 128, 64], dtype=np.uint8), sample_width=1
        )
        signal = Signal(filename, "8 bit")
        np.testing.assert_allclose(
            signal.iq_array.real, [-1, 1, 0.5 / 127.5, -63.5 / 127.5], rtol=1e-6
        )

    def test_unsupported_wav_is_reported(self):
        filename = os.path.join(tempfile.mkdtemp(), "four_channels.wav")
        self.__write_wav(filename, np.zeros(400, dtype="<i2"), num_channels=4)
        self.assertRaises(ValueError, Signal, filename, "four channels")

        with mock.patch.object(Errors, "exception") as error_mock:
            self.form.add_signalfile(filename)
            error_mock.assert_called_once()
        self.assertEqual(self.form.signal_tab_controller.num_frames, 0)

    def test_copied_samples_do_not_change(self):
        self.add_signal_to_form("fsk.complex")
        frame = self.form.signal_tab_controller.signal_frames[0]
        graphics_view = frame.ui.gvSignal
        num_samples = frame.signal.num_samples

        graphics_view.set_horizontal_selection(1000, 2000)
        graphics_view.selection_area.finished = True
        expected = frame.signal.iq_array[1000:3000].copy()
        self.assertTrue(np.any(expected))

        graphics_view.on_copy_action_triggered()
        graphics_view.on_mute_action_triggered()
        self.assertFalse(np.any(frame.signal.iq_array[1000:3000]))
        self.assertTrue(np.array_equal(graphics_view.stored_item, expected))

        graphics_view.paste_position = num_samples
        graphics_view.on_paste_action_triggered()
        self.assertEqual(frame.signal.num_samples, num_samples + 2000)
        self.assertTrue(np.array_equal(frame.signal.iq_array[num_samples:], expected))
