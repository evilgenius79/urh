import os
import tempfile

import numpy as np

from tests.QtTestCase import QtTestCase
from tests.utils_testing import get_path_for_data_file
from urh.plugins.FlipperZeroSub.FlipperZeroSubPlugin import FlipperZeroSubPlugin
from urh.signalprocessing.Encoding import Encoding
from urh.signalprocessing.IQArray import IQArray
from urh.signalprocessing.Message import Message
from urh.signalprocessing.MessageType import MessageType
from urh.signalprocessing.Modulator import Modulator
from urh.signalprocessing.ProtocolAnalyzer import ProtocolAnalyzer
from urh.signalprocessing.Signal import Signal
from urh.util import FileOperator


class TestFlipperSub(QtTestCase):
    """
    Flipper Zero SubGhz RAW files (.sub) contain durations in microseconds,
    positive for high level (carrier) and negative for low level.
    """

    HEADER = [
        "Filetype: Flipper SubGhz RAW File",
        "Version: 1",
        "Frequency: {}",
        "Preset: FuriHalSubGhzPresetOok650Async",
        "Protocol: RAW",
    ]

    def setUp(self):
        super().setUp()
        self.tmp_dir = tempfile.mkdtemp()

    def tmp_file(self, name: str) -> str:
        return os.path.join(self.tmp_dir, name)

    @staticmethod
    def read_sub(filename: str):
        """
        :return: header lines, RAW_Data values and number of values per line
        """
        header, values, values_per_line = [], [], []
        with open(filename) as f:
            for line in f:
                if line.startswith("RAW_Data: "):
                    data = list(map(int, line[len("RAW_Data: ") :].split()))
                    values.extend(data)
                    values_per_line.append(len(data))
                else:
                    header.append(line.rstrip("\n"))
        return header, values, values_per_line

    @staticmethod
    def get_durations(levels: np.ndarray, sample_rate: float) -> list:
        """
        Durations in microseconds of the pulses (positive) and pauses (negative)
        """
        starts = np.concatenate(([0], np.flatnonzero(levels[1:] != levels[:-1]) + 1))
        num_samples = np.diff(np.append(starts, len(levels)))
        durations = np.where(levels[starts], 1e6, -1e6) * num_samples / sample_rate
        return durations.tolist()

    def assert_valid_raw_data(self, values: list, values_per_line: list):
        self.assertGreater(values[0], 0)
        self.assertNotIn(0, values)
        for value, next_value in zip(values, values[1:]):
            self.assertNotEqual(value > 0, next_value > 0)
        self.assertLessEqual(max(values_per_line), 512)

    @staticmethod
    def modulate_ook(messages: list, pause: int, sample_rate: float) -> IQArray:
        modulator = Modulator("ook")
        modulator.modulation_type = "ASK"
        modulator.sample_rate = sample_rate
        modulator.samples_per_symbol = int(400e-6 * sample_rate)
        modulator.carrier_freq_hz = 20e3

        data = [np.zeros((pause, 2), dtype=np.float32)]
        for bits in messages:
            data.append(modulator.modulate(bits, pause, dtype=np.float32).data)
        return IQArray(np.concatenate(data))

    def test_load_sub_file(self):
        # Example file from https://github.com/jopohl/urh/issues/989
        filename = get_path_for_data_file("flipper_raw.sub")
        _, values, _ = self.read_sub(filename)
        self.assertEqual(values[0:4], [337, -426, 363, -888242])

        # Durations are absolute, so sample rate of project must not matter
        signal = Signal(filename, "", sample_rate=2e6)
        self.assertEqual(signal.sample_rate, 1e6)
        self.assertEqual(signal.frequency, 315000000)
        self.assertEqual(signal.flipper_preset, "FuriHalSubGhzPresetOok650Async")

        self.assertEqual(signal.num_samples, sum(map(abs, values)))
        self.assertAlmostEqual(signal.num_samples / signal.sample_rate, 1.04, places=2)
        durations = self.get_durations(signal.iq_array.real > 0, signal.sample_rate)
        self.assertEqual(durations, values)

    def test_load_sub_file_in_project(self):
        # Projects may contain a wrong sample rate for a .sub file,
        # because the sample rate of the project was used for these files
        filename = self.tmp_file("signal.sub")
        with open(filename, "w") as f:
            f.write("Protocol: RAW\nRAW_Data: 500 -250 250 -500 500 -9000\n")

        project_manager = self.form.project_manager
        project_manager.project_path = self.tmp_dir
        project_manager.project_file = self.tmp_file("URHProject.xml")
        with open(project_manager.project_file, "w") as f:
            f.write(
                "<UniversalRadioHackerProject>"
                '<signal name="test" filename="signal.sub" sample_rate="2000000.0" />'
                "</UniversalRadioHackerProject>"
            )

        signal = Signal(filename, "")
        self.assertTrue(project_manager.read_project_file_for_signal(signal))
        self.assertEqual(signal.name, "test")
        self.assertEqual(signal.sample_rate, 1e6)
        self.assertAlmostEqual(signal.num_samples / signal.sample_rate, 0.011)

    def test_save_loaded_sub_file(self):
        original = get_path_for_data_file("flipper_raw.sub")
        _, values, _ = self.read_sub(original)

        self.form.project_manager.device_conf["sample_rate"] = 2e6
        self.form.project_manager.device_conf["frequency"] = 868.3e6
        self.add_signal_to_form("flipper_raw.sub")
        frame = self.form.signal_tab_controller.signal_frames[0]
        self.assertEqual(frame.signal.sample_rate, 1e6)

        # Remove first pulse, a file must not start with a pause
        frame.signal.mute_range(0, 337)
        self.assertTrue(frame.signal.changed)
        frame.signal.filename = self.tmp_file("saved.sub")
        frame.ui.btnSaveSignal.click()

        header, saved_values, values_per_line = self.read_sub(frame.signal.filename)
        # Frequency of file must be kept
        self.assertEqual(header, [h.format(315000000) for h in self.HEADER])
        self.assertEqual(saved_values, values[2:])
        self.assert_valid_raw_data(saved_values, values_per_line)

        # Save as: Frequency of file is preferred to frequency of project
        filename = self.tmp_file("saved_as.sub")
        ask_save_file_name = FileOperator.ask_save_file_name
        try:
            FileOperator.ask_save_file_name = lambda *args, **kwargs: filename
            frame.save_signal_as()
        finally:
            FileOperator.ask_save_file_name = ask_save_file_name

        self.assertEqual(self.read_sub(filename)[0:2], (header, saved_values))

    def test_keep_custom_preset(self):
        header = [
            "Filetype: Flipper SubGhz RAW File",
            "Version: 1",
            "Frequency: 868350000",
            "Preset: FuriHalSubGhzPresetCustom",
            "Custom_preset_module: CC1101",
            "Custom_preset_data: 02 0D 03 07 08 32 0B 06 00 00 00 C0 00 00 00 00 00 00",
            "Protocol: RAW",
        ]
        with open(self.tmp_file("custom.sub"), "w") as f:
            f.write("\n".join(header + ["RAW_Data: 500 -250 250 -500 500 -9000", ""]))

        signal = Signal(self.tmp_file("custom.sub"), "")
        signal.save_as(self.tmp_file("custom_saved.sub"))

        saved_header, values, _ = self.read_sub(self.tmp_file("custom_saved.sub"))
        self.assertEqual(saved_header, header)
        self.assertEqual(values, [500, -250, 250, -500, 500, -9000])

    def test_export_import(self):
        # Demodulated signal with 1300 pulses/pauses of random length
        rng = np.random.RandomState(1070)
        num_samples = rng.randint(3, 4000, size=1300)
        levels = np.repeat(np.arange(len(num_samples)) % 2 == 0, num_samples)

        for sample_rate in (1e6, 2e6, 250e3):
            data = np.zeros((len(levels), 2), dtype=np.float32)
            data[:, 0] = np.where(levels, 0.5, -0.5)
            filename = self.tmp_file("export_{}.sub".format(int(sample_rate)))
            FileOperator.save_data(
                IQArray(data), filename, sample_rate=sample_rate, frequency=868.3e6
            )

            header, values, values_per_line = self.read_sub(filename)
            self.assertEqual(header, [h.format(868300000) for h in self.HEADER])
            self.assertEqual(values_per_line, [512, 512, 276])
            self.assert_valid_raw_data(values, values_per_line)

            # Points in time (seconds) where level changes must be the same after import
            signal = Signal(filename, "")
            imported_levels = signal.iq_array.real > 0
            self.assertEqual(imported_levels[0], levels[0])
            edges = (np.flatnonzero(levels[1:] != levels[:-1]) + 1) / sample_rate
            imported_edges = (
                np.flatnonzero(imported_levels[1:] != imported_levels[:-1]) + 1
            ) / signal.sample_rate
            self.assertEqual(len(imported_edges), len(edges))
            # Resolution of the file format is one microsecond
            max_deviation = max(1 / sample_rate, 0.5e-6)
            self.assertLessEqual(
                np.max(np.abs(imported_edges - edges)), max_deviation + 1e-12
            )
            self.assertAlmostEqual(
                signal.num_samples / signal.sample_rate,
                len(levels) / sample_rate,
                delta=max_deviation,
            )

            if sample_rate == 1e6:
                self.assertEqual(values, self.get_durations(levels, sample_rate))

    def test_save_recording(self):
        # Record a signal and save it with .sub extension
        # https://github.com/jopohl/urh/issues/1070
        bits = "1000111010001000111011101"
        sample_rate = 2e6
        pause = int(10e-3 * sample_rate)
        iq_array = self.modulate_ook([bits, bits, bits], pause, sample_rate)
        noise = np.random.RandomState(1070).normal(0, 0.01, iq_array.data.shape)
        recording = IQArray(
            IQArray((0.5 * iq_array.data + noise).astype(np.float32)).convert_to(
                np.int8
            )
        )

        filename = self.tmp_file("recording.sub")
        FileOperator.save_data(
            recording[: len(recording)], filename, sample_rate, frequency=906.4e6
        )

        header, values, values_per_line = self.read_sub(filename)
        self.assertEqual(header, [h.format(906400000) for h in self.HEADER])
        self.assert_valid_raw_data(values, values_per_line)

        # 400 microseconds per symbol, 10 milliseconds pause between messages
        expected = [400, -1200, 1200, -400, 400, -1200, 400, -1200]
        expected += [1200, -400, 1200, -400, 400, -10000]
        self.assertEqual(len(values), 3 * len(expected))
        for value, expected_value in zip(values, 3 * expected):
            self.assertAlmostEqual(value, expected_value, delta=3)

    def test_save_noise(self):
        noise = np.random.RandomState(1070).normal(0, 0.01, (50000, 2))
        filename = self.tmp_file("noise.sub")
        with self.assertRaises(ValueError):
            FileOperator.save_data(IQArray(noise.astype(np.float32)), filename)
        self.assertFalse(os.path.exists(filename))

    def test_export_demodulated(self):
        self.form.project_manager.device_conf["frequency"] = 868.3e6
        self.add_signal_to_form("ask.complex")
        frame = self.form.signal_tab_controller.signal_frames[0]
        signal = frame.signal
        self.assertTrue(signal.auto_detect())
        self.assertEqual(signal.modulation_type, "ASK")
        signal.sample_rate = 2e6
        messages = frame.proto_analyzer.messages
        self.assertEqual(len(messages), 1)

        filename = self.tmp_file("demodulated.sub")
        saved_filename = self.tmp_file("saved.sub")
        ask_save_file_name = FileOperator.ask_save_file_name
        try:
            FileOperator.ask_save_file_name = lambda *args, **kwargs: filename
            frame.export_demodulated()
            FileOperator.ask_save_file_name = lambda *args, **kwargs: saved_filename
            frame.save_signal_as()
        finally:
            FileOperator.ask_save_file_name = ask_save_file_name

        header, values, values_per_line = self.read_sub(filename)
        self.assertEqual(header, [h.format(868300000) for h in self.HEADER])
        self.assert_valid_raw_data(values, values_per_line)

        # Saving the IQ data as .sub demodulates it, too
        saved_header, saved_values, _ = self.read_sub(saved_filename)
        self.assertEqual(saved_header, header)
        self.assertEqual(len(saved_values), len(values))
        for saved_value, value in zip(saved_values, values):
            self.assertAlmostEqual(saved_value, value, delta=5)

        # Exported file must contain the bits of the signal
        sub_signal = Signal(filename, "")
        sub_signal.modulation_type = "ASK"
        sub_signal.tolerance = 0
        sub_signal.samples_per_symbol = signal.samples_per_symbol // 2
        protocol = ProtocolAnalyzer(sub_signal)
        protocol.get_protocol_from_signal()
        self.assertEqual(len(protocol.messages), 1)
        self.assertEqual(
            protocol.messages[0].plain_bits_str.strip("0"),
            messages[0].plain_bits_str.strip("0"),
        )

    def test_generator_export(self):
        project_manager = self.form.project_manager
        project_manager.device_conf["frequency"] = 868.3e6

        modulator1, modulator2 = Modulator("1"), Modulator("2")
        modulator1.sample_rate = 2e6
        modulator1.samples_per_symbol = 800
        modulator2.sample_rate = 1e6
        modulator2.samples_per_symbol = 250
        modulators = [modulator1, modulator2]

        message_type = MessageType("empty")
        messages = [
            Message([1, 0, 0, 0, 1, 1, 1, 0, 1], 20000, message_type),
            Message([1, 1, 0, 1, 0, 0, 1, 0, 0], 30000, message_type),
            Message([1, 0, 1, 1], 5000, message_type, modulator_index=1),
        ]
        messages[1].decoder = Encoding(["Manchester", "Edge Trigger"])
        self.assertNotEqual(messages[1].encoded_bits, messages[1].plain_bits)

        filename = self.tmp_file("generator.sub")
        sample_rates = [modulators[m.modulator_index].sample_rate for m in messages]
        FlipperZeroSubPlugin().write_sub_file(
            filename, messages, sample_rates, modulators, project_manager
        )

        header, values, values_per_line = self.read_sub(filename)
        self.assertEqual(header, [h.format(868300000) for h in self.HEADER])
        self.assert_valid_raw_data(values, values_per_line)

        # Timing must be the same as in the signal that gets sent with a SDR
        expected = []
        for message in messages:
            modulator = modulators[message.modulator_index]
            modulated = modulator.modulate(message.encoded_bits, message.pause)
            self.assertEqual(
                len(modulated),
                len(message.encoded_bits) * modulator.samples_per_symbol
                + message.pause,
            )
            for duration in self.get_durations(
                modulated.magnitudes > 0, modulator.sample_rate
            ):
                if len(expected) > 0 and (expected[-1] > 0) == (duration > 0):
                    expected[-1] += duration
                else:
                    expected.append(duration)

        self.assertEqual(values, expected)
        # Pauses of 10 ms, 15 ms and 5 ms after the messages,
        # the first two pauses are extended by an adjacent zero symbol (400 us)
        self.assertEqual(values[0:6], [400, -1200, 1200, -400, 400, -10400])
        self.assertEqual(values[-5:], [-15400, 250, -250, 500, -5000])

    def test_frequency_fallback(self):
        # A Flipper Zero file needs a frequency greater than zero
        data = np.array([1, 1, -1, -1, 1, 1], dtype=np.float32)
        expected = {
            (None, None): 433920000,
            (0, None): 433920000,
            (0, 868e6): 868000000,
            (None, 868e6): 868000000,
            (315e6, 868e6): 315000000,
        }
        for (frequency, default_frequency), expected_frequency in expected.items():
            filename = os.path.join(tempfile.mkdtemp(), "test.sub")
            FileOperator.save_data(
                IQArray(data, skip_conversion=True),
                filename,
                sample_rate=1e6,
                num_channels=1,
                frequency=frequency,
                default_frequency=default_frequency,
            )
            with open(filename) as f:
                self.assertIn(
                    "Frequency: {}\n".format(expected_frequency),
                    f.read(),
                    msg=str((frequency, default_frequency)),
                )
