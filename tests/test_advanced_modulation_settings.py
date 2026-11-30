import os
import tempfile
from unittest import mock

import numpy as np

from tests.QtTestCase import QtTestCase
from urh.controller.dialogs.AdvancedModulationOptionsDialog import (
    AdvancedModulationOptionsDialog,
)
from urh.controller.MainController import MainController
from urh.controller.widgets.SignalFrame import SignalFrame
from urh.signalprocessing.Modulator import Modulator


class TestAdvancedModulationSettings(QtTestCase):
    def test_pause_threshold(self):
        self.add_signal_to_form("enocean.complex")
        signal_frame = self.form.signal_tab_controller.signal_frames[0]
        signal_frame.ui.cbModulationType.setCurrentText("ASK")
        self.assertGreater(signal_frame.proto_analyzer.num_messages, 1)

        dialog = signal_frame.get_advanced_modulation_settings_dialog()
        dialog.ui.spinBoxPauseThreshold.setValue(0)
        dialog.on_accept_clicked()

        self.assertEqual(signal_frame.proto_analyzer.num_messages, 1)

    def test_message_length_divisor(self):
        assert isinstance(self.form, MainController)
        self.form.ui.actionAuto_detect_new_signals.setChecked(False)
        self.add_signal_to_form("pwm.complex16s")
        signal_frame = self.form.signal_tab_controller.signal_frames[
            0
        ]  # type: SignalFrame
        signal_frame.ui.spinBoxNoiseTreshold.setValue(0.0525)
        signal_frame.ui.cbModulationType.setCurrentText("ASK")
        signal_frame.ui.spinBoxCenterOffset.setValue(0.01807)
        signal_frame.ui.spinBoxCenterOffset.editingFinished.emit()
        signal_frame.ui.spinBoxSamplesPerSymbol.setValue(2900)
        signal_frame.ui.spinBoxSamplesPerSymbol.editingFinished.emit()
        signal_frame.ui.spinBoxTolerance.setValue(2)
        signal_frame.ui.spinBoxTolerance.editingFinished.emit()

        protocol = signal_frame.proto_analyzer

        bits = "1000100010001110100011101000111010001000100011101000111010001110100011101000111010001110111011101"
        pauses = [77114, 77112, 58220]
        for i in range(3):
            self.assertEqual(protocol.plain_bits_str[i], bits, msg=str(i))
            self.assertEqual(protocol.messages[i].pause, pauses[i], msg=str(i))

        dialog = signal_frame.get_advanced_modulation_settings_dialog()
        dialog.ui.spinBoxMessageLengthDivisor.setValue(4)
        dialog.on_accept_clicked()
        self.assertEqual(signal_frame.signal.message_length_divisor, 4)
        for i in range(3):
            self.assertEqual(protocol.plain_bits_str[i], bits + "000", msg=str(i))
            self.assertEqual(
                protocol.messages[i].pause,
                pauses[i] - 3 * signal_frame.signal.samples_per_symbol,
                msg=str(i),
            )

    def test_pause_threshold_for_fsk(self):
        # Short gaps in a FSK transmission are shown as zeros, unless the pause
        # threshold is lowered, see https://github.com/jopohl/urh/issues/1204
        samples_per_symbol = 100
        modulator = Modulator("test")
        modulator.samples_per_symbol = samples_per_symbol
        modulator.sample_rate = 1e6
        modulator.modulation_type = "FSK"
        modulator.parameters[0] = -20e3
        modulator.parameters[1] = 20e3

        bursts = ["10101100", "11001010", "10011011"]
        gaps = [6, 6, 20]  # symbols
        data = np.concatenate(
            [
                np.concatenate(
                    (
                        modulator.modulate(list(map(int, bits)), 0).data,
                        np.zeros((gap * samples_per_symbol, 2), dtype=np.float32),
                    )
                )
                for bits, gap in zip(bursts, gaps)
            ]
        )
        filename = os.path.join(tempfile.mkdtemp(), "fsk_with_gaps.complex")
        data.tofile(filename)

        self.add_signal_to_form(filename)
        signal_frame = self.form.signal_tab_controller.signal_frames[0]
        signal_frame.ui.cbModulationType.setCurrentText("FSK")
        signal_frame.ui.spinBoxNoiseTreshold.setValue(0.05)
        signal_frame.ui.spinBoxNoiseTreshold.editingFinished.emit()
        signal_frame.ui.spinBoxCenterOffset.setValue(0)
        signal_frame.ui.spinBoxCenterOffset.editingFinished.emit()
        signal_frame.ui.spinBoxSamplesPerSymbol.setValue(samples_per_symbol)
        signal_frame.ui.spinBoxSamplesPerSymbol.editingFinished.emit()

        protocol = signal_frame.proto_analyzer
        self.assertEqual(
            protocol.plain_bits_str,
            [bursts[0] + "0" * 6 + bursts[1] + "0" * 6 + bursts[2]],
        )

        # The settings must be reachable for FSK
        self.assertFalse(signal_frame.ui.btnAdvancedModulationSettings.isHidden())
        with mock.patch.object(AdvancedModulationOptionsDialog, "exec") as exec_mock:
            signal_frame.ui.btnAdvancedModulationSettings.click()
            exec_mock.assert_called_once()

        dialog = signal_frame.get_advanced_modulation_settings_dialog()
        # The message length divisor has no effect for FSK
        self.assertFalse(dialog.ui.spinBoxMessageLengthDivisor.isEnabled())
        dialog.ui.spinBoxPauseThreshold.setValue(4)
        dialog.on_accept_clicked()
        self.assertEqual(signal_frame.signal.pause_threshold, 4)
        self.assertEqual(protocol.plain_bits_str, bursts)
