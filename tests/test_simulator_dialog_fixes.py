import array
import copy
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest import mock

import numpy as np
from PyQt6.QtCore import QItemSelectionModel
from PyQt6.QtWidgets import QApplication, QMessageBox

from tests.QtTestCase import QtTestCase
from urh.controller.dialogs.CSVImportDialog import CSVImportDialog
from urh.controller.dialogs.FilterDialog import FilterDialog
from urh.controller.dialogs.FuzzingDialog import FuzzingDialog
from urh.plugins.NetworkSDRInterface.NetworkSDRInterfacePlugin import (
    NetworkSDRInterfacePlugin,
)
from urh.signalprocessing.Filter import Filter
from urh.signalprocessing.MessageType import MessageType
from urh.signalprocessing.Participant import Participant
from urh.signalprocessing.ProtocoLabel import ProtocolLabel
from urh.simulator.Simulator import Simulator
from urh.simulator.SimulatorConfiguration import SimulatorConfiguration
from urh.simulator.SimulatorMessage import SimulatorMessage
from urh.simulator.Transcript import Transcript


def bits_to_int(bits) -> int:
    return int("".join(str(int(b)) for b in bits), 2)


class TestSimulatorLabelValues(unittest.TestCase):
    def setUp(self):
        self.message = array.array("B", [0] * 16)
        self.label = ProtocolLabel("test", 4, 11, 0)  # bits 4 ... 11

    def test_float_value(self):
        # "item1.data / 5" yields a float
        Simulator.set_label_value(self.message, self.label, 41.8)
        self.assertEqual(bits_to_int(self.message[4:12]), 41)

    def test_negative_value(self):
        # "~ item1.data" yields a negative number
        Simulator.set_label_value(self.message, self.label, -165)
        self.assertEqual(bits_to_int(self.message[4:12]), 91)

    def test_too_large_value_keeps_least_significant_bits(self):
        Simulator.set_label_value(self.message, self.label, 305)
        self.assertEqual(bits_to_int(self.message[4:12]), 305 % 256)
        self.assertEqual(len(self.message), 16)

    def test_label_behind_end_of_message(self):
        label = ProtocolLabel("test", 12, 23, 0)
        Simulator.set_label_value(self.message, label, 0b1011)
        self.assertEqual(len(self.message), 16)
        self.assertEqual(bits_to_int(self.message[12:16]), 0b1011)

        label = ProtocolLabel("test", 20, 23, 0)
        Simulator.set_label_value(self.message, label, 1)
        self.assertEqual(len(self.message), 16)


class TestSimulatorModel(unittest.TestCase):
    def setUp(self):
        self.alice = Participant("Alice", "A")
        self.bob = Participant("Bob", "B")

    def __message(self, source, destination, bits="10101010"):
        return SimulatorMessage(
            destination,
            array.array("B", [int(b) for b in bits]),
            0,
            MessageType("default"),
            source=source,
        )

    def test_repeat_and_modulator_survive_xml(self):
        msg = self.__message(self.alice, self.bob)
        msg.repeat = 7
        msg.modulator_index = 1
        tag = ET.fromstring(ET.tostring(msg.to_xml(), encoding="unicode"))
        loaded = SimulatorMessage.new_from_xml(
            tag, [self.alice, self.bob], [msg.message_type]
        )
        self.assertEqual(loaded.repeat, 7)
        self.assertEqual(loaded.modulator_index, 1)

    def test_transcript_without_participant(self):
        transcript = Transcript()
        transcript.append(self.alice, None, self.__message(self.alice, None), 0)
        transcript.append(None, self.alice, self.__message(None, self.alice), 1)
        lines = transcript.get_for_all_participants(all_rounds=True)
        self.assertEqual(len(lines), 2)
        self.assertIn("A->?", lines[0])
        self.assertIn("?->A", lines[1])

    def test_network_sdr_restart_sending(self):
        plugin = NetworkSDRInterfacePlugin(raw_mode=True, sending=True)
        plugin.current_sent_sample = None  # state after a finished continuous send
        with mock.patch("threading.Thread") as thread:
            plugin.start_raw_sending_thread()
            self.assertTrue(thread.called)
        self.assertEqual(plugin.current_sent_sample, 0)


class TestCSVImport(unittest.TestCase):
    def __write(self, content, encoding="utf-8") -> str:
        fd, filename = tempfile.mkstemp(suffix=".csv")
        os.close(fd)
        self.addCleanup(os.remove, filename)
        with open(filename, "w", encoding=encoding) as f:
            f.write(content)
        return filename

    def test_normalisation_uses_magnitude(self):
        filename = self.__write("1,0\n-5,0\n2,0\n")
        data, _ = CSVImportDialog.parse_csv_file(filename, ",", 0, 1)
        self.assertAlmostEqual(float(np.abs(data).max()), 1.0)
        self.assertAlmostEqual(float(data[1].real), -1.0)

    def test_no_numeric_rows(self):
        filename = self.__write("a,b\nc,d\n")
        with self.assertRaises(ValueError):
            CSVImportDialog.parse_csv_file(filename, ",", 0, 1)

    def test_all_zero_samples(self):
        filename = self.__write("0,0\n0,0\n")
        data, _ = CSVImportDialog.parse_csv_file(filename, ",", 0, 1)
        self.assertTrue(np.all(np.isfinite(data)))

    def test_equal_timestamps(self):
        self.assertIsNone(CSVImportDialog.estimate_sample_rate([1.0, 1.0, 1.0]))

    def test_other_encoding(self):
        filename = self.__write("1,2,\xb5s\n3,4,\xb5s\n", encoding="latin-1")
        data, _ = CSVImportDialog.parse_csv_file(filename, ",", 0, 1)
        self.assertEqual(len(data), 2)


class TestDialogFixes(QtTestCase):
    def test_filter_dialog_invalid_taps(self):
        dialog = FilterDialog(Filter([0.25] * 4), parent=self.form)
        dialog.ui.radioButtonCustomTaps.setChecked(True)
        accepted = []
        dialog.filter_accepted.connect(accepted.append)

        for text in ("0.1, 0.2, a", "1/0", "[0.5]*"):
            dialog.ui.lineEditCustomTaps.setText(text)
            self.assertIsNone(dialog.build_filter(), msg=text)
            dialog.set_error_status()

        dialog.on_accept_clicked()
        self.assertEqual(accepted, [])

        dialog.ui.lineEditCustomTaps.setText("0.1, 0.2, 0.3")
        dialog.on_accept_clicked()
        self.assertEqual(len(accepted), 1)
        dialog.close()

    def test_delete_label_with_several_selected_cells(self):
        self.add_signal_to_form("esaver.complex16s")
        cfc = self.form.compare_frame_controller
        for i in range(4):
            cfc.add_protocol_label(8 * i, 8 * i + 7, 0, 0, edit_label_name=False)
        message_type = cfc.proto_analyzer.default_message_type
        names = [lbl.name for lbl in message_type]
        self.assertEqual(len(names), 4)

        dialog = cfc.create_protocol_label_dialog()
        view = dialog.ui.tblViewProtoLabels
        model = view.model()
        for column in range(model.columnCount()):
            view.selectionModel().select(
                model.index(1, column), QItemSelectionModel.SelectionFlag.Select
            )
        self.assertEqual(view.selected_rows, [1])
        view.delete_selected_rows()
        self.assertEqual(
            [lbl.name for lbl in message_type], [names[0], names[2], names[3]]
        )
        dialog.close()

    def test_consolidate_respects_participants(self):
        alice, bob = Participant("Alice", "A"), Participant("Bob", "B")
        self.form.project_manager.participants[:] = [alice, bob]
        config = SimulatorConfiguration(self.form.project_manager)
        bits = array.array("B", [1, 0, 1, 0, 1, 0, 1, 0])
        messages = [
            SimulatorMessage(bob, copy.copy(bits), 0, MessageType("d"), source=alice),
            SimulatorMessage(alice, copy.copy(bits), 0, MessageType("d"), source=bob),
            SimulatorMessage(alice, copy.copy(bits), 0, MessageType("d"), source=bob),
        ]
        config.add_items(messages, 0, None)
        config.consolidate_messages()
        result = config.get_all_messages()
        self.assertEqual(len(result), 2)
        self.assertEqual([m.repeat for m in result], [1, 2])
        self.assertIs(result[0].source, alice)
        self.assertIs(result[1].source, bob)

    def test_paste_shares_participants(self):
        alice, bob = Participant("Alice", "A"), Participant("Bob", "B")
        self.form.project_manager.participants[:] = [alice, bob]
        self.form.project_manager.project_updated.emit()
        stc = self.form.simulator_tab_controller
        config = stc.simulator_config
        bits = array.array("B", [1, 0, 1, 0])
        config.add_items(
            [SimulatorMessage(bob, bits, 0, MessageType("d"), source=alice)], 0, None
        )
        QApplication.processEvents()
        view = stc.ui.gvSimulator
        scene = stc.simulator_scene
        scene.clearSelection()
        scene.model_to_scene(config.get_all_messages()[0]).setSelected(True)
        view.on_copy_action_triggered()
        view.on_paste_action_triggered()
        QApplication.processEvents()

        messages = config.get_all_messages()
        self.assertEqual(len(messages), 2)
        self.assertIsNot(messages[0], messages[1])
        self.assertIs(messages[1].source, alice)
        self.assertIs(messages[1].destination, bob)

    def test_fuzzing_range_needs_confirmation(self):
        self.add_signal_to_form("esaver.complex16s")
        cfc = self.form.compare_frame_controller
        cfc.add_protocol_label(0, 31, 0, 0, edit_label_name=False)
        self.add_signal_to_generator(0)
        gtc = self.form.generator_tab_controller
        label = gtc.table_model.protocol.messages[0].message_type[0]
        dialog = FuzzingDialog(
            protocol=gtc.table_model.protocol,
            label_index=0,
            msg_index=0,
            proto_view=0,
            parent=gtc,
        )
        dialog.ui.comboBoxStrategy.setCurrentIndex(0)
        dialog.ui.sBAddRangeStart.setValue(0)
        dialog.ui.sBAddRangeEnd.setValue(dialog.ui.sBAddRangeEnd.maximum())
        dialog.ui.sBAddRangeStep.setValue(1)
        num_values = len(dialog.current_label.fuzz_values)
        self.assertGreater(
            dialog.ui.sBAddRangeEnd.value(), dialog.MAX_VALUES_WITHOUT_CONFIRMATION
        )

        with mock.patch.object(
            QMessageBox, "question", return_value=QMessageBox.StandardButton.No
        ) as question:
            dialog.ui.btnAddFuzzingValues.click()
            self.assertTrue(question.called)

        self.assertEqual(len(dialog.current_label.fuzz_values), num_values)
        self.assertIsNotNone(label)
        dialog.close()
