import os
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from unittest import mock

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import QApplication, QInputDialog, QMessageBox

from tests.QtTestCase import QtTestCase
from tests.utils_testing import get_path_for_data_file
from urh import settings
from urh.controller.dialogs.DecoderDialog import DecoderDialog
from urh.signalprocessing.Encoding import Encoding
from urh.signalprocessing.Message import Message
from urh.signalprocessing.ProtocolAnalyzer import ProtocolAnalyzer
from urh.signalprocessing.ProtocolAnalyzerContainer import ProtocolAnalyzerContainer
from urh.util import util


class TestUntrustedExternalPrograms(QtTestCase):
    """
    Projects, protocols, fuzzing profiles and simulator profiles bring their own
    decodings. A decoding can run external programs, so opening a file from
    someone else must not run them unless the user explicitly allows it.
    """

    NAME = "Extern"
    BITS = "10101001"
    DECODED_BITS = "1110"  # tests/data/decode.py removes every second bit

    def setUp(self):
        super().setUp()
        self.tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp_dir, ignore_errors=True)
        self.decoder = '{} "{}"'.format(
            sys.executable, get_path_for_data_file("decode.py")
        )
        self.encoder = '{} "{}"'.format(
            sys.executable, get_path_for_data_file("encode.py")
        )

        # Record every external program that is run (and really run it)
        patcher = mock.patch.object(util, "run_command", wraps=util.run_command)
        self.run_command = patcher.start()
        self.addCleanup(patcher.stop)

        # Decodings that would be saved by URH itself (the external program is
        # put into the saved file by make_external, see there)
        self.decoders = [
            Encoding(["Non Return To Zero (NRZ)"]),
            Encoding([self.NAME, settings.DECODING_INVERT]),
        ]

    def answer_question(self, button: QMessageBox.StandardButton) -> list:
        """
        Answer the questions whether external programs shall be allowed.

        :return: list that gets the texts of all questions that were asked
        """
        questions = []

        def answer(message_box: QMessageBox):
            questions.append(message_box.text())
            return button.value

        patcher = mock.patch.object(QMessageBox, "exec", answer)
        patcher.start()
        self.addCleanup(patcher.stop)
        return questions

    def make_external(self, filename: str):
        """
        Let the second decoding of the file run external programs. The text is written
        verbatim, like somebody would do who prepares a file for someone else.
        """
        tree = ET.parse(filename)
        decodings_tag = next(tree.iter("decodings"))
        decodings_tag[1].text = "'{}', '{}', '{};{}', ".format(
            self.NAME, settings.DECODING_EXTERNAL, self.decoder, self.encoder
        )
        tree.write(filename)

    def message(self) -> Message:
        result = Message.from_plain_bits_str(self.BITS)
        result.decoder = self.decoders[1]
        return result

    def write_protocol_file(self) -> str:
        filename = os.path.join(self.tmp_dir, "capture.proto.xml")
        pa = ProtocolAnalyzer(None)
        pa.messages.append(self.message())
        pa.to_xml_file(
            filename, decoders=self.decoders, participants=[], write_bits=True
        )
        self.make_external(filename)
        return filename

    def write_project(self) -> str:
        """
        :return: folder of a project with one protocol, whose message uses the decoding
        """
        filename = os.path.join(self.tmp_dir, "capture.proto.xml")
        pa = ProtocolAnalyzer(None)
        pa.messages.append(Message.from_plain_bits_str(self.BITS))
        pa.to_xml_file(filename, decoders=[], participants=[], write_bits=True)

        pm = self.form.project_manager
        pm.set_project_folder(self.tmp_dir, ask_for_new_project=False)
        self.form.add_files([filename])
        pm.decodings = self.decoders
        cfc = self.form.compare_frame_controller
        self.assertEqual(cfc.proto_analyzer.num_messages, 1)
        cfc.proto_analyzer.messages[0].decoder = self.decoders[1]
        self.form.save_project()
        self.form.close_project()
        self.assertEqual(cfc.proto_analyzer.num_messages, 0)

        self.make_external(os.path.join(self.tmp_dir, settings.PROJECT_FILE))
        return self.tmp_dir

    def write_fuzzing_profile(self) -> str:
        filename = os.path.join(self.tmp_dir, "profile.fuzz.xml")
        pac = ProtocolAnalyzerContainer()
        message = self.message()
        message.message_type = pac.default_message_type
        pac.messages.append(message)
        pac.to_xml_file(filename, decoders=self.decoders, participants=[])
        self.make_external(filename)
        return filename

    def write_simulator_profile(self) -> str:
        filename = os.path.join(self.tmp_dir, "profile.sim.xml")
        self.form.project_manager.decodings = self.decoders
        self.form.simulator_tab_controller.save_simulator_file(filename)
        self.form.project_manager.load_decodings()
        self.make_external(filename)
        return filename

    def assert_not_run(self, message: Message):
        """
        Showing and using the message does not run the external programs
        """
        self.assertEqual(message.decoder.name, self.NAME)
        self.assertEqual(message.decoded_bits_str, "")
        self.assertEqual(message.encoded_bits_str, "")
        QApplication.instance().processEvents()
        self.run_command.assert_not_called()
        self.assertEqual(
            message.decoding_state, Encoding.ErrorState.EXTERNAL_PROGRAM_NOT_ALLOWED
        )
        self.assertFalse(message.decoder.external_programs_allowed)

    def assert_run(self, message: Message):
        self.assertEqual(message.decoder.name, self.NAME)
        self.assertEqual(message.decoded_bits_str, self.DECODED_BITS)
        self.assertEqual(message.decoding_state, Encoding.ErrorState.SUCCESS)
        self.run_command.assert_any_call(self.decoder, self.BITS)

    def assert_asked_once(self, questions: list, filename: str):
        """
        The user was asked exactly one time and saw what would be run
        """
        self.assertEqual(len(questions), 1)
        self.assertIn(self.NAME, questions[0])
        self.assertIn(self.decoder, questions[0])
        self.assertIn(self.encoder, questions[0])
        self.assertIn(filename, questions[0])

    def test_protocol_file_not_allowed(self):
        filename = self.write_protocol_file()
        questions = self.answer_question(QMessageBox.StandardButton.No)

        self.form.add_files([filename])

        cfc = self.form.compare_frame_controller
        self.assertEqual(cfc.proto_analyzer.num_messages, 1)
        self.assert_not_run(cfc.proto_analyzer.messages[0])
        self.assert_asked_once(questions, filename)

    def test_protocol_file_allowed(self):
        filename = self.write_protocol_file()
        questions = self.answer_question(QMessageBox.StandardButton.Yes)

        self.form.add_files([filename])

        cfc = self.form.compare_frame_controller
        self.assertEqual(cfc.proto_analyzer.num_messages, 1)
        self.assert_run(cfc.proto_analyzer.messages[0])
        self.assert_asked_once(questions, filename)

    def test_project_not_allowed(self):
        project_path = self.write_project()
        project_file = os.path.join(project_path, settings.PROJECT_FILE)
        questions = self.answer_question(QMessageBox.StandardButton.No)

        self.form.project_manager.set_project_folder(
            project_path, ask_for_new_project=False
        )

        cfc = self.form.compare_frame_controller
        self.assertEqual(cfc.proto_analyzer.num_messages, 1)
        self.assert_not_run(cfc.proto_analyzer.messages[0])
        self.assert_asked_once(questions, project_file)

        # The programs are not lost when the project is saved again ...
        self.form.close_project()
        self.run_command.assert_not_called()

        # ... and they are still not run when opening the project the next time
        self.form.project_manager.set_project_folder(
            project_path, ask_for_new_project=False
        )
        self.assertEqual(cfc.proto_analyzer.num_messages, 1)
        message = cfc.proto_analyzer.messages[0]
        self.assert_not_run(message)
        self.assertEqual(len(questions), 2)
        self.assertEqual(len(message.decoder.external_programs), 2)
        self.assertIn("decode.py", message.decoder.external_programs[0])
        self.assertIn("encode.py", message.decoder.external_programs[1])

    def test_project_allowed(self):
        project_path = self.write_project()
        questions = self.answer_question(QMessageBox.StandardButton.Yes)

        self.form.project_manager.set_project_folder(
            project_path, ask_for_new_project=False
        )

        cfc = self.form.compare_frame_controller
        self.assertEqual(cfc.proto_analyzer.num_messages, 1)
        self.assert_run(cfc.proto_analyzer.messages[0])
        self.assert_asked_once(
            questions, os.path.join(project_path, settings.PROJECT_FILE)
        )

    def test_project_is_not_saved_while_asking(self):
        """
        The question is asked while the project is not completely loaded. If the
        autosave timer fires at this time, the project file must stay untouched.
        """
        project_path = self.write_project()
        project_file = os.path.join(project_path, settings.PROJECT_FILE)
        with open(project_file) as f:
            content = f.read()

        def autosave(message_box: QMessageBox):
            self.form.project_save_timer.timeout.emit()
            return QMessageBox.StandardButton.No.value

        patcher = mock.patch.object(QMessageBox, "exec", autosave)
        patcher.start()
        self.addCleanup(patcher.stop)

        self.form.project_manager.set_project_folder(
            project_path, ask_for_new_project=False
        )
        with open(project_file) as f:
            self.assertEqual(f.read(), content)

        # Saving works again when the question was answered
        self.form.save_project()
        with open(project_file) as f:
            self.assertNotEqual(f.read(), content)

    def test_fuzzing_profile_not_allowed(self):
        filename = self.write_fuzzing_profile()
        questions = self.answer_question(QMessageBox.StandardButton.No)

        self.form.add_files([filename])

        pac = self.form.generator_tab_controller.table_model.protocol
        self.assertEqual(pac.num_messages, 1)
        self.assert_not_run(pac.messages[0])
        self.assert_asked_once(questions, filename)

    def test_fuzzing_profile_allowed(self):
        filename = self.write_fuzzing_profile()
        questions = self.answer_question(QMessageBox.StandardButton.Yes)

        self.form.add_files([filename])

        pac = self.form.generator_tab_controller.table_model.protocol
        self.assertEqual(pac.num_messages, 1)
        self.assert_run(pac.messages[0])
        self.assert_asked_once(questions, filename)

    def test_simulator_profile_not_allowed(self):
        filename = self.write_simulator_profile()
        questions = self.answer_question(QMessageBox.StandardButton.No)

        self.form.add_files([filename])

        decoding = self.form.project_manager.decodings[1]
        self.assertEqual(decoding.name, self.NAME)
        message = Message.from_plain_bits_str(self.BITS)
        message.decoder = decoding
        self.assert_not_run(message)
        self.assert_asked_once(questions, filename)

    def test_simulator_profile_allowed(self):
        filename = self.write_simulator_profile()
        questions = self.answer_question(QMessageBox.StandardButton.Yes)

        self.form.add_files([filename])

        decoding = self.form.project_manager.decodings[1]
        self.assertEqual(decoding.name, self.NAME)
        message = Message.from_plain_bits_str(self.BITS)
        message.decoder = decoding
        self.assert_run(message)
        self.assert_asked_once(questions, filename)

    def test_no_question_without_external_programs(self):
        questions = self.answer_question(QMessageBox.StandardButton.No)

        self.form.add_files([get_path_for_data_file("protocol.proto.xml")])

        cfc = self.form.compare_frame_controller
        self.assertGreater(cfc.proto_analyzer.num_messages, 0)
        self.assertEqual(questions, [])
        self.run_command.assert_not_called()

    def __open_decoder_dialog_for_not_allowed_project(self) -> DecoderDialog:
        project_path = self.write_project()
        self.answer_question(QMessageBox.StandardButton.No)
        self.form.project_manager.set_project_folder(
            project_path, ask_for_new_project=False
        )

        self.dialog = DecoderDialog(
            decodings=self.form.compare_frame_controller.decodings,
            signals=[],
            parent=self.form,
            project_manager=self.form.project_manager,
        )
        self.dialog.ui.combobox_decodings.setCurrentIndex(1)
        self.assertEqual(self.dialog.e.name, self.NAME)
        self.dialog.ui.inpt.setText(self.BITS)
        return self.dialog

    def __save_decoding_in_dialog(self, dialog: DecoderDialog):
        def accept_name():
            for widget in QApplication.topLevelWidgets():
                if isinstance(widget, QInputDialog) and widget.isVisible():
                    widget.accept()

        QTimer.singleShot(10, accept_name)
        dialog.saveas()

    def test_decoder_dialog_keeps_decoding_not_allowed(self):
        dialog = self.__open_decoder_dialog_for_not_allowed_project()
        self.assertEqual(dialog.ui.output.text(), "")

        # Editing the chain shows the programs, but does not run them
        dialog.ui.decoderchain.setCurrentRow(0)
        self.assertEqual(dialog.ui.external_decoder.text(), self.decoder)
        dialog.ui.decoderchain.addItem(settings.DECODING_INVERT)
        dialog.decoderchainUpdate()
        self.assertEqual(dialog.ui.output.text(), "")

        # Saving asks again (answer is still no), so the saved decoding is not run
        self.__save_decoding_in_dialog(dialog)
        self.assertEqual(dialog.ui.output.text(), "")
        self.run_command.assert_not_called()

        decoding = self.form.project_manager.decodings[1]
        self.assertEqual(decoding.name, self.NAME)
        self.assertEqual(len(decoding.get_chain()), 4)
        self.assertFalse(decoding.external_programs_allowed)

    def test_decoder_dialog_allow_when_saving(self):
        dialog = self.__open_decoder_dialog_for_not_allowed_project()
        self.assertEqual(dialog.ui.output.text(), "")
        self.run_command.assert_not_called()

        # The user saves the decoding and allows the programs that are shown to him
        questions = self.answer_question(QMessageBox.StandardButton.Yes)
        self.__save_decoding_in_dialog(dialog)

        self.assertEqual(len(questions), 1)
        self.assertIn(self.decoder, questions[0])
        self.assertEqual(dialog.ui.output.text(), self.DECODED_BITS)
        self.run_command.assert_any_call(self.decoder, self.BITS)
        self.assertTrue(
            self.form.project_manager.decodings[1].external_programs_allowed
        )

        # The messages use the allowed decoding when the dialog is finished
        message = self.form.compare_frame_controller.proto_analyzer.messages[0]
        self.assertFalse(message.decoder.external_programs_allowed)
        self.form.update_decodings()
        self.assert_run(message)

    def test_not_allowed_decoding_is_not_added_to_own_decodings(self):
        """
        Without a project the decodings of the dialog are saved to the decodings
        file of the user. External programs from this file are always run, so a
        decoding that was not allowed must not get there.
        """
        # Do not touch the real decodings file of whoever runs the tests
        patcher = mock.patch.object(
            settings,
            "get_qt_settings_filename",
            return_value=os.path.join(self.tmp_dir, "urh.conf"),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

        own = Encoding(["Own", settings.DECODING_EXTERNAL, self.decoder + ";"])
        self.assertTrue(own.external_programs_allowed)

        self.answer_question(QMessageBox.StandardButton.No)
        self.form.add_files([self.write_simulator_profile()])
        pm = self.form.project_manager
        self.assertIsNone(pm.project_file)
        self.assertFalse(pm.decodings[1].external_programs_allowed)
        pm.decodings.append(own)

        self.dialog = DecoderDialog(
            decodings=pm.decodings, signals=[], parent=self.form, project_manager=pm
        )
        self.dialog.save_to_file()
        self.form.update_decodings()
        self.assertTrue(
            os.path.isfile(os.path.join(self.tmp_dir, settings.DECODINGS_FILE))
        )

        # The own decoding of the user is run like before
        self.assertEqual([d.name for d in pm.decodings], [self.decoders[0].name, "Own"])
        self.assertTrue(pm.decodings[1].external_programs_allowed)
        self.run_command.assert_not_called()
        pm.decodings[1].decode(Encoding.str2bit(self.BITS))
        self.run_command.assert_called_once()

    def test_question(self):
        """
        The real message box: untrusted text is not interpreted, default answer is no
        """
        decoding = Encoding(
            [
                "<b>Extern</b>",
                settings.DECODING_EXTERNAL,
                "decoder -a\n\n\n<h1>fine</h1>;encoder -b",
            ]
        )
        decoding.external_programs_allowed = False
        seen = []

        def click(button):
            for widget in QApplication.topLevelWidgets():
                if isinstance(widget, QMessageBox) and widget.isVisible():
                    seen.append((widget.textFormat(), widget.text()))
                    if button is None:
                        widget.defaultButton().click()
                    else:
                        widget.button(button).click()

        pm = self.form.project_manager
        QTimer.singleShot(10, lambda: click(None))
        self.assertFalse(pm.confirm_external_programs([decoding], "some\n.file"))
        self.assertFalse(decoding.external_programs_allowed)
        self.assertEqual(len(seen), 1)
        text_format, text = seen[0]
        self.assertEqual(text_format, Qt.TextFormat.PlainText)
        self.assertIn("some\\n.file", text)
        self.assertIn("\n<b>Extern</b>: decoder -a\\n\\n\\n<h1>fine</h1>\n", text)
        self.assertIn("\n<b>Extern</b>: encoder -b\n", text)

        QTimer.singleShot(10, lambda: click(QMessageBox.StandardButton.Yes))
        self.assertTrue(pm.confirm_external_programs([decoding], "some.file"))
        self.assertTrue(decoding.external_programs_allowed)
        self.assertEqual(len(seen), 2)

        # Nothing to ask anymore
        self.assertFalse(pm.confirm_external_programs([decoding], "some.file"))
        self.assertEqual(len(seen), 2)
