import os
import shutil
import tempfile

from PyQt6.QtCore import QPoint
from PyQt6.QtWidgets import QApplication

from tests.QtTestCase import QtTestCase
from tests.utils_testing import get_path_for_data_file
from urh.signalprocessing.Signal import Signal


class TestControllersFixes(QtTestCase):
    def __create_project(self, names) -> str:
        directory = tempfile.mkdtemp(prefix="urh_project_")
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        for name in names:
            shutil.copy(get_path_for_data_file(name), directory)
        self.form.project_manager.set_project_folder(
            directory, ask_for_new_project=False
        )
        self.form.add_files([os.path.join(directory, name) for name in names])
        QApplication.processEvents()
        return directory

    def __get_groups(self):
        cfc = self.form.compare_frame_controller
        return [(g.name, [p.name for p in g.all_protocols]) for g in cfc.groups]

    def test_save_project_with_new_group(self):
        names = ["ask.complex", "fsk.complex", "enocean.complex"]
        directory = self.__create_project(names)
        cfc = self.form.compare_frame_controller
        cfc.add_protocol_label(0, 7, 0, 0, edit_label_name=False)
        self.form.save_project()
        project_file = self.form.project_manager.project_file
        size = os.path.getsize(project_file)

        tree = cfc.ui.treeViewProtocols
        tree.context_menu_pos = QPoint(5, 5)
        menu = tree.create_context_menu()
        next(a for a in menu.actions() if a.text() == "Create a new group").trigger()
        self.assertEqual(len(cfc.groups), 2)

        # This raised a KeyError after the project file was emptied
        self.form.save_project()
        self.assertGreaterEqual(os.path.getsize(project_file), size)

        self.form.close_all_files()
        self.form.project_manager.set_project_folder(
            directory, ask_for_new_project=False
        )
        QApplication.processEvents()
        self.assertEqual(self.form.signal_tab_controller.num_frames, 3)
        cfc = self.form.compare_frame_controller
        self.assertEqual(len(cfc.proto_analyzer.message_types[0]), 1)

    def test_groups_are_saved_after_deleting_a_group(self):
        directory = self.__create_project(
            ["ask.complex", "fsk.complex", "enocean.complex"]
        )
        cfc = self.form.compare_frame_controller
        tree_model = cfc.proto_tree_model
        tree_model.addGroup("G1")
        tree_model.update()
        tree_model.addGroup("G2")
        tree_model.update()
        tree_model.move_to_group([tree_model.rootItem.child(0).child(1)], 1)
        tree_model.move_to_group([tree_model.rootItem.child(0).child(1)], 2)
        self.form.save_project()

        tree_model.delete_group(tree_model.rootItem.child(1))
        QApplication.processEvents()
        groups = self.__get_groups()
        self.form.close_project()
        self.form.project_manager.set_project_folder(
            directory, ask_for_new_project=False
        )
        QApplication.processEvents()
        self.assertEqual(self.__get_groups(), groups)

    def test_close_signal_in_writeable_mode(self):
        self.__create_project(["fsk.complex", "enocean.complex"])
        cfc = self.form.compare_frame_controller
        cfc.ui.tblViewProtocol.writeable_changed.emit(True)
        frame = self.form.signal_tab_controller.signal_frames[0]
        self.form.close_signal_frame(frame)
        QApplication.processEvents()
        self.assertEqual(
            [name for _, names in self.__get_groups() for name in names], ["enocean"]
        )
        cfc.ui.tblViewProtocol.writeable_changed.emit(False)
        self.form.save_project()  # must not raise

    def test_unsaved_work_is_saved_when_switching_project(self):
        directory = self.__create_project(["fsk.complex"])
        other_directory = tempfile.mkdtemp(prefix="urh_other_project_")
        self.addCleanup(shutil.rmtree, other_directory, ignore_errors=True)

        self.form.compare_frame_controller.add_protocol_label(
            0, 7, 0, 0, edit_label_name=False
        )
        project_manager = self.form.project_manager
        project_manager.set_project_folder(other_directory, ask_for_new_project=False)
        project_manager.set_project_folder(directory, ask_for_new_project=False)
        QApplication.processEvents()
        cfc = self.form.compare_frame_controller
        self.assertEqual(len(cfc.proto_analyzer.message_types[0]), 1)

    def test_signal_without_project_entry(self):
        directory = self.__create_project(["fsk.complex"])
        self.form.save_project()
        project_manager = self.form.project_manager

        known = Signal(os.path.join(directory, "fsk.complex"), "known")
        self.assertTrue(project_manager.read_project_file_for_signal(known))

        # A signal that is not part of the project has no entry, so that
        # automatic detection of its parameters is not skipped
        shutil.copy(get_path_for_data_file("ask.complex"), directory)
        other = Signal(os.path.join(directory, "ask.complex"), "other")
        self.assertFalse(project_manager.read_project_file_for_signal(other))

    def test_modulated_samples_with_bits_per_symbol(self):
        self.add_signal_to_form("esaver.complex16s")
        self.add_signal_to_generator(0)
        generator = self.form.generator_tab_controller
        modulator = generator.modulators[0]
        messages = generator.table_model.protocol.messages

        for bits_per_symbol in (1, 2, 4):
            modulator.bits_per_symbol = bits_per_symbol
            expected = sum(
                len(modulator.modulate(msg.encoded_bits, pause=msg.pause, start=0))
                for msg in messages
            )
            self.assertEqual(generator.total_modulated_samples, expected)

    def test_focus_out_does_not_change_parameters(self):
        self.add_signal_to_form("esaver.complex16s")
        frame = self.form.signal_tab_controller.signal_frames[0]
        frame.signal.center = 0.12426373
        frame.signal.noise_threshold_relative = 0.00781298
        frame.refresh_signal_information(block=True)
        undo_count = frame.undo_stack.count()

        # Leaving a spin box without editing also emits editingFinished
        frame.ui.spinBoxCenterOffset.editingFinished.emit()
        frame.ui.spinBoxNoiseTreshold.editingFinished.emit()
        self.assertEqual(frame.signal.center, 0.12426373)
        self.assertAlmostEqual(frame.signal.noise_threshold_relative, 0.00781298)
        self.assertEqual(frame.undo_stack.count(), undo_count)

        frame.ui.spinBoxCenterOffset.setValue(0.2)
        frame.ui.spinBoxCenterOffset.editingFinished.emit()
        self.assertAlmostEqual(frame.signal.center, 0.2)
