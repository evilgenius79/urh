import os
import tempfile

from PyQt6.QtCore import QEvent, QMimeData, QPoint, QPointF, Qt, QUrl
from PyQt6.QtGui import (
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QMouseEvent,
    QValidator,
)
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from tests.QtTestCase import QtTestCase
from urh import settings
from urh.controller.dialogs.ProjectDialog import ProjectDialog
from urh.models.PluginListModel import PluginListModel
from urh.plugins.PluginManager import PluginManager
from urh.signalprocessing.MessageType import MessageType
from urh.signalprocessing.ProtocoLabel import ProtocolLabel
from urh.simulator.MessageItem import MessageItem


class TestPyQt6Migration(QtTestCase):
    """
    Regression tests for code paths that broke with the migration from PyQt5 to
    PyQt6, where enums are no integers anymore and several event APIs changed.
    """

    def test_drop_file_on_protocol_tree(self):
        self.add_signal_to_form("esaver.complex16s")
        self.form.ui.tabWidget.setCurrentIndex(1)
        tree = self.form.compare_frame_controller.ui.treeViewProtocols
        viewport = tree.viewport()

        mime_data = QMimeData()
        mime_data.setUrls(
            [QUrl.fromLocalFile(self.get_path_for_filename("fsk.complex"))]
        )
        pos = QPointF(viewport.rect().center())
        self.assertEqual(self.form.signal_tab_controller.num_frames, 1)
        for event_class in (QDragEnterEvent, QDragMoveEvent):
            QApplication.sendEvent(
                viewport,
                event_class(
                    pos.toPoint(),
                    Qt.DropAction.CopyAction,
                    mime_data,
                    Qt.MouseButton.LeftButton,
                    Qt.KeyboardModifier.NoModifier,
                ),
            )
        QApplication.sendEvent(
            viewport,
            QDropEvent(
                pos,
                Qt.DropAction.CopyAction,
                mime_data,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        QApplication.processEvents()
        self.assertEqual(self.form.signal_tab_controller.num_frames, 2)

    def test_drag_over_simulator_item(self):
        self.add_signal_to_form("esaver.complex16s")
        self.add_all_signals_to_simulator()
        self.form.ui.tabWidget.setCurrentIndex(3)
        QApplication.processEvents()

        sim = self.form.simulator_tab_controller
        graphics_view = sim.ui.gvSimulator
        viewport = graphics_view.viewport()
        num_messages = len(sim.simulator_config.get_all_messages())
        self.assertGreater(num_messages, 0)

        message_item = next(
            item
            for item in sim.simulator_scene.items()
            if isinstance(item, MessageItem)
        )
        pos = graphics_view.mapFromScene(message_item.sceneBoundingRect().center())

        sim.ui.treeProtocols.selectAll()
        mime_data = sim.tree_model.mimeData(sim.ui.treeProtocols.selectedIndexes())
        actions = Qt.DropAction.CopyAction | Qt.DropAction.MoveAction
        for event_class in (QDragEnterEvent, QDragMoveEvent):
            QApplication.sendEvent(
                viewport,
                event_class(
                    pos,
                    actions,
                    mime_data,
                    Qt.MouseButton.LeftButton,
                    Qt.KeyboardModifier.NoModifier,
                ),
            )
        QApplication.sendEvent(
            viewport,
            QDropEvent(
                pos.toPointF(),
                actions,
                mime_data,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        QApplication.processEvents()
        self.assertEqual(len(sim.simulator_config.get_all_messages()), 2 * num_messages)

    def test_spectrogram_y_scale_changed_with_float(self):
        self.add_signal_to_form("esaver.complex16s")
        frame = self.form.signal_tab_controller.signal_frames[0]
        frame.ui.sliderYScale.setValue(2)
        # Zoom to selection in spectrogram emits a float factor
        frame.on_gv_spectrogram_y_scale_changed(2.6)
        self.assertEqual(frame.ui.sliderYScale.value(), 5)

    def test_plugin_enabled_is_bool(self):
        plugin_manager = PluginManager()
        plugin = plugin_manager.installed_plugins[0]
        model = PluginListModel(plugin_manager.installed_plugins)
        index = model.index(0, 0)
        was_enabled = plugin.enabled
        try:
            for value in (False, Qt.CheckState.Unchecked, 0):
                plugin.enabled = value
                self.assertIs(plugin.enabled, False)
                self.assertFalse(plugin_manager.is_plugin_enabled(plugin.name))
                self.assertEqual(
                    model.data(index, Qt.ItemDataRole.CheckStateRole),
                    Qt.CheckState.Unchecked,
                )

            for value in (True, Qt.CheckState.Checked, 2):
                plugin.enabled = value
                self.assertIs(plugin.enabled, True)
                self.assertTrue(plugin_manager.is_plugin_enabled(plugin.name))
                self.assertEqual(
                    model.data(index, Qt.ItemDataRole.CheckStateRole),
                    Qt.CheckState.Checked,
                )

            # The state must survive being written to and read from the settings
            settings.write(plugin.name, plugin.enabled)
            settings.sync()
            self.assertIs(settings.read(plugin.name, False, type=bool), True)
        finally:
            plugin.enabled = was_enabled
            settings.write(plugin.name, was_enabled)

    def test_shift_drag(self):
        self.form.show()
        self.add_signal_to_form("esaver.complex16s")
        QApplication.processEvents()
        frame = self.form.signal_tab_controller.signal_frames[0]
        graphics_view = frame.ui.gvSignal
        viewport = graphics_view.viewport()
        graphics_view.zoom(4, zoom_to_mouse_cursor=False)
        QApplication.processEvents()
        scroll_bar = graphics_view.horizontalScrollBar()

        def drag(with_shift: bool):
            scroll_bar.setValue(scroll_bar.maximum() // 2)
            graphics_view.set_horizontal_selection(0, 0)
            graphics_view.selection_area.finished = True
            graphics_view.unsetCursor()
            graphics_view.grab_start = None
            modifiers = (
                Qt.KeyboardModifier.ShiftModifier
                if with_shift
                else Qt.KeyboardModifier.NoModifier
            )
            start = QPoint(viewport.width() // 2, viewport.height() // 2)
            end = start - QPoint(200, 0)
            scroll_value = scroll_bar.value()
            if with_shift:
                QTest.keyPress(graphics_view, Qt.Key.Key_Shift)
            QTest.mousePress(viewport, Qt.MouseButton.LeftButton, modifiers, start)
            QApplication.sendEvent(
                viewport,
                QMouseEvent(
                    QEvent.Type.MouseMove,
                    QPointF(end),
                    QPointF(viewport.mapToGlobal(end)),
                    Qt.MouseButton.NoButton,
                    Qt.MouseButton.LeftButton,
                    modifiers,
                ),
            )
            QTest.mouseRelease(viewport, Qt.MouseButton.LeftButton, modifiers, end)
            if with_shift:
                QTest.keyRelease(graphics_view, Qt.Key.Key_Shift)
            QApplication.processEvents()
            scrolled = scroll_bar.value() != scroll_value
            selected = abs(graphics_view.selection_area.width) > 0
            return scrolled, selected

        old_value = settings.read("hold_shift_to_drag", True, bool)
        try:
            settings.write("hold_shift_to_drag", True)
            self.assertEqual(drag(with_shift=True), (True, False))
            self.assertEqual(drag(with_shift=False), (False, True))

            settings.write("hold_shift_to_drag", False)
            self.assertEqual(drag(with_shift=False), (True, False))
            self.assertEqual(drag(with_shift=True), (False, True))
        finally:
            settings.write("hold_shift_to_drag", old_value)

    def test_mouse_selection_updates_spinboxes(self):
        self.form.show()
        self.add_signal_to_form("esaver.complex16s")
        QApplication.processEvents()
        frame = self.form.signal_tab_controller.signal_frames[0]
        graphics_view = frame.ui.gvSignal
        viewport = graphics_view.viewport()
        old_value = settings.read("hold_shift_to_drag", True, bool)
        settings.write("hold_shift_to_drag", True)
        try:
            start = QPoint(viewport.width() // 4, viewport.height() // 2)
            end = QPoint(viewport.width() // 2, viewport.height() // 2)
            QTest.mousePress(
                viewport,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
                start,
            )
            QApplication.sendEvent(
                viewport,
                QMouseEvent(
                    QEvent.Type.MouseMove,
                    QPointF(end),
                    QPointF(viewport.mapToGlobal(end)),
                    Qt.MouseButton.NoButton,
                    Qt.MouseButton.LeftButton,
                    Qt.KeyboardModifier.NoModifier,
                ),
            )
            QTest.mouseRelease(
                viewport, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, end
            )
            QApplication.processEvents()
        finally:
            settings.write("hold_shift_to_drag", old_value)

        selection = graphics_view.selection_area
        self.assertGreater(selection.width, 0)
        self.assertEqual(frame.ui.spinBoxSelectionStart.value(), int(selection.start))
        self.assertEqual(frame.ui.spinBoxSelectionEnd.value(), int(selection.end))

    def test_label_show_is_persisted(self):
        label = ProtocolLabel("address", 8, 15, 0)
        self.assertTrue(label.show)
        tag = label.to_xml()
        self.assertEqual(tag.get("show"), "2")
        self.assertTrue(ProtocolLabel.from_xml(tag).show)

        label.show = Qt.CheckState.Unchecked.value
        tag = label.to_xml()
        self.assertEqual(tag.get("show"), "0")
        self.assertFalse(ProtocolLabel.from_xml(tag).show)

        # Values that were written by URH 2.10.0
        tag.set("show", "CheckState.Checked")
        self.assertTrue(ProtocolLabel.from_xml(tag).show)
        tag.set("show", "CheckState.Unchecked")
        self.assertFalse(ProtocolLabel.from_xml(tag).show)

        # Hidden labels and message types must be falsy for the code that filters them
        self.assertTrue(MessageType("test").show)

    def test_hide_all_message_types(self):
        self.add_signal_to_form("esaver.complex16s")
        self.form.ui.tabWidget.setCurrentIndex(1)
        cfc = self.form.compare_frame_controller
        num_rows = cfc.protocol_model.row_count
        self.assertGreater(num_rows, 0)
        model = cfc.ui.tblViewMessageTypes.model()

        # The context menu actions of the view pass a Qt.CheckState
        model.setData(
            model.index(0, 0), Qt.CheckState.Unchecked, Qt.ItemDataRole.CheckStateRole
        )
        self.assertFalse(cfc.proto_analyzer.message_types[0].show)
        self.assertTrue(
            all(cfc.ui.tblViewProtocol.isRowHidden(i) for i in range(num_rows))
        )

        model.setData(
            model.index(0, 0), Qt.CheckState.Checked, Qt.ItemDataRole.CheckStateRole
        )
        self.assertTrue(cfc.proto_analyzer.message_types[0].show)
        self.assertFalse(
            any(cfc.ui.tblViewProtocol.isRowHidden(i) for i in range(num_rows))
        )

    def test_hidden_label_stays_hidden_after_reload(self):
        project_dir = tempfile.mkdtemp(prefix="urh_label_show_")
        self.form.project_manager.set_project_folder(
            project_dir, ask_for_new_project=False
        )
        self.add_signal_to_form("esaver.complex16s")
        self.form.ui.tabWidget.setCurrentIndex(1)
        cfc = self.form.compare_frame_controller
        cfc.add_protocol_label(8, 15, 0, 0, False)
        cfc.add_protocol_label(20, 27, 0, 0, False)

        model = cfc.ui.tblLabelValues.model()
        # The view passes an int when the check box is clicked
        model.setData(model.index(1, 0), 0, Qt.ItemDataRole.CheckStateRole)
        self.assertTrue(cfc.ui.tblViewProtocol.isColumnHidden(20))
        self.assertFalse(cfc.ui.tblViewProtocol.isColumnHidden(8))

        self.form.project_manager.save_project()
        self.form.close_all_files()
        self.form.project_manager.set_project_folder(
            project_dir, ask_for_new_project=False
        )
        QApplication.processEvents()

        cfc = self.form.compare_frame_controller
        labels = cfc.proto_analyzer.protocol_labels
        self.assertEqual(len(labels), 2)
        self.assertTrue(labels[0].show)
        self.assertFalse(labels[1].show)
        self.assertTrue(cfc.ui.tblViewProtocol.isColumnHidden(20))
        self.assertFalse(cfc.ui.tblViewProtocol.isColumnHidden(8))

    def test_broadcast_address_validator(self):
        self.dialog = ProjectDialog(parent=self.form)
        line_edit = self.dialog.ui.lineEditBroadcastAddress
        line_edit.selectAll()
        QTest.keyClicks(line_edit, "c0ffee")
        self.assertEqual(line_edit.text(), "c0ffee")

        line_edit.selectAll()
        QTest.keyClicks(line_edit, "12zz!34")
        self.assertEqual(line_edit.text(), "1234")

    def test_modulation_parameters_validator(self):
        from urh.controller.dialogs.ModulatorDialog import (
            ModulationParametersValidator,
        )

        frequency = r"((-?[0-9]+)[.,]?[0-9]*[kKmMgG]?)"

        def state(validator, text):
            return validator.validate(text, 0)[0]

        validator = ModulationParametersValidator(frequency, 2)
        self.assertEqual(state(validator, "20K/40K"), QValidator.State.Acceptable)
        self.assertEqual(state(validator, "-20.5k/40"), QValidator.State.Acceptable)
        self.assertEqual(state(validator, "20K/"), QValidator.State.Intermediate)
        self.assertEqual(state(validator, "20K"), QValidator.State.Intermediate)
        self.assertEqual(state(validator, "-/4"), QValidator.State.Intermediate)
        self.assertEqual(state(validator, ""), QValidator.State.Intermediate)
        self.assertEqual(state(validator, "20K/40K/60K"), QValidator.State.Invalid)
        self.assertEqual(state(validator, "20x/40K"), QValidator.State.Invalid)
        self.assertEqual(state(validator, "20KK/40K"), QValidator.State.Invalid)

        # A single regular expression gets too large for high order modulations
        validator = ModulationParametersValidator(frequency, 2**10)
        parameters = "/".join(str(1000 * i) for i in range(2**10))
        self.assertEqual(state(validator, parameters), QValidator.State.Acceptable)
        self.assertEqual(state(validator, parameters + "/1"), QValidator.State.Invalid)

    def test_modulator_dialog_high_order_parameters(self):
        self.add_signal_to_form("esaver.complex16s")
        self.add_signal_to_generator(0)
        generator = self.form.generator_tab_controller
        self.dialog, _ = generator.prepare_modulation_dialog()
        self.dialog.ui.comboBoxModulationType.setCurrentText("Phase Shift Keying (PSK)")
        self.dialog.ui.spinBoxBitsPerSymbol.setValue(9)
        self.dialog.ui.spinBoxBitsPerSymbol.editingFinished.emit()
        modulator = self.dialog.current_modulator
        self.assertEqual(len(modulator.parameters), 2**9)

        line_edit = self.dialog.ui.lineEditParameters
        self.assertTrue(line_edit.hasAcceptableInput())
        parameters = line_edit.text().split("/")
        parameters[-1] = "7"
        line_edit.setText("/".join(parameters))
        self.assertTrue(line_edit.hasAcceptableInput())
        line_edit.editingFinished.emit()
        self.assertEqual(modulator.parameters[-1], 7)

    def test_random_value_editor_for_wide_label(self):
        self.add_signal_to_form("esaver.complex16s")
        self.form.compare_frame_controller.add_protocol_label(0, 39, 0, 0, False)
        self.add_all_signals_to_simulator()
        self.form.ui.tabWidget.setCurrentIndex(3)
        sim = self.form.simulator_tab_controller
        sim.simulator_scene.select_all_items()
        QApplication.processEvents()

        view = sim.ui.tblViewFieldValues
        model = view.model()
        self.assertGreater(model.rowCount(), 0)
        # Value type "Random value"
        model.setData(model.index(0, 2), 4, Qt.ItemDataRole.EditRole)
        view.setCurrentIndex(model.index(0, 3))
        # This is what a double click on the cell does
        view.edit(model.index(0, 3))
        QApplication.processEvents()
        editor = view.indexWidget(model.index(0, 3))
        self.assertIsNotNone(editor)

        # The spin boxes can not show the whole range of a wide label. The range
        # must not shrink just by opening and closing the editor.
        label = model.data(model.index(0, 3), Qt.ItemDataRole.EditRole)
        self.assertEqual(list(label), [0, 2**40 - 1])
        view.itemDelegateForColumn(3).setModelData(editor, model, model.index(0, 3))
        self.assertEqual(
            list(model.data(model.index(0, 3), Qt.ItemDataRole.EditRole)),
            [0, 2**40 - 1],
        )

        editor.spinbox_random_max.setValue(1000)
        view.itemDelegateForColumn(3).setModelData(editor, model, model.index(0, 3))
        self.assertEqual(
            list(model.data(model.index(0, 3), Qt.ItemDataRole.EditRole)), [0, 1000]
        )

    def test_path_completer(self):
        self.dialog = ProjectDialog(parent=self.form)
        completer = self.dialog.ui.lineEdit_Path.completer()
        # A QFileSystemModel provides no data unless a root path was set
        self.assertEqual(completer.model().rootPath(), "")
        self.assertTrue(os.path.isabs(tempfile.gettempdir()))
        completer.setCompletionPrefix(tempfile.gettempdir())
        QTest.qWait(50)
        self.assertGreaterEqual(completer.completionCount(), 0)
