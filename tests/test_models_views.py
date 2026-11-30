from unittest import mock

from PyQt6.QtCore import QLocale, QMimeData, QPoint, Qt
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtCore import QEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QComboBox

from tests.QtTestCase import QtTestCase
from urh.controller.dialogs.ProtocolLabelDialog import ProtocolLabelDialog
from urh.ui.KillerDoubleSpinBox import KillerDoubleSpinBox


class TestModelsViews(QtTestCase):
    def __get_label_dialog(self, names):
        self.add_signal_to_form("esaver.complex16s")
        self.form.ui.tabWidget.setCurrentIndex(1)
        cfc = self.form.compare_frame_controller
        for i in range(len(names)):
            cfc.add_protocol_label(8 * i, 8 * i + 7, 0, 0, edit_label_name=False)
        message = cfc.proto_analyzer.messages[0]
        for label, name in zip(message.message_type, names):
            label.name = name

        self.dialog = ProtocolLabelDialog(message=message, viewtype=0, parent=cfc)
        self.dialog.show()
        QApplication.processEvents()
        return message.message_type, self.dialog.ui.tblViewProtoLabels

    def test_own_label_name_survives_editor(self):
        names = ["my counter", "payload A", "payload B"]
        message_type, view = self.__get_label_dialog(names)
        model = view.model()

        def click(row):
            QTest.mouseClick(
                view.viewport(),
                Qt.MouseButton.LeftButton,
                pos=view.visualRect(model.index(row, 0)).center(),
            )
            QApplication.processEvents()

        # Open the editor of a name and leave it without typing
        click(0)
        click(2)
        editors = [e for e in view.viewport().findChildren(QComboBox) if e.isVisible()]
        self.assertGreater(len(editors), 0)
        self.assertEqual(editors[-1].currentText(), "payload B")
        QTest.keyClick(editors[-1], Qt.Key.Key_Return)
        QApplication.processEvents()
        self.assertEqual([label.name for label in message_type], names)

    def test_delete_selected_row_of_label_dialog(self):
        message_type, view = self.__get_label_dialog(["a", "b", "c", "d", "e", "f"])
        # All cells of the second row are selected
        view.selectRow(1)
        self.assertGreater(len(view.selectedIndexes()), 1)
        view.delete_action.trigger()
        self.assertEqual([lbl.name for lbl in message_type], ["a", "c", "d", "e", "f"])

    def test_delete_labels_that_are_not_adjacent(self):
        self.add_signal_to_form("esaver.complex16s")
        self.form.ui.tabWidget.setCurrentIndex(1)
        cfc = self.form.compare_frame_controller
        for i in range(4):
            cfc.add_protocol_label(8 * i, 8 * i + 7, 0, 0, edit_label_name=False)
        labels = cfc.proto_analyzer.messages[0].message_type
        names = [label.name for label in labels]

        view = cfc.ui.tblLabelValues
        model = view.model()
        selection = view.selectionModel()
        for row in (0, 3):
            selection.select(
                model.index(row, 0),
                selection.SelectionFlag.Select | selection.SelectionFlag.Rows,
            )
        view.delete_rows()
        self.assertEqual([label.name for label in labels], names[1:3])

    def test_generator_clear_undo_redo_undo(self):
        self.add_signal_to_form("esaver.complex16s")
        self.add_signal_to_generator(0)
        generator = self.form.generator_tab_controller
        protocol = generator.table_model.protocol
        num_messages = protocol.num_messages
        self.assertGreater(num_messages, 0)

        generator.ui.tableMessages.context_menu_pos = QPoint(30, 30)
        generator.ui.tableMessages.on_clear_action_triggered()
        self.assertEqual(protocol.num_messages, 0)
        undo_stack = generator.table_model.undo_stack
        undo_stack.undo()
        self.assertEqual(protocol.num_messages, num_messages)
        undo_stack.redo()
        self.assertEqual(protocol.num_messages, 0)
        undo_stack.undo()
        self.assertEqual(protocol.num_messages, num_messages)

    def test_undo_of_parameter_change_keeps_messages(self):
        self.add_signal_to_form("esaver.complex16s")
        frame = self.form.signal_tab_controller.signal_frames[0]
        protocol = frame.proto_analyzer
        self.assertGreater(protocol.num_messages, 0)
        message_types = [message.message_type for message in protocol.messages]

        frame.ui.spinBoxTolerance.setValue(frame.ui.spinBoxTolerance.value() + 1)
        frame.ui.spinBoxTolerance.editingFinished.emit()
        frame.undo_stack.undo()
        # The messages must still use the same message type objects and no copies,
        # otherwise new labels do not show up for them
        self.assertEqual(len(protocol.messages), len(message_types))
        for message, message_type in zip(protocol.messages, message_types):
            self.assertIs(message.message_type, message_type)

    def test_text_drop_on_protocol_tree(self):
        self.add_signal_to_form("esaver.complex16s")
        model = self.form.compare_frame_controller.proto_tree_model
        for text in ("/home/user/file.complex", "2024/01/05"):
            mime_data = QMimeData()
            mime_data.setText(text)
            # Text of another application is no item of the tree: must not raise
            self.assertFalse(
                model.dropMimeData(
                    mime_data, Qt.DropAction.MoveAction, 0, 0, model.index(0, 0)
                ),
                msg=text,
            )

    def test_delete_fuzzing_label_without_item(self):
        view = self.form.generator_tab_controller.ui.listViewProtoLabels
        # Position in the free area of the list: there is no label to delete
        view.context_menu_pos = QPoint(5, view.viewport().height() - 2)
        self.assertFalse(view.indexAt(view.context_menu_pos).isValid())
        with mock.patch.object(view.model(), "delete_label_at") as delete_mock:
            view.on_delete_action_triggered()
            delete_mock.assert_not_called()

    def test_mark_reference_message_without_selection(self):
        self.add_signal_to_form("esaver.complex16s")
        view = self.form.compare_frame_controller.ui.tblViewProtocol
        view.clearSelection()
        view.context_menu_pos = None
        refindex = view.model().refindex
        view.set_ref_message()  # must not raise
        self.assertEqual(view.model().refindex, refindex)

    def test_key_release_is_no_key_press(self):
        self.form.show()
        self.add_signal_to_form("esaver.complex16s")
        QApplication.processEvents()
        view = self.form.signal_tab_controller.signal_frames[0].ui.gvSignal
        view.zoom(8, zoom_to_mouse_cursor=False)
        QApplication.processEvents()
        scroll_bar = view.horizontalScrollBar()
        scroll_bar.setValue(scroll_bar.maximum() // 2)
        value = scroll_bar.value()

        release = QKeyEvent(
            QEvent.Type.KeyRelease, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier
        )
        view.keyReleaseEvent(release)
        self.assertEqual(scroll_bar.value(), value)

    def test_spin_box_accepts_both_decimal_separators(self):
        old_locale = QLocale()
        try:
            for locale in (
                QLocale(QLocale.Language.English, QLocale.Country.UnitedStates),
                QLocale(QLocale.Language.German, QLocale.Country.Germany),
            ):
                QLocale.setDefault(locale)
                spin_box = KillerDoubleSpinBox()
                spin_box.setDecimals(3)
                spin_box.setRange(0.001, 1e12)
                for text in ("868.3M", "868,3M"):
                    self.assertAlmostEqual(
                        spin_box.valueFromText(text),
                        868.3e6,
                        msg="{} {}".format(locale.name(), text),
                    )
                self.assertAlmostEqual(spin_box.valueFromText("2K"), 2000)
        finally:
            QLocale.setDefault(old_locale)

    def test_non_ascii_char_in_generator(self):
        self.add_signal_to_form("esaver.complex16s")
        self.add_signal_to_generator(0)
        generator = self.form.generator_tab_controller
        generator.ui.cbViewType.setCurrentIndex(2)  # ASCII
        model = generator.table_model
        self.assertEqual(model.proto_view, 2)
        bits = model.protocol.messages[0].plain_bits_str
        # A char that does not fit into a byte is rejected without changing bits
        self.assertFalse(
            model.setData(model.index(0, 0), "€", Qt.ItemDataRole.EditRole)
        )
        self.assertEqual(model.protocol.messages[0].plain_bits_str, bits)
        self.assertTrue(model.setData(model.index(0, 0), "A", Qt.ItemDataRole.EditRole))
        self.assertEqual(model.protocol.messages[0].plain_bits_str[:8], "01000001")
