import copy
import os
import shutil
import tempfile
from unittest import mock

from PyQt6.QtCore import QPoint, Qt, QModelIndex
from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QContextMenuEvent, QColor, QPalette
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMenu

from tests.QtTestCase import QtTestCase
from urh import settings
from urh.controller.CompareFrameController import CompareFrameController
from urh.controller.MainController import MainController
from urh.signalprocessing.FieldType import FieldType
from urh.ui.views.LabelValueTableView import LabelValueTableView
from urh.util import util
from urh.util.Errors import Errors


class TestAnalysisTabGUI(QtTestCase):
    def setUp(self):
        super().setUp()
        self.add_signal_to_form("two_participants.complex16s")
        assert isinstance(self.form, MainController)
        self.cfc = self.form.compare_frame_controller  # type: CompareFrameController
        self.form.signal_tab_controller.signal_frames[
            0
        ].ui.spinBoxCenterOffset.setValue(-0.0574)
        self.form.signal_tab_controller.signal_frames[
            0
        ].ui.spinBoxCenterOffset.editingFinished.emit()
        self.form.signal_tab_controller.signal_frames[0].ui.spinBoxTolerance.setValue(
            10
        )
        self.form.signal_tab_controller.signal_frames[
            0
        ].ui.spinBoxTolerance.editingFinished.emit()

    def test_analyze_button_fsk(self):
        assert isinstance(self.cfc, CompareFrameController)
        self.add_signal_to_form("fsk.complex")
        self.cfc.assign_labels_action.setChecked(True)
        self.cfc.assign_message_type_action.setChecked(True)
        self.cfc.assign_participants_action.setChecked(True)
        self.cfc.ui.btnAnalyze.click()
        self.assertTrue(True)

    def test_analyze_button_enocean(self):
        self.add_signal_to_form("enocean.complex")
        w = self.form.signal_tab_controller.signal_frames[1].ui.spinBoxCenterOffset
        w.setValue(0)
        QTest.keyClick(w, Qt.Key.Key_Enter)
        w = self.form.signal_tab_controller.signal_frames[1].ui.spinBoxNoiseTreshold
        w.setValue(0.0111)
        QTest.keyClick(w, Qt.Key.Key_Enter)
        self.cfc.assign_labels_action.setChecked(True)
        self.cfc.assign_message_type_action.setChecked(True)
        self.cfc.assign_participants_action.setChecked(True)
        self.cfc.ui.btnAnalyze.click()
        self.assertTrue(True)

    def test_analyze_button_twice(self):
        # The first analysis yields sync labels of different lengths,
        # the second analysis must cope with them (jopohl/urh#1096)
        hex_messages = ["aa9a{:02x}cafe".format(10 * i) for i in range(10)]
        hex_messages += ["aaa9a{:02x}cafe0".format(22 * i) for i in range(5)]
        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        filename = os.path.join(directory, "analyze_twice.txt")
        with open(filename, "w") as f:
            f.write("\n".join(hex_messages))

        self.form.close_all_files()
        self.form.add_files([filename])
        self.assertEqual(self.cfc.protocol_model.row_count, len(hex_messages))
        self.cfc.assign_labels_action.setChecked(True)

        with mock.patch.object(Errors, "exception") as exception_mock:
            self.cfc.ui.btnAnalyze.click()
            sync_lengths = sorted(
                mt.get_first_label_with_type(FieldType.Function.SYNC).length
                for mt in self.cfc.proto_analyzer.message_types
            )
            self.assertEqual(sync_lengths, [4, 8])

            self.cfc.ui.btnAnalyze.click()

        exception_mock.assert_not_called()
        self.assertEqual(len(self.cfc.proto_analyzer.message_types), 2)

    def test_table_selection(self):
        self.form.ui.tabWidget.setCurrentIndex(1)
        self.cfc.ui.cbProtoView.setCurrentIndex(0)
        self.cfc.ui.tblViewProtocol.selectRow(1)
        QApplication.processEvents()
        self.assertEqual(
            self.cfc.ui.lBitsSelection.text(),
            self.cfc.proto_analyzer.messages[1].plain_bits_str,
        )

        self.cfc.ui.tblViewProtocol.clearSelection()
        QApplication.processEvents()
        self.assertEqual("", self.cfc.ui.lBitsSelection.text())

        self.cfc.ui.tblViewProtocol.select(0, 0, 0, 3)
        QApplication.processEvents()
        self.assertEqual("1010", self.cfc.ui.lBitsSelection.text())
        self.cfc.ui.cbProtoView.setCurrentIndex(1)
        QApplication.processEvents()

        min_row, max_row, start, end = self.cfc.ui.tblViewProtocol.selection_range()
        self.assertEqual(min_row, 0)
        self.assertEqual(max_row, 0)
        self.assertEqual(start, 0)
        self.assertEqual(end, 1)

    def test_search(self):
        search_str = "100110001"
        self.cfc.ui.cbProtoView.setCurrentIndex(0)
        self.cfc.ui.tblViewProtocol.clearSelection()
        self.cfc.ui.lineEditSearch.setText(search_str)
        self.cfc.ui.btnSearchSelectFilter.click()

        selected_now = self.cfc.ui.tblViewProtocol.selectedIndexes()
        self.assertEqual(
            len(self.cfc.ui.tblViewProtocol.selectedIndexes()), len(search_str)
        )

        self.cfc.ui.btnNextSearch.click()
        self.assertNotEqual(selected_now, self.cfc.ui.tblViewProtocol.selectedIndexes())

        self.cfc.ui.btnPrevSearch.click()
        self.assertEqual(selected_now, self.cfc.ui.tblViewProtocol.selectedIndexes())

        self.cfc.select_action.trigger()
        self.assertEqual(self.cfc.ui.btnSearchSelectFilter.text(), "Select all")
        self.cfc.ui.btnSearchSelectFilter.click()
        self.assertGreater(
            len(self.cfc.ui.tblViewProtocol.selectedIndexes()), len(selected_now)
        )

        self.cfc.filter_action.trigger()
        self.assertEqual(self.cfc.ui.btnSearchSelectFilter.text(), "Filter")
        self.cfc.ui.btnSearchSelectFilter.click()
        hidden_rows = [
            i
            for i in range(self.cfc.protocol_model.row_count)
            if self.cfc.ui.tblViewProtocol.isRowHidden(i)
        ]

        self.assertEqual(hidden_rows, [0, 5, 6, 10, 13, 14, 16, 17])

    def test_search_hex(self):
        search_str = "aaaaaaaa"
        self.cfc.ui.cbProtoView.setCurrentIndex(1)
        self.cfc.ui.tblViewProtocol.clearSelection()
        self.cfc.ui.lineEditSearch.setText(search_str)
        self.cfc.ui.btnSearchSelectFilter.click()

        self.assertEqual(self.cfc.ui.lSearchTotal.text(), "18")

    def test_search_without_results(self):
        search_str = "deadbeef42"
        self.cfc.ui.cbProtoView.setCurrentIndex(1)
        self.cfc.ui.tblViewProtocol.clearSelection()
        self.cfc.ui.lineEditSearch.setText(search_str)

        self.assertEqual(
            self.cfc.ui.lineEditSearch.text(), search_str, msg="before search"
        )
        self.cfc.ui.btnSearchSelectFilter.click()
        self.assertEqual(self.cfc.ui.lSearchTotal.text(), "-")
        self.assertEqual(
            self.cfc.ui.lineEditSearch.text(), search_str, msg="after search"
        )

    def test_show_diff(self):
        self.cfc.ui.cbProtoView.setCurrentIndex(0)

        hidden_columns_before = [
            i
            for i in range(self.cfc.protocol_model.col_count)
            if self.cfc.ui.tblViewProtocol.isColumnHidden(i)
        ]
        self.assertEqual(len(hidden_columns_before), 0)

        self.cfc.ui.chkBoxShowOnlyDiffs.click()
        self.assertTrue(self.cfc.ui.cbShowDiffs.isChecked())

        hidden_columns_now = [
            i
            for i in range(self.cfc.protocol_model.col_count)
            if self.cfc.ui.tblViewProtocol.isColumnHidden(i)
        ]

        self.assertNotEqual(hidden_columns_before, hidden_columns_now)

        self.cfc.ui.chkBoxOnlyShowLabelsInProtocol.click()

        hidden_columns_now = [
            i
            for i in range(self.cfc.protocol_model.col_count)
            if self.cfc.ui.tblViewProtocol.isColumnHidden(i)
        ]

        self.assertEqual(len(hidden_columns_now), self.cfc.protocol_model.col_count)

        self.cfc.ui.cbProtoView.setCurrentIndex(1)

        self.assertEqual(self.cfc.protocol_model.refindex, 0)
        self.assertEqual(self.cfc.protocol_model.proto_view, 1)

        self.cfc.ui.cbProtoView.setCurrentIndex(2)

        self.assertEqual(self.cfc.protocol_model.refindex, 0)
        self.assertEqual(self.cfc.protocol_model.proto_view, 2)

    def test_diff_marking(self):
        # Differences must not be marked by color alone,
        # see https://github.com/jopohl/urh/issues/1172
        model = self.cfc.protocol_model
        self.__set_table_palette(base=QColor("white"), text=QColor("black"))

        self.cfc.ui.cbShowDiffs.click()
        self.assertEqual(model.refindex, 0)

        for view in range(3):
            self.cfc.ui.cbProtoView.setCurrentIndex(view)
            self.assertEqual(model.proto_view, view)

            num_diffs, num_equal = 0, 0
            for i in range(model.row_count):
                for j in range(model.col_count):
                    index = model.index(i, j)
                    font = model.data(index, Qt.ItemDataRole.FontRole)
                    color = model.data(index, Qt.ItemDataRole.ForegroundRole)
                    msg = "view {} row {} column {}".format(view, i, j)

                    if i == model.refindex:
                        self.assertFalse(font.bold(), msg=msg)
                        self.assertFalse(font.underline(), msg=msg)
                        self.assertEqual(color, settings.SELECTED_ROW_COLOR, msg=msg)
                    elif j in model.diff_columns[i]:
                        num_diffs += 1
                        self.assertTrue(font.bold(), msg=msg)
                        self.assertTrue(font.underline(), msg=msg)
                        self.assertEqual(color, settings.DIFFERENCE_CELL_COLOR, msg=msg)
                    else:
                        num_equal += 1
                        self.assertFalse(font.bold(), msg=msg)
                        self.assertFalse(font.underline(), msg=msg)
                        self.assertIsNone(color, msg=msg)

            self.assertGreater(num_diffs, 0, msg=str(view))
            self.assertGreater(num_equal, 0, msg=str(view))
            # Asking for the font of a cell must not memorize the cell
            self.assertEqual(len(model.underlined_cells), num_diffs, msg=str(view))

        self.cfc.ui.cbShowDiffs.click()
        self.assertEqual(model.refindex, -1)
        for i in range(model.row_count):
            for j in range(model.col_count):
                index = model.index(i, j)
                font = model.data(index, Qt.ItemDataRole.FontRole)
                self.assertFalse(font.bold())
                self.assertFalse(font.underline())
                self.assertIsNone(model.data(index, Qt.ItemDataRole.ForegroundRole))

    def test_diff_color_follows_table_palette(self):
        model = self.cfc.protocol_model
        table = self.cfc.ui.tblViewProtocol
        self.__set_table_palette(base=QColor("white"), text=QColor("black"))

        self.cfc.ui.cbShowDiffs.click()
        row = min(i for i, columns in model.diff_columns.items() if len(columns) > 0)
        column = min(model.diff_columns[row])
        index = model.index(row, column)
        self.assertEqual(
            model.data(index, Qt.ItemDataRole.ForegroundRole),
            settings.DIFFERENCE_CELL_COLOR,
        )
        table.select(row, column, row, column)
        self.assertEqual(table.selection_range(), (row, row, column, column + 1))

        # Colors of dark theme in urh/main.py
        self.__set_table_palette(base=QColor(56, 60, 74), text=QColor("white"))
        self.assertEqual(
            model.data(index, Qt.ItemDataRole.ForegroundRole),
            settings.DIFFERENCE_CELL_COLOR_DARK_THEME,
        )
        font = model.data(index, Qt.ItemDataRole.FontRole)
        self.assertTrue(font.bold())
        self.assertTrue(font.underline())

        # Only the color is refreshed: selection and reference message are kept
        self.assertEqual(table.selection_range(), (row, row, column, column + 1))
        self.assertEqual(model.refindex, 0)
        self.assertEqual(
            model.data(model.index(0, column), Qt.ItemDataRole.ForegroundRole),
            settings.SELECTED_ROW_COLOR,
        )

        model.update()
        self.assertEqual(
            model.data(index, Qt.ItemDataRole.ForegroundRole),
            settings.DIFFERENCE_CELL_COLOR_DARK_THEME,
        )

        self.__set_table_palette(base=QColor("white"), text=QColor("black"))
        self.assertEqual(
            model.data(index, Qt.ItemDataRole.ForegroundRole),
            settings.DIFFERENCE_CELL_COLOR,
        )

        # The palette the table is painted with counts, not the application palette
        original_palette = QApplication.palette()
        self.addCleanup(QApplication.setPalette, original_palette)
        palette = QPalette(original_palette)
        palette.setColor(QPalette.ColorRole.Base, QColor(56, 60, 74))
        palette.setColor(QPalette.ColorRole.Text, QColor("white"))
        QApplication.setPalette(palette)
        QApplication.processEvents()
        model.update()
        self.assertEqual(
            table.palette().color(QPalette.ColorRole.Base), QColor("white")
        )
        self.assertEqual(
            model.data(index, Qt.ItemDataRole.ForegroundRole),
            settings.DIFFERENCE_CELL_COLOR,
        )

    def __set_table_palette(self, base: QColor, text: QColor):
        table = self.cfc.ui.tblViewProtocol
        palette = table.palette()
        palette.setColor(QPalette.ColorRole.Base, base)
        palette.setColor(QPalette.ColorRole.Text, text)
        table.setPalette(palette)

    def test_add_message_type(self):
        self.assertEqual(len(self.cfc.proto_analyzer.message_types), 1)
        self.cfc.ui.btnAddMessagetype.click()
        self.assertEqual(len(self.cfc.proto_analyzer.message_types), 2)
        self.cfc.message_type_table_model.delete_message_type_at(1)
        self.assertEqual(len(self.cfc.proto_analyzer.message_types), 1)

    def test_create_context_menu(self):
        self.cfc.proto_tree_model.rootItem.child(0).show = False
        QApplication.processEvents()

        self.assertEqual(self.cfc.protocol_model.rowCount(), 0)
        self.cfc.ui.tblViewProtocol.context_menu_pos = QPoint(0, 0)
        QApplication.processEvents()

        menu = self.cfc.ui.tblViewProtocol.create_context_menu()
        texts = [a.text() for a in menu.actions()]
        # Add protocol label should not be there if table is empty
        self.assertFalse(any("label" in text.lower() for text in texts))

    def test_show_in_interpretation(self):
        self.form.ui.tabWidget.setCurrentIndex(1)
        self.assertEqual(self.form.ui.tabWidget.currentIndex(), 1)
        self.cfc.ui.cbProtoView.setCurrentIndex(0)

        self.cfc.ui.tblViewProtocol.selectRow(1)
        min_row, max_row, start, end = self.cfc.ui.tblViewProtocol.selection_range()
        self.cfc.ui.tblViewProtocol.show_interpretation_clicked.emit(
            min_row, start, max_row, end - 1
        )
        self.assertEqual(self.form.ui.tabWidget.currentIndex(), 0)
        self.assertFalse(
            self.form.signal_tab_controller.signal_frames[
                0
            ].ui.gvSignal.selection_area.is_empty
        )

    def test_hide_row(self):
        num_messages = len(self.cfc.proto_analyzer.messages)
        self.form.ui.tabWidget.setCurrentIndex(1)
        self.assertGreater(num_messages, 0)
        self.assertEqual(self.cfc.protocol_model.rowCount(), num_messages)
        self.cfc.ui.tblViewProtocol.hide_rows(0)
        self.assertTrue(self.cfc.ui.tblViewProtocol.isRowHidden(0))
        self.assertEqual(len(self.cfc.protocol_model.hidden_rows), 1)

        for msg in range(1, num_messages):
            self.assertFalse(self.cfc.ui.tblViewProtocol.isRowHidden(msg))

        self.form.ui.tabWidget.setCurrentIndex(2)
        QApplication.processEvents()
        self.form.ui.tabWidget.setCurrentIndex(1)
        QApplication.processEvents()
        self.assertEqual(self.cfc.protocol_model.rowCount(), num_messages)
        self.assertTrue(self.cfc.ui.tblViewProtocol.isRowHidden(0))

        for msg in range(1, num_messages):
            self.assertFalse(self.cfc.ui.tblViewProtocol.isRowHidden(msg))

        self.assertEqual(len(self.cfc.protocol_model.hidden_rows), 1)

    def test_refresh_existing_decodings(self):
        self.assertEqual(
            self.cfc.proto_analyzer.messages[0].decoder, self.cfc.decodings[0]
        )
        decoder = copy.deepcopy(self.cfc.proto_analyzer.messages[0].decoder)
        decoder.chain.append(decoder.code_invert)
        self.cfc.proto_analyzer.messages[0].decoder = decoder
        self.assertNotEqual(
            self.cfc.proto_analyzer.messages[0].decoder, self.cfc.decodings[0]
        )

        self.cfc.refresh_existing_encodings()
        self.assertEqual(
            self.cfc.proto_analyzer.messages[0].decoder, self.cfc.decodings[0]
        )

    def test_get_labels_from_selection(self):
        self.cfc.ui.tblViewProtocol.selectRow(1)
        self.assertEqual(
            len(
                self.cfc.get_labels_from_selection(
                    *self.cfc.ui.tblViewProtocol.selection_range()
                )
            ),
            0,
        )

    def test_refresh_field_types_for_labels(self):
        self.cfc.add_protocol_label(0, 10, 0, 0, edit_label_name=False)
        n = len(self.cfc.field_types)
        self.cfc.refresh_field_types_for_labels()
        self.assertEqual(len(self.cfc.field_types), n)

    def test_tree_view_selection_changed(self):
        self.cfc.proto_tree_model.addGroup()
        self.cfc.proto_tree_model.addGroup()
        QApplication.processEvents()
        self.assertEqual(len(self.cfc.active_group_ids), 1)
        self.cfc.ui.treeViewProtocols.selectAll()
        self.cfc.ui.treeViewProtocols.selection_changed.emit()
        QApplication.processEvents()
        self.assertEqual(len(self.cfc.active_group_ids), 1)

    def test_tree_view_drop_mime_data(self):
        # Drop signal to new group
        self.cfc.proto_tree_model.addGroup("Test group")
        self.assertEqual(len(self.cfc.groups), 2)
        self.assertEqual(self.cfc.groups[0].num_protocols, 1)
        self.assertEqual(self.cfc.groups[1].num_protocols, 0)
        self.cfc.proto_tree_model.update()

        self.cfc.show()
        model = self.cfc.proto_tree_model

        group_1_index = model.index(0, 0, QModelIndex())
        signal_index = model.index(0, 0, group_1_index)

        group_2_index = model.index(1, 0, QModelIndex())
        self.assertEqual(group_2_index.internalPointer().group.name, "Test group")
        mimedata = model.mimeData([signal_index])
        model.dropMimeData(mimedata, Qt.DropAction.MoveAction, 0, 0, group_2_index)
        self.assertEqual(self.cfc.groups[0].num_protocols, 0)
        self.assertEqual(self.cfc.groups[1].num_protocols, 1)

        # Drop group to another position
        self.assertEqual(self.cfc.groups[0].name, "New Group")
        self.assertEqual(self.cfc.groups[1].name, "Test group")
        mimedata = model.mimeData([group_2_index])
        model.dropMimeData(mimedata, Qt.DropAction.MoveAction, 0, 0, group_1_index)
        self.assertEqual(self.cfc.groups[0].name, "Test group")
        self.assertEqual(self.cfc.groups[0].num_protocols, 1)
        self.assertEqual(self.cfc.groups[1].name, "New Group")
        self.assertEqual(self.cfc.groups[1].num_protocols, 0)

    def test_remove_label(self):
        self.cfc.add_protocol_label(10, 20, 2, 0, edit_label_name=False)
        self.assertEqual(self.cfc.label_value_model.rowCount(), 1)
        self.cfc.label_value_model.delete_label_at(0)
        self.assertEqual(self.cfc.label_value_model.rowCount(), 0)

    def test_label_tooltip(self):
        self.cfc.ui.cbProtoView.setCurrentIndex(0)
        self.cfc.add_protocol_label(0, 16, 2, 0, edit_label_name=False)
        model = self.cfc.label_value_model
        model.setData(model.index(0, 0), "test", Qt.ItemDataRole.EditRole)
        table_model = self.cfc.protocol_model
        for i in range(0, 16):
            self.assertEqual(
                table_model.data(table_model.index(2, i), Qt.ItemDataRole.ToolTipRole),
                "test",
                msg=str(i),
            )

        for i in range(17, 100):
            self.assertEqual(
                table_model.data(table_model.index(2, i), Qt.ItemDataRole.ToolTipRole),
                "",
                msg=str(i),
            )

        self.cfc.add_protocol_label(20, 24, 2, 0, edit_label_name=False)
        checksum_field_type = next(
            ft
            for ft in self.cfc.field_types
            if ft.function == FieldType.Function.CHECKSUM
        )
        model.setData(
            model.index(1, 0), checksum_field_type.caption, Qt.ItemDataRole.EditRole
        )
        for i in range(20, 24):
            self.assertIn(
                "Expected",
                table_model.data(table_model.index(2, i), Qt.ItemDataRole.ToolTipRole),
            )

        for i in range(0, 20):
            self.assertNotIn(
                "Expected",
                table_model.data(table_model.index(2, i), Qt.ItemDataRole.ToolTipRole),
            )

    def test_protocol_tree_context_menu(self):
        self.cfc.ui.treeViewProtocols.context_menu_pos = QPoint(0, 0)
        menu = self.cfc.ui.treeViewProtocols.create_context_menu()
        actions = ["Create a new group", "Sort Group Elements", "Delete group"]
        menu_action_names = [
            action.text() for action in menu.actions() if action.text()
        ]
        for action in menu_action_names:
            self.assertIn(action, actions)

    def test_label_value_table(self):
        table = self.cfc.ui.tblLabelValues  # type: LabelValueTableView
        model = table.model()
        self.assertEqual(model.rowCount(), 0)
        self.cfc.add_protocol_label(45, 56, 0, 0, edit_label_name=False)
        self.assertEqual(model.rowCount(), 1)
        self.assertEqual(model.data(model.index(0, 2)), "Bit")
        self.assertEqual(model.data(model.index(0, 4)), "000011001110")

        model.setData(model.index(0, 2), 1, role=Qt.ItemDataRole.EditRole)
        self.assertEqual(model.data(model.index(0, 2)), "Hex")
        self.assertEqual(model.data(model.index(0, 4)), "0ce")

        model.setData(model.index(0, 2), 2, role=Qt.ItemDataRole.EditRole)
        self.assertEqual(model.data(model.index(0, 2)), "ASCII")

        model.setData(model.index(0, 2), 3, role=Qt.ItemDataRole.EditRole)
        self.assertEqual(model.data(model.index(0, 2)), "Decimal")
        self.assertEqual(model.data(model.index(0, 4)), "206")

        model.setData(model.index(0, 2), 4, role=Qt.ItemDataRole.EditRole)
        self.assertEqual(model.data(model.index(0, 2)), "BCD")
        self.assertEqual(model.data(model.index(0, 4)), "0??")

        self.assertIn(
            "display type", model.data(model.index(0, 2), Qt.ItemDataRole.ToolTipRole)
        )
        self.assertIn(
            "bit order", model.data(model.index(0, 3), Qt.ItemDataRole.ToolTipRole)
        )

        lbl = self.cfc.proto_analyzer.default_message_type[0]
        self.assertEqual(lbl.display_endianness, "big")
        model.setData(model.index(0, 3), "MSB/LE", role=Qt.ItemDataRole.EditRole)
        self.assertEqual(lbl.display_endianness, "little")
        model.setData(model.index(0, 3), "LSB/BE", role=Qt.ItemDataRole.EditRole)
        self.assertEqual(lbl.display_endianness, "big")

    def test_label_value_table_ascii_order(self):
        # ASCII "1561J" sent with the least significant hex digit of each char first,
        # see https://github.com/jopohl/urh/issues/1098
        message = self.cfc.proto_analyzer.messages[0]
        message.plain_bits = util.hex2bit("13536313a4") + message.plain_bits[40:]
        self.cfc.add_protocol_label(0, 39, 0, 0, edit_label_name=False)

        model = self.cfc.ui.tblLabelValues.model()
        self.assertEqual(model.rowCount(), 1)

        expected = {
            "MSB/BE": ("13536313a4", "\x13Sc\x13\xa4"),
            "LSB/BE": ("25c8c6cac8", "%\xc8\xc6\xca\xc8"),
            "LSD/BE": ("4a31363531", "J1651"),
            "MSB/LE": ("a413635313", "\xa4\x13cS\x13"),
            "LSB/LE": ("c8cac6c825", "\xc8\xca\xc6\xc8%"),
            "LSD/LE": ("313536314a", "1561J"),
        }
        for order, (hex_value, ascii_value) in expected.items():
            model.setData(model.index(0, 3), order, role=Qt.ItemDataRole.EditRole)
            self.assertEqual(model.data(model.index(0, 3)), order)

            model.setData(model.index(0, 2), 1, role=Qt.ItemDataRole.EditRole)
            self.assertEqual(model.data(model.index(0, 4)), hex_value, msg=order)

            model.setData(model.index(0, 2), 2, role=Qt.ItemDataRole.EditRole)
            self.assertEqual(model.data(model.index(0, 4)), ascii_value, msg=order)

    def test_label_list_view(self):
        self.cfc.add_protocol_label(10, 20, 0, 0, False)
        self.cfc.add_message_type()
        self.assertEqual(self.cfc.message_type_table_model.rowCount(), 2)

        self.cfc.ui.tblViewProtocol.selectRow(0)
        self.assertEqual(self.cfc.ui.tblLabelValues.model().rowCount(), 1)
        self.cfc.ui.tblLabelValues.selectAll()

        context_menu = self.cfc.ui.tblLabelValues.create_context_menu()
        names = [action.text() for action in context_menu.actions()]
        self.assertIn("Edit...", names)

    def test_create_label_dialog(self):
        self.cfc.add_protocol_label(10, 20, 0, 0, False)
        dialog = self.cfc.create_protocol_label_dialog()
        self.assertIsNotNone(dialog)

    def test_alignment(self):
        assert isinstance(self.cfc, CompareFrameController)
        self.form.close_all_files()
        self.form.add_files([self.get_path_for_filename("misaligned.txt")])
        self.assertEqual(self.cfc.protocol_model.row_count, 16)

        aligned = True
        pattern = "6768676"
        for i in range(self.cfc.protocol_model.row_count):
            for j in range(len(pattern)):
                if (
                    self.cfc.protocol_model.data(
                        self.cfc.protocol_model.index(i, j + 11)
                    )
                    != pattern[j]
                ):
                    aligned = False
                    break

        self.assertFalse(aligned)

        self.cfc.ui.cbProtoView.setCurrentIndex(1)
        self.cfc.align_action.trigger()
        self.cfc.ui.lineEditSearch.setText(pattern)
        self.cfc.ui.btnSearchSelectFilter.click()

        aligned = True
        for i in range(self.cfc.protocol_model.row_count):
            for j in range(len(pattern)):
                if (
                    self.cfc.protocol_model.data(
                        self.cfc.protocol_model.index(i, j + 11)
                    )
                    != pattern[j]
                ):
                    aligned = False
                    break

        self.assertTrue(aligned)


class TestAnalysisTabDarkTheme(QtTestCase):
    def setUp(self):
        # Like the dark theme in urh/main.py:
        # The palette is set before the main window gets created
        original_palette = QApplication.palette()
        self.addCleanup(QApplication.setPalette, original_palette)
        palette = QPalette(original_palette)
        palette.setColor(QPalette.ColorRole.Base, QColor(56, 60, 74))
        palette.setColor(QPalette.ColorRole.Text, QColor("white"))
        QApplication.setPalette(palette)

        super().setUp()
        self.form.add_files([self.get_path_for_filename("misaligned.txt")])
        self.cfc = self.form.compare_frame_controller  # type: CompareFrameController

    def test_diff_marking(self):
        model = self.cfc.protocol_model
        self.cfc.ui.cbShowDiffs.click()
        self.assertEqual(model.refindex, 0)

        num_diffs = 0
        for i in range(1, model.row_count):
            for j in model.diff_columns[i]:
                num_diffs += 1
                index = model.index(i, j)
                font = model.data(index, Qt.ItemDataRole.FontRole)
                self.assertTrue(font.bold())
                self.assertTrue(font.underline())
                self.assertEqual(
                    model.data(index, Qt.ItemDataRole.ForegroundRole),
                    settings.DIFFERENCE_CELL_COLOR_DARK_THEME,
                )

        self.assertGreater(num_diffs, 0)
