import math
import os

import numpy as np
from PyQt6.QtCore import QDir, QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from tests.QtTestCase import QtTestCase
from tests.utils_testing import get_path_for_data_file
from urh.controller.MainController import MainController
from urh.signalprocessing.Participant import Participant


class TestSignalTabGUI(QtTestCase):
    def test_close_project(self):
        self.add_signal_to_form("esaver.complex16s")
        self.assertEqual(self.form.signal_tab_controller.num_frames, 1)
        self.form.close_all_files()

        self.assertEqual(self.form.signal_tab_controller.num_frames, 0)

        # Add a bunch of signals
        num_frames = 5
        for _ in range(num_frames):
            self.add_signal_to_form("esaver.complex16s")

        self.assertEqual(self.form.signal_tab_controller.num_frames, num_frames)

        self.form.close_project()

        self.add_signal_to_form("ask.complex")
        self.assertEqual(self.form.signal_tab_controller.num_frames, 1)

    def test_zoom(self):
        self.add_signal_to_form("esaver.complex16s")
        frame = self.form.signal_tab_controller.signal_frames[0]
        QApplication.processEvents()
        x_zoom = frame.ui.spinBoxXZoom.value()
        self.assertIn(x_zoom, range(100, 111))

        for _ in range(10):
            frame.ui.gvSignal.zoom(1.1)
            self.assertGreater(frame.ui.spinBoxXZoom.value(), x_zoom)
            x_zoom = frame.ui.spinBoxXZoom.value()

        for _ in range(10):
            frame.ui.gvSignal.zoom(0.99)
            self.assertLess(frame.ui.spinBoxXZoom.value(), x_zoom)
            x_zoom = frame.ui.spinBoxXZoom.value()

        samples_in_view = frame.ui.lSamplesInView.text()
        frame.ui.spinBoxXZoom.setValue(frame.ui.spinBoxXZoom.value() + 400)
        self.assertNotEqual(samples_in_view, frame.ui.lSamplesInView.text())

    def test_load_proto(self):
        self.form.add_files([get_path_for_data_file("protocol.proto.xml")])
        self.assertEqual(
            self.form.signal_tab_controller.signal_frames[0].ui.lSignalTyp.text(),
            "Protocol",
        )

    def test_graphic_view_selection(self):
        self.add_signal_to_form("esaver.complex16s")
        frame = self.form.signal_tab_controller.signal_frames[0]
        frame.ui.gvSignal.selection_area.start = 0
        frame.ui.gvSignal.selection_area.end = 4000
        frame.ui.gvSignal.sel_area_start_end_changed.emit(0, 4000)

        self.assertEqual(frame.ui.lNumSelectedSamples.text(), "4000")

        frame.ui.spinBoxNoiseTreshold.setValue(1)
        noise_val = frame.ui.spinBoxNoiseTreshold.value()
        frame.ui.gvSignal.set_noise_clicked.emit()
        self.assertNotEqual(noise_val, frame.ui.spinBoxNoiseTreshold.value())

        frame.ui.spinBoxSelectionStart.setValue(300)
        self.assertEqual(frame.ui.gvSignal.selection_area.start, 300)
        frame.ui.spinBoxSelectionEnd.setValue(6000)
        self.assertEqual(frame.ui.gvSignal.selection_area.end, 6000)

    def test_graphic_view_zoom_to_selection(self):
        self.add_signal_to_form("esaver.complex16s")
        frame = self.form.signal_tab_controller.signal_frames[0]
        frame.ui.gvSignal.context_menu_position = QPoint(0, 0)
        menu = frame.ui.gvSignal.create_context_menu()
        self.assertTrue(frame.ui.gvSignal.selection_area.is_empty)
        self.assertIsNone(
            next(
                (
                    action
                    for action in menu.actions()
                    if action.text() == "Zoom selection"
                ),
                None,
            )
        )

        frame.ui.gvSignal.selection_area.start = 1337
        frame.ui.gvSignal.selection_area.end = 4711
        frame.ui.gvSignal.sel_area_start_end_changed.emit(1337, 4711)

        menu = frame.ui.gvSignal.create_context_menu()
        self.assertFalse(frame.ui.gvSignal.selection_area.is_empty)
        zoom_action = next(
            action for action in menu.actions() if action.text() == "Zoom selection"
        )
        zoom_action.trigger()
        self.assertEqual(frame.ui.spinBoxSelectionStart.value(), 1337)
        self.assertEqual(frame.ui.spinBoxSelectionEnd.value(), 4711)

    def test_show_hide_start_end(self):
        self.add_signal_to_form("esaver.complex16s")
        frame = self.form.signal_tab_controller.signal_frames[0]
        self.assertFalse(frame.ui.btnShowHideStartEnd.isChecked())
        frame.ui.btnShowHideStartEnd.click()
        self.assertTrue(frame.ui.btnShowHideStartEnd.isChecked())

    def test_apply_to_all(self):
        self.add_signal_to_form("esaver.complex16s")
        frame = self.form.signal_tab_controller.signal_frames[0]
        self.add_signal_to_form("ask.complex")
        frame2 = self.form.signal_tab_controller.signal_frames[1]

        frame.ui.spinBoxSamplesPerSymbol.setValue(42)
        frame.ui.spinBoxSamplesPerSymbol.editingFinished.emit()

        frame.ui.spinBoxCenterOffset.setValue(0.1)
        frame.ui.spinBoxCenterOffset.editingFinished.emit()

        frame.ui.spinBoxNoiseTreshold.setValue(0.5)
        frame.ui.spinBoxNoiseTreshold.editingFinished.emit()

        frame.ui.spinBoxTolerance.setValue(10)
        frame.ui.spinBoxTolerance.editingFinished.emit()

        frame.signal.pause_threshold = 42
        frame.signal.message_length_divisor = 10

        frame.apply_to_all_clicked.emit(frame.signal)

        self.assertEqual(42, frame2.ui.spinBoxSamplesPerSymbol.value())
        self.assertEqual(0.1, frame2.ui.spinBoxCenterOffset.value())
        self.assertEqual(0.5, frame2.ui.spinBoxNoiseTreshold.value())
        self.assertEqual(10, frame2.ui.spinBoxTolerance.value())
        self.assertEqual(42, frame2.signal.pause_threshold)
        self.assertEqual(10, frame2.signal.message_length_divisor)

    def test_save_all(self):
        self.add_signal_to_form("esaver.complex16s")
        frame = self.form.signal_tab_controller.signal_frames[0]
        self.add_signal_to_form("ask.complex")
        frame2 = self.form.signal_tab_controller.signal_frames[1]

        frame.signal.changed = True
        frame.signal.filename = os.path.join(QDir.tempPath(), "sig1.complex")

        frame2.signal.changed = True
        frame2.signal.filename = os.path.join(QDir.tempPath(), "sig2.complex")

        self.assertFalse(os.path.isfile(frame.signal.filename))
        self.assertFalse(os.path.isfile(frame2.signal.filename))

        self.form.signal_tab_controller.save_all()

        self.assertTrue(os.path.isfile(frame.signal.filename))
        self.assertTrue(os.path.isfile(frame2.signal.filename))

        os.remove(frame.signal.filename)
        os.remove(frame2.signal.filename)

    def test_crop_and_save_signal(self):
        self.add_signal_to_form("esaver.complex16s")
        frame = self.form.signal_tab_controller.signal_frames[0]
        frame.ui.gvSignal.selection_area.end = 4000
        frame.ui.gvSignal.selection_area.start = 1000

        self.assertEqual(frame.ui.gvSignal.selection_area.end, 4000)
        self.assertEqual(frame.ui.gvSignal.selection_area.width, 3000)
        frame.ui.gvSignal.sel_area_start_end_changed.emit(1000, 4000)

        frame.ui.gvSignal.on_crop_action_triggered()
        self.assertEqual(frame.signal.num_samples, 3000)
        self.assertTrue(frame.signal.changed)

        frame.signal.filename = os.path.join(QDir.tempPath(), "sig.complex")
        if os.path.isfile(frame.signal.filename):
            os.remove(frame.signal.filename)

        self.assertFalse(os.path.isfile(frame.signal.filename))
        frame.ui.btnSaveSignal.click()
        self.form.close_signal_frame(frame)
        self.add_signal_to_form(os.path.join(QDir.tempPath(), "sig.complex"))
        self.assertEqual(
            self.form.signal_tab_controller.signal_frames[0].signal.num_samples, 3000
        )
        os.remove(os.path.join(QDir.tempPath(), "sig.complex"))

    def test_selection_sync(self):
        self.add_signal_to_form("esaver.complex16s")
        frame = self.form.signal_tab_controller.signal_frames[0]
        frame.ui.cbProtoView.setCurrentIndex(0)  # set to bit view
        frame.ui.gvSignal.selection_area.end = 128440
        frame.ui.gvSignal.selection_area.start = 89383
        frame.ui.gvSignal.sel_area_start_end_changed.emit(89383, 128440)
        QApplication.processEvents()
        QTest.qWait(100)
        self.assertEqual(
            frame.proto_analyzer.messages[0].plain_bits_str,
            frame.ui.txtEdProto.selected_text.strip(),
        )
        frame.ui.txtEdProto.show_proto_clicked.emit()
        QApplication.processEvents()
        self.assertAlmostEqual(
            (128440 - 89383) / 1000000,
            (frame.ui.gvSignal.view_rect().width()) / 1000000,
            places=1,
        )

    def test_auto_detect_button(self):
        self.add_signal_to_form("esaver.complex16s")
        frame = self.form.signal_tab_controller.signal_frames[0]
        frame.ui.btnAutoDetect.click()

    def test_create_new_signal(self):
        self.add_signal_to_form("esaver.complex16s")
        frame = self.form.signal_tab_controller.signal_frames[0]
        start, end = 400, 8568
        frame.ui.gvSignal.selection_area.end = end
        frame.ui.gvSignal.selection_area.start = start

        self.assertEqual(frame.ui.gvSignal.selection_area.end, end)
        self.assertEqual(frame.ui.gvSignal.selection_area.width, end - start)
        frame.ui.gvSignal.sel_area_start_end_changed.emit(start, end)

        self.assertEqual(self.form.signal_tab_controller.num_frames, 1)
        frame.ui.gvSignal.on_create_action_triggered()
        QApplication.processEvents()

        self.assertEqual(self.form.signal_tab_controller.num_frames, 2)
        self.assertEqual(
            self.form.signal_tab_controller.signal_frames[1].signal.num_samples,
            end - start,
        )

    def test_demodulated_view(self):
        self.add_signal_to_form("esaver.complex16s")
        frame = self.form.signal_tab_controller.signal_frames[0]
        frame.ui.cbSignalView.setCurrentIndex(1)
        QApplication.processEvents()
        self.assertEqual(frame.ui.gvSignal.scene_type, 1)

    def test_context_menu_text_edit_protocol_view(self):
        self.add_signal_to_form("esaver.complex16s")
        self.form.signal_tab_controller.signal_frames[0].ui.cbProtoView.setCurrentIndex(
            2
        )
        text_edit = self.form.signal_tab_controller.signal_frames[0].ui.txtEdProto

        menu = text_edit.create_context_menu()
        line_wrap_action = next(
            action for action in menu.actions() if action.text().startswith("Linewrap")
        )
        checked = line_wrap_action.isChecked()
        line_wrap_action.trigger()

        menu = text_edit.create_context_menu()
        line_wrap_action = next(
            action for action in menu.actions() if action.text().startswith("Linewrap")
        )
        self.assertNotEqual(checked, line_wrap_action.isChecked())

        self.assertEqual(
            len(
                [action for action in menu.actions() if action.text() == "Participant"]
            ),
            0,
        )
        self.form.project_manager.participants.append(Participant("Alice", "A"))
        text_edit.selectAll()
        menu = text_edit.create_context_menu()
        self.assertEqual(
            len(
                [action for action in menu.actions() if action.text() == "Participant"]
            ),
            1,
        )

    def test_load_already_demodulated(self):
        self.add_signal_to_form("demodulated.wav")
        assert isinstance(self.form, MainController)

        sig_frame = self.form.signal_tab_controller.signal_frames[0]
        sig_frame.ui.cbProtoView.setCurrentText("Hex")
        sig_frame.ui.spinBoxCenterOffset.setValue(0.0459)
        sig_frame.ui.spinBoxCenterOffset.editingFinished.emit()

        self.assertTrue(sig_frame.ui.txtEdProto.toPlainText().startswith("abcd"))

    def test_export_demodulated(self):
        self.add_signal_to_form("esaver.complex16s")
        assert isinstance(self.form, MainController)
        self.form.signal_tab_controller.signal_frames[
            0
        ].ui.gvSignal.context_menu_position = QPoint(0, 0)
        cm = self.form.signal_tab_controller.signal_frames[
            0
        ].ui.gvSignal.create_context_menu()
        export_action = next(
            (a for a in cm.actions() if "demodulated" in a.text().lower()), None
        )
        self.assertIsNone(export_action)

        self.form.signal_tab_controller.signal_frames[
            0
        ].ui.cbSignalView.setCurrentIndex(1)
        cm = self.form.signal_tab_controller.signal_frames[
            0
        ].ui.gvSignal.create_context_menu()
        export_action = next(
            (a for a in cm.actions() if "demodulated" in a.text().lower()), None
        )
        self.assertIsNotNone(export_action)

    # The helpers for the Y-Scale tests process pending events before an action and
    # never between an action and its checks: when the layout resizes the graphic
    # view (e.g. after the text of a label changed), the view shows its whole scene
    # until the frame applies the Y-Scale again.

    @staticmethod
    def __set_signal_view(frame, index: int):
        QApplication.processEvents()
        frame.ui.cbSignalView.setCurrentIndex(index)

    @staticmethod
    def __y_scale(graphic_view) -> float:
        # A Y-Scale of s shows 1/s of the scene height
        return graphic_view.sceneRect().height() / graphic_view.view_rect().height()

    @staticmethod
    def __autoscale_y(frame):
        graphic_view = frame.ui.gvSignal
        graphic_view.context_menu_position = QPoint(0, 0)
        menu = graphic_view.create_context_menu()
        action = next(a for a in menu.actions() if a.text() == "Autoscale Y")
        action.trigger()

    @staticmethod
    def __samples_in_view(frame, data: np.ndarray) -> np.ndarray:
        QApplication.processEvents()
        view_rect = frame.ui.gvSignal.view_rect()
        return data[max(0, int(view_rect.left())) : math.ceil(view_rect.right())]

    def __assert_y_center(self, graphic_view, value: float):
        """
        The view is vertically centered on value, which is drawn at -value.
        QGraphicsView scrolls by whole pixels and view_rect() ends one pixel above
        the lower edge of the viewport, so its center may be off by up to a pixel
        """
        view_rect = graphic_view.view_rect()
        pixel_height = view_rect.height() / graphic_view.viewport().height()
        self.assertAlmostEqual(view_rect.center().y(), -value, delta=2 * pixel_height)

    def __assert_view_fits(self, graphic_view, minimum: float, maximum: float):
        """
        The values from minimum to maximum take 90% of the view height and have
        the same distance to its upper and lower edge
        """
        view_height = graphic_view.view_rect().height()
        self.assertAlmostEqual((maximum - minimum) / view_height, 0.9, places=5)
        self.__assert_y_center(graphic_view, (minimum + maximum) / 2)

    def test_y_scale_per_signal_view(self):
        # https://github.com/jopohl/urh/issues/1077
        # https://github.com/jopohl/urh/issues/929
        self.add_signal_to_form("esaver.complex16s")
        frame = self.form.signal_tab_controller.signal_frames[0]
        slider = frame.ui.sliderYScale
        analog, demodulated, spectrogram, iq = range(4)

        slider.setValue(20)
        self.assertAlmostEqual(self.__y_scale(frame.ui.gvSignal), 20, places=6)

        # A view that is shown for the first time starts with the current Y-Scale
        self.__set_signal_view(frame, demodulated)
        self.assertEqual(slider.value(), 20)
        self.assertAlmostEqual(self.__y_scale(frame.ui.gvSignal), 20, places=6)
        slider.setValue(3)

        # Afterwards the views have their own Y-Scale
        self.__set_signal_view(frame, analog)
        self.assertEqual(slider.value(), 20)
        self.assertAlmostEqual(self.__y_scale(frame.ui.gvSignal), 20, places=6)

        self.__set_signal_view(frame, demodulated)
        self.assertEqual(slider.value(), 3)
        self.assertAlmostEqual(self.__y_scale(frame.ui.gvSignal), 3, places=6)

        self.__set_signal_view(frame, spectrogram)
        self.assertEqual(slider.value(), 3)
        slider.setValue(5)
        self.assertAlmostEqual(self.__y_scale(frame.ui.gvSpectrogram), 5, places=6)

        # Analog and I/Q view show the same samples, so they share their Y-Scale
        self.__set_signal_view(frame, iq)
        self.assertEqual(slider.value(), 20)
        self.assertAlmostEqual(self.__y_scale(frame.ui.gvSignal), 20, places=6)
        slider.setValue(7)

        for view, y_scale in ((analog, 7), (demodulated, 3), (iq, 7)):
            self.__set_signal_view(frame, view)
            self.assertEqual(slider.value(), y_scale)
            self.assertAlmostEqual(self.__y_scale(frame.ui.gvSignal), y_scale, places=6)

        self.__set_signal_view(frame, spectrogram)
        self.assertEqual(slider.value(), 5)
        self.assertAlmostEqual(self.__y_scale(frame.ui.gvSpectrogram), 5, places=6)

        # Redrawing the signal (e.g. after editing it) does not touch the Y-Scale
        self.__set_signal_view(frame, analog)
        frame.refresh_signal()
        self.assertEqual(slider.value(), 7)
        self.assertAlmostEqual(self.__y_scale(frame.ui.gvSignal), 7, places=6)

    def test_autoscale_y(self):
        # https://github.com/jopohl/urh/issues/1003
        self.add_signal_to_form("homematic.complex32s")
        frame = self.form.signal_tab_controller.signal_frames[0]
        graphic_view = frame.ui.gvSignal
        slider = frame.ui.sliderYScale
        self.assertEqual(frame.signal.iq_array.dtype, np.int16)
        self.assertEqual(slider.value(), 1)

        # Autoscale is offered together with the zoom actions of the context menu
        # of the signal and in the context menu of the Y-Scale slider
        graphic_view.context_menu_position = QPoint(0, 0)
        actions = graphic_view.create_context_menu().actions()
        position = actions.index(graphic_view.autoscale_y_action)
        self.assertEqual(actions[position - 1], graphic_view.zoom_out_action)
        self.assertTrue(actions[position + 1].isSeparator())
        self.assertEqual(
            slider.contextMenuPolicy(), Qt.ContextMenuPolicy.ActionsContextMenu
        )
        self.assertEqual(slider.actions(), [graphic_view.autoscale_y_action])

        # Bipolar signal: The samples in view shall take 90% of the view height
        real = self.__samples_in_view(frame, frame.signal.real_plot_data)
        minimum, maximum = float(np.min(real)), float(np.max(real))
        self.assertLess(minimum, 0)
        self.assertGreater(maximum, 0)
        self.__autoscale_y(frame)
        self.__assert_view_fits(graphic_view, minimum, maximum)
        # Y-Scale is continuous. The slider shows the nearest value and tells the
        # real one in its tooltip
        y_scale = self.__y_scale(graphic_view)
        self.assertGreater(y_scale, 1)
        self.assertNotEqual(y_scale, round(y_scale))
        self.assertEqual(slider.value(), round(y_scale))
        self.assertIn("{0:.2f}".format(y_scale), slider.toolTip())

        # The autoscale is kept when the signal gets redrawn, e.g. after an edit ...
        frame.refresh_signal()
        self.__assert_view_fits(graphic_view, minimum, maximum)

        # ... when zooming ...
        graphic_view.zoom(2)
        graphic_view.show_full_scene()
        self.__assert_view_fits(graphic_view, minimum, maximum)

        # ... and when switching to another signal view and back
        self.__set_signal_view(frame, 1)
        self.assertEqual(slider.value(), round(y_scale))
        self.assertEqual(slider.toolTip(), "")
        self.assertAlmostEqual(self.__y_scale(graphic_view), round(y_scale), places=6)
        slider.setValue(2)
        self.__set_signal_view(frame, 0)
        self.assertEqual(slider.value(), round(y_scale))
        self.assertIn("{0:.2f}".format(y_scale), slider.toolTip())
        self.__assert_view_fits(graphic_view, minimum, maximum)

        # Moving the slider ends the autoscale
        slider.setValue(slider.value() + 1)
        self.assertEqual(slider.toolTip(), "")
        for _ in range(2):
            self.assertAlmostEqual(
                self.__y_scale(graphic_view), round(y_scale) + 1, places=6
            )
            self.__assert_y_center(graphic_view, 0)
            frame.refresh_signal()

        # Autoscale considers the samples in view only and is not limited to the
        # range of the slider: zoom into the noise at the end of the signal
        graphic_view.zoom_to_selection(100000, 110000)
        noise = self.__samples_in_view(frame, frame.signal.real_plot_data)
        self.assertLess(len(noise), frame.signal.num_samples // 5)
        noise_minimum, noise_maximum = float(np.min(noise)), float(np.max(noise))
        self.assertLess(noise_maximum - noise_minimum, (maximum - minimum) / 10)
        self.__autoscale_y(frame)
        self.__assert_view_fits(graphic_view, noise_minimum, noise_maximum)
        self.assertGreater(self.__y_scale(graphic_view), slider.maximum())
        self.assertEqual(slider.value(), slider.maximum())

        # A flat line can not be scaled
        y_scale = self.__y_scale(graphic_view)
        frame.signal.mute_range(0, frame.signal.num_samples)
        frame.refresh_signal()
        self.__autoscale_y(frame)
        self.assertAlmostEqual(self.__y_scale(graphic_view), y_scale, places=6)

    def test_autoscale_y_demodulated_view(self):
        # https://github.com/jopohl/urh/issues/1003
        self.add_signal_to_form("ask.complex")
        frame = self.form.signal_tab_controller.signal_frames[0]
        graphic_view = frame.ui.gvSignal
        slider = frame.ui.sliderYScale

        def set_center(center: float):
            frame.ui.spinBoxCenterOffset.setValue(center)
            frame.ui.spinBoxCenterOffset.editingFinished.emit()
            self.assertAlmostEqual(frame.signal.center, center)

        frame.ui.cbModulationType.setCurrentText("ASK")
        self.assertEqual(frame.signal.modulation_type, "ASK")
        set_center(0.03)

        # Demodulated ASK is unipolar, while the view is centered on the center by
        # default. So it shall be moved for the samples to take 90% of its height
        self.__set_signal_view(frame, 1)
        qad = self.__samples_in_view(frame, frame.signal.qad)
        self.assertEqual(np.min(qad), 0)
        maximum = float(np.max(qad))
        self.assertGreater(maximum, 2 * 0.03)
        self.__autoscale_y(frame)
        self.__assert_view_fits(graphic_view, 0, maximum)
        self.assertGreater(graphic_view.view_rect().bottom(), 0)

        # The center always stays in view
        self.assertLess(maximum, 0.2)
        set_center(0.2)
        self.__autoscale_y(frame)
        self.__assert_view_fits(graphic_view, 0, 0.2)
        set_center(0.03)

        # Changing the modulation type ends the autoscale of the demodulated view,
        # as it shows other data then
        self.__autoscale_y(frame)
        y_scale = self.__y_scale(graphic_view)
        self.assertNotEqual(slider.toolTip(), "")
        frame.ui.cbModulationType.setCurrentText("FSK")
        self.assertEqual(frame.signal.modulation_type, "FSK")
        self.assertEqual(graphic_view.sceneRect().height(), 8)
        self.assertEqual(slider.toolTip(), "")
        self.assertEqual(slider.value(), round(y_scale))
        self.assertAlmostEqual(self.__y_scale(graphic_view), round(y_scale), places=6)
        self.__assert_y_center(graphic_view, 0.03)

        # ... also if the demodulated view is not the current one
        frame.ui.cbModulationType.setCurrentText("ASK")
        self.assertEqual(frame.signal.modulation_type, "ASK")
        slider.setValue(1)
        self.__autoscale_y(frame)
        self.__set_signal_view(frame, 0)
        frame.ui.cbModulationType.setCurrentText("FSK")
        self.__set_signal_view(frame, 1)
        self.assertEqual(slider.toolTip(), "")
        self.assertEqual(slider.value(), round(y_scale))
        self.assertAlmostEqual(self.__y_scale(graphic_view), round(y_scale), places=6)

        # Demodulated FSK: noise is marked with the lowest value (-4) of the scene.
        # This marker is no sample of the signal
        set_center(0)
        self.assertEqual(graphic_view.sceneRect().height(), 8)
        qad = self.__samples_in_view(frame, frame.signal.qad)
        self.assertEqual(np.min(qad), -4)
        minimum, maximum = float(np.min(qad[qad > -4])), float(np.max(qad))
        self.assertLess((maximum - minimum) / 0.9, 8)
        self.__autoscale_y(frame)
        self.__assert_view_fits(graphic_view, minimum, maximum)

        # The modulation type of the scene manager may be outdated, e.g. after
        # undoing a change of the modulation type. Noise is recognized nevertheless
        slider.setValue(1)
        frame.scene_manager.mod_type = "ASK"
        self.__autoscale_y(frame)
        self.__assert_view_fits(graphic_view, minimum, maximum)

    def test_autoscale_y_already_demodulated(self):
        # https://github.com/jopohl/urh/issues/1003
        self.add_signal_to_form("demodulated.wav")
        frame = self.form.signal_tab_controller.signal_frames[0]
        graphic_view = frame.ui.gvSignal
        slider = frame.ui.sliderYScale
        self.assertTrue(frame.signal.already_demodulated)
        self.assertEqual(frame.ui.cbSignalView.currentIndex(), 1)

        # Nearly all of this signal is below zero, where the view is centered
        # on by default: a Y-Scale that shows everything leaves a lot of space
        data = self.__samples_in_view(frame, frame.signal.qad)
        minimum, maximum = float(np.min(data)), float(np.max(data))
        self.assertLess(minimum, -10 * maximum)
        self.assertLess(maximum, 0.1)
        self.__autoscale_y(frame)
        self.__assert_view_fits(graphic_view, minimum, maximum)

        # A selection has the height of the view. It still has to cover the view
        # when autoscale moves it or the slider moves it back
        def assert_selection_covers_view():
            selection, view_rect = graphic_view.selection_area, graphic_view.view_rect()
            tolerance = view_rect.height() / 10**6
            self.assertEqual(selection.width, 100)
            self.assertLess(selection.y, view_rect.top() + tolerance)
            self.assertGreater(
                selection.y + selection.height, view_rect.bottom() - tolerance
            )

        graphic_view.set_horizontal_selection(100, 100)
        assert_selection_covers_view()
        slider.setValue(slider.value() + 1)
        self.__assert_y_center(graphic_view, 0)
        assert_selection_covers_view()

        graphic_view.set_horizontal_selection(100, 100)
        self.__autoscale_y(frame)
        self.__assert_view_fits(graphic_view, minimum, maximum)
        assert_selection_covers_view()

    def test_autoscale_y_iq_view(self):
        # https://github.com/jopohl/urh/issues/1003
        self.add_signal_to_form("fsk.complex")
        frame = self.form.signal_tab_controller.signal_frames[0]
        graphic_view = frame.ui.gvSignal
        slider = frame.ui.sliderYScale
        frame.ui.spinBoxCenterOffset.setValue(-0.05)
        frame.ui.spinBoxCenterOffset.editingFinished.emit()
        self.assertAlmostEqual(frame.signal.center, -0.05)

        # I/Q view shows two graphs around zero. The center, which is far outside
        # the value range here, only belongs to the demodulated view
        self.__set_signal_view(frame, 3)
        self.assertEqual(graphic_view.y_center, 0)
        iq = self.__samples_in_view(frame, frame.signal.iq_array.data)
        minimum, maximum = float(np.min(iq)), float(np.max(iq))
        self.assertLess(maximum - minimum, 0.05)
        self.assertLess(minimum, np.min(iq[:, 0]))  # minimum is in Q
        self.__autoscale_y(frame)
        self.__assert_view_fits(graphic_view, minimum, maximum)

        # Analog view shows I only, but shares the Y-Scale with the I/Q view
        y_scale = self.__y_scale(graphic_view)
        self.__set_signal_view(frame, 0)
        self.assertEqual(slider.value(), round(y_scale))
        self.assertNotEqual(slider.toolTip(), "")
        self.__assert_view_fits(graphic_view, minimum, maximum)

        # There is no autoscale for the frequencies of the spectrogram
        self.__set_signal_view(frame, 2)
        self.assertFalse(graphic_view.autoscale_y_action.isEnabled())
        self.assertEqual(slider.toolTip(), "")
        menu = frame.ui.gvSpectrogram.create_context_menu()
        self.assertNotIn("Autoscale Y", [action.text() for action in menu.actions()])
        y_scale = self.__y_scale(frame.ui.gvSpectrogram)
        frame.autoscale_y()
        self.assertAlmostEqual(self.__y_scale(frame.ui.gvSpectrogram), y_scale)

        self.__set_signal_view(frame, 3)
        self.assertTrue(graphic_view.autoscale_y_action.isEnabled())
        self.__assert_view_fits(graphic_view, minimum, maximum)
