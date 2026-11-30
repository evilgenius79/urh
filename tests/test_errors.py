import sys
import threading
from unittest import mock

from PyQt6.QtCore import QThread
from PyQt6.QtWidgets import QApplication, QMessageBox

from tests.QtTestCase import QtTestCase
from urh import settings
from urh.util.Errors import Errors


class TestErrors(QtTestCase):
    def setUp(self):
        # No main window needed. Behave like the event loop is running.
        patcher = mock.patch.object(QThread, "loopLevel", return_value=1)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def __raise_and_report(message: str, exception_type=ValueError):
        try:
            raise exception_type(message)
        except exception_type:
            Errors.uncaught_exception(*sys.exc_info())

    def __raise_and_report_elsewhere(self, message: str):
        self.__raise_and_report(message)

    def test_uncaught_exception_is_shown_once(self):
        with mock.patch.object(QMessageBox, "exec") as exec_mock:
            self.__raise_and_report("shown once")
            self.assertEqual(exec_mock.call_count, 1)

            # The same error again, e.g. raised by every paint event or by a timer.
            # Its message may differ each time.
            self.__raise_and_report("shown once")
            self.__raise_and_report("index 42 is out of bounds")
            self.assertEqual(exec_mock.call_count, 1)

            # Another type or another place is another error
            self.__raise_and_report("another type", exception_type=KeyError)
            self.assertEqual(exec_mock.call_count, 2)
            try:
                raise ValueError("another place")
            except ValueError:
                Errors.uncaught_exception(*sys.exc_info())
            self.assertEqual(exec_mock.call_count, 3)

    def test_uncaught_exception_in_thread_shows_no_dialog(self):
        errors = []

        def report():
            try:
                try:
                    raise RuntimeError("from thread")
                except RuntimeError:
                    Errors.uncaught_exception(*sys.exc_info())
            except Exception as e:
                errors.append(e)

        with mock.patch.object(QMessageBox, "exec") as exec_mock:
            with mock.patch("urh.util.Errors.logger") as logger_mock:
                thread = threading.Thread(target=report)
                thread.start()
                thread.join()
                # It is logged, but there is no dialog outside of the main thread
                logger_mock.error.assert_called_once()
            exec_mock.assert_not_called()
        self.assertEqual(errors, [])

    def test_no_nested_dialogs(self):
        def report_nested_error():
            self.__raise_and_report_elsewhere("nested")

        with mock.patch.object(
            QMessageBox, "exec", side_effect=report_nested_error
        ) as exec_mock:
            self.__raise_and_report("outer", exception_type=OSError)
            self.assertEqual(exec_mock.call_count, 1)

    def test_error_without_event_loop_is_not_shown(self):
        # e.g. an error while starting: Python prints the error and exits
        with mock.patch.object(QThread, "loopLevel", return_value=0):
            with mock.patch.object(QMessageBox, "exec") as exec_mock:
                with mock.patch.object(sys, "__excepthook__") as default_hook:
                    self.__raise_and_report("startup", exception_type=ImportError)
                    default_hook.assert_called_once()
                exec_mock.assert_not_called()

    def test_install_excepthook(self):
        old_hook = sys.excepthook
        try:
            Errors.install_excepthook()
            self.assertEqual(sys.excepthook, Errors.uncaught_exception)
        finally:
            sys.excepthook = old_hook

    def test_keyboard_interrupt_ends_application(self):
        with mock.patch.object(QMessageBox, "exec") as exec_mock:
            with mock.patch.object(sys, "__excepthook__") as default_hook:
                with mock.patch.object(QApplication.instance(), "quit") as quit_mock:
                    Errors.uncaught_exception(
                        KeyboardInterrupt, KeyboardInterrupt(), None
                    )
                    quit_mock.assert_called_once()
                default_hook.assert_called_once()
            exec_mock.assert_not_called()

    def test_read_bool_setting_saved_as_check_state(self):
        # URH 2.10.0 saved the check state of a plugin instead of a bool
        key = "test_bool_setting"
        expected = {
            "CheckState.Checked": True,
            "CheckState.Unchecked": False,
            "true": True,
            "false": False,
            True: True,
            False: False,
            2: True,
            0: False,
        }
        for value, expected_value in expected.items():
            settings.write(key, value)
            self.assertIs(
                settings.read(key, False, type=bool), expected_value, msg=str(value)
            )
