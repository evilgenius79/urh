import sys
import threading
from unittest import mock

from PyQt6.QtWidgets import QMessageBox

from tests.QtTestCase import QtTestCase
from urh.util.Errors import Errors


class TestErrors(QtTestCase):
    def setUp(self):
        # No main window needed
        pass

    @staticmethod
    def __raise_and_report(message: str):
        try:
            raise ValueError(message)
        except ValueError:
            Errors.uncaught_exception(*sys.exc_info())

    def test_uncaught_exception_is_shown_once(self):
        with mock.patch.object(QMessageBox, "exec") as exec_mock:
            self.__raise_and_report("shown once")
            self.assertEqual(exec_mock.call_count, 1)

            # The same error again, e.g. raised by every paint event
            self.__raise_and_report("shown once")
            self.assertEqual(exec_mock.call_count, 1)

            self.__raise_and_report("another error")
            self.assertEqual(exec_mock.call_count, 2)

    def test_uncaught_exception_in_thread_shows_no_dialog(self):
        with mock.patch.object(QMessageBox, "exec") as exec_mock:
            thread = threading.Thread(
                target=self.__raise_and_report, args=("from thread",)
            )
            thread.start()
            thread.join()
            exec_mock.assert_not_called()

    def test_no_nested_dialogs(self):
        def report_nested_error():
            self.__raise_and_report("nested")

        with mock.patch.object(
            QMessageBox, "exec", side_effect=report_nested_error
        ) as exec_mock:
            self.__raise_and_report("outer")
            self.assertEqual(exec_mock.call_count, 1)

    def test_install_excepthook(self):
        old_hook = sys.excepthook
        try:
            Errors.install_excepthook()
            self.assertEqual(sys.excepthook, Errors.uncaught_exception)
        finally:
            sys.excepthook = old_hook

    def test_keyboard_interrupt_is_not_swallowed(self):
        with mock.patch.object(QMessageBox, "exec") as exec_mock:
            with mock.patch.object(sys, "__excepthook__") as default_hook:
                Errors.uncaught_exception(KeyboardInterrupt, KeyboardInterrupt(), None)
                default_hook.assert_called_once()
            exec_mock.assert_not_called()
