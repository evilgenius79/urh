import sys
import threading
import traceback

from PyQt6.QtCore import Qt, QThread
from PyQt6.QtWidgets import QApplication, QMessageBox, QWidget

from urh.util.Formatter import Formatter
from urh.util.Logger import logger


class Errors:
    # Uncaught exceptions that were already shown to the user, see uncaught_exception
    __shown_uncaught_exceptions = set()
    __is_showing_uncaught_exception = False

    @staticmethod
    def install_excepthook():
        """
        PyQt aborts the whole application (qFatal) when an exception is not caught
        in a slot or an event handler, unless there is an own hook for uncaught
        exceptions. So install one that reports the error and lets the user go on,
        e.g. save the project.
        """
        sys.excepthook = Errors.uncaught_exception

    @staticmethod
    def uncaught_exception(exc_type, exc_value, exc_traceback):
        app = QApplication.instance()
        if issubclass(exc_type, KeyboardInterrupt):
            # e.g. Ctrl+C in the terminal: end the application
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            if app is not None:
                app.quit()
            return

        is_main_thread = threading.current_thread() is threading.main_thread()
        if is_main_thread and (app is None or QThread.currentThread().loopLevel() == 0):
            # No event loop is running, e.g. an error while starting: There is
            # nothing to go on with, so let Python print the error and exit
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return

        text = "".join(
            traceback.format_exception(exc_type, exc_value, exc_traceback)
        ).strip()
        logger.error("Uncaught exception:\n" + text)

        # Show an error only once, as it may be raised again and again, e.g. while
        # painting or by a timer. The message may differ each time, so errors are
        # told apart by their type and the place where they were raised.
        # Never show a dialog from another thread or a nested one.
        frames = traceback.extract_tb(exc_traceback)
        key = (exc_type, frames[-1].filename, frames[-1].lineno) if frames else text
        if (
            key in Errors.__shown_uncaught_exceptions
            or Errors.__is_showing_uncaught_exception
            or not is_main_thread
        ):
            return

        Errors.__shown_uncaught_exceptions.add(key)
        Errors.__is_showing_uncaught_exception = True
        try:
            message_box = QMessageBox(
                QMessageBox.Icon.Critical,
                "An unexpected error occurred",
                "An unexpected error occurred. You can continue working, but it is "
                "recommended to save your work and restart the application.\n\n"
                "{}: {}".format(exc_type.__name__, exc_value),
                QMessageBox.StandardButton.Ok,
            )
            message_box.setTextFormat(Qt.TextFormat.PlainText)
            message_box.setDetailedText(text)
            message_box.exec()
        finally:
            Errors.__is_showing_uncaught_exception = False

    @staticmethod
    def generic_error(title: str, msg: str, detailed_msg: str = None):
        w = QWidget()
        if detailed_msg:
            msg = (
                "Error: <b>"
                + msg.replace("\n", "<br>")
                + "</b>"
                + "<br><br>----------<br><br>"
                + detailed_msg.replace("\n", "<br>")
            )
        QMessageBox.critical(w, title, msg)

    @staticmethod
    def exception(exception: Exception):
        logger.exception(exception)
        w = QWidget()
        msg = "Error: <b>" + str(exception).replace("\n", "<br>") + "</b><hr>"
        msg += traceback.format_exc().replace("\n", "<br>")
        QMessageBox.critical(w, "An error occurred", msg)

    @staticmethod
    def no_device():
        w = QWidget()
        QMessageBox.critical(
            w,
            w.tr("No devices"),
            w.tr(
                "You have to choose at least one available "
                "device in Edit->Options->Device."
            ),
        )

    @staticmethod
    def empty_selection():
        w = QWidget()
        QMessageBox.critical(w, w.tr("No selection"), w.tr("Your selection is empty!"))

    @staticmethod
    def write_error(msg):
        w = QWidget()
        QMessageBox.critical(
            w,
            w.tr("Write error"),
            w.tr("There was a error writing this file! {0}".format(msg)),
        )

    @staticmethod
    def usrp_found():
        w = QWidget()
        QMessageBox.critical(
            w,
            w.tr("USRP not found"),
            w.tr("USRP could not be found . Is the IP " "correct?"),
        )

    @staticmethod
    def hackrf_not_found():
        w = QWidget()

        if sys.platform == "win32":
            msg = (
                "Could not connect to HackRF. Try these solutions:"
                "<br/><br/> 1. Ensure HackRF is plugged in."
                "<br/> 2. <b>Install HackRF USB driver</b> with <a href='http://zadig.akeo.ie/'>Zadig</a>."
            )
        else:
            msg = (
                "Could not connect to HackRF. Try these solutions:"
                "<br/><br/> 1. Ensure HackRF is plugged in."
                "<br/> 2. Run the command <b>hackrf_info</b> in terminal as root."
                "<br/> 3. If 2. works for you, follow the instructions "
                "<a href='https://github.com/mossmann/hackrf/wiki/FAQ'>here</a>."
            )

        QMessageBox.critical(w, w.tr("HackRF not found"), w.tr(msg))

    @staticmethod
    def gnuradio_not_installed():
        w = QWidget()
        QMessageBox.critical(
            w,
            w.tr("GNU Radio not found"),
            w.tr("You need to install GNU Radio for this " "feature."),
        )

    @staticmethod
    def rtlsdr_sdr_driver():
        if sys.platform == "win32":
            w = QWidget()
            QMessageBox.critical(
                w,
                w.tr("Could not access RTL-SDR device"),
                w.tr(
                    "You may need to reinstall the driver with Zadig for 'Composite' device.<br>"
                    "See <a href='https://github.com/jopohl/urh/issues/389'>here</a> "
                    "for more information."
                ),
            )

    @staticmethod
    def empty_group():
        w = QWidget()
        QMessageBox.critical(
            w, w.tr("Empty group"), w.tr("The group may not be empty.")
        )

    @staticmethod
    def invalid_path(path: str):
        w = QWidget()
        QMessageBox.critical(
            w, w.tr("Invalid Path"), w.tr("The path {0} is invalid.".format(path))
        )

    @staticmethod
    def network_sdr_send_is_elsewhere():
        w = QWidget()
        QMessageBox.information(
            w,
            "This feature is elsewhere",
            "You can send your data with the network SDR by "
            "using the button below the generator table.",
        )

    @staticmethod
    def not_enough_ram_for_sending_precache(memory_size_bytes):
        w = QWidget()
        if memory_size_bytes:
            msg = (
                "Precaching all your modulated data would take <b>{0}B</b> of memory, "
                "which does not fit into your RAM.<br>".format(
                    Formatter.big_value_with_suffix(memory_size_bytes)
                )
            )
        else:
            msg = ""

        msg += (
            "Sending will be done in <b>continuous mode</b>.<br><br>"
            "This means, modulation will be performed live during sending.<br><br>"
            "If you experience problems, "
            "consider sending less messages or upgrade your RAM."
        )

        QMessageBox.information(w, w.tr("Entering continuous send mode"), w.tr(msg))
