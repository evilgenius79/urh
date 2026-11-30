import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import urh
from urh.cli import qt_standin

try:
    if qt_standin.is_installed():
        # Do not compare the stand-in with itself
        QtCore = None
    else:
        from PyQt6 import QtCore
except ImportError:
    QtCore = None


@unittest.skipIf(QtCore is None, "PyQt6 is needed to compare the stand-in with it")
class TestQtStandin(unittest.TestCase):
    @staticmethod
    def use_signals(qt) -> list:
        class Device(qt.QObject):
            started = qt.pyqtSignal()
            error_occurred = qt.pyqtSignal(str)

            def __init__(self):
                super().__init__(None)

        log = []

        def on_started():
            log.append("started")

        device, other_device = Device(), Device()
        device.started.connect(on_started)
        device.started.connect(on_started)
        device.error_occurred.connect(log.append)

        other_device.started.emit()
        other_device.error_occurred.emit("other error")
        device.started.emit()
        device.error_occurred.emit("error")

        device.started.disconnect(on_started)
        device.started.emit()
        device.started.disconnect()
        device.started.emit()

        for slot in ((), (on_started,)):
            try:
                device.started.disconnect(*slot)
            except TypeError:
                log.append("not connected")

        return log

    def test_signals(self):
        expected = ["started", "started", "error", "started"] + 2 * ["not connected"]
        self.assertEqual(self.use_signals(QtCore), expected)
        self.assertEqual(self.use_signals(qt_standin), expected)

    def test_check_state(self):
        self.assertEqual(
            [(state.name, state.value) for state in qt_standin.Qt.CheckState],
            [(state.name, state.value) for state in QtCore.Qt.CheckState],
        )

    def test_settings(self):
        settings, qt_settings = [
            qt.QSettings(
                qt.QSettings.Format.IniFormat,
                qt.QSettings.Scope.UserScope,
                "urh",
                "urh",
            )
            for qt in (qt_standin, QtCore)
        ]
        if sys.platform == "linux":
            self.assertEqual(settings.fileName(), qt_settings.fileName())

        self.assertEqual(settings.value("ram_threshold", 0.6), 0.6)
        self.assertEqual(settings.value("port", defaultValue="1234", type=int), 1234)
        self.assertEqual(settings.allKeys(), [])
        settings.setValue("ram_threshold", 0.5)
        self.assertEqual(settings.value("ram_threshold", 0.6), 0.5)
        self.assertEqual(settings.allKeys(), ["ram_threshold"])

    def test_placeholders(self):
        module = qt_standin.create_module("PyQt6.QtCore", (qt_standin.Qt,))
        self.assertIs(module.Qt, qt_standin.Qt)
        self.assertIs(module.QThread, module.QThread)
        self.assertIs(module.Qt.GlobalColor.green, module.Qt.GlobalColor.green)
        self.assertEqual(module.QThread.__module__, "PyQt6.QtCore")
        with self.assertRaises(AttributeError):
            module._private

        class Thread(module.QThread):
            pass

        for placeholder in (module.QThread, Thread, module.QApplication.instance):
            with self.assertRaisesRegex(RuntimeError, "PyQt6 is not installed"):
                placeholder()


class TestCLIWithoutPyQt(unittest.TestCase):
    """
    Use the command line interface in processes, which behave like PyQt6
    is not installed, see https://github.com/jopohl/urh/issues/1036

    """

    # import PyQt6 raises a ModuleNotFoundError afterwards
    NO_PYQT = "import sys; sys.modules['PyQt6'] = None; "

    def run_without_pyqt(self, code: str, *args):
        src_dir = os.path.dirname(os.path.dirname(os.path.realpath(urh.__file__)))
        tests_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
        python_path = [src_dir, os.path.dirname(tests_dir)]
        if os.environ.get("PYTHONPATH"):
            python_path.append(os.environ["PYTHONPATH"])

        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(python_path)
        env["PYTHONIOENCODING"] = "utf-8"

        process = subprocess.run(
            [sys.executable, "-c", self.NO_PYQT + code] + list(args),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            timeout=300,
        )
        return process.returncode, " ".join(process.stdout.decode("utf-8").split())

    def test_logic_and_parsing(self):
        # run the other tests for the command line interface without PyQt6
        code = (
            "from urh.cli import urh_cli; "
            "assert urh_cli.qt_standin.is_installed(); "
            "import unittest; "
            "unittest.main(module=None)"
        )
        return_code, output = self.run_without_pyqt(
            code, "tests.cli.test_cli_logic", "tests.cli.test_cli_parsing"
        )
        self.assertEqual(return_code, 0, msg=output)
        self.assertRegex(output, r"Ran [1-9]\d* tests in \S+ OK")

    def test_help(self):
        code = "from urh.cli import urh_cli; urh_cli.main()"
        return_code, output = self.run_without_pyqt(code, "--help")
        self.assertEqual(return_code, 0, msg=output)
        self.assertIn("The gnuradio backend needs PyQt6", output)
        self.assertIn("PyQt6 is optional for this command line interface", output)

    def test_gnuradio_backend(self):
        code = "from urh.cli import urh_cli; urh_cli.main()"
        args = "-d RTL-TCP -f 433.92e6 -s 1e6 -pm 0 1 -rx -db gnuradio".split()
        return_code, output = self.run_without_pyqt(code, *args)
        self.assertEqual(return_code, 1, msg=output)
        self.assertIn("The GNU Radio device backend needs PyQt6", output)

    def test_fatal_device_error(self):
        code = (
            "from urh.cli import urh_cli; "
            "args = urh_cli.create_parser().parse_args(); "
            "device = urh_cli.build_device_from_args(args); "
            "device.fatal_error_occurred.emit('failed to start rx mode'); "
            "print('still running')"
        )
        args = "-d RTL-TCP -f 433.92e6 -s 1e6 -rx".split()
        return_code, output = self.run_without_pyqt(code, *args)
        self.assertEqual(return_code, 1, msg=output)
        self.assertIn("failed to start rx mode", output)
        self.assertNotIn("still running", output)

    def test_unusable_pyqt(self):
        # PyQt6 is installed, but e.g. the libraries for QtGui are missing
        code = (
            "import sys; sys.modules['PyQt6.QtGui'] = None; "
            "from urh.cli import urh_cli; "
            "assert urh_cli.qt_standin.is_installed(); "
            "urh_cli.main()"
        )
        process = subprocess.run(
            [sys.executable, "-c", code, "--help"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=self.get_environment(),
            timeout=300,
        )
        self.assertEqual(process.returncode, 0, msg=process.stdout.decode())

    def get_environment(self, *extra_python_path) -> dict:
        src_dir = os.path.dirname(os.path.dirname(os.path.realpath(urh.__file__)))
        python_path = list(extra_python_path) + [src_dir]
        if os.environ.get("PYTHONPATH"):
            python_path.append(os.environ["PYTHONPATH"])

        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(python_path)
        env["PYTHONIOENCODING"] = "utf-8"
        env.pop(qt_standin.ENVIRONMENT_VARIABLE, None)
        return env

    def test_device_process_without_pyqt(self):
        """
        A device runs in an own process, which imports URH on its own and therefore
        needs the stand-in, too. This must not depend on how the command line
        interface was started, so start it like a script made by an installer.
        """
        try:
            from urh.dev.native.lib import hackrf
        except ImportError:
            self.skipTest("Native HackRF extension is not available")

        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)

        # PyQt6 can neither be imported in this process nor in the ones it starts
        os.mkdir(os.path.join(directory, "PyQt6"))
        with open(os.path.join(directory, "PyQt6", "__init__.py"), "w") as f:
            f.write("raise ModuleNotFoundError(\"No module named 'PyQt6'\")\n")

        script = os.path.join(directory, "urh_cli_script.py")
        with open(script, "w") as f:
            f.write(
                'if __name__ == "__main__":\n'
                "    from urh.cli import urh_cli\n"
                "    urh_cli.main()\n"
            )

        for mode in (["-rx", "-rt", "1"], ["-tx", "-m", "1010", "-pm", "0", "1"]):
            args = "-d HackRF -f 433.92e6 -s 2e6".split() + mode
            process = subprocess.run(
                [sys.executable, script] + args,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=self.get_environment(directory),
                timeout=300,
            )
            output = process.stdout.decode("utf-8")
            self.assertNotIn("PyQt6", output, msg=mode)
            self.assertNotIn("Traceback", output, msg=mode)
            # There is no HackRF, which is reported by the process of the device
            self.assertEqual(process.returncode, 1, msg=output)
