import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

from urh import settings
from urh.dev.BackendHandler import BackendHandler, Backends


class TestBackendHandler(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.directory, ignore_errors=True)
        self.source_scripts_path = BackendHandler.get_gr_scripts_path()

    def __copy_scripts(self, *path):
        target = os.path.join(self.directory, *path)
        shutil.copytree(self.source_scripts_path, target, dirs_exist_ok=True)
        return target

    def __frozen(self, with_meipass: bool):
        exe_dir = os.path.join(self.directory, "app")
        os.makedirs(exe_dir, exist_ok=True)
        patches = [
            mock.patch.object(sys, "frozen", True, create=True),
            mock.patch.object(sys, "executable", os.path.join(exe_dir, "urh")),
        ]
        if with_meipass:
            patches.append(
                mock.patch.object(
                    sys, "_MEIPASS", os.path.join(exe_dir, "_internal"), create=True
                )
            )
        return patches

    def test_scripts_path_from_source(self):
        self.assertTrue(
            os.path.isfile(os.path.join(self.source_scripts_path, "hackrf_recv.py"))
        )
        self.assertTrue(
            os.path.isfile(os.path.join(self.source_scripts_path, "Initializer.py"))
        )

    def test_scripts_path_of_frozen_application(self):
        # Data files of a bundle are in an own directory for current PyInstaller
        # versions and next to the executable for old ones
        layouts = [
            (True, ("app", "_internal", "urh", "dev", "gr", "scripts")),
            (False, ("app", "urh", "dev", "gr", "scripts")),
            (False, ("app",)),
        ]
        for with_meipass, path in layouts:
            shutil.rmtree(os.path.join(self.directory, "app"), ignore_errors=True)
            expected = self.__copy_scripts(*path)
            patches = self.__frozen(with_meipass)
            for patch in patches:
                patch.start()
            try:
                self.assertEqual(
                    os.path.realpath(BackendHandler.get_gr_scripts_path()),
                    os.path.realpath(expected),
                    msg=str(path),
                )
            finally:
                for patch in patches:
                    patch.stop()

    def test_gnuradio_backend_of_frozen_application(self):
        old_value = settings.read("gnuradio_is_installed", -1, int)
        settings.write("gnuradio_is_installed", 1)
        patches = self.__frozen(with_meipass=True)
        for patch in patches:
            patch.start()
        try:
            # Scripts are missing in the bundle: no GNU Radio backend, but no error
            handler = BackendHandler()
            self.assertTrue(handler.gnuradio_is_installed)
            self.assertFalse(
                any(
                    Backends.grc in container.avail_backends
                    for container in handler.device_backends.values()
                )
            )

            self.__copy_scripts("app", "_internal", "urh", "dev", "gr", "scripts")
            handler.get_backends()
            for device in ("hackrf", "rtl-sdr", "usrp", "sdrplay"):
                self.assertIn(
                    Backends.grc, handler.device_backends[device].avail_backends
                )
        finally:
            for patch in patches:
                patch.stop()
            settings.write("gnuradio_is_installed", old_value)

    def test_pyinstaller_bundles_scripts(self):
        root = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..")
        helper = os.path.join(root, "data", "pyinstaller_helper.py")
        if not os.path.isfile(helper):
            self.skipTest("Not running from a source tree")

        destination = "/".join(BackendHandler.FROZEN_GR_SCRIPTS_DIR.split(os.sep))
        for filename in (helper, os.path.join(root, "data", "pyinstaller_macos.spec")):
            with open(filename) as f:
                self.assertIn(destination, f.read(), msg=filename)
