import io
import os
import shutil
import tarfile
import tempfile
import unittest
from unittest import mock

import numpy as np
from PyQt6.QtCore import QDir

from urh.signalprocessing.IQArray import IQArray
from urh.signalprocessing.Signal import Signal


class TestCompressedComplex(unittest.TestCase):
    """
    Compressed complex files (.coco) are tar archives with one member: the samples
    """

    def setUp(self):
        self.base = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.base, ignore_errors=True)

        # Own directory for temporary files, to see what is left there
        self.temp_dir = os.path.join(self.base, "temp")
        os.mkdir(self.temp_dir)
        patcher = mock.patch.object(QDir, "tempPath", lambda: self.temp_dir)
        patcher.start()
        self.addCleanup(patcher.stop)

        # A file that has nothing to do with the files that get loaded
        self.victim = os.path.join(self.base, "victim.complex")
        self.victim_data = np.arange(16, dtype=np.float32).tobytes()
        with open(self.victim, "wb") as f:
            f.write(self.victim_data)

    def __write_coco(self, member_name: str, data: bytes, linkname=None) -> str:
        filename = os.path.join(self.base, "signal.coco")
        with tarfile.open(filename, "w:bz2") as tar:
            info = tarfile.TarInfo(member_name)
            if linkname is None:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            else:
                info.type = tarfile.SYMTYPE
                info.linkname = linkname
                tar.addfile(info)
        return filename

    def __assert_only_signal_was_loaded(self):
        # The other file is untouched ...
        self.assertEqual(
            sorted(os.listdir(self.base)), ["signal.coco", "temp", "victim.complex"]
        )
        self.assertFalse(os.path.islink(self.victim))
        with open(self.victim, "rb") as f:
            self.assertEqual(f.read(), self.victim_data)

        # ... and nothing is left behind
        self.assertEqual(os.listdir(self.temp_dir), [])

    def test_save_and_load(self):
        data = np.array([0.5, -0.5, 0.25, -0.25, 1, -1], dtype=np.float32)
        filename = os.path.join(self.base, "signal.coco")
        IQArray(data).save_compressed(filename)

        signal = Signal(filename, "test")
        self.assertEqual(signal.iq_array.dtype, np.float32)
        self.assertEqual(signal.num_samples, 3)
        self.assertTrue(np.array_equal(signal.iq_array.data.flatten(), data))
        self.__assert_only_signal_was_loaded()

    def test_save_closes_temporary_file(self):
        """
        The samples are written to a temporary file before they are added to the
        archive. This file has to be closed, otherwise every save costs a file
        descriptor (and an open file can not be removed on Windows).
        """
        temporary_files = []
        mkstemp = tempfile.mkstemp

        def record_mkstemp(*args, **kwargs):
            fd, name = mkstemp(*args, **kwargs)
            temporary_files.append((fd, name))
            return fd, name

        filename = os.path.join(self.base, "signal.coco")
        with mock.patch.object(tempfile, "mkstemp", record_mkstemp):
            IQArray(np.zeros(4, dtype=np.float32)).save_compressed(filename)

        self.assertEqual(len(temporary_files), 1)
        fd, name = temporary_files[0]
        self.assertFalse(os.path.exists(name))
        with self.assertRaises(OSError):
            os.fstat(fd)  # raises if the file descriptor is closed

    def test_data_type_from_member_name(self):
        data = np.array([-128, 0, 0, 127], dtype=np.int8)
        signal = Signal(self.__write_coco("dir/x.complex16s", data.tobytes()), "test")
        self.assertEqual(signal.iq_array.dtype, np.int8)
        self.assertTrue(np.array_equal(signal.iq_array.data.flatten(), data))
        self.__assert_only_signal_was_loaded()

        data = np.array([0.5, -0.5], dtype=np.float32)
        for member_name in ("tmp/tmpfile", "x.c*u8?"):
            with self.subTest(member_name=member_name):
                signal = Signal(self.__write_coco(member_name, data.tobytes()), "test")
                self.assertEqual(signal.iq_array.dtype, np.float32)
                self.assertTrue(np.array_equal(signal.iq_array.data.flatten(), data))
                self.__assert_only_signal_was_loaded()

    def test_member_name_does_not_choose_a_file(self):
        """
        The file may have been made by somebody else. The name of its member must
        not lead to another file being overwritten and removed while loading.
        """
        data = np.zeros(4, dtype=np.float32).tobytes()

        for member_name in (
            self.victim,
            os.path.join("..", "victim.complex"),
            os.path.join("x", "..", "..", "victim.complex"),
        ):
            with self.subTest(member_name=member_name):
                signal = Signal(self.__write_coco(member_name, data), "test")
                self.assertEqual(signal.num_samples, 2)
                self.__assert_only_signal_was_loaded()

    def test_member_is_no_file(self):
        """
        A link as member must not be followed, it would load any file as signal
        """
        filename = self.__write_coco("link.complex", b"", linkname=self.victim)
        with self.assertRaises(ValueError):
            Signal(filename, "test")

        self.__assert_only_signal_was_loaded()
