import hashlib
import io
import os
import shutil
import tarfile
import tempfile
from zipfile import ZipFile

import numpy as np
from PyQt6.QtCore import QDir
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QFileDialog

from tests.QtTestCase import QtTestCase
from urh.signalprocessing.IQArray import IQArray
from urh.util import FileOperator


class TestFileOperator(QtTestCase):
    def test_save_wav(self):
        temp_dir = tempfile.gettempdir()
        os.chdir(temp_dir)
        self.assertFalse(os.path.isfile("test.wav"))
        FileOperator.save_data(np.array([1, 2], dtype=np.int16), "test.wav")
        self.assertTrue(os.path.isfile("test.wav"))
        os.remove("test.wav")

    def test_uncompress_archives(self):
        temp_dir = tempfile.gettempdir()
        os.chdir(temp_dir)

        with tarfile.open("test.tar.gz", "w:gz") as tar:
            for name in ["1.complex", "2.complex", "3.complex"]:
                data = np.ones(10, dtype=np.complex64)
                data.tofile(name)
                tar.add(name)

        with ZipFile("test.zip", "w") as zip:
            for name in ["4.complex", "5.complex"]:
                data = np.ones(20, dtype=np.complex64)
                data.tofile(name)
                zip.write(name)

        self.form.add_files(
            FileOperator.uncompress_archives(
                ["test.tar.gz", "test.zip"], QDir.tempPath()
            )
        )
        self.assertEqual(len(self.form.signal_tab_controller.signal_frames), 5)

        tar_md5 = hashlib.md5(
            open(os.path.join(temp_dir, "test.tar.gz"), "rb").read()
        ).hexdigest()
        self.form.signal_tab_controller.signal_frames[0].signal.iq_array = IQArray(
            np.ones(5, dtype=np.complex64)
        )
        self.form.signal_tab_controller.signal_frames[0].signal.changed = True
        self.form.signal_tab_controller.signal_frames[0].ui.btnSaveSignal.click()

        tar_md5_after_save = hashlib.md5(
            open(os.path.join(temp_dir, "test.tar.gz"), "rb").read()
        ).hexdigest()
        self.assertNotEqual(tar_md5, tar_md5_after_save)

        zip_md5 = hashlib.md5(
            open(os.path.join(temp_dir, "test.zip"), "rb").read()
        ).hexdigest()
        self.form.signal_tab_controller.signal_frames[4].signal.iq_array = IQArray(
            np.ones(5, dtype=np.complex64)
        )
        self.form.signal_tab_controller.signal_frames[4].signal.changed = True
        self.form.signal_tab_controller.signal_frames[4].ui.btnSaveSignal.click()

        zip_md5_after_save = hashlib.md5(
            open(os.path.join(temp_dir, "test.zip"), "rb").read()
        ).hexdigest()
        self.assertNotEqual(zip_md5, zip_md5_after_save)

    def test_uncompress_tar_stays_in_temp_dir(self):
        """
        An archive may come from somebody else, so its members must not be able
        to choose a place outside of the directory it is extracted to.
        """
        base = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, base, ignore_errors=True)
        temp_dir = os.path.join(base, "temp")
        outside = os.path.join(base, "outside")
        os.mkdir(temp_dir)
        os.mkdir(outside)
        victim = os.path.join(outside, "victim.complex")
        with open(victim, "wb") as f:
            f.write(b"precious")

        tar_name = os.path.join(base, "signals.tar.gz")
        data = self.__write_tar(
            tar_name,
            [
                ("1.complex", tarfile.REGTYPE, ""),
                ("../outside/relative.complex", tarfile.REGTYPE, ""),
                ("sub/../../outside/relative2.complex", tarfile.REGTYPE, ""),
                (os.path.join(outside, "absolute.complex"), tarfile.REGTYPE, ""),
                (victim, tarfile.REGTYPE, ""),
                ("link", tarfile.SYMTYPE, outside),
                ("link/through_link.complex", tarfile.REGTYPE, ""),
                ("file_link.complex", tarfile.SYMTYPE, victim),
                ("file_link.complex", tarfile.REGTYPE, ""),
                ("hard_link.complex", tarfile.LNKTYPE, victim),
                ("fifo", tarfile.FIFOTYPE, ""),
                ("folder", tarfile.DIRTYPE, ""),
                ("sub/2.complex", tarfile.REGTYPE, ""),
            ],
        )

        result = FileOperator.uncompress_archives([tar_name], temp_dir)

        # Nothing was written outside
        self.assertEqual(os.listdir(outside), ["victim.complex"])
        with open(victim, "rb") as f:
            self.assertEqual(f.read(), b"precious")
        self.assertEqual(
            sorted(os.listdir(base)), ["outside", "signals.tar.gz", "temp"]
        )

        # Only directories and the content of files are extracted. This does not
        # harm, even if there is a link with the same name in the archive.
        expected = [
            os.path.join(temp_dir, "1.complex"),
            os.path.join(temp_dir, "link/through_link.complex"),
            os.path.join(temp_dir, "file_link.complex"),
            os.path.join(temp_dir, "folder"),
            os.path.join(temp_dir, "sub/2.complex"),
        ]
        self.assertEqual(result, expected)
        self.assertEqual(
            sorted(os.listdir(temp_dir)),
            ["1.complex", "file_link.complex", "folder", "link", "sub"],
        )
        self.assertFalse(os.path.islink(os.path.join(temp_dir, "link")))
        self.assertTrue(os.path.isdir(os.path.join(temp_dir, "folder")))
        for filename in expected:
            self.assertFalse(os.path.islink(filename))
            self.assertEqual(FileOperator.archives[filename], tar_name)
            if os.path.isfile(filename):
                with open(filename, "rb") as f:
                    self.assertEqual(f.read(), data)
                # No setuid or other special permissions from the archive
                self.assertEqual(os.stat(filename).st_mode & 0o7000, 0)

        self.form.add_files([f for f in result if os.path.isfile(f)])
        self.assertEqual(len(self.form.signal_tab_controller.signal_frames), 4)

    def test_uncompress_tar_does_not_follow_existing_links(self):
        """
        Archives are extracted to the directory for temporary files, where links
        can already exist. They must not lead the extracted files somewhere else.
        """
        base = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, base, ignore_errors=True)
        temp_dir = os.path.join(base, "temp")
        outside = os.path.join(base, "outside")
        os.mkdir(temp_dir)
        os.mkdir(outside)
        victim = os.path.join(outside, "victim.complex")
        with open(victim, "wb") as f:
            f.write(b"precious")

        try:
            os.symlink(outside, os.path.join(temp_dir, "dir_link"))
            os.symlink(victim, os.path.join(temp_dir, "file_link.complex"))
        except (OSError, NotImplementedError):
            self.skipTest("Symbolic links can not be created here")

        tar_name = os.path.join(base, "signals.tar")
        self.__write_tar(
            tar_name,
            [
                ("dir_link/1.complex", tarfile.REGTYPE, ""),
                ("file_link.complex", tarfile.REGTYPE, ""),
                ("2.complex", tarfile.REGTYPE, ""),
            ],
        )

        result = FileOperator.uncompress_archives([tar_name], temp_dir)

        self.assertEqual(os.listdir(outside), ["victim.complex"])
        with open(victim, "rb") as f:
            self.assertEqual(f.read(), b"precious")
        self.assertEqual(result, [os.path.join(temp_dir, "2.complex")])

    @staticmethod
    def __write_tar(tar_name: str, members: list) -> bytes:
        """
        Write a tar archive with members that the tools for creating archives
        would not write, but somebody who makes an archive on purpose can.

        :param members: name, type and link target of each member
        :return: content of each file in the archive
        """
        data = np.ones(10, dtype=np.complex64).tobytes()
        with tarfile.open(tar_name, "w:gz" if tar_name.endswith(".gz") else "w") as tar:
            for name, member_type, linkname in members:
                info = tarfile.TarInfo(name)
                info.type = member_type
                info.linkname = linkname
                info.mode = 0o4777
                if member_type == tarfile.REGTYPE:
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
                else:
                    tar.addfile(info)
        return data

    def test_uncompress_zip_returns_extracted_names(self):
        """
        zipfile removes things like '..' from the names of the members,
        so the extracted files have other names than the members.
        """
        base = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, base, ignore_errors=True)
        temp_dir = os.path.join(base, "temp")
        os.mkdir(temp_dir)

        data = np.ones(10, dtype=np.complex64).tobytes()
        zip_name = os.path.join(base, "signals.zip")
        with ZipFile(zip_name, "w") as zip:
            zip.writestr("1.complex", data)
            zip.writestr("../2.complex", data)
            zip.writestr("/3.complex", data)
            zip.writestr("folder/", b"")

        result = FileOperator.uncompress_archives([zip_name], temp_dir)

        self.assertEqual(sorted(os.listdir(base)), ["signals.zip", "temp"])
        self.assertEqual(
            result,
            [
                os.path.join(temp_dir, "1.complex"),
                os.path.join(temp_dir, "2.complex"),
                os.path.join(temp_dir, "3.complex"),
                os.path.join(temp_dir, "folder"),
            ],
        )
        self.assertTrue(os.path.isdir(result[3]))
        for filename in result:
            self.assertEqual(FileOperator.archives[filename], zip_name)

        self.form.add_files(result[:3])
        self.assertEqual(len(self.form.signal_tab_controller.signal_frames), 3)

    def test_get_open_dialog(self):
        d1 = FileOperator.get_open_dialog(directory_mode=False)
        self.assertEqual(d1.fileMode(), QFileDialog.FileMode.ExistingFiles)

        d2 = FileOperator.get_open_dialog(directory_mode=True)
        self.assertEqual(d2.fileMode(), QFileDialog.FileMode.Directory)
