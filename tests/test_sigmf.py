import hashlib
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock
from zipfile import ZipFile

import numpy as np
from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox

from tests.QtTestCase import QtTestCase
from tests.utils_testing import get_path_for_data_file
from urh import settings
from urh.controller.dialogs.ReceiveDialog import ReceiveDialog
from urh.controller.dialogs.SimulatorDialog import SimulatorDialog
from urh.signalprocessing.IQArray import IQArray
from urh.signalprocessing.Signal import Signal
from urh.util import FileOperator, SigMF
from urh.util.Errors import Errors


def write_recording(
    directory: str,
    name: str,
    datatype: str,
    values,
    dtype,
    global_info=None,
    captures=None,
    annotations=(),
):
    """
    Write a SigMF recording the way other applications do it

    :return: filename of metadata file, filename of dataset file
    """
    meta_filename = os.path.join(directory, name + ".sigmf-meta")
    data_filename = os.path.join(directory, name + ".sigmf-data")
    np.array(values, dtype=dtype).tofile(data_filename)

    metadata = {
        "global": {"core:datatype": datatype, "core:version": "1.2.0"},
        "captures": [{"core:sample_start": 0}] if captures is None else captures,
        "annotations": list(annotations),
    }
    metadata["global"].update({} if global_info is None else global_info)
    with open(meta_filename, "w") as f:
        json.dump(metadata, f)

    return meta_filename, data_filename


def read_metadata_file(filename: str) -> dict:
    with open(SigMF.get_filenames(filename)[0]) as f:
        return json.load(f)


class SigMFTestMixin(object):
    def create_temp_dir(self):
        self.temp_dir = tempfile.mkdtemp(prefix="urh_sigmf_test")
        self.addCleanup(shutil.rmtree, self.temp_dir, ignore_errors=True)

    def path(self, filename: str) -> str:
        return os.path.join(self.temp_dir, filename)

    def assert_valid_metadata_file(self, filename: str, version="1.0.0") -> dict:
        """
        Check a metadata file written by URH against the constraints of the
        SigMF specification v1.0.0 and the official JSON schema (sigmf-schema.json)

        :param version: expected core:version, URH keeps the one of an edited recording
        """
        meta_filename, data_filename = SigMF.get_filenames(filename)
        metadata = read_metadata_file(filename)
        self.assertEqual(set(metadata), {"global", "captures", "annotations"})

        global_info = metadata["global"]
        # ABNF of the dataset format in SigMF v1.0.0
        self.assertRegex(
            global_info["core:datatype"],
            r"^(c|r)((f32|i32|i16|u32|u16)(_le|_be)|i8|u8)$",
        )
        self.assertEqual(global_info["core:version"], version)
        self.assertIs(type(global_info["core:num_channels"]), int)
        self.assertEqual(global_info["core:num_channels"], 1)
        self.assertIs(type(global_info["core:recorder"]), str)
        if "core:sample_rate" in global_info:
            self.assertIn(type(global_info["core:sample_rate"]), (int, float))
            self.assertGreater(global_info["core:sample_rate"], 0)
            self.assertLessEqual(global_info["core:sample_rate"], 1e12)

        with open(data_filename, "rb") as f:
            sha512 = hashlib.sha512(f.read()).hexdigest()
        self.assertEqual(global_info["core:sha512"], sha512)

        # The dataset written by URH is a conforming one that starts with sample 0
        for key in (
            "core:dataset",
            "core:metadata_only",
            "core:offset",
            "core:trailing_bytes",
        ):
            self.assertNotIn(key, global_info)

        self.assertEqual(len(metadata["captures"]), 1)
        capture = metadata["captures"][0]
        self.assertNotIn("core:header_bytes", capture)
        self.assertNotIn("core:global_index", capture)
        self.assertIs(type(capture["core:sample_start"]), int)
        self.assertEqual(capture["core:sample_start"], 0)
        if "core:frequency" in capture:
            self.assertIn(type(capture["core:frequency"]), (int, float))
            self.assertLessEqual(abs(capture["core:frequency"]), 1e12)
        self.assertEqual(metadata["annotations"], [])

        return metadata


class TestSigMF(SigMFTestMixin, unittest.TestCase):
    def setUp(self):
        self.create_temp_dir()

    def test_filenames(self):
        self.assertTrue(SigMF.is_sigmf_file("/tmp/test.sigmf-meta"))
        self.assertTrue(SigMF.is_sigmf_file("/tmp/test.sigmf-data"))
        self.assertFalse(SigMF.is_sigmf_file("/tmp/test.complex"))
        self.assertFalse(SigMF.is_sigmf_file("/tmp/test.sigmf"))

        expected = ("/tmp/my.test.sigmf-meta", "/tmp/my.test.sigmf-data")
        self.assertEqual(SigMF.get_filenames("/tmp/my.test.sigmf-meta"), expected)
        self.assertEqual(SigMF.get_filenames("/tmp/my.test.sigmf-data"), expected)

        # Names that consist of the extension only
        expected = ("/tmp/.sigmf-meta", "/tmp/.sigmf-data")
        self.assertEqual(SigMF.get_filenames("/tmp/.sigmf-meta"), expected)
        self.assertEqual(SigMF.get_filenames("/tmp/.sigmf-data"), expected)

        for filename in ("/tmp/test.complex", "/tmp/test.sigmf-datax", "/tmp/a.sigmf"):
            with self.assertRaises(ValueError):
                SigMF.get_filenames(filename)

    def test_read_datatypes(self):
        # datatype, numpy data type, values in file, expected data type, expected values
        test_cases = [
            ("cf32_le", "<f4", [0.5, -0.25, 1, -1], np.float32, [0.5, -0.25, 1, -1]),
            ("cf32_be", ">f4", [0.5, -0.25, 1, -1], np.float32, [0.5, -0.25, 1, -1]),
            ("cf64_le", "<f8", [0.5, -0.25, 1, -1], np.float32, [0.5, -0.25, 1, -1]),
            ("cf64_be", ">f8", [0.5, -0.25, 1, -1], np.float32, [0.5, -0.25, 1, -1]),
            ("ci8", "i1", [-128, 0, 127, 5], np.int8, [-128, 0, 127, 5]),
            ("cu8", "u1", [0, 128, 255, 133], np.int8, [-128, 0, 127, 5]),
            ("ci16_le", "<i2", [-32768, 0, 32767, 258], np.int16, None),
            ("ci16_be", ">i2", [-32768, 0, 32767, 258], np.int16, None),
            # The datatype is defined in ABNF, where strings are case insensitive
            ("CI16_BE", ">i2", [-32768, 0, 32767, 258], np.int16, None),
            # Without endianness little endian is assumed
            ("ci16", "<i2", [-32768, 0, 32767, 258], np.int16, None),
            (
                "cu16_le",
                "<u2",
                [0, 32768, 65535, 33026],
                np.int16,
                [-32768, 0, 32767, 258],
            ),
            (
                "cu16_be",
                ">u2",
                [0, 32768, 65535, 33026],
                np.int16,
                [-32768, 0, 32767, 258],
            ),
            (
                "ci32_le",
                "<i4",
                [-(2**31), 0, 2**30, 2**24],
                np.float32,
                [-1, 0, 0.5, 2**-7],
            ),
            (
                "ci32_be",
                ">i4",
                [-(2**31), 0, 2**30, 2**24],
                np.float32,
                [-1, 0, 0.5, 2**-7],
            ),
            (
                "cu32_le",
                "<u4",
                [0, 2**31, 2**31 + 2**30, 2**31 + 5],
                np.float32,
                [-1, 0, 0.5, 5 * 2**-31],
            ),
            (
                "cu32_be",
                ">u4",
                [0, 2**31, 2**31 + 2**30, 2**31 + 5],
                np.float32,
                [-1, 0, 0.5, 5 * 2**-31],
            ),
        ]
        for datatype, dtype, values, expected_dtype, expected_values in test_cases:
            expected_values = values if expected_values is None else expected_values
            expected = np.array(expected_values, dtype=expected_dtype).reshape((2, 2))
            # It must not matter which of the two files is given
            for filename in write_recording(
                self.temp_dir, datatype, datatype, values, dtype
            ):
                with self.subTest(datatype=datatype, filename=filename):
                    iq_array = IQArray.from_file(filename)
                    self.assertEqual(iq_array.dtype, expected_dtype)
                    self.assertTrue(iq_array.dtype.isnative)
                    self.assertTrue(np.array_equal(iq_array.data, expected))

                    data, sample_rate, frequency = SigMF.read(filename)
                    self.assertTrue(np.array_equal(data, expected.flatten()))
                    self.assertIsNone(sample_rate)
                    self.assertIsNone(frequency)

    def test_read_sample_rate_and_frequency(self):
        def read(global_info, captures):
            filename, _ = write_recording(
                self.temp_dir, "test", "ci8", [1, 2], "i1", global_info, captures
            )
            return SigMF.read_metadata(filename)

        self.assertEqual(
            read(
                {"core:sample_rate": 2000000},
                [
                    {"core:sample_start": 0, "core:frequency": 433920000},
                    {"core:sample_start": 1, "core:frequency": 868300000},
                ],
            ),
            (np.dtype(np.int8), 2e6, 433.92e6),
        )
        self.assertEqual(
            read({"core:sample_rate": 0.5}, [{"core:sample_start": 0}]),
            (np.dtype(np.int8), 0.5, None),
        )
        self.assertEqual(
            read({}, [{"core:sample_start": 0, "core:frequency": 0}]),
            (np.dtype(np.int8), None, 0),
        )
        # captures may be empty
        self.assertEqual(read({}, []), (np.dtype(np.int8), None, None))

        # invalid values are ignored
        for sample_rate in (0, -1e6, "1e6", None, True, 1e13):
            with self.subTest(sample_rate=sample_rate):
                self.assertIsNone(read({"core:sample_rate": sample_rate}, [])[1])
        for frequency in ("433e6", None, True, 1e13):
            with self.subTest(frequency=frequency):
                captures = [{"core:sample_start": 0, "core:frequency": frequency}]
                self.assertIsNone(read({}, captures)[2])

    def test_read_unsupported_recordings(self):
        def assert_error(regex, datatype="ci8", global_info=None, captures=None):
            for filename in write_recording(
                self.temp_dir,
                "test",
                datatype,
                [1, 2, 3, 4],
                "i1",
                global_info,
                captures,
            ):
                with self.assertRaisesRegex(ValueError, regex):
                    SigMF.read_metadata(filename)
                with self.assertRaisesRegex(ValueError, regex):
                    IQArray.from_file(filename)

        # real valued samples
        assert_error("complex", datatype="rf32_le")
        assert_error("complex", datatype="ri16_be")
        assert_error("complex", datatype="ru8")
        # unknown data types
        assert_error("datatype", datatype="cf16_le")
        assert_error("datatype", datatype="cf32_xe")
        assert_error("datatype", datatype="")
        assert_error("datatype", datatype=None)
        assert_error("datatype", datatype=42)
        # multiple channels
        assert_error("channels", global_info={"core:num_channels": 2})
        # non-conforming datasets
        assert_error("non-conforming", global_info={"core:dataset": "other.raw"})
        assert_error("non-conforming", global_info={"core:trailing_bytes": 4})
        assert_error(
            "non-conforming",
            captures=[{"core:sample_start": 0, "core:header_bytes": 16}],
        )

        # values that do not make the dataset non-conforming
        filename, _ = write_recording(
            self.temp_dir,
            "test",
            "ci8",
            [1, 2, 3, 4],
            "i1",
            {"core:dataset": "test.sigmf-data", "core:trailing_bytes": 0},
            [{"core:sample_start": 0, "core:header_bytes": 0}],
        )
        self.assertEqual(IQArray.from_file(filename).num_samples, 2)

    def test_read_invalid_metadata(self):
        meta_filename, data_filename = write_recording(
            self.temp_dir, "test", "ci8", [1, 2, 3, 4], "i1"
        )
        invalid = [
            "",
            "no json",
            "[]",
            "42",
            "null",
            "{}",
            '{"global": []}',
            '{"global": null}',
            '{"global": "cf32_le"}',
            '{"global": {}}',
            '{"global": {"core:datatype": "ci8"}, "captures": null}',
            '{"global": {"core:datatype": "ci8"}, "captures": 5}',
            '{"global": {"core:datatype": "ci8"}, "captures": [1, 2]}',
            '{"global": {"core:datatype": "ci8"}, "captures": {"a": 1}}',
            '{"global": {"core:datatype": "ci8"}, "captures": "abc"}',
            "[" * 100000,
        ]
        for content in invalid:
            with open(meta_filename, "w") as f:
                f.write(content)

            for filename in (meta_filename, data_filename):
                with self.subTest(content=content[:60], filename=filename):
                    with self.assertRaises(ValueError):
                        SigMF.read_metadata(filename)
                    with self.assertRaises(ValueError):
                        SigMF.read(filename)

        # captures and annotations are not needed for loading
        with open(meta_filename, "w") as f:
            f.write('{"global": {"core:datatype": "ci8"}}')
        self.assertEqual(IQArray.from_file(data_filename).num_samples, 2)

    def test_read_missing_file(self):
        meta_filename, data_filename = write_recording(
            self.temp_dir, "test", "ci8", [1, 2, 3, 4], "i1"
        )
        os.remove(data_filename)
        for filename in (meta_filename, data_filename):
            with self.assertRaisesRegex(OSError, "test.sigmf-data"):
                SigMF.read_metadata(filename)

        meta_filename, data_filename = write_recording(
            self.temp_dir, "test", "ci8", [1, 2, 3, 4], "i1"
        )
        os.remove(meta_filename)
        for filename in (meta_filename, data_filename):
            # The message tells how the dataset can be opened without metadata
            with self.assertRaisesRegex(OSError, r"test\.sigmf-meta.*\.complex"):
                SigMF.read_metadata(filename)

    def test_write(self):
        data = np.array([[-32768, 0], [32767, 258], [1, -1]], dtype=np.int16)

        # It must not matter which of the two files is given
        for i, extension in enumerate((".sigmf-meta", ".sigmf-data")):
            filename = self.path("test{}{}".format(i, extension))
            FileOperator.save_data(
                IQArray(data), filename, sample_rate=2e6, frequency=433.92e6
            )
            meta_filename, data_filename = SigMF.get_filenames(filename)
            self.assertTrue(os.path.isfile(meta_filename))
            self.assertTrue(os.path.isfile(data_filename))

            with open(data_filename, "rb") as f:
                self.assertEqual(f.read(), data.astype("<i2").tobytes())

            metadata = self.assert_valid_metadata_file(filename)
            self.assertEqual(metadata["global"]["core:datatype"], "ci16_le")
            self.assertEqual(metadata["global"]["core:sample_rate"], 2e6)
            self.assertEqual(
                metadata["captures"],
                [{"core:sample_start": 0, "core:frequency": 433.92e6}],
            )

            loaded, sample_rate, frequency = SigMF.read(filename)
            self.assertTrue(np.array_equal(loaded, data.flatten()))
            self.assertEqual(sample_rate, 2e6)
            self.assertEqual(frequency, 433.92e6)

    def test_write_datatypes(self):
        test_cases = [
            (np.int8, "ci8", "i1", [-128, 0, 127, 5]),
            (np.uint8, "cu8", "u1", [0, 128, 255, 133]),
            (np.int16, "ci16_le", "<i2", [-32768, 0, 32767, 258]),
            (np.uint16, "cu16_le", "<u2", [0, 32768, 65535, 33026]),
            (np.float32, "cf32_le", "<f4", [0.5, -0.25, 1, -1]),
            # URH works with 32 bit floats, so 64 bit floats are saved as such
            (np.float64, "cf32_le", "<f4", [0.5, -0.25, 1, -1]),
        ]
        for dtype, datatype, file_dtype, values in test_cases:
            with self.subTest(dtype=dtype):
                data = np.array(values, dtype=dtype).reshape((2, 2))
                filename = self.path(datatype + ".sigmf-data")
                # sample rate and frequency are not known here
                IQArray(data).tofile(filename)

                metadata = self.assert_valid_metadata_file(filename)
                self.assertEqual(metadata["global"]["core:datatype"], datatype)
                self.assertNotIn("core:sample_rate", metadata["global"])
                self.assertEqual(metadata["captures"], [{"core:sample_start": 0}])

                on_disk = np.fromfile(filename, dtype=file_dtype)
                self.assertTrue(np.array_equal(on_disk, data.flatten()))

    def test_write_invalid(self):
        filename = self.path("test.sigmf-data")
        data = np.array([[1, 2], [3, 4]], dtype=np.int16)

        # values that are not allowed by the SigMF schema are not written
        for sample_rate in (0, -1, None, float("nan"), float("inf"), 1e13):
            with self.subTest(sample_rate=sample_rate):
                SigMF.write(filename, data, sample_rate, float("nan"))
                metadata = self.assert_valid_metadata_file(filename)
                self.assertNotIn("core:sample_rate", metadata["global"])
                self.assertNotIn("core:frequency", metadata["captures"][0])

        # numpy numbers
        SigMF.write(filename, data, np.float32(1e6), np.int64(433920000))
        metadata = self.assert_valid_metadata_file(filename)
        self.assertEqual(metadata["global"]["core:sample_rate"], 1e6)
        self.assertEqual(metadata["captures"][0]["core:frequency"], 433.92e6)

        os.remove(self.path("test.sigmf-data"))
        os.remove(self.path("test.sigmf-meta"))
        # Demodulated (real) data and unsupported data types
        for invalid_data in (
            np.array([1, 2, 3, 4], dtype=np.float32),
            np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32),
            np.array([[1, 2], [3, 4]], dtype=np.int64),
            np.array([[1, 2], [3, 4]], dtype=np.float16),
        ):
            with self.assertRaises(ValueError):
                SigMF.write(filename, invalid_data, 1e6)
            self.assertEqual(os.listdir(self.temp_dir), [])

        # Not a file of a SigMF recording
        for invalid_filename in ("test.sigmf-datax", "test.complex"):
            with self.assertRaises(ValueError):
                SigMF.write(self.path(invalid_filename), data, 1e6)
            self.assertEqual(os.listdir(self.temp_dir), [])

    def test_write_keeps_metadata(self):
        global_info = {
            "core:version": "1.2.0",
            "core:sample_rate": 1000000,
            "core:num_channels": 1,
            "core:sha512": "00" * 64,
            "core:offset": 100,
            "core:trailing_bytes": 0,
            "core:dataset": "test.sigmf-data",
            "core:metadata_only": False,
            "core:author": "J\u00f6rg <joerg@example.com>",
            "core:description": "Remote control",
            "core:hw": "HackRF One",
            "core:license": "https://creativecommons.org/licenses/by/4.0/",
            "core:recorder": "Other SDR software",
            "core:extensions": [
                {"name": "antenna", "version": "1.0.0", "optional": True}
            ],
            "antenna:gain": 3,
        }
        captures = [
            {
                "core:sample_start": 100,
                "core:header_bytes": 0,
                "core:global_index": 5000,
                "core:frequency": 433920000,
                "core:datetime": "2023-10-05T12:00:00.5Z",
                "antenna:azimuth_angle": 42.5,
            },
            {"core:sample_start": 102, "core:frequency": 868300000},
        ]
        annotations = [{"core:sample_start": 101, "core:sample_count": 2}]
        kept_global_info = {
            key: global_info[key]
            for key in (
                "core:version",
                "core:author",
                "core:description",
                "core:hw",
                "core:license",
                "core:recorder",
                "core:extensions",
                "antenna:gain",
            )
        }

        def write_original_recording():
            return write_recording(
                self.temp_dir,
                "test",
                "cu8",
                [0, 128, 255, 133, 10, 20, 30, 40],
                "u1",
                global_info,
                captures,
                annotations,
            )

        # The recording was loaded, the first sample was removed and it is saved again
        edited = np.array([[127, 5], [-118, -108], [-98, -88]], dtype=np.int8)
        for filename in write_original_recording():
            with self.subTest(filename=filename):
                write_original_recording()
                SigMF.write(filename, edited, 2e6, 868.3e6, keep_metadata=True)
                metadata = self.assert_valid_metadata_file(filename, version="1.2.0")
                self.assertEqual(
                    metadata["global"],
                    {
                        "core:datatype": "ci8",
                        "core:num_channels": 1,
                        "core:sample_rate": 2e6,
                        "core:sha512": hashlib.sha512(edited).hexdigest(),
                        **kept_global_info,
                    },
                )
                self.assertEqual(
                    metadata["captures"],
                    [
                        {
                            "core:sample_start": 0,
                            "core:frequency": 868.3e6,
                            "core:datetime": "2023-10-05T12:00:00.5Z",
                            "antenna:azimuth_angle": 42.5,
                        }
                    ],
                )
                loaded, sample_rate, frequency = SigMF.read(filename)
                self.assertTrue(np.array_equal(loaded, edited.flatten()))
                self.assertEqual((sample_rate, frequency), (2e6, 868.3e6))

        # Sample rate and frequency of the recording are not kept if URH has no valid ones
        write_original_recording()
        SigMF.write(self.path("test.sigmf-data"), edited, keep_metadata=True)
        metadata = self.assert_valid_metadata_file(
            self.path("test.sigmf-data"), version="1.2.0"
        )
        self.assertNotIn("core:sample_rate", metadata["global"])
        self.assertNotIn("core:frequency", metadata["captures"][0])
        self.assertEqual(metadata["global"]["core:author"], global_info["core:author"])

        # By default nothing is kept, e.g. if another signal is saved under this name
        write_original_recording()
        SigMF.write(self.path("test.sigmf-data"), edited, 2e6, 868.3e6)
        metadata = self.assert_valid_metadata_file(self.path("test.sigmf-data"))
        self.assertEqual(
            set(metadata["global"]),
            {
                "core:datatype",
                "core:version",
                "core:num_channels",
                "core:sha512",
                "core:recorder",
                "core:sample_rate",
            },
        )
        self.assertIn("Universal Radio Hacker", metadata["global"]["core:recorder"])
        self.assertEqual(
            metadata["captures"],
            [{"core:sample_start": 0, "core:frequency": 868.3e6}],
        )

    def test_write_with_unusable_metadata_to_keep(self):
        filename = self.path("test.sigmf-meta")
        data = np.array([[1, 2], [3, 4]], dtype=np.int16)

        # There is nothing to keep, so the metadata is written from scratch
        SigMF.write(filename, data, 1e6, keep_metadata=True)
        expected = read_metadata_file(filename)
        self.assert_valid_metadata_file(filename)

        for content in (
            "",
            "no json",
            "[]",
            "42",
            '{"global": []}',
            '{"global": "cf32_le"}',
            '{"global": {"core:author": "me"}, "captures": 5}',
            '{"global": {"core:author": "me"}, "captures": [1, 2]}',
            '{"global": {"core:author": "me"}, "captures": {"a": 1}}',
            '{"global": {"core:author": ' + "[" * 100000 + "}}",
        ):
            with self.subTest(content=content[:60]):
                with open(filename, "w") as f:
                    f.write(content)
                SigMF.write(filename, data, 1e6, keep_metadata=True)
                self.assertEqual(read_metadata_file(filename), expected)

        # It depends on the Python version if such metadata can be read and written
        with open(filename, "w") as f:
            f.write('{"global": {"core:author": ' + "[" * 1500 + "]" * 1500 + "}}")
        SigMF.write(filename, data, 1e6, keep_metadata=True)
        self.assertEqual(SigMF.read_metadata(filename), (np.dtype("<i2"), 1e6, None))

        # Only values that are needed for a valid metadata file get replaced
        with open(filename, "w") as f:
            f.write('{"global": {"core:version": 1, "core:recorder": 2, "a": [NaN]}}')
        SigMF.write(filename, data, 1e6, keep_metadata=True)
        metadata = read_metadata_file(filename)
        self.assertEqual(metadata["global"]["core:version"], "1.0.0")
        self.assertEqual(metadata["global"]["core:recorder"], 2)
        self.assertEqual(metadata["global"]["core:datatype"], "ci16_le")
        self.assertEqual(len(metadata["global"]["a"]), 1)
        self.assertEqual(metadata["captures"], [{"core:sample_start": 0}])

    def test_write_failure(self):
        """
        A failed save must not leave a dataset with metadata describing other samples
        """
        original = [0, 128, 255, 133, 10, 20]
        data = np.array([[1, 2], [3, 4]], dtype=np.int8)

        def write_original_recording(name: str):
            return write_recording(self.temp_dir, name, "cu8", original, "u1")

        def read_bytes(filename: str) -> bytes:
            with open(filename, "rb") as f:
                return f.read()

        # Metadata file can not be written: The dataset stays untouched
        meta_filename, data_filename = write_original_recording("no_meta")
        os.remove(meta_filename)
        os.mkdir(meta_filename)
        for keep_metadata in (False, True):
            with self.assertRaises(OSError):
                SigMF.write(data_filename, data, keep_metadata=keep_metadata)
            self.assertEqual(read_bytes(data_filename), bytes(original))

        # Dataset file can not be written: The metadata stays untouched
        meta_filename, data_filename = write_original_recording("no_data")
        metadata = read_bytes(meta_filename)
        os.remove(data_filename)
        os.mkdir(data_filename)
        for keep_metadata in (False, True):
            with self.assertRaises(OSError):
                SigMF.write(meta_filename, data, keep_metadata=keep_metadata)
            self.assertEqual(read_bytes(meta_filename), metadata)

    @unittest.skipUnless(os.path.exists("/dev/full"), "Needs a device without space")
    def test_write_failure_while_writing_dataset(self):
        meta_filename, data_filename = write_recording(
            self.temp_dir, "test", "cu8", [0, 128, 255, 133], "u1"
        )
        os.remove(data_filename)
        os.symlink("/dev/full", data_filename)
        data = np.array([[1, 2], [3, 4]], dtype=np.int8)
        with self.assertRaises(OSError):
            SigMF.write(meta_filename, data, keep_metadata=True)

        # The dataset is damaged now, so the old metadata must not describe it anymore
        with self.assertRaises(ValueError):
            SigMF.read_metadata(meta_filename)


class TestSigMFGUI(SigMFTestMixin, QtTestCase):
    def setUp(self):
        super().setUp()
        self.create_temp_dir()

    def copy_reference_recording(self) -> tuple:
        """
        Copy the recording, that was created with the official sigmf Python package,
        to the temp dir, so that it can be modified

        :return: filename of metadata file, filename of dataset file
        """
        for extension in (".sigmf-meta", ".sigmf-data"):
            shutil.copy(
                get_path_for_data_file("sigmf_reference" + extension), self.temp_dir
            )
        return self.path("sigmf_reference.sigmf-meta"), self.path(
            "sigmf_reference.sigmf-data"
        )

    def use_qt_file_dialogs(self):
        """
        Let the save dialog be the one of Qt on every platform, so that tests which
        create it (it is never shown) do not depend on the dialogs of the platform
        """
        attribute = Qt.ApplicationAttribute.AA_DontUseNativeDialogs
        self.addCleanup(
            QApplication.setAttribute, attribute, QApplication.testAttribute(attribute)
        )
        QApplication.setAttribute(attribute, True)

    @staticmethod
    def reference_samples() -> np.ndarray:
        # Recording is unsigned (cu16_be), URH works with signed values
        expected = np.empty((32, 2), dtype=np.int16)
        expected[:, 0] = 1000 * np.arange(32) - 32768
        expected[:, 1] = 32767 - 1000 * np.arange(32)
        return expected

    def test_load_signal(self):
        for extension in (".sigmf-meta", ".sigmf-data"):
            filename = get_path_for_data_file("sigmf_reference" + extension)
            signal = Signal(filename, "test", sample_rate=1e6)
            self.assertEqual(signal.iq_array.dtype, np.int16)
            self.assertTrue(
                np.array_equal(signal.iq_array.data, self.reference_samples())
            )
            self.assertEqual(signal.sample_rate, 250e3)
            self.assertEqual(signal.frequency, 433.92e6)
            self.assertEqual(
                signal.filename, get_path_for_data_file("sigmf_reference.sigmf-data")
            )
            self.assertFalse(signal.changed)
            self.assertFalse(signal.already_demodulated)
            self.assertEqual(signal.create_new(start=0, end=10).frequency, 433.92e6)

    def test_load_signal_without_sample_rate(self):
        filename, _ = write_recording(self.temp_dir, "test", "ci8", [1, 2, 3, 4], "i1")
        signal = Signal(filename, "test", sample_rate=5e6)
        self.assertEqual(signal.num_samples, 2)
        self.assertEqual(signal.sample_rate, 5e6)
        self.assertIsNone(signal.frequency)

    def test_save_signal(self):
        data = np.array([[0.5, -0.25], [1, -1], [0, 0.125]], dtype=np.float32)
        signal = Signal("", "test", sample_rate=2e6)
        signal.iq_array = IQArray(data)
        signal.frequency = 868.3e6

        signal.save_as(self.path("saved.sigmf-meta"))
        self.assertEqual(signal.name, "saved")
        # The recording is referenced by its dataset file, like a loaded one
        self.assertEqual(signal.filename, self.path("saved.sigmf-data"))
        metadata = self.assert_valid_metadata_file(self.path("saved.sigmf-meta"))
        self.assertEqual(metadata["global"]["core:datatype"], "cf32_le")
        self.assertEqual(metadata["global"]["core:sample_rate"], 2e6)
        self.assertEqual(metadata["captures"][0]["core:frequency"], 868.3e6)

        loaded = Signal(self.path("saved.sigmf-data"), "test")
        self.assertTrue(np.array_equal(loaded.iq_array.data, data))
        self.assertEqual(loaded.sample_rate, 2e6)
        self.assertEqual(loaded.frequency, 868.3e6)

    def test_open_recording(self):
        meta_filename = get_path_for_data_file("sigmf_reference.sigmf-meta")
        data_filename = get_path_for_data_file("sigmf_reference.sigmf-data")

        # Both files given, e.g. by selecting them in the open dialog or dropping them
        self.form.add_files([meta_filename, data_filename])
        self.assertEqual(self.form.signal_tab_controller.num_frames, 1)
        signal = self.form.signal_tab_controller.signal_frames[0].signal
        self.assertEqual(signal.name, "sigmf_reference")
        self.assertEqual(signal.filename, data_filename)
        self.assertEqual(signal.sample_rate, 250e3)
        self.assertEqual(signal.frequency, 433.92e6)
        self.assertTrue(np.array_equal(signal.iq_array.data, self.reference_samples()))
        self.assertEqual(self.form.file_proxy_model.open_files, {data_filename})

        self.form.close_all_files()
        self.assertEqual(self.form.file_proxy_model.open_files, set())

        # Only one of the files given
        for filename in (meta_filename, data_filename):
            self.form.add_files([filename])
            self.assertEqual(self.form.signal_tab_controller.num_frames, 1)
            signal = self.form.signal_tab_controller.signal_frames[0].signal
            self.assertEqual(signal.filename, data_filename)
            self.assertEqual(signal.num_samples, 32)
            self.form.close_all_files()

    def test_drop_recording(self):
        meta_filename = get_path_for_data_file("sigmf_reference.sigmf-meta")
        data_filename = get_path_for_data_file("sigmf_reference.sigmf-data")
        self.form.on_files_dropped(
            [QUrl.fromLocalFile(data_filename), QUrl.fromLocalFile(meta_filename)]
        )
        self.assertEqual(self.form.signal_tab_controller.num_frames, 1)
        signal = self.form.signal_tab_controller.signal_frames[0].signal
        self.assertEqual(signal.filename, data_filename)
        self.assertEqual(signal.sample_rate, 250e3)

    def test_open_recording_in_project(self):
        meta_filename, data_filename = self.copy_reference_recording()
        self.form.project_manager.set_project_folder(
            self.temp_dir, ask_for_new_project=False
        )
        self.form.add_files([meta_filename])
        signal = self.form.signal_tab_controller.signal_frames[0].signal
        self.assertEqual(signal.sample_rate, 250e3)
        signal.samples_per_symbol = 42
        self.form.save_project()
        self.form.close_project()
        self.assertEqual(self.form.signal_tab_controller.num_frames, 0)

        self.form.project_manager.set_project_folder(
            self.temp_dir, ask_for_new_project=False
        )
        self.assertEqual(self.form.signal_tab_controller.num_frames, 1)
        signal = self.form.signal_tab_controller.signal_frames[0].signal
        self.assertEqual(signal.filename, data_filename)
        self.assertEqual(signal.samples_per_symbol, 42)
        self.assertEqual(signal.sample_rate, 250e3)
        self.assertEqual(signal.frequency, 433.92e6)
        self.assertTrue(np.array_equal(signal.iq_array.data, self.reference_samples()))

    def test_open_recording_from_archive(self):
        meta_filename, data_filename = self.copy_reference_recording()
        archive = self.path("recording.zip")
        with ZipFile(archive, "w") as zip_file:
            zip_file.write(meta_filename, "sigmf_reference.sigmf-meta")
            zip_file.write(data_filename, "sigmf_reference.sigmf-data")

        extract_dir = self.path("extracted")
        os.mkdir(extract_dir)
        self.form.add_files(FileOperator.uncompress_archives([archive], extract_dir))
        self.assertEqual(self.form.signal_tab_controller.num_frames, 1)
        signal = self.form.signal_tab_controller.signal_frames[0].signal
        self.assertEqual(
            signal.filename, os.path.join(extract_dir, "sigmf_reference.sigmf-data")
        )
        self.assertTrue(np.array_equal(signal.iq_array.data, self.reference_samples()))

        # Saving the edited signal updates both files of the recording in the archive
        signal.crop_to_range(0, 8)
        signal.save()
        with ZipFile(archive) as zip_file:
            names = zip_file.namelist()
            self.assertEqual(len(names), 2)
            metadata = json.loads(
                zip_file.read(next(n for n in names if n.endswith(".sigmf-meta")))
            )
            data = zip_file.read(next(n for n in names if n.endswith(".sigmf-data")))
        self.assertEqual(metadata["global"]["core:datatype"], "ci16_le")
        self.assertEqual(
            metadata["global"]["core:sha512"], hashlib.sha512(data).hexdigest()
        )
        self.assertEqual(data, self.reference_samples()[0:8].astype("<i2").tobytes())

    def test_open_unsupported_recording(self):
        real_recording = write_recording(
            self.temp_dir, "real", "rf32_le", [1, 2, 3, 4], "<f4"
        )
        _, without_metadata = write_recording(
            self.temp_dir, "no_meta", "cf32_le", [1, 2, 3, 4], "<f4"
        )
        os.remove(self.path("no_meta.sigmf-meta"))
        without_dataset, _ = write_recording(
            self.temp_dir, "no_data", "cf32_le", [1, 2, 3, 4], "<f4"
        )
        os.remove(self.path("no_data.sigmf-data"))

        test_cases = [
            (real_recording[0], "rf32_le"),
            (real_recording[1], "rf32_le"),
            (without_metadata, "no_meta.sigmf-meta"),
            # The dialog tells how to open a dataset without metadata
            (without_metadata, ".complex"),
            (without_dataset, "no_data.sigmf-data"),
        ]
        for filename, expected_message in test_cases:
            with self.subTest(filename=filename):
                with mock.patch.object(Errors, "generic_error") as error_dialog:
                    self.form.add_files([filename])

                error_dialog.assert_called_once()
                self.assertIn(expected_message, error_dialog.call_args[0][2])
                self.assertEqual(self.form.signal_tab_controller.num_frames, 0)
                self.assertEqual(self.form.file_proxy_model.open_files, set())

    def test_edit_and_save_recording(self):
        meta_filename, data_filename = self.copy_reference_recording()
        self.form.add_files([meta_filename])
        frame = self.form.signal_tab_controller.signal_frames[0]
        frame.signal.crop_to_range(4, 12)
        self.assertTrue(frame.signal.changed)

        original_metadata = read_metadata_file(meta_filename)
        self.assertEqual(len(original_metadata["annotations"]), 1)

        frame.ui.btnSaveSignal.click()
        self.assertFalse(frame.signal.changed)

        # Samples are now saved in the data type URH works with
        metadata = self.assert_valid_metadata_file(meta_filename, version="1.2.6")
        self.assertEqual(metadata["global"]["core:datatype"], "ci16_le")
        self.assertEqual(metadata["global"]["core:sample_rate"], 250e3)
        self.assertEqual(metadata["captures"][0]["core:frequency"], 433.92e6)
        self.assertEqual(os.path.getsize(data_filename), 8 * 2 * 2)
        # Metadata that does not depend on the samples is kept
        self.assertEqual(
            metadata["global"]["core:description"],
            original_metadata["global"]["core:description"],
        )

        self.form.close_all_files()
        self.form.add_files([data_filename])
        signal = self.form.signal_tab_controller.signal_frames[0].signal
        self.assertTrue(
            np.array_equal(signal.iq_array.data, self.reference_samples()[4:12])
        )
        self.assertEqual(signal.sample_rate, 250e3)
        self.assertEqual(signal.frequency, 433.92e6)

    def test_save_signal_as(self):
        self.form.add_files([get_path_for_data_file("sigmf_reference.sigmf-meta")])
        self.add_signal_to_form("esaver.complex16s")
        sigmf_frame, raw_frame = self.form.signal_tab_controller.signal_frames

        with mock.patch.object(
            FileOperator, "ask_save_file_name", return_value=self.path("a.sigmf-meta")
        ):
            sigmf_frame.save_signal_as()
        metadata = self.assert_valid_metadata_file(self.path("a.sigmf-meta"))
        self.assertEqual(metadata["global"]["core:datatype"], "ci16_le")
        self.assertEqual(metadata["global"]["core:sample_rate"], 250e3)
        self.assertEqual(metadata["captures"][0]["core:frequency"], 433.92e6)
        # Other metadata of the loaded recording is only kept if it is saved in place
        self.assertNotIn("core:description", metadata["global"])
        saved = IQArray.from_file(self.path("a.sigmf-data"))
        self.assertTrue(np.array_equal(saved.data, self.reference_samples()))

        # No frequency is known for a raw signal
        raw_frame.signal.sample_rate = 2e6
        with mock.patch.object(
            FileOperator, "ask_save_file_name", return_value=self.path("b.sigmf-data")
        ):
            raw_frame.save_signal_as()
        metadata = self.assert_valid_metadata_file(self.path("b.sigmf-meta"))
        self.assertEqual(metadata["global"]["core:datatype"], "ci8")
        self.assertEqual(metadata["global"]["core:sample_rate"], 2e6)
        self.assertNotIn("core:frequency", metadata["captures"][0])
        saved = IQArray.from_file(self.path("b.sigmf-meta"))
        self.assertEqual(saved, raw_frame.signal.iq_array)

    def test_save_in_receive_dialog(self):
        settings.OVERWRITE_RECEIVE_BUFFER_SIZE = 600000
        self.dialog = ReceiveDialog(
            self.form.project_manager, testing_mode=True, parent=self.form
        )
        data = np.array([[1, 2], [3, 4], [0, 0]], dtype=np.int8)
        recording_device = mock.Mock(
            frequency=868.3e6,
            sample_rate=2e6,
            bandwidth=1e6,
            bandwidth_is_adjustable=True,
            data_timestamp=1700000000.0,
            data=data,
            current_index=2,
        )
        recording_device.name = "TestSDR"

        device = self.dialog.device
        self.dialog.device = recording_device
        try:
            with mock.patch.object(
                FileOperator,
                "ask_save_file_name",
                return_value=self.path("a.sigmf-meta"),
            ):
                self.dialog.on_save_clicked()

            # A device that can not be tuned has no center frequency
            recording_device.name = "SoundCard"
            recording_device.frequency = 0
            with mock.patch.object(
                FileOperator,
                "ask_save_file_name",
                return_value=self.path("sound.sigmf-meta"),
            ):
                self.dialog.on_save_clicked()
        finally:
            self.dialog.device = device

        metadata = self.assert_valid_metadata_file(self.path("sound.sigmf-meta"))
        self.assertEqual(metadata["global"]["core:sample_rate"], 2e6)
        self.assertNotIn("core:frequency", metadata["captures"][0])

        metadata = self.assert_valid_metadata_file(self.path("a.sigmf-meta"))
        self.assertEqual(metadata["global"]["core:datatype"], "ci8")
        self.assertEqual(metadata["global"]["core:sample_rate"], 2e6)
        self.assertEqual(metadata["captures"][0]["core:frequency"], 868.3e6)

        # Recorded files get opened when the dialog is closed
        self.assertEqual(len(self.dialog.recorded_files), 2)
        self.form.on_signals_recorded(self.dialog.recorded_files[:1])
        signal = self.form.signal_tab_controller.signal_frames[0].signal
        self.assertEqual(signal.filename, self.path("a.sigmf-data"))
        self.assertEqual(signal.sample_rate, 2e6)
        self.assertEqual(signal.frequency, 868.3e6)
        self.assertTrue(np.array_equal(signal.iq_array.data, data[:2]))
        self.assertEqual(
            self.form.file_proxy_model.open_files, {self.path("a.sigmf-data")}
        )

    def test_save_in_simulator_dialog(self):
        rx_device = mock.Mock(
            data=IQArray(np.array([[1, 2], [3, 4], [0, 0]], dtype=np.int8)),
            current_index=2,
            sample_rate=2e6,
        )
        dialog = mock.Mock()
        dialog.simulator.sniffer.rcv_device = rx_device
        with mock.patch.object(
            FileOperator, "ask_save_file_name", return_value=self.path("a.sigmf-data")
        ):
            SimulatorDialog.on_btn_save_rx_clicked(dialog)

        dialog.rx_file_saved.emit.assert_called_once_with(self.path("a.sigmf-data"))
        metadata = self.assert_valid_metadata_file(self.path("a.sigmf-data"))
        self.assertEqual(metadata["global"]["core:datatype"], "ci8")
        self.assertEqual(metadata["global"]["core:sample_rate"], 2e6)
        saved = IQArray.from_file(self.path("a.sigmf-data"))
        self.assertTrue(np.array_equal(saved.data, [[1, 2], [3, 4]]))

    def test_dialog_filters(self):
        self.use_qt_file_dialogs()
        sigmf_filter = "SigMF Recording (*.sigmf-meta *.sigmf-data)"
        for name_filter in ("full", "signals_only"):
            dialog = FileOperator.get_open_dialog(name_filter=name_filter)
            self.assertIn(sigmf_filter, dialog.nameFilters())

        save_dialog_filters = []

        def reject_save_dialog(dialog: QFileDialog) -> int:
            save_dialog_filters.extend(dialog.nameFilters())
            return 0

        # The save dialog is created, but not shown
        with mock.patch.object(QFileDialog, "exec", reject_save_dialog):
            self.assertIsNone(FileOperator.ask_save_file_name("signal.complex"))
        self.assertIn(sigmf_filter, save_dialog_filters)

    def test_confirm_overwriting_other_file_of_recording(self):
        """
        The save dialog asks before it overwrites the selected file,
        but saving a SigMF recording also overwrites the other file of the recording
        """
        meta_filename, data_filename = write_recording(
            self.temp_dir, "both", "ci8", [1, 2], "i1"
        )
        _, only_data = write_recording(self.temp_dir, "data", "ci8", [1, 2], "i1")
        os.remove(self.path("data.sigmf-meta"))
        only_meta, _ = write_recording(self.temp_dir, "meta", "ci8", [1, 2], "i1")
        os.remove(self.path("meta.sigmf-data"))
        self.use_qt_file_dialogs()

        def ask_save_file_name(selected_file: str, reply=None) -> tuple:
            """
            :return: filename returned for the file selected in the save dialog,
                     messages of the confirmation dialogs that were answered with reply
            """
            with mock.patch.object(
                QFileDialog, "exec", lambda dialog: 1
            ), mock.patch.object(
                QFileDialog, "selectedFiles", lambda dialog: [selected_file]
            ), mock.patch.object(
                QMessageBox, "question", return_value=reply
            ) as question:
                filename = FileOperator.ask_save_file_name("signal.complex")
            return filename, [call[0][2] for call in question.call_args_list]

        # Nothing gets overwritten, the dialog already asked or it is no SigMF recording
        for filename in (
            self.path("new.sigmf-meta"),
            self.path("new.sigmf-data"),
            meta_filename,
            data_filename,
            only_data,
            only_meta,
            self.path("data.complex"),
        ):
            self.assertEqual(ask_save_file_name(filename), (filename, []))

        # Only the file that was not selected exists
        for filename, existing_file in (
            (self.path("data.sigmf-meta"), "data.sigmf-data"),
            (self.path("meta.sigmf-data"), "meta.sigmf-meta"),
        ):
            for reply, expected_filename in (
                (QMessageBox.StandardButton.No, None),
                (QMessageBox.StandardButton.Yes, filename),
            ):
                saved_filename, messages = ask_save_file_name(filename, reply)
                self.assertEqual(saved_filename, expected_filename)
                self.assertEqual(len(messages), 1)
                self.assertIn(existing_file, messages[0])
