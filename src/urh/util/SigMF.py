"""
Minimal support for recordings in the Signal Metadata Format (SigMF, https://sigmf.org).

A SigMF recording consists of a dataset file (*.sigmf-data) with the raw samples
and a metadata file (*.sigmf-meta) with the same base name describing them in JSON.
"""
import hashlib
import json
import os
import re

import numpy as np

from urh.version import VERSION

META_EXTENSION = ".sigmf-meta"
DATA_EXTENSION = ".sigmf-data"

# All fields written by URH are already defined in this version of the specification
SIGMF_VERSION = "1.0.0"

# Value ranges of the SigMF JSON schema
MAX_SAMPLE_RATE = 1e12
MAX_FREQUENCY = 1e12

# core:datatype as defined in the SigMF JSON schema, e.g. cf32_le, ci16_le or cu8
DATATYPE_PATTERN = re.compile(r"(c|r)(f32|f64|i32|i16|u32|u16|i8|u8)(_le|_be)?")
# core:version as defined in the SigMF JSON schema
VERSION_PATTERN = re.compile(r"\d+\.\d+\.\d")

# Fields of the global object and of a capture segment that are never kept from an
# existing recording: URH either sets them itself or they must not be present,
# because URH writes a conforming dataset that starts with the first sample.
REPLACED_GLOBAL_FIELDS = (
    "core:datatype",
    "core:num_channels",
    "core:sample_rate",
    "core:sha512",
    "core:dataset",
    "core:metadata_only",
    "core:offset",
    "core:trailing_bytes",
)
REPLACED_CAPTURE_FIELDS = (
    "core:sample_start",
    "core:frequency",
    "core:global_index",
    "core:header_bytes",
)


def is_sigmf_file(filename: str) -> bool:
    return filename.endswith(META_EXTENSION) or filename.endswith(DATA_EXTENSION)


def get_filenames(filename: str) -> tuple:
    """
    Get both filenames of a SigMF recording from either of them.

    :return: filename of the metadata file, filename of the dataset file
    :raises ValueError: if the filename has none of the two file extensions
    """
    for extension in (META_EXTENSION, DATA_EXTENSION):
        if filename.endswith(extension):
            base_name = filename[: -len(extension)]
            return base_name + META_EXTENSION, base_name + DATA_EXTENSION

    raise ValueError("{} is not a file of a SigMF recording".format(filename))


def _number_in_range(value, minimum: float, maximum: float):
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        return None

    return float(value) if minimum <= value <= maximum else None


def _load_metadata_file(meta_filename: str):
    with open(meta_filename, encoding="utf-8-sig") as f:
        try:
            return json.load(f)
        except (ValueError, RecursionError) as e:
            raise ValueError("{} is not valid JSON: {}".format(meta_filename, e))


def _get_metadata_to_keep(meta_filename: str) -> tuple:
    """
    Get the metadata of an existing recording that stays valid if its samples get
    replaced by an edited version of them: Everything except the fields describing
    the dataset file and the information that refers to sample positions, that is,
    the annotations and all capture segments after the first one.

    URH does not track how edits move the samples, so core:datetime of the first
    capture segment is kept as it is, even if samples were removed at the start.

    :return: fields of the global object and of the first capture segment to keep,
             both are empty if there is no metadata file that can be used
    """
    try:
        metadata = _load_metadata_file(meta_filename)
        global_info = {
            key: value
            for key, value in metadata["global"].items()
            if key not in REPLACED_GLOBAL_FIELDS
        }
        captures = metadata.get("captures", [])
        capture = {
            key: value
            for key, value in (captures[0].items() if len(captures) > 0 else [])
            if key not in REPLACED_CAPTURE_FIELDS
        }
        # Metadata that is nested too deep to be written again is not kept
        json.dumps([[global_info, capture]], indent=4)
    except (OSError, ValueError, RecursionError, AttributeError, KeyError, TypeError):
        return {}, {}

    version = global_info.get("core:version")
    if not isinstance(version, str) or VERSION_PATTERN.match(version) is None:
        global_info.pop("core:version", None)

    return global_info, capture


def read_metadata(filename: str) -> tuple:
    """
    Read the metadata of a SigMF recording and check if URH can load the recording.

    :param filename: metadata (*.sigmf-meta) or dataset (*.sigmf-data) file of the recording
    :return: numpy data type of the values in the dataset file,
             sample rate and center frequency in Hz (None if not given)
    :raises OSError: if a file of the recording can not be read
    :raises ValueError: if the metadata is invalid or describes an unsupported recording
    """
    meta_filename, data_filename = get_filenames(filename)
    if not os.path.isfile(meta_filename):
        raise FileNotFoundError(
            "Metadata file {} of the SigMF recording is missing. To open the dataset "
            "file as raw samples, give it the file extension of a raw signal, "
            "for example .complex for 32 bit floats".format(meta_filename)
        )

    metadata = _load_metadata_file(meta_filename)
    try:
        global_info = metadata["global"]
        datatype = global_info["core:datatype"]
        num_channels = global_info.get("core:num_channels", 1)
        captures = metadata.get("captures", [])
        # The dataset of a conforming recording contains nothing but samples
        # and is named like the metadata file
        non_conforming = (
            global_info.get("core:dataset", os.path.basename(data_filename))
            != os.path.basename(data_filename)
            or global_info.get("core:trailing_bytes", 0) != 0
            or any(capture.get("core:header_bytes", 0) != 0 for capture in captures)
        )
        sample_rate = global_info.get("core:sample_rate")
        frequency = captures[0].get("core:frequency") if len(captures) > 0 else None
    except (AttributeError, KeyError, TypeError):
        raise ValueError(
            "{} is not a valid SigMF metadata file".format(meta_filename)
        ) from None

    match = None
    if isinstance(datatype, str):
        match = DATATYPE_PATTERN.fullmatch(datatype.lower())
    if match is None:
        raise ValueError("Unknown SigMF datatype {}".format(datatype))

    if match.group(1) != "c":
        raise ValueError(
            "SigMF datatype {} is not supported: "
            "Only recordings with complex (IQ) samples can be loaded".format(datatype)
        )

    if num_channels != 1:
        raise ValueError(
            "SigMF recordings with multiple channels are not supported "
            "(core:num_channels is {})".format(num_channels)
        )

    if non_conforming:
        raise ValueError(
            "SigMF recordings with a non-conforming dataset (core:dataset, "
            "core:header_bytes or core:trailing_bytes) are not supported"
        )

    if not os.path.isfile(data_filename):
        raise FileNotFoundError(
            "Dataset file {} of the SigMF recording is missing".format(data_filename)
        )

    values = match.group(2)
    byteorder = ">" if match.group(3) == "_be" else "<"
    dtype = np.dtype("{}{}{}".format(byteorder, values[0], int(values[1:]) // 8))

    # zero is not a valid sample rate
    sample_rate = _number_in_range(sample_rate, 0, MAX_SAMPLE_RATE) or None
    frequency = _number_in_range(frequency, -MAX_FREQUENCY, MAX_FREQUENCY)

    return dtype, sample_rate, frequency


def read(filename: str) -> tuple:
    """
    Read a SigMF recording.

    :param filename: metadata (*.sigmf-meta) or dataset (*.sigmf-data) file of the recording
    :return: interleaved IQ values in a data type supported by URH (int8, int16 or float32),
             sample rate and center frequency in Hz (None if not given)
    """
    dtype, sample_rate, frequency = read_metadata(filename)
    data = np.fromfile(get_filenames(filename)[1], dtype=dtype)

    if not dtype.isnative:
        data = data.astype(dtype.newbyteorder("="))

    if dtype.kind == "u":
        # Shift unsigned values to the signed range, like it is done for unsigned raw files
        sign_bit = data.dtype.type(1 << (8 * dtype.itemsize - 1))
        data = (data ^ sign_bit).view("i{}".format(dtype.itemsize))

    if data.dtype == np.int32:
        # 32 bit integers are not supported by URH, so scale them to floats in [-1, 1)
        data = data.astype(np.float32)
        data *= 1 / 2**31
    elif data.dtype == np.float64:
        data = data.astype(np.float32)

    return data, sample_rate, frequency


def write(
    filename: str,
    data: np.ndarray,
    sample_rate=None,
    frequency=None,
    keep_metadata=False,
):
    """
    Write IQ samples as SigMF recording, that is,
    a dataset file (*.sigmf-data) and a metadata file (*.sigmf-meta) describing it.

    :param filename: metadata (*.sigmf-meta) or dataset (*.sigmf-data) file of the recording
    :param data: IQ samples as array with shape (number of samples, 2)
    :param sample_rate: sample rate in samples per second (optional)
    :param frequency: center frequency of the recording in Hz (optional)
    :param keep_metadata: keep the metadata of an existing recording that is still valid
                          for the given samples, used when a recording is saved in place
    """
    if data.ndim != 2 or data.shape[1] != 2:
        raise ValueError("Only complex (IQ) samples can be saved as SigMF recording")

    if data.dtype == np.float64:
        # URH works with 32 bit floats, 64 bit floats are not part of SigMF 1.0.0
        data = data.astype(np.float32)

    dtype = data.dtype
    datatype = "c{}{}".format(dtype.kind, 8 * dtype.itemsize)
    if DATATYPE_PATTERN.fullmatch(datatype) is None:
        raise ValueError(
            "Data type {} can not be saved as SigMF recording".format(dtype)
        )
    if dtype.itemsize > 1:
        datatype += "_le"

    meta_filename, data_filename = get_filenames(filename)

    data = np.ascontiguousarray(data, dtype=dtype.newbyteorder("<"))

    global_info = {
        "core:datatype": datatype,
        "core:version": SIGMF_VERSION,
        "core:num_channels": 1,
        "core:sha512": hashlib.sha512(data).hexdigest(),
        "core:recorder": "Universal Radio Hacker " + VERSION,
    }
    sample_rate = _number_in_range(sample_rate, 0, MAX_SAMPLE_RATE)
    if sample_rate:
        global_info["core:sample_rate"] = sample_rate

    capture = {"core:sample_start": 0}
    frequency = _number_in_range(frequency, -MAX_FREQUENCY, MAX_FREQUENCY)
    if frequency is not None:
        capture["core:frequency"] = frequency

    if keep_metadata:
        kept_global_info, kept_capture = _get_metadata_to_keep(meta_filename)
        global_info.update(kept_global_info)
        capture.update(kept_capture)

    metadata = {"global": global_info, "captures": [capture], "annotations": []}
    metadata_json = json.dumps(metadata, indent=4) + "\n"

    # A failed save must never leave a dataset together with metadata that describes
    # other samples, because such a recording is decoded wrong without any notice.
    # Therefore make sure the dataset file can be written before the old metadata
    # is discarded and write the new metadata only after the dataset was written.
    with open(data_filename, "ab"):
        pass
    with open(meta_filename, "w", encoding="utf-8") as meta_file:
        # Not ndarray.tofile, it does not report if the last bytes can not be written
        with open(data_filename, "wb") as data_file:
            data_file.write(data)
        meta_file.write(metadata_json)
