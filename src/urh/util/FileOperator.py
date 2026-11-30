import os
import shutil
import tarfile
import tempfile
import zipfile

import numpy as np
from PyQt6.QtCore import QDir
from PyQt6.QtWidgets import QFileDialog, QMessageBox

from urh.ainterpretation import AutoInterpretation
from urh.cythonext import signal_functions
from urh.signalprocessing.IQArray import IQArray
from urh.util import SigMF
from urh.util.Errors import Errors
from urh.util.Logger import logger

archives = {}
""":type: dict of [str, str]
   :param: archives[extracted_filename] = filename"""

RECENT_PATH = QDir.homePath()

SIGNAL_FILE_EXTENSIONS_BY_TYPE = {
    np.int8: ".complex16s",
    np.uint8: ".complex16u",
    np.int16: ".complex32s",
    np.uint16: ".complex32u",
    np.float32: ".complex",
    np.complex64: ".complex",
}

SIGNAL_NAME_FILTERS_BY_TYPE = {
    np.int8: "Complex16 signed (*.complex16s *.cs8)",
    np.uint8: "Complex16 unsigned (*.complex16u *.cu8)",
    np.uint16: "Complex32 unsigned (*.complex32u *.cu16)",
    np.int16: "Complex32 signed (*.complex32s *.cs16)",
    np.float32: "Complex (*.complex)",
    np.complex64: "Complex (*.complex)",
}

EVERYTHING_FILE_FILTER = "All Files (*)"

SIGNAL_NAME_FILTERS = list(sorted(set(SIGNAL_NAME_FILTERS_BY_TYPE.values())))

COMPRESSED_COMPLEX_FILE_FILTER = "Compressed Complex File (*.coco)"
WAV_FILE_FILTER = "Waveform Audio File Format (*.wav *.wave)"
PROTOCOL_FILE_FILTER = "Protocol (*.proto.xml *.proto)"
BINARY_PROTOCOL_FILE_FILTER = "Binary Protocol (*.bin)"
WIRESHARK_FILE_FILTER = "Wireshark File (*.pcapng)"
PLAIN_BITS_FILE_FILTER = "Plain Bits (*.txt)"
FUZZING_FILE_FILTER = "Fuzzing Profile (*.fuzz.xml *.fuzz)"
SIMULATOR_FILE_FILTER = "Simulator Profile (*.sim.xml *.sim)"
TAR_FILE_FILTER = "Tar Archive (*.tar *.tar.gz *.tar.bz2)"
ZIP_FILE_FILTER = "Zip Archive (*.zip)"
SUB_FILE_FILTER = "Flipper Zero SubGHz RAW (*.sub)"
SIGMF_FILE_FILTER = "SigMF Recording (*{} *{})".format(
    SigMF.META_EXTENSION, SigMF.DATA_EXTENSION
)


def __get__name_filter_for_signals() -> str:
    return ";;".join(
        [EVERYTHING_FILE_FILTER]
        + SIGNAL_NAME_FILTERS
        + [
            COMPRESSED_COMPLEX_FILE_FILTER,
            WAV_FILE_FILTER,
            SUB_FILE_FILTER,
            SIGMF_FILE_FILTER,
        ]
    )


def get_open_dialog(
    directory_mode=False, parent=None, name_filter="full"
) -> QFileDialog:
    dialog = QFileDialog(parent=parent, directory=RECENT_PATH)

    if directory_mode:
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        dialog.setWindowTitle("Open Folder")
    else:
        dialog.setFileMode(QFileDialog.FileMode.ExistingFiles)
        dialog.setWindowTitle("Open Files")
        if name_filter == "full":
            name_filter = (
                __get__name_filter_for_signals()
                + ";;"
                + ";;".join(
                    [
                        PROTOCOL_FILE_FILTER,
                        BINARY_PROTOCOL_FILE_FILTER,
                        PLAIN_BITS_FILE_FILTER,
                        FUZZING_FILE_FILTER,
                        SIMULATOR_FILE_FILTER,
                        TAR_FILE_FILTER,
                        ZIP_FILE_FILTER,
                    ]
                )
            )
        elif name_filter == "signals_only":
            name_filter = __get__name_filter_for_signals()
        elif name_filter == "proto":
            name_filter = ";;".join([PROTOCOL_FILE_FILTER, BINARY_PROTOCOL_FILE_FILTER])
        elif name_filter == "fuzz":
            name_filter = FUZZING_FILE_FILTER
        elif name_filter == "simulator":
            name_filter = SIMULATOR_FILE_FILTER

        dialog.setNameFilter(name_filter)

    return dialog


def ask_save_file_name(
    initial_name: str, caption="Save signal", selected_name_filter=None
):
    global RECENT_PATH
    if caption == "Save signal":
        name_filter = __get__name_filter_for_signals()
    elif caption == "Save fuzzing profile":
        name_filter = FUZZING_FILE_FILTER
    elif caption == "Save encoding":
        name_filter = ""
    elif caption == "Save simulator profile":
        name_filter = SIMULATOR_FILE_FILTER
    elif caption == "Export spectrogram":
        name_filter = "Frequency Time (*.ft);;Frequency Time Amplitude (*.fta)"
    elif caption == "Save protocol":
        name_filter = ";;".join(
            [PROTOCOL_FILE_FILTER, BINARY_PROTOCOL_FILE_FILTER, WIRESHARK_FILE_FILTER]
        )
    elif caption == "Export demodulated":
        name_filter = ";;".join([WAV_FILE_FILTER, SUB_FILE_FILTER])
    else:
        name_filter = EVERYTHING_FILE_FILTER

    filename = None
    dialog = QFileDialog(directory=RECENT_PATH, caption=caption, filter=name_filter)
    dialog.setFileMode(QFileDialog.FileMode.AnyFile)
    dialog.setLabelText(QFileDialog.DialogLabel.Accept, "Save")
    dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)

    if selected_name_filter is not None:
        dialog.selectNameFilter(selected_name_filter)

    dialog.selectFile(initial_name)

    if dialog.exec():
        filename = dialog.selectedFiles()[0]

    if filename and not __confirm_overwriting_sigmf_recording(filename, caption):
        filename = None

    if filename:
        RECENT_PATH = os.path.split(filename)[0]

    return filename


def __confirm_overwriting_sigmf_recording(filename: str, caption: str) -> bool:
    """
    A SigMF recording is saved as two files, but the save dialog only asks before
    overwriting the selected one. So ask if only the other file of the recording exists.
    """
    if not SigMF.is_sigmf_file(filename) or os.path.exists(filename):
        return True

    other_filename = next(f for f in SigMF.get_filenames(filename) if f != filename)
    if not os.path.exists(other_filename):
        return True

    reply = QMessageBox.question(
        None,
        caption,
        "{} already exists and is part of the SigMF recording.\n"
        "Do you want to replace it?".format(os.path.basename(other_filename)),
    )
    return reply == QMessageBox.StandardButton.Yes


def ask_signal_file_name_and_save(
    signal_name: str,
    data,
    sample_rate=1e6,
    wav_only=False,
    parent=None,
    frequency=None,
    preset=None,
    default_frequency=None,
) -> str:
    if wav_only:
        if not signal_name.endswith(".wav") and not signal_name.endswith(".wave"):
            signal_name += ".wav"
        selected_name_filter = WAV_FILE_FILTER
    else:
        if not any(
            signal_name.endswith(e) for e in SIGNAL_NAME_FILTERS_BY_TYPE.values()
        ):
            try:
                dtype = next(
                    d for d in SIGNAL_FILE_EXTENSIONS_BY_TYPE.keys() if d == data.dtype
                )
                signal_name += SIGNAL_FILE_EXTENSIONS_BY_TYPE[dtype]
                selected_name_filter = SIGNAL_NAME_FILTERS_BY_TYPE[dtype]
            except StopIteration:
                selected_name_filter = None
        else:
            selected_name_filter = None

    filename = ask_save_file_name(
        signal_name, selected_name_filter=selected_name_filter
    )

    if filename:
        try:
            save_data(
                data,
                filename,
                sample_rate=sample_rate,
                frequency=frequency,
                preset=preset,
                default_frequency=default_frequency,
            )
        except Exception as e:
            Errors.exception(e)
            filename = None
    else:
        filename = None

    return filename


def get_binary_levels(
    demodulated, center, tolerance, modulation_type, samples_per_symbol
) -> np.ndarray:
    """
    Reduce a demodulated signal to the two levels of a Flipper Zero SubGhz RAW file.
    The pulses are detected like for the interpretation of a signal,
    that is, outliers are ignored according to the tolerance.

    :return: Level for each sample: 1 for high level (above center, i.e. carrier for ASK)
             and -1 for low level or pause
    """
    pulses = np.asarray(
        signal_functions.grab_pulse_lens(
            demodulated, center, tolerance, modulation_type, samples_per_symbol
        )
    )
    levels = np.where(pulses[:, 0] > 0, 1, -1).astype(np.int8)
    return np.repeat(levels, np.maximum(pulses[:, 1], 0))


def demodulate_ook(iq_array: IQArray) -> np.ndarray:
    """
    Demodulate IQ data as OOK using automatically detected parameters

    :return: Level for each sample, see get_binary_levels
    """
    params = AutoInterpretation.estimate(iq_array, modulation="OOK")
    if params is None:
        raise ValueError(
            "Could not find an OOK signal in the data. Flipper Zero files contain "
            "demodulated data, try to export the signal from its demodulated view."
        )

    demodulated = signal_functions.afp_demod(iq_array.data, params["noise"], "ASK", 2)
    return get_binary_levels(
        demodulated, params["center"], params["tolerance"], "ASK", params["bit_length"]
    )


def save_data(
    data,
    filename: str,
    sample_rate=1e6,
    num_channels=2,
    frequency=None,
    preset=None,
    keep_metadata=False,
    default_frequency=None,
):
    """
    Save the data in the format given by the extension of the filename

    :param frequency: center frequency of the data in Hz, None if unknown
    :param preset: Preset for Flipper Zero files (*.sub)
    :param keep_metadata: keep metadata of an existing SigMF recording
    :param default_frequency: frequency in Hz for formats that need one (*.sub),
                              used if the frequency of the data is unknown
    """
    if not isinstance(data, IQArray):
        data = IQArray(data)

    if filename.endswith(".wav"):
        data.export_to_wav(filename, num_channels, sample_rate)
    elif filename.endswith(".coco"):
        data.save_compressed(filename)
    elif filename.endswith(".sub"):
        if data.data.ndim == 2 and np.any(data.imag):
            # Flipper Zero files contain demodulated data, so demodulate IQ data first
            data = IQArray(demodulate_ook(data), skip_conversion=True)

        if not frequency or frequency <= 0:
            # A Flipper Zero file needs a frequency
            frequency = default_frequency
        if not frequency or frequency <= 0:
            frequency = 433920000

        data.export_to_sub(
            filename,
            frequency,
            "FuriHalSubGhzPresetOok650Async" if preset is None else preset,
            sample_rate,
        )
    elif SigMF.is_sigmf_file(filename):
        SigMF.write(filename, data.data, sample_rate, frequency, keep_metadata)
    else:
        data.tofile(filename)

    if filename in archives.keys():
        archive = archives[filename]
        if archive.endswith("zip"):
            rewrite_zip(archive)
        elif (
            archive.endswith("tar") or archive.endswith("bz2") or archive.endswith("gz")
        ):
            rewrite_tar(archive)


def save_signal(signal, keep_metadata=False):
    save_data(
        signal.iq_array.data,
        signal.filename,
        signal.sample_rate,
        frequency=signal.frequency,
        preset=signal.flipper_preset,
        keep_metadata=keep_metadata,
    )


def rewrite_zip(zip_name):
    tempdir = tempfile.mkdtemp()
    try:
        temp_name = os.path.join(tempdir, "new.zip")
        files_in_archive = [f for f in archives.keys() if archives[f] == zip_name]
        with zipfile.ZipFile(temp_name, "w") as zip_write:
            for filename in files_in_archive:
                zip_write.write(filename)
        shutil.move(temp_name, zip_name)
    finally:
        shutil.rmtree(tempdir)


def rewrite_tar(tar_name: str):
    tempdir = tempfile.mkdtemp()
    compression = ""
    if tar_name.endswith("gz"):
        compression = "gz"
    elif tar_name.endswith("bz2"):
        compression = "bz2"
    try:
        ext = "" if len(compression) == 0 else "." + compression
        temp_name = os.path.join(tempdir, "new.tar" + ext)
        files_in_archive = [f for f in archives.keys() if archives[f] == tar_name]
        with tarfile.open(temp_name, "w:" + compression) as tar_write:
            for file in files_in_archive:
                tar_write.add(file)
        shutil.move(temp_name, tar_name)
    finally:
        shutil.rmtree(tempdir)


def __extract_tar_member(tar: tarfile.TarFile, member: tarfile.TarInfo, temp_dir: str):
    """
    Extract a member of a tar archive that may have been made by somebody else.

    The member must not be able to leave temp_dir, neither by its name (absolute
    or with '..') nor with the help of links. Therefore only directories and the
    content of regular files are extracted, and only to a place inside of temp_dir.

    :return: name of the extracted file or directory, None if it was not extracted
    """
    extracted_filename = os.path.join(temp_dir, member.name)
    try:
        # Links are resolved, so links that already exist are considered, too
        root = os.path.realpath(temp_dir)
        target = os.path.realpath(extracted_filename)
        if os.path.commonpath([root, target]) != root:
            raise ValueError("Target is outside of {}".format(temp_dir))

        if member.isdir():
            os.makedirs(extracted_filename, exist_ok=True)
        elif member.isfile():
            os.makedirs(os.path.dirname(extracted_filename), exist_ok=True)
            with tar.extractfile(member) as source:
                with open(extracted_filename, "wb") as extracted_file:
                    shutil.copyfileobj(source, extracted_file)
        else:
            raise ValueError("Neither a file nor a directory")
    except (OSError, ValueError, tarfile.TarError) as e:
        logger.warning(
            "Did not extract {} from {}: {}".format(member.name, tar.name, e)
        )
        return None

    return extracted_filename


def uncompress_archives(file_names, temp_dir):
    """
    Extract each archive from the list of filenames.
    Normal files stay untouched.
    Add all files to the Recent Files.
    :type file_names: list of str
    :type temp_dir: str
    :rtype: list of str
    """
    result = []
    for filename in file_names:
        if (
            filename.endswith(".tar")
            or filename.endswith(".tar.gz")
            or filename.endswith(".tar.bz2")
        ):
            obj = tarfile.open(filename, "r")
            extracted_file_names = []
            for member in obj.getmembers():
                extracted_filename = __extract_tar_member(obj, member, temp_dir)
                if extracted_filename is None:
                    continue
                extracted_file_names.append(extracted_filename)
                archives[extracted_filename] = filename
            result.extend(extracted_file_names[:])
        elif filename.endswith(".zip"):
            obj = zipfile.ZipFile(filename)
            extracted_file_names = []
            for info in obj.infolist():
                # zipfile removes e.g. '..' from the name of a member,
                # so take the name that was really used for extracting.
                extracted_filename = obj.extract(info, path=temp_dir)
                if extracted_filename is None:
                    continue
                extracted_file_names.append(extracted_filename)
                archives[extracted_filename] = filename
            result.extend(extracted_file_names[:])
        else:
            result.append(filename)

    return result


def get_directory():
    directory = QFileDialog.getExistingDirectory(
        None,
        "Choose Directory",
        QDir.homePath(),
        QFileDialog.Option.ShowDirsOnly | QFileDialog.Option.DontResolveSymlinks,
    )
    return directory
