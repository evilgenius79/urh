import os
import tarfile
import tempfile
import wave

import numpy as np

from urh.cythonext.util import get_magnitudes
from urh.util import SigMF


class IQArray(object):
    def __init__(self, data: np.ndarray, dtype=None, n=None, skip_conversion=False):
        if data is None:
            self.__data = np.zeros((n, 2), dtype, order="C")
        else:
            if skip_conversion:
                self.__data = data
            else:
                self.__data = self.convert_array_to_iq(data)

        assert self.__data.dtype not in (np.complex64, np.complex128)

    def __getitem__(self, item):
        return self.__data[item]

    def __setitem__(self, key, value: np.ndarray):
        if isinstance(value, int) or isinstance(value, float):
            self.__data[key] = value
            return

        if isinstance(value, IQArray):
            value = value.data
        if value.dtype == np.complex64 or value.dtype == np.complex128:
            self.real[key] = value.real
            self.imag[key] = value.imag
        else:
            if value.ndim == 2:
                self.__data[key] = value
            else:
                self.__data[key] = value.reshape((-1, 2), order="C")

    def __len__(self):
        return len(self.__data)

    def __eq__(self, other):
        return np.array_equal(self.data, other.data)

    @property
    def num_samples(self):
        return self.__data.shape[0]

    @property
    def minimum(self):
        return self.min_max_for_dtype(self.__data.dtype)[0]

    @property
    def maximum(self):
        return self.min_max_for_dtype(self.__data.dtype)[1]

    @property
    def data(self):
        return self.__data

    @property
    def real(self):
        return self.__data[:, 0]

    @real.setter
    def real(self, value):
        self.__data[:, 0] = value

    @property
    def imag(self):
        return self.__data[:, 1]

    @imag.setter
    def imag(self, value):
        self.__data[:, 1] = value

    @property
    def magnitudes(self):
        return get_magnitudes(self.__data)

    @property
    def magnitudes_normalized(self):
        return self.magnitudes / np.sqrt(self.maximum**2.0 + self.minimum**2.0)

    @property
    def dtype(self):
        return self.__data.dtype

    def as_complex64(self):
        return self.convert_to(np.float32).flatten(order="C").view(np.complex64)

    def to_bytes(self):
        return self.__data.tobytes()

    def subarray(self, start=None, stop=None, step=None):
        return IQArray(np.ascontiguousarray(self[start:stop:step]))

    def insert_subarray(self, pos, subarray: np.ndarray):
        if subarray.ndim == 1:
            if subarray.dtype == np.complex64:
                subarray = subarray.view(np.float32).reshape((-1, 2), order="C")
            elif subarray.dtype == np.complex128:
                subarray = subarray.view(np.float64).reshape((-1, 2), order="C")
            else:
                subarray = subarray.reshape((-1, 2), order="C")

        self.__data = np.insert(self.__data, pos, subarray, axis=0)

    def apply_mask(self, mask: np.ndarray):
        self.__data = self.__data[mask]

    def tofile(self, filename: str):
        if filename.endswith(".complex16u") or filename.endswith(".cu8"):
            self.convert_to(np.uint8).tofile(filename)
        elif filename.endswith(".complex16s") or filename.endswith(".cs8"):
            self.convert_to(np.int8).tofile(filename)
        elif filename.endswith(".complex32u") or filename.endswith(".cu16"):
            self.convert_to(np.uint16).tofile(filename)
        elif filename.endswith(".complex32s") or filename.endswith(".cs16"):
            self.convert_to(np.int16).tofile(filename)
        elif SigMF.is_sigmf_file(filename):
            SigMF.write(filename, self.__data)
        else:
            self.convert_to(np.float32).tofile(filename)

    def convert_to(self, target_dtype) -> np.ndarray:
        if target_dtype == self.__data.dtype:
            return self.__data

        if self.__data.dtype == np.uint8:
            if target_dtype == np.int8:
                return np.add(self.__data, -128, dtype=np.int8, casting="unsafe")
            elif target_dtype == np.int16:
                return np.add(self.__data, -128, dtype=np.int16, casting="unsafe") << 8
            elif target_dtype == np.uint16:
                return self.__data.astype(np.uint16) << 8
            elif target_dtype == np.float32:
                return np.add(
                    np.multiply(self.__data, 1 / 128, dtype=np.float32),
                    -1.0,
                    dtype=np.float32,
                )

        if self.__data.dtype == np.int8:
            if target_dtype == np.uint8:
                return np.add(self.__data, 128, dtype=np.uint8, casting="unsafe")
            elif target_dtype == np.int16:
                return self.__data.astype(np.int16) << 8
            elif target_dtype == np.uint16:
                return np.add(self.__data, 128, dtype=np.uint16, casting="unsafe") << 8
            elif target_dtype == np.float32:
                return np.multiply(self.__data, 1 / 128, dtype=np.float32)

        if self.__data.dtype == np.uint16:
            if target_dtype == np.int8:
                return (
                    np.add(self.__data, -32768, dtype=np.int16, casting="unsafe") >> 8
                ).astype(np.int8)
            elif target_dtype == np.uint8:
                return (self.__data >> 8).astype(np.uint8)
            elif target_dtype == np.int16:
                return np.add(self.__data, -32768, dtype=np.int16, casting="unsafe")
            elif target_dtype == np.float32:
                return np.add(
                    np.multiply(self.__data, 1 / 32768, dtype=np.float32),
                    -1.0,
                    dtype=np.float32,
                )

        if self.__data.dtype == np.int16:
            if target_dtype == np.int8:
                return (self.__data >> 8).astype(np.int8)
            elif target_dtype == np.uint8:
                return (
                    np.add(self.__data, 32768, dtype=np.uint16, casting="unsafe") >> 8
                ).astype(np.uint8)
            elif target_dtype == np.uint16:
                return np.add(self.__data, 32768, dtype=np.uint16, casting="unsafe")
            elif target_dtype == np.float32:
                return np.multiply(self.__data, 1 / 32768, dtype=np.float32)

        if self.__data.dtype == np.float32:
            if target_dtype == np.int8:
                return np.multiply(self.__data, 127, dtype=np.float32).astype(np.int8)
            elif target_dtype == np.uint8:
                return np.multiply(
                    np.add(self.__data, 1.0, dtype=np.float32), 127, dtype=np.float32
                ).astype(np.uint8)
            elif target_dtype == np.int16:
                return np.multiply(self.__data, 32767, dtype=np.float32).astype(
                    np.int16
                )
            elif target_dtype == np.uint16:
                return np.multiply(
                    np.add(self.__data, 1.0, dtype=np.float32), 32767, dtype=np.float32
                ).astype(np.uint16)

        if target_dtype not in (np.uint8, np.int8, np.uint16, np.int16, np.float32):
            raise ValueError("Data type {} not supported".format(target_dtype))

        raise NotImplementedError(
            "Conversion from {} to {} not supported", self.__data.dtype, target_dtype
        )

    @staticmethod
    def from_file(filename: str):
        if filename.endswith(".complex16u") or filename.endswith(".cu8"):
            # two 8 bit unsigned integers
            return IQArray(
                IQArray(data=np.fromfile(filename, dtype=np.uint8)).convert_to(np.int8)
            )
        elif filename.endswith(".complex16s") or filename.endswith(".cs8"):
            # two 8 bit signed integers
            return IQArray(data=np.fromfile(filename, dtype=np.int8))
        elif filename.endswith(".complex32u") or filename.endswith(".cu16"):
            # two 16 bit unsigned integers
            return IQArray(
                IQArray(data=np.fromfile(filename, dtype=np.uint16)).convert_to(
                    np.int16
                )
            )
        elif filename.endswith(".complex32s") or filename.endswith(".cs16"):
            # two 16 bit signed integers
            return IQArray(data=np.fromfile(filename, dtype=np.int16))
        elif SigMF.is_sigmf_file(filename):
            # data type is given by the metadata file of the recording
            return IQArray(data=SigMF.read(filename)[0])
        else:
            return IQArray(data=np.fromfile(filename, dtype=np.float32))

    @staticmethod
    def from_real_signal(real_signal: np.ndarray):
        """
        Create complex (I/Q) data from a real-valued signal by calculating its
        analytic signal: I is the given signal and Q is its Hilbert transform,
        so that e.g. cos(wt) becomes exp(jwt). This way the instantaneous amplitude,
        frequency and phase of a real-valued signal (e.g. an audio recording)
        are accessible like for any other complex signal.

        The Hilbert transform is calculated in frequency domain
        (ideal Hilbert transformer), therefore the signal is treated as periodic.

        :param real_signal: one dimensional array of real-valued samples
        :return: IQArray with data type float32
        """
        n = len(real_signal)
        result = np.empty((n, 2), dtype=np.float32, order="C")
        result[:, 0] = real_signal

        if n > 0:
            # Hilbert transform: shift the phase of all positive frequencies by
            # -90 degrees. DC and (for even n) the Nyquist frequency have no
            # imaginary counterpart and are zeroed.
            spectrum = np.fft.rfft(real_signal)
            spectrum *= -1j
            spectrum[0] = 0
            if n % 2 == 0:
                spectrum[-1] = 0
            result[:, 1] = np.fft.irfft(spectrum, n)

        return IQArray(result)

    @staticmethod
    def convert_array_to_iq(arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 1:
            if arr.dtype == np.complex64:
                arr = arr.view(np.float32)
            elif arr.dtype == np.complex128:
                arr = arr.view(np.float64)
            if len(arr) % 2 == 0:
                return arr.reshape((-1, 2), order="C")
            else:  # ignore the last half sample to avoid a conversion error
                return arr[:-1].reshape((-1, 2), order="C")
        elif arr.ndim == 2:
            return arr
        else:
            raise ValueError("Too many dimensions")

    @staticmethod
    def min_max_for_dtype(dtype) -> tuple:
        if dtype in (np.float32, np.float64, np.complex64, np.complex128):
            return -1, 1
        else:
            return np.iinfo(dtype).min, np.iinfo(dtype).max

    @staticmethod
    def concatenate(*args):
        return IQArray(
            data=np.concatenate(
                [arr.data if isinstance(arr, IQArray) else arr for arr in args[0]]
            )
        )

    def save_compressed(self, filename):
        with tarfile.open(filename, "w:bz2") as tar_write:
            fd, tmp_name = tempfile.mkstemp()
            os.close(fd)  # only the name is needed, the file is written by tofile
            self.tofile(tmp_name)
            tar_write.add(tmp_name)
        os.remove(tmp_name)

    def export_to_wav(self, filename, num_channels, sample_rate):
        f = wave.open(filename, "w")
        f.setnchannels(num_channels)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(self.convert_to(np.int16))
        f.close()

    def export_to_sub(
        self,
        filename,
        frequency=433920000,
        preset="FuriHalSubGhzPresetOok650Async",
        sample_rate=1e6,
    ):
        """
        Export demodulated data as Flipper Zero SubGhz RAW file.
        Samples (first component for two components) greater than zero are
        high level (carrier), all other samples are low level.
        """
        values = self.__data if self.__data.ndim == 1 else self.__data[:, 0]
        levels = values > 0
        if len(levels) == 0:
            durations = []
        else:
            # Sample positions where a new level starts and number of samples per level
            starts = np.concatenate(
                ([0], np.flatnonzero(levels[1:] != levels[:-1]) + 1)
            )
            num_samples = np.diff(np.append(starts, len(levels)))
            durations = np.where(levels[starts], 1e6, -1e6) * num_samples / sample_rate

        self.write_sub_file(filename, durations, frequency, preset)

    @staticmethod
    def write_sub_file(
        filename,
        durations,
        frequency=433920000,
        preset="FuriHalSubGhzPresetOok650Async",
    ):
        """
        Write a Flipper Zero SubGhz RAW file.

        :param durations: Durations in microseconds, positive values for
                          high level (carrier) and negative values for low level
        """
        durations = np.asarray(durations, dtype=np.float64)
        # RAW_Data holds integers. Round the points in time where the level changes
        # instead of the durations, so that rounding errors do not sum up
        edges = np.rint(np.cumsum(np.abs(durations)))
        durations = np.sign(durations) * np.diff(edges, prepend=0)

        # RAW_Data values must not be zero, start with a high level
        # and change the sign with each value
        raw_data = []
        for duration in durations.astype(np.int64).tolist():
            if duration == 0 or (duration < 0 and len(raw_data) == 0):
                continue

            if len(raw_data) > 0 and (raw_data[-1] > 0) == (duration > 0):
                raw_data[-1] += duration
            else:
                raw_data.append(duration)

        with open(filename, "w") as subfile:
            subfile.write("Filetype: Flipper SubGhz RAW File\n")
            subfile.write("Version: 1\n")
            subfile.write("Frequency: {}\n".format(int(frequency)))
            subfile.write("Preset: {}\n".format(preset))
            subfile.write("Protocol: RAW\n")
            # Write data, at most 512 values per line
            for idx in range(0, len(raw_data), 512):
                values = " ".join(map(str, raw_data[idx : idx + 512]))
                subfile.write("RAW_Data: {}\n".format(values))
