import os
import time
from datetime import datetime
from threading import Thread

import numpy as np
from PyQt6.QtCore import pyqtSignal, QObject
from urh.cythonext.signal_functions import grab_pulse_lens

from urh.ainterpretation import AutoInterpretation
from urh.dev.BackendHandler import BackendHandler, Backends
from urh.dev.VirtualDevice import VirtualDevice, Mode
from urh.signalprocessing.IQArray import IQArray
from urh.signalprocessing.Message import Message
from urh.signalprocessing.ProtocolAnalyzer import ProtocolAnalyzer
from urh.signalprocessing.Signal import Signal
from urh.util.Logger import logger


class ProtocolSniffer(ProtocolAnalyzer, QObject):
    """
    This class is used for live sniffing a protocol
    with certain signal parameters.
    """

    started = pyqtSignal()
    stopped = pyqtSignal()
    message_sniffed = pyqtSignal(int)

    BUFFER_SIZE_MB = 100

    def __init__(
        self,
        samples_per_symbol: int,
        center: float,
        center_spacing: float,
        noise: float,
        tolerance: int,
        modulation_type: str,
        bits_per_symbol: int,
        device: str,
        backend_handler: BackendHandler,
        network_raw_mode=False,
    ):
        signal = Signal("", "LiveSignal")
        signal.samples_per_symbol = samples_per_symbol
        signal.center = center
        signal.center_spacing = center_spacing
        signal.noise_threshold = noise
        signal.tolerance = tolerance
        signal.silent_set_modulation_type(modulation_type)
        signal.bits_per_symbol = bits_per_symbol
        ProtocolAnalyzer.__init__(self, signal)
        QObject.__init__(self, None)

        self.network_raw_mode = network_raw_mode
        self.backend_handler = backend_handler
        self.rcv_device = VirtualDevice(
            self.backend_handler,
            device,
            Mode.receive,
            resume_on_full_receive_buffer=True,
            raw_mode=network_raw_mode,
        )

        signal.iq_array = IQArray(None, self.rcv_device.data_type, 0)

        self.sniff_thread = Thread(target=self.check_for_data, daemon=True)

        self.rcv_device.started.connect(self.__emit_started)
        self.rcv_device.stopped.connect(self.__emit_stopped)

        self.__buffer = IQArray(None, np.float32, 0)
        self.__init_buffer()
        self.__current_buffer_index = 0

        self.reading_data = False
        self.adaptive_noise = False
        self.automatic_center = False

        self.pause_length = 0
        # Data below noise that was received before the current message
        self.__last_silent_data = None
        self.is_running = False

        self.store_messages = True

        self.__sniff_file = ""
        self.__store_data = True

    def __add_to_buffer(self, data: np.ndarray):
        n = len(data)
        if n + self.__current_buffer_index > len(self.__buffer):
            n = len(self.__buffer) - self.__current_buffer_index - 1
            logger.warning("Buffer of protocol sniffer is full")

        self.__buffer[
            self.__current_buffer_index : self.__current_buffer_index + n
        ] = data[:n]
        self.__current_buffer_index += n

    def __is_signal(self, data) -> np.ndarray:
        """
        :return: for each sample whether its magnitude is above the noise threshold
        """
        samples = np.asarray(data, dtype=np.float64)
        return np.sum(samples**2, axis=1) > self.signal.noise_threshold**2

    def __get_end_of_signal(self, data) -> int:
        """
        Find the end of a message in data that is below noise as a whole.

        :return: number of samples at the start of the data that belong to the message
        """
        symbol_length = max(1, self.signal.samples_per_symbol)
        is_signal = self.__is_signal(data[: 10 * symbol_length])
        indices = np.flatnonzero(is_signal)
        # Single samples above the threshold are noise, a message ends with a symbol
        if len(indices) == 0 or np.mean(is_signal[: symbol_length // 4 + 1]) < 0.8:
            return 0

        return int(indices[-1]) + 1

    def __get_start_of_signal(self, data, max_length: int) -> int:
        """
        Find the start of a message at the end of data that is below noise as a whole.

        :return: index of the first sample of the message, len(data) if there is none
        """
        symbol_length = max(1, self.signal.samples_per_symbol)
        is_signal = self.__is_signal(data[max(0, len(data) - max_length) :])
        # Only if the data ends with signal, single samples above threshold are noise
        if (
            len(is_signal) == 0
            or np.mean(is_signal[len(is_signal) - symbol_length // 4 - 1 :]) < 0.8
        ):
            return len(data)

        return len(data) - len(is_signal) + int(np.flatnonzero(is_signal)[0])

    def __clear_buffer(self):
        self.__current_buffer_index = 0
        # Range of the buffer without silence before and after the message(s)
        self.__signal_start = 0
        self.__signal_end = 0

    def __buffer_is_full(self):
        return self.__current_buffer_index >= len(self.__buffer) - 2

    def __init_buffer(self):
        self.__buffer = IQArray(
            None, self.rcv_device.data_type, int(self.BUFFER_SIZE_MB * 1000 * 1000 / 8)
        )
        self.__clear_buffer()
        # Do not use data of another device or a previous session
        self.__last_silent_data = None
        self.pause_length = 0

    def decoded_to_string(self, view: int, start=0, include_timestamps=True):
        result = []
        for msg in self.messages[start:]:
            result.append(self.message_to_string(msg, view, include_timestamps))
        return "\n".join(result)

    def message_to_string(self, message: Message, view: int, include_timestamps=True):
        msg_str_data = []
        if include_timestamps:
            msg_date = datetime.fromtimestamp(message.timestamp)
            msg_str_data.append(msg_date.strftime("[%Y-%m-%d %H:%M:%S.%f]"))
        msg_str_data.append(
            message.view_to_string(view, decoded=True, show_pauses=False)
        )
        return " ".join(msg_str_data)

    @property
    def sniff_file(self):
        return self.__sniff_file

    @sniff_file.setter
    def sniff_file(self, val):
        self.__sniff_file = val
        if self.__sniff_file:
            self.__store_data = False

    @property
    def device_name(self):
        return self.rcv_device.name

    @device_name.setter
    def device_name(self, value: str):
        if value != self.rcv_device.name:
            self.rcv_device.free_data()
            self.rcv_device = VirtualDevice(
                self.backend_handler,
                value,
                Mode.receive,
                device_ip="192.168.10.2",
                resume_on_full_receive_buffer=True,
                raw_mode=self.network_raw_mode,
            )
            self.rcv_device.started.connect(self.__emit_started)
            self.rcv_device.stopped.connect(self.__emit_stopped)

            self.signal.iq_array = IQArray(None, self.rcv_device.data_type, 0)

            self.__init_buffer()

    def sniff(self):
        self.__clear_buffer()
        self.__last_silent_data = None
        self.pause_length = 0
        self.is_running = True
        self.rcv_device.start()
        self.sniff_thread = Thread(target=self.check_for_data, daemon=True)
        self.sniff_thread.start()

    def check_for_data(self):
        old_index = 0
        while self.is_running:
            time.sleep(0.01)
            if self.rcv_device.is_raw_mode:
                if old_index <= self.rcv_device.current_index:
                    data = self.rcv_device.data[
                        old_index : self.rcv_device.current_index
                    ]
                else:
                    data = np.concatenate(
                        (
                            self.rcv_device.data[old_index:],
                            self.rcv_device.data[: self.rcv_device.current_index],
                        )
                    )
                old_index = self.rcv_device.current_index
                self.__demodulate_data(data)
            elif self.rcv_device.backend == Backends.network:
                # We receive the bits here
                for bit_str in self.rcv_device.data:
                    msg = Message.from_plain_bits_str(bit_str)
                    msg.decoder = self.decoder
                    self.messages.append(msg)
                    self.message_sniffed.emit(len(self.messages) - 1)

                self.rcv_device.free_data()  # do not store received bits twice

            if self.sniff_file and not os.path.isdir(self.sniff_file):
                plain_bits_str = self.plain_bits_str
                if plain_bits_str:
                    with open(self.sniff_file, "a") as f:
                        f.write("\n".join(plain_bits_str) + "\n")

            if not self.__store_data:
                self.messages.clear()

    def __demodulate_data(self, data):
        """
        Demodulates received IQ data and adds demodulated bits to messages
        :param data:
        :return:
        """
        if len(data) == 0:
            return

        power_spectrum = data.real**2.0 + data.imag**2.0
        is_above_noise = np.sqrt(np.mean(power_spectrum)) > self.signal.noise_threshold

        if self.adaptive_noise and not is_above_noise:
            self.signal.noise_threshold = (
                0.9 * self.signal.noise_threshold
                + 0.1 * np.sqrt(np.max(power_spectrum))
            )

        # Number of samples without signal after which a message is complete
        min_pause_length = 10 * self.signal.samples_per_symbol

        if is_above_noise:
            if self.__current_buffer_index == 0 and self.__last_silent_data is not None:
                # The message may have started at the end of the previous data,
                # which was below noise as a whole
                self.__add_to_buffer(self.__last_silent_data)
                self.__signal_start = self.__current_buffer_index
            self.__last_silent_data = None

            self.__add_to_buffer(data)
            self.__signal_end = self.__current_buffer_index
            self.pause_length = 0
            if not self.__buffer_is_full():
                return
        else:
            if self.pause_length == 0 and self.__current_buffer_index > 0:
                # First data below noise after a message: The message may end
                # at the start of this data, so add its samples up to the last one
                # with signal to the message
                num_signal_samples = self.__get_end_of_signal(data)
                if num_signal_samples > 0:
                    self.__add_to_buffer(data[:num_signal_samples])
                    self.__signal_end = self.__current_buffer_index
                    data = data[num_signal_samples:]

            # Do not add more silence to the buffer than was received together with
            # the message: Silence may be zeros of the message (OOK), so a message is
            # only complete after a pause of this length
            self.pause_length += len(data)
            if self.pause_length < min_pause_length:
                self.__add_to_buffer(data)
                self.__last_silent_data = None
                if not self.__buffer_is_full():
                    return
            else:
                # The next message may start at the end of this data.
                # Copy it, because the device overwrites its buffer.
                start = self.__get_start_of_signal(data, min_pause_length)
                self.__last_silent_data = (
                    np.array(data[start:]) if start < len(data) else None
                )

        if self.__current_buffer_index == 0:
            return

        # clear cache and start a new message
        self.signal.iq_array = IQArray(self.__buffer[0 : self.__current_buffer_index])
        self.signal.timestamp = time.time() - (
            len(self.signal.iq_array) / self.rcv_device.sample_rate
        )  # timestamp of the first sample in our buffer
        signal_start, signal_end = self.__signal_start, self.__signal_end
        self.__clear_buffer()
        self.signal._qad = None

        samples_per_symbol = self.signal.samples_per_symbol
        if self.automatic_center:
            # Do not consider the silence before and after the message(s)
            qad = self.signal.qad
            if signal_start < signal_end:
                qad = qad[signal_start:signal_end]
            center = AutoInterpretation.detect_center(
                qad, max_size=150 * samples_per_symbol
            )
            if center is not None:
                # keep current center if no center could be detected
                self.signal.center = center

        ppseq = grab_pulse_lens(
            self.signal.qad,
            self.signal.center,
            self.signal.tolerance,
            self.signal.modulation_type,
            self.signal.samples_per_symbol,
            self.signal.bits_per_symbol,
            self.signal.center_spacing,
        )

        bit_data, pauses, bit_sample_pos = self._ppseq_to_bits(
            ppseq,
            samples_per_symbol,
            self.signal.bits_per_symbol,
            write_bit_sample_pos=True,
        )

        i = 0
        for bits, pause in zip(bit_data, pauses):
            message_timestamp = self.signal.timestamp + (
                bit_sample_pos[i][0] / self.rcv_device.sample_rate
            )
            message = Message(
                bits,
                pause,
                samples_per_symbol=samples_per_symbol,
                message_type=self.default_message_type,
                decoder=self.decoder,
                timestamp=message_timestamp,
            )
            self.messages.append(message)
            self.message_sniffed.emit(len(self.messages) - 1)
            i += 1

    def stop(self):
        self.is_running = False
        self.rcv_device.stop("Stopping receiving due to user interaction")
        if self.sniff_thread.is_alive():
            self.sniff_thread.join(0.1)
        if self.sniff_thread.is_alive():
            logger.error("Sniff thread is still alive")

    def clear(self):
        self.__clear_buffer()
        self.__last_silent_data = None
        self.pause_length = 0
        self.messages.clear()

    def __emit_started(self):
        self.started.emit()

    def __emit_stopped(self):
        if hasattr(self, "stopped"):
            self.stopped.emit()
