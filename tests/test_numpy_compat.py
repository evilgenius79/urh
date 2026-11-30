import io
import socket
import sys
import threading
import unittest
from unittest import mock

import numpy as np

from tests.QtTestCase import QtTestCase
from urh.awre.FormatFinder import FormatFinder
from urh.awre.MessageTypeBuilder import MessageTypeBuilder
from urh.awre.ProtocolGenerator import ProtocolGenerator
from urh.dev.gr.AbstractBaseThread import AbstractBaseThread
from urh.dev.gr.ReceiverThread import ReceiverThread
from urh.dev.gr.scripts.InputHandlerThread import InputHandlerThread
from urh.dev.gr.SenderThread import SenderThread
from urh.dev.gr.SpectrumThread import SpectrumThread
from urh.signalprocessing.FieldType import FieldType
from urh.signalprocessing.MessageType import MessageType
from urh.signalprocessing.Participant import Participant


class TestNumpyCompat(QtTestCase):
    """
    ndarray.tostring() and the binary mode of np.fromstring() were removed in numpy 2.3
    """

    def setUp(self):
        # No main window needed
        pass

    def test_awre_with_one_known_address(self):
        alice = Participant("Alice", "A", address_hex="1234")
        bob = Participant("Bob", "B", address_hex="cafe")

        mb = MessageTypeBuilder("address_two_participants")
        mb.add_label(FieldType.Function.PREAMBLE, 8)
        mb.add_label(FieldType.Function.SYNC, 16)
        mb.add_label(FieldType.Function.LENGTH, 8)
        mb.add_label(FieldType.Function.SRC_ADDRESS, 16)
        mb.add_label(FieldType.Function.DST_ADDRESS, 16)
        pg = ProtocolGenerator(
            [mb.message_type],
            syncs_by_mt={mb.message_type: "0x9a9d"},
            participants=[alice, bob],
        )
        for i in range(50):
            if i % 2 == 0:
                source, destination, data_length = alice, bob, 8
            else:
                source, destination, data_length = bob, alice, 16
            pg.generate_message(
                data=pg.decimal_to_bits(4 * i, data_length),
                source=source,
                destination=destination,
            )

        # Forget the labels and know the address of Alice only
        empty_message_type = MessageType("empty")
        for msg in pg.protocol.messages:
            msg.message_type = empty_message_type
        bob.address_hex = ""

        ff = FormatFinder(pg.protocol.messages)
        ff.run()
        self.assertEqual(len(ff.message_types), 1)
        labels = {
            lbl.field_type.function: (lbl.start, lbl.end) for lbl in ff.message_types[0]
        }
        self.assertEqual(labels[FieldType.Function.SRC_ADDRESS], (32, 48))
        self.assertEqual(labels[FieldType.Function.DST_ADDRESS], (48, 64))

    @staticmethod
    def __serve_samples(samples: np.ndarray):
        server = socket.socket()
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 0))
        server.listen(1)

        def serve():
            connection, _ = server.accept()
            try:
                connection.sendall(samples.tobytes())
            finally:
                connection.close()
                server.close()

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        return server.getsockname()[1], thread

    def test_gnuradio_receiver_thread(self):
        samples = (np.arange(4096) / 4096).astype(np.complex64)
        port, server_thread = self.__serve_samples(samples)

        receiver = ReceiverThread(433.92e6, 1e6, 1e6, 20, 20, 20)
        receiver.gr_port = port
        stop_messages = []
        with mock.patch.object(AbstractBaseThread, "initialize_process"):
            with mock.patch.object(
                AbstractBaseThread, "stop", side_effect=stop_messages.append
            ):
                # The sender closes the connection, which ends receiving
                receiver.run()

        server_thread.join(5)
        receiver.socket.close()
        self.assertEqual(stop_messages, ["Stopped receiving: No data received anymore"])
        self.assertEqual(receiver.current_index, len(samples))
        self.assertTrue(np.array_equal(receiver.data[: len(samples)], samples))

    def test_gnuradio_spectrum_thread(self):
        samples = (np.arange(4096) / 4096).astype(np.complex64)
        port, server_thread = self.__serve_samples(samples)

        spectrum_thread = SpectrumThread(433.92e6, 1e6, 1e6, 20, 20, 20)
        spectrum_thread.gr_port = port
        spectrum_thread.data = np.zeros(1024, dtype=np.complex64)
        stop_messages = []
        with mock.patch.object(AbstractBaseThread, "initialize_process"):
            with mock.patch.object(
                AbstractBaseThread, "stop", side_effect=stop_messages.append
            ):
                spectrum_thread.run()

        server_thread.join(5)
        spectrum_thread.socket.close()
        self.assertEqual(len(stop_messages), 1)
        self.assertNotIn("Could not receive data", stop_messages[0])
        self.assertIsNotNone(spectrum_thread.x)
        self.assertEqual(len(spectrum_thread.y), 1024)

    def test_gnuradio_sender_thread(self):
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        receiver.bind(("127.0.0.1", 0))
        receiver.settimeout(5)

        sender = SenderThread(433.92e6, 1e6, 1e6, 20, 20, 20)
        sender.gr_port = receiver.getsockname()[1]
        sender.data = (np.arange(8192) / 8192).astype(np.complex64)
        stop_messages = []
        with mock.patch.object(AbstractBaseThread, "initialize_process"):
            with mock.patch.object(
                AbstractBaseThread, "stop", side_effect=stop_messages.append
            ):
                with mock.patch("time.sleep"):
                    sender.run()

        received = b""
        while len(received) < sender.data.nbytes:
            received += receiver.recv(65536)
        receiver.close()
        sender.socket.close()

        self.assertEqual(stop_messages, ["FIN - All data was sent successfully"])
        self.assertEqual(received, sender.data.tobytes())

    def test_soundcard_send(self):
        # pyaudio is an optional dependency, so do not require it for this test.
        # patch.dict removes the modules that get imported with the stub afterwards
        with mock.patch.dict(sys.modules, {"pyaudio": mock.Mock()}):
            sys.modules.pop("urh.dev.native.SoundCard", None)
            from urh.dev.native.SoundCard import SoundCard

            stream = mock.Mock()
            with mock.patch.object(SoundCard, "pyaudio_stream", stream, create=True):
                data = np.arange(16, dtype=np.float32)
                SoundCard.send_sync(data)
                SoundCard.send_sync(memoryview(data.tobytes()))

            self.assertEqual(stream.write.call_count, 2)
            for call in stream.write.call_args_list:
                written = call.args[0]
                self.assertEqual(len(written), SoundCard.CHUNK_SIZE * 8)
                self.assertEqual(written[: data.nbytes], data.tobytes())
                self.assertEqual(written[data.nbytes :].strip(b"\0"), b"")


class TestGNURadioInputHandler(unittest.TestCase):
    def test_commands_from_stdin(self):
        commands = (
            "SR:2000000.0\nG:17\nIFG:18\nBBG:19\nBW:3000000.0\n"
            "F:868300000.0\nFC:5\nDSM:1\n"
        )
        device = mock.Mock(
            spec=[
                "set_sample_rate",
                "set_rf_gain",
                "set_if_gain",
                "set_bb_gain",
                "set_bandwidth",
                "set_frequency",
                "set_freq_correction",
            ]
        )

        # URH writes the commands to stdin of the GNU Radio script, which is a text stream
        with mock.patch.object(sys, "stdin", io.StringIO(commands)):
            handler = InputHandlerThread(device)

        received = ""
        for _ in range(500):
            received += handler.read_input()
            if received.endswith("DSM:1\n"):
                break
            threading.Event().wait(0.01)
        self.assertEqual(received, commands)

        with mock.patch("builtins.print"):
            handler.process_commands(received)

        device.set_sample_rate.assert_called_once_with(2e6)
        device.set_rf_gain.assert_called_once_with(17)
        device.set_if_gain.assert_called_once_with(18)
        device.set_bb_gain.assert_called_once_with(19)
        device.set_bandwidth.assert_called_once_with(3e6)
        device.set_frequency.assert_called_once_with(868.3e6)
        device.set_freq_correction.assert_called_once_with(5)
