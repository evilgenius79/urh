import multiprocessing
import socket
import threading
import time
import unittest
from unittest import mock

import numpy as np

from tests.QtTestCase import QtTestCase
from urh.dev.BackendHandler import BackendHandler, Backends
from urh.dev.native.RTLSDRTCP import RTLSDRTCP
from urh.dev.VirtualDevice import Mode, VirtualDevice
from urh.plugins.NetworkSDRInterface.NetworkSDRInterfacePlugin import (
    NetworkSDRInterfacePlugin,
)
from urh.signalprocessing.IQArray import IQArray
from urh.util import util
from urh.util.RingBuffer import RingBuffer

try:
    # Like the application: must be set before multiprocessing objects are created
    multiprocessing.set_start_method("spawn")
except RuntimeError:
    pass


class TestRingBufferFixes(unittest.TestCase):
    def test_clear(self):
        ring_buffer = RingBuffer(size=10)
        ring_buffer.push(IQArray(np.ones((6, 2), dtype=np.float32)))
        self.assertEqual(len(ring_buffer), 6)
        ring_buffer.clear()
        self.assertEqual(len(ring_buffer), 0)
        self.assertTrue(ring_buffer.is_empty)
        self.assertEqual(ring_buffer.space_left, 10)

        ring_buffer.push(IQArray(np.ones((2, 2), dtype=np.float32)))
        self.assertEqual(len(ring_buffer.pop(-1)), 2)


class TestRTLTCP(unittest.TestCase):
    def test_read_keeps_incomplete_samples(self):
        # TCP delivers chunks of any size, but a sample consists of two bytes
        device = RTLSDRTCP(433.92e6, 20, 2e6, 2e6, device_number=0)
        chunks = [bytes(range(5)), bytes(range(5, 12)), bytes(range(12, 14))]
        device.sock = mock.Mock()
        device.sock.recv.side_effect = chunks

        received = b""
        with mock.patch("select.select", return_value=([device.sock], [], [])):
            for _ in chunks:
                data = device.read_sync()
                self.assertEqual(len(data) % 2, 0)
                RTLSDRTCP.bytes_to_iq(data)  # must not raise
                received += data
        self.assertEqual(received, bytes(range(14)))

    def test_negative_parameter(self):
        # e.g. a negative frequency correction, rtl_tcp reads a signed value
        device = RTLSDRTCP(433.92e6, 20, 2e6, 2e6, device_number=0)
        device.sock = mock.Mock()
        device.socket_is_open = True
        connection = mock.Mock()
        device.set_parameter("freqCorrection", -5, connection)
        message = device.sock.sendall.call_args.args[0]
        self.assertEqual(len(message), 5)
        self.assertEqual(int.from_bytes(message[1:], "big", signed=True), -5)

    def test_open_with_header_and_samples_in_one_segment(self):
        server = socket.socket()
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 0))
        server.listen(1)

        def serve():
            connection, _ = server.accept()
            # 12 bytes of header, directly followed by samples
            connection.sendall(b"RTL0" + bytes(8) + bytes(1000))
            time.sleep(0.5)
            connection.close()

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        device = RTLSDRTCP(433.92e6, 20, 2e6, 2e6, device_number=0)
        try:
            device.open(mock.Mock(), "127.0.0.1", server.getsockname()[1])
            self.assertTrue(device.socket_is_open)
        finally:
            device.close()
            thread.join()
            server.close()


class TestNetworkSDR(QtTestCase):
    def setUp(self):
        # No main window needed
        pass

    def __send_raw(self, port: int, payload: bytes):
        client = socket.socket()
        client.connect(("127.0.0.1", port))
        client.sendall(payload)
        client.close()

    def test_raw_receive_with_incomplete_sample(self):
        plugin = NetworkSDRInterfacePlugin(raw_mode=True)
        plugin.server_port = util.get_free_port()
        plugin.receive_buffer = np.zeros((1000, 2), dtype=np.float32)
        plugin.start_tcp_server_for_receiving()
        try:
            # 13 bytes are one sample and an incomplete one
            self.__send_raw(plugin.server_port, bytes(range(1, 14)))
            samples = np.arange(16, dtype=np.float32)
            self.__send_raw(plugin.server_port, samples.tobytes())

            end_time = time.time() + 5
            while plugin.current_receive_index < 9 and time.time() < end_time:
                time.sleep(0.01)
            self.assertEqual(plugin.current_receive_index, 9)
        finally:
            stopped = threading.Event()
            thread = threading.Thread(
                target=lambda: (plugin.stop_tcp_server(), stopped.set()), daemon=True
            )
            thread.start()
            # Stopping must not hang
            self.assertTrue(stopped.wait(5))

    def test_send_without_receiver_resets_state(self):
        plugin = NetworkSDRInterfacePlugin(raw_mode=True)
        # Nobody listens on this port, so no connection can be made
        plugin.client_port = util.get_free_port()
        plugin._NetworkSDRInterfacePlugin__send_messages([mock.Mock()], [1e6])
        self.assertFalse(plugin.is_sending)

    def test_frequency_of_network_device(self):
        # The frequency is used for the file name when saving a recording
        device = VirtualDevice(
            BackendHandler(),
            NetworkSDRInterfacePlugin.NETWORK_SDR_NAME,
            Mode.receive,
            raw_mode=True,
        )
        self.assertEqual(device.backend, Backends.network)
        self.assertGreater(device.frequency, 0)
        device.frequency = 868e6
        self.assertEqual(device.frequency, 868e6)
