import _thread
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import urh
from urh.cli import urh_cli
from urh.signalprocessing.Message import Message
from urh.signalprocessing.Modulator import Modulator
from urh.signalprocessing.ProtocolAnalyzer import ProtocolAnalyzer
from urh.signalprocessing.Signal import Signal

# Calls main() of CLI with a protocol sniffer, that receives a message without a SDR
CLI_WITH_FAKE_SNIFFER = """
from urh.cli import urh_cli
from urh.signalprocessing.Message import Message


class FakeSniffer(object):
    def __init__(self):
        self.messages = []
        self.rcv_device = self

    def sniff(self):
        self.messages.append(Message.from_plain_bits_str("10101100"))

    def read_messages(self):
        return ""

    def stop(self):
        pass


if __name__ == "__main__":
    urh_cli.build_protocol_sniffer_from_args = lambda arguments: FakeSniffer()
    urh_cli.main()
"""


class TestCLILogic(unittest.TestCase):
    def test_cli_modulate_messages(self):
        modulator = Modulator("test")
        modulator.sample_rate = 2e3
        modulator.samples_per_symbol = 100
        modulator.modulation_type = "ASK"
        modulator.parameters[0] = 0
        modulator.parameters[1] = 100

        bits = "1010111100001"

        self.assertIsNone(urh_cli.modulate_messages([], modulator))

        message = Message.from_plain_bits_str(bits, pause=1000)

        modulated = urh_cli.modulate_messages([message], modulator)

        # Demodulate for testing
        s = Signal("", "", modulation="ASK", sample_rate=2e6)
        s.samples_per_symbol = 100
        s.noise_threshold = 0
        s.iq_array = modulated

        pa = ProtocolAnalyzer(s)
        pa.get_protocol_from_signal()
        self.assertEqual(len(pa.messages), 1)
        self.assertEqual(pa.messages[0].plain_bits_str, bits)

    def test_wait_for_device_threads(self):
        finish, stop = threading.Event(), threading.Event()
        foreign_thread_registered = threading.Event()

        def run_foreign_thread():
            # Make it known to the threading module like e.g. logging does it
            threading.current_thread()
            foreign_thread_registered.set()
            stop.wait()

        finishing_thread = threading.Thread(target=finish.wait, daemon=True)
        hanging_thread = threading.Thread(target=stop.wait, daemon=True)
        finishing_thread.start()
        hanging_thread.start()
        _thread.start_new_thread(run_foreign_thread, ())
        foreign_thread_registered.wait()
        threading.Timer(0.05, finish.set).start()

        start = time.time()
        try:
            urh_cli.wait_for_device_threads(timeout=0.5)
        finally:
            duration = time.time() - start
            stop.set()

        self.assertFalse(finishing_thread.is_alive())
        # The hanging thread must not block longer than the timeout
        self.assertGreater(duration, 0.4)
        self.assertLess(duration, 5)


class TestCLIMain(unittest.TestCase):
    """
    Test main() of CLI in an own process, so STDOUT is buffered like for a real call.
    """

    DEVICE_ARGS = ["--device", "HackRF", "--frequency", "433.92e6", "-s", "2e6"]
    MESSAGE = "10101100"
    TIMEOUT = 60

    def setUp(self):
        self.directory = tempfile.mkdtemp()
        self.process = None
        self.read_thread = None

    def tearDown(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait()
            if self.read_thread is not None:
                self.read_thread.join()
            self.process.stdout.close()
        shutil.rmtree(self.directory, ignore_errors=True)

    def start_cli(self, *args):
        script_dir = os.path.join(self.directory, "src", "cli")
        os.makedirs(script_dir)
        script = os.path.join(script_dir, "cli_with_fake_sniffer.py")
        with open(script, "w") as f:
            f.write(CLI_WITH_FAKE_SNIFFER)

        env = dict(os.environ)
        # Python must not flush STDOUT on its own
        env.pop("PYTHONUNBUFFERED", None)
        src_dir = os.path.dirname(os.path.dirname(os.path.realpath(urh.__file__)))
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [src_dir, env.get("PYTHONPATH")])
        )

        self.process = subprocess.Popen(
            [sys.executable, script] + self.DEVICE_ARGS + list(args),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
        )
        return self.process

    def test_rx_needs_no_modulation_parameters(self):
        process = self.start_cli("-rx", "--receive-time", "0.1")
        output = process.communicate(timeout=self.TIMEOUT)[0].decode()
        self.assertNotIn("--parameters", output)
        self.assertIn(self.MESSAGE, output.split())
        self.assertEqual(process.returncode, 0)

    def test_tx_needs_modulation_parameters(self):
        process = self.start_cli("-tx", "--messages", "1010")
        output = process.communicate(timeout=self.TIMEOUT)[0].decode()
        self.assertIn("--parameters", output)

    def test_rx_writes_messages_immediately(self):
        # CLI receives forever, so message can only be read if it was flushed
        process = self.start_cli("-rx", "--receive-time", "-1", "-pm", "0", "1")
        lines = queue.Queue()

        def read_lines():
            for line in iter(process.stdout.readline, b""):
                lines.put(line.decode().strip())
            lines.put(None)  # CLI has ended

        self.read_thread = threading.Thread(target=read_lines, daemon=True)
        self.read_thread.start()

        output = []
        while self.MESSAGE not in output:
            try:
                line = lines.get(timeout=self.TIMEOUT)
            except queue.Empty:
                self.fail("Message was not written, got only {}".format(output))
            self.assertIsNotNone(line, msg="CLI ended with {}".format(output))
            output.append(line)

        self.assertIn("Receiving forever...", output)
        self.assertIsNone(process.poll())

    def test_rx_writes_messages_immediately_to_file(self):
        filename = os.path.join(self.directory, "messages.txt")
        process = self.start_cli(
            "-rx", "--receive-time", "-1", "-pm", "0", "1", "--filename", filename
        )

        content = ""
        end_time = time.time() + self.TIMEOUT
        while content != self.MESSAGE + "\n" and time.time() < end_time:
            self.assertIsNone(process.poll())
            time.sleep(0.01)
            if os.path.isfile(filename):
                with open(filename) as f:
                    content = f.read()

        self.assertEqual(content, self.MESSAGE + "\n")
        self.assertIsNone(process.poll())
