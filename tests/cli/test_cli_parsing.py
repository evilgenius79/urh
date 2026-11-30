import os
import shlex
import shutil
import tempfile
import unittest

from urh import settings
from urh.cli import urh_cli
from urh.dev.BackendHandler import Backends
from urh.dev.VirtualDevice import Mode
from urh.signalprocessing.Encoding import Encoding
from urh.signalprocessing.Message import Message


class TestCLIParsing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import multiprocessing as mp

        # Devices get created, so use the same start method as urh_cli.main()
        try:
            mp.set_start_method("spawn")
        except RuntimeError:
            pass
        assert mp.get_start_method() == "spawn"

    def setUp(self):
        self.parser = urh_cli.create_parser()

    def test_build_modulator_from_args(self):
        args = self.parser.parse_args(
            "--device HackRF --frequency 433.92e6 --sample-rate 2e6 --raw".split()
        )
        self.assertIsNone(urh_cli.build_modulator_from_args(args))

        args = self.parser.parse_args(
            "--device HackRF --frequency 433.92e6 --sample-rate 2e6".split()
        )
        with self.assertRaises(ValueError):
            urh_cli.build_modulator_from_args(args)

        args = self.parser.parse_args(
            "--device HackRF --frequency 433.92e6 --sample-rate 2e6 -p0 0".split()
        )
        with self.assertRaises(ValueError):
            urh_cli.build_modulator_from_args(args)

        args = self.parser.parse_args(
            "--device HackRF --frequency 433.92e6 --sample-rate 2e6"
            " -pm 0 1 -mo ASK -cf 1337e3 -ca 0.9 -sps 24 -cp 30".split()
        )
        modulator = urh_cli.build_modulator_from_args(args)
        self.assertEqual(modulator.modulation_type, "ASK")
        self.assertEqual(modulator.sample_rate, 2e6)
        self.assertEqual(modulator.samples_per_symbol, 24)
        self.assertEqual(modulator.parameters[0], 0)
        self.assertEqual(modulator.parameters[1], 100)
        self.assertEqual(modulator.carrier_freq_hz, 1337e3)
        self.assertEqual(modulator.carrier_amplitude, 0.9)
        self.assertEqual(modulator.carrier_phase_deg, 30)

        args = self.parser.parse_args(
            "--device HackRF --frequency 433.92e6 --sample-rate 2e6"
            " -pm 10% 20% -mo ASK -cf 1337e3 -ca 0.9 -sps 24 -cp 30".split()
        )
        modulator = urh_cli.build_modulator_from_args(args)
        self.assertEqual(modulator.parameters[0], 10)
        self.assertEqual(modulator.parameters[1], 20)

        args = self.parser.parse_args(
            "--device HackRF --frequency 433.92e6 --sample-rate 2e6"
            " -pm 20e3 -20000 -mo FSK -cf 1337e3 -ca 0.9 -sps 24 -cp 30".split()
        )
        modulator = urh_cli.build_modulator_from_args(args)
        self.assertEqual(modulator.modulation_type, "FSK")
        self.assertEqual(modulator.parameters[0], 20e3)
        self.assertEqual(modulator.parameters[1], -20e3)

    def test_build_backend_handler_from_args(self):
        args = self.parser.parse_args(
            "--device USRP --frequency 433.92e6 --sample-rate 2e6".split()
        )
        bh = urh_cli.build_backend_handler_from_args(args)
        self.assertEqual(bh.device_backends["usrp"].selected_backend, Backends.native)

        args = self.parser.parse_args(
            "--device HackRF --frequency 433.92e6 --sample-rate 2e6"
            " --device-backend native".split()
        )
        bh = urh_cli.build_backend_handler_from_args(args)
        self.assertEqual(bh.device_backends["hackrf"].selected_backend, Backends.native)

        args = self.parser.parse_args(
            "--device RTL-SDR --frequency 433.92e6 --sample-rate 2e6"
            " --device-backend gnuradio".split()
        )
        bh = urh_cli.build_backend_handler_from_args(args)
        self.assertEqual(bh.device_backends["rtl-sdr"].selected_backend, Backends.grc)

    def test_build_device_from_args(self):
        args = self.parser.parse_args(
            "--device HackRF --frequency 133.7e6 --sample-rate 2.5e6 -rx "
            "-if 24 -bb 30 -g 0 --device-identifier abcde".split()
        )
        device = urh_cli.build_device_from_args(args)
        self.assertEqual(device.sample_rate, 2.5e6)
        self.assertEqual(device.bandwidth, 2.5e6)
        self.assertEqual(device.name, "HackRF")
        self.assertEqual(device.backend, Backends.native)
        self.assertEqual(device.frequency, 133.7e6)
        self.assertEqual(device.mode, Mode.receive)
        self.assertEqual(device.if_gain, 24)
        self.assertEqual(device.gain, 0)
        self.assertEqual(device.baseband_gain, 30)
        self.assertEqual(device.device_serial, "abcde")

        args = self.parser.parse_args(
            "--device RTL-SDR --frequency 133.7e6 --sample-rate 1e6 "
            "-rx -db native --device-identifier 42".split()
        )
        device = urh_cli.build_device_from_args(args)
        self.assertEqual(device.sample_rate, 1e6)
        self.assertEqual(device.name, "RTL-SDR")
        self.assertEqual(device.backend, Backends.native)
        self.assertEqual(device.frequency, 133.7e6)
        self.assertEqual(device.mode, Mode.receive)
        self.assertEqual(device.device_number, 42)

        args = self.parser.parse_args(
            "--device HackRF --frequency 133.7e6 --sample-rate 2.5e6 --bandwidth 5e6 "
            "-tx -db native".split()
        )
        device = urh_cli.build_device_from_args(args)
        self.assertEqual(device.sample_rate, 2.5e6)
        self.assertEqual(device.bandwidth, 5e6)
        self.assertEqual(device.name, "HackRF")
        self.assertEqual(device.backend, Backends.native)
        self.assertEqual(device.frequency, 133.7e6)
        self.assertEqual(device.mode, Mode.send)

    def test_build_device_with_dc_correction(self):
        base_args = "--device HackRF --frequency 133.7e6 --sample-rate 2.5e6 -rx --raw"
        args = self.parser.parse_args(base_args.split())
        device = urh_cli.build_device_from_args(args)
        self.assertFalse(device.apply_dc_correction)

        for option in ("-dc", "--dc-correction"):
            args = self.parser.parse_args(base_args.split() + [option])
            device = urh_cli.build_device_from_args(args)
            self.assertTrue(device.apply_dc_correction)

    def test_build_protocol_sniffer_from_args(self):
        args = self.parser.parse_args(
            "--device HackRF --frequency 50e3 --sample-rate 2.5e6 -rx "
            "-if 24 -bb 30 -g 0 --device-identifier abcde "
            "-sps 1337 --center 0.5 --noise 0.1234 --tolerance 42 "
            "-cs 0.42 -bps 4".split()
        )
        sniffer = urh_cli.build_protocol_sniffer_from_args(args)
        self.assertEqual(sniffer.rcv_device.frequency, 50e3)
        self.assertEqual(sniffer.rcv_device.sample_rate, 2.5e6)
        self.assertEqual(sniffer.rcv_device.bandwidth, 2.5e6)
        self.assertEqual(sniffer.rcv_device.name, "hackrf")
        self.assertEqual(sniffer.rcv_device.backend, Backends.native)
        self.assertEqual(sniffer.rcv_device.mode, Mode.receive)
        self.assertEqual(sniffer.rcv_device.if_gain, 24)
        self.assertEqual(sniffer.rcv_device.gain, 0)
        self.assertEqual(sniffer.rcv_device.baseband_gain, 30)
        self.assertEqual(sniffer.rcv_device.device_serial, "abcde")
        self.assertEqual(sniffer.signal.samples_per_symbol, 1337)
        self.assertEqual(sniffer.signal.bits_per_symbol, 4)
        self.assertEqual(sniffer.signal.center_spacing, 0.42)
        self.assertEqual(sniffer.signal.noise_threshold, 0.1234)
        self.assertEqual(sniffer.signal.center, 0.5)
        self.assertEqual(sniffer.signal.tolerance, 42)
        self.assertFalse(sniffer.adaptive_noise)
        self.assertFalse(sniffer.automatic_center)
        self.assertFalse(sniffer.rcv_device.apply_dc_correction)

    def test_build_protocol_sniffer_with_rx_options(self):
        base_args = (
            "--device HackRF --frequency 50e3 --sample-rate 2.5e6 -rx "
            "-sps 100 --center 0.5 --noise 0.1 --tolerance 5 -cs 0.1 -bps 1 "
        )
        args = self.parser.parse_args(
            (base_args + "--adaptive-noise --automatic-center --dc-correction").split()
        )
        sniffer = urh_cli.build_protocol_sniffer_from_args(args)
        self.assertTrue(sniffer.adaptive_noise)
        self.assertTrue(sniffer.automatic_center)
        self.assertTrue(sniffer.rcv_device.apply_dc_correction)

        args = self.parser.parse_args((base_args + "--automatic-center").split())
        sniffer = urh_cli.build_protocol_sniffer_from_args(args)
        self.assertFalse(sniffer.adaptive_noise)
        self.assertTrue(sniffer.automatic_center)
        self.assertFalse(sniffer.rcv_device.apply_dc_correction)

        args = self.parser.parse_args((base_args + "-dc").split())
        sniffer = urh_cli.build_protocol_sniffer_from_args(args)
        self.assertFalse(sniffer.adaptive_noise)
        self.assertFalse(sniffer.automatic_center)
        self.assertTrue(sniffer.rcv_device.apply_dc_correction)

        # -a and -c could always be combined to -ac, this must keep working
        args = self.parser.parse_args((base_args + "-ac 0.25").split())
        sniffer = urh_cli.build_protocol_sniffer_from_args(args)
        self.assertTrue(sniffer.adaptive_noise)
        self.assertFalse(sniffer.automatic_center)
        self.assertEqual(sniffer.signal.center, 0.25)

    def test_build_protocol_sniffer_with_relative_noise(self):
        base_args = (
            "--device HackRF --frequency 50e3 --sample-rate 2.5e6 -rx "
            "-sps 100 --center 0.5 --tolerance 5 -cs 0.1 -bps 1 "
        )
        args = self.parser.parse_args((base_args + "--noise 5%").split())
        sniffer = urh_cli.build_protocol_sniffer_from_args(args)
        # Same as entering a noise of 0.05 in sniff dialog of GUI:
        # HackRF delivers signed 8 bit samples, so maximum magnitude is sqrt(2*128^2)
        self.assertAlmostEqual(sniffer.signal.noise_threshold_relative, 0.05)
        self.assertAlmostEqual(
            sniffer.signal.noise_threshold, 0.05 * (2 * 128**2) ** 0.5, places=4
        )

        # Without percent sign noise is still an absolute value
        args = self.parser.parse_args((base_args + "--noise 5").split())
        sniffer = urh_cli.build_protocol_sniffer_from_args(args)
        self.assertEqual(sniffer.signal.noise_threshold, 5)

        for invalid_noise in ("abc", "abc%", "%"):
            with self.assertRaises(SystemExit):
                self.parser.parse_args((base_args + "--noise " + invalid_noise).split())

    def test_build_encoding_from_args(self):
        args = self.parser.parse_args(
            '--device HackRF --frequency 50e3 --sample-rate 2.5e6 -e "Test,Invert"'.split()
        )
        encoding = urh_cli.build_encoding_from_args(args)
        self.assertEqual(len(encoding.chain), 2)

        # Encoding from help text
        args = self.parser.parse_args(
            [
                "--device",
                "HackRF",
                "--frequency",
                "50e3",
                "--sample-rate",
                "2.5e6",
                "--encoding",
                "Manchester I,Edge Trigger",
            ]
        )
        encoding = urh_cli.build_encoding_from_args(args)
        self.assertEqual(encoding.get_chain(), ["Manchester I", "Edge Trigger"])
        message = Message.from_plain_bits_str("1100")
        message.decoder = encoding
        self.assertEqual(message.encoded_bits_str, "01011010")

    def test_help(self):
        # every option needs a description
        for action in self.parser._actions:
            self.assertTrue(action.help, msg=action.dest)

        help_text = " ".join(self.parser.format_help().split())
        for option in ("--dc-correction", "--automatic-center", "--adaptive-noise"):
            self.assertIn(option, help_text)

        # all steps of an encoding are named in help
        encoding_steps = [
            getattr(settings, name)
            for name in dir(settings)
            if name.startswith("DECODING_") and name != "DECODING_DISABLED_PREFIX"
        ]
        self.assertGreater(len(encoding_steps), 0)
        for step in encoding_steps:
            self.assertIn(step, help_text)
            self.assertEqual(Encoding(["Test", step]).get_chain()[1], step)

    def test_examples_from_help(self):
        examples = [
            line.strip()
            for line in self.parser.format_help().splitlines()
            if line.strip().startswith("urh_cli ")
        ]
        self.assertEqual(len(examples), 2)

        args = self.parser.parse_args(shlex.split(examples[0])[1:])
        self.assertTrue(args.receive)
        self.assertFalse(args.transmit)
        self.assertEqual(args.receive_time, -1)
        self.assertTrue(args.hex)
        for name, default in (
            ("center_spacing", urh_cli.DEFAULT_CENTER_SPACING),
            ("tolerance", urh_cli.DEFAULT_TOLERANCE),
            ("bits_per_symbol", 1),
        ):
            # not given in example, set default like in main()
            self.assertIsNone(getattr(args, name))
            setattr(args, name, default)
        sniffer = urh_cli.build_protocol_sniffer_from_args(args)
        self.assertEqual(sniffer.rcv_device.name, "hackrf")
        self.assertEqual(sniffer.rcv_device.frequency, 433.92e6)
        self.assertEqual(sniffer.rcv_device.sample_rate, 2e6)
        self.assertEqual(sniffer.rcv_device.gain, 14)
        self.assertEqual(sniffer.rcv_device.if_gain, 32)
        self.assertEqual(sniffer.rcv_device.baseband_gain, 20)
        self.assertTrue(sniffer.rcv_device.apply_dc_correction)
        self.assertEqual(sniffer.signal.modulation_type, "ASK")
        self.assertEqual(sniffer.signal.samples_per_symbol, 500)
        self.assertEqual(sniffer.signal.center, 0.05)
        self.assertAlmostEqual(sniffer.signal.noise_threshold_relative, 0.03)

        args = self.parser.parse_args(shlex.split(examples[1])[1:])
        self.assertTrue(args.transmit)
        self.assertFalse(args.receive)
        for name, default in (
            ("carrier_frequency", urh_cli.DEFAULT_CARRIER_FREQUENCY),
            ("carrier_amplitude", urh_cli.DEFAULT_CARRIER_AMPLITUDE),
            ("carrier_phase", urh_cli.DEFAULT_CARRIER_PHASE),
        ):
            # not given in example, set default like in main()
            self.assertIsNone(getattr(args, name))
            setattr(args, name, default)
        device = urh_cli.build_device_from_args(args)
        self.assertEqual(device.name, "HackRF")
        self.assertEqual(device.mode, Mode.send)
        self.assertEqual(device.gain, 14)
        self.assertEqual(device.if_gain, 40)
        modulator = urh_cli.build_modulator_from_args(args)
        self.assertEqual(modulator.modulation_type, "FSK")
        self.assertEqual(modulator.samples_per_symbol, 100)
        self.assertEqual(list(modulator.parameters), [-20e3, 20e3])
        messages = urh_cli.read_messages_to_send(args)
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0].plain_bits_str, "1010101011001100")
        self.assertEqual(messages[0].pause, 0.1 * 2e6)
        self.assertEqual(messages[1].plain_bits_str, "1010101011110000")
        self.assertEqual(messages[1].pause, 0.25 * 2e6)
        samples = urh_cli.modulate_messages(messages, modulator)
        self.assertEqual(
            len(samples), 2 * 16 * 100 + messages[0].pause + messages[1].pause
        )

    def test_read_messages_to_send(self):
        args = self.parser.parse_args(
            "--device HackRF --frequency 50e3 --sample-rate 2e6 -rx".split()
        )
        self.assertIsNone(urh_cli.read_messages_to_send(args))

        args = self.parser.parse_args(
            "--device HackRF --frequency 50e3 --sample-rate 2e6 -tx".split()
        )
        with self.assertRaises(SystemExit):
            urh_cli.read_messages_to_send(args)

        args = self.parser.parse_args(
            "--device HackRF --frequency 50e3 --sample-rate 2e6 -tx "
            "-file /tmp/test -m 1111".split()
        )
        with self.assertRaises(SystemExit):
            urh_cli.read_messages_to_send(args)

        test_messages = [
            "101010/1s",
            "10000/50ms",
            "00001111/100.5µs",
            "111010101/500ns",
            "1111001",
            "111110000/2000",
        ]
        args = self.parser.parse_args(
            (
                "--device HackRF --frequency 50e3 --sample-rate 2e6 -tx --pause 1337 "
                "-m " + " ".join(test_messages)
            ).split()
        )
        messages = urh_cli.read_messages_to_send(args)
        self.assertEqual(len(messages), len(test_messages))
        self.assertEqual(messages[0].decoded_bits_str, "101010")
        self.assertEqual(messages[0].pause, 2e6)

        self.assertEqual(messages[1].decoded_bits_str, "10000")
        self.assertEqual(messages[1].pause, 100e3)

        self.assertEqual(messages[2].decoded_bits_str, "00001111")
        self.assertEqual(messages[2].pause, 201)

        self.assertEqual(messages[3].decoded_bits_str, "111010101")
        self.assertEqual(messages[3].pause, 1)

        self.assertEqual(messages[4].decoded_bits_str, "1111001")
        self.assertEqual(messages[4].pause, 1337)

        self.assertEqual(messages[5].decoded_bits_str, "111110000")
        self.assertEqual(messages[5].pause, 2000)

        test_messages = ["aabb/2s"]
        filepath = tempfile.mktemp()
        with open(filepath, "w") as f:
            f.write("\n".join(test_messages))

        args = self.parser.parse_args(
            (
                "--device HackRF --frequency 50e3 --sample-rate 2e6 -tx --pause 1337 --hex "
                "-file " + filepath
            ).split()
        )
        messages = urh_cli.read_messages_to_send(args)
        self.assertEqual(len(messages), len(test_messages))
        self.assertEqual(messages[0].decoded_bits_str, "1010101010111011")
        self.assertEqual(messages[0].pause, 4e6)

    def test_parse_project_file(self):
        f = os.readlink(__file__) if os.path.islink(__file__) else __file__
        path = os.path.realpath(os.path.join(f, ".."))

        project_file = os.path.realpath(
            os.path.join(path, "..", "data", "TestProjectForCLI.xml")
        )
        tmp_project_file = os.path.join(tempfile.mkdtemp(), "URHProject.xml")
        shutil.copy(project_file, tmp_project_file)

        project_params = urh_cli.parse_project_file(tmp_project_file)
        self.assertGreater(len(project_params), 0)
