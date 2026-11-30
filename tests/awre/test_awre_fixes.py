import copy
import unittest

import numpy as np

from urh.ainterpretation import AutoInterpretation
from urh.awre.CommonRange import CommonRange
from urh.awre.FormatFinder import FormatFinder
from urh.awre.Histogram import Histogram
from urh.cythonext import awre_util
from urh.signalprocessing.Message import Message
from urh.signalprocessing.MessageType import MessageType
from urh.signalprocessing.Participant import Participant
from urh.signalprocessing.ProtocolAnalyzer import ProtocolAnalyzer
from urh.util.GenericCRC import GenericCRC


class TestAWREFixes(unittest.TestCase):
    def test_detect_center_with_outliers(self):
        # Tiny variance with a few outliers led to billions of histogram bins
        rect = np.full(10000, 0.5, dtype=np.float32)
        rect[::2] += 1e-7
        rect[5000] = 1000.0
        # must return quickly without exhausting memory
        AutoInterpretation.detect_center(rect)

    def test_detect_center_degenerate_input(self):
        self.assertIsNone(
            AutoInterpretation.detect_center(np.array([], dtype=np.float32))
        )
        self.assertIsNone(
            AutoInterpretation.detect_center(np.full(100, -5, dtype=np.float32))
        )
        self.assertIsNone(
            AutoInterpretation.detect_center(np.full(100, 0.5, dtype=np.float32))
        )
        rect = np.full(100, 0.5, dtype=np.float32)
        rect[10:20] = np.nan
        self.assertIsNone(AutoInterpretation.detect_center(rect))

    def test_raw_preamble_position_stays_inside_message(self):
        self.assertEqual(
            awre_util.get_raw_preamble_position(np.array([], dtype=np.uint8)),
            (0, 0, 0),
        )
        for trailing in (0, 1):
            # The byte behind the message must not have an influence
            buffer = np.array([1, 0] * 4 + [trailing], dtype=np.uint8)
            self.assertEqual(awre_util.get_raw_preamble_position(buffer[:8]), (0, 6, 8))
            buffer = np.array([1, 0, 1, 0, 1, 0, 1, trailing], dtype=np.uint8)
            self.assertEqual(awre_util.get_raw_preamble_position(buffer[:7]), (0, 4, 6))
        for bits in ([1], [0], [1, 1, 1, 1], [1, 1, 0], [1, 0]):
            awre_util.get_raw_preamble_position(np.array(bits, dtype=np.uint8))

    def test_crc_check_skips_too_short_messages(self):
        crc = GenericCRC(polynomial="16_standard")
        data = np.array([1, 0, 1, 1, 0, 0, 1, 0] * 4, dtype=np.uint8)
        full = np.concatenate((data, crc.crc(data))).astype(np.uint8)
        self.assertEqual(len(full), 48)
        for behind in (full[44:48], 1 - full[44:48]):
            buffer = np.concatenate((full[:44], behind)).astype(np.uint8)
            result = awre_util.check_crc_for_messages(
                [0, 1], [full, buffer[:44]], 0, 32, 32, 48, *crc.get_parameters()
            )
            self.assertEqual(result, {0})

    def test_histogram_uses_most_frequent_value(self):
        common = np.array([0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 0], dtype=np.uint8)
        outlier = common.copy()
        outlier[3] = 1
        for vectors in ([outlier] + [common] * 9, [common] * 9 + [outlier]):
            histogram = Histogram(vectors)
            get_value = getattr(histogram, "_Histogram__get_value_for_common_range")
            self.assertEqual(get_value(0, 12).tolist(), common.tolist())

    def test_adjacent_range_is_no_overlap(self):
        rng = CommonRange(8, 4, message_indices={0})
        result = rng.ensure_not_overlaps(0, 8)
        self.assertEqual(len(result), 1)
        self.assertEqual((result[0].start, result[0].length), (8, 4))

    def test_auto_assign_labels_keeps_message_types(self):
        protocol = ProtocolAnalyzer(None)
        preamble, sync = "10101010", "1001110100101101"
        for i in range(8):
            bits = preamble + sync + "{0:08b}".format(i) + "11001010" * 2
            protocol.messages.append(Message.from_plain_bits_str(bits, pause=1000))
        ack = MessageType("ACK")
        ack.add_protocol_label(0, 3, name="my ack flag")
        protocol.message_types.append(ack)
        default = protocol.default_message_type
        for message in protocol.messages:
            message.message_type = default

        protocol.auto_assign_labels()
        self.assertEqual(protocol.message_types[0].id, default.id)
        self.assertIn(ack.id, [mt.id for mt in protocol.message_types])
        kept = next(mt for mt in protocol.message_types if mt.id == ack.id)
        self.assertEqual([lbl.name for lbl in kept], ["my ack flag"])

    def test_participant_address_formats(self):
        messages = []
        for i in range(4):
            message = Message.from_plain_bits_str("10101010" * 6, pause=1000)
            message.participant = Participant("Alice", "A", address_hex="0x1b:60 ")
            messages.append(message)
        messages[2].participant = messages[0].participant
        participant = copy.copy(messages[0].participant)
        for message in messages:
            message.participant = participant
        format_finder = FormatFinder(messages)
        self.assertEqual(
            format_finder.known_participant_addresses[0].tolist(),
            [0x1, 0xB, 0x6, 0x0],
        )

        participant.address_hex = "zz"
        self.assertEqual(FormatFinder(messages).known_participant_addresses, {})
