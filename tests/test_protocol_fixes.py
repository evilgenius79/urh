import os
import struct
import tempfile
from unittest import mock

from PyQt6.QtGui import QUndoStack

from tests.QtTestCase import QtTestCase
from urh.signalprocessing.Message import Message
from urh.signalprocessing.MessageType import MessageType
from urh.signalprocessing.ProtocolAnalyzer import ProtocolAnalyzer
from urh.signalprocessing.ProtocolAnalyzerContainer import ProtocolAnalyzerContainer
from urh.signalprocessing.Participant import Participant
from urh.ui.actions.DeleteBitsAndPauses import DeleteBitsAndPauses
from urh.ui.actions.Fuzz import Fuzz
from urh.util.Errors import Errors


class TestProtocolFromString(QtTestCase):
    def __get_bits(self, lines, **kwargs):
        protocol = ProtocolAnalyzer.get_protocol_from_string(lines, **kwargs)
        return [msg.plain_bits_str for msg in protocol.messages]

    def test_bits(self):
        self.assertEqual(self.__get_bits(["1010", "", " 0011 "]), ["1010", "0011"])
        # transcript lines
        self.assertEqual(self.__get_bits(["1 (A->B): 10101111"]), ["10101111"])

    def test_hex(self):
        self.assertEqual(self.__get_bits(["aF", "01"]), ["10101111", "00000001"])
        # Digits other than 0 and 1 are no bits
        self.assertEqual(self.__get_bits(["12", "90"]), ["00010010", "10010000"])
        # Prefix and separators
        for line in ("0xAABB", "aa:bb", "AA-BB", "aa,bb", "0xAA_BB"):
            self.assertEqual(self.__get_bits([line]), ["1010101010111011"], msg=line)
        self.assertEqual(self.__get_bits(["1010"], is_hex=True), ["0001000000010000"])

    def test_bits_with_separators(self):
        self.assertEqual(self.__get_bits(["1010_1111", "10-10"]), ["10101111", "1010"])
        self.assertEqual(self.__get_bits(["1,0,1"]), ["101"])

    def test_pause(self):
        protocol = ProtocolAnalyzer.get_protocol_from_string(
            ["1010/10ms", "1100/42", "11"], default_pause=7, sample_rate=1e6
        )
        self.assertEqual([msg.pause for msg in protocol.messages], [10000, 42, 7])

    def test_invalid_input(self):
        for lines in (
            ["hello world"],
            ["1010", "# a comment"],
            ["1010/abc"],
            ["1010/"],
            ["1010/10us"],
            ["0xGG"],
        ):
            with self.assertRaises(ValueError, msg=str(lines)):
                ProtocolAnalyzer.get_protocol_from_string(lines)

        with self.assertRaises(ValueError):
            ProtocolAnalyzer.get_protocol_from_string(["10ab"], is_hex=False)

    def test_open_text_file_without_messages(self):
        filename = os.path.join(tempfile.mkdtemp(), "notes.txt")
        with open(filename, "w") as f:
            f.write("These are my notes\nAA:BB:ZZ\n")

        with mock.patch.object(Errors, "generic_error") as error_mock:
            self.form.add_files([filename])
            error_mock.assert_called_once()
        self.assertEqual(self.form.compare_frame_controller.protocol_model.row_count, 0)

        with open(filename, "w") as f:
            f.write("AA:BB:CC\n0102\n")
        self.form.add_files([filename])
        cfc = self.form.compare_frame_controller
        self.assertEqual(cfc.protocol_model.row_count, 2)
        self.assertEqual(cfc.proto_analyzer.messages[0].plain_hex_str, "aabbcc")


class TestProtocolFixes(QtTestCase):
    def setUp(self):
        # No main window needed
        pass

    @staticmethod
    def __get_generator_protocol(labels, messages):
        message_type = MessageType("test")
        for name, start, end in labels:
            message_type.add_protocol_label(start, end - 1, name=name)
        protocol = ProtocolAnalyzer(None)
        for bits in messages:
            protocol.messages.append(Message(list(bits), 100, message_type))
        generator_protocol = ProtocolAnalyzerContainer()
        generator_protocol.insert_protocol_analyzer(0, protocol)
        return generator_protocol

    def test_fuzzing_indices_and_undo(self):
        protocol = self.__get_generator_protocol(
            [("fuzz", 4, 8)],
            [[0] * 8, [1, 1, 1, 1, 0, 0, 0, 0], [1, 0, 1, 0, 0, 0, 0, 0]],
        )
        label = protocol.messages[0].message_type[0]
        label.fuzz_values = ["0000", "0001", "0010"]
        original_messages = protocol.plain_bits_str

        undo_stack = QUndoStack()
        action = Fuzz(protocol, "Successive")
        undo_stack.push(action)
        self.assertEqual(protocol.num_messages, 9)
        self.assertEqual(
            action.added_message_indices,
            [i for i, msg in enumerate(protocol.messages) if msg.fuzz_created],
        )
        self.assertEqual(action.added_message_indices, [1, 2, 4, 5, 7, 8])

        undo_stack.undo()
        self.assertEqual(protocol.plain_bits_str, original_messages)

    def test_delete_bits_updates_labels(self):
        def labels_after_delete(labels, start, end):
            protocol = self.__get_generator_protocol(labels, [[0, 1] * 32])
            protocol.delete_messages(0, 0, start, end - 1, 0, False)
            message_type = protocol.messages[0].message_type
            return sorted((lbl.name, lbl.start, lbl.end) for lbl in message_type)

        labels = [("A", 0, 16), ("B", 16, 32), ("C", 32, 48), ("D", 48, 64)]
        # Delete inside of label A: it is removed, all other labels move
        self.assertEqual(
            labels_after_delete(labels, 4, 12),
            [("B", 8, 24), ("C", 24, 40), ("D", 40, 56)],
        )
        # Delete exactly label A
        self.assertEqual(
            labels_after_delete(labels, 0, 16),
            [("B", 0, 16), ("C", 16, 32), ("D", 32, 48)],
        )
        # Delete in front of a label: the label stays, even if it starts at the end
        self.assertEqual(labels_after_delete([("B", 8, 16)], 4, 8), [("B", 4, 12)])
        self.assertEqual(labels_after_delete([("B", 8, 16)], 3, 7), [("B", 4, 12)])
        # Delete behind a label
        self.assertEqual(labels_after_delete([("B", 8, 16)], 16, 20), [("B", 8, 16)])
        # Overlap with two labels
        self.assertEqual(
            labels_after_delete(labels, 12, 20), [("C", 24, 40), ("D", 40, 56)]
        )

    def test_undo_delete_keeps_messages(self):
        sub_protocol = ProtocolAnalyzer(None)
        alice = Participant("Alice", "A")
        message_type = sub_protocol.default_message_type
        for bits in ("1010101011110000", "1010101000001111", "1010"):
            sub_protocol.messages.append(
                Message(list(map(int, bits)), 100, message_type, participant=alice)
            )

        # Like the protocol of the analysis tab, which shows messages of signals
        protocol = ProtocolAnalyzer(None)
        protocol.message_types = [message_type]
        protocol.messages = list(sub_protocol.messages)
        original_messages = list(protocol.messages)
        original_bits = protocol.plain_bits_str

        undo_stack = QUndoStack()
        undo_stack.push(
            DeleteBitsAndPauses(
                protocol,
                0,
                2,
                0,
                3,
                0,
                True,
                subprotos=[sub_protocol],
                update_label_ranges=False,
            )
        )
        # The third message is empty now and was removed
        self.assertEqual(protocol.plain_bits_str, ["101011110000", "101000001111"])

        undo_stack.undo()
        self.assertEqual(protocol.plain_bits_str, original_bits)
        self.assertEqual(sub_protocol.plain_bits_str, original_bits)
        for msg, original_message in zip(protocol.messages, original_messages):
            self.assertIs(msg, original_message)
            self.assertIs(msg.message_type, message_type)
            self.assertIs(msg.participant, alice)

        undo_stack.redo()
        self.assertEqual(protocol.plain_bits_str, ["101011110000", "101000001111"])
        undo_stack.undo()
        self.assertEqual(protocol.plain_bits_str, original_bits)

    def test_undo_delete_restores_labels(self):
        labels = [("A", 0, 8), ("B", 8, 16), ("C", 16, 24)]
        protocol = self.__get_generator_protocol(labels, [[0, 1] * 12, [1, 0] * 12])

        def get_labels():
            return [
                sorted((lbl.name, lbl.start, lbl.end) for lbl in msg.message_type)
                for msg in protocol.messages
            ]

        original_bits = protocol.plain_bits_str
        self.assertEqual(get_labels(), [labels, labels])

        undo_stack = QUndoStack()
        for _ in range(2):
            undo_stack.push(DeleteBitsAndPauses(protocol, 0, 1, 2, 5, 0, False))
            self.assertEqual(
                get_labels(), [[("B", 4, 12), ("C", 12, 20)]] * 2, msg="delete"
            )
            undo_stack.undo()
            self.assertEqual(get_labels(), [labels, labels], msg="undo")
            self.assertEqual(protocol.plain_bits_str, original_bits)

    def test_delete_bits_of_messages_with_shared_message_type(self):
        # The labels of a message type must be moved once, not once per message
        message_type = MessageType("shared")
        message_type.add_protocol_label(8, 11, name="label")
        protocol = ProtocolAnalyzer(None)
        for _ in range(3):
            protocol.messages.append(Message([1, 0] * 8, 0, message_type))

        undo_stack = QUndoStack()
        undo_stack.push(DeleteBitsAndPauses(protocol, 0, 2, 0, 3, 0, False))
        for msg in protocol.messages:
            self.assertEqual(len(msg), 12)
            self.assertEqual(
                [(lbl.name, lbl.start, lbl.end) for lbl in msg.message_type],
                [("label", 4, 8)],
            )

        undo_stack.undo()
        for msg in protocol.messages:
            self.assertEqual(len(msg), 16)
            self.assertEqual(
                [(lbl.name, lbl.start, lbl.end) for lbl in msg.message_type],
                [("label", 8, 12)],
            )

    def test_convert_index_between_hex_and_ascii(self):
        message = Message([1, 0] * 32, 0, MessageType("test"))
        self.assertEqual(message.convert_index(4, 1, 2, True)[0], 2)
        self.assertEqual(message.convert_index(8, 1, 2, True)[0], 4)
        self.assertEqual(message.convert_index(2, 2, 1, True)[0], 4)
        self.assertEqual(message.convert_index(4, 2, 1, True)[0], 8)

        for bit_index in range(64):
            hex_index = message.convert_index(bit_index, 0, 1, True)[0]
            ascii_index = message.convert_index(bit_index, 0, 2, True)[0]
            self.assertEqual(hex_index, bit_index // 4)
            self.assertEqual(ascii_index, bit_index // 8)
            self.assertEqual(
                message.convert_index(hex_index, 1, 2, True)[0], ascii_index
            )
            self.assertEqual(
                message.convert_index(ascii_index, 2, 1, True)[0], 2 * ascii_index
            )

    @staticmethod
    def __read_pcapng_packets(filename: str) -> list:
        with open(filename, "rb") as f:
            raw = f.read()

        result, pos = [], 0
        while pos < len(raw):
            block_type, block_length = struct.unpack(">II", raw[pos : pos + 8])
            if block_type == 6:  # enhanced packet block
                length = struct.unpack(">I", raw[pos + 20 : pos + 24])[0]
                result.append(raw[pos + 28 : pos + 28 + length].hex())
            pos += block_length
        return result

    def test_pcapng_export_has_no_padding_for_labels(self):
        bits = "1010101010101010" + "1001101001111101" + "0001001000110100"
        for labels in ([], [(0, 12)], [(0, 12), (12, 20)]):
            protocol = ProtocolAnalyzer(None)
            for start, end in labels:
                protocol.default_message_type.add_protocol_label(start, end - 1)
            protocol.messages.append(
                Message(list(map(int, bits)), 0, protocol.default_message_type)
            )

            filename = os.path.join(tempfile.mkdtemp(), "test.pcapng")
            protocol.to_pcapng(filename)
            self.assertEqual(
                self.__read_pcapng_packets(filename), ["aaaa9a7d1234"], msg=labels
            )
