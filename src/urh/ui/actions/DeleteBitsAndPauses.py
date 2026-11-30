from PyQt6.QtGui import QUndoCommand

from urh.signalprocessing.ProtocolAnalyzer import ProtocolAnalyzer


class DeleteBitsAndPauses(QUndoCommand):
    def __init__(
        self,
        proto_analyzer: ProtocolAnalyzer,
        start_message: int,
        end_message: int,
        start: int,
        end: int,
        view: int,
        decoded: bool,
        subprotos=None,
        update_label_ranges=True,
    ):
        super().__init__()

        self.sub_protocols = (
            [] if subprotos is None else subprotos
        )  # type: list[ProtocolAnalyzer]
        self.view = view
        self.end = end
        self.start = start
        self.end_message = end_message
        self.start_message = start_message
        self.proto_analyzer = proto_analyzer
        self.decoded = decoded
        self.saved_messages = []
        self.removed_message_indices = []
        self.sub_protocol_history = {}  # for CFC
        self.update_label_ranges = update_label_ranges
        for sub_protocol in self.sub_protocols:
            self.sub_protocol_history[sub_protocol] = sub_protocol.messages

        self.setText("Delete")

    def redo(self):
        # Keep the messages themselves together with the state that gets changed by
        # deleting. Messages must not be replaced by copies on undo, because they are
        # shared with the protocols of the signals and share message types and
        # participants with other messages.
        self.saved_messages = [
            (
                msg,
                msg.plain_bits[:],
                [(lbl, lbl.start, lbl.end) for lbl in msg.message_type],
            )
            for msg in self.proto_analyzer.messages[
                self.start_message : self.end_message + 1
            ]
        ]
        self.removed_message_indices = self.proto_analyzer.delete_messages(
            self.start_message,
            self.end_message,
            self.start,
            self.end,
            self.view,
            self.decoded,
            self.update_label_ranges,
        )

    def undo(self):
        # Messages that became empty were removed
        for i in sorted(self.removed_message_indices):
            self.proto_analyzer.messages.insert(
                i, self.saved_messages[i - self.start_message][0]
            )

        for msg, plain_bits, labels in self.saved_messages:
            msg.plain_bits = plain_bits
            if self.update_label_ranges:
                # Labels were removed or moved (possibly in place)
                msg.message_type[:] = [lbl for lbl, _, _ in labels]
                for lbl, start, end in labels:
                    lbl.start, lbl.end = start, end

        for sub_protocol in self.sub_protocol_history.keys():
            sub_protocol.messages = self.sub_protocol_history[sub_protocol]

        self.saved_messages.clear()
        self.removed_message_indices.clear()
