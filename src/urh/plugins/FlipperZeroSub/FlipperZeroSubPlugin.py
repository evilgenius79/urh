import itertools
import os
import sys
import time

# from subprocess import PIPE, Popen
# from threading import Thread

import numpy as np
from PyQt6.QtCore import pyqtSignal

from urh import settings
from urh.plugins.Plugin import SDRPlugin
from urh.signalprocessing.IQArray import IQArray
from urh.signalprocessing.Message import Message
from urh.util.Errors import Errors
from urh.util.Logger import logger


class FlipperZeroSubPlugin(SDRPlugin):
    def __init__(self):
        super().__init__(name="FlipperZeroSub")

    def getFuriHalString(self, modulation_type, given_bandwidth_deviation=0):
        if modulation_type == "ASK":
            if given_bandwidth_deviation > 500:
                # OOK, bandwidth 650kHz, asynchronous
                FuriHalString = "FuriHalSubGhzPresetOok650Async"
                bandwidth_deviation = 650
            else:
                # OOK, bandwidth 270kHz, asynchronous
                FuriHalString = "FuriHalSubGhzPresetOok270Async"
                bandwidth_deviation = 270
        elif modulation_type == "FSK":
            if given_bandwidth_deviation > 20:
                # FM, deviation 47.60742 kHz, asynchronous
                FuriHalString = "FuriHalSubGhzPreset2FSKDev476Async"
                bandwidth_deviation = 47.6
            else:
                # FM, deviation 2.380371 kHz, asynchronous
                FuriHalString = "FuriHalSubGhzPreset2FSKDev238Async"
                bandwidth_deviation = 2.38
        elif modulation_type == "GFSK":
            # GFSK, deviation 19.042969 kHz, 9.996Kb/s, asynchronous
            FuriHalString = "FuriHalSubGhzPresetGFSK9_99KbAsync"
            bandwidth_deviation = 19.04
        elif modulation_type == "PSK":
            FuriHalString = "FuriHalSubGhzPresetCustom"
            bandwidth_deviation = 238
        else:  # Fallback is Flipper Zero SubGHz default
            # OOK, bandwidth 650kHz, asynchronous
            FuriHalString = "FuriHalSubGhzPresetOok650Async"
            bandwidth_deviation = 650
        return FuriHalString, bandwidth_deviation

    def write_sub_file(
        self, filename, messages, sample_rates, modulators, project_manager
    ):
        # Check whether the message != NULL
        if len(messages) == 0:
            logger.debug("Empty signal!")
            return False

        # Get Flipper Zero FuriHal Preset and its datarate
        frequency = int(project_manager.device_conf["frequency"])
        preset, bandwidth_deviation = self.getFuriHalString(
            modulators[messages[0].modulator_index].modulation_type, 1000
        )  # TODO: last parameter is bandwidth/deviation of preset profile. Hardcoded to 1000 until it becomes clear how to find the value from signal data properly

        # Create signal: durations in microseconds, positive for 1 and negative for 0.
        # Like for sending with a SDR, the encoded bits are used and the timing is given
        # by symbol length and sample rate of the modulator of the message
        signal = []
        for msg, sample_rate in zip(messages, sample_rates):
            symbol_duration = (
                1e6 * modulators[msg.modulator_index].samples_per_symbol / sample_rate
            )
            for bit, bits in itertools.groupby(msg.encoded_bits):
                duration = len(list(bits)) * symbol_duration
                signal.append(duration if bit == 1 else -duration)
            # Pause after message
            signal.append(-1e6 * msg.pause / sample_rate)

        # Write Flipper Zero SubGHz protocol header and signal
        try:
            IQArray.write_sub_file(filename, signal, frequency, preset)
        except OSError as e:
            logger.debug(f"Could not open {filename} for writing: {e}")
            return False

        return True
