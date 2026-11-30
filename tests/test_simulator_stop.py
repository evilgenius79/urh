import socket
import threading
import time

import numpy as np
from PyQt6.QtTest import QTest

from tests.QtTestCase import QtTestCase
from urh import settings
from urh.plugins.NetworkSDRInterface.NetworkSDRInterfacePlugin import (
    NetworkSDRInterfacePlugin,
)
from urh.signalprocessing.Modulator import Modulator
from urh.simulator.SimulatorExpressionParser import SimulatorExpressionParser
from urh.util import util


class TestSimulatorStop(QtTestCase):
    def setUp(self):
        super().setUp()
        settings.OVERWRITE_RECEIVE_BUFFER_SIZE = 50000
        Modulator.FORCE_DTYPE = np.float32

        self.thread_errors = []
        self.old_excepthook = threading.excepthook
        threading.excepthook = lambda args: self.thread_errors.append(args.exc_value)

        self.server = socket.socket()
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(("", 0))
        self.server.listen(1)

    def tearDown(self):
        threading.excepthook = self.old_excepthook
        self.server.close()
        super().tearDown()

    def __wait_for(self, condition, timeout=10.0) -> bool:
        end_time = time.time() + timeout
        while time.time() < end_time:
            if condition():
                return True
            QTest.qWait(20)
        return condition()

    def __start_simulation_with_receive_timeout(self, error_handling_index: int):
        self.form.add_files([self.get_path_for_filename("testprofile.sim.xml")])
        self.form.project_manager.simulator_timeout_ms = 100
        self.form.project_manager.simulator_retries = 2
        self.form.project_manager.simulator_error_handling_index = error_handling_index

        self.dialog = self.form.simulator_tab_controller.get_simulator_dialog()
        name = NetworkSDRInterfacePlugin.NETWORK_SDR_NAME
        self.dialog.device_settings_rx_widget.ui.cbDevice.setCurrentText(name)
        self.dialog.device_settings_tx_widget.ui.cbDevice.setCurrentText(name)

        simulator = self.dialog.simulator
        simulator.sniffer.rcv_device.set_server_port(util.get_free_port())
        simulator.sender.device.set_client_port(self.server.getsockname()[1])

        self.dialog.ui.btnStartStop.click()
        return simulator

    def __read_log(self, simulator):
        # The dialog fetches the log messages of the simulator and shows them
        self.dialog.update_view()
        return self.dialog.ui.textEditSimulation.toPlainText()

    def test_receive_timeout_resend(self):
        simulator = self.__start_simulation_with_receive_timeout(0)
        # Nobody answers: After the retries the simulation stops by itself
        self.assertTrue(
            self.__wait_for(lambda: "Stop simulation" in self.__read_log(simulator))
        )
        self.assertFalse(simulator.is_simulating)
        self.assertTrue(
            self.__wait_for(lambda: not simulator.simulation_thread.is_alive())
        )
        log = self.__read_log(simulator)
        self.assertIn("Receive timeout", log)
        self.assertIn("Resending last message", log)
        self.assertIn("Stop simulation", log)
        self.assertEqual(self.thread_errors, [])
        self.assertTrue(self.__wait_for(lambda: not simulator.sniffer.is_running))

    def test_receive_timeout_stop(self):
        simulator = self.__start_simulation_with_receive_timeout(1)
        self.assertTrue(
            self.__wait_for(lambda: "Stop simulation" in self.__read_log(simulator))
        )
        self.assertFalse(simulator.is_simulating)
        self.assertTrue(
            self.__wait_for(lambda: not simulator.simulation_thread.is_alive())
        )
        log = self.__read_log(simulator)
        self.assertIn("Receive timeout", log)
        self.assertIn("Stop simulation", log)
        self.assertEqual(self.thread_errors, [])
        # Devices get stopped although the simulation thread ended the simulation
        self.assertTrue(self.__wait_for(lambda: not simulator.sniffer.is_running))

    def test_receive_timeout_restart(self):
        simulator = self.__start_simulation_with_receive_timeout(2)
        self.assertTrue(
            self.__wait_for(
                lambda: "Restarting simulation" in self.__read_log(simulator)
            )
        )
        self.assertEqual(self.thread_errors, [])
        self.assertTrue(simulator.is_simulating)
        self.assertTrue(simulator.simulation_thread.is_alive())

        simulator.stop()
        self.assertFalse(simulator.is_simulating)
        self.assertTrue(
            self.__wait_for(lambda: not simulator.simulation_thread.is_alive())
        )
        self.assertEqual(self.thread_errors, [])

    def test_devices_are_stopped_when_simulation_finishes(self):
        stc = self.form.simulator_tab_controller
        stc.ui.btnAddParticipant.click()
        stc.ui.btnAddParticipant.click()
        stc.ui.gvSimulator.add_empty_message(42)
        message = stc.simulator_config.get_all_messages()[0]
        message.source = stc.project_manager.participants[0]
        message.destination = stc.project_manager.participants[1]
        # URH only needs to send one message, then the simulation is finished
        message.source.simulate = True
        self.form.project_manager.simulator_num_repeat = 1

        self.dialog = stc.get_simulator_dialog()
        self.dialog.device_settings_tx_widget.ui.cbDevice.setCurrentText(
            NetworkSDRInterfacePlugin.NETWORK_SDR_NAME
        )
        simulator = self.dialog.simulator
        simulator.sender.device.set_client_port(self.server.getsockname()[1])
        stopped = []
        simulator.sender.device.stopped.connect(lambda: stopped.append(True))

        self.dialog.ui.btnStartStop.click()
        self.assertTrue(self.__wait_for(lambda: len(stopped) > 0))
        self.assertFalse(simulator.is_simulating)
        self.assertTrue(
            self.__wait_for(lambda: not simulator.simulation_thread.is_alive())
        )
        self.assertEqual(self.thread_errors, [])

    def test_stop_while_waiting_for_devices(self):
        simulator = self.__start_simulation_with_receive_timeout(1)
        simulator.stop()
        QTest.qWait(50)

        # Start again with devices that do not get ready
        simulator._stop_requested = False
        simulator.sniffer_ready = simulator.sender_ready = False
        simulator.is_simulating = True
        simulator._start_simulation_thread()
        QTest.qWait(100)
        self.assertTrue(simulator.simulation_thread.is_alive())

        start = time.time()
        simulator.stop()
        # The thread must end soon and must not start the simulation afterwards
        self.assertTrue(
            self.__wait_for(lambda: not simulator.simulation_thread.is_alive(), 2)
        )
        self.assertLess(time.time() - start, 2)
        self.assertFalse(simulator.is_simulating)
        self.assertNotIn("Simulation is running", self.__read_log(simulator)[-200:])
        self.assertEqual(self.thread_errors, [])

    def test_stop_is_kept_during_restart(self):
        simulator = self.__start_simulation_with_receive_timeout(2)
        self.assertTrue(
            self.__wait_for(
                lambda: "Restarting simulation" in self.__read_log(simulator)
            )
        )
        # A stop from the GUI must survive a reset by the simulation thread
        simulator._stop_requested = True
        simulator.reset()
        self.assertFalse(simulator.is_simulating)
        simulator.stop()
        self.assertTrue(
            self.__wait_for(lambda: not simulator.simulation_thread.is_alive())
        )
        self.assertEqual(self.thread_errors, [])

    def test_rule_condition_with_comparison(self):
        # ast.Num and ast.Str do not exist anymore in Python 3.14
        stc = self.form.simulator_tab_controller
        stc.ui.gvSimulator.add_empty_message(42)
        message = stc.simulator_config.get_all_messages()[0]
        stc.simulator_config.add_label(
            start=0, end=7, name="address", parent_item=message
        )
        parser = SimulatorExpressionParser(stc.simulator_config)

        for expression in (
            "item1.address == 5",
            'item1.address == "abc"',
            "not (item1.address >= 0x10)",
            "item1.address == item1.address",
        ):
            valid, message, _ = parser.validate_expression(expression, is_formula=False)
            self.assertTrue(valid, msg="{}: {}".format(expression, message))

        for expression in ("item1.address == True", "item1.address == [1]"):
            valid, _, _ = parser.validate_expression(expression, is_formula=False)
            self.assertFalse(valid, msg=expression)
