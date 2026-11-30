import importlib
import multiprocessing
import sys
import unittest
from unittest import mock


class TestSDRPlayInitDevice(unittest.TestCase):
    """
    Test device initialization of SDRPlay without hardware.
    The native extension is replaced by a mock, as it is only built
    when the SDRPlay API is installed.
    """

    RSP1 = {"serial": "1234", "device_ref": "a", "hw_version": 1, "available": 1}
    RSP2 = {"serial": "5678", "device_ref": "b", "hw_version": 2, "available": 1}

    @classmethod
    def setUpClass(cls):
        try:
            # Devices use multiprocessing: Ensure same start method as in QtTestCase
            multiprocessing.set_start_method("spawn")
        except RuntimeError:
            pass

    def setUp(self):
        self.lib = mock.Mock(
            spec=[
                "get_devices",
                "set_device_index",
                "set_gr_mode_for_dev_model",
                "set_antenna",
            ]
        )
        self.lib.get_devices.return_value = []
        self.lib.set_device_index.side_effect = self.__set_device_index
        self.lib.set_antenna.return_value = 0

        module = self.__import_device_module()
        for obj, name in ((module, "sdrplay"), (module.SDRPlay, "DEVICE_LIB")):
            patcher = mock.patch.object(obj, name, self.lib)
            patcher.start()
            self.addCleanup(patcher.stop)

        self.device = module.SDRPlay(433.92e6, 2e6, 2e6, 40)
        for connection in (
            self.device.parent_ctrl_conn,
            self.device.child_ctrl_conn,
            self.device.parent_data_conn,
            self.device.child_data_conn,
        ):
            self.addCleanup(connection.close)

    def __import_device_module(self):
        name = "urh.dev.native.SDRPlay"
        try:
            return importlib.import_module(name)
        except ImportError:
            # Native extension is not available: Import the device module with the mock
            # and remove both from the imported modules after the test again
            lib_name = "urh.dev.native.lib.sdrplay"
            self.addCleanup(sys.modules.pop, name, None)
            self.addCleanup(sys.modules.pop, lib_name, None)
            sys.modules[lib_name] = self.lib
            return importlib.import_module(name)

    @staticmethod
    def __set_device_index(index: int):
        if index < 0:
            # The native method takes an unsigned int
            raise OverflowError("can't convert negative value to unsigned int")
        return 0

    def __receive(self, device_number: int):
        """
        Run the target of the receive process and return its result
        together with the messages it sent to the parent process
        """
        self.device.device_number = device_number
        result = self.device.device_receive(*self.device.receive_process_arguments)

        messages = []
        while self.device.parent_ctrl_conn.poll():
            messages.append(self.device.parent_ctrl_conn.recv())

        return result, messages

    def test_no_device_connected(self):
        # https://github.com/jopohl/urh/issues/1148
        result, messages = self.__receive(device_number=0)

        self.assertFalse(result)
        self.assertEqual(
            messages[-2:],
            ["Could not find a connected SDRPlay", "failed to start rx mode"],
        )
        self.lib.set_device_index.assert_not_called()

    def test_device_number_out_of_range(self):
        self.lib.get_devices.return_value = [self.RSP2]

        for device_number in (1, -1):
            result, messages = self.__receive(device_number)

            self.assertFalse(result)
            self.assertIn(
                "Could not find SDRPlay device #{}".format(device_number), messages[-2]
            )
            self.assertEqual(messages[-1], "failed to start rx mode")

        self.lib.set_device_index.assert_not_called()

    def test_init_selected_device(self):
        self.lib.get_devices.return_value = [self.RSP1, self.RSP2]
        self.device.device_number = 1

        self.assertTrue(
            self.device.init_device(
                self.device.child_ctrl_conn,
                is_tx=False,
                parameters=self.device.device_parameters,
            )
        )
        self.lib.set_device_index.assert_called_once_with(1)
        self.lib.set_gr_mode_for_dev_model.assert_called_once_with(2)
        self.lib.set_antenna.assert_called_once_with(0)
