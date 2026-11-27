import unittest
from unittest.mock import Mock

from nidaqmx.constants import AcquisitionType, UsageTypeAI
from nidaqmx.task.channels import AIChannel

from ui.dac_adc_gui import InputChannel, decimal_places_for_resolution, read_input_sample


class DecimalPlacesForResolutionTest(unittest.TestCase):
    def test_precision_matches_voltage_range_and_adc_bits(self) -> None:
        self.assertEqual(decimal_places_for_resolution(-10.0, 10.0, 16), 4)
        self.assertEqual(decimal_places_for_resolution(-10.0, 10.0, 24), 6)

    def test_invalid_resolution_uses_safe_default(self) -> None:
        self.assertEqual(decimal_places_for_resolution(-10.0, 10.0, 0), 6)


class InputSampleTimingTest(unittest.TestCase):
    def test_reads_one_sample_using_finite_sample_clock_timing(self) -> None:
        physical_channel: Mock = Mock()
        physical_channel.name = "Dev1/ai0"
        channel: InputChannel = InputChannel(physical_channel, UsageTypeAI.VOLTAGE, "V")
        task: Mock = Mock()
        input_channel: Mock = Mock()
        task.ai_channels.add_ai_voltage_chan.return_value = input_channel
        task.read.return_value = 1.25

        actual_channel: AIChannel
        value: float
        actual_channel, value = read_input_sample(task, channel)

        self.assertIs(actual_channel, input_channel)
        self.assertEqual(value, 1.25)
        task.timing.cfg_samp_clk_timing.assert_called_once_with(
            rate=1000.0,
            sample_mode=AcquisitionType.FINITE,
            samps_per_chan=2,
        )
        task.read.assert_called_once_with(number_of_samples_per_channel=1)

    def test_uses_latest_value_when_read_returns_multiple_samples(self) -> None:
        physical_channel: Mock = Mock()
        physical_channel.name = "Dev1/ai0"
        channel: InputChannel = InputChannel(physical_channel, UsageTypeAI.VOLTAGE, "V")
        task: Mock = Mock()
        input_channel: Mock = Mock()
        task.ai_channels.add_ai_voltage_chan.return_value = input_channel
        task.read.return_value = [1.0, 1.25]

        actual_channel: AIChannel
        value: float
        actual_channel, value = read_input_sample(task, channel)

        self.assertIs(actual_channel, input_channel)
        self.assertEqual(value, 1.25)


if __name__ == "__main__":
    unittest.main()
