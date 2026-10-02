from collections.abc import Sequence
from contextlib import suppress
from queue import Queue
from threading import Event, Thread
from typing import Final, Literal

import numpy as np
from nidaqmx.constants import AcquisitionType
from nidaqmx.errors import DaqError, DaqReadError
from nidaqmx.stream_readers import AnalogMultiChannelReader
from nidaqmx.system.physical_channel import PhysicalChannel
from nidaqmx.task import Task
from numpy.typing import NDArray

from hardware import device_adc
from utils import drain_queue

type F64Array = NDArray[np.float64]

__all__ = ["NoiseMeasurement"]


class NoiseMeasurement(Thread):
    def __init__(
        self,
        *channels: PhysicalChannel,
        sample_rate: float,
        sources: dict[PhysicalChannel | str, float],
        delay_before_source_set: float = 0.0,
        delay_after_source_set: float = 0.0,
        zero_sources: bool = False,
    ) -> None:
        super().__init__()
        self.results_queue: Queue[tuple[float, F64Array]] = Queue()

        self.channels: Sequence[PhysicalChannel] = channels
        self.sample_rate: Final[float] = sample_rate
        self.sources: dict[PhysicalChannel | str, float] = sources.copy()
        self.delay_before_source_set: float = delay_before_source_set
        self.delay_after_source_set: float = delay_after_source_set
        self.zero_sources: bool = zero_sources

        self._done: Event = Event()
        self.sources_ready: Event = Event()

    def stop(self) -> None:
        self._done.set()
        self.sources_ready.clear()

    def run(self) -> None:
        self._done.clear()
        self.sources_ready.clear()

        task_adc: Task
        task_dac: Task
        with Task() as task_adc, Task() as task_dac:
            try:
                task_adc.read(timeout=1.0)
            except DaqError:
                device_adc.reset_device()

            outs: dict[str, float] = {}
            vs: list[float] = []
            for ch, v in self.sources.items():
                if isinstance(ch, PhysicalChannel):
                    ch = ch.name
                outs[ch] = v
            if outs:
                for ch, v in sorted(outs.items()):
                    task_dac.ao_channels.add_ao_voltage_chan(ch)
                    vs.append(v)
                if self.zero_sources:
                    task_dac.write([0.0] * len(outs))
                    task_dac.wait_until_done()
                    task_dac.stop()
                self._done.wait(self.delay_before_source_set)
                task_dac.write(vs)
                task_dac.wait_until_done()
                task_dac.stop()
                self._done.wait(self.delay_after_source_set)

            for channel in self.channels:
                task_adc.ai_channels.add_ai_voltage_chan(channel.name)

            task_adc.timing.cfg_samp_clk_timing(
                rate=self.sample_rate,
                sample_mode=AcquisitionType.CONTINUOUS,
            )

            adc_stream: AnalogMultiChannelReader = AnalogMultiChannelReader(task_adc.in_stream)

            number_of_channels: int = task_adc.number_of_channels
            sample_clock_rate: float = task_adc.timing.samp_clk_rate

            data: F64Array = np.empty((number_of_channels, task_adc.timing.samp_quant_samp_per_chan), dtype=np.float64)

            def reading_task_callback(
                _task_idx: int,
                _event_type: int,
                num_samples: int,
                _callback_data: object,
            ) -> Literal[0]:
                nonlocal data

                if data.shape != (number_of_channels, num_samples):
                    data = np.empty((number_of_channels, num_samples), dtype=np.double)
                with suppress(DaqReadError):
                    adc_stream.read_many_sample(data, num_samples)
                    self.results_queue.put((sample_clock_rate, data))
                return 0

            task_adc.register_every_n_samples_acquired_into_buffer_event(
                task_adc.timing.samp_quant_samp_per_chan,
                reading_task_callback,
            )

            task_adc.start()

            self.sources_ready.set()

            self._done.wait()

            task_adc.stop()

            self.sources_ready.clear()

            if outs and self.zero_sources:
                task_dac.write([0.0] * len(outs))
                task_dac.wait_until_done()
                task_dac.stop()

        drain_queue(self.results_queue)
        self._done.set()
