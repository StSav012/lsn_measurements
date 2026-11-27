import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Final

from nidaqmx.constants import AcquisitionType, ResolutionType, UsageTypeAI
from nidaqmx.errors import DaqError
from nidaqmx.system.device import Device
from nidaqmx.system.physical_channel import PhysicalChannel
from nidaqmx.system.system import System
from nidaqmx.task import Task
from nidaqmx.task.channels import AIChannel, AOChannel
from qtpy.QtCore import Qt, Signal, Slot
from qtpy.QtGui import QMouseEvent
from qtpy.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QLabel,
    QToolButton,
    QWidget,
)

__all__ = ["DacAdcGUI", "InputChannel", "decimal_places_for_resolution", "read_input_sample"]

_INPUT_MEASUREMENTS: Final[tuple[tuple[UsageTypeAI, str], ...]] = (
    (UsageTypeAI.VOLTAGE, "V"),
    (UsageTypeAI.CURRENT, "A"),
)
_DEFAULT_DECIMALS: Final[int] = 6
_MAX_DECIMALS: Final[int] = 15
_INPUT_SAMPLE_RATE: Final[float] = 1000.0


@dataclass(frozen=True)
class InputChannel:
    physical_channel: PhysicalChannel
    measurement_type: UsageTypeAI
    suffix: str


# noinspection pep8-naming
class ClickableValueLabel(QLabel):
    clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._decimals: int = 8
        self._value: float = math.nan
        self._suffix: str = ""
        self._nan_text: str = ""

    def update(self) -> None:
        if math.isnan(self._value):
            self.setText(self._nan_text)
        else:
            self.setText(f"{self._value:.{self._decimals}f}{self._suffix}")
        super().update()

    def setDecimals(self, decimals: int) -> None:
        if self._decimals == decimals:
            return
        if decimals < 0:
            raise ValueError("Invalid number of decimal places")
        self._decimals = decimals
        self.update()

    def setNanText(self, text: str) -> None:
        if self._nan_text == text:
            return
        self._nan_text = text
        if math.isnan(self._value):
            self.update()

    def setSuffix(self, suffix: str) -> None:
        if self._suffix == suffix:
            return
        self._suffix = suffix
        self.update()

    def setValue(self, value: float, *, suffix: str | None = None, decimals: int | None = None) -> None:
        if self._value == value:
            return
        self._value = value
        if suffix is not None:
            self._suffix = suffix
        if decimals is not None:
            self._decimals = decimals
        self.update()

    def value(self) -> float:
        return self._value

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


def decimal_places_for_resolution(minimum: float, maximum: float, bits: float) -> int:
    if not math.isfinite(minimum) or not math.isfinite(maximum) or not math.isfinite(bits) or bits <= 0:
        return _DEFAULT_DECIMALS

    voltage_step: float = abs(maximum - minimum) / (2 ** math.ceil(bits) - 1)
    if voltage_step <= 0 or not math.isfinite(voltage_step):
        return _DEFAULT_DECIMALS

    decimals: int = math.ceil(-math.log10(voltage_step))
    return min(_MAX_DECIMALS, max(0, decimals))


def _discover_channels() -> tuple[list[PhysicalChannel], list[InputChannel]]:
    output_channels: list[PhysicalChannel] = []
    input_channels: list[InputChannel] = []

    system: System = System.local()
    device: Device
    for device in system.devices:
        output_channels.extend(device.ao_physical_chans)

        channel: PhysicalChannel
        for channel in device.ai_physical_chans:
            supported_types: list[UsageTypeAI] = channel.ai_meas_types
            measurement_type: UsageTypeAI
            suffix: str
            for measurement_type, suffix in _INPUT_MEASUREMENTS:
                if measurement_type in supported_types:
                    input_channels.append(InputChannel(channel, measurement_type, suffix))
                    break

    return output_channels, input_channels


def _add_input_channel(task: Task, channel: InputChannel) -> AIChannel:
    if channel.measurement_type == UsageTypeAI.VOLTAGE:
        return task.ai_channels.add_ai_voltage_chan(channel.physical_channel.name)
    if channel.measurement_type == UsageTypeAI.CURRENT:
        return task.ai_channels.add_ai_current_chan(channel.physical_channel.name)
    raise ValueError(f"Unsupported measurement type: {channel.measurement_type}")


def read_input_sample(task: Task, channel: InputChannel) -> tuple[AIChannel, float]:
    input_channel: AIChannel = _add_input_channel(task, channel)
    task.timing.cfg_samp_clk_timing(
        rate=_INPUT_SAMPLE_RATE,
        sample_mode=AcquisitionType.FINITE,
        samps_per_chan=2,
    )
    result: float | list[float] = task.read(number_of_samples_per_channel=1)
    value: float = float(result[-1] if isinstance(result, list) else result)
    return input_channel, value


def _resolution_bits(resolution: float, units: ResolutionType) -> float:
    return resolution if units == ResolutionType.BITS else 0.0


class DacAdcGUI(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent=parent)

        self.setWindowTitle(self.tr("DAC & ADC Control"))

        self.output_channel_combo: QComboBox = QComboBox(self)
        self.output_channel_combo.setEditable(False)
        self.output_channel_combo.setAccessibleName(self.tr("Output channel"))
        self.output_voltage: QDoubleSpinBox = QDoubleSpinBox(self)
        self.output_voltage.setAccessibleName(self.tr("Output voltage"))
        self.output_voltage.setRange(-10.0, 10.0)
        self.output_voltage.setDecimals(_DEFAULT_DECIMALS)
        self.output_voltage.setSuffix(self.tr(" V"))

        self.button_zero_output: QToolButton = QToolButton(self)
        self.button_zero_output.setText(self.tr("→0←"))

        self.input_channel_combo: QComboBox = QComboBox(self)
        self.input_channel_combo.setEditable(False)
        self.input_channel_combo.setAccessibleName(self.tr("Input channel"))
        self.input_value: ClickableValueLabel = ClickableValueLabel(self)
        self.input_value.setAccessibleName(self.tr("Read value"))
        self.input_value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.input_value.setNanText(self.tr("Click to read"))
        self.input_value.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)

        self.button_zero_input: QToolButton = QToolButton(self)
        self.button_zero_input.setText(self.tr("→0←"))
        self.button_zero_input.setDisabled(True)
        self._offset: defaultdict[str, float] = defaultdict(float)

        self.status_label: QLabel = QLabel(self)
        self.status_label.setWordWrap(True)
        self.status_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)

        layout: QGridLayout = QGridLayout(self)
        layout.addWidget(QLabel(self.tr("Output:"), self), 0, 0)
        layout.addWidget(self.output_channel_combo, 0, 1)
        layout.addWidget(self.output_voltage, 0, 2)
        layout.addWidget(self.button_zero_output, 0, 3)
        layout.addWidget(QLabel(self.tr("Input:"), self), 1, 0)
        layout.addWidget(self.input_channel_combo, 1, 1)
        layout.addWidget(self.input_value, 1, 2)
        layout.addWidget(self.button_zero_input, 1, 3)
        layout.addWidget(self.status_label, 2, 0, 1, 4)

        self.output_channels: list[PhysicalChannel] = []
        self.input_channels: list[InputChannel] = []
        self._output_range: tuple[float, float] = (-10.0, 10.0)

        try:
            self.output_channels, self.input_channels = _discover_channels()
        except DaqError as error:
            self.status_label.setText(
                self.tr("Could not discover NI-DAQmx channels: {error}").format(error=error),
            )

        channel: PhysicalChannel
        for channel in self.output_channels:
            self.output_channel_combo.addItem(channel.name)
        input_channel: InputChannel
        for input_channel in self.input_channels:
            self.input_channel_combo.addItem(input_channel.physical_channel.name)

        self.output_channel_combo.currentIndexChanged.connect(self._on_output_channel_changed)
        self.input_channel_combo.currentIndexChanged.connect(self._on_input_channel_changed)
        self.output_voltage.valueChanged.connect(self._write_output_voltage)
        self.input_value.clicked.connect(self._read_input_value)
        self.button_zero_output.clicked.connect(self._on_button_zero_output_clicked)
        self.button_zero_input.clicked.connect(self._on_button_zero_input_clicked)

        self.output_channel_combo.setEnabled(bool(self.output_channels))
        self.input_channel_combo.setEnabled(bool(self.input_channels))
        self.output_voltage.setEnabled(bool(self.output_channels))
        self.button_zero_output.setEnabled(bool(self.output_channels))
        self.input_value.setEnabled(bool(self.input_channels))

        if self.output_channels:
            self._on_output_channel_changed(self.output_channel_combo.currentIndex())
        if self.input_channels:
            self._on_input_channel_changed(self.input_channel_combo.currentIndex())
        elif not self.status_label.text():
            self.status_label.setText(self.tr("No compatible input channels were found."))

    @Slot(int)
    def _on_output_channel_changed(self, index: int) -> None:
        if not 0 <= index < len(self.output_channels):
            return

        channel: PhysicalChannel = self.output_channels[index]
        try:
            with Task() as task:
                output_channel: AOChannel = task.ao_channels.add_ao_voltage_chan(channel.name)
                minimum: float = output_channel.ao_min
                maximum: float = output_channel.ao_max
                bits: float = _resolution_bits(output_channel.ao_resolution, output_channel.ao_resolution_units)
        except DaqError as error:
            self.status_label.setText(
                self.tr("Could not configure output channel: {error}").format(error=error),
            )
            self.output_voltage.setEnabled(False)
            return

        decimals: int = decimal_places_for_resolution(minimum, maximum, bits)
        self._output_range = (minimum, maximum)
        self.output_voltage.blockSignals(True)
        try:
            self.output_voltage.setRange(minimum, maximum)
            self.output_voltage.setDecimals(decimals)
            self.output_voltage.setSuffix(self.tr(" V"))
        finally:
            self.output_voltage.blockSignals(False)
        self.output_voltage.setEnabled(True)
        self.status_label.clear()

    @Slot(int)
    def _on_input_channel_changed(self, index: int) -> None:
        if not 0 <= index < len(self.input_channels):
            return

        self.input_value.setValue(math.nan)
        self.button_zero_input.setDisabled(True)
        self.status_label.clear()

    @Slot()
    def _on_button_zero_output_clicked(self) -> None:
        self.output_voltage.setValue(0.0)

    @Slot()
    def _on_button_zero_input_clicked(self) -> None:
        if not math.isnan(self.input_value.value()):
            self._offset[self.input_channel_combo.currentText()] += self.input_value.value()
            self.input_value.setValue(0.0)
        else:
            self.button_zero_input.setDisabled(True)

    @Slot(float)
    def _write_output_voltage(self, value: float) -> None:
        index: int = self.output_channel_combo.currentIndex()
        if not 0 <= index < len(self.output_channels):
            return

        channel: PhysicalChannel = self.output_channels[index]
        minimum: float
        maximum: float
        minimum, maximum = self._output_range
        try:
            with Task() as task:
                task.ao_channels.add_ao_voltage_chan(channel.name, min_val=minimum, max_val=maximum)
                task.write(value, auto_start=True)
        except DaqError as error:
            self.status_label.setText(
                self.tr("Could not write to output channel: {error}").format(error=error),
            )
            self.button_zero_input.setDisabled(True)
            return

        self.status_label.clear()

    @Slot()
    def _read_input_value(self) -> None:
        index: int = self.input_channel_combo.currentIndex()
        if not 0 <= index < len(self.input_channels):
            return

        channel: InputChannel = self.input_channels[index]
        try:
            with Task() as task:
                input_channel: AIChannel
                value: float
                input_channel, value = read_input_sample(task, channel)
                minimum: float = input_channel.ai_rng_low
                maximum: float = input_channel.ai_rng_high
                bits: float = _resolution_bits(input_channel.ai_resolution, input_channel.ai_resolution_units)
        except DaqError as error:
            self.status_label.setText(
                self.tr("Could not read from input channel: {error}").format(error=error),
            )
            self.button_zero_input.setDisabled(True)
            self.input_value.setValue(math.nan)
            return

        decimals: int = decimal_places_for_resolution(minimum, maximum, bits)
        suffix: str = self.tr(channel.suffix)
        if suffix:
            suffix = " " + suffix
        self.input_value.setValue(
            value - self._offset[self.input_channel_combo.currentText()],
            suffix=suffix,
            decimals=decimals,
        )
        self.button_zero_input.setEnabled(True)
        self.status_label.clear()


def main() -> None:
    app: QApplication = QApplication(sys.argv)
    window: DacAdcGUI = DacAdcGUI()
    window.show()
    app.exec()


if __name__ == "__main__":
    main()
