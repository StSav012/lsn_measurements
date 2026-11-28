from collections.abc import Sequence

import pyqtgraph as pg
from nidaqmx.system.physical_channel import PhysicalChannel
from qtpy.QtCore import QSettings, Slot
from qtpy.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QWidget,
)

from hardware import device_adc, device_dac

from .circuitry_dialog import CircuitryDialogCallerButton

__all__ = ["SourceBox"]


class SourceBox(QGroupBox):
    def __init__(self, settings: QSettings, settings_group: str | Sequence[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self.settings: QSettings = settings
        self.settings_group: list[str] = (
            list(settings_group) if not isinstance(settings_group, str) else [settings_group]
        )

        self.circuitry: CircuitryDialogCallerButton = CircuitryDialogCallerButton(settings, settings_group, self)
        self.spin_voltage: pg.SpinBox = pg.SpinBox(self)
        self.spin_current: pg.SpinBox = pg.SpinBox(self)
        self.check_zero_before_pulse: QCheckBox = QCheckBox(self.tr("Zero before pulse"), self)
        self.spin_zero_before_pulse: pg.SpinBox = pg.SpinBox(self)
        self.check_make_step: QCheckBox = QCheckBox(self.tr("Auto increase by"), self)
        self.spin_voltage_step: pg.SpinBox = pg.SpinBox(self)
        self.spin_current_step: pg.SpinBox = pg.SpinBox(self)

        self.setup_ui_appearance()
        self.setup_actions()

    def setup_ui_appearance(self) -> None:
        opts: dict[str, bool | str | int | float]
        opts = dict(
            suffix=self.tr("V"),
            siPrefix=True,
            decimals=3,
            dec=True,
            compactHeight=False,
            format="{scaledValue:.{decimals}f}{suffixGap}{siPrefix}{suffix}",
            scaleAtZero=1.0,
        )
        self.spin_voltage.setOpts(**opts)
        self.spin_voltage_step.setOpts(**opts)
        self.spin_voltage.setRange(*device_dac.ao_voltage_rngs)

        opts.update(
            dict(
                suffix=self.tr("A"),
                format="{scaledValue:.{decimals}f}{suffixGap}{siPrefix}{suffix}",
                scaleAtZero=1e-9,
            )
        )
        self.spin_current.setOpts(**opts)
        self.spin_current_step.setOpts(**opts)

        zero_opts: dict[str, bool | str | int | float] = dict(
            suffix=self.tr("s"),
            siPrefix=True,
            decimals=3,
            dec=True,
            compactHeight=False,
            format="{scaledValue:.{decimals}f}{suffixGap}{siPrefix}{suffix}",
            scaleAtZero=1e-9,
        )
        self.spin_zero_before_pulse.setOpts(**zero_opts)
        min_zero_duration: float = 1.0 / device_adc.ai_max_multi_chan_rate
        self.spin_zero_before_pulse.setMinimum(min_zero_duration)
        self.spin_zero_before_pulse.setValue(min_zero_duration)

        layout: QFormLayout = QFormLayout()
        bias_layout: QHBoxLayout = QHBoxLayout()
        bias_layout.addWidget(self.spin_voltage)
        bias_layout.addWidget(self.spin_current)
        layout.addRow(self.tr("Bias:"), bias_layout)
        layout.addRow(self.check_zero_before_pulse, self.spin_zero_before_pulse)
        increment_layout: QHBoxLayout = QHBoxLayout()
        increment_layout.addWidget(self.spin_voltage_step)
        increment_layout.addWidget(self.spin_current_step)
        layout.addRow(self.check_make_step, increment_layout)
        layout.addRow(self.circuitry)
        self.setLayout(layout)
        self.setCheckable(True)

    def setup_actions(self) -> None:
        self.circuitry.changed.connect(self.on_spin_circuitry_changed)
        self.spin_voltage.valueChanged.connect(self.on_spin_voltage_value_changed)
        self.spin_current.valueChanged.connect(self.on_spin_current_value_changed)
        self.spin_voltage_step.valueChanged.connect(self.on_spin_voltage_step_value_changed)
        self.spin_current_step.valueChanged.connect(self.on_spin_current_step_value_changed)

    def load_settings(self) -> None:
        self.circuitry.load_settings()

        entered_groups: list[str] = []
        while group := self.settings.group():
            entered_groups.append(group)
            self.settings.endGroup()

        for group in self.settings_group:
            self.settings.beginGroup(group)
        self.setChecked(self.settings.value("enabled", True, bool))
        self.spin_voltage.setValue(self.settings.value("voltage", 0.0, float))
        self.check_zero_before_pulse.setChecked(self.settings.value("zeroBeforePulse", False, bool))
        self.spin_zero_before_pulse.setValue(self.settings.value("zeroBeforePulseDuration", 0.0, float))
        self.spin_current_step.setValue(self.settings.value("currentStep", 0.0, float))
        self.spin_current.blockSignals(True)
        self.spin_current.setValue(self.current)
        self.spin_current.blockSignals(False)
        self.spin_current_step.setOpts(scaleAtZero=self.current)
        for _group in self.settings_group:
            self.settings.endGroup()

        for group in reversed(entered_groups):
            self.settings.beginGroup(group)

    def save_settings(self) -> None:
        entered_groups: list[str] = []
        while group := self.settings.group():
            entered_groups.append(group)
            self.settings.endGroup()

        for group in self.settings_group:
            self.settings.beginGroup(group)
        self.settings.setValue("enabled", self.isChecked())
        self.settings.setValue("voltage", self.spin_voltage.value())
        self.settings.setValue("zeroBeforePulse", self.check_zero_before_pulse.isChecked())
        self.settings.setValue("zeroBeforePulseDuration", self.spin_zero_before_pulse.value())
        self.settings.setValue("currentStep", self.spin_current_step.value())
        for _group in self.settings_group:
            self.settings.endGroup()

        for group in reversed(entered_groups):
            self.settings.beginGroup(group)

    @Slot()
    def on_spin_circuitry_changed(self) -> None:
        self.spin_current.blockSignals(True)
        self.spin_current.setValue(self.current)
        self.spin_current.blockSignals(False)

        self.spin_current_step.blockSignals(True)
        self.spin_current_step.setValue(
            self.spin_voltage_step.value() / self.circuitry.effective_resistance,
        )
        self.spin_current_step.blockSignals(False)

    @Slot(object)
    def on_spin_voltage_value_changed(self, value: float) -> None:
        self.spin_current.blockSignals(True)
        self.spin_current.setValue(
            value / self.circuitry.effective_resistance,
        )
        self.spin_current.blockSignals(False)

    @Slot(object)
    def on_spin_current_value_changed(self, value: float) -> None:
        self.spin_voltage.blockSignals(True)
        self.spin_voltage.setValue(
            value * self.circuitry.effective_resistance,
        )
        self.spin_voltage.blockSignals(False)
        self.spin_current_step.setOpts(scaleAtZero=value)

    @Slot(object)
    def on_spin_voltage_step_value_changed(self, value: float) -> None:
        self.spin_current_step.blockSignals(True)
        self.spin_current_step.setValue(
            value / self.circuitry.effective_resistance,
        )
        self.spin_current_step.blockSignals(False)

    @Slot(object)
    def on_spin_current_step_value_changed(self, value: float) -> None:
        self.spin_voltage_step.blockSignals(True)
        self.spin_voltage_step.setValue(
            value * self.circuitry.effective_resistance,
        )
        self.spin_voltage_step.blockSignals(False)

    @property
    def voltage(self) -> float:
        return self.spin_voltage.value()

    @voltage.setter
    def voltage(self, value: float) -> None:
        self.spin_voltage.setValue(value)

    @property
    def voltage_text(self) -> str:
        return self.spin_voltage.text()

    @property
    def current(self) -> float:
        return self.voltage / self.circuitry.effective_resistance

    @current.setter
    def current(self, value: float) -> None:
        self.spin_voltage.setValue(value * self.circuitry.effective_resistance)

    @property
    def current_text(self) -> str:
        return self.spin_current.text()

    @property
    def output(self) -> dict[PhysicalChannel, float]:
        if self.isChecked() and (channel := self.circuitry.channel) is not None:
            return {channel: self.voltage}
        return {}

    @property
    def zero_source_durations(self) -> dict[PhysicalChannel, float]:
        if (
            self.isChecked()
            and self.check_zero_before_pulse.isChecked()
            and (channel := self.circuitry.channel) is not None
        ):
            return {channel: self.spin_zero_before_pulse.value()}
        return {}

    @property
    def can_make_step(self) -> bool:
        if not self.check_make_step.isChecked():
            return False
        next_value: float = self.voltage + self.spin_voltage_step.value()
        return self.spin_voltage.valueInRange(next_value)

    @can_make_step.setter
    def can_make_step(self, value: bool) -> None:
        self.check_make_step.setChecked(value)

    def make_step(self) -> bool:
        if self.can_make_step:
            self.voltage = self.voltage + self.spin_voltage_step.value()
            return True
        return False
