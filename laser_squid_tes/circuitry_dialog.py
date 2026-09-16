from collections.abc import Sequence
from contextlib import suppress

import pyqtgraph as pg
from nidaqmx.system.physical_channel import PhysicalChannel
from qtpy.QtCore import QSettings, Signal, Slot
from qtpy.QtGui import QIcon
from qtpy.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QPushButton,
    QWidget,
)

from hardware import DIVIDER, DIVIDER_RESISTANCE, R, device_dac

__all__ = ["CircuitryDialog", "CircuitryDialogCallerButton"]


class CircuitryDialog(QDialog):
    def __init__(self, settings: QSettings, settings_group: str | Sequence[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("Circuitry"))
        self.setWindowIcon(QIcon("lsn.svg"))

        self.settings: QSettings = settings
        self.settings_group: list[str] = (
            list(settings_group) if not isinstance(settings_group, str) else [settings_group]
        )

        self.combo_channel: pg.ComboBox = pg.ComboBox(self)
        self.spin_ballast_resistance: pg.SpinBox = pg.SpinBox(self)
        self.spin_divider_resistance: pg.SpinBox = pg.SpinBox(self)
        self.spin_current_divider: QDoubleSpinBox = QDoubleSpinBox(self)

        self.button_box: QDialogButtonBox = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self
        )
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)

        self.setup_ui_appearance()

    def setup_ui_appearance(self) -> None:
        layout: QFormLayout = QFormLayout()
        layout.addRow(self.tr("Channel:"), self.combo_channel)
        layout.addRow(self.tr("Ballast resistance:"), self.spin_ballast_resistance)
        layout.addRow(self.tr("Divider resistance:"), self.spin_divider_resistance)
        layout.addRow(self.tr("Current divider:"), self.spin_current_divider)
        layout.addRow(self.button_box)
        self.setLayout(layout)

        ch_ao_data: dict[str, PhysicalChannel] = {ch.name: ch for ch in device_dac.ao_physical_chans}
        self.combo_channel.setItems(ch_ao_data)

        opts: dict[str, bool | str | int | float] = dict(
            suffix=self.tr("Ω"),
            siPrefix=True,
            decimals=3,
            dec=True,
            compactHeight=False,
            format="{scaledValue:.{decimals}f}{suffixGap}{siPrefix}{suffix}",
            scaleAtZero=1.0,
        )
        self.spin_ballast_resistance.setOpts(**opts)
        self.spin_divider_resistance.setOpts(**opts)
        self.spin_current_divider.setDecimals(3)

    def load_settings(self) -> None:
        entered_groups: list[str] = []
        while group := self.settings.group():
            entered_groups.append(group)
            self.settings.endGroup()

        for group in self.settings_group:
            self.settings.beginGroup(group)
        self.channel = self.settings.value("channel", self.combo_channel.currentText(), str)
        self.ballast_resistance = self.settings.value("ballastResistance", R, float)
        self.divider_resistance = self.settings.value("dividerResistance", DIVIDER_RESISTANCE, float)
        self.current_divider = self.settings.value("currentDivider", DIVIDER, float)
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
        self.settings.setValue("channel", self.combo_channel.currentText())
        self.settings.setValue("ballastResistance", self.ballast_resistance)
        self.settings.setValue("dividerResistance", self.divider_resistance)
        self.settings.setValue("currentDivider", self.current_divider)
        for _group in self.settings_group:
            self.settings.endGroup()

        for group in reversed(entered_groups):
            self.settings.beginGroup(group)

    def accept(self) -> None:
        self.save_settings()
        super().accept()

    def reject(self) -> None:
        self.load_settings()
        super().reject()

    @property
    def channel(self) -> PhysicalChannel | None:
        return self.combo_channel.value()

    @channel.setter
    def channel(self, value: str | PhysicalChannel) -> None:
        if isinstance(value, PhysicalChannel):
            value = value.name
        with suppress(ValueError):
            # `ValueError` might occur when there is no such channel present
            self.combo_channel.setText(value)

    @property
    def ballast_resistance(self) -> float:
        return self.spin_ballast_resistance.value()

    @ballast_resistance.setter
    def ballast_resistance(self, value: float) -> None:
        self.spin_ballast_resistance.setValue(value)

    @property
    def divider_resistance(self) -> float:
        return self.spin_divider_resistance.value()

    @divider_resistance.setter
    def divider_resistance(self, value: float) -> None:
        self.spin_divider_resistance.setValue(value)

    @property
    def current_divider(self) -> float:
        return self.spin_current_divider.value()

    @current_divider.setter
    def current_divider(self, value: float) -> None:
        self.spin_current_divider.setValue(value)

    @property
    def effective_resistance(self) -> float:
        return self.current_divider * (self.divider_resistance / 2.0 + self.ballast_resistance)


class CircuitryDialogCallerButton(QPushButton):
    changed: Signal = Signal(name="changed")

    def __init__(self, settings: QSettings, settings_group: str | Sequence[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setText(self.tr("Circuitry"))
        self.clicked.connect(self.on_click)
        self.dialog: CircuitryDialog = CircuitryDialog(settings, settings_group, self)
        self.load_settings = self.dialog.load_settings

    @Slot()
    def on_click(self) -> None:
        if self.dialog.exec() == QDialog.DialogCode.Accepted:
            self.changed.emit()

    @property
    def channel(self) -> PhysicalChannel | None:
        return self.dialog.channel

    @channel.setter
    def channel(self, value: str | PhysicalChannel) -> None:
        self.dialog.channel = value

    @property
    def ballast_resistance(self) -> float:
        return self.dialog.ballast_resistance

    @ballast_resistance.setter
    def ballast_resistance(self, value: float) -> None:
        self.dialog.ballast_resistance = value

    @property
    def divider_resistance(self) -> float:
        return self.dialog.divider_resistance

    @divider_resistance.setter
    def divider_resistance(self, value: float) -> None:
        self.dialog.divider_resistance = value

    @property
    def current_divider(self) -> float:
        return self.dialog.current_divider

    @current_divider.setter
    def current_divider(self, value: float) -> None:
        self.dialog.current_divider = value

    @property
    def effective_resistance(self) -> float:
        return self.dialog.effective_resistance
