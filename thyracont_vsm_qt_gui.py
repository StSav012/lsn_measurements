import contextlib
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import Protocol, TextIO

import pyqtgraph as pg
from qtpy.QtCore import QSettings, QTimer, Qt
from qtpy.QtGui import QCloseEvent
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from serial.tools import list_ports

from measurement.pressure_read_worker import PressureReadWorker


class PressureGauge(Protocol):
    @property
    def pressure(self) -> float: ...

    def read(self, command: str) -> str: ...

    def close(self) -> None: ...


GaugeFactory = Callable[..., PressureGauge]


def open_log_file(directory: Path, start_time: datetime) -> tuple[TextIO, Path]:
    """Create a new timestamp-named TSV log and write its column header."""
    name = start_time.strftime("%Y-%m-%d_%H-%M-%S")
    suffix = 0
    while True:
        duplicate_suffix = f"_{suffix:03d}" if suffix else ""
        path: Path = directory / f"{name}{duplicate_suffix}.tsv"
        try:
            log_file: TextIO = path.open("x", encoding="utf-8", newline="")
            break
        except FileExistsError:
            suffix += 1

    log_file.write("timestamp\telapsed_seconds\tpressure\n")
    log_file.flush()
    return log_file, path


class ThyracontVSMGUI(QMainWindow):
    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        gauge_factory: GaugeFactory | None = None,
        settings: QSettings | None = None,
    ) -> None:
        super().__init__(parent=parent)
        self.settings: QSettings = (
            settings if settings is not None else QSettings("Thyracont", "VSM Pressure Logger", self)
        )
        self.gauge_factory: GaugeFactory | None = gauge_factory
        self.gauge: PressureGauge | None = None
        self.read_worker: PressureReadWorker | None = None
        self.log_file: TextIO | None = None
        self.log_path: Path | None = None
        self.start_monotonic: float = 0.0
        self.start_time: datetime | None = None
        self.elapsed_times: list[float] = []
        self.pressures: list[float] = []

        self.setWindowTitle(self.tr("Thyracont VSM Pressure Logger"))
        self.resize(1000, 620)

        central_widget: QWidget = QWidget(self)
        main_layout: QHBoxLayout = QHBoxLayout(central_widget)
        controls_layout: QVBoxLayout = QVBoxLayout()
        device_box: QGroupBox = QGroupBox(self.tr("Device"), central_widget)
        device_layout: QFormLayout = QFormLayout(device_box)
        self.device_name_edit: QLineEdit = QLineEdit(device_box)
        self.port_combo: QComboBox = QComboBox(device_box)
        self.port_combo.setEditable(True)
        self.port_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.refresh_ports_button: QPushButton = QPushButton(self.tr("Refresh"), device_box)
        self.search_device_button: QPushButton = QPushButton(self.tr("Find device"), device_box)
        port_layout: QHBoxLayout = QHBoxLayout()
        port_layout.addWidget(self.port_combo, stretch=1)
        port_layout.addWidget(self.refresh_ports_button)
        port_layout.addWidget(self.search_device_button)
        self.baudrate_combo: QComboBox = QComboBox(device_box)
        self.baudrate_combo.setEditable(True)
        self.baudrate_combo.addItems(
            ["9600", "14400", "19200", "28800", "38400", "57600", "115200", "230400", "250000"]
        )
        self.address_combo: QComboBox = QComboBox(device_box)
        self.address_combo.addItems([*(str(address) for address in range(1, 17)), "100"])
        device_layout.addRow(self.tr("Device name"), self.device_name_edit)
        device_layout.addRow(self.tr("Serial port"), port_layout)
        device_layout.addRow(self.tr("Baud rate"), self.baudrate_combo)
        device_layout.addRow(self.tr("Gauge address"), self.address_combo)

        logging_box: QGroupBox = QGroupBox(self.tr("Logging"), central_widget)
        logging_layout: QFormLayout = QFormLayout(logging_box)
        self.logging_checkbox: QCheckBox = QCheckBox(self.tr("Save readings to a TSV file"), logging_box)
        self.log_directory_edit: QLineEdit = QLineEdit(logging_box)
        self.log_directory_edit.setReadOnly(True)
        self.browse_directory_button: QPushButton = QPushButton(self.tr("Choose…"), logging_box)
        directory_layout: QHBoxLayout = QHBoxLayout()
        directory_layout.addWidget(self.log_directory_edit, stretch=1)
        directory_layout.addWidget(self.browse_directory_button)
        self.rate_spin: QDoubleSpinBox = QDoubleSpinBox(central_widget)
        self.rate_spin.setRange(0.1, 10.0)
        self.rate_spin.setDecimals(1)
        self.rate_spin.setSingleStep(0.1)
        self.rate_spin.setSuffix(self.tr(" Hz"))
        logging_layout.addRow(self.logging_checkbox)
        logging_layout.addRow(self.tr("Log directory"), directory_layout)

        self.pressure_label: QLabel = QLabel(self.tr("—"), central_widget)
        self.pressure_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pressure_label.setStyleSheet("font-size: 24pt; font-weight: bold;")
        self.status_label: QLabel = QLabel(self.tr("Not connected"), central_widget)
        self.status_label.setWordWrap(True)
        self.start_button: QPushButton = QPushButton(self.tr("Start"), central_widget)
        self.stop_button: QPushButton = QPushButton(self.tr("Stop"), central_widget)
        self.stop_button.setEnabled(False)
        buttons_layout: QHBoxLayout = QHBoxLayout()
        buttons_layout.addWidget(self.start_button)
        buttons_layout.addWidget(self.stop_button)

        controls_layout.addWidget(device_box)
        controls_layout.addWidget(logging_box)
        controls_layout.addWidget(QLabel(self.tr("Reading rate"), central_widget))
        controls_layout.addWidget(self.rate_spin)
        controls_layout.addWidget(self.pressure_label)
        controls_layout.addLayout(buttons_layout)
        controls_layout.addWidget(self.status_label)
        controls_layout.addStretch(1)
        controls_widget: QWidget = QWidget(central_widget)
        controls_widget.setLayout(controls_layout)

        self.plot: pg.PlotWidget = pg.PlotWidget(central_widget)
        self.plot.setLabel("bottom", self.tr("Elapsed time"), units="s")
        self.plot.setLabel("left", self.tr("Pressure"))
        self.plot.showGrid(x=True, y=True)
        self.plot_curve: pg.PlotDataItem = self.plot.plot(pen=pg.mkPen("b", width=2))
        main_layout.addWidget(controls_widget, stretch=1)
        main_layout.addWidget(self.plot, stretch=3)
        self.setCentralWidget(central_widget)

        self.timer: QTimer = QTimer(self)
        self.timer.timeout.connect(self._take_reading)
        self._restore_settings()
        self._refresh_ports(self._saved_port)
        self._connect_actions()

    def _restore_settings(self) -> None:
        self.device_name_edit.setText(self.settings.value("device/name", "Thyracont VSM", type=str))
        self.rate_spin.setValue(self.settings.value("reading/rateHz", 1.0, type=float))
        self.log_directory_edit.setText(self.settings.value("log/directory", str(Path.home()), type=str))
        self._saved_port = self.settings.value("device/port", "", type=str)
        self._saved_baudrate = self.settings.value("device/baudrate", "9600", type=str)
        self._saved_address = self.settings.value("device/address", "1", type=str)
        self.baudrate_combo.setCurrentText(self._saved_baudrate)
        self.address_combo.setCurrentText(self._saved_address)
        geometry = self.settings.value("window/geometry")
        if geometry:
            self.restoreGeometry(geometry)

    def _connect_actions(self) -> None:
        self.refresh_ports_button.clicked.connect(lambda: self._refresh_ports(self.port_combo.currentText()))
        self.search_device_button.clicked.connect(self.search_device)
        self.browse_directory_button.clicked.connect(self._choose_log_directory)
        self.start_button.clicked.connect(self.start_acquisition)
        self.stop_button.clicked.connect(self.stop_acquisition)
        self.device_name_edit.editingFinished.connect(self.save_settings)
        self.port_combo.currentTextChanged.connect(lambda _value: self.save_settings())
        self.baudrate_combo.currentTextChanged.connect(lambda _value: self.save_settings())
        self.address_combo.currentTextChanged.connect(lambda _value: self.save_settings())
        self.rate_spin.valueChanged.connect(lambda _value: self.save_settings())
        self.log_directory_edit.textChanged.connect(lambda _value: self.save_settings())

    def _refresh_ports(self, selected_port: str = "") -> None:
        ports = list_ports.comports()
        available: dict[str, str] = {port.device: port.description for port in ports}
        self.port_combo.clear()
        for device, description in available.items():
            self.port_combo.addItem(device, device)
            self.port_combo.setItemData(self.port_combo.count() - 1, description, Qt.ItemDataRole.ToolTipRole)
        if selected_port and selected_port not in available:
            self.port_combo.addItem(selected_port, selected_port)
        if selected_port:
            self.port_combo.setCurrentText(selected_port)
        elif self.port_combo.count():
            self.port_combo.setCurrentIndex(0)

    def search_device(self) -> None:
        selected_port: str = self.port_combo.currentText().strip()
        ports: list[str] = [selected_port] if selected_port else []
        ports.extend(port.device for port in list_ports.comports() if port.device not in ports)
        if not ports:
            self.status_label.setText(self.tr("No serial ports are available to search."))
            return
        try:
            address: int = int(self.address_combo.currentText())
        except ValueError:
            self.status_label.setText(self.tr("Enter a valid gauge address before searching."))
            return

        self.search_device_button.setEnabled(False)
        self.status_label.setText(self.tr("Searching for a VSM device…"))
        try:
            from hardware.thyracont_vsm import find_vsm_device

            device = find_vsm_device(ports, address, gauge_factory=self._create_gauge)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            self.status_label.setText(self.tr("Device search failed: {error}").format(error=error))
            return
        finally:
            self.search_device_button.setEnabled(True)

        if device is None:
            self.status_label.setText(self.tr("No VSM responded to the TD command at the supported baud rates."))
            return
        self._refresh_ports(device.port)
        self.device_name_edit.setText(device.device_type)
        self.baudrate_combo.setCurrentText(str(device.baudrate))
        self.save_settings()
        self.status_label.setText(
            self.tr("Found {device_type} on {port} at {baudrate} baud.").format(
                device_type=device.device_type, port=device.port, baudrate=device.baudrate
            )
        )

    def _choose_log_directory(self) -> None:
        directory: str = QFileDialog.getExistingDirectory(
            self,
            self.tr("Select log directory"),
            self.log_directory_edit.text() or str(Path.home()),
        )
        if directory:
            self.log_directory_edit.setText(directory)

    def save_settings(self) -> None:
        self.settings.setValue("window/geometry", self.saveGeometry())
        self.settings.setValue("device/name", self.device_name_edit.text())
        self.settings.setValue("device/port", self.port_combo.currentText().strip())
        self.settings.setValue("device/baudrate", self.baudrate_combo.currentText())
        self.settings.setValue("device/address", self.address_combo.currentText())
        self.settings.setValue("reading/rateHz", self.rate_spin.value())
        self.settings.setValue("log/directory", self.log_directory_edit.text())
        self.settings.sync()

    def _create_gauge(self, port: str, address: int, baudrate: int, timeout: float) -> PressureGauge:
        if self.gauge_factory is not None:
            return self.gauge_factory(port=port, address=address, baudrate=baudrate, timeout=timeout)
        from hardware.thyracont_vsm import ThyracontVSM

        return ThyracontVSM(port=port, address=address, baudrate=baudrate, timeout=timeout)

    def start_acquisition(self) -> None:
        port: str = self.port_combo.currentText().strip()
        if not port:
            self.status_label.setText(self.tr("Select a serial port first."))
            return
        try:
            baudrate: int = int(self.baudrate_combo.currentText())
            address: int = int(self.address_combo.currentText())
            timeout: float = min(0.5, max(0.1, 1.0 / self.rate_spin.value()))
            interval_ms: int = max(100, round(1000 / self.rate_spin.value()))
            self.gauge = self._create_gauge(port, address, baudrate, timeout)
            started_at: datetime = datetime.now().astimezone()
            self.start_time = started_at
            self.start_monotonic = monotonic()
            if self.logging_checkbox.isChecked():
                self.log_file, self.log_path = open_log_file(Path(self.log_directory_edit.text()), started_at)
        except Exception as error:
            self._close_resources()
            self.status_label.setText(self.tr("Could not start: {error}").format(error=error))
            return

        self.elapsed_times.clear()
        self.pressures.clear()
        self.plot_curve.clear()
        self._set_controls_running(True)
        assert self.gauge is not None
        read_worker: PressureReadWorker = PressureReadWorker(self.gauge, interval_ms)
        self.read_worker = read_worker
        read_worker.start()
        self.timer.start(interval_ms)
        self._take_reading()

    def _take_reading(self) -> None:
        if self.read_worker is None or self.start_time is None:
            return
        result = self.read_worker.take_result()
        if result is None:
            return
        pressure, error = result
        if error is not None:
            self.stop_acquisition()
            self.status_label.setText(self.tr("Reading failed: {error}").format(error=error))
            return
        if pressure is None:
            return

        timestamp: datetime = datetime.now().astimezone()
        elapsed: float = max(0.0, monotonic() - self.start_monotonic)
        self.elapsed_times.append(elapsed)
        self.pressures.append(pressure)
        if len(self.pressures) > 10_000:
            del self.pressures[:-10_000]
            del self.elapsed_times[:-10_000]
        self.plot_curve.setData(self.elapsed_times, self.pressures)
        self.pressure_label.setText(f"{pressure:.2e} mbar")
        if self.log_file is not None:
            try:
                self.log_file.write(f"{timestamp.isoformat(timespec='milliseconds')}\t{elapsed:.3f}\t{pressure:.12e}\n")
                self.log_file.flush()
            except OSError as error:
                self._close_log_file()
                self.status_label.setText(self.tr("Logging stopped: {error}").format(error=error))
                return
        self.status_label.setText(self.tr("Reading {count}").format(count=len(self.pressures)))

    def _set_controls_running(self, running: bool) -> None:
        for widget in (
            self.device_name_edit,
            self.port_combo,
            self.refresh_ports_button,
            self.search_device_button,
            self.baudrate_combo,
            self.address_combo,
            self.logging_checkbox,
            self.log_directory_edit,
            self.browse_directory_button,
            self.rate_spin,
        ):
            widget.setEnabled(not running)
        self.start_button.setEnabled(not running)
        self.stop_button.setEnabled(running)

    def _close_log_file(self) -> None:
        if self.log_file is not None:
            self.log_file.close()
            self.log_file = None

    def _close_resources(self) -> None:
        self.timer.stop()
        self._close_log_file()
        if self.read_worker is not None:
            self.read_worker.stop()
            self.read_worker = None
        if self.gauge is not None:
            with contextlib.suppress(Exception):
                self.gauge.close()
            self.gauge = None

    def stop_acquisition(self) -> None:
        if self.gauge is None and self.read_worker is None and self.log_file is None:
            return
        self._close_resources()
        self._set_controls_running(False)
        if self.log_path is not None:
            self.status_label.setText(self.tr("Stopped. Log saved to {path}").format(path=self.log_path))
        else:
            self.status_label.setText(self.tr("Stopped"))

    def closeEvent(self, event: QCloseEvent | None) -> None:
        self.stop_acquisition()
        self.save_settings()
        if event is not None:
            super().closeEvent(event)


def main() -> None:
    app: QApplication = QApplication(sys.argv)
    app.setOrganizationName("Thyracont")
    app.setApplicationName("VSM Pressure Logger")
    window: ThyracontVSMGUI = ThyracontVSMGUI()
    window.show()
    app.exec()


if __name__ == "__main__":
    main()
