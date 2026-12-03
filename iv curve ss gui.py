import sys
from collections import deque
from contextlib import nullcontext
from datetime import datetime, timedelta
from multiprocessing import Queue
from typing import final

import numpy as np
import pyqtgraph as pg
from numpy.typing import NDArray
from qtpy.QtCore import QSettings, QTimer, Qt, Slot
from qtpy.QtGui import QCloseEvent, QIcon
from qtpy.QtWidgets import (
    QApplication,
    QDockWidget,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLineEdit,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from hardware import device_adc
from measurement.iv_curve import IVCurveStepScanMeasurement
from utils import silent_alive


class GUI(QMainWindow):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent=parent)

        self.settings: QSettings = QSettings("SavSoft", "IV Curve", self)

        self.setWindowTitle(self.tr("IV Curve"))
        self.setWindowIcon(QIcon("lsn.svg"))

        self.parameters_box: QDockWidget = QDockWidget(self)
        self.parameters_box.setObjectName("parameters_box")

        self.controls_box: QDockWidget = QDockWidget(self)
        self.controls_box.setObjectName("controls_box")

        self.figure: pg.PlotWidget = pg.PlotWidget(self)
        self.plot_line: pg.PlotDataItem = self.figure.getPlotItem().plot(np.empty(0), symbol="o")

        self.plot_title: QLineEdit = QLineEdit(self.parameters_box)
        self.line_name: QLineEdit = QLineEdit(self.parameters_box)
        self.spin_current_min: pg.SpinBox = pg.SpinBox(self.parameters_box)
        self.spin_current_max: pg.SpinBox = pg.SpinBox(self.parameters_box)
        self.spin_points: QSpinBox = QSpinBox(self.parameters_box)
        self.spin_averaging: QSpinBox = QSpinBox(self.parameters_box)
        self.spin_current_divider: pg.SpinBox = pg.SpinBox(self.parameters_box)
        self.spin_ballast_resistance: pg.SpinBox = pg.SpinBox(self.parameters_box)
        self.spin_resistance_in_series: pg.SpinBox = pg.SpinBox(self.parameters_box)
        self.spin_voltage_gain: pg.SpinBox = pg.SpinBox(self.parameters_box)

        self.frame_current_mode: QGroupBox = QGroupBox(self.parameters_box)
        self.radio_linear_mode: QRadioButton = QRadioButton(self.frame_current_mode)
        self.radio_parabolic_mode: QRadioButton = QRadioButton(self.frame_current_mode)

        self.button_start: QPushButton = QPushButton(self)
        self.button_stop: QPushButton = QPushButton(self)

        self.status_bar: QStatusBar = QStatusBar(self)
        self.progress_bar: QProgressBar = QProgressBar(self.status_bar)
        self.setStatusBar(self.status_bar)

        self.setup_ui_appearance()
        self.load_settings()
        self.setup_actions()

    def setup_ui_appearance(self) -> None:
        self.setDockNestingEnabled(True)

        opts: dict[str, bool | str | int]
        opts = {
            "suffix": self.tr("A"),
            "siPrefix": True,
            "decimals": 3,
            "dec": True,
            "compactHeight": False,
            "format": "{scaledValue:.{decimals}f}{suffixGap}{siPrefix}{suffix}",
        }
        self.spin_current_min.setOpts(**opts)
        self.spin_current_max.setOpts(**opts)
        self.spin_points.setRange(2, 8190)
        self.spin_averaging.setRange(1, int(device_adc.ai_max_multi_chan_rate))
        opts = {
            "suffix": self.tr("Ω"),
            "siPrefix": True,
            "decimals": 6,
            "dec": True,
            "compactHeight": False,
            "format": "{scaledValue:.{decimals}f}{suffixGap}{siPrefix}{suffix}",
        }
        self.spin_ballast_resistance.setOpts(**opts)
        self.spin_resistance_in_series.setOpts(**opts)

        opts = {
            "suffix": "",
            "siPrefix": False,
            "decimals": 3,
            "dec": True,
            "compactHeight": False,
            "format": "{value:.{decimals}f}",
        }
        self.spin_current_divider.setOpts(**opts)
        self.spin_voltage_gain.setOpts(**opts)

        self.figure.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.figure.getAxis("bottom").setLabel(text=self.tr("Voltage"), units=self.tr("V"))
        self.figure.getAxis("left").setLabel(text=self.tr("Current"), units=self.tr("A"))
        self.figure.plotItem.ctrl.xGridCheck.setChecked(True)
        self.figure.plotItem.ctrl.yGridCheck.setChecked(True)

        self.parameters_box.setWindowTitle(self.tr("Parameters"))
        parameters_layout: QFormLayout = QFormLayout()
        parameters_layout.addRow(self.tr("Plot title:"), self.plot_title)
        parameters_layout.addRow(self.tr("Line name:"), self.line_name)
        parameters_layout.addRow(self.tr("Minimum current:"), self.spin_current_min)
        parameters_layout.addRow(self.tr("Maximum current:"), self.spin_current_max)
        parameters_layout.addRow(self.tr("Current points:"), self.spin_points)
        parameters_layout.addRow(self.tr("Averaging:"), self.spin_averaging)
        parameters_layout.addRow(self.tr("Current divider:"), self.spin_current_divider)
        parameters_layout.addRow(self.tr("Ballast resistance:"), self.spin_ballast_resistance)
        parameters_layout.addRow(self.tr("Resistance in series:"), self.spin_resistance_in_series)
        parameters_layout.addRow(self.tr("Voltage gain:"), self.spin_voltage_gain)
        parameters_layout.addRow(self.tr("Current mode:"), self.frame_current_mode)
        parameters_box_widget: QWidget = QWidget(self.parameters_box)
        parameters_box_widget.setLayout(parameters_layout)
        self.parameters_box.setWidget(parameters_box_widget)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.parameters_box)

        self.frame_current_mode.setLayout(QVBoxLayout())
        self.frame_current_mode.layout().addWidget(self.radio_linear_mode)
        self.frame_current_mode.layout().addWidget(self.radio_parabolic_mode)
        self.radio_linear_mode.setText(self.tr("Linear"))
        self.radio_parabolic_mode.setText(self.tr("Parabolic"))

        self.controls_box.setWindowTitle(self.tr("Controls"))
        controls_layout: QHBoxLayout = QHBoxLayout()
        controls_layout.addWidget(self.button_start)
        controls_layout.addWidget(self.button_stop)
        controls_box_widget: QWidget = QWidget(self.controls_box)
        controls_box_widget.setLayout(controls_layout)
        self.controls_box.setWidget(controls_box_widget)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.controls_box)

        self.button_start.setText(self.tr("Start"))
        self.button_stop.setText(self.tr("Stop"))
        self.button_stop.setDisabled(True)

        self.status_bar.addPermanentWidget(self.progress_bar)

        self.setCentralWidget(self.figure)

    def setup_actions(self) -> None:
        self.button_start.clicked.connect(self.on_button_start_clicked)
        self.button_stop.clicked.connect(self.on_button_stop_clicked)
        self.plot_title.textChanged.connect(self.on_plot_title_changed)
        self.line_name.textChanged.connect(self.on_line_name_changed)

    def load_settings(self) -> None:
        self.restoreGeometry(self.settings.value("windowGeometry", b""))
        self.restoreState(self.settings.value("windowState", b""))

        self.settings.beginGroup("parameters")
        with nullcontext(self.settings.value("plotTitle", "", str)) as text:
            self.plot_title.setText(text)
            self.figure.setWindowTitle(text)
            self.figure.getPlotItem().setWindowTitle(text)
            self.figure.getPlotItem().setTitle(text)
        with nullcontext(self.settings.value("lineName", "", str)) as text:
            self.line_name.setText(text)
            self.plot_line.opts["name"] = text
            self.plot_line.setProperty("styleWasChanged", True)
        self.spin_current_min.setValue(self.settings.value("minCurrent", 0.0, float))
        self.spin_current_max.setValue(self.settings.value("maxCurrent", 0.0, float))
        self.spin_points.setValue(self.settings.value("currentPoints", 101, int))
        self.spin_averaging.setValue(self.settings.value("averaging", 2048, int))
        self.spin_current_divider.setValue(self.settings.value("currentDivider", 1, float))
        self.spin_ballast_resistance.setValue(self.settings.value("ballastResistance", 2e6, float))
        self.spin_resistance_in_series.setValue(self.settings.value("resistanceInSeries", 0.0, float))
        self.spin_voltage_gain.setValue(self.settings.value("voltageGain", 100, float))
        self.radio_parabolic_mode.setChecked(self.settings.value("currentMode", "parabolic", str) == "parabolic")
        self.radio_linear_mode.setChecked(self.settings.value("currentMode", "linear", str) == "linear")
        self.settings.endGroup()

    def save_settings(self) -> None:
        self.settings.setValue("windowGeometry", self.saveGeometry())
        self.settings.setValue("windowState", self.saveState())

        self.settings.beginGroup("parameters")
        self.settings.setValue("plotTitle", self.plot_title.text())
        self.settings.setValue("lineName", self.line_name.text())
        self.settings.setValue("minCurrent", self.spin_current_min.value())
        self.settings.setValue("maxCurrent", self.spin_current_max.value())
        self.settings.setValue("currentPoints", self.spin_points.value())
        self.settings.setValue("averaging", self.spin_averaging.value())
        self.settings.setValue("currentDivider", self.spin_current_divider.value())
        self.settings.setValue("ballastResistance", self.spin_ballast_resistance.value())
        self.settings.setValue("resistanceInSeries", self.spin_resistance_in_series.value())
        self.settings.setValue("voltageGain", self.spin_voltage_gain.value())
        self.settings.setValue(
            "currentMode",
            "linear" if self.radio_linear_mode.isChecked() else "parabolic",
        )
        self.settings.endGroup()

        self.settings.sync()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.save_settings()
        event.accept()

    @Slot()
    def on_button_start_clicked(self) -> None:
        self.start_measurement()

    def start_measurement(self) -> None:
        self.button_start.setDisabled(True)
        self.parameters_box.setDisabled(True)
        self.button_stop.setEnabled(True)
        self.progress_bar.reset()

    @Slot()
    def on_button_stop_clicked(self) -> None:
        self.stop_measurement()

    def stop_measurement(self) -> None:
        self.button_stop.setDisabled(True)
        self.parameters_box.setEnabled(True)
        self.button_start.setEnabled(True)

    @Slot(str)
    def on_plot_title_changed(self, text: str) -> None:
        self.figure.setWindowTitle(text)
        self.figure.getPlotItem().setWindowTitle(text)
        self.figure.getPlotItem().setTitle(text)

    @Slot(str)
    def on_line_name_changed(self, text: str) -> None:
        self.plot_line.opts["name"] = text
        self.plot_line.setProperty("styleWasChanged", True)


@final
class App(GUI):
    def __init__(self) -> None:
        super().__init__()

        self.timer: QTimer = QTimer(self)
        self.timer.timeout.connect(self.on_timeout)

        self.results_queue: Queue[NDArray[np.double]] = Queue()
        self.measurement: IVCurveStepScanMeasurement | None = None

        self.x_data: NDArray[np.double] = np.empty(0)
        self.y_data: NDArray[np.double] = np.empty(0)

        self.measurement_start_time: datetime = datetime.now()

    def closeEvent(self, event: QCloseEvent) -> None:
        if silent_alive(self.measurement):
            self.stop_measurement()
        super().closeEvent(event)

    def start_measurement(self) -> None:
        super().start_measurement()
        self.plot_line.clear()
        self.x_data = np.empty(0)
        self.y_data = np.empty(0)
        self.timer.start(10)
        self.progress_bar.setRange(0, self.spin_points.value())
        self.measurement = IVCurveStepScanMeasurement(
            self.results_queue,
            min_current=self.spin_current_min.value(),
            max_current=self.spin_current_max.value(),
            points=self.spin_points.value(),
            averaging=self.spin_averaging.value(),
            ballast_resistance=self.spin_ballast_resistance.value(),
            voltage_gain=self.spin_voltage_gain.value(),
            current_divider=self.spin_current_divider.value(),
            resistance_in_series=self.spin_resistance_in_series.value(),
            current_mode="linear" if self.radio_linear_mode.isChecked() else "parabolic",
        )
        self.measurement_start_time = datetime.now()
        self.measurement.start()

    def stop_measurement(self) -> None:
        self.measurement.stop()
        self.measurement.done.wait()
        self.timer.stop()
        self.get_measurement_data()
        self.measurement.join()
        self.status_bar.clearMessage()
        super().stop_measurement()

    @Slot()
    def on_timeout(self) -> None:
        self.get_measurement_data()
        if self.measurement.done.is_set():
            self.stop_measurement()

    def get_measurement_data(self) -> None:
        new_x: deque[NDArray[np.double]] = deque()
        new_y: deque[NDArray[np.double]] = deque()
        averaging: int = self.measurement.averaging if self.measurement is not None else self.spin_averaging.value()
        while self.results_queue.qsize():
            new_data: NDArray[np.double] = self.results_queue.get()
            new_x.append(new_data[1])
            new_y.append(new_data[0])
        if new_x and new_y:
            self.x_data = np.concatenate((self.x_data, *new_x))
            self.y_data = np.concatenate((self.y_data, *new_y))
            if self.x_data.size == self.y_data.size >= averaging:
                plot_x_data: NDArray[np.double] = (
                    (
                        np.concatenate(
                            (
                                self.x_data[:-remainder].reshape((averaging, -1), order="F").mean(axis=0),
                                [self.x_data[-remainder:].mean()],
                            )
                        )
                    )
                    if (remainder := self.x_data.shape[0] % averaging)
                    else (self.x_data.reshape((averaging, -1), order="F").mean(axis=0))
                )
                plot_y_data: NDArray[np.double] = (
                    (
                        np.concatenate(
                            (
                                self.y_data[:-remainder].reshape((averaging, -1), order="F").mean(axis=0),
                                [self.y_data[-remainder:].mean()],
                            )
                        )
                    )
                    if (remainder := self.y_data.shape[0] % averaging)
                    else (self.y_data.reshape((averaging, -1), order="F").mean(axis=0))
                )
                self.plot_line.setData(plot_x_data, plot_y_data)
                points_count: int = plot_x_data.shape[0]
                self.progress_bar.setValue(points_count)
                passed_time: timedelta = datetime.now() - self.measurement_start_time
                remaining_time: timedelta = passed_time * (self.spin_points.value() / points_count - 1)
                self.status_bar.showMessage(f"{passed_time} passed, {remaining_time} remaining")


if __name__ == "__main__":
    from qtpy import QT5

    app: QApplication = QApplication(sys.argv)
    if QT5:
        # noinspection unresolved-references
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseHighDpiPixmaps)
    window: App = App()
    window.show()
    app.exec()
