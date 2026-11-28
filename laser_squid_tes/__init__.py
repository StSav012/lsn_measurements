import os
import os.path
from collections import deque
from contextlib import nullcontext, suppress
from datetime import datetime
from functools import partial
from importlib.util import find_spec
from itertools import zip_longest
from pathlib import Path
from queue import Empty
from string import Template
from time import sleep
from typing import final

import numpy as np
import pyqtgraph as pg
from nidaqmx.system.physical_channel import PhysicalChannel
from numpy.typing import NDArray
from qtpy.QtCore import QCoreApplication, QSettings, QTimer, Qt, Slot
from qtpy.QtGui import QClipboard, QCloseEvent, QColor, QIcon, QKeySequence
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMenuBar,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QStyle,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from hardware import device_adc
from hardware.rigol import DG1000Z
from utils import return_none

from .grid_form_layout import GridFormLayout
from .noise_measurement import NoiseMeasurement
from .source_box import SourceBox

type F64Array = NDArray[np.float64]
type I64Array = NDArray[np.int64]

__all__ = ["App"]


color: QColor = QColor(Qt.GlobalColor.blue).lighter()


class GUI(QMainWindow):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent=parent)

        self.settings: QSettings = QSettings("SavSoft", "Laser, SQUID, & TES", self)

        self.setWindowTitle(self.tr("Laser, SQUID, & TES"))
        self.setWindowIcon(QIcon("lsn.svg"))

        self.figures: QTabWidget = QTabWidget(self)

        self.figure_dc: pg.PlotWidget = pg.PlotWidget(self)
        self.canvas_dc: pg.PlotItem = self.figure_dc.getPlotItem()
        self.line_dc_without_averaging: pg.PlotDataItem = self.canvas_dc.plot(np.empty(0), pen="gray")
        self.line_averaged_dc: pg.PlotDataItem = self.canvas_dc.plot(np.empty(0), pen=color)

        self.figure_ac: pg.PlotWidget = pg.PlotWidget(self)
        self.canvas_ac: pg.PlotItem = self.figure_ac.getPlotItem()
        self.line_ac_without_averaging: pg.PlotDataItem = self.canvas_ac.plot(np.empty(0), pen="gray")
        self.line_averaged_ac: pg.PlotDataItem = self.canvas_ac.plot(np.empty(0), pen=color)

        self.menu_bar: QMenuBar = QMenuBar(self)
        self.menu_file: QMenu = self.menu_bar.addMenu(self.tr("&File"))
        self.menu_view: QMenu = self.menu_bar.addMenu(self.tr("&View"))
        self.menu_help: QMenu = self.menu_bar.addMenu(self.tr("&Help"))

        self.source_box: QDockWidget = QDockWidget(self)

        self.group_squid_source: SourceBox = SourceBox(self.settings, ("sources", "squid"), self.source_box)
        self.group_tes_source: SourceBox = SourceBox(self.settings, ("sources", "tes"), self.source_box)
        self.group_coil_source: SourceBox = SourceBox(self.settings, ("sources", "coil"), self.source_box)

        self.spin_idle_delay: pg.SpinBox = pg.SpinBox(self.source_box)
        self.spin_source_delay: pg.SpinBox = pg.SpinBox(self.source_box)
        self.check_zero_sources: QCheckBox = QCheckBox(self.tr("Zero sources"), self.source_box)
        self.source_box.setObjectName("source_box")

        self.acquisition_box: QDockWidget = QDockWidget(self)
        self.acquisition_box.setObjectName("acquisition_box")
        self.combo_data_channel: pg.ComboBox = pg.ComboBox(self.acquisition_box)
        self.spin_voltage_gain: pg.SpinBox = pg.SpinBox(self.acquisition_box)
        self.combo_trigger_channel: pg.ComboBox = pg.ComboBox(self.acquisition_box)
        self.spin_trigger_level: pg.SpinBox = pg.SpinBox(self.acquisition_box)
        self.combo_trigger_edge: pg.ComboBox = pg.ComboBox(self.acquisition_box)
        self.spin_sample_rate: pg.SpinBox = pg.SpinBox(self.acquisition_box)
        self.spin_time_span: pg.SpinBox = pg.SpinBox(self.acquisition_box)
        self.spin_averaging: QSpinBox = QSpinBox(self.acquisition_box)

        self.generator_box: QDockWidget = QDockWidget(self)
        self.generator_box.setObjectName("generator_box")
        self.spin_g_pulse_height: pg.SpinBox = pg.SpinBox(self.generator_box)
        self.spin_g_pulse_width: pg.SpinBox = pg.SpinBox(self.generator_box)
        self.spin_g_pulse_period: pg.SpinBox = pg.SpinBox(self.generator_box)

        self.stats_box: QDockWidget = QDockWidget(self)
        self.stats_box.setObjectName("stats_box")
        self.label_stats_averages: QLabel = QLabel(self.stats_box)
        self.label_stats_base_without_averaging: pg.ValueLabel = pg.ValueLabel(self.stats_box, siPrefix=True)
        self.label_stats_noise_without_averaging: pg.ValueLabel = pg.ValueLabel(self.stats_box, siPrefix=True)
        self.label_stats_magnitude_without_averaging: pg.ValueLabel = pg.ValueLabel(self.stats_box, siPrefix=True)
        self.label_stats_area_without_averaging: pg.ValueLabel = pg.ValueLabel(self.stats_box, siPrefix=True)
        self.label_stats_base_averaged: pg.ValueLabel = pg.ValueLabel(self.stats_box, siPrefix=True)
        self.label_stats_noise_averaged: pg.ValueLabel = pg.ValueLabel(self.stats_box, siPrefix=True)
        self.label_stats_magnitude_averaged: pg.ValueLabel = pg.ValueLabel(self.stats_box, siPrefix=True)
        self.label_stats_area_averaged: pg.ValueLabel = pg.ValueLabel(self.stats_box, siPrefix=True)

        self.saving_box: QDockWidget = QDockWidget(self)
        self.saving_box.setObjectName("saving_box")
        self.check_saving: QCheckBox = QCheckBox(self.tr("Auto save as"), self.saving_box)
        self.path_saving: QLineEdit = QLineEdit(self.saving_box)
        self.button_copy_saving_path: QToolButton = QToolButton(self.saving_box)
        self.check_saving_averaging: QCheckBox = QCheckBox(self.tr("Auto save w/o averaging as"), self.saving_box)
        self.path_saving_averaging: QLineEdit = QLineEdit(self.saving_box)
        self.button_copy_saving_averaging_path: QToolButton = QToolButton(self.saving_box)

        self.buttons_box: QDockWidget = QDockWidget(self)
        self.buttons_box.setObjectName("buttons_box")
        self.button_start: QPushButton = QPushButton(self.buttons_box)
        self.button_stop: QPushButton = QPushButton(self.buttons_box)

        self.setup_ui_appearance()
        self.load_settings()
        self.setup_actions()

        self.v: F64Array = np.empty((0, 0))
        self.v_to_average: F64Array = np.empty((0, 0))
        self.measurement_start: datetime | None = None
        self.measurement_finish: datetime | None = None
        self.data_saved: bool = True

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self.data_saved and self.v_to_average.size:
            now: datetime = datetime.now()
            if self.check_saving.isChecked():
                self.save_data(self.saving_path(now), all_lines=False)
            if self.check_saving_averaging.isChecked():
                self.save_averaging_data(self.saving_averaging_path(now))
        self.save_settings()
        if event is not None:
            event.accept()
        return super().closeEvent(event)

    def setup_ui_appearance(self) -> None:
        self.setDockNestingEnabled(True)

        menu: QMenu
        with nullcontext(self.canvas_dc.getViewBox().getMenu(None)) as menu:
            if menu is not None:
                menu.addAction(self.tr("Clea&r"), self.on_canvas_clear_triggered)
                menu.addAction(self.tr("Copy &Data"), self.copy_data)

        with nullcontext(self.canvas_ac.getViewBox().getMenu(None)) as menu:
            if menu is not None:
                menu.addAction(self.tr("Clea&r"), self.on_canvas_clear_triggered)
                menu.addAction(self.tr("Copy &Data"), self.copy_data)

        ch_ai_data: dict[str, PhysicalChannel] = {ch.name: ch for ch in device_adc.ai_physical_chans}
        self.combo_data_channel.setItems(ch_ai_data)
        self.combo_trigger_channel.setItems(ch_ai_data)
        self.combo_trigger_edge.setItems(
            {self.tr("Rising"): "rising", self.tr("Falling"): "falling", self.tr("Any"): "any"},
        )

        opts: dict[str, bool | str | int | float]
        opts = dict(
            siPrefix=False,
            decimals=0,
            dec=True,
            compactHeight=False,
            format="{scaledValue:.{decimals}f}",
        )
        self.spin_voltage_gain.setOpts(**opts)
        self.spin_voltage_gain.setRange(1.0, 1e6)
        opts.update(
            dict(
                suffix=self.tr("V"),
                siPrefix=True,
                decimals=3,
                format="{scaledValue:.{decimals}f}{suffixGap}{siPrefix}{suffix}",
                scaleAtZero=1.0,
            )
        )
        self.spin_trigger_level.setOpts(**opts)
        self.spin_g_pulse_height.setOpts(**opts)
        self.spin_trigger_level.setRange(min(device_adc.ai_voltage_rngs), max(device_adc.ai_voltage_rngs))
        self.spin_g_pulse_height.setRange(0.0, 10.0)
        opts.update(
            dict(
                suffix=self.tr("S/s"),
                format="{scaledValue:.{decimals}f}{suffixGap}{siPrefix}{suffix}",
            )
        )
        self.spin_sample_rate.setOpts(**opts)
        self.spin_sample_rate.setRange(device_adc.ai_min_rate, device_adc.ai_max_multi_chan_rate)
        opts.update(
            dict(
                suffix=self.tr("s"),
                format="{scaledValue:.{decimals}f}{suffixGap}{siPrefix}{suffix}",
                scaleAtZero=1.0,
            )
        )
        self.spin_time_span.setOpts(**opts)
        self.spin_idle_delay.setOpts(**opts)
        self.spin_idle_delay.setMinimum(0.0)
        self.spin_source_delay.setOpts(**opts)
        self.spin_source_delay.setMinimum(0.0)
        opts.update(
            dict(
                decimals=3,
                scaleAtZero=1e-9,
            )
        )
        self.spin_g_pulse_width.setOpts(**opts)
        self.spin_g_pulse_width.setMinimum(20e-9)
        opts.update(
            dict(
                scaleAtZero=1e-3,
            )
        )
        self.spin_g_pulse_period.setOpts(**opts)
        self.spin_g_pulse_period.setRange(1e-3, 32767)

        self.spin_time_span.setMinimum(2.0 / float(self.spin_sample_rate.opts["bounds"][1]))
        self.spin_time_span.setMaximum(np.inf)
        self.spin_time_span.setSingleStep(1.0 / float(self.spin_sample_rate.opts["bounds"][1]))
        self.spin_time_span.setDecimals(max(0, int(np.ceil(np.log10(float(self.spin_sample_rate.opts["bounds"][1]))))))

        self.spin_averaging.setRange(1, 999_999)

        self.label_stats_base_without_averaging.suffix = self.tr("V")
        self.label_stats_noise_without_averaging.suffix = self.tr("V")
        self.label_stats_magnitude_without_averaging.suffix = self.tr("V")
        self.label_stats_area_without_averaging.suffix = self.tr("V×s")
        self.label_stats_base_averaged.suffix = self.tr("V")
        self.label_stats_noise_averaged.suffix = self.tr("V")
        self.label_stats_magnitude_averaged.suffix = self.tr("V")
        self.label_stats_area_averaged.suffix = self.tr("V×s")
        self.label_stats_averages.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.label_stats_base_without_averaging.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.label_stats_noise_without_averaging.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.label_stats_magnitude_without_averaging.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextBrowserInteraction
        )
        self.label_stats_area_without_averaging.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.label_stats_base_averaged.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.label_stats_noise_averaged.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.label_stats_magnitude_averaged.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.label_stats_area_averaged.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)

        self.figure_dc.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.canvas_dc.setLabels(
            left=(self.tr("DC Voltage"), self.tr("V")),
            bottom=(self.tr("Time"), self.tr("s")),
        )
        self.canvas_dc.showGrid(x=True, y=True)

        self.figure_ac.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.canvas_ac.setLabels(
            left=(self.tr("AC Voltage"), self.tr("V")),
            bottom=(self.tr("Time"), self.tr("s")),
        )
        self.canvas_ac.showGrid(x=True, y=True)

        with nullcontext(self.style()) as style:
            self.menu_file.addAction(
                style.standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton) if style is not None else QIcon(),
                self.tr("&Save as…"),
                partial(self.save_data, all_lines=True),
            ).setShortcut(QKeySequence.StandardKey.Save)
            self.menu_file.addAction(
                style.standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton) if style is not None else QIcon(),
                self.tr("Save &Last Line as…"),
                partial(self.save_data, all_lines=False),
            ).setShortcut(QKeySequence.StandardKey.SaveAs)
            if find_spec("h5py") is not None:
                self.menu_file.addAction(
                    style.standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton) if style is not None else QIcon(),
                    self.tr("Save &Raw Data for the Last Line as…"),
                    self.save_averaging_data,
                )
            self.menu_file.addSeparator()
            self.menu_file.addAction(
                style.standardIcon(QStyle.StandardPixmap.SP_DialogCloseButton) if style is not None else QIcon(),
                self.tr("&Quit"),
                lambda: return_none(self.close),
            )
            self.menu_view.addAction(self.source_box.toggleViewAction())
            self.menu_view.addAction(self.acquisition_box.toggleViewAction())
            self.menu_view.addAction(self.generator_box.toggleViewAction())
            self.menu_view.addAction(self.saving_box.toggleViewAction())
            self.menu_view.addAction(self.buttons_box.toggleViewAction())
            self.menu_help.addAction(
                style.standardIcon(QStyle.StandardPixmap.SP_TitleBarMenuButton) if style is not None else QIcon(),
                self.tr("About &Qt…"),
                partial(QMessageBox.aboutQt, self),
            )
        self.setMenuBar(self.menu_bar)

        source_layout: QFormLayout = QFormLayout()
        self.group_squid_source.setTitle(self.tr("&SQUID Source"))
        source_layout.addRow(self.group_squid_source)
        self.group_tes_source.setTitle(self.tr("&TES Source"))
        source_layout.addRow(self.group_tes_source)
        self.group_coil_source.setTitle(self.tr("&Coil Source"))
        source_layout.addRow(self.group_coil_source)

        source_layout.addWidget(self.check_zero_sources)
        source_layout.addRow(self.tr("Delay before source set:"), self.spin_idle_delay)
        source_layout.addRow(self.tr("Delay after source set:"), self.spin_source_delay)
        source_box_widget: QWidget = QWidget(self.source_box)
        source_box_widget.setLayout(source_layout)
        self.source_box.setWidget(source_box_widget)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.source_box)
        self.source_box.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)
        self.source_box.setWindowTitle(self.tr("Source"))

        acquisition_layout: QFormLayout = QFormLayout()
        acquisition_layout.addRow(self.tr("Data channel:"), self.combo_data_channel)
        acquisition_layout.addRow(self.tr("Voltage gain:"), self.spin_voltage_gain)
        acquisition_layout.addRow(self.tr("Trigger channel:"), self.combo_trigger_channel)
        acquisition_layout.addRow(self.tr("Trigger level:"), self.spin_trigger_level)
        acquisition_layout.addRow(self.tr("Trigger edge:"), self.combo_trigger_edge)
        acquisition_layout.addRow(self.tr("Sample rate:"), self.spin_sample_rate)
        acquisition_layout.addRow(self.tr("Time span:"), self.spin_time_span)
        acquisition_layout.addRow(self.tr("Averaging:"), self.spin_averaging)
        acquisition_box_widget: QWidget = QWidget(self.acquisition_box)
        acquisition_box_widget.setLayout(acquisition_layout)
        self.acquisition_box.setWidget(acquisition_box_widget)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.acquisition_box)
        self.acquisition_box.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)
        self.acquisition_box.setWindowTitle(self.tr("Acquisition"))

        generator_layout: QFormLayout = QFormLayout()
        generator_layout.addRow(self.tr("Pulse height:"), self.spin_g_pulse_height)
        generator_layout.addRow(self.tr("Pulse width:"), self.spin_g_pulse_width)
        generator_layout.addRow(self.tr("Pulse period:"), self.spin_g_pulse_period)
        generator_box_widget: QWidget = QWidget(self.generator_box)
        generator_box_widget.setLayout(generator_layout)
        self.generator_box.setWidget(generator_box_widget)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.generator_box)
        self.generator_box.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)
        self.generator_box.setWindowTitle(self.tr("Generator"))

        stats_layout: GridFormLayout = GridFormLayout()
        stats_layout.addRow(self.tr("Averages:"), self.label_stats_averages)
        stats_layout.addRow(self.tr("Base:"), self.label_stats_base_averaged, self.label_stats_base_without_averaging)
        stats_layout.addRow(
            self.tr("Noise:"), self.label_stats_noise_averaged, self.label_stats_noise_without_averaging
        )
        stats_layout.addRow(
            self.tr("Magnitude:"), self.label_stats_magnitude_averaged, self.label_stats_magnitude_without_averaging
        )
        stats_layout.addRow(self.tr("Area:"), self.label_stats_area_averaged, self.label_stats_area_without_averaging)
        stats_box_widget: QWidget = QWidget(self.stats_box)
        stats_box_widget.setLayout(stats_layout)
        self.stats_box.setWidget(stats_box_widget)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.stats_box)
        self.stats_box.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)
        self.stats_box.setWindowTitle(self.tr("Statistics"))

        saving_layout: QVBoxLayout = QVBoxLayout()
        saving_layout_row: QHBoxLayout = QHBoxLayout()
        self.path_saving.setToolTip("""Use following placeholders:
$squid_current
$squid_voltage
$tes_current
$tes_voltage
$coil_current
$coil_voltage
$pulse_width
$pulse_height
$pulse_period
$averaging
$sample_rate
$voltage_gain
$now
$today
$time""")
        self.button_copy_saving_path.setText(self.tr("&Copy"))
        saving_layout_row.addWidget(self.check_saving, 0)
        saving_layout_row.addWidget(self.path_saving, 1)
        saving_layout_row.addWidget(self.button_copy_saving_path, 0)
        saving_layout.addLayout(saving_layout_row)

        saving_averaging_layout_row: QHBoxLayout = QHBoxLayout()
        self.path_saving_averaging.setToolTip("""Use following placeholders:
$squid_current
$squid_voltage
$tes_current
$tes_voltage
$coil_current
$coil_voltage
$pulse_width
$pulse_height
$pulse_period
$averaging
$sample_rate
$voltage_gain
$now
$today
$time""")
        self.button_copy_saving_averaging_path.setText(self.tr("&Copy"))
        saving_averaging_layout_row.addWidget(self.check_saving_averaging, 0)
        saving_averaging_layout_row.addWidget(self.path_saving_averaging, 1)
        saving_averaging_layout_row.addWidget(self.button_copy_saving_averaging_path, 0)
        saving_layout.addLayout(saving_averaging_layout_row)

        saving_box_widget: QWidget = QWidget(self.saving_box)
        saving_box_widget.setLayout(saving_layout)
        self.saving_box.setWidget(saving_box_widget)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.saving_box)
        self.saving_box.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)
        self.saving_box.setWindowTitle(self.tr("Saving"))

        if find_spec("h5py") is None:
            self.check_saving_averaging.setChecked(False)
            self.check_saving_averaging.setEnabled(False)
            self.path_saving_averaging.setEnabled(False)
            self.button_copy_saving_averaging_path.setEnabled(False)

        buttons_layout: QHBoxLayout = QHBoxLayout()
        buttons_layout.addWidget(self.button_start)
        buttons_layout.addWidget(self.button_stop)
        buttons_box_widget: QWidget = QWidget(self.buttons_box)
        buttons_box_widget.setLayout(buttons_layout)
        self.buttons_box.setWidget(buttons_box_widget)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.buttons_box)
        self.buttons_box.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)
        self.buttons_box.setWindowTitle(self.tr("Controls"))

        self.button_start.setText(self.tr("Start"))
        self.button_stop.setText(self.tr("Stop"))
        self.button_stop.setDisabled(True)

        self.figures.addTab(self.figure_dc, self.tr("DC"))
        self.figures.addTab(self.figure_ac, self.tr("AC"))
        self.setCentralWidget(self.figures)

    def setup_actions(self) -> None:
        self.button_start.clicked.connect(self.on_button_start_clicked)
        self.button_stop.clicked.connect(self.on_button_stop_clicked)
        self.button_copy_saving_path.clicked.connect(self.on_button_copy_saving_path_clicked)
        self.button_copy_saving_averaging_path.clicked.connect(self.on_button_copy_saving_averaging_path_clicked)

    def load_settings(self) -> None:
        self.restoreGeometry(self.settings.value("windowGeometry", b""))
        self.restoreState(self.settings.value("windowState", b""))

        self.settings.beginGroup("acquisition")
        with suppress(ValueError):
            # `ValueError` might occur when there is no such channel present
            self.combo_data_channel.setText(
                self.settings.value("dataChannel", self.combo_data_channel.currentText(), str),
            )
        self.spin_voltage_gain.setValue(self.settings.value("voltageGain", 1000.0, float))
        with suppress(ValueError):
            # `ValueError` might occur when there is no such channel present
            self.combo_trigger_channel.setText(
                self.settings.value("triggerChannel", self.combo_trigger_channel.currentText(), str),
            )
        self.spin_trigger_level.setValue(self.settings.value("triggerLevel", 0.0, float))
        with suppress(ValueError):
            # `ValueError` might occur when there is no such channel present
            self.combo_trigger_edge.setValue(self.settings.value("triggerEdge", self.combo_trigger_edge.value(), str))
        self.spin_sample_rate.setValue(self.settings.value("sampleRate", 32678.0, float))
        self.spin_time_span.setValue(self.settings.value("timeSpan", 2.0, float))
        self.spin_time_span.setSingleStep(1.0 / self.spin_sample_rate.value())
        self.spin_time_span.setMinimum(2.0 / self.spin_sample_rate.value())
        self.spin_time_span.setDecimals(
            max(0, int(np.ceil(np.log10(self.spin_time_span.value() * self.spin_sample_rate.value()))))
        )
        self.spin_averaging.setValue(self.settings.value("averaging", 1, int))
        self.settings.endGroup()

        self.group_squid_source.load_settings()
        self.group_tes_source.load_settings()
        self.group_coil_source.load_settings()

        self.settings.beginGroup("sources")
        self.check_zero_sources.setChecked(self.settings.value("zeroSources", False, bool))
        self.spin_idle_delay.setValue(self.settings.value("idleDelay", 0.0, float))
        self.spin_source_delay.setValue(self.settings.value("sourceDelay", 0.0, float))
        self.settings.endGroup()

        self.settings.beginGroup("generator")
        self.spin_g_pulse_height.setValue(self.settings.value("pulseHeight", 3.0, float))
        self.spin_g_pulse_width.setValue(self.settings.value("pulseWidth", 1e-6, float))
        self.spin_g_pulse_width.setDecimals(0 if self.spin_g_pulse_width.value() < 1e-6 else 3)
        self.spin_g_pulse_period.setValue(self.settings.value("pulsePeriod", self.spin_time_span.value(), float))
        self.spin_g_pulse_period.setDecimals(0 if self.spin_g_pulse_period.value() < 1.0 else 3)
        self.settings.endGroup()

        self.settings.beginGroup("saving")
        self.path_saving.setText(
            self.settings.value(
                "template",
                os.path.join(
                    self.settings.value("saveDirectory", "", str),
                    "SQUID bias = $squid_current = $squid_voltage, "
                    "TES bias = $tes_current = $tes_voltage, "
                    "coil bias = $coil_current = $coil_voltage, "
                    "pulse = $pulse_width × $pulse_height, "
                    "averaging = $averaging"
                    ".csv",
                ),
                str,
            ),
        )
        self.path_saving_averaging.setText(
            self.settings.value(
                "averagingTemplate",
                os.path.join(
                    self.settings.value("saveDirectory", "", str),
                    "SQUID bias = $squid_current = $squid_voltage, "
                    "TES bias = $tes_current = $tes_voltage, "
                    "coil bias = $coil_current = $coil_voltage, "
                    "pulse = $pulse_width × $pulse_height, "
                    "averaging = $averaging"
                    ".hdf5",
                ),
                str,
            ),
        )
        self.settings.endGroup()

    def save_settings(self) -> None:
        self.settings.setValue("windowGeometry", self.saveGeometry())
        self.settings.setValue("windowState", self.saveState())

        self.settings.beginGroup("acquisition")
        self.settings.setValue("dataChannel", self.combo_data_channel.currentText())
        self.settings.setValue("voltageGain", self.spin_voltage_gain.value())
        self.settings.setValue("triggerChannel", self.combo_trigger_channel.currentText())
        self.settings.setValue("triggerLevel", self.spin_trigger_level.value())
        self.settings.setValue("triggerEdge", self.combo_trigger_edge.value())
        self.settings.setValue("sampleRate", self.spin_sample_rate.value())
        self.settings.setValue("timeSpan", self.spin_time_span.value())
        self.settings.setValue("averaging", self.spin_averaging.value())
        self.settings.endGroup()

        self.settings.beginGroup("sources")
        self.settings.setValue("zeroSources", self.check_zero_sources.isChecked())
        self.settings.setValue("idleDelay", self.spin_idle_delay.value())
        self.settings.setValue("sourceDelay", self.spin_source_delay.value())
        self.settings.endGroup()
        self.group_squid_source.save_settings()
        self.group_tes_source.save_settings()
        self.group_coil_source.save_settings()

        self.settings.beginGroup("generator")
        self.settings.setValue("pulseHeight", self.spin_g_pulse_height.value())
        self.settings.setValue("pulseWidth", self.spin_g_pulse_width.value())
        self.settings.setValue("pulsePeriod", self.spin_g_pulse_period.value())
        self.settings.endGroup()

        self.settings.beginGroup("saving")
        self.settings.setValue("template", self.path_saving.text())
        self.settings.setValue("averagingTemplate", self.path_saving_averaging.text())
        self.settings.endGroup()

        self.settings.sync()

    def copy_data(self, *, all_lines: bool = False) -> None:
        dataset: list[F64Array | None]
        if all_lines:
            dataset = [
                next(
                    (
                        _d[0]
                        for line in self.canvas_dc.listDataItems()
                        if (_d := line.getOriginalDataset()) is not None and line is not self.line_dc_without_averaging
                    ),
                    None,
                )
            ] + [
                _d[1]
                for line in self.canvas_dc.listDataItems()
                if (_d := line.getOriginalDataset())[1] is not None and line is not self.line_dc_without_averaging
            ]
        else:
            dataset = list(
                next(
                    (
                        _d
                        for line in self.canvas_dc.listDataItems()
                        if (_d := line.getOriginalDataset())[0] is not None
                        and _d[1] is not None
                        and line is not self.line_dc_without_averaging
                    ),
                    (None, None),
                )
            )
        if not all(_d is None for _d in dataset):
            lines: deque[str] = deque()
            for values in zip_longest(*dataset, fillvalue=""):
                lines.append("\t".join(map(str, values)))
            if (clipboard := QApplication.clipboard()) is not None:
                clipboard.setText(os.linesep.join(lines), QClipboard.Mode.Clipboard)
        else:
            QMessageBox.warning(
                self,
                self.tr("No Data to Copy"),
                self.tr("Wait for data to come."),
            )

    def save_data(self, fn: str | os.PathLike[str] = "", *, all_lines: bool = False) -> None:
        dataset: list[F64Array | None] = list(self.line_averaged_dc.getOriginalDataset())
        if any(_d is None for _d in dataset):
            QMessageBox.warning(self, self.tr("No Data"), self.tr("No data to save."))
            return
        if not fn:
            self.settings.beginGroup("location")
            fn, _ = QFileDialog.getSaveFileName(
                self,
                self.tr("Save Data"),
                os.path.join(
                    self.settings.value("saveDirectory", "", str),
                    f"SQUID bias = {self.group_squid_source.current_text} = {self.group_squid_source.voltage_text}, "
                    * (not all_lines)
                    + f"TES bias = {self.group_tes_source.current_text} = {self.group_tes_source.voltage_text}, "
                    * (not all_lines)
                    + f"coil bias = {self.group_coil_source.current_text} = {self.group_coil_source.voltage_text}, "
                    * (not all_lines)
                    + f"pulse = {self.spin_g_pulse_width.text()} × {self.spin_g_pulse_height.text()}, "
                    + f"averaging = {self.v_to_average.shape[1]}"
                    + ".csv",
                ),
                (
                    self.tr("CSV File (*.csv)")
                    if find_spec("h5py") is None
                    else self.tr("CSV File (*.csv);;HDF5 File (*.hdf5 *.h5)")
                ),
            )
            self.settings.endGroup()
        elif (
            Path(fn).exists()
            and QMessageBox.question(
                self,
                self.tr("Confirm Overwrite"),
                self.tr("File {} already exists. Overwrite?").format(str(fn)),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            == QMessageBox.StandardButton.No
        ):
            return
        if not fn:
            return
        fn = Path(fn)
        if not fn.parent.exists():
            fn.parent.mkdir(parents=True)

        self.setDisabled(True)

        datasets: dict[str, F64Array] = {}
        if (time_data := dataset[0]) is not None:
            datasets[self.tr("time")] = time_data
        if all_lines:
            for index, line in enumerate(self.canvas_dc.listDataItems(), start=1):
                if line is self.line_dc_without_averaging:
                    continue
                _d = line.getOriginalDataset()
                if _d[0] is None:
                    continue
                for key in [line.name(), f"{self.combo_data_channel.currentText()} [{index}]"]:
                    if key and key not in datasets:
                        datasets[key] = _d[1]
                        break
        else:
            if (voltage_data := dataset[1]) is not None:
                datasets[self.combo_data_channel.currentText()] = voltage_data

        if not any(_d is None for _d in datasets.values()):
            if fn.suffix.casefold() in (".hdf5", ".h5"):
                try:
                    import h5py
                except ImportError:
                    QMessageBox.warning(self, self.tr("Not Supported"), self.tr("The action is unsupported."))
                    return
                else:
                    with h5py.File(fn, "w") as f:
                        for k, v in datasets.items():
                            f.create_dataset(k, data=v).attrs.update(
                                getattr(self.line_averaged_dc, "attrs", self._params())
                            )
            else:
                np.savetxt(
                    fn,
                    np.column_stack(list(datasets.values())),
                    delimiter="\t",
                    header="\t".join(datasets.keys()),
                    comments="",
                )
        else:
            QMessageBox.warning(
                self,
                self.tr("No Data to Save"),
                self.tr("Wait for data to come."),
            )

        self.setEnabled(True)
        self.settings.beginGroup("location")
        self.settings.setValue("saveDirectory", str(fn.parent))
        self.settings.endGroup()

    def save_averaging_data(self, fn: str | os.PathLike[str] = "") -> None:
        try:
            import h5py
        except ImportError:
            QMessageBox.warning(self, self.tr("Not Supported"), self.tr("The action is unsupported."))
            return

        if not self.v_to_average.size:
            QMessageBox.warning(self, self.tr("No Data"), self.tr("No data to save."))
            return

        if not fn:
            self.settings.beginGroup("location")
            fn, _ = QFileDialog.getSaveFileName(
                self,
                self.tr("Save Data"),
                str(Path(self.settings.value("saveDirectory", "", str)) / self.saving_averaging_path(datetime.now())),
                self.tr("HDF5 File (*.hdf5 *.h5)"),
            )
            self.settings.endGroup()
        elif (
            Path(fn).exists()
            and QMessageBox.question(
                self,
                self.tr("Confirm Overwrite"),
                self.tr("File {} already exists. Overwrite?").format(str(fn)),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            == QMessageBox.StandardButton.No
        ):
            return
        if not fn:
            return
        fn = Path(fn)
        if not fn.parent.exists():
            fn.parent.mkdir(parents=True)

        self.setDisabled(True)

        with h5py.File(fn, "w") as f:
            time_data: F64Array | None = self.line_averaged_dc.getOriginalDataset()[0]
            if time_data is None:
                # last resort
                time_data = np.linspace(
                    -self.spin_time_span.value() / 2.0,
                    self.spin_time_span.value() / 2.0,
                    num=self.v_to_average.shape[0],
                    endpoint=False,
                    dtype=np.double,
                )
            if time_data is not None:
                f.create_dataset("time", data=time_data)
            f.create_dataset("voltage", data=self.v_to_average)
            f.attrs.update(getattr(self.line_averaged_dc, "attrs", self._params()))

        self.data_saved = True

        self.setEnabled(True)
        self.settings.beginGroup("location")
        self.settings.setValue("saveDirectory", str(fn.parent))
        self.settings.endGroup()

    @Slot()
    def on_canvas_clear_triggered(self) -> None:
        for line in self.canvas_dc.listDataItems():
            if line is self.line_averaged_dc or line is self.line_dc_without_averaging:
                line.setData([], [])
            else:
                self.canvas_dc.removeItem(line)
        self.canvas_dc.avgCurves.clear()
        for line in self.canvas_ac.listDataItems():
            if line is self.line_averaged_ac or line is self.line_ac_without_averaging:
                line.setData([], [])
            else:
                self.canvas_ac.removeItem(line)
        self.canvas_ac.avgCurves.clear()
        self.v_to_average = np.empty((0, 0))
        self.label_stats_averages.clear()
        self.label_stats_base_without_averaging.clear()
        self.label_stats_noise_without_averaging.clear()
        self.label_stats_magnitude_without_averaging.clear()
        self.label_stats_area_without_averaging.clear()
        self.label_stats_base_averaged.clear()
        self.label_stats_noise_averaged.clear()
        self.label_stats_magnitude_averaged.clear()
        self.label_stats_area_averaged.clear()

    @Slot()
    def on_button_start_clicked(self) -> None:
        self.button_start.setDisabled(True)
        self.combo_data_channel.setDisabled(True)
        self.combo_trigger_channel.setDisabled(True)
        self.spin_sample_rate.setDisabled(True)
        self.spin_voltage_gain.setDisabled(True)
        self.spin_time_span.setDisabled(True)
        self.spin_g_pulse_height.setDisabled(True)
        self.spin_g_pulse_width.setDisabled(True)
        self.group_squid_source.setDisabled(True)
        self.group_tes_source.setDisabled(True)
        self.group_coil_source.setDisabled(True)
        self.check_zero_sources.setDisabled(True)
        self.spin_idle_delay.setDisabled(True)
        self.spin_source_delay.setDisabled(True)
        self.button_stop.setEnabled(True)
        self.line_averaged_dc.setData([], [])
        self.line_dc_without_averaging.setData([], [])
        self.line_averaged_ac.setData([], [])
        self.line_ac_without_averaging.setData([], [])

    @Slot()
    def on_button_stop_clicked(self) -> None:
        self.button_stop.setDisabled(True)
        self.combo_data_channel.setEnabled(True)
        self.combo_trigger_channel.setEnabled(True)
        self.spin_sample_rate.setEnabled(True)
        self.spin_voltage_gain.setEnabled(True)
        self.spin_time_span.setEnabled(True)
        self.spin_g_pulse_height.setEnabled(True)
        self.spin_g_pulse_width.setEnabled(True)
        self.group_squid_source.setEnabled(True)
        self.group_tes_source.setEnabled(True)
        self.group_coil_source.setEnabled(True)
        self.check_zero_sources.setEnabled(True)
        self.spin_idle_delay.setEnabled(True)
        self.spin_source_delay.setEnabled(True)
        self.button_start.setEnabled(True)

    def _str_params(self, now: datetime) -> dict[str, str]:
        return {
            **(
                dict(
                    source_current=self.group_squid_source.current_text,
                    source_voltage=self.group_squid_source.voltage_text,
                    squid_current=self.group_squid_source.current_text,
                    squid_voltage=self.group_squid_source.voltage_text,
                )
                if self.group_squid_source.isChecked()
                else {}
            ),
            **(
                dict(
                    aux_voltage=self.group_tes_source.voltage_text,
                    tes_voltage=self.group_tes_source.voltage_text,
                    tes_current=self.group_tes_source.current_text,
                )
                if self.group_tes_source.isChecked()
                else {}
            ),
            **(
                dict(
                    coil_voltage=self.group_coil_source.voltage_text,
                    coil_current=self.group_coil_source.current_text,
                )
                if self.group_coil_source.isChecked()
                else {}
            ),
            **dict(
                pulse_width=self.spin_g_pulse_width.text(),
                pulse_voltage=self.spin_g_pulse_height.text(),
                pulse_height=self.spin_g_pulse_height.text(),
                pulse_period=self.spin_g_pulse_period.text(),
                averaging=str(self.v_to_average.shape[1]),
                sample_rate=self.spin_sample_rate.text(),
                voltage_gain=self.spin_voltage_gain.text(),
                now=now.isoformat().replace(":", "-"),
                today=now.date().isoformat(),
                time=now.time().isoformat().replace(":", "-"),
            ),
            **(
                dict(
                    measurement_start=self.measurement_start.isoformat().replace(":", "-"),
                )
                if self.measurement_start is not None
                else {}
            ),
            **(
                dict(
                    measurement_end=self.measurement_finish.isoformat().replace(":", "-"),
                    measurement_finish=self.measurement_finish.isoformat().replace(":", "-"),
                )
                if self.measurement_finish is not None
                else {}
            ),
        }

    def _params(self) -> dict[str, int | float | str]:
        return {
            **(
                dict(
                    squid_current=self.group_squid_source.current,
                    squid_voltage=self.group_squid_source.voltage,
                )
                if self.group_squid_source.isChecked()
                else {}
            ),
            **(
                dict(
                    tes_voltage=self.group_tes_source.voltage,
                    tes_current=self.group_tes_source.current,
                )
                if self.group_tes_source.isChecked()
                else {}
            ),
            **(
                dict(
                    coil_voltage=self.group_coil_source.voltage,
                    coil_current=self.group_coil_source.current,
                )
                if self.group_coil_source.isChecked()
                else {}
            ),
            **dict(
                pulse_width=self.spin_g_pulse_width.value(),
                pulse_height=self.spin_g_pulse_height.value(),
                pulse_period=self.spin_g_pulse_period.value(),
                sample_rate=self.spin_sample_rate.value(),
                voltage_gain=self.spin_voltage_gain.value(),
            ),
            **(
                dict(
                    measurement_start=self.measurement_start.isoformat(),
                )
                if self.measurement_start is not None
                else {}
            ),
            **(
                dict(
                    measurement_finish=self.measurement_finish.isoformat(),
                )
                if self.measurement_finish is not None
                else {}
            ),
        }

    def _saving_path(self, template: str, now: datetime) -> Path:
        path_parts: list[str] = list(Path(Template(template).safe_substitute(**self._str_params(now))).parts)
        for i, p in enumerate(path_parts.copy()):
            if "*" in p or "?" in p:
                part_variants: list[Path] = list(Path(*path_parts[:i]).glob(p))
                if not part_variants:
                    path_parts[i] = p.replace("?", "").replace("*", "")
                else:
                    path_parts[i] = part_variants[0].name
        return Path(*path_parts)

    def saving_path(self, now: datetime) -> Path:
        return self._saving_path(self.path_saving.text(), now)

    def saving_averaging_path(self, now: datetime) -> Path:
        return self._saving_path(self.path_saving_averaging.text(), now)

    @Slot()
    def on_button_copy_saving_path_clicked(self) -> None:
        if (clipboard := QApplication.clipboard()) is not None:
            clipboard.setText(str(self.saving_path(datetime.now())), QClipboard.Mode.Clipboard)

    @Slot()
    def on_button_copy_saving_averaging_path_clicked(self) -> None:
        if (clipboard := QApplication.clipboard()) is not None:
            clipboard.setText(str(self.saving_averaging_path(datetime.now())), QClipboard.Mode.Clipboard)


@final
class App(GUI):
    def __init__(self) -> None:
        super().__init__()

        self.g: DG1000Z = DG1000Z(reset=True)

        self.acquisition_timer: QTimer = QTimer(self)
        self.acquisition_timer.timeout.connect(self.on_acquisition_timer_timeout)
        self.acquisition_timer.setInterval(1)

        self.trigger_timer: QTimer = QTimer(self)
        self.trigger_timer.timeout.connect(self.on_trigger_timer_timeout)
        self.trigger_timer.setInterval(round(self.spin_g_pulse_period.value() * 1e3))

        self.measurement: NoiseMeasurement | None = None

        self.spin_g_pulse_height.valueChanged.connect(self.on_spin_g_pulse_height_value_changed)
        self.spin_g_pulse_width.valueChanged.connect(self.on_spin_g_pulse_width_value_changed)
        self.spin_g_pulse_period.valueChanged.connect(self.on_spin_g_pulse_period_value_changed)
        self.spin_time_span.valueChanged.connect(self.on_spin_time_span_value_changed)
        self.spin_sample_rate.valueChanged.connect(self.on_spin_sample_rate_value_changed)

    def closeEvent(self, event: QCloseEvent) -> None:
        self.stop_measurement()
        return super().closeEvent(event)

    @Slot(float)
    @Slot(object)
    def on_spin_g_pulse_width_value_changed(self, value: float) -> None:
        self.g.source1.function.pulse.period = max(2.0 * value, 4.0 / self.spin_sample_rate.value())
        self.g.source1.function.pulse.width = value
        self.spin_g_pulse_width.setDecimals(0 if value < 1e-6 else 3)
        self.v_to_average = np.empty((0, 0))
        self.label_stats_averages.clear()
        if self.measurement is None:
            self._plot()

    @Slot(float)
    @Slot(object)
    def on_spin_g_pulse_period_value_changed(self, value: float) -> None:
        self.trigger_timer.setInterval(round(value * 1e3))
        self.spin_g_pulse_period.setDecimals(0 if value < 1.0 else 3)

    @Slot(float)
    @Slot(object)
    def on_spin_g_pulse_height_value_changed(self, value: float) -> None:
        self.g.source1.voltage.high = value

    @Slot(float)
    @Slot(object)
    def on_spin_time_span_value_changed(self, value: float) -> None:
        self.spin_time_span.setDecimals(max(0, int(np.ceil(np.log10(value * self.spin_sample_rate.value())))))
        self.v_to_average = np.empty((0, 0))
        self.label_stats_averages.clear()
        if self.measurement is None:
            self._plot()

    @Slot(float)
    @Slot(object)
    def on_spin_sample_rate_value_changed(self, value: float) -> None:
        self.spin_time_span.setSingleStep(1.0 / value)
        self.spin_time_span.setMinimum(2.0 / value)
        self.spin_time_span.setDecimals(max(0, int(np.ceil(np.log10(value * self.spin_time_span.value())))))
        self.v_to_average = np.empty((0, 0))
        self.label_stats_averages.clear()

    @Slot()
    def on_button_start_clicked(self) -> None:
        super().on_button_start_clicked()
        self.start_measurement()

    @Slot()
    def on_button_stop_clicked(self) -> None:
        self.stop_measurement()
        if self.v_to_average.size:
            now: datetime = datetime.now()
            if self.check_saving.isChecked():
                self.save_data(self.saving_path(now), all_lines=False)
            if self.check_saving_averaging.isChecked():
                self.save_averaging_data(self.saving_averaging_path(now))
        super().on_button_stop_clicked()

    def start_measurement(self) -> None:
        self.g.output1.state = False
        self.g.output1.load = "infinity"
        self.g.source1.function.shape = "pulse"
        self.g.source1.function.pulse.period = max(
            2.0 * self.spin_g_pulse_width.value(), 4.0 / self.spin_sample_rate.value()
        )
        self.g.source1.function.pulse.width = self.spin_g_pulse_width.value()
        self.g.source1.function.pulse.transition.both = "minimum"
        self.g.source1.burst.state = True
        self.g.source1.burst.n_cycles = 1
        self.g.source1.burst.mode = "triggered"
        self.g.source1.burst.idle = "bottom"
        self.g.source1.burst.trigger.source = "manual"
        self.g.source1.voltage.high = self.spin_g_pulse_height.value()
        self.g.source1.voltage.low = 0.0
        self.g.output1.sync.state = True
        while not self.g.opc:
            QCoreApplication.processEvents()
        sleep(1)  # give this mongol time to comprehend the prior commands
        self.g.output1.polarity = "normal"
        while not self.g.opc:
            QCoreApplication.processEvents()

        channels: list[PhysicalChannel]
        if self.combo_data_channel.currentIndex() > self.combo_trigger_channel.currentIndex():
            channels = [self.combo_trigger_channel.value(), self.combo_data_channel.value()]
        elif self.combo_data_channel.currentIndex() < self.combo_trigger_channel.currentIndex():
            channels = [self.combo_data_channel.value(), self.combo_trigger_channel.value()]
        else:
            channels = [self.combo_data_channel.value()]
        self.v = np.empty((len(channels), 0))
        self.v_to_average = np.empty((0, 0))
        self.label_stats_averages.setNum(0)
        if self.trigger_timer.isActive():
            self.trigger_timer.stop()
        self.acquisition_timer.start()

        sources: dict[PhysicalChannel | str, float] = {
            **self.group_squid_source.output,
            **self.group_tes_source.output,
            **self.group_coil_source.output,
        }
        zero_source_durations: dict[PhysicalChannel | str, float] = {
            **self.group_squid_source.zero_source_durations,
            **self.group_tes_source.zero_source_durations,
            **self.group_coil_source.zero_source_durations,
        }

        self.measurement = NoiseMeasurement(
            *channels,
            sample_rate=self.spin_sample_rate.value(),
            sources=sources,
            delay_before_source_set=self.spin_idle_delay.value(),
            delay_after_source_set=self.spin_source_delay.value(),
            zero_sources=self.check_zero_sources.isChecked(),
            zero_source_durations=zero_source_durations,
        )
        self.measurement.start()

        self.data_saved = False

        while self.measurement is not None and not self.measurement.sources_ready.is_set():
            self.measurement.sources_ready.wait(0.0625)
            QCoreApplication.processEvents()

        self.g.output1.state = True
        self.measurement_start = datetime.now()
        self.measurement_finish = None

    def stop_measurement(self) -> None:
        self.measurement_finish = datetime.now()
        self.trigger_timer.stop()
        self.acquisition_timer.stop()
        self.group_squid_source.can_make_step = False
        self.group_tes_source.can_make_step = False
        self.group_coil_source.can_make_step = False
        self.g.output1.state = False
        while not self.g.opc:
            QCoreApplication.processEvents()
        # self.g.source1.burst.state = False
        if self.measurement is not None:
            self.measurement.stop()
            self.measurement.join()
            self.measurement = None

    @Slot()
    def on_trigger_timer_timeout(self) -> None:
        self.g.trigger1()

    @Slot()
    def on_acquisition_timer_timeout(self) -> None:
        v: F64Array
        sample_rate: float = np.nan
        new_v: deque[F64Array] = deque()
        while self.measurement is not None and not self.measurement.results_queue.empty():
            try:
                sample_rate, v = self.measurement.results_queue.get_nowait()
            except Empty:
                break
            else:
                new_v.append(v)
        if new_v:
            self.v = np.hstack((self.v, *new_v))

        if not np.isnan(sample_rate):
            self.spin_sample_rate.blockSignals(True)
            self.spin_sample_rate.setValue(sample_rate)
            self.spin_sample_rate.blockSignals(False)
            if self._plot():
                now: datetime = datetime.now()
                self.measurement_finish = now
                # noinspection unresolved-references
                self.line_averaged_dc.attrs = self._params()
                if self.check_saving.isChecked():
                    self.save_data(self.saving_path(now), all_lines=False)
                if self.check_saving_averaging.isChecked():
                    self.save_averaging_data(self.saving_averaging_path(now))
                if (
                    self.group_squid_source.make_step()
                    or self.group_tes_source.make_step()
                    or self.group_coil_source.make_step()
                ):
                    if self.measurement is not None:
                        self.measurement.stop()
                        self.measurement.join()
                        self.measurement = None
                    self.acquisition_timer.stop()

                    import random

                    c: QColor = pg.functions.intColor(random.randint(0, 128), hues=32, values=4)
                    self.line_averaged_dc = self.canvas_dc.plot(
                        np.empty(0),
                        pen=c,
                    )
                    self.line_averaged_ac = self.canvas_ac.plot(
                        np.empty(0),
                        pen=c,
                    )
                    self.start_measurement()
                else:
                    self.stop_measurement()
                    super().on_button_stop_clicked()

    def _plot(self) -> bool:
        done: bool = False
        sample_rate: float = self.spin_sample_rate.value()
        voltage_gain: float = self.spin_voltage_gain.value()
        trigger_level: float = self.spin_trigger_level.value()
        data_index: int = int(self.combo_trigger_channel.currentIndex() < self.combo_data_channel.currentIndex())
        trigger_channel_index: int = int(
            self.combo_trigger_channel.currentIndex() > self.combo_data_channel.currentIndex(),
        )
        v: F64Array = self.v
        if not v.size or trigger_channel_index > v.shape[0] or data_index > v.shape[0]:
            return False
        trigger_channel_trend: F64Array = v[trigger_channel_index]
        triggers: I64Array
        match self.combo_trigger_edge.value():
            case "rising":
                triggers = np.argwhere(
                    (trigger_channel_trend[:-1] <= trigger_level) & (trigger_channel_trend[1:] >= trigger_level),
                )
            case "falling":
                triggers = np.argwhere(
                    (trigger_channel_trend[:-1] >= trigger_level) & (trigger_channel_trend[1:] <= trigger_level),
                )
            case "any":
                triggers = np.argwhere(
                    ((trigger_channel_trend[:-1] <= trigger_level) & (trigger_channel_trend[1:] >= trigger_level))
                    | ((trigger_channel_trend[:-1] >= trigger_level) & (trigger_channel_trend[1:] <= trigger_level)),
                )
            case _ as edge:
                raise ValueError(f"Invalid edge value: {edge}")
        time_span: float = self.spin_time_span.value()
        if not triggers.shape[0]:
            if not self.trigger_timer.isActive() and time_span * sample_rate < v.shape[1]:
                self.trigger_timer.start()
            return done
        start: float = -time_span / 2
        stop: float = time_span / 2
        start_point: int = round(start * sample_rate)
        stop_point: int = round(stop * sample_rate)
        t: F64Array = np.linspace(start, stop, num=(stop_point - start_point), dtype=np.float64, endpoint=False)
        __v: F64Array
        trigger_point_index: int = 0
        if trigger_point_index >= triggers.shape[0]:
            return done
        while trigger_point_index < triggers.shape[0]:
            trigger_point: int = int(triggers[trigger_point_index, 0])
            while trigger_point < t.shape[0] // 2 or trigger_point + t.shape[0] // 2 >= trigger_channel_trend.shape[0]:
                trigger_point_index += 1
                if trigger_point_index >= triggers.shape[0]:
                    return done
                trigger_point = int(triggers[trigger_point_index, 0])
            if (
                0 < t.shape[0] <= v.shape[1]
                and trigger_point + start_point >= 0
                and trigger_point + stop_point < v.shape[1]
                and t.shape[0] + trigger_point < v.shape[1] > 0
            ):
                __v = v[data_index, trigger_point + start_point : trigger_point + stop_point] / voltage_gain
                self.v = self.v[:, trigger_point + stop_point :]
                triggers = triggers[trigger_point_index + 1 :]
                trigger_point_index = 0
                self.v_to_average = np.column_stack((self.v_to_average, __v)) if self.v_to_average.shape[0] else __v
                __t = t
                if __t.shape[0] > __v.shape[0]:
                    __t = __t[: __v.shape[0]]
                self.line_dc_without_averaging.setData(__t, __v)
                self.line_ac_without_averaging.setData(__t, __v - np.nanmedian(__v))
                if __v.shape[0] > 6:
                    v_1: F64Array = __v[: __v.shape[0] // 2]
                    v_2: F64Array = __v[__v.shape[0] // 2 :]
                    base: np.float64 = np.nanmean(v_1, dtype=np.float64)
                    noise: np.float64 = np.nanstd(v_1, dtype=np.float64)
                    self.label_stats_base_without_averaging.setValue(base)
                    self.label_stats_noise_without_averaging.setValue(noise)
                    self.label_stats_magnitude_without_averaging.setValue(np.ptp(v_2) - 2.0 * noise)
                    self.label_stats_area_without_averaging.setValue((np.nanmean(v_2) - base) * (t[-1] - t[0]))
                else:
                    self.label_stats_base_without_averaging.clear()
                    self.label_stats_noise_without_averaging.clear()
                    self.label_stats_magnitude_without_averaging.clear()
                    self.label_stats_area_without_averaging.clear()
            else:
                break
        self.label_stats_averages.setNum(self.v_to_average.shape[1] if self.v_to_average.ndim > 1 else 0)
        if self.v_to_average.ndim == 2 and self.v_to_average.shape[1]:
            done = self.v_to_average.shape[1] >= self.spin_averaging.value()
            __v = np.mean(self.v_to_average, axis=-1) if self.v_to_average.shape[1] > 1 else self.v_to_average
            if t.shape[0] and __v.shape[0]:
                if t.shape[0] > __v.shape[0]:
                    t = t[: __v.shape[0]]
                self.line_averaged_dc.setData(t, __v)  # - offsets[self.combo_data_channel.currentText()],
                self.line_averaged_ac.setData(t, __v - np.nanmedian(__v))
                if __v.shape[0] > 6:
                    v_1: F64Array = __v[: __v.shape[0] // 2]
                    v_2: F64Array = __v[__v.shape[0] // 2 :]
                    base: np.float64 = np.nanmean(v_1, dtype=np.float64)
                    noise: np.float64 = np.nanstd(v_1, dtype=np.float64)
                    self.label_stats_base_averaged.setValue(base)
                    self.label_stats_noise_averaged.setValue(noise)
                    self.label_stats_magnitude_averaged.setValue(np.ptp(v_2) - 2.0 * noise)
                    self.label_stats_area_averaged.setValue((np.nanmean(v_2) - base) * (t[-1] - t[0]))
                else:
                    self.label_stats_base_averaged.clear()
                    self.label_stats_noise_averaged.clear()
                    self.label_stats_magnitude_averaged.clear()
                    self.label_stats_area_averaged.clear()

        return done
