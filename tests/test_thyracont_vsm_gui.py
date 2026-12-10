import os
import tempfile
import threading
import time
import unittest
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtCore import QSettings
from qtpy.QtWidgets import QApplication

from thyracont_vsm_qt_gui import ThyracontVSMGUI, open_log_file


class ThyracontVSMGUITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app: QApplication = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.settings: QSettings = QSettings(
            str(Path(self.temporary_directory.name) / "settings.ini"), QSettings.Format.IniFormat
        )

    def test_log_file_name_comes_from_start_time_and_avoids_overwrite(self) -> None:
        start_time: datetime = datetime(2026, 12, 7, 21, 15, 0, tzinfo=UTC)
        directory: Path = Path(self.temporary_directory.name)
        first_log, first_path = open_log_file(directory, start_time)
        first_log.close()
        second_log, second_path = open_log_file(directory, start_time)
        second_log.close()

        self.assertEqual(first_path.name, "2026-12-07_21-15-00.tsv")
        self.assertEqual(second_path.name, "2026-12-07_21-15-00_001.tsv")
        self.assertEqual(first_path.read_text(encoding="utf-8"), "timestamp\telapsed_seconds\tpressure\n")

    def test_logging_records_pressure_and_persists_preferences(self) -> None:
        gauge: Mock = Mock()
        gauge.pressure = 1.25
        gauge_factory: Mock = Mock(return_value=gauge)
        directory: str = self.temporary_directory.name
        window: ThyracontVSMGUI = ThyracontVSMGUI(gauge_factory=gauge_factory, settings=self.settings)
        self.addCleanup(window.close)
        window.device_name_edit.setText("Test VSM")
        window.port_combo.setCurrentText("TESTPORT")
        window.baudrate_combo.setCurrentText("19200")
        window.address_combo.setCurrentText("2")
        window.rate_spin.setValue(10.0)
        window.log_directory_edit.setText(directory)
        window.logging_checkbox.setChecked(True)

        window.start_acquisition()

        gauge_factory.assert_called_once_with(port="TESTPORT", address=2, baudrate=19200, timeout=0.1)
        deadline: float = time.monotonic() + 1.0
        while not window.pressures and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.005)
        self.assertTrue(window.pressures)
        self.assertIn("1.25", window.pressure_label.text())
        self.assertIsNotNone(window.log_path)
        assert window.log_path is not None
        window.stop_acquisition()
        lines: list[str] = window.log_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0], "timestamp\telapsed_seconds\tpressure")
        self.assertTrue(lines[1].endswith("\t1.250000000000e+00"))

        window.save_settings()
        restored: ThyracontVSMGUI = ThyracontVSMGUI(settings=self.settings)
        self.addCleanup(restored.close)
        self.assertEqual(restored.device_name_edit.text(), "Test VSM")
        self.assertEqual(restored.port_combo.currentText(), "TESTPORT")
        self.assertEqual(restored.baudrate_combo.currentText(), "19200")
        self.assertEqual(restored.address_combo.currentText(), "2")
        self.assertEqual(restored.rate_spin.value(), 10.0)
        self.assertEqual(restored.log_directory_edit.text(), directory)

    def test_disconnect_stops_polling_and_releases_gauge(self) -> None:
        class DisconnectedGauge:
            closed = False

            @property
            def pressure(self) -> float:
                raise OSError("serial port disappeared")

            def read(self, command: str) -> str:
                raise OSError("serial port disappeared")

            def close(self) -> None:
                self.closed = True

        gauge: DisconnectedGauge = DisconnectedGauge()
        window: ThyracontVSMGUI = ThyracontVSMGUI(gauge_factory=Mock(return_value=gauge), settings=self.settings)
        self.addCleanup(window.close)
        window.port_combo.setCurrentText("TESTPORT")

        window.start_acquisition()
        deadline: float = time.monotonic() + 1.0
        while window.gauge is not None and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.005)

        self.assertIsNone(window.gauge)
        self.assertFalse(window.timer.isActive())
        self.assertTrue(gauge.closed)
        self.assertIn("serial port disappeared", window.status_label.text())

    def test_blocked_serial_read_does_not_block_window(self) -> None:
        class BlockingGauge:
            def __init__(self) -> None:
                self.release_read = threading.Event()

            @property
            def pressure(self) -> float:
                self.release_read.wait(1.0)
                return 1.0

            def close(self) -> None:
                pass

        gauge: BlockingGauge = BlockingGauge()
        window: ThyracontVSMGUI = ThyracontVSMGUI(gauge_factory=Mock(return_value=gauge), settings=self.settings)
        self.addCleanup(window.close)
        window.port_combo.setCurrentText("TESTPORT")

        started_at: float = time.monotonic()
        window.start_acquisition()
        start_duration: float = time.monotonic() - started_at
        window.stop_acquisition()
        gauge.release_read.set()

        self.assertLess(start_duration, 0.5)
        self.assertFalse(window.timer.isActive())

    def test_find_device_sets_identification_port_and_matching_baudrate(self) -> None:
        first_gauge: Mock = Mock()
        first_gauge.read.side_effect = TimeoutError
        found_gauge: Mock = Mock()
        found_gauge.read.return_value = "VSM77D"
        gauge_factory: Mock = Mock(side_effect=[first_gauge, found_gauge])
        window: ThyracontVSMGUI = ThyracontVSMGUI(gauge_factory=gauge_factory, settings=self.settings)
        self.addCleanup(window.close)
        window.port_combo.setCurrentText("TESTPORT")
        window.address_combo.setCurrentText("2")

        with patch(
            "thyracont_vsm_qt_gui.list_ports.comports",
            return_value=[SimpleNamespace(device="TESTPORT", description="Test serial port")],
        ):
            window.search_device()

        self.assertEqual(
            gauge_factory.call_args_list,
            [
                call(port="TESTPORT", address=2, baudrate=9600, timeout=0.1),
                call(port="TESTPORT", address=2, baudrate=14400, timeout=0.1),
            ],
        )
        self.assertEqual(window.device_name_edit.text(), "VSM77D")
        self.assertEqual(window.port_combo.currentText(), "TESTPORT")
        self.assertEqual(window.baudrate_combo.currentText(), "14400")
        first_gauge.close.assert_called_once_with()
        found_gauge.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
