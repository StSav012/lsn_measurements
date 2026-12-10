import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from thyracont_vsm_tk_gui import load_preferences, open_log_file, reading_interval_ms, save_preferences


class ThyracontVSMTkGUITest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.directory = Path(self.temporary_directory.name)

    def test_log_file_name_uses_start_time_and_never_overwrites(self) -> None:
        start_time: datetime = datetime(2026, 12, 7, 21, 15, 0, tzinfo=UTC)
        first_log, first_path = open_log_file(self.directory, start_time)
        first_log.close()
        second_log, second_path = open_log_file(self.directory, start_time)
        second_log.close()

        self.assertEqual(first_path.name, "2026-12-07_21-15-00.tsv")
        self.assertEqual(second_path.name, "2026-12-07_21-15-00_001.tsv")
        self.assertEqual(first_path.read_text(encoding="utf-8"), "timestamp\telapsed_seconds\tpressure\n")

    def test_preferences_round_trip(self) -> None:
        settings_path: Path = self.directory / "nested" / "settings.json"
        preferences: dict[str, object] = {
            "geometry": "900x420+10+20",
            "device_name": "Test VSM",
            "port": "/dev/ttyUSB0",
            "baudrate": "19200",
            "address": "2",
            "rate_hz": 10.0,
            "log_directory": str(self.directory),
            "logging_enabled": True,
        }

        save_preferences(settings_path, preferences)

        self.assertEqual(load_preferences(settings_path), preferences)

    def test_missing_or_invalid_preferences_fall_back_to_defaults(self) -> None:
        settings_path: Path = self.directory / "settings.json"
        self.assertEqual(load_preferences(settings_path)["rate_hz"], 1.0)
        settings_path.write_text('{"rate_hz": 100, "logging_enabled": "yes"}', encoding="utf-8")

        preferences: dict[str, object] = load_preferences(settings_path)

        self.assertEqual(preferences["rate_hz"], 1.0)
        self.assertFalse(preferences["logging_enabled"])

    def test_polling_interval_enforces_ten_hertz_ceiling_and_valid_range(self) -> None:
        self.assertEqual(reading_interval_ms(10), 100)
        self.assertEqual(reading_interval_ms(1), 1000)
        self.assertEqual(reading_interval_ms(0.1), 10_000)
        for invalid_rate in (0, 0.09, 10.1, float("nan"), float("inf")):
            with self.subTest(rate=invalid_rate), self.assertRaises(ValueError):
                reading_interval_ms(invalid_rate)


if __name__ == "__main__":
    unittest.main()
