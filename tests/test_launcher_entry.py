import sys
import unittest
from unittest.mock import patch

import launcher.__main__ as launcher_entry


class LauncherEntryTest(unittest.TestCase):
    def test_tk_flag_forces_tk_backend_and_is_removed_from_arguments(self) -> None:
        with (
            patch.object(sys, "argv", ["launcher", "-tk", "--remaining"]),
            patch("launcher.main_tk.main", return_value=0) as tk_main,
        ):
            self.assertEqual(launcher_entry.main(), 0)

            tk_main.assert_called_once_with()
            self.assertEqual(sys.argv, ["launcher", "--remaining"])

    def test_qt_flag_forces_qt_backend_and_is_removed_from_arguments(self) -> None:
        with (
            patch.object(sys, "argv", ["launcher", "-qt"]),
            patch("launcher.main_qt.main", return_value=0) as qt_main,
        ):
            self.assertEqual(launcher_entry.main(), 0)

            qt_main.assert_called_once_with()
            self.assertEqual(sys.argv, ["launcher"])

    def test_conflicting_backend_flags_are_rejected(self) -> None:
        with (
            patch.object(sys, "argv", ["launcher", "-qt", "-tk"]),
            self.assertRaisesRegex(SystemExit, "Choose only one launcher backend"),
        ):
            launcher_entry.main()

    def test_no_flag_uses_the_default_backend_selection(self) -> None:
        with (
            patch.object(sys, "argv", ["launcher"]),
            patch("launcher.main", return_value=0) as default_main,
        ):
            self.assertEqual(launcher_entry.main(), 0)

        default_main.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
