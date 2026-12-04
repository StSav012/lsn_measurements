import base64
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtCore import QEventLoop, QProcess, QSettings, QTimer, Qt
from qtpy.QtWidgets import QApplication

from launcher.configuration import (
    merge_sample_configuration,
    read_ini_file,
    save_sample_configuration,
    visible_configuration,
)
from launcher.main_qt import LauncherWindow, ScriptEditorDialog, ScriptPathDelegate, ScriptPathEditor
from launcher.models_qt import ScriptListModel


class SampleConfigurationTest(unittest.TestCase):
    def test_sample_file_overrides_sample_and_shared_values(self) -> None:
        base: dict[str, dict[str, str]] = {
            "circuitry": {"voltage gain": "100", "ballast resistance [Ohm]": "shared"},
            "circuitry/Alpha": {"ballast resistance [Ohm]": "base sample", "resistance in series [Ohm]": "0"},
            "circuitry/Beta": {"ballast resistance [Ohm]": "other sample"},
        }
        sample: dict[str, dict[str, str]] = {
            "circuitry": {"ballast resistance [Ohm]": "sample file", "sample name": "Alpha"},
            "current": {"bias current [nA]": "65"},
        }

        merged = merge_sample_configuration(base, sample, "Alpha")
        visible = visible_configuration(merged)

        self.assertEqual(visible["circuitry"]["voltage gain"], "100")
        self.assertEqual(visible["circuitry"]["ballast resistance [Ohm]"], "sample file")
        self.assertEqual(visible["circuitry"]["resistance in series [Ohm]"], "0")
        self.assertEqual(visible["current"]["bias current [nA]"], "65")
        self.assertNotIn("sample name", visible["circuitry"])
        self.assertNotIn("circuitry/Beta", merged)


class SampleConfigurationPersistenceTest(unittest.TestCase):
    def test_saves_values_and_sample_name_without_discarding_comments_or_other_settings(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root: Path = Path(temporary_directory)
            config_path: Path = root / "config.ini"
            sample_directory: Path = root / "config.d"
            sample_directory.mkdir()
            sample_path: Path = sample_directory / "Alpha.ini"
            original_config: str = (
                "; shared header\n"
                "[circuitry]\n"
                "voltage gain = 100\n"
                "sample name = Old ; keep this note\n"
                "; keep sample choices\n"
                "[other]\n"
                "setting = unchanged\n"
            )
            original_sample: str = (
                "; sample header\n[circuitry]\n; preserve this comment\nvoltage gain = 100 ; preserve this suffix\n"
            )
            config_path.write_text(original_config, encoding="utf-8")
            sample_path.write_text(original_sample, encoding="utf-8")

            save_sample_configuration(
                config_path,
                sample_directory,
                "Alpha",
                {"circuitry": {"voltage gain": "200"}, "current": {"bias current [nA]": "65"}},
            )

            self.assertEqual(
                config_path.read_text(encoding="utf-8"),
                original_config.replace("sample name = Old", "sample name = Alpha"),
            )
            saved_sample: str = sample_path.read_text(encoding="utf-8")
            self.assertIn("; sample header", saved_sample)
            self.assertIn("; preserve this comment", saved_sample)
            self.assertIn("voltage gain = 200 ; preserve this suffix", saved_sample)
            self.assertIn("[current]\nbias current [nA] = 65", saved_sample)
            self.assertEqual(read_ini_file(sample_path)["circuitry"]["voltage gain"], "200")
            self.assertEqual(read_ini_file(config_path)["other"]["setting"], "unchanged")

    def test_existing_history_is_moved_after_its_value(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root: Path = Path(temporary_directory)
            sample_directory: Path = root / "config.d"
            sample_directory.mkdir()
            sample_path: Path = sample_directory / "Alpha.ini"
            sample_path.write_text('[circuitry]\n_voltage gain = ["100"]\nvoltage gain = 100\n', encoding="utf-8")

            save_sample_configuration(
                root / "config.ini",
                sample_directory,
                "Alpha",
                {"circuitry": {"voltage gain": "200"}},
                {json.dumps(["Alpha", "circuitry", "voltage gain"]): ["100"]},
            )

            lines: list[str] = sample_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[1], "voltage gain = 200")
            self.assertEqual(lines[2], '_voltage gain = ["100"]')


class ScriptListModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.application = QApplication.instance() or QApplication([])

    def test_editing_last_row_adds_placeholder_and_accept_purges_incomplete_rows(self) -> None:
        model: ScriptListModel = ScriptListModel([("First", "python first.py")])
        model.begin_edit()
        model.setData(model.index(1, 0), "Incomplete", Qt.ItemDataRole.EditRole)
        self.assertEqual(model.rowCount(), 3)

        model.commit_edit()

        self.assertEqual(model.script_entries(), [("First", "python first.py")])
        self.assertEqual(model.rowCount(), 2)

    def test_cancel_restores_the_original_collection(self) -> None:
        model: ScriptListModel = ScriptListModel([("First", "python first.py")])
        model.begin_edit()
        model.setData(model.index(0, 0), "Changed", Qt.ItemDataRole.EditRole)

        model.cancel_edit()

        self.assertEqual(model.script_entries(), [("First", "python first.py")])

    def test_scripts_can_be_reordered(self) -> None:
        model: ScriptListModel = ScriptListModel([("First", "one"), ("Second", "two")])

        self.assertTrue(model.move_script(1, 0))
        self.assertEqual(model.script_entries(), [("Second", "two"), ("First", "one")])

    def test_module_directory_without_main_has_warning_decoration_and_tooltip(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            model: ScriptListModel = ScriptListModel([("Invalid module", temporary_directory)])
            path_index = model.index(0, 1)

            self.assertEqual(
                model.data(path_index, Qt.ItemDataRole.ToolTipRole),
                "Directory does not contain __main__.py",
            )
            self.assertIsNotNone(model.data(path_index, Qt.ItemDataRole.DecorationRole))
            self.assertIsNone(model.data(model.index(1, 1), Qt.ItemDataRole.DecorationRole))


class LauncherSettingsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.application = QApplication.instance() or QApplication([])

    def test_window_size_is_loaded_and_saved(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            settings_path: Path = Path(temporary_directory) / "launcher.ini"
            settings: QSettings = QSettings(str(settings_path), QSettings.Format.IniFormat)
            settings.setValue("window/width", 1010)
            settings.setValue("window/height", 710)
            window: LauncherWindow = LauncherWindow(settings_path)
            self.assertEqual((window.width(), window.height()), (1010, 710))

            window.resize(1110, 810)
            window.close()
            settings.sync()

            self.assertEqual(settings.value("window/width"), 1110)
            self.assertEqual(settings.value("window/height"), 810)

    def test_dialog_size_and_header_proportions_are_loaded_and_saved(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            settings_path: Path = Path(temporary_directory) / "launcher.ini"
            settings: QSettings = QSettings(str(settings_path), QSettings.Format.IniFormat)
            settings.setValue("dialog/width", 640)
            settings.setValue("dialog/height", 320)
            settings.setValue("dialog/columnProportions", json.dumps([0.25, 0.75]))
            model: ScriptListModel = ScriptListModel([("Example", "command")])
            dialog: ScriptEditorDialog = ScriptEditorDialog(model, settings)
            dialog.show()
            self.application.processEvents()

            self.assertEqual((dialog.width(), dialog.height()), (640, 320))
            restored_widths: list[int] = [dialog.table.columnWidth(column) for column in range(2)]
            self.assertAlmostEqual(restored_widths[0] / sum(restored_widths), 0.25, delta=0.05)

            dialog.resize(700, 360)
            self.application.processEvents()
            dialog.table.setColumnWidth(0, 120)
            dialog.table.setColumnWidth(1, 480)
            dialog.save_settings()
            settings.sync()

            saved_proportions: list[float] = json.loads(settings.value("dialog/columnProportions"))
            self.assertEqual((settings.value("dialog/width"), settings.value("dialog/height")), (700, 360))
            self.assertAlmostEqual(saved_proportions[0], 0.2)
            dialog.reject()

    def test_script_path_delegate_restores_last_location_and_uses_selected_path(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root: Path = Path(temporary_directory)
            settings: QSettings = QSettings(str(root / "launcher.ini"), QSettings.Format.IniFormat)
            selected_directory: Path = root / "recent scripts"
            selected_directory.mkdir()
            selected_file: Path = selected_directory / "chosen.py"
            selected_file.write_text("pass", encoding="utf-8")
            delegate: ScriptPathDelegate = ScriptPathDelegate(settings)

            self.assertEqual(delegate.initial_location(""), str(Path(__file__).resolve().parents[1] / "launcher"))
            delegate._remember_location(selected_file)
            restored_delegate: ScriptPathDelegate = ScriptPathDelegate(settings)

            self.assertEqual(restored_delegate.initial_location(""), str(selected_directory))
            self.assertEqual(restored_delegate.initial_location(str(selected_file)), str(selected_file))
            self.assertEqual(
                restored_delegate.initial_location(str(selected_file), select_directory=True), str(selected_directory)
            )

    def test_file_and_directory_pickers_update_path_and_remember_location(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root: Path = Path(temporary_directory)
            settings: QSettings = QSettings(str(root / "launcher.ini"), QSettings.Format.IniFormat)
            selected_directory: Path = root / "selected scripts"
            selected_directory.mkdir()
            selected_file: Path = selected_directory / "chosen.py"
            selected_file.write_text("pass", encoding="utf-8")
            editor: ScriptPathEditor = ScriptPathEditor()
            delegate: ScriptPathDelegate = ScriptPathDelegate(settings)

            with patch("launcher.main.QFileDialog.getOpenFileName", return_value=(str(selected_file), "")):
                delegate._select_file(editor)
            self.assertEqual(editor.path_edit.text(), str(selected_file))
            self.assertEqual(settings.value("lastUsedLocation"), str(selected_directory))

            module_directory: Path = root / "module"
            module_directory.mkdir()
            with patch("launcher.main.QFileDialog.getExistingDirectory", return_value=str(module_directory)):
                delegate._select_directory(editor)
            self.assertEqual(editor.path_edit.text(), str(module_directory))
            self.assertEqual(settings.value("lastUsedLocation"), str(module_directory))

    def test_pickers_fill_blank_script_name_and_preserve_existing_name(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root: Path = Path(temporary_directory)
            settings: QSettings = QSettings(str(root / "launcher.ini"), QSettings.Format.IniFormat)
            selected_file: Path = root / "chosen_script.py"
            selected_file.write_text("pass", encoding="utf-8")
            selected_directory: Path = root / "sample_module"
            selected_directory.mkdir()
            editor: ScriptPathEditor = ScriptPathEditor()
            delegate: ScriptPathDelegate = ScriptPathDelegate(settings)
            model: ScriptListModel = ScriptListModel()

            with patch("launcher.main.QFileDialog.getOpenFileName", return_value=(str(selected_file), "")):
                delegate._select_file(editor, model.index(0, 1))
            self.assertEqual(model.data(model.index(0, 0), Qt.ItemDataRole.DisplayRole), "chosen script")

            with patch("launcher.main.QFileDialog.getExistingDirectory", return_value=str(selected_directory)):
                delegate._select_directory(editor, model.index(1, 1))
            self.assertEqual(model.data(model.index(1, 0), Qt.ItemDataRole.DisplayRole), "sample module")

            model.setData(model.index(2, 0), "Existing name", Qt.ItemDataRole.EditRole)
            with patch("launcher.main.QFileDialog.getExistingDirectory", return_value=str(selected_directory)):
                delegate._select_directory(editor, model.index(2, 1))
            self.assertEqual(model.data(model.index(2, 0), Qt.ItemDataRole.DisplayRole), "Existing name")


class LauncherProcessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.application = QApplication.instance() or QApplication([])

    def _write_script(self, source: str, name: str = "script.py") -> Path:
        temporary_directory: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        script_path: Path = Path(temporary_directory.name) / name
        script_path.write_text(source, encoding="utf-8")
        return script_path

    def _window_with_script_path(self, script_path: str) -> LauncherWindow:
        temporary_directory: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        temporary_root: Path = Path(temporary_directory.name)
        window: LauncherWindow = LauncherWindow(temporary_root / "launcher.ini")
        window.config_path = temporary_root / "config.ini"
        window.config_directory = temporary_root / "config.d"
        window.config_directory.mkdir()
        window.config_path.write_text(
            "[circuitry]\nsample name = Test\nvoltage gain = 100\n[current]\nbias current [nA] = 65\n",
            encoding="utf-8",
        )
        window.sample_combo.setEditText("Test")
        window.load_sample("Test", remember=False)
        window.script_model = ScriptListModel(parent=window)
        window.script_combo.setModel(window.script_model)
        window.script_model.setData(window.script_model.index(0, 0), "Test script", Qt.ItemDataRole.EditRole)
        window.script_model.setData(window.script_model.index(0, 1), script_path, Qt.ItemDataRole.EditRole)
        window._update_script_command()
        return window

    def test_editable_values_persist_to_sample_file_with_recent_history(self) -> None:
        window: LauncherWindow = self._window_with_script_path(str(self._write_script("pass")))
        self.addCleanup(window.close)
        key: str = window._value_history_key("Test", "circuitry", "voltage gain")
        value_combo = window.config_value_inputs[("circuitry", "voltage gain")]
        original_config: str = window.config_path.read_text(encoding="utf-8")

        self.assertTrue(value_combo.isEditable())
        self.assertEqual([value_combo.itemText(index) for index in range(value_combo.count())], ["100"])
        self.assertFalse((window.config_directory / "Test.ini").exists())
        self.assertFalse(window.settings.contains("valueHistories"))

        value_combo.setEditText("200")
        value_combo.lineEdit().textEdited.emit("200")
        self.assertEqual(window.value_histories[key], ["100"])
        value_combo.lineEdit().editingFinished.emit()
        self.assertEqual(window.value_histories[key], ["200", "100"])
        self.assertEqual([value_combo.itemText(index) for index in range(value_combo.count())], ["200", "100"])

        value_combo.setEditText("300")
        value_combo.lineEdit().editingFinished.emit()
        value_combo.setEditText("200")
        value_combo.lineEdit().editingFinished.emit()

        self.assertEqual(window.value_histories[key], ["200", "300", "100"])
        self.assertEqual([value_combo.itemText(index) for index in range(value_combo.count())], ["200", "300", "100"])
        self.assertFalse((window.config_directory / "Test.ini").exists())
        self.assertFalse(window.settings.contains("valueHistories"))
        self.assertEqual(window.config_path.read_text(encoding="utf-8"), original_config)

        window.start_script()
        self._run_until_finished(window)

        sample_configuration = read_ini_file(window.config_directory / "Test.ini")
        self.assertNotIn("__launcher_history__", sample_configuration)
        self.assertFalse(window.settings.contains("valueHistories"))
        self.assertEqual(sample_configuration["circuitry"]["voltage gain"], "200")
        self.assertEqual(json.loads(sample_configuration["circuitry"]["_voltage gain"]), ["300", "100"])
        saved_sample: str = (window.config_directory / "Test.ini").read_text(encoding="utf-8")
        self.assertIn('voltage gain = 200\n_voltage gain = ["300", "100"]', saved_sample)
        self.assertNotIn("_voltage gain", visible_configuration(sample_configuration)["circuitry"])
        self.assertEqual(read_ini_file(window.config_path)["circuitry"]["voltage gain"], "100")
        self.assertEqual(read_ini_file(window.config_path)["circuitry"]["sample name"], "Test")

        window.value_histories.clear()
        window.load_sample("Test", remember=False)
        restored_combo = window.config_value_inputs[("circuitry", "voltage gain")]
        self.assertEqual(
            [restored_combo.itemText(index) for index in range(restored_combo.count())], ["200", "300", "100"]
        )

    def test_legacy_value_history_is_migrated_to_sample_options(self) -> None:
        window: LauncherWindow = self._window_with_script_path(str(self._write_script("pass")))
        self.addCleanup(window.close)

        def encode(value: object) -> str:
            return base64.urlsafe_b64encode(json.dumps(value).encode("utf-8")).decode("ascii").rstrip("=")

        sample_path: Path = window.config_directory / "Test.ini"
        sample_path.write_text(
            "[circuitry]\nvoltage gain = 103.6\n[current]\nbias current [nA] = 65\n"
            f"[__launcher_history__]\n{encode(['circuitry', 'voltage gain'])} = {encode(['100'])}\n",
            encoding="utf-8",
        )
        window.load_sample("Test", remember=False)
        history_key: str = window._value_history_key("Test", "circuitry", "voltage gain")
        self.assertEqual(window.value_histories[history_key], ["100"])
        value_combo = window.config_value_inputs[("circuitry", "voltage gain")]
        self.assertEqual([value_combo.itemText(index) for index in range(value_combo.count())], ["103.6", "100"])
        self.assertNotIn(("circuitry", "_voltage gain"), window.config_value_inputs)

        window.start_script()
        self._run_until_finished(window)

        saved_sample: str = sample_path.read_text(encoding="utf-8")
        self.assertNotIn("[__launcher_history__]", saved_sample)
        self.assertIn('voltage gain = 103.6\n_voltage gain = ["100"]', saved_sample)

    def _run_until_finished(self, window: LauncherWindow) -> None:
        event_loop: QEventLoop = QEventLoop()
        window.process.finished.connect(event_loop.quit)
        QTimer.singleShot(5000, event_loop.quit)
        event_loop.exec()
        if window.process.state() != QProcess.ProcessState.NotRunning:
            window.stop_script()
            window.process.waitForFinished(2000)
        self.assertEqual(window.process.state(), QProcess.ProcessState.NotRunning)

    def test_start_captures_both_streams_and_reports_return_code(self) -> None:
        script: str = "import sys\nprint('stdout text')\nprint('stderr text', file=sys.stderr)\n"
        window: LauncherWindow = self._window_with_script_path(str(self._write_script(script)))
        self.addCleanup(window.close)
        stop_state_on_start: list[bool] = []
        window.process.started.connect(lambda: stop_state_on_start.append(window.stop_button.isEnabled()))

        window.start_script()
        self.assertFalse(window.start_button.isEnabled())
        self.assertFalse(window.stop_button.isEnabled())
        self._run_until_finished(window)

        output: str = window.terminal.toPlainText()
        self.assertIn("stdout text", output)
        self.assertIn("stderr text", output)
        self.assertIn("Process finished with return code 0", output)
        self.assertEqual(stop_state_on_start, [True])
        self.assertFalse(window.stop_button.isEnabled())

    def test_sample_and_configuration_controls_are_disabled_while_running(self) -> None:
        script: str = "import time\ntime.sleep(0.5)\n"
        window: LauncherWindow = self._window_with_script_path(str(self._write_script(script)))
        self.addCleanup(window.close)

        window.start_script()

        self.assertFalse(window.start_button.isEnabled())
        self.assertFalse(window.sample_combo.isEnabled())
        self.assertFalse(window.config_scroll.isEnabled())
        self.assertFalse(window.config_value_inputs[("circuitry", "voltage gain")].isEnabled())
        self._run_until_finished(window)
        self.assertTrue(window.sample_combo.isEnabled())
        self.assertTrue(window.config_scroll.isEnabled())
        self.assertTrue(window.config_value_inputs[("circuitry", "voltage gain")].isEnabled())

    def test_clear_output_button_clears_the_terminal(self) -> None:
        window: LauncherWindow = self._window_with_script_path(str(self._write_script("pass")))
        self.addCleanup(window.close)
        window._append_terminal("old output")

        window.clear_output_button.click()

        self.assertEqual(window.terminal.toPlainText(), "")

    def test_loaded_package_list_shows_versions_and_omits_standard_and_private_packages(self) -> None:
        window: LauncherWindow = self
        self.addCleanup(window.close)

        with patch.dict(
            sys.modules,
            {
                "launcher_test_external_package": ModuleType("launcher_test_external_package"),
                "_launcher_test_private_package": ModuleType("_launcher_test_private_package"),
            },
        ):
            package_names: list[str] = window._loaded_package_names()

        self.assertIn("launcher_test_external_package", package_names)
        self.assertNotIn("_launcher_test_private_package", package_names)
        self.assertNotIn("sys", package_names)
        self.assertNotIn("json", package_names)

        with (
            patch.object(window, "_loaded_package_names", return_value=["numpy", "qtpy"]),
            patch("launcher.main.packages_distributions", return_value={"numpy": ["numpy"], "qtpy": ["QtPy"]}),
            patch("launcher.main.package_version", side_effect={"numpy": "2.2.0", "QtPy": "6.8.1"}.get),
        ):
            self.assertEqual(window._loaded_packages_text(), "numpy: 2.2.0\nqtpy: 6.8.1")

    def test_loaded_packages_dialog_text_is_selectable(self) -> None:
        window: LauncherWindow = self._window_with_script_path(str(self._write_script("pass")))
        self.addCleanup(window.close)

        with (
            patch.object(window, "_loaded_packages_text", return_value="numpy: 2.2.0"),
            patch("launcher.main.QMessageBox") as message_box_class,
        ):
            window.show_packages_action.trigger()

        message_box_class.assert_called_once_with(window)
        message_box = message_box_class.return_value
        message_box.setWindowTitle.assert_called_once_with("Loaded Python packages")
        message_box.setText.assert_called_once_with("numpy: 2.2.0")
        message_box.setTextInteractionFlags.assert_called_once_with(
            Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        message_box.exec.assert_called_once()
        self.assertFalse(hasattr(window, "copy_packages_action"))

    def test_about_qt_action_opens_about_dialog(self) -> None:
        window: LauncherWindow = self._window_with_script_path(str(self._write_script("pass")))
        self.addCleanup(window.close)

        with patch("launcher.main.QMessageBox.aboutQt") as about_qt:
            window.about_qt_action.trigger()

        about_qt.assert_called_once_with(window)

    def test_selected_python_file_runs_with_current_interpreter(self) -> None:
        temporary_directory: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        script_path: Path = Path(temporary_directory.name) / "selected script.py"
        script_path.write_text("import sys; print('file output'); print(sys.executable)", encoding="utf-8")
        window: LauncherWindow = self._window_with_script_path(str(script_path))
        self.addCleanup(window.close)

        window.start_script()
        self._run_until_finished(window)

        output: str = window.terminal.toPlainText()
        self.assertIn("file output", output)
        self.assertIn(sys.executable, output)
        self.assertIn("Process finished with return code 0", output)

    def test_selected_directory_runs_as_module_from_its_parent(self) -> None:
        temporary_directory: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        module_directory: Path = Path(temporary_directory.name) / "sample_module"
        module_directory.mkdir()
        (module_directory / "__main__.py").write_text(
            "from pathlib import Path; print('module output'); print(Path.cwd())", encoding="utf-8"
        )
        window: LauncherWindow = self._window_with_script_path(str(module_directory))
        self.addCleanup(window.close)

        window.start_script()
        self._run_until_finished(window)

        output: str = window.terminal.toPlainText()
        self.assertIn("module output", output)
        self.assertIn(str(module_directory.parent), output)
        self.assertIn("Process finished with return code 0", output)

    def test_directory_without_main_shows_warning_and_does_not_start(self) -> None:
        temporary_directory: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        module_directory: Path = Path(temporary_directory.name) / "incomplete_module"
        module_directory.mkdir()
        window: LauncherWindow = self._window_with_script_path(str(module_directory))
        self.addCleanup(window.close)

        self.assertFalse(window.path_warning_label.isHidden())
        self.assertIn("__main__.py", window.path_warning_label.text())
        self.assertFalse(window.start_button.isEnabled())
        window.start_script()

        self.assertEqual(window.process.state(), QProcess.ProcessState.NotRunning)
        self.assertIn("does not contain __main__.py", window.terminal.toPlainText())

    @unittest.skipIf(os.name == "nt", "SIGINT process handling is POSIX-specific")
    def test_stop_sends_interrupt_and_reports_process_exit(self) -> None:
        script: str = "import time\nprint('ready', flush=True)\ntime.sleep(30)\n"
        window: LauncherWindow = self._window_with_script_path(str(self._write_script(script)))
        self.addCleanup(window.close)
        window.process.started.connect(lambda: QTimer.singleShot(100, window.stop_script))

        window.start_script()
        self._run_until_finished(window)

        output: str = window.terminal.toPlainText()
        self.assertIn("ready", output)
        self.assertIn("Interrupt requested", output)
        self.assertRegex(output, r"Process (finished|crashed) with return code -?\d+")


if __name__ == "__main__":
    unittest.main()
