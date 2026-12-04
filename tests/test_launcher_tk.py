import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from launcher.configuration import (
    load_sample_value_histories,
    merge_sample_configuration,
    read_ini_file,
    save_sample_configuration,
    visible_configuration,
)
from launcher.main_tk import (
    LauncherWindow,
    ScriptProcess,
    default_script_name,
    parse_setting_json,
    parse_treeview_bounds,
    resolve_script,
)
from launcher.models_tk import ScriptListModel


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

    def test_saves_values_and_history_without_discarding_comments(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root: Path = Path(temporary_directory)
            config_path: Path = root / "config.ini"
            sample_directory: Path = root / "config.d"
            sample_directory.mkdir()
            sample_path: Path = sample_directory / "Alpha.ini"
            original_config: str = (
                "; shared header\n[circuitry]\nvoltage gain = 100\nsample name = Old ; keep this note\n"
                "[other]\nsetting = unchanged\n"
            )
            sample_path.write_text(
                "; sample header\n[circuitry]\n; preserve this comment\nvoltage gain = 100 ; preserve this suffix\n",
                encoding="utf-8",
            )
            config_path.write_text(original_config, encoding="utf-8")
            history_key: str = json.dumps(["Alpha", "circuitry", "voltage gain"])

            save_sample_configuration(
                config_path,
                sample_directory,
                "Alpha",
                {"circuitry": {"voltage gain": "103.6"}},
                {history_key: ["100", "103.6", ""]},
            )

            saved_sample: str = sample_path.read_text(encoding="utf-8")
            self.assertIn("; sample header", saved_sample)
            self.assertIn("; preserve this comment", saved_sample)
            self.assertIn("voltage gain = 103.6 ; preserve this suffix", saved_sample)
            self.assertIn('_voltage gain = ["100"]', saved_sample)
            self.assertEqual(read_ini_file(sample_path)["circuitry"]["voltage gain"], "103.6")
            self.assertEqual(read_ini_file(config_path)["other"]["setting"], "unchanged")
            self.assertEqual(
                config_path.read_text(encoding="utf-8"),
                original_config.replace("sample name = Old", "sample name = Alpha"),
            )

    def test_stored_history_is_loaded_and_hidden_from_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            sample_directory: Path = Path(temporary_directory) / "config.d"
            sample_directory.mkdir()
            sample_path: Path = sample_directory / "Alpha.ini"
            sample_path.write_text(
                '[circuitry]\nvoltage gain = 103.6\n_voltage gain = ["100", "90"]\n', encoding="utf-8"
            )

            histories = load_sample_value_histories(sample_directory, "Alpha")
            visible = visible_configuration(read_ini_file(sample_path))

            self.assertEqual(histories[json.dumps(["Alpha", "circuitry", "voltage gain"])], ["100", "90"])
            self.assertNotIn("_voltage gain", visible["circuitry"])


class SettingsCompatibilityTest(unittest.TestCase):
    def test_decodes_json_values_saved_by_the_previous_settings_backend(self) -> None:
        scripts: list[dict[str, str]] = [{"name": "existing script", "path": "/scripts/existing.py"}]
        sample_history: list[str] = ["SIS44-1", "SPC-06-IPM 34"]

        self.assertEqual(parse_setting_json(json.dumps(json.dumps(scripts)), []), scripts)
        self.assertEqual(parse_setting_json(json.dumps(json.dumps(sample_history)), []), sample_history)
        self.assertEqual(parse_setting_json("not JSON", []), [])

    def test_value_history_is_unique_and_most_recent_first(self) -> None:
        self.assertEqual(LauncherWindow._unique_history(["103.6", "100", "103.6", "", "  "]), ["103.6", "100"])

    def test_treeview_bounds_accept_tuple_and_string_results(self) -> None:
        self.assertEqual(parse_treeview_bounds((12, 24, 180, 32)), (12, 24, 180, 32))
        self.assertEqual(parse_treeview_bounds("12 24 180 32"), (12, 24, 180, 32))

    def test_sample_and_configuration_controls_follow_running_state(self) -> None:
        window = SimpleNamespace(
            sample_combo=Mock(),
            config_canvas=Mock(),
            config_scrollbar=Mock(),
            config_value_inputs={("section", "parameter"): Mock()},
        )

        LauncherWindow._set_sample_configuration_enabled(window, False)
        LauncherWindow._set_sample_configuration_enabled(window, True)

        for widget in (
            window.sample_combo,
            window.config_canvas,
            window.config_scrollbar,
            *window.config_value_inputs.values(),
        ):
            self.assertEqual([call.kwargs["state"] for call in widget.configure.call_args_list], ["disabled", "normal"])

    def test_clear_output_empties_terminal_and_restores_read_only_state(self) -> None:
        terminal = Mock()
        window = SimpleNamespace(terminal=terminal)

        LauncherWindow.clear_output(window)

        self.assertEqual(
            terminal.configure.call_args_list,
            [unittest.mock.call(state="normal"), unittest.mock.call(state="disabled")],
        )
        terminal.delete.assert_called_once_with("1.0", "end")


class ScriptListModelTest(unittest.TestCase):
    def test_placeholder_is_added_and_incomplete_rows_are_purged_on_commit(self) -> None:
        model: ScriptListModel = ScriptListModel([("First", "/one.py")])
        model.begin_edit()
        model.set_cell(1, 0, "Incomplete")
        self.assertEqual(model.row_count(), 3)
        model.set_cell(2, 1, "/two.py")
        model.set_cell(2, 0, "Second")

        model.commit_edit()

        self.assertEqual(model.script_entries(), [("First", "/one.py"), ("Second", "/two.py")])
        self.assertEqual(model.rows[-1], ["", ""])

    def test_cancel_restores_the_original_collection(self) -> None:
        model: ScriptListModel = ScriptListModel([("First", "/one.py")])
        model.begin_edit()
        model.set_cell(0, 0, "Changed")

        model.cancel_edit()

        self.assertEqual(model.script_entries(), [("First", "/one.py")])

    def test_scripts_can_be_reordered_and_removed(self) -> None:
        model: ScriptListModel = ScriptListModel([("First", "/one.py"), ("Second", "/two.py")])

        self.assertTrue(model.move_script(1, 0))
        model.remove_rows([1])

        self.assertEqual(model.script_entries(), [("Second", "/two.py")])
        self.assertEqual(model.rows[-1], ["", ""])

    def test_path_validation_and_default_names(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root: Path = Path(temporary_directory)
            module: Path = root / "not_a_module"
            module.mkdir()

            self.assertTrue(ScriptListModel.is_invalid_module_path(str(module)))
            (module / "__main__.py").write_text("pass", encoding="utf-8")
            self.assertFalse(ScriptListModel.is_invalid_module_path(str(module)))
            self.assertEqual(default_script_name(root / "chosen_script.py", False), "chosen script")
            self.assertEqual(default_script_name(root / "sample_module", True), "sample module")
            self.assertEqual(default_script_name(root / "with space_name.py", False), "with space_name")


class ScriptExecutionTest(unittest.TestCase):
    def _collect_output(self, process: ScriptProcess, timeout: float = 10.0) -> tuple[str, int]:
        deadline: float = time.monotonic() + timeout
        output: list[str] = []
        while time.monotonic() < deadline:
            text, output_finished = process.read_available()
            output.append(text)
            return_code: int | None = process.return_code
            if return_code is not None and output_finished:
                return "".join(output), return_code
            time.sleep(0.01)
        process.terminate()
        self.fail("The child process did not finish in time.")
        return "", -1

    def test_python_file_runs_with_the_current_interpreter_and_merges_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root: Path = Path(temporary_directory)
            script: Path = root / "selected script.py"
            script.write_text(
                "import sys\nprint('stdout line', flush=True)\n"
                "print('stderr line', file=sys.stderr, flush=True)\nprint(sys.executable, flush=True)\n",
                encoding="utf-8",
            )
            arguments, working_directory = resolve_script(str(script), root)
            process: ScriptProcess = ScriptProcess(arguments, working_directory)
            process.start()

            output, return_code = self._collect_output(process)

            self.assertEqual(return_code, 0)
            self.assertIn("stdout line", output)
            self.assertIn("stderr line", output)
            self.assertIn(sys.executable, output)

    def test_module_directory_runs_from_its_parent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root: Path = Path(temporary_directory)
            module: Path = root / "sample_module"
            module.mkdir()
            (module / "__main__.py").write_text(
                "from pathlib import Path\nprint(Path.cwd(), flush=True)\n", encoding="utf-8"
            )
            arguments, working_directory = resolve_script(str(module), root)
            process: ScriptProcess = ScriptProcess(arguments, working_directory)
            process.start()

            output, return_code = self._collect_output(process)

            self.assertEqual(return_code, 0)
            self.assertIn(str(root), output)

    def test_invalid_module_directory_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory, self.assertRaisesRegex(ValueError, "__main__.py"):
            resolve_script(temporary_directory, Path(temporary_directory))

    @unittest.skipIf(os.name == "nt", "Keyboard interrupt handling is POSIX-specific")
    def test_interrupt_is_sent_and_process_output_is_drained(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root: Path = Path(temporary_directory)
            script: Path = root / "waiting.py"
            script.write_text("import time\nprint('ready', flush=True)\ntime.sleep(30)\n", encoding="utf-8")
            arguments, working_directory = resolve_script(str(script), root)
            process: ScriptProcess = ScriptProcess(arguments, working_directory)
            process.start()
            initial_output: list[str] = []
            deadline: float = time.monotonic() + 5.0
            while time.monotonic() < deadline and "ready" not in "".join(initial_output):
                output, _finished = process.read_available()
                initial_output.append(output)
                time.sleep(0.01)
            self.assertIn("ready", "".join(initial_output))

            process.interrupt()
            output, return_code = self._collect_output(process)

            self.assertNotEqual(return_code, 0)
            self.assertTrue(output or return_code < 0)


if __name__ == "__main__":
    unittest.main()
