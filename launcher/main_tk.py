from __future__ import annotations

import codecs
import configparser
import json
import os
import queue
import shlex
import signal
import subprocess
import sys
import threading
import tkinter as tk
from collections.abc import Mapping, Sequence
from importlib.metadata import PackageNotFoundError, packages_distributions, version as package_version
from pathlib import Path
from tkinter import filedialog, ttk

from launcher.configuration import (
    Configuration,
    load_sample_configuration,
    load_sample_value_histories,
    read_ini_file,
    save_sample_configuration,
    visible_configuration,
)
from launcher.models_tk import ScriptListModel


def resolve_script(selected_path: str, project_directory: Path) -> tuple[list[str], Path]:
    script_path: Path = Path(selected_path).expanduser()
    if script_path.is_file() and script_path.suffix.casefold() == ".py":
        return [str(script_path.resolve())], project_directory
    if script_path.is_dir():
        script_path = script_path.resolve()
        if not (script_path / "__main__.py").is_file():
            raise ValueError("The selected directory does not contain __main__.py.")
        return ["-m", script_path.name], script_path.parent
    raise ValueError("Select an existing Python file or a module directory.")


def default_script_name(selected_path: Path, select_directory: bool) -> str:
    name: str = selected_path.name if select_directory else selected_path.stem
    return name.replace("_", " ") if "_" in name and " " not in name else name


def parse_setting_json(value: str, default: object) -> object:
    try:
        parsed: object = json.loads(value)
    except json.JSONDecodeError:
        return default
    if isinstance(parsed, str):
        try:
            return json.loads(parsed)
        except json.JSONDecodeError:
            return parsed
    return parsed


def parse_treeview_bounds(bounds: str | tuple[int | str, ...]) -> tuple[int, int, int, int]:
    coordinates: Sequence[int | str] = bounds.split() if isinstance(bounds, str) else bounds
    x, y, width, height = (int(value) for value in coordinates)
    return x, y, width, height


class ScriptProcess:
    def __init__(self, arguments: Sequence[str], working_directory: Path) -> None:
        self.command: list[str] = [sys.executable, *arguments]
        self.working_directory: Path = working_directory
        self.process: subprocess.Popen[bytes] | None = None
        self.output_queue: queue.Queue[bytes | None] = queue.Queue()
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._output_finished: bool = False

    def start(self) -> None:
        creation_flags: int = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        process_options: dict[str, object] = {
            "args": self.command,
            "cwd": self.working_directory,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "bufsize": 0,
            "creationflags": creation_flags,
        }
        if os.name != "nt":
            process_options["start_new_session"] = True
        self.process = subprocess.Popen(**process_options)  # type: ignore[arg-type]
        if self.process.stdout is None:
            raise RuntimeError("The process output stream was not created.")
        threading.Thread(target=self._read_output, args=(self.process.stdout,), daemon=True).start()

    def _read_output(self, stream: object) -> None:
        try:
            while chunk := stream.read(4096):  # type: ignore[attr-defined]
                self.output_queue.put(chunk)
        finally:
            stream.close()  # type: ignore[attr-defined]
            self.output_queue.put(None)

    def read_available(self) -> tuple[str, bool]:
        decoded: list[str] = []
        while True:
            try:
                chunk: bytes | None = self.output_queue.get_nowait()
            except queue.Empty:
                break
            if chunk is None:
                self._output_finished = True
                decoded.append(self._decoder.decode(b"", final=True))
            else:
                decoded.append(self._decoder.decode(chunk))
        return "".join(decoded), self._output_finished

    @property
    def return_code(self) -> int | None:
        return self.process.poll() if self.process is not None else None

    def interrupt(self) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        interrupt_signal: int = signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT
        self.process.send_signal(interrupt_signal)

    def terminate(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.kill()


def _loaded_package_names() -> list[str]:
    package_names: set[str] = set()
    for module_name in sys.modules:
        package_name: str = module_name.partition(".")[0]
        if (
            not package_name
            or package_name == "launcher"
            or package_name.startswith("_")
            or package_name in sys.stdlib_module_names
        ):
            continue
        package_names.add(package_name)
    return sorted(package_names, key=str.casefold)


def _loaded_packages_text() -> str:
    lines: list[str] = []
    distribution_map: Mapping[str, list[str]] = packages_distributions()
    for package_name in _loaded_package_names():
        distributions: list[str] = distribution_map.get(package_name, [])
        package_version_text: str = "version unknown"
        for distribution in distributions or [package_name]:
            try:
                package_version_text = package_version(distribution)
                break
            except PackageNotFoundError:
                continue
        lines.append(f"{package_name}: {package_version_text}")
    return "\n".join(lines) or "No external packages are currently loaded."


class LauncherWindow(tk.Tk):
    def __init__(self, settings_path: Path | None = None) -> None:
        super().__init__()
        self.project_directory: Path = Path(__file__).resolve().parent.parent
        self.config_path: Path = self.project_directory / "config.ini"
        self.config_directory: Path = self.project_directory / "config.d"
        self.settings_path: Path = settings_path or Path(__file__).with_name("config.ini")
        self.settings: configparser.ConfigParser = configparser.ConfigParser(interpolation=None)
        self.settings.optionxform = str
        if self.settings_path.is_file():
            try:
                self.settings.read(self.settings_path, encoding="utf-8")
            except (OSError, configparser.Error):
                self.settings = configparser.ConfigParser(interpolation=None)
                self.settings.optionxform = str

        self.title("Measurement Launcher")
        self.geometry(f"{self._setting_int('window', 'width', 1094)}x{self._setting_int('window', 'height', 825)}")
        self.minsize(650, 540)
        self.protocol("WM_DELETE_WINDOW", self.close_window)

        self.sample_history: list[str] = self._read_sample_history()
        self.value_histories: dict[str, list[str]] = {}
        self.config_value_inputs: dict[tuple[str, str], ttk.Combobox] = {}
        self._config_baselines: dict[tuple[str, str], str] = {}
        self._previous_value_recorded: set[tuple[str, str]] = set()
        self._loaded_sample_name: str = ""
        self.script_model: ScriptListModel = ScriptListModel(self._read_scripts())
        self.process: ScriptProcess | None = None
        self._close_requested: bool = False

        self._setup_widgets()
        self._setup_help_menu()
        self._populate_sample_combo()
        self._update_script_selector()
        self.load_sample(self.sample_combo.get(), remember=False)

    def _find_section(self, section: str) -> str | None:
        return next((name for name in self.settings.sections() if name.casefold() == section.casefold()), None)

    def _setting(self, section: str, option: str, default: str) -> str:
        actual_section: str | None = self._find_section(section)
        if actual_section is None:
            return default
        actual_option: str | None = next(
            (name for name in self.settings[actual_section] if name.casefold() == option.casefold()), None
        )
        return self.settings[actual_section][actual_option] if actual_option is not None else default

    def _setting_int(self, section: str, option: str, default: int) -> int:
        try:
            return max(1, int(self._setting(section, option, str(default))))
        except ValueError:
            return default

    def _setting_json(self, section: str, option: str, default: object) -> object:
        return parse_setting_json(self._setting(section, option, json.dumps(default)), default)

    def _set_setting(self, section: str, option: str, value: str) -> None:
        actual_section: str = self._find_section(section) or section
        if not self.settings.has_section(actual_section):
            self.settings.add_section(actual_section)
        actual_option: str = next(
            (name for name in self.settings[actual_section] if name.casefold() == option.casefold()), option
        )
        self.settings.set(actual_section, actual_option, value)

    def _save_settings(self) -> None:
        self.settings_path.parent.mkdir(parents=True, exist_ok=True)
        with self.settings_path.open("w", encoding="utf-8") as settings_file:
            self.settings.write(settings_file)

    def _setup_widgets(self) -> None:
        main_frame: ttk.Frame = ttk.Frame(self, padding=8)
        main_frame.pack(fill="both", expand=True)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(2, weight=3)
        main_frame.rowconfigure(4, weight=2)

        sample_frame: ttk.Frame = ttk.Frame(main_frame)
        sample_frame.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        sample_frame.columnconfigure(1, weight=1)
        ttk.Label(sample_frame, text="Sample name:").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.sample_combo: ttk.Combobox = ttk.Combobox(sample_frame, state="normal")
        self.sample_combo.grid(row=0, column=1, sticky="ew")
        self.sample_combo.bind("<<ComboboxSelected>>", self._on_sample_change)
        self.sample_combo.bind("<Return>", self._on_sample_change)
        self.sample_combo.bind("<FocusOut>", lambda _event: self.after_idle(self._on_sample_change))

        self.sample_status: ttk.Label = ttk.Label(main_frame, text="", wraplength=900)
        self.sample_status.grid(row=1, column=0, sticky="ew", pady=(0, 4))

        self.config_canvas: tk.Canvas = tk.Canvas(main_frame, highlightthickness=0)
        self.config_scrollbar: ttk.Scrollbar = ttk.Scrollbar(
            main_frame, orient="vertical", command=self.config_canvas.yview
        )
        self.config_canvas.configure(yscrollcommand=self.config_scrollbar.set)
        self.config_canvas.grid(row=2, column=0, sticky="nsew")
        self.config_scrollbar.grid(row=2, column=1, sticky="ns")
        self.config_widget: ttk.Frame = ttk.Frame(self.config_canvas)
        self._config_canvas_window: int = self.config_canvas.create_window(
            (0, 0), window=self.config_widget, anchor="nw"
        )
        self.config_widget.bind("<Configure>", self._update_config_scrollregion)
        self.config_canvas.bind("<Configure>", self._resize_config_content)
        self.config_canvas.bind_all("<MouseWheel>", self._scroll_configuration)

        script_frame: ttk.LabelFrame = ttk.LabelFrame(main_frame, text="Script", padding=8)
        script_frame.grid(row=3, column=0, sticky="ew", pady=(8, 8))
        script_frame.columnconfigure(0, weight=1)
        selector_frame: ttk.Frame = ttk.Frame(script_frame)
        selector_frame.grid(row=0, column=0, columnspan=2, sticky="ew")
        selector_frame.columnconfigure(0, weight=1)
        self.script_combo: ttk.Combobox = ttk.Combobox(selector_frame, state="readonly")
        self.script_combo.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.script_combo.bind("<<ComboboxSelected>>", lambda _event: self._update_script_command())
        self.script_button: ttk.Button = ttk.Button(selector_frame, text="Edit scripts…", command=self.edit_scripts)
        self.script_button.grid(row=0, column=1)

        self.command_variable: tk.StringVar = tk.StringVar()
        self.command_label: ttk.Entry = ttk.Entry(script_frame, textvariable=self.command_variable, state="readonly")
        self.command_label.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        self.path_warning_variable: tk.StringVar = tk.StringVar()
        self.path_warning_label: ttk.Label = ttk.Label(
            script_frame, textvariable=self.path_warning_variable, foreground="#a00000"
        )
        self.path_warning_label.grid(row=2, column=0, sticky="w", pady=(3, 0))

        button_frame: ttk.Frame = ttk.Frame(script_frame)
        button_frame.grid(row=3, column=0, sticky="w", pady=(6, 0))
        self.start_button: ttk.Button = ttk.Button(button_frame, text="Start", command=self.start_script)
        self.start_button.pack(side="left", padx=(0, 6))
        self.stop_button: ttk.Button = ttk.Button(button_frame, text="Stop", command=self.stop_script, state="disabled")
        self.stop_button.pack(side="left")
        self.clear_output_button: ttk.Button = ttk.Button(button_frame, text="Clear output", command=self.clear_output)
        self.clear_output_button.pack(side="left", padx=(6, 0))

        terminal_frame: ttk.Frame = ttk.Frame(main_frame)
        terminal_frame.grid(row=4, column=0, sticky="nsew")
        terminal_frame.columnconfigure(0, weight=1)
        terminal_frame.rowconfigure(0, weight=1)
        self.terminal: tk.Text = tk.Text(
            terminal_frame,
            wrap="word",
            state="disabled",
            background="#171717",
            foreground="#e6e6e6",
            insertbackground="#e6e6e6",
            font=("TkFixedFont", 10),
            height=8,
        )
        terminal_scrollbar: ttk.Scrollbar = ttk.Scrollbar(
            terminal_frame, orient="vertical", command=self.terminal.yview
        )
        self.terminal.configure(yscrollcommand=terminal_scrollbar.set)
        self.terminal.grid(row=0, column=0, sticky="nsew")
        terminal_scrollbar.grid(row=0, column=1, sticky="ns")

    def _setup_help_menu(self) -> None:
        menu_bar: tk.Menu = tk.Menu(self)
        help_menu: tk.Menu = tk.Menu(menu_bar, tearoff=False)
        help_menu.add_command(label="Show loaded Python packages", command=self.show_loaded_packages)
        menu_bar.add_cascade(label="Help", menu=help_menu)
        self.configure(menu=menu_bar)

    def _update_config_scrollregion(self, _event: tk.Event[tk.Misc] | None = None) -> None:
        self.config_canvas.configure(scrollregion=self.config_canvas.bbox("all"))

    def _resize_config_content(self, event: tk.Event[tk.Misc]) -> None:
        self.config_canvas.itemconfigure(self._config_canvas_window, width=event.width)

    def _set_sample_configuration_enabled(self, enabled: bool) -> None:
        state: str = "normal" if enabled else "disabled"
        self.sample_combo.configure(state=state)
        self.config_canvas.configure(state=state)
        self.config_scrollbar.configure(state=state)
        for value_combo in self.config_value_inputs.values():
            value_combo.configure(state=state)

    def _scroll_configuration(self, event: tk.Event[tk.Misc]) -> None:
        if self.config_canvas.winfo_exists():
            self.config_canvas.yview_scroll(int(-event.delta / 120), "units")

    def _read_scripts(self) -> list[tuple[str, str]]:
        stored: object = self._setting_json("General", "scripts", [])
        if not isinstance(stored, list):
            return []
        scripts: list[tuple[str, str]] = []
        for item in stored:
            if isinstance(item, dict):
                name: object = item.get("name")
                path: object = item.get("path")
                if isinstance(name, str) and isinstance(path, str):
                    scripts.append((name, path))
        return scripts

    def _read_sample_history(self) -> list[str]:
        stored: object = self._setting_json("General", "sampleHistory", [])
        return (
            [sample for sample in stored if isinstance(sample, str) and sample.strip()]
            if isinstance(stored, list)
            else []
        )

    def _available_samples(self) -> list[str]:
        if not self.config_directory.is_dir():
            return []
        return sorted(
            {
                path.stem
                for path in self.config_directory.iterdir()
                if path.is_file() and path.suffix.casefold() == ".ini"
            },
            key=str.casefold,
        )

    def _populate_sample_combo(self) -> None:
        base_configuration: Configuration = read_ini_file(self.config_path)
        current_sample: str = base_configuration.get("circuitry", {}).get("sample name", "") or ""
        ordered_samples: list[str] = []
        for sample in [*self.sample_history, *self._available_samples()]:
            if sample and sample not in ordered_samples:
                ordered_samples.append(sample)
        self.sample_combo.configure(values=ordered_samples)
        self.sample_combo.set(current_sample or (ordered_samples[0] if ordered_samples else ""))

    def _remember_sample(self, sample_name: str) -> None:
        if not sample_name.strip():
            return
        self.sample_history = [sample_name, *(sample for sample in self.sample_history if sample != sample_name)][:30]
        self._set_setting("General", "sampleHistory", json.dumps(self.sample_history, ensure_ascii=False))
        choices: list[str] = []
        for sample in [*self.sample_history, *self._available_samples()]:
            if sample and sample not in choices:
                choices.append(sample)
        self.sample_combo.configure(values=choices)
        self.sample_combo.set(sample_name)
        self._save_settings()

    def _on_sample_change(self, _event: tk.Event[tk.Misc] | None = None) -> None:
        self.load_sample(self.sample_combo.get())

    def load_sample(self, sample_name: str, remember: bool = True) -> None:
        sample_name = sample_name.strip()
        if not sample_name:
            self._render_configuration({})
            self.sample_status.configure(text="Enter a sample name to load its configuration.")
            self._loaded_sample_name = ""
            return
        if remember:
            self._remember_sample(sample_name)
        status: str = ""
        try:
            configuration, sample_file_found = load_sample_configuration(
                self.config_path, self.config_directory, sample_name
            )
            loaded_histories: dict[str, list[str]] = load_sample_value_histories(self.config_directory, sample_name)
        except (OSError, ValueError) as error:
            status = f"Could not load configuration: {error}"
            configuration = {}
            sample_file_found = False
            loaded_histories = {}
        for history_key, history in loaded_histories.items():
            self.value_histories.setdefault(history_key, history)
        self._loaded_sample_name = sample_name
        self._render_configuration(visible_configuration(configuration))
        if not status and not sample_file_found:
            status = "No sample-specific INI file found; showing shared values only."
        self.sample_status.configure(text=status)

    def _render_configuration(self, configuration: Configuration) -> None:
        for child in self.config_widget.winfo_children():
            child.destroy()
        self.config_value_inputs.clear()
        self._config_baselines.clear()
        self._previous_value_recorded.clear()

        for section, values in configuration.items():
            section_frame: ttk.LabelFrame = ttk.LabelFrame(self.config_widget, text=section, padding=8)
            section_frame.pack(fill="x", expand=True, pady=(0, 6))
            section_frame.columnconfigure(1, weight=1)
            for row, (key, value) in enumerate(values.items()):
                current_value: str = "" if value is None else value
                field_key: tuple[str, str] = (section, key)
                history_key: str = self._value_history_key(self._loaded_sample_name, section, key)
                choices: list[str] = self._unique_history([current_value, *self.value_histories.get(history_key, [])])
                ttk.Label(section_frame, text=key).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=2)
                value_combo: ttk.Combobox = ttk.Combobox(section_frame, values=choices)
                value_combo.set(current_value)
                value_combo.grid(row=row, column=1, sticky="ew", pady=2)
                self.config_value_inputs[field_key] = value_combo
                self._config_baselines[field_key] = current_value
                value_combo.bind(
                    "<FocusIn>",
                    lambda _event, field=field_key, combo=value_combo: self._begin_value_edit(field, combo),
                )
                value_combo.bind(
                    "<KeyRelease>",
                    lambda _event, field=field_key, combo=value_combo: self._remember_previous_value(field, combo),
                )
                value_combo.bind(
                    "<FocusOut>",
                    lambda _event, field=field_key, combo=value_combo: self._remember_value(field, combo),
                )
                value_combo.bind(
                    "<Return>",
                    lambda _event, field=field_key, combo=value_combo: self._remember_value(field, combo),
                )
                value_combo.bind(
                    "<<ComboboxSelected>>",
                    lambda _event, field=field_key, combo=value_combo: self._remember_value(field, combo),
                )

    @staticmethod
    def _value_history_key(sample_name: str, section: str, key: str) -> str:
        return json.dumps([sample_name, section, key], ensure_ascii=False)

    @staticmethod
    def _unique_history(values: Sequence[str]) -> list[str]:
        return list(dict.fromkeys(value for value in values if isinstance(value, str) and value.strip()))[:30]

    def _begin_value_edit(self, field: tuple[str, str], combo: ttk.Combobox) -> None:
        self._config_baselines[field] = combo.get()
        self._previous_value_recorded.discard(field)

    def _remember_previous_value(self, field: tuple[str, str], combo: ttk.Combobox) -> None:
        if field in self._previous_value_recorded:
            return
        sample_name: str = self._loaded_sample_name
        section, key = field
        self._add_value_to_history(sample_name, section, key, self._config_baselines.get(field, combo.get()), combo)
        self._previous_value_recorded.add(field)

    def _remember_value(self, field: tuple[str, str], combo: ttk.Combobox) -> None:
        section, key = field
        self._add_value_to_history(self._loaded_sample_name, section, key, combo.get(), combo)
        self._config_baselines[field] = combo.get()
        self._previous_value_recorded.discard(field)

    def _add_value_to_history(
        self, sample_name: str, section: str, key: str, value: str, combo: ttk.Combobox | None = None
    ) -> None:
        if not value.strip():
            return
        history_key: str = self._value_history_key(sample_name, section, key)
        history: list[str] = self._unique_history([value, *self.value_histories.get(history_key, [])])
        self.value_histories[history_key] = history
        if combo is not None:
            combo.configure(values=self._unique_history([combo.get(), *history]))

    def _save_sample_configuration(self, sample_name: str) -> None:
        configuration: Configuration = {}
        for (section, key), combo in self.config_value_inputs.items():
            configuration.setdefault(section, {})[key] = combo.get()
        save_sample_configuration(
            self.config_path,
            self.config_directory,
            sample_name,
            configuration,
            self.value_histories,
        )

    def _update_script_selector(self, selected: tuple[str, str] | None = None) -> None:
        entries: list[tuple[str, str]] = self.script_model.script_entries()
        self.script_combo.configure(values=[name for name, _path in entries])
        selected_index: int | None = next((index for index, item in enumerate(entries) if item == selected), None)
        if selected_index is None:
            selected_index = 0 if entries else None
        if selected_index is None:
            self.script_combo.set("")
        else:
            self.script_combo.current(selected_index)
        self._update_script_command()

    def _selected_script(self) -> tuple[str, str] | None:
        row: int = self.script_combo.current()
        entries: list[tuple[str, str]] = self.script_model.script_entries()
        return entries[row] if 0 <= row < len(entries) else None

    def _update_script_command(self) -> None:
        selected: tuple[str, str] | None = self._selected_script()
        warning: str = ""
        command: list[str] = []
        valid: bool = False
        if selected is not None:
            _name, path_text = selected
            path: Path = Path(path_text).expanduser()
            if path.is_file() and path.suffix.casefold() == ".py":
                command = [sys.executable, str(path.resolve())]
                valid = True
            elif path.is_dir():
                command = [sys.executable, "-m", path.name]
                if (path / "__main__.py").is_file():
                    valid = True
                else:
                    warning = "Directory does not contain __main__.py"
            else:
                warning = "Select an existing Python file or a module directory."
        self.command_variable.set(shlex.join(command))
        self.path_warning_variable.set(warning)
        self.start_button.configure(state="normal" if valid and self.process is None else "disabled")

    def edit_scripts(self) -> None:
        selected: tuple[str, str] | None = self._selected_script()
        dialog: ScriptEditorDialog = ScriptEditorDialog(self, self.script_model)
        self.wait_window(dialog)
        if dialog.accepted:
            stored: list[dict[str, str]] = [
                {"name": name, "path": path} for name, path in self.script_model.script_entries()
            ]
            self._set_setting("General", "scripts", json.dumps(stored, ensure_ascii=False))
            self._save_settings()
        self._update_script_selector(selected)

    def start_script(self) -> None:
        selected: tuple[str, str] | None = self._selected_script()
        if selected is None or self.process is not None:
            return
        name, selected_path = selected
        try:
            arguments, working_directory = resolve_script(selected_path, self.project_directory)
        except ValueError as error:
            self._append_terminal(f"{error}\n")
            self._update_script_command()
            return

        sample_name: str = self.sample_combo.get().strip()
        if not sample_name:
            self._append_terminal("Enter a sample name before starting a script.\n")
            return
        if sample_name != self._loaded_sample_name:
            self.load_sample(sample_name)
        try:
            self._save_sample_configuration(sample_name)
        except (OSError, ValueError) as error:
            self._append_terminal(f"Could not save sample configuration: {error}\n")
            return

        command: list[str] = [sys.executable, *arguments]
        self._append_terminal(f"\n$ {shlex.join(command)}\n")
        process: ScriptProcess = ScriptProcess(arguments, working_directory)
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="disabled")
        try:
            process.start()
        except (OSError, RuntimeError) as error:
            self._append_terminal(f"\nProcess failed to start: {error}.\n")
            self._update_script_command()
            return
        self.process = process
        self._set_sample_configuration_enabled(False)
        self.stop_button.configure(state="normal")
        self.title(f"Measurement Launcher — {name}")
        self.after(40, self._poll_process)

    def _poll_process(self) -> None:
        process: ScriptProcess | None = self.process
        if process is None:
            return
        output, output_finished = process.read_available()
        if output:
            self._append_terminal(output)
        return_code: int | None = process.return_code
        if return_code is not None and output_finished:
            event: str = "crashed" if return_code < 0 else "finished"
            self._append_terminal(f"\nProcess {event} with return code {return_code}.\n")
            self.process = None
            self.stop_button.configure(state="disabled")
            self._set_sample_configuration_enabled(True)
            self.title("Measurement Launcher")
            self._update_script_command()
            if self._close_requested:
                self.destroy()
        else:
            self.after(40, self._poll_process)

    def _append_terminal(self, text: str) -> None:
        self.terminal.configure(state="normal")
        self.terminal.insert("end", text)
        self.terminal.see("end")
        self.terminal.configure(state="disabled")

    def clear_output(self) -> None:
        self.terminal.configure(state="normal")
        self.terminal.delete("1.0", "end")
        self.terminal.configure(state="disabled")

    def stop_script(self) -> None:
        if self.process is None or self.process.return_code is not None:
            return
        try:
            self.process.interrupt()
            self._append_terminal("\nInterrupt requested.\n")
        except ProcessLookupError:
            self._append_terminal("\nThe process has already exited.\n")
        except OSError as error:
            self._append_terminal(f"\nCould not interrupt the process: {error}\n")

    def _save_window_settings(self) -> None:
        self.update_idletasks()
        width: int = max(self.winfo_width(), self._setting_int("window", "width", 1094))
        height: int = max(self.winfo_height(), self._setting_int("window", "height", 825))
        self._set_setting("window", "width", str(width))
        self._set_setting("window", "height", str(height))
        self._save_settings()

    def close_window(self) -> None:
        self._save_window_settings()
        if self.process is None:
            self.destroy()
            return
        if self._close_requested:
            return
        self._close_requested = True
        self.start_button.configure(state="disabled")
        self.stop_script()
        self.after(2000, self._terminate_for_close)

    def _terminate_for_close(self) -> None:
        if self._close_requested and self.process is not None:
            self.process.terminate()

    def show_loaded_packages(self) -> None:
        dialog: tk.Toplevel = tk.Toplevel(self)
        dialog.title("Loaded Python packages")
        dialog.transient(self)
        dialog.geometry("620x420")
        dialog.columnconfigure(0, weight=1)
        dialog.rowconfigure(0, weight=1)
        text: tk.Text = tk.Text(dialog, wrap="none", font=("TkFixedFont", 10))
        scrollbar: ttk.Scrollbar = ttk.Scrollbar(dialog, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scrollbar.set)
        text.grid(row=0, column=0, sticky="nsew", padx=(8, 0), pady=8)
        scrollbar.grid(row=0, column=1, sticky="ns", padx=(0, 8), pady=8)
        text.insert("1.0", _loaded_packages_text())
        text.configure(state="disabled")
        ttk.Button(dialog, text="Close", command=dialog.destroy).grid(row=1, column=0, sticky="e", padx=8, pady=(0, 8))


class ScriptEditorDialog(tk.Toplevel):
    def __init__(self, parent: LauncherWindow, model: ScriptListModel) -> None:
        super().__init__(parent)
        self.parent: LauncherWindow = parent
        self.script_model: ScriptListModel = model
        self.accepted: bool = False
        self._active_editor: tk.Entry | None = None
        self._active_cell: tuple[int, int] | None = None
        self._drag_source: int | None = None
        self.script_model.begin_edit()
        self.title("Edit scripts")
        self.geometry(f"{parent._setting_int('dialog', 'width', 760)}x{parent._setting_int('dialog', 'height', 420)}")
        self.minsize(520, 260)
        self.transient(parent)
        self.protocol("WM_DELETE_WINDOW", self.reject)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        proportions: object = parent._setting_json("dialog", "columnProportions", [0.24, 0.76])
        if (
            not isinstance(proportions, list)
            or len(proportions) != 2
            or not all(isinstance(value, (int, float)) and value >= 0 for value in proportions)
        ):
            proportions = [0.24, 0.76]
        total: float = sum(proportions) or 1.0
        table_frame: ttk.Frame = ttk.Frame(self, padding=(8, 8, 8, 0))
        table_frame.grid(row=0, column=0, sticky="nsew")
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)
        self.tree: ttk.Treeview = ttk.Treeview(
            table_frame, columns=("name", "path"), show="headings", selectmode="extended"
        )
        self.tree.heading("name", text="Name")
        self.tree.heading("path", text="Python file or directory")
        self.tree.column("name", width=max(100, int(744 * proportions[0] / total)), minwidth=100, stretch=True)
        self.tree.column("path", width=max(180, int(744 * proportions[1] / total)), minwidth=180, stretch=True)
        self.tree.tag_configure("invalid", foreground="#a00000")
        table_scrollbar: ttk.Scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=table_scrollbar.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        table_scrollbar.grid(row=0, column=1, sticky="ns")
        self.tree.bind("<Double-1>", self._begin_cell_edit)
        self.tree.bind("<Delete>", self.delete_selected)
        self.tree.bind("<ButtonPress-1>", self._start_drag, add="+")
        self.tree.bind("<ButtonRelease-1>", self._finish_drag, add="+")

        action_frame: ttk.Frame = ttk.Frame(self, padding=8)
        action_frame.grid(row=1, column=0, sticky="ew")
        ttk.Button(action_frame, text="Move up", command=lambda: self.move_selected(-1)).pack(side="left", padx=(0, 4))
        ttk.Button(action_frame, text="Move down", command=lambda: self.move_selected(1)).pack(
            side="left", padx=(0, 10)
        )
        ttk.Button(action_frame, text="Python file…", command=lambda: self.select_path(False)).pack(
            side="left", padx=(0, 4)
        )
        ttk.Button(action_frame, text="Directory…", command=lambda: self.select_path(True)).pack(side="left")
        ttk.Button(action_frame, text="Delete", command=self.delete_selected).pack(side="left", padx=(10, 0))
        ttk.Button(action_frame, text="Cancel", command=self.reject).pack(side="right", padx=(4, 0))
        ttk.Button(action_frame, text="OK", command=self.accept).pack(side="right")
        self._refresh_table()
        self.grab_set()

    def _refresh_table(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        for row, values in enumerate(self.script_model.rows):
            tags: tuple[str, ...] = ("invalid",) if ScriptListModel.is_invalid_module_path(values[1]) else ()
            self.tree.insert("", "end", iid=str(row), values=values, tags=tags)

    def _begin_cell_edit(self, event: tk.Event[tk.Misc]) -> None:
        row_id: str = self.tree.identify_row(event.y)
        column_id: str = self.tree.identify_column(event.x)
        if not row_id or column_id not in ("#1", "#2"):
            return
        self._finish_active_editor()
        row: int = int(row_id)
        column: int = int(column_id[1:]) - 1
        bounds: str | tuple[int | str, ...] = self.tree.bbox(row_id, column_id)
        if not bounds:
            return
        x, y, width, height = parse_treeview_bounds(bounds)
        editor: tk.Entry = tk.Entry(self.tree)
        editor.insert(0, self.script_model.cell(row, column))
        editor.select_range(0, "end")
        editor.place(x=x, y=y, width=width, height=height)
        editor.focus_set()
        editor.bind("<Return>", lambda _event: self._commit_active_editor())
        editor.bind("<Escape>", lambda _event: self._cancel_active_editor())
        editor.bind("<FocusOut>", lambda _event: self._commit_active_editor())
        self._active_editor = editor
        self._active_cell = (row, column)

    def _commit_active_editor(self) -> None:
        editor: tk.Entry | None = self._active_editor
        cell: tuple[int, int] | None = self._active_cell
        if editor is None or cell is None:
            return
        value: str = editor.get()
        self._active_editor = None
        self._active_cell = None
        editor.destroy()
        self.script_model.set_cell(cell[0], cell[1], value)
        self._refresh_table()
        if cell[0] < self.script_model.row_count():
            self.tree.selection_set(str(cell[0]))

    def _finish_active_editor(self) -> None:
        if self._active_editor is not None:
            self._commit_active_editor()

    def _cancel_active_editor(self) -> str:
        if self._active_editor is not None:
            editor: tk.Entry = self._active_editor
            self._active_editor = None
            self._active_cell = None
            editor.destroy()
        return "break"

    def _selected_rows(self) -> list[int]:
        return sorted((int(row) for row in self.tree.selection()), reverse=True)

    def delete_selected(self, _event: tk.Event[tk.Misc] | None = None) -> str:
        self._finish_active_editor()
        self.script_model.remove_rows(self._selected_rows())
        self._refresh_table()
        return "break"

    def move_selected(self, direction: int) -> None:
        self._finish_active_editor()
        selected_rows: list[int] = self._selected_rows()
        if len(selected_rows) != 1:
            return
        source_row: int = selected_rows[0]
        destination_row: int = source_row + direction
        if self.script_model.move_script(source_row, destination_row):
            self._refresh_table()
            self.tree.selection_set(str(destination_row))
            self.tree.focus(str(destination_row))

    def _start_drag(self, event: tk.Event[tk.Misc]) -> None:
        row_id: str = self.tree.identify_row(event.y)
        self._drag_source = int(row_id) if row_id else None

    def _finish_drag(self, event: tk.Event[tk.Misc]) -> None:
        if self._drag_source is None:
            return
        row_id: str = self.tree.identify_row(event.y)
        source_row: int = self._drag_source
        self._drag_source = None
        if not row_id:
            return
        destination_row: int = int(row_id)
        if source_row != destination_row and self.script_model.move_script(source_row, destination_row):
            self._refresh_table()
            self.tree.selection_set(str(destination_row))

    def _initial_location(self, current_path: str, select_directory: bool) -> str:
        if current_path.strip():
            path: Path = Path(current_path).expanduser()
            if path.is_dir():
                return str(path)
            if path.is_file():
                return str(path.parent)
            if path.parent.is_dir():
                return str(path.parent)
        last_location: Path = Path(
            self.parent._setting("General", "lastUsedLocation", str(Path(__file__).resolve().parent))
        )
        if last_location.is_dir():
            return str(last_location)
        return str(Path(__file__).resolve().parent)

    def _remember_location(self, selected_path: Path) -> None:
        location: Path = selected_path if selected_path.is_dir() else selected_path.parent
        self.parent._set_setting("General", "lastUsedLocation", str(location.resolve()))
        self.parent._save_settings()

    def _fill_blank_name(self, row: int, name: str) -> None:
        if not self.script_model.cell(row, 0).strip():
            normalized_name: str = name.replace("_", " ") if "_" in name and " " not in name else name
            self.script_model.set_cell(row, 0, normalized_name)

    def select_path(self, select_directory: bool) -> None:
        self._finish_active_editor()
        selected_rows: list[int] = self._selected_rows()
        row: int = selected_rows[0] if selected_rows else self.script_model.row_count() - 1
        current_path: str = self.script_model.cell(row, 1)
        initial_location: str = self._initial_location(current_path, select_directory)
        if select_directory:
            selected: str = filedialog.askdirectory(
                parent=self,
                title="Select a module directory",
                initialdir=initial_location,
                mustexist=True,
            )
        else:
            selected = filedialog.askopenfilename(
                parent=self,
                title="Select a Python file",
                initialdir=initial_location,
                filetypes=(("Python files", "*.py"),),
            )
        if not selected:
            return
        selected_path: Path = Path(selected).resolve()
        if not select_directory and selected_path.suffix.casefold() != ".py":
            return
        self.script_model.set_cell(row, 1, str(selected_path))
        self._fill_blank_name(row, default_script_name(selected_path, select_directory))
        self._remember_location(selected_path)
        self._refresh_table()
        if row < self.script_model.row_count():
            self.tree.selection_set(str(row))

    def _save_dialog_settings(self) -> None:
        self.update_idletasks()
        self.parent._set_setting("dialog", "width", str(max(1, self.winfo_width())))
        self.parent._set_setting("dialog", "height", str(max(1, self.winfo_height())))
        widths: list[int] = [int(self.tree.column(column, "width")) for column in ("name", "path")]
        total: int = sum(widths)
        if total:
            self.parent._set_setting("dialog", "columnProportions", json.dumps([width / total for width in widths]))
        self.parent._save_settings()

    def accept(self) -> None:
        self._finish_active_editor()
        self.script_model.commit_edit()
        self._save_dialog_settings()
        self.accepted = True
        self.destroy()

    def reject(self) -> None:
        self._cancel_active_editor()
        self.script_model.cancel_edit()
        self._save_dialog_settings()
        self.destroy()


def main() -> int:
    window: LauncherWindow = LauncherWindow()
    window.mainloop()
    return 0
