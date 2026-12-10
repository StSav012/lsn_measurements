import contextlib
import json
import math
import tkinter as tk
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from time import monotonic
from tkinter import filedialog, ttk
from typing import Protocol, TextIO

from serial.tools import list_ports

from measurement.pressure_read_worker import PressureReadWorker


class PressureGauge(Protocol):
    @property
    def pressure(self) -> float: ...

    def read(self, command: str) -> str: ...

    def close(self) -> None: ...


GaugeFactory = Callable[..., PressureGauge]

DEFAULT_PREFERENCES: dict[str, str | float | bool] = {
    "geometry": "760x360",
    "device_name": "Thyracont VSM",
    "port": "",
    "baudrate": "9600",
    "address": "1",
    "rate_hz": 1.0,
    "log_directory": str(Path.home()),
    "logging_enabled": False,
}


def reading_interval_ms(rate_hz: float) -> int:
    """Return the polling interval in milliseconds for a rate from 0.1 to 10 Hz."""
    rate: float = float(rate_hz)
    if not math.isfinite(rate) or not 0.1 <= rate <= 10.0:
        raise ValueError("Reading rate must be between 0.1 and 10 Hz")
    return max(100, round(1000 / rate))


def open_log_file(directory: Path, start_time: datetime) -> tuple[TextIO, Path]:
    """Create a timestamp-named TSV log without overwriting an existing file."""
    name: str = start_time.strftime("%Y-%m-%d_%H-%M-%S")
    suffix: int = 0
    while True:
        duplicate_suffix: str = f"_{suffix:03d}" if suffix else ""
        path: Path = directory / f"{name}{duplicate_suffix}.tsv"
        try:
            log_file: TextIO = path.open("x", encoding="utf-8", newline="")
            break
        except FileExistsError:
            suffix += 1
    log_file.write("timestamp\telapsed_seconds\tpressure\n")
    log_file.flush()
    return log_file, path


def load_preferences(path: Path) -> dict[str, object]:
    """Load persisted preferences, falling back safely for missing or invalid values."""
    preferences: dict[str, object] = DEFAULT_PREFERENCES.copy()
    try:
        with path.open(encoding="utf-8") as settings_file:
            stored: object = json.load(settings_file)
    except (OSError, json.JSONDecodeError):
        return preferences
    if not isinstance(stored, dict):
        return preferences

    for key in ("geometry", "device_name", "port", "baudrate", "address", "log_directory"):
        value: object = stored.get(key)
        if isinstance(value, str):
            preferences[key] = value
    rate: object = stored.get("rate_hz")
    try:
        parsed_rate: float = float(rate)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        parsed_rate = float(DEFAULT_PREFERENCES["rate_hz"])
    if math.isfinite(parsed_rate) and 0.1 <= parsed_rate <= 10.0:
        preferences["rate_hz"] = parsed_rate
    enabled: object = stored.get("logging_enabled")
    if isinstance(enabled, bool):
        preferences["logging_enabled"] = enabled
    return preferences


def save_preferences(path: Path, preferences: dict[str, object]) -> None:
    """Persist preferences as JSON, creating the settings directory if necessary."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as settings_file:
        json.dump(preferences, settings_file, indent=2)
        settings_file.write("\n")


class ThyracontVSMTkGUI:
    def __init__(
        self,
        root: tk.Tk | None = None,
        *,
        gauge_factory: GaugeFactory | None = None,
        settings_path: Path | None = None,
    ) -> None:
        self.root: tk.Tk = root if root is not None else tk.Tk()
        self.gauge_factory: GaugeFactory | None = gauge_factory
        self.settings_path: Path = settings_path or (Path.home() / ".thyracont_vsm_tk_gui.json")
        self.preferences: dict[str, object] = load_preferences(self.settings_path)
        self.gauge: PressureGauge | None = None
        self.read_worker: PressureReadWorker | None = None
        self.log_file: TextIO | None = None
        self.log_path: Path | None = None
        self.start_monotonic: float = 0.0
        self.reading_count: int = 0
        self.after_id: str | None = None
        self.running: bool = False

        self.root.title("Thyracont VSM Pressure Logger")
        try:
            self.root.geometry(str(self.preferences["geometry"]))
        except tk.TclError:
            self.root.geometry(str(DEFAULT_PREFERENCES["geometry"]))
        self._create_widgets()
        self._refresh_ports(str(self.preferences["port"]))
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _create_widgets(self) -> None:
        container: ttk.Frame = ttk.Frame(self.root, padding=12)
        container.grid(row=0, column=0, sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        container.columnconfigure(1, weight=1)

        device_frame: ttk.LabelFrame = ttk.LabelFrame(container, text="Device", padding=8)
        device_frame.grid(row=0, column=0, columnspan=2, sticky="ew")
        device_frame.columnconfigure(1, weight=1)
        self.device_name_var: tk.StringVar = tk.StringVar(value=str(self.preferences["device_name"]))
        self.port_var: tk.StringVar = tk.StringVar(value=str(self.preferences["port"]))
        self.baudrate_var: tk.StringVar = tk.StringVar(value=str(self.preferences["baudrate"]))
        self.address_var: tk.StringVar = tk.StringVar(value=str(self.preferences["address"]))
        self.device_name_entry: ttk.Entry = self._add_labeled_entry(
            device_frame, "Device name", self.device_name_var, 0
        )
        ttk.Label(device_frame, text="Serial port").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=3)
        self.port_combo: ttk.Combobox = ttk.Combobox(device_frame, textvariable=self.port_var)
        self.port_combo.grid(row=1, column=1, sticky="ew", pady=3)
        self.refresh_button: ttk.Button = ttk.Button(device_frame, text="Refresh", command=self.refresh_ports)
        self.refresh_button.grid(row=1, column=2, padx=(8, 0), pady=3)
        self.search_device_button: ttk.Button = ttk.Button(device_frame, text="Find device", command=self.search_device)
        self.search_device_button.grid(row=4, column=1, columnspan=2, sticky="ew", pady=(4, 0))
        self.baudrate_entry: ttk.Entry = self._add_labeled_entry(device_frame, "Baud rate", self.baudrate_var, 2)
        self.address_entry: ttk.Entry = self._add_labeled_entry(device_frame, "Gauge address", self.address_var, 3)

        logging_frame: ttk.LabelFrame = ttk.LabelFrame(container, text="Logging", padding=8)
        logging_frame.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        logging_frame.columnconfigure(1, weight=1)
        self.logging_var: tk.BooleanVar = tk.BooleanVar(value=bool(self.preferences["logging_enabled"]))
        self.logging_check: ttk.Checkbutton = ttk.Checkbutton(
            logging_frame, text="Save readings to a TSV file", variable=self.logging_var
        )
        self.logging_check.grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 4))
        self.log_directory_var: tk.StringVar = tk.StringVar(value=str(self.preferences["log_directory"]))
        ttk.Label(logging_frame, text="Log directory").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=3)
        self.directory_entry: ttk.Entry = ttk.Entry(
            logging_frame, textvariable=self.log_directory_var, state="readonly"
        )
        self.directory_entry.grid(row=1, column=1, sticky="ew", pady=3)
        self.browse_button: ttk.Button = ttk.Button(logging_frame, text="Choose…", command=self.choose_directory)
        self.browse_button.grid(row=1, column=2, padx=(8, 0), pady=3)

        self.rate_var: tk.StringVar = tk.StringVar(value=str(self.preferences["rate_hz"]))
        ttk.Label(container, text="Reading rate").grid(row=2, column=0, sticky="w", pady=(10, 0))
        self.rate_spinbox: ttk.Spinbox = ttk.Spinbox(
            container, from_=0.1, to=10.0, increment=0.1, textvariable=self.rate_var, width=8
        )
        self.rate_spinbox.grid(row=2, column=1, sticky="w", pady=(10, 0))
        ttk.Label(container, text="Hz (0.1–10)").grid(row=2, column=1, sticky="w", padx=(90, 0), pady=(10, 0))

        self.pressure_var: tk.StringVar = tk.StringVar(value="—")
        self.pressure_label: ttk.Label = ttk.Label(
            container, textvariable=self.pressure_var, anchor="center", font=("TkDefaultFont", 20, "bold")
        )
        self.pressure_label.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(12, 4))
        self.status_var: tk.StringVar = tk.StringVar(value="Not connected")
        self.status_label: ttk.Label = ttk.Label(container, textvariable=self.status_var, wraplength=560)
        self.status_label.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        buttons: ttk.Frame = ttk.Frame(container)
        buttons.grid(row=5, column=0, columnspan=2, sticky="ew")
        self.start_button: ttk.Button = ttk.Button(buttons, text="Start", command=self.start_acquisition)
        self.start_button.pack(side="left", expand=True, fill="x", padx=(0, 4))
        self.stop_button: ttk.Button = ttk.Button(buttons, text="Stop", command=self.stop_acquisition, state="disabled")
        self.stop_button.pack(side="left", expand=True, fill="x", padx=(4, 0))

        self._preference_variables: tuple[tk.Variable, ...] = (
            self.device_name_var,
            self.port_var,
            self.baudrate_var,
            self.address_var,
            self.rate_var,
            self.log_directory_var,
            self.logging_var,
        )
        for variable in self._preference_variables:
            variable.trace_add("write", self._preferences_changed)

    @staticmethod
    def _add_labeled_entry(parent: ttk.LabelFrame, label: str, variable: tk.StringVar, row: int) -> ttk.Entry:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=3)
        entry: ttk.Entry = ttk.Entry(parent, textvariable=variable)
        entry.grid(row=row, column=1, columnspan=2, sticky="ew", pady=3)
        return entry

    def _refresh_ports(self, selected_port: str = "") -> None:
        ports: list[str] = [port.device for port in list_ports.comports()]
        if selected_port and selected_port not in ports:
            ports.insert(0, selected_port)
        self.port_combo.configure(values=ports)
        if selected_port:
            self.port_var.set(selected_port)

    def refresh_ports(self) -> None:
        self._refresh_ports(self.port_var.get().strip())

    def search_device(self) -> None:
        selected_port: str = self.port_var.get().strip()
        ports: list[str] = [selected_port] if selected_port else []
        ports.extend(port.device for port in list_ports.comports() if port.device not in ports)
        if not ports:
            self.status_var.set("No serial ports are available to search.")
            return
        try:
            address: int = int(self.address_var.get())
        except ValueError:
            self.status_var.set("Enter a valid gauge address before searching.")
            return

        self.search_device_button.configure(state="disabled")
        self.status_var.set("Searching for a VSM device…")
        try:
            from hardware.thyracont_vsm import find_vsm_device

            device = find_vsm_device(ports, address, gauge_factory=self._create_gauge)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            self.status_var.set(f"Device search failed: {error}")
            return
        finally:
            self.search_device_button.configure(state="normal")

        if device is None:
            self.status_var.set("No VSM responded to the TD command at the supported baud rates.")
            return
        self._refresh_ports(device.port)
        self.device_name_var.set(device.device_type)
        self.baudrate_var.set(str(device.baudrate))
        self.status_var.set(f"Found {device.device_type} on {device.port} at {device.baudrate} baud.")

    def choose_directory(self) -> None:
        directory: str = filedialog.askdirectory(
            parent=self.root,
            title="Select log directory",
            initialdir=self.log_directory_var.get() or str(Path.home()),
        )
        if directory:
            self.log_directory_var.set(directory)

    def _preferences_changed(self, *_: object) -> None:
        self._save_preferences()

    def _save_preferences(self) -> None:
        try:
            geometry: str = self.root.geometry()
        except tk.TclError:
            geometry = str(self.preferences["geometry"])
        self.preferences = {
            "geometry": geometry,
            "device_name": self.device_name_var.get(),
            "port": self.port_var.get().strip(),
            "baudrate": self.baudrate_var.get().strip(),
            "address": self.address_var.get().strip(),
            "rate_hz": self.rate_var.get().strip(),
            "log_directory": self.log_directory_var.get(),
            "logging_enabled": self.logging_var.get(),
        }
        try:
            save_preferences(self.settings_path, self.preferences)
        except OSError as error:
            self.status_var.set(f"Could not save preferences: {error}")

    def _create_gauge(self, port: str, address: int, baudrate: int, timeout: float) -> PressureGauge:
        if self.gauge_factory is not None:
            return self.gauge_factory(port=port, address=address, baudrate=baudrate, timeout=timeout)
        from hardware.thyracont_vsm import ThyracontVSM

        return ThyracontVSM(port=port, address=address, baudrate=baudrate, timeout=timeout)

    def start_acquisition(self) -> None:
        port: str = self.port_var.get().strip()
        if not port:
            self.status_var.set("Select a serial port first.")
            return
        self.log_path = None
        try:
            rate_hz: float = float(self.rate_var.get())
            interval_ms: int = reading_interval_ms(rate_hz)
            baudrate: int = int(self.baudrate_var.get())
            address: int = int(self.address_var.get())
            timeout: float = min(0.5, max(0.1, 1.0 / rate_hz))
            self.gauge = self._create_gauge(port, address, baudrate, timeout)
            started_at: datetime = datetime.now().astimezone()
            self.start_monotonic = monotonic()
            self.reading_count = 0
            if self.logging_var.get():
                self.log_file, self.log_path = open_log_file(Path(self.log_directory_var.get()), started_at)
            else:
                self.log_path = None
        except Exception as error:
            self._close_resources()
            self.status_var.set(f"Could not start: {error}")
            return

        self.running = True
        self._set_controls_running(True)
        assert self.gauge is not None
        read_worker: PressureReadWorker = PressureReadWorker(self.gauge, interval_ms)
        self.read_worker = read_worker
        read_worker.start()
        self._take_reading()

    def _take_reading(self) -> None:
        if not self.running or self.read_worker is None:
            return
        result = self.read_worker.take_result()
        if result is None:
            self.after_id = self.root.after(50, self._take_reading)
            return
        pressure, error = result
        if error is not None:
            self.stop_acquisition()
            self.status_var.set(f"Reading failed: {error}")
            return
        if pressure is not None:
            timestamp: datetime = datetime.now().astimezone()
            elapsed: float = max(0.0, monotonic() - self.start_monotonic)
            self.reading_count += 1
            self.pressure_var.set(f"{pressure:.2e} mbar")
            if self.log_file is not None:
                try:
                    self.log_file.write(
                        f"{timestamp.isoformat(timespec='milliseconds')}\t{elapsed:.3f}\t{pressure:.12e}\n"
                    )
                    self.log_file.flush()
                except OSError as error:
                    self._close_log_file()
                    self.status_var.set(f"Logging stopped: {error}")
                else:
                    self.status_var.set(f"Reading {self.reading_count}")
            else:
                self.status_var.set(f"Reading {self.reading_count}")
        if self.running:
            self.after_id = self.root.after(50, self._take_reading)

    def _set_controls_running(self, running: bool) -> None:
        state: str = "disabled" if running else "normal"
        for widget in (
            self.device_name_entry,
            self.port_combo,
            self.refresh_button,
            self.search_device_button,
            self.baudrate_entry,
            self.address_entry,
            self.logging_check,
            self.browse_button,
            self.rate_spinbox,
        ):
            widget.configure(state=state)
        self.directory_entry.configure(state="disabled" if running else "readonly")
        self.start_button.configure(state="disabled" if running else "normal")
        self.stop_button.configure(state="normal" if running else "disabled")

    def _close_log_file(self) -> None:
        if self.log_file is not None:
            self.log_file.close()
            self.log_file = None

    def _close_resources(self) -> None:
        if self.after_id is not None:
            with contextlib.suppress(tk.TclError):
                self.root.after_cancel(self.after_id)
            self.after_id = None
        self.running = False
        self._close_log_file()
        if self.read_worker is not None:
            self.read_worker.stop()
            self.read_worker = None
        if self.gauge is not None:
            with contextlib.suppress(Exception):
                self.gauge.close()
            self.gauge = None

    def stop_acquisition(self) -> None:
        if not self.running and self.gauge is None and self.read_worker is None and self.log_file is None:
            return
        self._close_resources()
        self._set_controls_running(False)
        if self.log_path is not None:
            self.status_var.set(f"Stopped. Log saved to {self.log_path}")
        else:
            self.status_var.set("Stopped")

    def close(self) -> None:
        self.stop_acquisition()
        self._save_preferences()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    ThyracontVSMTkGUI().run()


if __name__ == "__main__":
    main()
