import json
import os
import shlex
import signal
import sys
from collections.abc import Mapping
from contextlib import suppress
from importlib.metadata import PackageNotFoundError, packages_distributions, version as package_version
from pathlib import Path
from types import ModuleType

from qtpy.QtCore import QAbstractItemModel, QModelIndex, QProcess, QSettings, Qt, Slot
from qtpy.QtGui import QCloseEvent, QFont, QIcon, QKeyEvent, QShowEvent, QTextCursor
from qtpy.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QStyleOptionViewItem,
    QStyledItemDelegate,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from launcher.configuration import (
    Configuration,
    load_sample_configuration,
    load_sample_value_histories,
    read_ini_file,
    save_sample_configuration,
    visible_configuration,
)
from launcher.models_qt import ScriptListModel


class ScriptComboBox(QComboBox):
    def showPopup(self) -> None:
        model = self.model()
        last_row: int = model.rowCount() - 1 if model is not None else -1
        if last_row >= 0:
            self.view().setRowHidden(last_row, True)
        super().showPopup()


class ScriptTableView(QTableView):
    def __init__(self, model: ScriptListModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.script_model: ScriptListModel = model
        self.setModel(model)
        self.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QTableView.SelectionMode.ExtendedSelection)
        self.setEditTriggers(QTableView.EditTrigger.DoubleClicked | QTableView.EditTrigger.EditKeyPressed)
        self.verticalHeader().setVisible(False)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.horizontalHeader().setStretchLastSection(False)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if (selection_model := self.selectionModel()) is not None and event.key() == Qt.Key.Key_Delete:
            rows: list[int] = sorted({index.row() for index in selection_model.selectedRows()}, reverse=True)
            for row in rows:
                self.script_model.removeRows(row, 1)
            event.accept()
            return
        super().keyPressEvent(event)


class ScriptPathEditor(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.path_edit: QLineEdit = QLineEdit(self)
        self.file_button: QPushButton = QPushButton(self.tr("Python file…"), self)
        self.directory_button: QPushButton = QPushButton(self.tr("Directory…"), self)
        self.file_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.directory_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        layout: QHBoxLayout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.path_edit, 1)
        layout.addWidget(self.file_button)
        layout.addWidget(self.directory_button)


class ScriptPathDelegate(QStyledItemDelegate):
    def __init__(self, settings: QSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.settings: QSettings = settings
        self.default_location: Path = Path(__file__).resolve().parent

    def createEditor(self, parent: QWidget, _option: QStyleOptionViewItem, _index: QModelIndex) -> QWidget:
        editor: ScriptPathEditor = ScriptPathEditor(parent)
        editor.file_button.clicked.connect(lambda: self._select_file(editor, _index))
        editor.directory_button.clicked.connect(lambda: self._select_directory(editor, _index))
        return editor

    def setEditorData(self, editor: QWidget, index: QModelIndex) -> None:
        if not isinstance(editor, ScriptPathEditor):
            return
        value: object = index.data(Qt.ItemDataRole.EditRole)
        editor.path_edit.setText(value if isinstance(value, str) else "")

    def setModelData(self, editor: QWidget, model: QAbstractItemModel, index: QModelIndex) -> None:
        if isinstance(editor, ScriptPathEditor):
            model.setData(index, editor.path_edit.text().strip(), Qt.ItemDataRole.EditRole)

    def updateEditorGeometry(self, editor: QWidget, option: QStyleOptionViewItem, _index: QModelIndex) -> None:
        editor.setGeometry(option.rect)

    def initial_location(self, current_path: str, *, select_directory: bool = False) -> str:
        if current_path.strip():
            path: Path = Path(current_path).expanduser()
            if path.is_dir():
                return str(path)
            if path.is_file() and not select_directory:
                return str(path)
            return str(path.parent)
        last_location: object = self.settings.value("lastUsedLocation", str(self.default_location))
        location: Path = Path(str(last_location)).expanduser()
        return str(location if location.is_dir() else self.default_location)

    def _remember_location(self, selected_path: Path) -> None:
        location: Path = selected_path if selected_path.is_dir() else selected_path.parent
        self.settings.setValue("lastUsedLocation", str(location.resolve()))
        self.settings.sync()

    def _fill_blank_name(self, index: QModelIndex | None, name: str) -> None:
        if index is None or not index.isValid() or (model := index.model()) is None:
            return
        name_index: QModelIndex = model.index(index.row(), 0, index.parent())
        existing_name: object = name_index.data(Qt.ItemDataRole.EditRole)
        if isinstance(existing_name, str) and not existing_name.strip():
            if "_" in name and " " not in name:
                name = name.replace("_", " ")
            model.setData(name_index, name, Qt.ItemDataRole.EditRole)

    def _select_file(self, editor: ScriptPathEditor, index: QModelIndex | None = None) -> None:
        selected, _filter = QFileDialog.getOpenFileName(
            editor,
            self.tr("Select a Python file"),
            self.initial_location(editor.path_edit.text()),
            self.tr("Python files (*.py)"),
            options=QFileDialog.Option.DontUseNativeDialog if sys.platform == "nt" else QFileDialog.Option.ReadOnly,
        )
        if selected:
            selected_path: Path = Path(selected).resolve()
            if selected_path.suffix.casefold() == ".py":
                editor.path_edit.setText(str(selected_path))
                self._fill_blank_name(index, selected_path.stem)
                self._remember_location(selected_path)

    def _select_directory(self, editor: ScriptPathEditor, index: QModelIndex | None = None) -> None:
        selected: str = QFileDialog.getExistingDirectory(
            editor,
            self.tr("Select a module directory"),
            self.initial_location(editor.path_edit.text(), select_directory=True),
            options=QFileDialog.Option.DontUseNativeDialog if sys.platform == "nt" else QFileDialog.Option.ShowDirsOnly,
        )
        if selected:
            selected_path: Path = Path(selected).resolve()
            editor.path_edit.setText(str(selected_path))
            self._fill_blank_name(index, selected_path.name)
            self._remember_location(selected_path)


class ScriptEditorDialog(QDialog):
    def __init__(self, model: ScriptListModel, settings: QSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.script_model: ScriptListModel = model
        self.settings: QSettings = settings
        self._header_restored: bool = False
        self.script_model.begin_edit()
        self.setWindowTitle(self.tr("Edit scripts"))
        self.resize(self._setting_int("dialog/width", 760), self._setting_int("dialog/height", 420))

        self.table: ScriptTableView = ScriptTableView(model, self)
        self.table.setItemDelegateForColumn(1, ScriptPathDelegate(settings, self.table))
        self.button_up: QPushButton = QPushButton(self.tr("Move up"), self)
        self.button_down: QPushButton = QPushButton(self.tr("Move down"), self)
        self.button_box: QDialogButtonBox = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        self.button_up.clicked.connect(self.move_selected_up)
        self.button_down.clicked.connect(self.move_selected_down)

        actions_layout: QHBoxLayout = QHBoxLayout()
        actions_layout.addWidget(self.button_up)
        actions_layout.addWidget(self.button_down)
        actions_layout.addStretch()

        layout: QVBoxLayout = QVBoxLayout(self)
        layout.addWidget(self.table)
        layout.addLayout(actions_layout)
        layout.addWidget(self.button_box)

    def _setting_int(self, key: str, default: int) -> int:
        try:
            return max(1, int(self.settings.value(key, default)))
        except (TypeError, ValueError):
            return default

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if self._header_restored:
            return
        self._header_restored = True
        try:
            proportions: object = json.loads(str(self.settings.value("dialog/columnProportions", "[0.5, 0.5]")))
        except json.JSONDecodeError:
            proportions = [0.5, 0.5]
        if not isinstance(proportions, list) or len(proportions) != 2:
            proportions = [0.5, 0.5]
        try:
            first, second = (max(0.01, float(value)) for value in proportions)
        except (TypeError, ValueError):
            first, second = 0.5, 0.5
        available_width: int = max(2, self.table.viewport().width())
        first_width: int = round(available_width * first / (first + second))
        self.table.setColumnWidth(0, first_width)
        self.table.setColumnWidth(1, available_width - first_width)

    def save_settings(self) -> None:
        self.settings.setValue("dialog/width", self.width())
        self.settings.setValue("dialog/height", self.height())
        column_widths: list[int] = [self.table.columnWidth(column) for column in range(2)]
        total_width: int = sum(column_widths)
        if total_width:
            self.settings.setValue(
                "dialog/columnProportions",
                json.dumps([width / total_width for width in column_widths]),
            )

    def _selected_script_row(self) -> int | None:
        selected: list[QModelIndex] = self.table.selectionModel().selectedRows()
        if not selected:
            return None
        row: int = selected[0].row()
        return row if row < self.script_model.rowCount() - 1 else None

    @Slot()
    def move_selected_up(self) -> None:
        row: int | None = self._selected_script_row()
        if row is not None and row > 0 and self.script_model.move_script(row, row - 1):
            self.table.selectRow(row - 1)

    @Slot()
    def move_selected_down(self) -> None:
        row: int | None = self._selected_script_row()
        last_row: int = self.script_model.rowCount() - 2
        if row is not None and row < last_row and self.script_model.move_script(row, row + 1):
            self.table.selectRow(row + 1)

    def accept(self) -> None:
        self.script_model.commit_edit()
        super().accept()

    def reject(self) -> None:
        self.script_model.cancel_edit()
        super().reject()


def _loaded_package_names() -> list[str]:
    package_names: set[str] = set()
    for module_name, module in tuple(sys.modules.items()):
        if not isinstance(module_name, str) or module is None:
            continue
        package_name: str = module_name.partition(".")[0]
        if (
            not package_name
            or package_name == __package__
            or package_name.startswith("_")
            or package_name in sys.stdlib_module_names
        ):
            continue
        if not isinstance(module, ModuleType):
            continue
        module_spec = getattr(module, "__spec__", None)
        if module_spec is not None and module_spec.origin in {"built-in", "frozen"}:
            continue
        package_names.add(package_name)
    return sorted(package_names, key=str.casefold)


class LauncherWindow(QMainWindow):
    def __init__(self, settings_path: Path | None = None) -> None:
        super().__init__()
        self.project_directory: Path = Path(__file__).resolve().parent.parent
        self.config_path: Path = self.project_directory / "config.ini"
        self.config_directory: Path = self.project_directory / "config.d"
        self.settings_path: Path = settings_path or Path(__file__).with_name("config.ini")
        self.settings: QSettings = QSettings(str(self.settings_path), QSettings.Format.IniFormat, self)

        self.setWindowTitle(self.tr("Measurement Launcher"))
        self.setWindowIcon(QIcon("lsn.svg"))
        self.resize(self._setting_int("window/width", 900), self._setting_int("window/height", 850))

        self.sample_history: list[str] = self._read_sample_history()
        self.value_histories: dict[str, list[str]] = {}
        self.config_value_inputs: dict[tuple[str, str], QComboBox] = {}
        self._loaded_sample_name: str = ""
        self.script_model: ScriptListModel = ScriptListModel(self._read_scripts(), self)

        self.sample_combo: QComboBox = QComboBox(self)
        self.sample_combo.setEditable(True)
        self.sample_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.sample_status: QLabel = QLabel(self)
        self.config_layout: QVBoxLayout = QVBoxLayout()
        self.config_widget: QWidget = QWidget(self)
        self.config_widget.setLayout(self.config_layout)
        self.config_scroll: QScrollArea = QScrollArea(self)
        self.config_scroll.setWidgetResizable(True)
        self.config_scroll.setWidget(self.config_widget)
        self.config_scroll.setMinimumHeight(150)
        self.config_scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.script_combo: ScriptComboBox = ScriptComboBox(self)
        self.script_combo.setEditable(False)
        self.script_combo.setModel(self.script_model)
        self.script_combo.setModelColumn(0)
        self.script_button: QPushButton = QPushButton(self.tr("Edit scripts…"), self)
        self.command_label: QLabel = QLabel(self)
        self.command_label.setWordWrap(True)
        self.command_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.path_warning_label: QLabel = QLabel(self)
        self.path_warning_label.setWordWrap(True)
        self.path_warning_label.setVisible(False)
        self.start_button: QPushButton = QPushButton(self.tr("Start"), self)
        self.stop_button: QPushButton = QPushButton(self.tr("Stop"), self)
        self.clear_output_button: QPushButton = QPushButton(self.tr("Clear output"), self)
        self.start_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
        self.stop_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaStop))
        self.stop_button.setEnabled(False)

        self.terminal: QPlainTextEdit = QPlainTextEdit(self)
        self.terminal.setReadOnly(True)
        self.terminal.setMaximumBlockCount(10000)
        terminal_font: QFont = QFont("monospace")
        terminal_font.setStyleHint(QFont.StyleHint.Monospace)
        self.terminal.setFont(terminal_font)
        self.terminal.setStyleSheet("QPlainTextEdit { background: #171717; color: #e6e6e6; }")
        self.terminal.setMinimumHeight(150)

        self.process: QProcess = QProcess(self)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_process_output)
        self.process.started.connect(self.process_started)
        self.process.finished.connect(self.process_finished)
        self.process.errorOccurred.connect(self.process_error)

        self._setup_layout()
        self._setup_help_menu()
        self._populate_sample_combo()
        self._connect_signals()
        self._update_script_command()
        self.load_sample(self.sample_combo.currentText(), remember=False)

    def _setup_layout(self) -> None:
        central_widget: QWidget = QWidget(self)
        main_layout: QVBoxLayout = QVBoxLayout(central_widget)

        sample_layout: QHBoxLayout = QHBoxLayout()
        sample_layout.addWidget(QLabel(self.tr("Sample name:"), central_widget))
        sample_layout.addWidget(self.sample_combo, 1)
        main_layout.addLayout(sample_layout)
        main_layout.addWidget(self.sample_status)
        main_layout.addWidget(self.config_scroll, 3)

        script_box: QGroupBox = QGroupBox(self.tr("Script"), central_widget)
        script_layout: QVBoxLayout = QVBoxLayout(script_box)
        selector_layout: QHBoxLayout = QHBoxLayout()
        selector_layout.addWidget(self.script_combo, 1)
        selector_layout.addWidget(self.script_button)
        script_layout.addLayout(selector_layout)
        path_layout: QHBoxLayout = QHBoxLayout()
        path_layout.addWidget(self.command_label, 1)
        path_layout.addWidget(self.path_warning_label)
        script_layout.addLayout(path_layout)
        button_layout: QHBoxLayout = QHBoxLayout()
        button_layout.addWidget(self.start_button)
        button_layout.addWidget(self.stop_button)
        button_layout.addWidget(self.clear_output_button)
        button_layout.addStretch()
        script_layout.addLayout(button_layout)
        main_layout.addWidget(script_box)
        main_layout.addWidget(self.terminal, 2)

        self.setCentralWidget(central_widget)

    def _setup_help_menu(self) -> None:
        help_menu = self.menuBar().addMenu(self.tr("&Help"))
        self.show_packages_action = help_menu.addAction(self.tr("Show loaded Python packages"))
        help_menu.addSeparator()
        self.about_qt_action = help_menu.addAction(
            style.standardIcon(QStyle.StandardPixmap.SP_TitleBarMenuButton)
            if (style := self.style()) is not None
            else QIcon(),
            self.tr("About &Qt…"),
        )
        self.show_packages_action.triggered.connect(self.show_loaded_packages)
        self.about_qt_action.triggered.connect(self.show_about_qt)

    def _loaded_packages_text(self) -> str:
        packages: list[str] = _loaded_package_names()
        distributions_by_package: Mapping[str, list[str]] = packages_distributions()
        package_lines: list[str] = []
        for package_name in packages:
            distributions: list[str] = distributions_by_package.get(package_name, []) or [package_name]
            versions: set[str] = set()
            for distribution_name in distributions:
                try:
                    versions.add(package_version(distribution_name))
                except PackageNotFoundError:
                    continue
            version_text: str = ", ".join(sorted(versions)) if versions else self.tr("version unknown")
            package_lines.append(f"{package_name}: {version_text}")
        return "\n".join(package_lines) if package_lines else self.tr("No non-built-in Python packages are loaded.")

    @Slot()
    def show_loaded_packages(self) -> None:
        message_box: QMessageBox = QMessageBox(self)
        message_box.setWindowTitle(self.tr("Loaded Python packages"))
        message_box.setText(self._loaded_packages_text())
        message_box.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        message_box.exec()

    @Slot()
    def show_about_qt(self) -> None:
        QMessageBox.aboutQt(self)

    def _connect_signals(self) -> None:
        self.sample_combo.lineEdit().editingFinished.connect(self.on_sample_editing_finished)
        self.sample_combo.activated.connect(lambda _value: self.load_sample(self.sample_combo.currentText()))
        self.script_combo.currentIndexChanged.connect(self._update_script_command)
        self.script_button.clicked.connect(self.edit_scripts)
        self.start_button.clicked.connect(self.start_script)
        self.stop_button.clicked.connect(self.stop_script)
        self.clear_output_button.clicked.connect(self.clear_output)

    def _setting_int(self, key: str, default: int) -> int:
        try:
            return max(1, int(self.settings.value(key, default)))
        except (TypeError, ValueError):
            return default

    def _read_sample_history(self) -> list[str]:
        value: object = self.settings.value("sampleHistory", "[]")
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                return []
        if not isinstance(value, list):
            return []
        return [str(item) for item in value if str(item).strip()]

    @staticmethod
    def _unique_history(values: list[str]) -> list[str]:
        return list(dict.fromkeys(value for value in values if value.strip()))[:30]

    def _read_scripts(self) -> list[tuple[str, str]]:
        value: object = self.settings.value("scripts", "[]")
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                return []
        if not isinstance(value, list):
            return []
        scripts: list[tuple[str, str]] = []
        for item in value:
            if isinstance(item, dict):
                name: object = item.get("name", "")
                path: object = item.get("path", item.get("command", ""))
                if isinstance(name, str) and name.strip() and isinstance(path, str) and path.strip():
                    scripts.append((name, path))
        return scripts

    def _populate_sample_combo(self) -> None:
        config_sample: str = ""
        with suppress(OSError):
            config_sample = str(read_ini_file(self.config_path).get("circuitry", {}).get("sample name") or "")
        current_sample: str = self.sample_history[0] if self.sample_history else config_sample
        available_samples: list[str] = self._available_samples()
        ordered_samples: list[str] = []
        for sample in [*self.sample_history, *available_samples, current_sample]:
            if sample and sample not in ordered_samples:
                ordered_samples.append(sample)
        self.sample_combo.addItems(ordered_samples)
        self.sample_combo.setEditText(current_sample)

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

    def _remember_sample(self, sample_name: str) -> None:
        if not sample_name.strip():
            return
        self.sample_history = [sample_name, *(sample for sample in self.sample_history if sample != sample_name)][:30]
        self.settings.setValue("sampleHistory", json.dumps(self.sample_history))
        available_samples: list[str] = self._available_samples()
        choices: list[str] = []
        for sample in [*self.sample_history, *available_samples]:
            if sample not in choices:
                choices.append(sample)
        self.sample_combo.blockSignals(True)
        self.sample_combo.clear()
        self.sample_combo.addItems(choices)
        self.sample_combo.setEditText(sample_name)
        self.sample_combo.blockSignals(False)

    @Slot()
    def on_sample_editing_finished(self) -> None:
        self.load_sample(self.sample_combo.currentText())

    @Slot()
    def load_sample(self, sample_name: str, remember: bool = True) -> None:
        sample_name = sample_name.strip()
        if not sample_name:
            return
        if remember:
            self._remember_sample(sample_name)
        status: str = ""
        try:
            configuration, sample_file_found = load_sample_configuration(
                self.config_path,
                self.config_directory,
                sample_name,
            )
            loaded_histories: dict[str, list[str]] = load_sample_value_histories(self.config_directory, sample_name)
        except (OSError, ValueError) as error:
            status = self.tr("Could not load configuration: {error}").format(error=error)
            configuration = {}
            sample_file_found = False
            loaded_histories = {}
        for history_key, history in loaded_histories.items():
            self.value_histories.setdefault(history_key, history)
        self._loaded_sample_name = sample_name
        self._render_configuration(visible_configuration(configuration))
        if not status and not sample_file_found:
            status = self.tr("No sample-specific INI file found; showing shared values only.")
        self.sample_status.setText(status)

    def _render_configuration(self, configuration: Configuration) -> None:
        while self.config_layout.count():
            item = self.config_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.config_value_inputs.clear()

        for section, values in configuration.items():
            section_box: QGroupBox = QGroupBox(section, self.config_widget)
            section_layout: QFormLayout = QFormLayout(section_box)
            for key, value in values.items():
                current_value: str = "" if value is None else value
                value_combo: QComboBox = QComboBox(section_box)
                value_combo.setEditable(True)
                value_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
                history_key: str = self._value_history_key(self._loaded_sample_name, section, key)
                previous_values: list[str] = self._unique_history(self.value_histories.get(history_key, []))
                value_combo.addItems(self._unique_history([current_value, *previous_values]))
                value_combo.setEditText(current_value)
                value_combo.setProperty("baselineValue", current_value)
                value_combo.setProperty("previousValueRecorded", False)
                value_combo.lineEdit().textEdited.connect(
                    lambda _text, sample=self._loaded_sample_name, section_name=section, key_name=key, combo=value_combo: (
                        self._remember_previous_value(sample, section_name, key_name, combo)
                    )
                )
                value_combo.lineEdit().editingFinished.connect(
                    lambda sample=self._loaded_sample_name, section_name=section, key_name=key, combo=value_combo: (
                        self._remember_value(sample, section_name, key_name, combo)
                    )
                )
                value_combo.activated.connect(
                    lambda _index, sample=self._loaded_sample_name, section_name=section, key_name=key, combo=value_combo: (
                        self._remember_value(sample, section_name, key_name, combo)
                    )
                )
                self.config_value_inputs[(section, key)] = value_combo
                section_layout.addRow(QLabel(key, section_box), value_combo)
            self.config_layout.addWidget(section_box)
        self.config_layout.addStretch()

    @staticmethod
    def _value_history_key(sample_name: str, section: str, key: str) -> str:
        return json.dumps([sample_name, section, key], ensure_ascii=False)

    def _remember_value(self, sample_name: str, section: str, key: str, combo: QComboBox) -> None:
        value: str = combo.currentText()
        combo.setProperty("baselineValue", value)
        combo.setProperty("previousValueRecorded", False)
        self._add_value_to_history(sample_name, section, key, value, combo)

    def _remember_previous_value(self, sample_name: str, section: str, key: str, combo: QComboBox) -> None:
        if combo.property("previousValueRecorded"):
            return
        combo.setProperty("previousValueRecorded", True)
        value: object = combo.property("baselineValue")
        if isinstance(value, str):
            self._add_value_to_history(sample_name, section, key, value, combo)

    def _add_value_to_history(self, sample_name: str, section: str, key: str, value: str, combo: QComboBox) -> None:
        if not value.strip():
            return
        history_key: str = self._value_history_key(sample_name, section, key)
        previous_history: list[str] = self.value_histories.get(history_key, [])
        history: list[str] = self._unique_history([value, *previous_history])
        if history == previous_history:
            return
        self.value_histories[history_key] = history

        current_text: str = combo.currentText()
        combo.blockSignals(True)
        if (line_edit := combo.lineEdit()) is not None:
            cursor_position: int = line_edit.cursorPosition()
            selection_start: int = line_edit.selectionStart()
            selection_length: int = len(line_edit.selectedText())
            line_edit.blockSignals(True)
            combo.clear()
            combo.addItems(history)
            combo.setEditText(current_text)
            if selection_start >= 0:
                line_edit.setSelection(selection_start, selection_length)
            else:
                line_edit.setCursorPosition(cursor_position)
            line_edit.blockSignals(False)
        combo.blockSignals(False)

    def _save_sample_configuration(self, sample_name: str) -> None:
        configuration: Configuration = {}
        for (section, key), combo in self.config_value_inputs.items():
            current_value: str = combo.currentText()
            configuration.setdefault(section, {})[key] = current_value

        save_sample_configuration(
            self.config_path,
            self.config_directory,
            sample_name,
            configuration,
            self.value_histories,
        )
        self.settings.remove("valueHistories")
        self.settings.sync()

        for (section, key), combo in self.config_value_inputs.items():
            current_value = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(self.value_histories.get(self._value_history_key(sample_name, section, key), []))
            combo.setEditText(current_value)
            combo.setProperty("baselineValue", current_value)
            combo.setProperty("previousValueRecorded", False)
            combo.blockSignals(False)

    def _selected_script(self) -> tuple[str, str] | None:
        row: int = self.script_combo.currentIndex()
        if row < 0:
            return None
        name: object = self.script_model.data(self.script_model.index(row, 0), Qt.ItemDataRole.DisplayRole)
        path: object = self.script_model.data(self.script_model.index(row, 1), Qt.ItemDataRole.DisplayRole)
        if isinstance(name, str) and name.strip() and isinstance(path, str) and path.strip():
            return name, path
        return None

    @Slot(int)
    def _update_script_command(self, _index: int = -1) -> None:
        selected: tuple[str, str] | None = self._selected_script()
        script_path: str = selected[1] if selected is not None else ""
        self.command_label.setText(script_path)
        if selected is not None and ScriptListModel.is_invalid_module_path(script_path):
            self.path_warning_label.setText(self.tr("Warning: directory does not contain __main__.py"))
            self.path_warning_label.setVisible(True)
        else:
            self.path_warning_label.clear()
            self.path_warning_label.setVisible(False)
        running: bool = self.process.state() != QProcess.ProcessState.NotRunning
        self.start_button.setEnabled(selected is not None and self._is_runnable_script(script_path) and not running)

    @staticmethod
    def _is_runnable_script(script_path: str) -> bool:
        path: Path = Path(script_path).expanduser()
        return (path.is_file() and path.suffix.casefold() == ".py") or (
            path.is_dir() and (path / "__main__.py").is_file()
        )

    def _set_sample_configuration_enabled(self, enabled: bool) -> None:
        self.sample_combo.setEnabled(enabled)
        self.config_scroll.setEnabled(enabled)

    @Slot()
    def edit_scripts(self) -> None:
        dialog: ScriptEditorDialog = ScriptEditorDialog(self.script_model, self.settings, self)
        dialog_result: int = dialog.exec()
        dialog.save_settings()
        if dialog_result == QDialog.DialogCode.Accepted:
            self.settings.setValue(
                "scripts",
                json.dumps([{"name": name, "path": path} for name, path in self.script_model.script_entries()]),
            )
        self.settings.sync()
        self._update_script_command()

    @Slot()
    def start_script(self) -> None:
        selected: tuple[str, str] | None = self._selected_script()
        if selected is None or self.process.state() != QProcess.ProcessState.NotRunning:
            return
        name, selected_path = selected
        script_path: Path = Path(selected_path).expanduser()
        if script_path.is_file() and script_path.suffix.casefold() == ".py":
            script_path = script_path.resolve()
            arguments: list[str] = [str(script_path)]
            working_directory: Path = self.project_directory
        elif script_path.is_dir():
            script_path = script_path.resolve()
            if not (script_path / "__main__.py").is_file():
                self._append_terminal(self.tr("The selected directory does not contain __main__.py.\n"))
                return
            arguments = ["-m", script_path.name]
            working_directory = script_path.parent
        else:
            self._append_terminal(self.tr("Select an existing Python file or a module directory.\n"))
            return

        sample_name: str = self.sample_combo.currentText().strip()
        if not sample_name:
            self._append_terminal(self.tr("Enter a sample name before starting a script.\n"))
            return
        if sample_name != self._loaded_sample_name:
            self.load_sample(sample_name)
        try:
            self._save_sample_configuration(sample_name)
        except (OSError, ValueError) as error:
            self._append_terminal(self.tr("Could not save sample configuration: {error}\n").format(error=error))
            return

        self.start_button.setEnabled(False)
        self._set_sample_configuration_enabled(False)
        self.stop_button.setEnabled(False)
        command: str = shlex.join([sys.executable, *arguments])
        self._append_terminal(f"\n$ {command}\n")
        self.process.setWorkingDirectory(str(working_directory))
        self.process.setProgram(sys.executable)
        self.process.setArguments(arguments)
        self.process.start()
        self.setWindowTitle(self.tr("Measurement Launcher — {name}").format(name=name))

    @Slot()
    def process_started(self) -> None:
        self.stop_button.setEnabled(True)

    @Slot()
    def read_process_output(self) -> None:
        output: str = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        if output:
            self._append_terminal(output)

    def _append_terminal(self, text: str) -> None:
        cursor: QTextCursor = self.terminal.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(text)
        self.terminal.setTextCursor(cursor)
        self.terminal.ensureCursorVisible()

    @Slot()
    def clear_output(self) -> None:
        self.terminal.clear()

    @Slot(int, QProcess.ExitStatus)
    def process_finished(self, return_code: int, exit_status: QProcess.ExitStatus) -> None:
        self.read_process_output()
        event: str = "finished" if exit_status == QProcess.ExitStatus.NormalExit else "crashed"
        self._append_terminal(
            self.tr("\nProcess {event} with return code {code}.\n").format(event=event, code=return_code)
        )
        self.stop_button.setEnabled(False)
        self._set_sample_configuration_enabled(True)
        self.setWindowTitle(self.tr("Measurement Launcher"))
        self._update_script_command()

    @Slot(QProcess.ProcessError)
    def process_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._append_terminal(
                self.tr("\nProcess failed to start: {error}.\n").format(error=self.process.errorString())
            )
            self.stop_button.setEnabled(False)
            self._set_sample_configuration_enabled(True)
            self.setWindowTitle(self.tr("Measurement Launcher"))
            self._update_script_command()

    @Slot()
    def stop_script(self) -> None:
        if self.process.state() == QProcess.ProcessState.NotRunning:
            return
        process_id: int = int(self.process.processId())
        try:
            interrupt_signal: int = signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT
            os.kill(process_id, interrupt_signal)
            self._append_terminal("\nInterrupt requested.\n")
        except ProcessLookupError:
            self._append_terminal("\nThe process has already exited.\n")
        except OSError as error:
            self._append_terminal(self.tr("\nCould not interrupt the process: {error}\n").format(error=error))

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.stop_script()
        self.settings.setValue("window/width", self.width())
        self.settings.setValue("window/height", self.height())
        self.settings.sync()
        event.accept()


def main() -> int:
    from qtpy import QT5

    app: QApplication = QApplication(sys.argv)
    if QT5:
        # noinspection unresolved-references
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseHighDpiPixmaps)
    window: LauncherWindow = LauncherWindow()
    window.show()
    return app.exec()
