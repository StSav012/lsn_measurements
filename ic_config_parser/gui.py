from collections.abc import Iterator
from dataclasses import fields, is_dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal, get_args, get_origin, get_type_hints

from qtpy import QtCore, QtGui, QtWidgets

from ic_config_parser.editor import ConfigEditorDocument
from ic_config_parser.models import NUMBERED_SECTION_NAMES, SECTION_CLASSES, IrteconConfig

_CHECKED = QtCore.Qt.CheckState.Checked
_UNCHECKED = QtCore.Qt.CheckState.Unchecked
_USER_ROLE = QtCore.Qt.ItemDataRole.UserRole


def _type_options(value_type: object) -> tuple[object, ...]:
    if get_origin(value_type) is Literal:
        return get_args(value_type)
    args = get_args(value_type)
    if args:
        return tuple(candidate for candidate in args if candidate is not type(None))
    return (value_type,)


def _default_for_type(value_type: object) -> object:
    origin = get_origin(value_type)
    args = get_args(value_type)
    if origin is Literal:
        return args[0] if args else None
    if origin is not None and args:
        candidates = [candidate for candidate in args if candidate is not type(None)]
        if candidates:
            return _default_for_type(candidates[0])
    if isinstance(value_type, type) and issubclass(value_type, StrEnum):
        return next(iter(value_type))
    if value_type is int:
        return 0
    if value_type is float:
        return 0.0
    if value_type is str:
        return ""
    return None


def _has_value(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, list):
        return bool(value)
    if is_dataclass(value):
        return any(_has_value(getattr(value, item.name)) for item in fields(value) if item.name != "number")
    return True


def _value_editor_type(value_type: object, value: object) -> type:
    options = _type_options(value_type)
    enum_type = next(
        (candidate for candidate in options if isinstance(candidate, type) and issubclass(candidate, StrEnum)),
        None,
    )
    if enum_type is not None:
        return QtWidgets.QComboBox
    if isinstance(value, int) and not isinstance(value, bool):
        return QtWidgets.QSpinBox
    if isinstance(value, float):
        return QtWidgets.QDoubleSpinBox
    if int in options and float not in options:
        return QtWidgets.QSpinBox
    if float in options:
        return QtWidgets.QDoubleSpinBox
    if int in options:
        return QtWidgets.QSpinBox
    return QtWidgets.QLineEdit


class IrteconConfigEditor(QtWidgets.QMainWindow):
    """QtPy editor for typed Irtecon INI configuration files."""

    def __init__(
        self,
        document: ConfigEditorDocument | None = None,
        parent: QtWidgets.QWidget | None = None,
        *,
        settings: QtCore.QSettings | None = None,
    ) -> None:
        super().__init__(parent)
        self.document = document or ConfigEditorDocument(IrteconConfig())
        self.settings = settings if settings is not None else QtCore.QSettings("Irtecon", "IrteconConfigEditor")
        self._expanded_nodes = self._read_node_settings("expanded_nodes")
        self._collapsed_nodes = self._read_node_settings("collapsed_nodes")
        self._last_config_directory = self.settings.value("last_config_directory", "", type=str)
        if self.document.path is not None:
            self._remember_config_directory(self.document.path.parent)
        self._building_tree = False
        self._section_nodes: dict[str, QtWidgets.QTreeWidgetItem] = {}
        self._setup_ui()
        self._refresh_tree()

    def _read_node_settings(self, key: str) -> set[str]:
        return {str(node) for node in self.settings.value(key, [], type=list)}

    @staticmethod
    def _tree_node_key(item: QtWidgets.QTreeWidgetItem) -> str | None:
        data = item.data(0, _USER_ROLE) or {}
        if data.get("kind") == "family":
            return f"family:{data['family']}"
        if data.get("kind") == "section":
            return f"section:{data['name']}"
        return None

    def _set_node_expansion(self, key: str, expanded: bool) -> None:
        if expanded:
            self._expanded_nodes.add(key)
            self._collapsed_nodes.discard(key)
        else:
            self._collapsed_nodes.add(key)
            self._expanded_nodes.discard(key)
        self.settings.setValue("expanded_nodes", sorted(self._expanded_nodes))
        self.settings.setValue("collapsed_nodes", sorted(self._collapsed_nodes))
        self.settings.sync()

    def _on_item_expansion_changed(self, item: QtWidgets.QTreeWidgetItem) -> None:
        if self._building_tree:
            return
        key = self._tree_node_key(item)
        if key is not None:
            self._set_node_expansion(key, item.isExpanded())

    def _tree_items(self) -> Iterator[QtWidgets.QTreeWidgetItem]:
        def descendants(item: QtWidgets.QTreeWidgetItem) -> Iterator[QtWidgets.QTreeWidgetItem]:
            yield item
            for child_index in range(item.childCount()):
                yield from descendants(item.child(child_index))

        for top_level_index in range(self.tree.topLevelItemCount()):
            item = self.tree.topLevelItem(top_level_index)
            if item is not None:
                yield from descendants(item)

    def _remember_tree_expansion(self) -> None:
        for item in self._tree_items():
            key = self._tree_node_key(item)
            if key is not None:
                if item.isExpanded():
                    self._expanded_nodes.add(key)
                    self._collapsed_nodes.discard(key)
                else:
                    self._collapsed_nodes.add(key)
                    self._expanded_nodes.discard(key)
        self.settings.setValue("expanded_nodes", sorted(self._expanded_nodes))
        self.settings.setValue("collapsed_nodes", sorted(self._collapsed_nodes))
        self.settings.sync()

    def _remember_config_directory(self, directory: Path) -> None:
        self._last_config_directory = str(directory.expanduser().resolve())
        self.settings.setValue("last_config_directory", self._last_config_directory)
        self.settings.sync()

    def _initial_open_path(self) -> str:
        if self.document.path is not None:
            return str(self.document.path.parent)
        return self._last_config_directory

    def _initial_save_path(self) -> str:
        if self.document.path is not None:
            return str(self.document.path)
        return self._last_config_directory

    def _setup_ui(self) -> None:
        self.setWindowTitle("Irtecon INI Editor")
        self.resize(1100, 760)
        self.tree = QtWidgets.QTreeWidget(self)
        self.tree.setColumnCount(2)
        self.tree.setHeaderLabels(["Section / parameter", "Value"])
        self.tree.setColumnWidth(0, 360)
        self.tree.itemChanged.connect(self._on_item_changed)
        self.tree.itemExpanded.connect(self._on_item_expansion_changed)
        self.tree.itemCollapsed.connect(self._on_item_expansion_changed)
        self.setCentralWidget(self.tree)

        file_toolbar = QtWidgets.QToolBar("File", self)
        self.addToolBar(file_toolbar)
        self._add_action(file_toolbar, "Open", self.open_file)
        self._add_action(file_toolbar, "Save As", self.save_as)
        self._add_action(file_toolbar, "Revert / Reload", self.reload_file)
        file_toolbar.addSeparator()
        self._add_action(file_toolbar, "About Qt", lambda: QtWidgets.QMessageBox.aboutQt(self))

        section_toolbar = QtWidgets.QToolBar("Sections and values", self)
        self.addToolBar(section_toolbar)
        self.section_family = QtWidgets.QComboBox(self)
        self.section_family.addItems(sorted(NUMBERED_SECTION_NAMES))
        self.section_family.setToolTip("Numbered section family to add")
        section_toolbar.addWidget(self.section_family)
        self._add_action(section_toolbar, "Add section", self.add_section)
        self.remove_section_action = self._add_action(section_toolbar, "Remove section", self.remove_section)
        self.move_up_action = self._add_action(section_toolbar, "Move up", lambda: self.move_selected_section(-1))
        self.move_down_action = self._add_action(section_toolbar, "Move down", lambda: self.move_selected_section(1))
        section_toolbar.addSeparator()
        self.add_value_action = self._add_action(section_toolbar, "Add value", self.add_value)
        self.remove_value_action = self._add_action(section_toolbar, "Remove value", self.remove_value)
        self.tree.currentItemChanged.connect(self._update_action_states)
        self._update_action_states()

    @staticmethod
    def _add_action(toolbar: QtWidgets.QToolBar, text: str, callback: object) -> QtWidgets.QAction:
        action = QtGui.QAction(text, toolbar)
        action.triggered.connect(callback)
        toolbar.addAction(action)
        return action

    def _refresh_tree(self, select_section: str | None = None) -> None:
        self._building_tree = True
        self._remember_tree_expansion()
        self.tree.clear()
        self._section_nodes.clear()
        for family in SECTION_CLASSES:
            if family in NUMBERED_SECTION_NAMES:
                group = QtWidgets.QTreeWidgetItem([family, ""])
                group.setData(0, _USER_ROLE, {"kind": "family", "family": family})
                self.tree.addTopLevelItem(group)
                for section in getattr(self.document.config, family):
                    name = f"{family}{section.number}"
                    self._add_section_node(group, name, section, family)
            else:
                section = getattr(self.document.config, family)
                self._add_section_node(self.tree, family, section, None)
        self.tree.expandToDepth(1)
        for item in self._tree_items():
            key = self._tree_node_key(item)
            if key in self._expanded_nodes:
                item.setExpanded(True)
            elif key in self._collapsed_nodes:
                item.setExpanded(False)
        self._building_tree = False
        if select_section is not None and select_section in self._section_nodes:
            self.tree.setCurrentItem(self._section_nodes[select_section])
        self._update_action_states()

    def _add_section_node(
        self,
        parent: QtWidgets.QTreeWidget | QtWidgets.QTreeWidgetItem,
        section_name: str,
        section: object,
        family: str | None,
    ) -> None:
        item = QtWidgets.QTreeWidgetItem([f"[{section_name}]", ""])
        self._make_checkable(item, section_name in self.document.checked_sections)
        item.setData(
            0,
            _USER_ROLE,
            {"kind": "section", "name": section_name, "family": family, "number": getattr(section, "number", None)},
        )
        parent.addTopLevelItem(item) if isinstance(parent, QtWidgets.QTreeWidget) else parent.addChild(item)
        self._section_nodes[section_name] = item
        if family is not None:
            number = QtWidgets.QSpinBox(self.tree)
            number.setRange(1, max(1, len(getattr(self.document.config, family))))
            number.setValue(section.number)
            number.setToolTip("Section number (reorders this section and updates references)")
            number.valueChanged.connect(
                lambda value, section_family=family, old_number=section.number: self._renumber_section(
                    section_family, old_number, value
                )
            )
            self.tree.setItemWidget(item, 1, number)
        self._add_object_fields(
            item, section, section_name, family is not None, section_name in self.document.checked_sections
        )

    @staticmethod
    def _make_checkable(item: QtWidgets.QTreeWidgetItem, checked: bool, enabled: bool = True) -> None:
        item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable | QtCore.Qt.ItemFlag.ItemIsEnabled)
        item.setCheckState(0, _CHECKED if checked else _UNCHECKED)
        item.setDisabled(not enabled)

    def _add_object_fields(
        self,
        parent: QtWidgets.QTreeWidgetItem,
        value: object,
        section_name: str,
        root_section: bool,
        enabled: bool,
    ) -> None:
        if not is_dataclass(value):
            return
        hints = get_type_hints(type(value))
        for model_field in fields(value):
            if model_field.name.startswith("_") or (root_section and model_field.name == "number"):
                continue
            self._add_field_node(parent, value, model_field.name, hints[model_field.name], section_name, enabled)

    def _add_field_node(
        self,
        parent: QtWidgets.QTreeWidgetItem,
        owner: object,
        field_name: str,
        field_type: object,
        section_name: str,
        enabled: bool,
    ) -> None:
        value = getattr(owner, field_name)
        display_name = (
            next(
                (item.metadata.get("ini_key") for item in fields(owner) if item.name == field_name),
                None,
            )
            or field_name
        )
        item = QtWidgets.QTreeWidgetItem([display_name, ""])
        self._make_checkable(item, bool(value) if isinstance(value, list) else value is not None, enabled)
        origin = get_origin(field_type)
        if origin is list:
            item.setData(0, _USER_ROLE, {"kind": "list", "owner": owner, "field": field_name, "type": field_type})
            item.setText(1, f"{len(value)} item(s)")
            parent.addChild(item)
            item_type = get_args(field_type)[0]
            index_start = next(
                (
                    model_field.metadata.get("ini_index_start", 1)
                    for model_field in fields(owner)
                    if model_field.name == field_name
                ),
                1,
            )
            for index, list_value in enumerate(value, start=index_start):
                self._add_list_item_node(item, owner, field_name, item_type, list_value, index, section_name, enabled)
            return
        if is_dataclass_type(field_type):
            item.setData(0, _USER_ROLE, {"kind": "nested", "owner": owner, "field": field_name})
            parent.addChild(item)
            self._add_object_fields(item, value, section_name, False, enabled and value is not None)
            return
        item.setData(0, _USER_ROLE, {"kind": "scalar", "owner": owner, "field": field_name, "type": field_type})
        parent.addChild(item)
        widget = self._create_value_editor(field_type, value, lambda new_value: setattr(owner, field_name, new_value))
        widget.setEnabled(enabled and value is not None)
        self.tree.setItemWidget(item, 1, widget)

    def _add_list_item_node(
        self,
        parent: QtWidgets.QTreeWidgetItem,
        owner: object,
        field_name: str,
        item_type: object,
        value: object,
        index: int,
        section_name: str,
        enabled: bool,
    ) -> None:
        item = QtWidgets.QTreeWidgetItem([f"{field_name}[{index}]", ""])
        self._make_checkable(item, value is not None if not is_dataclass(value) else True, enabled)
        values = getattr(owner, field_name)
        item.setData(
            0,
            _USER_ROLE,
            {
                "kind": "list_item",
                "owner": owner,
                "field": field_name,
                "index": index - self._list_index_start(owner, field_name),
                "type": item_type,
            },
        )
        parent.addChild(item)
        if is_dataclass(value):
            self._add_object_fields(item, value, section_name, False, enabled)
        else:
            widget = self._create_value_editor(
                item_type,
                value,
                lambda new_value, item_values=values, item_index=index - self._list_index_start(owner, field_name): (
                    item_values.__setitem__(item_index, new_value)
                ),
            )
            widget.setEnabled(enabled and value is not None)
            self.tree.setItemWidget(item, 1, widget)

    @staticmethod
    def _list_index_start(owner: object, field_name: str) -> int:
        return next(
            (item.metadata.get("ini_index_start", 1) for item in fields(owner) if item.name == field_name),
            1,
        )

    @staticmethod
    def _create_value_editor(value_type: object, value: object, setter: object) -> QtWidgets.QWidget:
        editor_type = _value_editor_type(value_type, value)
        if editor_type is QtWidgets.QComboBox:
            combo = QtWidgets.QComboBox()
            enum_type = next(
                candidate
                for candidate in _type_options(value_type)
                if isinstance(candidate, type) and issubclass(candidate, StrEnum)
            )
            members = list(enum_type)
            combo.addItems([member.value for member in members])
            if value is not None:
                combo.setCurrentIndex(next((index for index, member in enumerate(members) if member == value), 0))
            combo.currentIndexChanged.connect(lambda index: setter(members[index]) if index >= 0 else None)
            return combo
        if editor_type is QtWidgets.QSpinBox:
            spin = QtWidgets.QSpinBox()
            spin.setRange(-2_147_483_648, 2_147_483_647)
            if get_origin(value_type) is Literal:
                choices = [int(choice) for choice in get_args(value_type)]
                spin.setRange(min(choices), max(choices))
            spin.setValue(int(value) if value is not None else int(_default_for_type(value_type) or 0))
            spin.valueChanged.connect(setter)
            return spin
        if editor_type is QtWidgets.QDoubleSpinBox:
            spin = QtWidgets.QDoubleSpinBox()
            spin.setDecimals(12)
            spin.setRange(-1e100, 1e100)
            spin.setValue(float(value) if value is not None else float(_default_for_type(value_type) or 0.0))
            spin.valueChanged.connect(setter)
            return spin
        line = QtWidgets.QLineEdit("" if value is None else str(value))
        line.textChanged.connect(setter)
        return line

    def _on_item_changed(self, item: QtWidgets.QTreeWidgetItem, column: int) -> None:
        if self._building_tree or column != 0:
            return
        data = item.data(0, _USER_ROLE) or {}
        checked = item.checkState(0) == _CHECKED
        kind = data.get("kind")
        if kind == "section":
            self.document.set_section_checked(data["name"], checked)
            self._refresh_tree(data["name"])
        elif kind == "scalar" or kind == "list":
            self.document.set_value_checked(data["owner"], data["field"], checked)
            self._refresh_tree()
        elif kind == "list_item" and not checked:
            self.document.remove_list_item(data["owner"], data["field"], data["index"])
            self._refresh_tree()

    def _renumber_section(self, family: str, old_number: int, new_number: int) -> None:
        if old_number == new_number:
            return
        self.document.move_section(family, old_number, new_number)
        self._refresh_tree(f"{family}{new_number}")

    def add_section(self) -> None:
        family = self.section_family.currentText()
        name = self.document.add_section(family)
        self._refresh_tree(name)

    def remove_section(self) -> None:
        item = self.tree.currentItem()
        data = item.data(0, _USER_ROLE) if item is not None else None
        if not data or data.get("kind") != "section" or not data.get("family"):
            return
        section_name = data["name"]
        message = f"Remove [{section_name}]?"
        if data["family"] == "Device":
            message += " Channels that depend on this device will also be removed."
        answer = QtWidgets.QMessageBox.question(
            self,
            "Remove section",
            message,
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        self.document.remove_section(section_name)
        self._refresh_tree()

    def move_selected_section(self, delta: int) -> None:
        item = self.tree.currentItem()
        data = item.data(0, _USER_ROLE) if item is not None else None
        if not data or data.get("kind") != "section" or not data.get("family"):
            return
        new_number = data["number"] + delta
        self._renumber_section(data["family"], data["number"], new_number)

    def add_value(self) -> None:
        item = self.tree.currentItem()
        data = item.data(0, _USER_ROLE) if item is not None else None
        if not data:
            return
        if data.get("kind") == "list" or data.get("kind") == "list_item":
            owner, field_name = data["owner"], data["field"]
        else:
            return
        self.document.add_list_item(owner, field_name)
        self._refresh_tree()

    def remove_value(self) -> None:
        item = self.tree.currentItem()
        data = item.data(0, _USER_ROLE) if item is not None else None
        if not data or data.get("kind") != "list_item":
            return
        self.document.remove_list_item(data["owner"], data["field"], data["index"])
        self._refresh_tree()

    def _update_action_states(self, *_args: object) -> None:
        item = self.tree.currentItem() if hasattr(self, "tree") else None
        data = item.data(0, _USER_ROLE) if item is not None else None
        is_section = bool(data and data.get("kind") == "section" and data.get("family"))
        self.remove_section_action.setEnabled(is_section)
        self.move_up_action.setEnabled(is_section and data["number"] > 1)
        count = len(getattr(self.document.config, data["family"])) if is_section else 0
        self.move_down_action.setEnabled(is_section and data["number"] < count)
        self.add_value_action.setEnabled(bool(data and data.get("kind") in {"list", "list_item"}))
        self.remove_value_action.setEnabled(bool(data and data.get("kind") == "list_item"))

    def open_file(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open INI configuration",
            self._initial_open_path(),
            "INI files (*.ini);;All files (*)",
        )
        if not path:
            return
        self._remember_config_directory(Path(path).parent)
        try:
            self.document = ConfigEditorDocument.from_file(path)
        except Exception as error:
            QtWidgets.QMessageBox.critical(self, "Unable to open configuration", str(error))
            return
        self._set_title()
        self._refresh_tree()

    def save_as(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save INI configuration as",
            self._initial_save_path(),
            "INI files (*.ini);;All files (*)",
        )
        if not path:
            return
        destination = Path(path)
        self._remember_config_directory(destination.parent)
        if destination.exists():
            answer = QtWidgets.QMessageBox.question(
                self,
                "Overwrite file?",
                f"{destination} already exists. Overwrite it?",
                QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.No,
            )
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return
        try:
            self.document.to_config().write_ini(destination)
            self.document = ConfigEditorDocument.from_file(destination)
        except Exception as error:
            QtWidgets.QMessageBox.critical(self, "Unable to save configuration", str(error))
            return
        self._set_title()
        self._refresh_tree()

    def reload_file(self) -> None:
        if self.document.path is None:
            QtWidgets.QMessageBox.information(self, "Reload configuration", "Open a file before reloading it.")
            return
        answer = QtWidgets.QMessageBox.question(
            self,
            "Reload configuration?",
            "Reload the current file and discard all editor changes?",
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        try:
            self.document = ConfigEditorDocument.from_file(self.document.path)
        except Exception as error:
            QtWidgets.QMessageBox.critical(self, "Unable to reload configuration", str(error))
            return
        self._set_title()
        self._refresh_tree()

    def _set_title(self) -> None:
        self.setWindowTitle(
            f"Irtecon INI Editor — {self.document.path}" if self.document.path else "Irtecon INI Editor"
        )

def is_dataclass_type(value_type: object) -> bool:
    return isinstance(value_type, type) and is_dataclass(value_type)


def main() -> int:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = IrteconConfigEditor()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
