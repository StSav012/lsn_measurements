from collections.abc import Sequence
from pathlib import Path

from qtpy.QtCore import QAbstractTableModel, QModelIndex, QObject, Qt
from qtpy.QtWidgets import QApplication, QStyle

_invalid_index: QModelIndex = QModelIndex()


class ScriptListModel(QAbstractTableModel):
    def __init__(self, scripts: Sequence[tuple[str, str]] = (), parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.headers: tuple[str, str] = self.tr("Name"), self.tr("Python file or directory")
        self._rows: list[list[str]] = [[name, path] for name, path in scripts if name.strip() and path.strip()]
        self._rows.append(["", ""])
        self._edit_snapshot: list[list[str]] | None = None

    def rowCount(self, parent: QModelIndex = _invalid_index) -> int:
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent: QModelIndex = _invalid_index) -> int:
        return 0 if parent.isValid() else len(self.headers)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> object | None:
        if (
            not index.isValid()
            or not (0 <= index.row() < len(self._rows))
            or not (0 <= index.column() < len(self.headers))
        ):
            return None
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            return self._rows[index.row()][index.column()]
        path: str = self._rows[index.row()][1]
        if index.column() == 1 and role == Qt.ItemDataRole.ToolTipRole and self.is_invalid_module_path(path):
            return self.tr("Directory does not contain __main__.py")
        if (
            index.column() == 1
            and role == Qt.ItemDataRole.DecorationRole
            and self.is_invalid_module_path(path)
            and isinstance((application := QApplication.instance()), QApplication)
            and (style := application.style()) is not None
        ):
            return style.standardIcon(QStyle.StandardPixmap.SP_MessageBoxWarning)
        return None

    def setData(self, index: QModelIndex, value: object, role: int = Qt.ItemDataRole.EditRole) -> bool:
        if (
            role != Qt.ItemDataRole.EditRole
            or not index.isValid()
            or index.column() not in (0, 1)
            or not 0 <= index.row() < len(self._rows)
        ):
            return False

        self._rows[index.row()][index.column()] = "" if value is None else str(value)
        if index.row() == len(self._rows) - 1 and any(cell.strip() for cell in self._rows[index.row()]):
            self.beginInsertRows(QModelIndex(), len(self._rows), len(self._rows))
            self._rows.append(["", ""])
            self.endInsertRows()
        self.dataChanged.emit(index, index, [Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole])
        return True

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        return super().flags(index) | Qt.ItemFlag.ItemIsEditable

    def headerData(
        self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole
    ) -> str | None:
        if (
            role == Qt.ItemDataRole.DisplayRole
            and orientation == Qt.Orientation.Horizontal
            and 0 <= section < len(self.headers)
        ):
            return self.headers[section]
        return None

    def script_entries(self) -> list[tuple[str, str]]:
        return [(name, path) for name, path in self._rows if name.strip() and path.strip()]

    @staticmethod
    def is_invalid_module_path(path: str) -> bool:
        if not path.strip():
            return False
        directory: Path = Path(path).expanduser()
        return directory.is_dir() and not (directory / "__main__.py").is_file()

    def begin_edit(self) -> None:
        self._edit_snapshot = [row.copy() for row in self._rows]

    def commit_edit(self) -> None:
        self.beginResetModel()
        self._rows = [row for row in self._rows if len(row) == 2 and row[0].strip() and row[1].strip()]
        self._rows.append(["", ""])
        self._edit_snapshot = None
        self.endResetModel()

    def cancel_edit(self) -> None:
        if self._edit_snapshot is None:
            return
        self.beginResetModel()
        self._rows = self._edit_snapshot
        self._edit_snapshot = None
        self.endResetModel()

    def removeRows(self, row: int, count: int, parent: QModelIndex = _invalid_index) -> bool:
        if parent.isValid() or row < 0 or count < 1 or row + count > len(self._rows):
            return False
        self.beginResetModel()
        del self._rows[row : row + count]
        if not self._rows:
            self._rows.append(["", ""])
        self.endResetModel()
        return True

    def move_script(self, source_row: int, destination_row: int) -> bool:
        last_script_row: int = len(self._rows) - 2
        if not (0 <= source_row <= last_script_row and 0 <= destination_row <= last_script_row):
            return False
        if source_row == destination_row:
            return True
        destination_child: int = destination_row if destination_row < source_row else destination_row + 1
        if not self.beginMoveRows(QModelIndex(), source_row, source_row, QModelIndex(), destination_child):
            return False
        script: list[str] = self._rows.pop(source_row)
        self._rows.insert(destination_row, script)
        self.endMoveRows()
        return True
