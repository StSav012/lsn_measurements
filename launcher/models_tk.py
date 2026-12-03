from collections.abc import Sequence
from pathlib import Path


class ScriptListModel:
    def __init__(self, scripts: Sequence[tuple[str, str]] = ()) -> None:
        self._rows: list[list[str]] = [[name, path] for name, path in scripts if name.strip() and path.strip()]
        self._rows.append(["", ""])
        self._edit_snapshot: list[list[str]] | None = None

    @property
    def rows(self) -> list[list[str]]:
        return [row.copy() for row in self._rows]

    def row_count(self) -> int:
        return len(self._rows)

    def cell(self, row: int, column: int) -> str:
        if not (0 <= row < len(self._rows) and 0 <= column < 2):
            return ""
        return self._rows[row][column]

    def set_cell(self, row: int, column: int, value: str) -> bool:
        if not (0 <= row < len(self._rows) and 0 <= column < 2):
            return False
        self._rows[row][column] = value.strip()
        self._ensure_placeholder()
        return True

    def _ensure_placeholder(self) -> None:
        while len(self._rows) > 1 and not any(cell.strip() for cell in self._rows[-1]):
            if not any(cell.strip() for cell in self._rows[-2]):
                self._rows.pop(-2)
            else:
                break
        if not self._rows or any(cell.strip() for cell in self._rows[-1]):
            self._rows.append(["", ""])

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
        self._rows = [row for row in self._rows if len(row) == 2 and row[0].strip() and row[1].strip()]
        self._rows.append(["", ""])
        self._edit_snapshot = None

    def cancel_edit(self) -> None:
        if self._edit_snapshot is not None:
            self._rows = self._edit_snapshot
            self._edit_snapshot = None

    def remove_rows(self, rows: Sequence[int]) -> None:
        for row in sorted(set(rows), reverse=True):
            if 0 <= row < len(self._rows):
                del self._rows[row]
        self._ensure_placeholder()

    def move_script(self, source_row: int, destination_row: int) -> bool:
        last_script_row: int = len(self._rows) - 2
        if not (0 <= source_row <= last_script_row and 0 <= destination_row <= last_script_row):
            return False
        if source_row != destination_row:
            script: list[str] = self._rows.pop(source_row)
            self._rows.insert(destination_row, script)
        return True
