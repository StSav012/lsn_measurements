from qtpy.QtWidgets import (
    QGridLayout,
    QLabel,
    QWidget,
)

__all__ = ["GridFormLayout"]


# noinspection pep8-naming
class GridFormLayout(QGridLayout):
    def addRow(self, label: str | QWidget, *widgets: QWidget) -> None:
        if isinstance(label, str):
            label = QLabel(label)
        row_count: int = self.rowCount()
        self.addWidget(label, row_count, 0)
        for column, widget in enumerate(widgets, start=1):
            self.addWidget(widget, row_count, column)
        self.setColumnStretch(0, 0)
        for column in range(1, self.columnCount()):
            self.setColumnStretch(column, 1)
