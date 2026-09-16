if __name__ == "__main__":
    import sys

    from qtpy import QT5
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QApplication

    from . import App

    app: QApplication = QApplication(sys.argv)
    if QT5:
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseHighDpiPixmaps)
    window: App = App()
    window.show()
    app.exec()
