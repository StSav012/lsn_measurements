"""Qt/Tkinter-based launcher for measurement scripts."""

__all__ = ["main"]

try:
    from .main_qt import main
except (ImportError, RuntimeError):
    from .main_tk import main
