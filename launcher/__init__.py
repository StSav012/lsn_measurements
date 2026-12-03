"""Qt/Tkinter-based launcher for measurement scripts."""

__all__ = ["main"]

import sys

backend_options: list[str] = [option for option in sys.argv[1:] if option in ("-qt", "-tk")]
if len(backend_options) > 1:
    raise SystemExit("Choose only one launcher backend: -qt or -tk.")

if backend_options:
    remaining_arguments: list[str] = [argument for argument in sys.argv[1:] if argument not in ("-qt", "-tk")]
    sys.argv[:] = [sys.argv[0], *remaining_arguments]
    if backend_options[0] == "-qt":
        from .main_qt import main
    else:
        from .main_tk import main
else:
    try:
        from .main_qt import main
    except (ImportError, RuntimeError):
        from .main_tk import main
