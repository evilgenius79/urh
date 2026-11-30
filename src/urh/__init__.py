import os

if os.environ.get("URH_QT_STANDIN") == "1":
    # The command line interface runs without PyQt6 (see urh/cli/qt_standin.py)
    # and this is a process that it started for a device
    from urh.cli import qt_standin

    qt_standin.install_if_needed()
