"""
Last-resort handler for exceptions nothing else caught.

PyQt6 aborts the process when a Python exception escapes a slot and
sys.excepthook is still the default one, and the packaged build has no console
(main.spec: console=False), so without this an unexpected error anywhere makes
the window vanish with no message. `install()` replaces sys.excepthook with a
CrashHandler that writes the traceback to a per-user log file, shows one dialog
naming the error and the log, and lets the app keep running.

Installed from main() only, never at import, so importing the UI (as the tests
do) leaves sys.excepthook alone.
"""

import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path
from typing import Callable

from PyQt6.QtCore import QObject, QStandardPaths, QThread, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import QApplication, QMessageBox

LOG_DIR_NAME = "fpv-latency-tool"
LOG_FILE_NAME = "error.log"
# The log is appended to on every unexpected error and never read by the app.
# Past this size the previous one is kept as error.log.old and a new one begun.
MAX_LOG_BYTES = 512 * 1024
# Distinct errors logged while one dialog is waiting to be dismissed.
MAX_LOGGED_WHILE_OPEN = 20

ShowDialog = Callable[[str, "Path | None", str], None]


def _app() -> QApplication | None:
    return QApplication.instance()


def _data_location() -> str:
    return QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.GenericDataLocation
    )


def default_log_path() -> Path | None:
    """<per-user data folder>/fpv-latency-tool/error.log, creating the folder.
    None if there is no such folder or it cannot be created; the handler then
    reports to stderr and the dialog only.

    GenericDataLocation plus a fixed folder name, rather than AppDataLocation,
    so the path does not depend on the application name Qt derives from the
    executable (python.exe from source, fpv-latency-tool.exe when packaged)."""
    try:
        base = _data_location()
        if not base:
            return None
        folder = Path(base) / LOG_DIR_NAME
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / LOG_FILE_NAME
        try:
            if path.stat().st_size > MAX_LOG_BYTES:
                path.replace(path.with_name(LOG_FILE_NAME + ".old"))
        except OSError:
            pass  # no log yet, or it cannot be rotated: append to what is there
        return path
    except Exception:
        return None


def build_dialog(summary: str, log_path: Path | None, details: str) -> QMessageBox:
    """The dialog, not yet shown. Separate from show_dialog so its contents can
    be checked without blocking on a modal event loop."""
    box = QMessageBox(QApplication.activeWindow())
    box.setIcon(QMessageBox.Icon.Critical)
    box.setWindowTitle("Unexpected Error")
    box.setText(f"An unexpected error occurred:\n{summary}")
    where = (
        f"The details were written to:\n{log_path}"
        if log_path is not None
        else "The details could not be written to a log file; see Show Details."
    )
    box.setInformativeText(
        "The program is still running, but what is on screen may no longer "
        "match the footage. If anything looks wrong, reopen the clip and "
        f"analyze it again.\n\n{where}"
    )
    box.setDetailedText(details)
    box.setStandardButtons(QMessageBox.StandardButton.Ok)
    return box


def show_dialog(summary: str, log_path: Path | None, details: str) -> None:
    build_dialog(summary, log_path, details).exec()


class _GuiThreadRelay(QObject):
    """Carries a report from a worker thread to the GUI thread. A dialog may
    only be created on the GUI thread, and an exception escaping a QThread's
    run() reaches sys.excepthook on that worker thread."""

    report = pyqtSignal(str, str)

    def __init__(self, handler: "CrashHandler"):
        super().__init__()
        self._handler = handler
        self.report.connect(self._deliver)

    @pyqtSlot(str, str)
    def _deliver(self, summary: str, details: str) -> None:
        self._handler._present(summary, details)


class CrashHandler:
    """Callable with the sys.excepthook signature. It never raises: a failure
    while reporting is swallowed, because an exception raised from the
    excepthook would bring back the silent abort this exists to prevent."""

    def __init__(
        self,
        log_path: Path | None,
        show_dialog: ShowDialog = show_dialog,
    ):
        self.log_path = log_path
        self._show_dialog = show_dialog
        self._dialog_open = False
        self._lock = threading.Lock()
        # While a dialog is open, a repeat of the most recent error (one per
        # timer tick, say) is counted here instead of being logged again.
        self._last_details: str | None = None
        self._repeats = 0
        self._logged_while_open = 0
        self._relay: _GuiThreadRelay | None = None

    def attach_to_gui_thread(self) -> None:
        """Enable reporting from worker threads. Call on the GUI thread, once a
        QApplication exists; without it a worker-thread error is logged but
        gets no dialog."""
        if self._relay is None and _app() is not None:
            self._relay = _GuiThreadRelay(self)

    def __call__(self, exc_type, exc, tb) -> None:
        try:
            if issubclass(exc_type, KeyboardInterrupt):
                sys.__excepthook__(exc_type, exc, tb)
                return
            details = "".join(traceback.format_exception(exc_type, exc, tb))
            summary = self._summary(exc_type, exc)
            with self._lock:
                # Not logged again: a repeat of the error on show, or anything
                # past the cap (two errors alternating every tick would
                # otherwise fill the disk behind an unanswered dialog).
                suppressed = self._dialog_open and (
                    details == self._last_details
                    or self._logged_while_open >= MAX_LOGGED_WHILE_OPEN
                )
                if suppressed:
                    self._repeats += 1
                else:
                    self._last_details = details
                    if self._dialog_open:
                        self._logged_while_open += 1
            if suppressed:
                return
            self._record(details)
            self._notify(summary, details)
        except BaseException:
            pass

    @staticmethod
    def _summary(exc_type, exc) -> str:
        text = " ".join(str(exc).split())
        line = f"{exc_type.__name__}: {text}" if text else exc_type.__name__
        return line if len(line) <= 300 else line[:297] + "..."

    def _record(self, details: str) -> None:
        stamp = datetime.now().isoformat(sep=" ", timespec="seconds")
        self._write(f"--- {stamp} ---\n{details}\n")

    def _write(self, text: str) -> None:
        # sys.stderr is None in the windowed build.
        try:
            if sys.stderr is not None:
                sys.stderr.write(text)
                sys.stderr.flush()
        except Exception:
            pass
        if self.log_path is None:
            return
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(text)
        except Exception:
            pass

    def _notify(self, summary: str, details: str) -> None:
        app = _app()
        if app is None:
            return  # nothing to show a dialog with; the log and stderr have it
        if QThread.currentThread() == app.thread():
            self._present(summary, details)
        elif self._relay is not None:
            self._relay.report.emit(summary, details)

    def _present(self, summary: str, details: str) -> None:
        """GUI thread only. One dialog at a time: the dialog runs its own event
        loop, so a timer that raises on every tick re-enters here while the
        first dialog is still up, and each of those would otherwise stack
        another modal dialog on top."""
        try:
            with self._lock:
                if self._dialog_open:
                    return
                self._dialog_open = True
            try:
                self._show_dialog(summary, self.log_path, details)
            finally:
                with self._lock:
                    self._dialog_open = False
                    repeats, self._repeats = self._repeats, 0
                    self._last_details = None
                    self._logged_while_open = 0
                if repeats:
                    self._write(
                        f"({repeats} further error{'' if repeats == 1 else 's'} "
                        "while the dialog was open, repeats of the above or "
                        "past the logging cap, not logged)\n\n"
                    )
        except BaseException:
            pass


def install(show_dialog: ShowDialog = show_dialog) -> CrashHandler:
    """Make a CrashHandler the process's sys.excepthook and return it."""
    handler = CrashHandler(default_log_path(), show_dialog)
    handler.attach_to_gui_thread()
    sys.excepthook = handler
    return handler
