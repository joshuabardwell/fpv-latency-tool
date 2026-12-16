"""
ui.crash_handler: the sys.excepthook that keeps an unexpected error from
closing the app without a word.

The handler is called directly with a recording stand-in for the dialog, so no
modal dialog is ever shown and sys.excepthook is only replaced where a test
says so (and is put back by monkeypatch).
"""

import sys
import threading
from pathlib import Path

import pytest
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication, QMessageBox

from ui import crash_handler
from ui.crash_handler import CrashHandler


def _exc_info(exc: BaseException):
    try:
        raise exc
    except BaseException as caught:  # noqa: BLE001 - building exc_info on purpose
        return type(caught), caught, caught.__traceback__


class _Dialog:
    """Records what the handler would have shown."""

    def __init__(self, on_show=None):
        self.calls = []
        self._on_show = on_show

    def __call__(self, summary, log_path, details):
        self.calls.append((summary, log_path, details))
        if self._on_show is not None:
            self._on_show()


@pytest.fixture
def log_file(tmp_path) -> Path:
    return tmp_path / "error.log"


class TestReporting:
    def test_the_traceback_is_logged_and_shown(self, qapp, log_file):
        dialog = _Dialog()
        handler = CrashHandler(log_file, dialog)
        handler(*_exc_info(ValueError("bad frame 12")))

        logged = log_file.read_text(encoding="utf-8")
        assert "Traceback (most recent call last)" in logged
        assert "ValueError: bad frame 12" in logged
        assert len(dialog.calls) == 1
        summary, path, details = dialog.calls[0]
        assert summary == "ValueError: bad frame 12"
        assert path == log_file
        assert "Traceback (most recent call last)" in details
        assert "_exc_info" in details

    def test_the_summary_is_one_line(self, qapp, log_file):
        dialog = _Dialog()
        CrashHandler(log_file, dialog)(*_exc_info(RuntimeError("first\nsecond\n  third")))
        assert dialog.calls[0][0] == "RuntimeError: first second third"

    def test_later_errors_are_appended_and_shown_again(self, qapp, log_file):
        dialog = _Dialog()
        handler = CrashHandler(log_file, dialog)
        handler(*_exc_info(ValueError("one")))
        handler(*_exc_info(KeyError("two")))
        logged = log_file.read_text(encoding="utf-8")
        assert "ValueError: one" in logged and "KeyError: 'two'" in logged
        assert len(dialog.calls) == 2

    def test_keyboard_interrupt_goes_to_the_default_hook(self, qapp, log_file, monkeypatch):
        seen = []
        monkeypatch.setattr(sys, "__excepthook__", lambda *info: seen.append(info[0]))
        dialog = _Dialog()
        CrashHandler(log_file, dialog)(*_exc_info(KeyboardInterrupt()))
        assert seen == [KeyboardInterrupt]
        assert dialog.calls == []
        assert not log_file.exists()

    def test_the_built_dialog_carries_summary_log_path_and_details(self, qapp, log_file):
        box = crash_handler.build_dialog("ValueError: bad", log_file, "Traceback...\nline")
        try:
            assert box.icon() == QMessageBox.Icon.Critical
            assert "ValueError: bad" in box.text()
            assert str(log_file) in box.informativeText()
            assert box.detailedText() == "Traceback...\nline"
        finally:
            box.deleteLater()

    def test_the_built_dialog_says_so_when_there_is_no_log(self, qapp):
        box = crash_handler.build_dialog("ValueError: bad", None, "tb")
        try:
            assert "could not be written" in box.informativeText()
        finally:
            box.deleteLater()


class TestNeverRaises:
    def test_a_dialog_that_fails_is_swallowed(self, qapp, log_file):
        def broken(*_args):
            raise RuntimeError("dialog exploded")

        handler = CrashHandler(log_file, broken)
        handler(*_exc_info(ValueError("original")))          # must not raise
        assert "ValueError: original" in log_file.read_text(encoding="utf-8")
        # And the next error is still reported: the open-dialog flag was reset.
        dialog = _Dialog()
        handler._show_dialog = dialog
        handler(*_exc_info(ValueError("next")))
        assert len(dialog.calls) == 1

    def test_an_unwritable_log_still_shows_the_dialog(self, qapp, tmp_path):
        dialog = _Dialog()
        handler = CrashHandler(tmp_path / "no-such-folder" / "error.log", dialog)
        handler(*_exc_info(ValueError("x")))
        assert len(dialog.calls) == 1

    def test_no_log_path_and_no_stderr(self, qapp, monkeypatch):
        """The windowed build has sys.stderr = None."""
        monkeypatch.setattr(sys, "stderr", None)
        dialog = _Dialog()
        CrashHandler(None, dialog)(*_exc_info(ValueError("x")))
        assert dialog.calls[0][1] is None

    def test_garbage_arguments_do_not_raise(self, qapp, log_file):
        CrashHandler(log_file, _Dialog())(None, None, None)

    def test_without_a_qapplication_it_logs_and_shows_nothing(self, log_file, monkeypatch):
        monkeypatch.setattr(crash_handler, "_app", lambda: None)
        dialog = _Dialog()
        handler = CrashHandler(log_file, dialog)
        handler.attach_to_gui_thread()
        handler(*_exc_info(ValueError("too early")))
        assert dialog.calls == []
        assert "ValueError: too early" in log_file.read_text(encoding="utf-8")


class TestRepeats:
    def test_errors_raised_while_the_dialog_is_open_do_not_stack_dialogs(self, qapp, log_file):
        """A timer that raises on every tick keeps firing inside the dialog's
        own event loop. That is simulated by re-entering the handler from the
        dialog call."""
        def tick_three_times():
            for _ in range(3):
                handler(*_exc_info(ValueError("every tick")))

        dialog = _Dialog(on_show=tick_three_times)
        handler = CrashHandler(log_file, dialog)
        handler(*_exc_info(ValueError("every tick")))

        assert len(dialog.calls) == 1
        logged = log_file.read_text(encoding="utf-8")
        # Logged once; the identical repeats are counted, not written again.
        assert logged.count("ValueError: every tick") == 1
        assert "3 further errors" in logged

    def test_a_flood_of_different_errors_is_capped_in_the_log(self, qapp, log_file):
        def flood():
            for i in range(crash_handler.MAX_LOGGED_WHILE_OPEN + 30):
                handler(*_exc_info(ValueError(f"distinct {i}")))

        dialog = _Dialog(on_show=flood)
        handler = CrashHandler(log_file, dialog)
        handler(*_exc_info(ValueError("first")))
        logged = log_file.read_text(encoding="utf-8")
        assert logged.count("ValueError: distinct") == crash_handler.MAX_LOGGED_WHILE_OPEN
        assert "30 further errors" in logged
        assert len(dialog.calls) == 1

    def test_a_dialog_is_shown_again_once_the_first_is_dismissed(self, qapp, log_file):
        dialog = _Dialog()
        handler = CrashHandler(log_file, dialog)
        handler(*_exc_info(ValueError("same")))
        handler(*_exc_info(ValueError("same")))
        assert len(dialog.calls) == 2


class TestWorkerThread:
    def test_an_error_on_another_thread_is_shown_on_the_gui_thread(self, qapp, qtbot, log_file):
        shown_on = []
        dialog = _Dialog(on_show=lambda: shown_on.append(threading.current_thread()))
        handler = CrashHandler(log_file, dialog)
        handler.attach_to_gui_thread()

        worker = threading.Thread(
            target=lambda: handler(*_exc_info(ValueError("in the worker"))))
        worker.start()
        worker.join()
        assert dialog.calls == []          # nothing shown from the worker itself
        qtbot.waitUntil(lambda: len(dialog.calls) == 1, timeout=3000)
        assert shown_on == [threading.main_thread()]
        assert "ValueError: in the worker" in log_file.read_text(encoding="utf-8")


class TestLogLocation:
    @pytest.fixture
    def data_dir(self, tmp_path, monkeypatch):
        monkeypatch.setattr(crash_handler, "_data_location", lambda: str(tmp_path / "data"))
        return tmp_path / "data"

    def test_the_folder_is_created_under_the_per_user_data_location(self, data_dir):
        path = crash_handler.default_log_path()
        assert path == data_dir / "fpv-latency-tool" / "error.log"
        assert path.parent.is_dir()

    def test_the_real_location_is_a_per_user_one(self):
        base = crash_handler._data_location()
        assert base and Path(base).is_absolute()

    def test_a_folder_that_cannot_be_created_means_no_log_file(self, tmp_path, monkeypatch):
        blocker = tmp_path / "a-file"
        blocker.write_text("not a folder", encoding="utf-8")
        monkeypatch.setattr(crash_handler, "_data_location", lambda: str(blocker))
        assert crash_handler.default_log_path() is None

    def test_no_data_location_means_no_log_file(self, monkeypatch):
        monkeypatch.setattr(crash_handler, "_data_location", lambda: "")
        assert crash_handler.default_log_path() is None

    def test_an_oversized_log_is_set_aside(self, data_dir):
        path = crash_handler.default_log_path()
        path.write_text("x" * (crash_handler.MAX_LOG_BYTES + 1), encoding="utf-8")
        assert crash_handler.default_log_path() == path
        assert not path.exists()
        assert path.with_name("error.log.old").exists()


class TestInstall:
    def test_install_replaces_the_hook_and_import_alone_does_not(
        self, qapp, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(crash_handler, "_data_location", lambda: str(tmp_path))
        monkeypatch.setattr(sys, "excepthook", sys.excepthook)   # restored afterwards
        assert not isinstance(sys.excepthook, CrashHandler)
        dialog = _Dialog()
        handler = crash_handler.install(dialog)
        assert sys.excepthook is handler
        assert handler.log_path == tmp_path / "fpv-latency-tool" / "error.log"

        sys.excepthook(*_exc_info(ValueError("through the hook")))
        assert len(dialog.calls) == 1
        assert "ValueError: through the hook" in handler.log_path.read_text(encoding="utf-8")

    def test_an_exception_escaping_a_slot_reaches_the_handler_and_the_app_survives(
        self, qapp, qtbot, tmp_path, monkeypatch
    ):
        """The failure this module exists for: with the default hook PyQt6
        aborts the process here."""
        monkeypatch.setattr(crash_handler, "_data_location", lambda: str(tmp_path))
        monkeypatch.setattr(sys, "excepthook", sys.excepthook)
        dialog = _Dialog()
        crash_handler.install(dialog)

        def slot():
            raise RuntimeError("escaped a slot")

        QTimer.singleShot(0, slot)
        qtbot.waitUntil(lambda: len(dialog.calls) == 1, timeout=3000)
        assert dialog.calls[0][0] == "RuntimeError: escaped a slot"
        assert QApplication.instance() is not None
