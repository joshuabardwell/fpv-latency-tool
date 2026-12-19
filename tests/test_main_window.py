"""
MainWindow integration tests against the synthetic clip (see conftest).

Extraction runs the real QThread; tests wait for the built-in
QThread.finished cleanup slot to clear MainWindow._extractor.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
from PyQt6.QtGui import QDragEnterEvent, QDropEvent

from core.analysis import W_NO_READING, Measurement, Point
from core.manual import ManualEdit
from core.roi import ROI
from core.session import (SIDECAR_VERSION, backup_path_for, belongs_to,
                          load_session, sidecar_path_for)
from tests.conftest import (SYNTH_LATENCY, SYNTH_ORIG_RISE, SYNTH_W, SYNTH_H,
                            series_from_mean, sidecar_0_2_text)
from ui import crash_handler
from ui.main_window import (COL_DISP_FIRST, COL_ORIG_FIRST, MESSAGE_COLORS,
                            MESSAGE_HOLD_S, SUMMARY_METRICS, WARNING_TEXT,
                            MainWindow, _existing_file, main)

ROI_ORIG = ROI(2, 2, SYNTH_W // 2 - 4, SYNTH_H - 4)
ROI_DISP = ROI(SYNTH_W // 2 + 2, 2, SYNTH_W // 2 - 4, SYNTH_H - 4)


@pytest.fixture
def window(qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    return w


@pytest.fixture
def loaded(window, synth_video):
    window.open_file(synth_video)
    window.frame_view.set_roi("original", ROI_ORIG)
    window.frame_view.set_roi("display", ROI_DISP)
    return window


def finish(win, orig, disp, first_frame, *rest):
    """Deliver two brightness traces as a finished extraction."""
    win._on_extract_finished(
        series_from_mean(orig), series_from_mean(disp), first_frame, *rest)


def analyze(win, qtbot):
    win._on_analyze_clicked()
    qtbot.waitUntil(lambda: win._extractor is None, timeout=10000)


def _multi_pair_arrays(latency=2):
    """3 rising + 3 falling transitions per signal, disp shifted `latency`
    frames later than orig -- more pairs than synth_video's 1+1, for tests
    that need partial exclusion to be meaningful."""
    block = [20.0] * 6
    pattern = (block + [220.0] * 6) * 3 + block
    orig = np.array(pattern, dtype=np.float64)
    disp = np.concatenate([np.full(latency, 20.0), orig[:-latency]])
    return orig, disp


def load_multi_pairs(win):
    """Loads 3 rising + 3 falling matched pairs directly into the graph,
    bypassing extraction, and pins the results panel to show them."""
    orig, disp = _multi_pair_arrays()
    win.brightness_graph.set_data(
        series_from_mean(orig), series_from_mean(disp), 0)
    win._results_polarity = "both"
    win._update_results_table()
    return win


class TestAnalysisLifecycle:
    def test_summary_tables_placeholder_before_analysis(self, window):
        """Regression: each direction's Mean/Min/Max/Median summary must
        always be visible, showing a placeholder rather than being blank
        when nothing is loaded."""
        for model in (window._rise_summary_model, window._fall_summary_model):
            assert [model.headerData(c, Qt.Orientation.Horizontal) for c in range(5)] == \
                ["Metric", "Mean", "Min", "Max", "Median"]
            assert model.rowCount() == len(SUMMARY_METRICS)
            for row, (label, _) in enumerate(SUMMARY_METRICS):
                assert model.item(row, 0).text() == label
                assert [model.item(row, c).text() for c in range(1, 5)] == ["--.- ms"] * 4

    def test_summary_tables_populated_after_analysis(self, loaded, qtbot):
        """The synthetic clip's transitions are instantaneous, so first = full =
        anchor and all three metric rows report the same number as the tool did
        before the metrics were split apart."""
        analyze(loaded, qtbot)
        fps = loaded.reader.fps_effective
        rise_pairs = loaded.brightness_graph.get_pairs_for("rising")
        fall_pairs = loaded.brightness_graph.get_pairs_for("falling")
        rise_expected = f"{rise_pairs[0].first_delta_ms(fps):.1f} ms"
        fall_expected = f"{fall_pairs[0].first_delta_ms(fps):.1f} ms"
        for row in range(len(SUMMARY_METRICS)):
            assert [loaded._rise_summary_model.item(row, c).text() for c in range(1, 5)] == [rise_expected] * 4
            assert [loaded._fall_summary_model.item(row, c).text() for c in range(1, 5)] == [fall_expected] * 4

    def test_analysis_finds_known_latency(self, loaded, qtbot):
        analyze(loaded, qtbot)
        pairs = loaded.brightness_graph.get_pairs()
        assert len(pairs) == 2  # one rising, one falling
        assert all(p.first_delta_frames() == SYNTH_LATENCY for p in pairs)
        assert loaded._rise_results_model.rowCount() == 1
        assert loaded._fall_results_model.rowCount() == 1
        assert loaded.export_csv_btn.isEnabled()

    def test_results_tables_split_by_polarity(self, loaded, qtbot):
        """Regression: rise table must show only rising pairs, fall table only
        falling pairs — no cross-contamination between the two panels."""
        analyze(loaded, qtbot)
        rise_pairs = loaded.brightness_graph.get_pairs_for("rising")
        fall_pairs = loaded.brightness_graph.get_pairs_for("falling")
        assert loaded._rise_results_model.rowCount() == len(rise_pairs) == 1
        assert loaded._fall_results_model.rowCount() == len(fall_pairs) == 1
        assert int(loaded._rise_results_model.item(0, loaded._orig_frame_col).text()) == rise_pairs[0].orig_first_frame()
        assert int(loaded._fall_results_model.item(0, loaded._orig_frame_col).text()) == fall_pairs[0].orig_first_frame()

    def test_results_panels_always_visible(self, loaded, qtbot):
        """Regression: both direction panels stay visible at all times —
        before any analysis, and after a single-direction analysis — only
        their row/summary content goes blank, the panel itself never hides."""
        assert loaded.rise_results_container.isVisible()
        assert loaded.fall_results_container.isVisible()

        idx = loaded.polarity_combo.findData("rising")
        loaded.polarity_combo.setCurrentIndex(idx)
        analyze(loaded, qtbot)
        assert loaded.rise_results_container.isVisible()
        assert loaded.fall_results_container.isVisible()
        assert loaded._rise_results_model.rowCount() == 1
        assert loaded._fall_results_model.rowCount() == 0
        for row in range(len(SUMMARY_METRICS)):
            assert [loaded._fall_summary_model.item(row, c).text() for c in range(1, 5)] == ["--.- ms"] * 4

    def test_results_panel_pinned_until_next_analyze(self, loaded, qtbot):
        """Regression: the results panel content must stay pinned to the
        polarity used for the last Analyze — the Direction pulldown alone
        must not reshuffle a loaded result set. Only clicking Analyze again
        should apply a new pulldown selection."""
        idx = loaded.polarity_combo.findData("rising")
        loaded.polarity_combo.setCurrentIndex(idx)
        analyze(loaded, qtbot)
        assert loaded._fall_results_model.rowCount() == 0

        idx = loaded.polarity_combo.findData("both")
        loaded.polarity_combo.setCurrentIndex(idx)
        assert loaded._fall_results_model.rowCount() == 0

        analyze(loaded, qtbot)
        assert loaded._fall_results_model.rowCount() == 1

    def test_analyze_button_reenabled_after_completion(self, loaded, qtbot):
        analyze(loaded, qtbot)
        assert loaded.analyze_btn.isEnabled()

    def test_analyze_button_reenabled_after_cancel(self, loaded, qtbot):
        """Regression: after Cancel the button used to stay disabled until
        an unrelated control was touched."""
        loaded._on_analyze_clicked()
        loaded._on_cancel_clicked()
        qtbot.waitUntil(lambda: loaded._extractor is None, timeout=10000)
        assert loaded.analyze_btn.isEnabled()

    def test_cancel_never_yields_results(self, loaded, qtbot):
        """Regression: a result queued in the instant before Cancel was
        clicked still populated the UI the user had just cancelled."""
        loaded._on_analyze_clicked()
        loaded._on_cancel_clicked()
        qtbot.waitUntil(lambda: loaded._extractor is None, timeout=10000)
        assert loaded.brightness_graph.get_pairs() == []
        assert loaded._rise_results_model.rowCount() == 0
        assert loaded._fall_results_model.rowCount() == 0

    def test_results_table_headers(self, window):
        """Regression: columns used to label orig_frame 'Display Frame'."""
        expected = ["Exclude", "⚠", "✎", "Original\n1st Pixel", "Display\n1st Pixel",
                    "First (ms)"]
        for model in (window._rise_results_model, window._fall_results_model):
            headers = [
                model.headerData(c, Qt.Orientation.Horizontal)
                for c in range(model.columnCount())
            ]
            assert headers == expected


class TestRoiInvalidation:
    def test_undo_clears_stale_results(self, loaded, qtbot):
        """Regression: Ctrl+Z restored ROIs but left pairs/table/summary from
        the pre-undo ROI on screen."""
        analyze(loaded, qtbot)
        assert loaded.export_csv_btn.isEnabled()
        loaded._undo_roi()
        assert loaded.brightness_graph.get_pairs() == []
        assert loaded._rise_results_model.rowCount() == 0
        assert loaded._fall_results_model.rowCount() == 0
        assert not loaded.export_csv_btn.isEnabled()


class TestSessionInvalidation:
    def test_stale_result_from_old_session_dropped(self, loaded, qtbot):
        """Regression: a queued extraction_done from an invalidated session
        (file re-opened, analysis restarted) used to overwrite the current
        session's results."""
        import numpy as np

        analyze(loaded, qtbot)
        assert loaded._rise_results_model.rowCount() == 1
        assert loaded._fall_results_model.rowCount() == 1
        stale = series_from_mean(np.zeros(5, dtype=np.float32))
        loaded._on_extract_finished(
            stale, stale, 0, session=loaded._extraction_session - 1
        )
        assert loaded.brightness_graph._n == 40  # untouched
        assert loaded._rise_results_model.rowCount() == 1
        assert loaded._fall_results_model.rowCount() == 1

    def test_roi_change_mid_analysis_discards_results(self, loaded, qtbot):
        """Regression: editing an ROI while extraction ran left results for
        the old ROI on screen under the new ROI's overlay."""
        loaded._on_analyze_clicked()
        loaded.frame_view.set_roi(
            "original", ROI(1, 1, SYNTH_W // 2 - 2, SYNTH_H - 2)
        )
        qtbot.waitUntil(lambda: loaded._extractor is None, timeout=10000)
        assert loaded.brightness_graph.get_pairs() == []
        assert loaded._rise_results_model.rowCount() == 0
        assert loaded._fall_results_model.rowCount() == 0
        assert not loaded.export_csv_btn.isEnabled()

    def test_failed_open_preserves_session(self, loaded, qtbot, monkeypatch):
        """Regression: a bad path released the current reader before failing,
        bricking scrubbing and wiping results."""
        monkeypatch.setattr("ui.main_window.QMessageBox.warning", lambda *a, **k: None)
        analyze(loaded, qtbot)
        frames_before = loaded.reader.frame_count
        loaded.open_file("/nonexistent/nope.mp4")
        assert "Error" in loaded.message_label.text()
        assert loaded.reader.frame_count == frames_before
        assert loaded._rise_results_model.rowCount() == 1
        assert loaded._fall_results_model.rowCount() == 1
        loaded.show_frame(5)  # reader still usable

    def test_failed_open_shows_message_box(self, loaded, qtbot, monkeypatch):
        """The status-bar text alone is easy to miss; a bad path (regardless
        of how open_file() was reached) must also raise a modal dialog."""
        calls = []
        monkeypatch.setattr(
            "ui.main_window.QMessageBox.warning",
            lambda *a, **k: calls.append(a),
        )
        loaded.open_file("/nonexistent/nope.mp4")
        assert len(calls) == 1


class TestDragDropOpen:
    @staticmethod
    def _drag_enter_event(mime: QMimeData) -> QDragEnterEvent:
        event = QDragEnterEvent(
            QPoint(0, 0),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        # QDragEnterEvent doesn't hold a Python reference to `mime`, only a
        # raw pointer -- without this, mime is garbage-collected as soon as
        # this function returns, leaving the event with a dangling pointer
        # (crashes with an access violation on the next mimeData() access).
        event._mime = mime
        return event

    @staticmethod
    def _drop_event(paths: list[str]) -> QDropEvent:
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(p) for p in paths])
        event = QDropEvent(
            QPointF(0, 0),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        event._mime = mime  # see _drag_enter_event
        return event

    def test_drag_enter_accepts_local_file(self, window):
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile("C:/video.mp4")])
        event = self._drag_enter_event(mime)
        window.dragEnterEvent(event)
        assert event.isAccepted()

    def test_drag_enter_ignores_non_file_data(self, window):
        mime = QMimeData()
        mime.setText("hello")
        event = self._drag_enter_event(mime)
        window.dragEnterEvent(event)
        assert not event.isAccepted()

    def test_drop_opens_file(self, window, synth_video):
        """Dropping a valid video routes through the same open_file() loader
        as the Open Video button."""
        event = self._drop_event([synth_video])
        window.dropEvent(event)
        assert event.isAccepted()
        assert window.reader is not None
        assert window.file_label.text() == Path(synth_video).name

    def test_drop_bad_path_preserves_session(self, loaded, qtbot, monkeypatch):
        """Same regression as test_failed_open_preserves_session, via drop
        instead of the dialog/CLI path."""
        monkeypatch.setattr("ui.main_window.QMessageBox.warning", lambda *a, **k: None)
        analyze(loaded, qtbot)
        frames_before = loaded.reader.frame_count
        event = self._drop_event(["/nonexistent/nope.mp4"])
        loaded.dropEvent(event)
        assert "Error" in loaded.message_label.text()
        assert loaded.reader.frame_count == frames_before
        assert loaded._rise_results_model.rowCount() == 1
        assert loaded._fall_results_model.rowCount() == 1


class TestCliCommand:
    LEGACY = ("--min-delta", "--min-spacing", "--edge-sigma", "--max-latency")

    def test_the_command_has_no_legacy_flags(self, loaded, qtbot):
        analyze(loaded, qtbot)
        command = loaded._build_cli_command()
        assert not any(flag in command for flag in self.LEGACY)
        assert "--fps" in command and "--direction" in command

    def test_legacy_flags_still_parse_with_any_value(self):
        from ui import cli

        args = cli.build_parser().parse_args(
            ["--min-delta", "12", "--min-spacing", "x", "--edge-sigma", "2.5",
             "--max-latency", "-3"])
        assert (args.min_delta, args.min_spacing) == ("12", "x")
        assert (args.edge_sigma, args.max_latency) == ("2.5", "-3")

    def test_legacy_flags_are_hidden_from_help(self):
        from ui import cli

        text = cli.build_parser().format_help()
        assert not any(flag in text for flag in self.LEGACY)
        assert "--fps" in text

    def test_legacy_flags_given_are_named_in_one_message(self, loaded):
        loaded.apply_cli_args(cli_args(min_delta="12", max_latency="40"))
        assert loaded.message_label.text() == (
            "Warning: --min-delta, --max-latency are no longer used and were ignored")
        assert loaded._message_level == "warning"

    def test_one_legacy_flag_reads_in_the_singular(self, loaded):
        loaded.apply_cli_args(cli_args(edge_sigma="3"))
        assert loaded.message_label.text() == (
            "Warning: --edge-sigma is no longer used and was ignored")

    def test_no_legacy_flag_no_message(self, loaded):
        loaded.apply_cli_args(cli_args())
        assert "no longer used" not in loaded.message_label.text()

    def test_the_legacy_message_is_printed_to_stderr(self, monkeypatch, capsys):
        from ui import cli

        class Stop(Exception):
            pass

        def no_app(argv):
            raise Stop

        monkeypatch.setattr(sys, "argv", ["main.py", "--min-spacing", "4"])
        with pytest.raises(Stop):
            cli.run(no_app, lambda: None, lambda: None)
        assert capsys.readouterr().err.strip() == (
            "--min-spacing is no longer used and was ignored")

    def test_a_legacy_flag_shares_the_message_with_other_warnings(self, loaded):
        loaded.apply_cli_args(cli_args(min_delta="12", fps=50000.0))
        text = loaded.message_label.text()
        assert text.startswith("Warning: --min-delta is no longer used and was ignored; ")
        assert "--fps 50000.0 is out of range" in text

    def test_out_of_bounds_cli_roi_warns(self, loaded):
        """Regression: an ROI from a higher-res recording clipped to a 1px
        sliver — possibly on the wrong screen — with no warning."""
        args = SimpleNamespace(
            fps=None, direction=None,
            roi_original=(5000, 5000, 100, 100), roi_display=None,
            min_delta=None, min_spacing=None, max_latency=None, edge_sigma=None,
            in_point=None, out_point=None,
        )
        loaded.apply_cli_args(args)
        assert "Warning" in loaded.message_label.text()

    def test_conflicting_in_out_points_warns(self, loaded):
        """Regression: --out-point silently clamped to in_point+1 when it
        conflicted with --in-point, with no indication it wasn't honoured."""
        args = SimpleNamespace(
            fps=None, direction=None,
            roi_original=None, roi_display=None,
            min_delta=None, min_spacing=None, max_latency=None, edge_sigma=None,
            in_point=30, out_point=20,
        )
        loaded.apply_cli_args(args)
        assert loaded.timeline.out_point == 31
        assert "Warning" in loaded.message_label.text()
        assert "--out-point" in loaded.message_label.text()

    def test_cli_missing_file_rejected(self):
        """Regression: a bad CLI filename must refuse to run, not launch the
        GUI anyway with just a status-bar error."""
        with pytest.raises(argparse.ArgumentTypeError):
            _existing_file("/nonexistent/nope.mp4")

    def test_cli_existing_file_passes_through(self, synth_video):
        assert _existing_file(synth_video) == synth_video


class TestKeyboardNavigation:
    def test_arrow_steps_frame_via_window(self, loaded, qtbot):
        assert loaded.timeline.current_frame == 0
        qtbot.keyClick(loaded, Qt.Key.Key_Right)
        assert loaded.timeline.current_frame == 1
        qtbot.keyClick(loaded, Qt.Key.Key_Left)
        assert loaded.timeline.current_frame == 0

    def test_focused_spinbox_keeps_arrow_keys(self, loaded, qtbot):
        """Regression: window-level shortcuts used to steal Up/Down from the
        FPS spinbox, making arrow-increment impossible."""
        before_frame = loaded.timeline.current_frame
        fps_before = loaded.fps_spin.value()
        loaded.fps_spin.setFocus()
        qtbot.keyClick(loaded.fps_spin, Qt.Key.Key_Up)
        assert loaded.fps_spin.value() == pytest.approx(fps_before + 1.0)
        assert loaded.timeline.current_frame == before_frame

    @pytest.mark.parametrize("spin_attr", [
        "fps_spin", "known_period_spin",
    ])
    @pytest.mark.parametrize("target_attr", ["brightness_graph", "timeline", "frame_view"])
    def test_click_away_releases_focus_from_every_spinbox(
        self, loaded, qtbot, spin_attr, target_attr,
    ):
        """Regression: every spinbox needs ClickFocus for
        its own arrow/Home/End editing, but Qt never reclaims that focus on
        its own -- the graph, timeline and video preview are all NoFocus
        precisely so they don't steal it back, so nothing ever released a
        spinbox once it had focus. It went on swallowing every navigation key
        (plain arrows, Home/End, etc.) until the user manually tabbed away or
        committed the value with Enter/Escape. Fixed for Max Latency alone
        first; min spacing turned out to have the identical bug, which is why
        this is parametrized over every such spinbox and every click target
        rather than just the one pair that was originally reported.

        Deliberately doesn't assert on the target widget's own focusPolicy
        (unlike the fix's first attempt): a composite widget's internal
        parts, e.g. a QAbstractScrollArea's viewport, can report a stronger
        nominal policy than the widget it belongs to even though that
        widget's own overridden mouse handling means the policy is never
        actually acted on -- which is exactly what let the min-spacing case
        slip through the first fix."""
        analyze(loaded, qtbot)
        spin = getattr(loaded, spin_attr)
        spin.setFocus()
        assert spin.hasFocus()
        target = getattr(loaded, target_attr)
        qtbot.mouseClick(target, Qt.MouseButton.LeftButton)
        assert not spin.hasFocus()
        before = loaded.timeline.current_frame
        focused = loaded.focusWidget() or loaded
        qtbot.keyClick(focused, Qt.Key.Key_Right)
        assert loaded.timeline.current_frame == before + 1

    @pytest.mark.parametrize("spin_attr,typed", [
        ("known_period_spin", "500"),
    ])
    def test_enter_in_a_spinbox_hands_the_keyboard_back(
        self, loaded, qtbot, spin_attr, typed,
    ):
        """Regression: only the FPS spinbox released focus on Enter. In the
        others focus stayed after the value was committed, so Up/Down went on
        changing that value (re-running detection each time) instead of
        walking transitions, until the user clicked somewhere else. The full
        set of focus rules is covered in test_focus.py."""
        analyze(loaded, qtbot)
        spin = getattr(loaded, spin_attr)
        spin.setFocus()
        spin.selectAll()
        qtbot.keyClicks(spin, typed)
        qtbot.keyClick(spin, Qt.Key.Key_Return)
        qtbot.waitUntil(lambda: not spin.hasFocus(), timeout=1000)
        assert spin.value() == float(typed)

        loaded.show_frame(0)
        qtbot.keyClick(loaded.focusWidget() or loaded, Qt.Key.Key_Down)
        assert loaded.timeline.current_frame == SYNTH_ORIG_RISE
        assert spin.value() == float(typed)

    def test_hidden_spinbox_does_not_keep_the_keyboard(self, loaded, qtbot):
        """Regression: clearing the ROIs while Known period was focused hid
        the FPS verification row with focus still in it. Qt only moves focus
        off a hidden widget to the next Tab stop, and there is none, so the
        invisible spinbox went on taking the navigation keys."""
        analyze(loaded, qtbot)
        loaded.known_period_spin.setFocus()
        assert loaded.known_period_spin.hasFocus()
        loaded.clear_rois_btn.click()
        assert not loaded.known_period_spin.isVisible()
        assert loaded.focusWidget() is None
        qtbot.keyClick(loaded.focusWidget() or loaded, Qt.Key.Key_Right)
        assert loaded.timeline.current_frame == 1

    def test_in_out_marking(self, loaded, qtbot):
        loaded.show_frame(15)
        qtbot.keyClick(loaded, Qt.Key.Key_I)
        assert loaded.timeline.in_point == 15
        loaded.show_frame(30)
        qtbot.keyClick(loaded, Qt.Key.Key_O)
        assert loaded.timeline.out_point == 30

    def test_escape_cancels_running_analysis(self, loaded, qtbot):
        loaded._on_analyze_clicked()
        qtbot.keyClick(loaded, Qt.Key.Key_Escape)
        qtbot.waitUntil(lambda: loaded._extractor is None, timeout=10000)
        assert loaded.brightness_graph.get_pairs() == []
        assert loaded._rise_results_model.rowCount() == 0
        assert loaded._fall_results_model.rowCount() == 0

    def test_no_scrolling_widget_can_steal_navigation_keys(self, loaded):
        """Regression, twice over. QScrollArea (wrapping the left column) and
        BrightnessGraphWidget (a pyqtgraph PlotWidget, therefore a
        QGraphicsView) are both QAbstractScrollArea subclasses. That class
        handles the arrow keys itself to scroll its viewport, and defaults to
        StrongFocus — so any one of them that can take focus swallows every
        navigation key before MainWindow.keyPressEvent ever sees it. Frame
        stepping and transition jumps just stop working after a click.

        Asserted over every such widget rather than the two known offenders, so
        a third one added later fails here instead of in the user's hands.
        """
        from PyQt6.QtWidgets import QAbstractScrollArea

        offenders = sorted(
            type(w).__name__
            for w in loaded.findChildren(QAbstractScrollArea)
            if w.isVisible() and w.focusPolicy() != Qt.FocusPolicy.NoFocus
        )
        assert offenders == []

    def test_arrows_survive_a_click_on_the_graph(self, loaded, qtbot):
        """Dispatches through the focus chain, unlike
        test_arrow_steps_frame_via_window which sends keys straight at the
        window — bypassing focus entirely, which is exactly how that test
        stayed green while the real app was broken.

        Clicking the graph is the specific thing that broke it: click-to-seek
        made it a routine action, and before that nobody clicked there."""
        qtbot.mouseClick(loaded.brightness_graph, Qt.MouseButton.LeftButton)
        before = loaded.timeline.current_frame
        target = loaded.focusWidget() or loaded
        qtbot.keyClick(target, Qt.Key.Key_Right)
        assert loaded.timeline.current_frame == before + 1

    def test_arrows_survive_a_click_on_the_timeline(self, loaded, qtbot):
        """Regression: dragging the in/out/playhead handle gave TimelineWidget
        ClickFocus. It doesn't handle keys itself, so the ignored keypress
        propagated to left_scroll (the QAbstractScrollArea wrapping the left
        column), which swallows arrow keys to scroll its viewport -- same
        failure mode as test_arrows_survive_a_click_on_the_graph, just via a
        plain QWidget descendant instead of the scroll area taking focus
        directly."""
        qtbot.mouseClick(loaded.timeline, Qt.MouseButton.LeftButton)
        before = loaded.timeline.current_frame
        target = loaded.focusWidget() or loaded
        qtbot.keyClick(target, Qt.Key.Key_Right)
        assert loaded.timeline.current_frame == before + 1

    def test_arrows_survive_a_click_on_the_video(self, loaded, qtbot):
        """Regression: same failure mode via the video preview (RoiFrameView),
        also nested inside left_scroll."""
        qtbot.mouseClick(loaded.frame_view, Qt.MouseButton.LeftButton)
        before = loaded.timeline.current_frame
        target = loaded.focusWidget() or loaded
        qtbot.keyClick(target, Qt.Key.Key_Right)
        assert loaded.timeline.current_frame == before + 1

    @pytest.mark.parametrize("table_attr", ["rise_results_table", "fall_results_table"])
    def test_table_click_does_not_steal_keyboard_focus(self, loaded, qtbot, table_attr):
        """Regression: results tables had no focus policy, so QTableView's
        default StrongFocus let a click steal focus and swallow the
        keyPressEvent-based navigation shortcuts (arrows, Home/End, I/O, etc.)."""
        table = getattr(loaded, table_attr)
        qtbot.mouseClick(table.viewport(), Qt.MouseButton.LeftButton)
        assert not table.hasFocus()


class TestZoomPanWiring:
    def test_zoom_bar_outer_domain_set_on_open(self, loaded):
        from tests.conftest import SYNTH_FRAME_COUNT
        assert loaded.zoom_bar.lo == 0.0
        assert loaded.zoom_bar.hi == float(SYNTH_FRAME_COUNT - 1)

    def test_zoom_bar_analysis_bounds_follow_graph_domain(self, loaded, qtbot):
        analyze(loaded, qtbot)
        assert loaded.zoom_bar.analysis_lo == loaded.brightness_graph._range_lo
        assert loaded.zoom_bar.analysis_hi == loaded.brightness_graph._range_hi
        assert (loaded.zoom_bar.visible_start, loaded.zoom_bar.visible_end) == (
            loaded.zoom_bar.analysis_lo, loaded.zoom_bar.analysis_hi,
        )

    def test_dragging_bar_handle_updates_graph_visible_range(self, loaded, qtbot):
        analyze(loaded, qtbot)
        bar = loaded.zoom_bar
        bar.resize(400, bar.height())
        bar._drag_target = "end"
        bar._apply_drag(bar._frame_to_x(bar.analysis_lo + 5))
        assert (loaded.brightness_graph._visible_start, loaded.brightness_graph._visible_end) == (
            bar.visible_start, bar.visible_end,
        )

    def test_graph_wheel_zoom_updates_bar(self, loaded, qtbot):
        analyze(loaded, qtbot)
        g = loaded.brightness_graph
        anchor = (g._range_lo + g._range_hi) / 2
        g._apply_zoom(0.5, anchor)
        assert (loaded.zoom_bar.visible_start, loaded.zoom_bar.visible_end) == (
            g._visible_start, g._visible_end,
        )

    def test_new_analysis_resets_bar_to_full_after_zoom(self, loaded, qtbot):
        analyze(loaded, qtbot)
        g = loaded.brightness_graph
        anchor = (g._range_lo + g._range_hi) / 2
        g._apply_zoom(0.5, anchor)
        assert (loaded.zoom_bar.visible_start, loaded.zoom_bar.visible_end) != (
            loaded.zoom_bar.analysis_lo, loaded.zoom_bar.analysis_hi,
        )
        analyze(loaded, qtbot)  # re-Analyze
        assert (loaded.zoom_bar.visible_start, loaded.zoom_bar.visible_end) == (
            loaded.zoom_bar.analysis_lo, loaded.zoom_bar.analysis_hi,
        )


class TestStartupWindowState:
    def test_starts_filling_available_screen_geometry(self, window):
        """Regression: showMaximized()'s automatic geometry calculation could
        report WindowMaximized while filling only ~2/3 of the screen on
        multi-monitor Windows setups. Geometry is set explicitly from the
        screen's available area; allow a little slack for window-frame/title
        bar bookkeeping (varies by platform), which isn't the bug being
        guarded against."""
        avail = window.screen().availableGeometry()
        geo = window.geometry()
        assert window.windowState() & Qt.WindowState.WindowMaximized
        assert abs(geo.width() - avail.width()) <= 10
        assert abs(geo.height() - avail.height()) <= 10


class TestNavButtonLabels:
    def test_labels_follow_arrow_word_convention(self, window):
        assert window.prev_button.text() == "<< Frame"
        assert window.next_button.text() == "Frame >>"
        assert window.prev_trans_button.text() == "<< Transition"
        assert window.next_trans_button.text() == "Transition >>"
        assert window.prev_unmatched_button.text() == "<< Unmatched"
        assert window.next_unmatched_button.text() == "Unmatched >>"


class TestUnmatchedNavButtons:
    def test_disabled_before_analysis_enabled_after(self, loaded, qtbot):
        assert not loaded.prev_unmatched_button.isEnabled()
        assert not loaded.next_unmatched_button.isEnabled()
        analyze(loaded, qtbot)
        assert loaded.prev_unmatched_button.isEnabled()
        assert loaded.next_unmatched_button.isEnabled()

    def test_disabled_again_when_analysis_is_invalidated(self, loaded, qtbot):
        """Mirrors the existing prev/next_trans_button lifecycle: an ROI
        change invalidates the completed analysis and clears its results."""
        analyze(loaded, qtbot)
        loaded._on_clear_rois()
        assert not loaded.prev_unmatched_button.isEnabled()
        assert not loaded.next_unmatched_button.isEnabled()

    def test_next_unmatched_click_moves_playhead_to_unmatched_frame(self, loaded, qtbot):
        analyze(loaded, qtbot)
        loaded.brightness_graph._unmatched_frames = [30]
        loaded.show_frame(0)
        qtbot.mouseClick(loaded.next_unmatched_button, Qt.MouseButton.LeftButton)
        assert loaded.timeline.current_frame == 30

    def test_prev_unmatched_click_moves_playhead_to_unmatched_frame(self, loaded, qtbot):
        analyze(loaded, qtbot)
        loaded.brightness_graph._unmatched_frames = [5]
        loaded.show_frame(39)
        qtbot.mouseClick(loaded.prev_unmatched_button, Qt.MouseButton.LeftButton)
        assert loaded.timeline.current_frame == 5

    def test_click_with_no_unmatched_transitions_is_a_noop(self, loaded, qtbot):
        analyze(loaded, qtbot)  # the synthetic clip's transitions are all matched
        loaded.show_frame(10)
        qtbot.mouseClick(loaded.next_unmatched_button, Qt.MouseButton.LeftButton)
        assert loaded.timeline.current_frame == 10


def _varied_latency_arrays():
    """3 rising + 3 falling transitions per signal, disp offset by 2/4/6
    frames respectively -- unlike load_multi_pairs's uniform latency, this
    lets a test prove excluding a specific pair actually changes the
    summary's numeric value, not just its row count."""
    orig = np.array(
        [20.0] * 8 + [220.0] * 8 + [20.0] * 8 + [220.0] * 8 + [20.0] * 8 + [220.0] * 8 + [20.0] * 12,
        dtype=np.float64,
    )  # rising @ 8,24,40 -- falling @ 16,32,48
    disp = np.array(
        [20.0] * 10 + [220.0] * 8 + [20.0] * 10 + [220.0] * 8 + [20.0] * 10 + [220.0] * 8 + [20.0] * 6,
        dtype=np.float64,
    )  # rising @ 10,28,46 -- falling @ 18,36,54  (latencies: 2, 4, 6)
    assert len(orig) == len(disp)
    return orig, disp


class TestExcludePairs:
    def test_exclude_column_present_and_checkable(self, loaded):
        load_multi_pairs(loaded)
        item = loaded._rise_results_model.item(0, loaded._exclude_col)
        assert item.isCheckable()
        assert item.checkState() == Qt.CheckState.Unchecked

    def test_checking_exclude_removes_pair_from_summary(self, loaded):
        orig, disp = _varied_latency_arrays()
        loaded.brightness_graph.set_data(
            series_from_mean(orig), series_from_mean(disp), 0)
        loaded._results_polarity = "both"
        loaded._update_results_table()
        fps = loaded.reader.fps_effective
        rise_pairs = loaded.brightness_graph.get_pairs_for("rising", active="both")
        assert [p.first_delta_frames() for p in rise_pairs] == [2, 4, 6]

        # Exclude the 6-frame outlier (row 2).
        loaded._rise_results_model.item(2, loaded._exclude_col).setCheckState(Qt.CheckState.Checked)

        # Column 0 is the metric name now, so the stats start at column 1.
        remaining_ms = [p.first_delta_ms(fps) for p in rise_pairs[:2]]
        first_row = [m for m, _ in SUMMARY_METRICS].index("First pixel")
        assert loaded._rise_summary_model.item(first_row, 1).text() == \
            f"{sum(remaining_ms) / len(remaining_ms):.1f} ms"
        assert loaded._rise_summary_model.item(first_row, 3).text() == f"{max(remaining_ms):.1f} ms"

    def test_excluded_row_stays_visible_and_checked_in_normal_view(self, loaded):
        load_multi_pairs(loaded)
        loaded._rise_results_model.item(0, loaded._exclude_col).setCheckState(Qt.CheckState.Checked)
        assert loaded._rise_results_model.rowCount() == 3
        assert loaded.rise_results_table.model().rowCount() == 3
        assert loaded._rise_results_model.item(0, loaded._exclude_col).checkState() == Qt.CheckState.Checked

    def test_show_excluded_filters_to_only_excluded_rows(self, loaded, qtbot):
        load_multi_pairs(loaded)
        loaded._rise_results_model.item(1, loaded._exclude_col).setCheckState(Qt.CheckState.Checked)
        qtbot.mouseClick(loaded.rise_show_excluded_btn, Qt.MouseButton.LeftButton)
        proxy = loaded.rise_results_table.model()
        assert proxy.rowCount() == 1
        assert int(proxy.index(0, loaded._orig_frame_col).data()) == loaded.brightness_graph._rise_pairs[1].orig_first_frame()

    def test_show_excluded_does_not_change_summary_stats(self, loaded, qtbot):
        load_multi_pairs(loaded)
        loaded._rise_results_model.item(0, loaded._exclude_col).setCheckState(Qt.CheckState.Checked)
        before = [loaded._rise_summary_model.item(0, c).text() for c in range(4)]
        qtbot.mouseClick(loaded.rise_show_excluded_btn, Qt.MouseButton.LeftButton)
        after = [loaded._rise_summary_model.item(0, c).text() for c in range(4)]
        assert before == after

    def test_clear_all_clears_exclusions_and_turns_off_show_excluded(self, loaded, qtbot):
        load_multi_pairs(loaded)
        loaded._rise_results_model.item(0, loaded._exclude_col).setCheckState(Qt.CheckState.Checked)
        qtbot.mouseClick(loaded.rise_show_excluded_btn, Qt.MouseButton.LeftButton)
        assert loaded.rise_show_excluded_btn.isChecked()

        qtbot.mouseClick(loaded.rise_clear_excluded_btn, Qt.MouseButton.LeftButton)
        assert not loaded.rise_show_excluded_btn.isChecked()
        assert loaded.rise_results_table.model().rowCount() == 3
        assert loaded._rise_results_model.item(0, loaded._exclude_col).checkState() == Qt.CheckState.Unchecked

    def test_exclusion_independent_per_direction(self, loaded):
        load_multi_pairs(loaded)
        loaded._rise_results_model.item(0, loaded._exclude_col).setCheckState(Qt.CheckState.Checked)
        assert loaded._fall_results_model.item(0, loaded._exclude_col).checkState() == Qt.CheckState.Unchecked
        assert loaded.rise_clear_excluded_btn.isEnabled()
        assert not loaded.fall_clear_excluded_btn.isEnabled()

    def test_a_changed_pair_list_clears_all_exclusions(self, loaded):
        """Exclusions are positions in the pair lists, so removing a flash
        from one of them drops every tick."""
        load_multi_pairs(loaded)
        loaded._rise_results_model.item(0, loaded._exclude_col).setCheckState(Qt.CheckState.Checked)
        loaded._fall_results_model.item(0, loaded._exclude_col).setCheckState(Qt.CheckState.Checked)
        assert loaded._rise_excluded and loaded._fall_excluded

        loaded._edits.load([ManualEdit("original", "rising", 6, deleted=True)])
        loaded.brightness_graph.set_manual_edits(loaded._manual_edits)

        assert loaded._rise_results_model.rowCount() == 2
        assert loaded._rise_excluded == set()
        assert loaded._fall_excluded == set()

    def test_new_analyze_clears_all_exclusions(self, loaded, qtbot):
        analyze(loaded, qtbot)
        loaded._rise_results_model.item(0, loaded._exclude_col).setCheckState(Qt.CheckState.Checked)
        assert loaded._rise_excluded
        analyze(loaded, qtbot)
        assert loaded._rise_excluded == set()

    def test_row_click_jumps_to_correct_frame_through_proxy(self, loaded, qtbot):
        """Regression: the results table's model is now a QSortFilterProxyModel,
        which has no .item() -- the row-click handler must resolve the frame
        via index.sibling() so it works both filtered and unfiltered."""
        load_multi_pairs(loaded)
        proxy = loaded.rise_results_table.model()
        index = proxy.index(1, loaded._exclude_col)
        loaded._on_results_row_clicked(index)
        assert loaded.timeline.current_frame == loaded.brightness_graph._rise_pairs[1].orig_first_frame()

        loaded._rise_results_model.item(2, loaded._exclude_col).setCheckState(Qt.CheckState.Checked)
        qtbot.mouseClick(loaded.rise_show_excluded_btn, Qt.MouseButton.LeftButton)
        assert proxy.rowCount() == 1
        loaded._on_results_row_clicked(proxy.index(0, loaded._exclude_col))
        assert loaded.timeline.current_frame == loaded.brightness_graph._rise_pairs[2].orig_first_frame()

    @pytest.mark.parametrize("direction", ["rise", "fall"])
    def test_unticking_the_last_exclusion_turns_show_excluded_off(self, loaded, qtbot, direction):
        """Regression: with Show Excluded on, unticking the only excluded row
        left an empty table behind a disabled, still-checked Show Excluded."""
        load_multi_pairs(loaded)
        model = getattr(loaded, f"_{direction}_results_model")
        button = getattr(loaded, f"{direction}_show_excluded_btn")
        proxy = getattr(loaded, f"{direction}_results_table").model()
        model.item(0, loaded._exclude_col).setCheckState(Qt.CheckState.Checked)
        model.item(1, loaded._exclude_col).setCheckState(Qt.CheckState.Checked)
        qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
        assert proxy.rowCount() == 2

        # One exclusion still left: the filter stays on.
        model.item(0, loaded._exclude_col).setCheckState(Qt.CheckState.Unchecked)
        assert button.isChecked()
        assert proxy.rowCount() == 1

        model.item(1, loaded._exclude_col).setCheckState(Qt.CheckState.Unchecked)
        assert not button.isChecked()
        assert not getattr(loaded, f"_{direction}_show_excluded_only")
        assert proxy.rowCount() == 3

        # And the next exclusion starts from the full table, not a stale filter.
        model.item(2, loaded._exclude_col).setCheckState(Qt.CheckState.Checked)
        assert not button.isChecked()
        assert proxy.rowCount() == 3

    def test_buttons_disabled_when_nothing_excluded(self, loaded):
        load_multi_pairs(loaded)
        assert not loaded.rise_clear_excluded_btn.isEnabled()
        assert not loaded.rise_show_excluded_btn.isEnabled()

        loaded._rise_results_model.item(0, loaded._exclude_col).setCheckState(Qt.CheckState.Checked)
        assert loaded.rise_clear_excluded_btn.isEnabled()
        assert loaded.rise_show_excluded_btn.isEnabled()

        loaded._rise_results_model.item(0, loaded._exclude_col).setCheckState(Qt.CheckState.Unchecked)
        assert not loaded.rise_clear_excluded_btn.isEnabled()
        assert not loaded.rise_show_excluded_btn.isEnabled()

    def test_export_csv_includes_excluded_column_with_current_state(self, loaded, tmp_path, monkeypatch):
        load_multi_pairs(loaded)
        loaded._rise_results_model.item(1, loaded._exclude_col).setCheckState(Qt.CheckState.Checked)

        out_path = tmp_path / "export.csv"
        monkeypatch.setattr(
            "ui.main_window.QFileDialog.getSaveFileName", lambda *a, **k: (str(out_path), ""))
        loaded._on_export_csv()

        lines = out_path.read_text(encoding="utf-8").splitlines()
        assert lines[0].endswith(",Excluded,Detector")
        excluded_frame = str(loaded.brightness_graph._rise_pairs[1].orig_first_frame())
        matches = [ln for ln in lines[1:] if ln.split(",")[1] == excluded_frame]
        assert len(matches) == 1
        assert matches[0].endswith(",Y,v1")
        assert sum(1 for ln in lines[1:] if ln.endswith(",N,v1")) == 5

    def test_export_csv_writes_a_row_for_a_flash_with_no_reading(
        self, loaded, tmp_path, monkeypatch
    ):
        load_arrays(loaded, _no_reading_arrays())
        out_path = tmp_path / "export.csv"
        monkeypatch.setattr(
            "ui.main_window.QFileDialog.getSaveFileName", lambda *a, **k: (str(out_path), ""))
        loaded._on_export_csv()

        lines = out_path.read_text(encoding="utf-8").splitlines()
        assert lines[1:] == [
            "1,5,7,Dark→Light,2.0,66.67,,N,v1",
            "2,10,12,Light→Dark,2.0,66.67,,N,v1",
            "3,15,,Dark→Light,,,no-reading,N,v1",
            "4,20,,Light→Dark,,,no-reading,N,v1",
        ]
        assert loaded.message_label.text() == (
            "Exported 2 pairs and 2 flashes with no reading to export.csv")

    def test_export_csv_follows_results_polarity_not_live_pulldown(self, loaded, tmp_path, monkeypatch):
        load_multi_pairs(loaded)  # pins _results_polarity to "both"
        idx = loaded.polarity_combo.findData("rising")
        loaded.polarity_combo.setCurrentIndex(idx)  # live pulldown now says "rising"

        out_path = tmp_path / "export2.csv"
        monkeypatch.setattr(
            "ui.main_window.QFileDialog.getSaveFileName", lambda *a, **k: (str(out_path), ""))
        loaded._on_export_csv()

        lines = out_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) - 1 == 6  # 3 rise + 3 fall, not filtered down by the live pulldown


class TestPlayheadRowHighlight:
    _HIGHLIGHT_RGBA = (255, 255, 255, 40)

    def test_landing_on_matched_frame_highlights_correct_row(self, loaded):
        load_multi_pairs(loaded)
        target = loaded.brightness_graph._rise_pairs[1]
        loaded.brightness_graph.set_frame(target.orig_first_frame())

        item = loaded._rise_results_model.item(1, loaded._orig_frame_col)
        assert item.background().color().getRgb() == self._HIGHLIGHT_RGBA
        # The Exclude column is deliberately skipped (avoids re-firing itemChanged).
        excl_item = loaded._rise_results_model.item(1, loaded._exclude_col)
        assert excl_item.background().style() == Qt.BrushStyle.NoBrush

    def test_moving_away_clears_previous_row_highlight(self, loaded):
        load_multi_pairs(loaded)
        r0 = loaded.brightness_graph._rise_pairs[0]
        r1 = loaded.brightness_graph._rise_pairs[1]
        loaded.brightness_graph.set_frame(r0.orig_first_frame())
        loaded.brightness_graph.set_frame(r1.orig_first_frame())

        old_item = loaded._rise_results_model.item(0, loaded._orig_frame_col)
        assert old_item.background().style() == Qt.BrushStyle.NoBrush
        new_item = loaded._rise_results_model.item(1, loaded._orig_frame_col)
        assert new_item.background().color().getRgb() == self._HIGHLIGHT_RGBA

    def test_landing_on_unmatched_frame_clears_highlight(self, loaded):
        load_multi_pairs(loaded)
        r0 = loaded.brightness_graph._rise_pairs[0]
        loaded.brightness_graph.set_frame(r0.orig_first_frame())
        loaded.brightness_graph.set_frame(0)  # frame 0 is inside the leading dark block -- unmatched

        item = loaded._rise_results_model.item(0, loaded._orig_frame_col)
        assert item.background().style() == Qt.BrushStyle.NoBrush

    def test_highlighting_does_not_change_exclude_state(self, loaded):
        """Regression: recoloring the Exclude column's own checkbox item
        would spuriously re-fire _on_exclude_toggled; skipping that column
        must keep exclude state completely untouched by playhead movement."""
        load_multi_pairs(loaded)
        target = loaded.brightness_graph._rise_pairs[0]
        loaded.brightness_graph.set_frame(target.orig_first_frame())
        assert loaded._rise_excluded == set()
        assert loaded._fall_excluded == set()

    def test_scroll_suppressed_during_playback(self, loaded, monkeypatch):
        load_multi_pairs(loaded)
        calls = []
        monkeypatch.setattr(
            type(loaded.rise_results_table), "scrollTo",
            lambda self, *a, **k: calls.append(a))
        loaded._playback_timer.start(1000)
        try:
            target = loaded.brightness_graph._rise_pairs[2]
            loaded.brightness_graph.set_frame(target.orig_first_frame())
        finally:
            loaded._playback_timer.stop()
        assert calls == []

    def test_scroll_happens_when_not_playing(self, loaded, monkeypatch):
        load_multi_pairs(loaded)
        calls = []
        monkeypatch.setattr(
            type(loaded.rise_results_table), "scrollTo",
            lambda self, *a, **k: calls.append(a))
        target = loaded.brightness_graph._rise_pairs[2]
        loaded.brightness_graph.set_frame(target.orig_first_frame())
        assert len(calls) == 1

    def test_highlight_survives_a_table_repopulate(self, loaded):
        load_multi_pairs(loaded)
        target = loaded.brightness_graph._rise_pairs[1]
        loaded.brightness_graph.set_frame(target.orig_first_frame())
        assert loaded._rise_results_model.item(1, loaded._orig_frame_col).background().color().getRgb() \
            == self._HIGHLIGHT_RGBA

        loaded._update_results_table()  # e.g. as triggered by an FPS change, Clear All, etc.

        item = loaded._rise_results_model.item(1, loaded._orig_frame_col)
        assert item.background().color().getRgb() == self._HIGHLIGHT_RGBA

    def test_no_crash_when_pair_direction_gated_off_by_pinned_polarity(self, loaded):
        load_multi_pairs(loaded)
        target = loaded.brightness_graph._rise_pairs[0]
        loaded.brightness_graph.set_frame(target.orig_first_frame())

        loaded._results_polarity = "falling"  # rising is no longer covered
        loaded._update_results_table()  # must not raise


class TestGraphClickToSeek:
    def test_frame_clicked_is_wired_to_show_frame(self, loaded, qtbot):
        """Mirrors timeline.frame_changed's wiring to show_frame -- a click
        on the graph should seek the same way scrubbing the timeline does."""
        analyze(loaded, qtbot)
        target = loaded.brightness_graph._rise_pairs[0].orig_first_frame()
        loaded.brightness_graph.frame_clicked.emit(target)
        assert loaded.timeline.current_frame == target


def _no_reading_arrays():
    """Two flash cycles of the source; the display follows the first, two
    frames behind, and never shows the second. Rising 5 -> 7 and falling
    10 -> 12 are read; rising 15 and falling 20 have no reading."""
    orig = np.array(
        [20.0] * 5 + [220.0] * 5 + [20.0] * 5 + [220.0] * 5 + [20.0] * 5)
    disp = np.array([20.0] * 7 + [220.0] * 5 + [20.0] * 13)
    return orig, disp


def load_arrays(win, arrays, **kwargs):
    """Put two traces straight into the graph and pin both result panels."""
    orig, disp = arrays
    win.brightness_graph.set_data(
        series_from_mean(orig), series_from_mean(disp), 0, **kwargs)
    win._results_polarity = "both"
    win._update_results_table()
    return win


def _row(model, row):
    headers = [model.headerData(c, Qt.Orientation.Horizontal)
               for c in range(model.columnCount())]
    return {h: model.item(row, c).text() for c, h in enumerate(headers)}


def _ramped_arrays():
    """Transitions that take several frames, so the three metrics differ."""
    def shape(delay):
        d = np.full(60, 20.0)
        for start in (10, 34):
            d[start + delay : start + 4 + delay] = [70.0, 120.0, 170.0, 210.0]
            d[start + 4 + delay : start + 12 + delay] = 220.0
            d[start + 12 + delay : start + 16 + delay] = [170.0, 120.0, 70.0, 30.0]
        return d
    return shape(0), shape(3)


class TestFirstPixelColumns:
    def test_first_pixel_is_the_only_metric_reported(self, window):
        """Full-frame and average latency were removed: full-frame needs the
        whole frame inside the Display ROI and varies with the display's frame
        rate. Neither may come back as a column or a summary row."""
        assert [label for label, _ in SUMMARY_METRICS] == ["First pixel"]
        for model in (window._rise_results_model, window._fall_results_model):
            headers = [model.headerData(c, Qt.Orientation.Horizontal)
                       for c in range(model.columnCount())]
            assert not any("Avg" in h or "Full" in h for h in headers)
        for model in (window._rise_summary_model, window._fall_summary_model):
            assert model.rowCount() == 1

    def test_row_carries_first_pixel_latency_on_a_ramp(self, loaded):
        orig, disp = _ramped_arrays()
        loaded.brightness_graph.set_data(
            series_from_mean(orig), series_from_mean(disp), 0)
        loaded._results_polarity = "both"
        loaded._update_results_table()

        fps = loaded.reader.fps_effective
        pair = loaded.brightness_graph.get_pairs_for("rising", active="both")[0]
        model = loaded._rise_results_model
        headers = [model.headerData(c, Qt.Orientation.Horizontal)
                   for c in range(model.columnCount())]
        row = {h: model.item(0, c).text() for c, h in enumerate(headers)}
        assert row["First (ms)"] == f"{pair.first_delta_ms(fps):.1f}"

    def test_frame_columns_hold_the_reported_frames(self, loaded):
        """The frame columns show the frames the latency is counted between:
        the detector's, or the user's once a marker has been moved."""
        load_arrays(loaded, _ramped_arrays())
        pair = loaded.brightness_graph.get_pairs_for("rising", active="both")[0]
        row = _row(loaded._rise_results_model, 0)
        assert row[COL_ORIG_FIRST] == str(pair.orig_first_frame())
        assert row[COL_DISP_FIRST] == str(pair.disp_first_frame())

        moved = pair.display.auto - 1
        loaded._edits.load([ManualEdit(
            "display", "rising", pair.display.auto, first_frame=moved, full_frame=moved)])
        loaded.brightness_graph.set_manual_edits(loaded._manual_edits)
        assert _row(loaded._rise_results_model, 0)[COL_DISP_FIRST] == str(moved)

    def test_headers_do_not_bold_only_the_populated_panel(self, loaded, qtbot):
        """Qt bolds the header section holding the current item, so a panel
        with rows rendered bold while an empty one didn't — reading as a
        deliberate distinction that was never intended."""
        analyze(loaded, qtbot)
        for name in ("rise_results_table", "fall_results_table"):
            header = getattr(loaded, name).horizontalHeader()
            assert not header.highlightSections()

    def test_instantaneous_clip_reports_the_anchor_delta(self, loaded, qtbot):
        """Compatibility check on the real synthetic clip: square-wave
        transitions make first-pixel = anchor, so the tool still reports
        exactly what it did before first-pixel replaced the anchor delta."""
        analyze(loaded, qtbot)
        fps = loaded.reader.fps_effective
        pair = loaded.brightness_graph.get_pairs_for("rising")[0]
        expected = f"{SYNTH_LATENCY / fps * 1000.0:.1f}"
        model = loaded._rise_results_model
        headers = [model.headerData(c, Qt.Orientation.Horizontal)
                   for c in range(model.columnCount())]
        row = {h: model.item(0, c).text() for c, h in enumerate(headers)}
        assert row["First (ms)"] == expected


# Dropped-frame gap 7 lies between frames 7 and 8: of _multi_pair_arrays'
# flashes only the first rising one (6 -> 8) spans it.
FLAGGING_GAP = (7,)


class TestQualityBanner:
    def test_hidden_for_a_clean_clip(self, loaded, qtbot):
        analyze(loaded, qtbot)
        assert not loaded.quality_label.isVisible()
        assert loaded.quality_label.text() == ""

    def test_flagged_measurements_read_as_a_warning(self, loaded):
        from core.timing import W_DROPPED_FRAME

        load_arrays(loaded, _multi_pair_arrays(), dropped_gaps=FLAGGING_GAP)
        text = loaded.quality_label.text()
        pairs = loaded.brightness_graph.get_pairs_for("rising", active="both")
        assert [p.is_clean() for p in pairs] == [False, True, True]

        assert loaded.quality_label.isVisible()
        assert "⚠ 1 of 6 pairs flagged" in text
        # Readable labels, not the raw slugs, and lower-cased mid-sentence.
        assert not any(slug in text for slug in WARNING_TEXT)
        assert WARNING_TEXT[W_DROPPED_FRAME][0].lower() in text

    def test_flashes_with_no_reading_are_counted(self, loaded):
        load_arrays(loaded, _no_reading_arrays())
        assert loaded.quality_label.isVisible()
        assert loaded.quality_label.text() == (
            "2 of 4 flashes have no confident reading and are left out of "
            "the statistics.")

    def test_the_count_follows_the_pinned_direction(self, loaded):
        load_arrays(loaded, _no_reading_arrays())
        loaded._results_polarity = "rising"
        loaded._update_results_table()
        assert loaded.quality_label.text().startswith("1 of 2 flashes have no")

    def test_warning_column_marks_flagged_rows_with_a_tooltip(self, loaded):
        from core.timing import W_DROPPED_FRAME

        load_arrays(loaded, _multi_pair_arrays(), dropped_gaps=FLAGGING_GAP)
        item = loaded._rise_results_model.item(0, loaded._warn_col)
        assert item.text() == "⚠"
        assert loaded._rise_results_model.item(1, loaded._warn_col).text() == ""

        # Explains what was seen rather than naming the check that fired.
        tip = item.toolTip()
        assert W_DROPPED_FRAME not in tip
        label, explanation = WARNING_TEXT[W_DROPPED_FRAME]
        assert tip.startswith(label)
        assert explanation in tip

    def test_a_no_reading_row_carries_the_detectors_reason(self, loaded):
        load_arrays(loaded, _no_reading_arrays())
        pair = loaded.brightness_graph.get_pairs_for("rising", active="both")[1]
        assert pair.note
        item = loaded._rise_results_model.item(1, loaded._warn_col)
        assert item.text() == "⚠"
        tip = item.toolTip()
        assert tip.startswith(WARNING_TEXT[W_NO_READING][0])
        assert pair.note in tip

    def test_tooltip_lists_every_flag_on_its_own_line(self, loaded):
        from core.timing import W_DROPPED_FRAME

        pair = Measurement(
            "rising", Point(10, 10), Point(13, 13),
            span_warnings=(W_DROPPED_FRAME, "not-a-known-slug"),
        )
        model = loaded._rise_results_model
        loaded._populate_results_model(model, [pair], 240.0, set())
        tip = model.item(0, loaded._warn_col).toolTip()
        assert len(tip.splitlines()) == 2
        assert tip.splitlines()[0].startswith(WARNING_TEXT[W_DROPPED_FRAME][0])
        # A slug with no text is shown raw rather than dropped.
        assert tip.splitlines()[1] == "not-a-known-slug"

    def test_every_warning_slug_has_human_text(self):
        """A slug with no entry falls through to the UI raw. These four are
        every slug a Measurement can carry; `tracking-lost` only with Track
        ROIs on, `placed-by-hand` only once the user has placed a Display
        point."""
        from core.analysis import W_PLACED, W_TRACKING_LOST
        from core.timing import W_DROPPED_FRAME

        assert set(WARNING_TEXT) == {
            W_NO_READING, W_PLACED, W_DROPPED_FRAME, W_TRACKING_LOST}


class TestNoReadingRows:
    """A flash with no confident reading keeps its row, shows that it has no
    number, and takes no part in the statistics or in Exclude."""

    def test_the_row_shows_a_dash_and_no_reading(self, loaded):
        load_arrays(loaded, _no_reading_arrays())
        model = loaded._rise_results_model
        assert model.rowCount() == 2
        row = _row(model, 1)
        assert row[COL_ORIG_FIRST] == "15"
        assert row[COL_DISP_FIRST] == "—"
        assert row["First (ms)"] == "no reading"

    def test_its_exclude_cell_has_no_checkbox(self, loaded):
        load_arrays(loaded, _no_reading_arrays())
        model = loaded._rise_results_model
        assert model.item(0, loaded._exclude_col).isCheckable()
        assert not model.item(1, loaded._exclude_col).isCheckable()

    def test_the_summary_skips_it(self, loaded):
        load_arrays(loaded, _no_reading_arrays())
        fps = loaded.reader.fps_effective
        read = loaded.brightness_graph.get_pairs_for("rising", active="both")[0]
        expected = f"{read.first_delta_ms(fps):.1f} ms"
        assert [loaded._rise_summary_model.item(0, c).text() for c in range(1, 5)] == [expected] * 4

    def test_a_panel_with_only_unread_flashes_shows_the_placeholder(self, loaded):
        orig, _ = _no_reading_arrays()
        load_arrays(loaded, (orig, np.full(len(orig), 20.0)))
        assert loaded._rise_results_model.rowCount() == 2
        assert [loaded._rise_summary_model.item(0, c).text() for c in range(1, 5)] == ["--.- ms"] * 4

    def test_exclude_flagged_leaves_it_alone(self, loaded):
        load_arrays(loaded, _no_reading_arrays())
        # Nothing with a reading is flagged, so there is nothing to exclude.
        assert not loaded.rise_exclude_flagged_btn.isEnabled()
        loaded.rise_panel._on_exclude_flagged()
        assert loaded._rise_excluded == set()

    def test_exclude_flagged_takes_the_flagged_reading_and_not_the_unread(self, loaded):
        # Gap 5 lies between frames 5 and 6: the rising flash 5 -> 7 spans it.
        load_arrays(loaded, _no_reading_arrays(), dropped_gaps=(5,))
        assert loaded.rise_exclude_flagged_btn.isEnabled()
        loaded.rise_exclude_flagged_btn.click()
        assert loaded._rise_excluded == {0}
        assert not loaded.rise_exclude_flagged_btn.isEnabled()

    def test_the_pairs_label_counts_them_apart(self, loaded):
        load_arrays(loaded, _no_reading_arrays())
        assert loaded.pairs_label.text() == "2 pairs  |  2 no confident reading"

    def test_the_pairs_label_without_any(self, loaded):
        load_arrays(loaded, _multi_pair_arrays())
        assert loaded.pairs_label.text() == "6 pairs"

    def test_the_unmatched_buttons_walk_them(self, loaded, qtbot):
        analyze(loaded, qtbot)   # enables the buttons
        load_arrays(loaded, _no_reading_arrays())
        loaded.show_frame(0)
        qtbot.mouseClick(loaded.next_unmatched_button, Qt.MouseButton.LeftButton)
        assert loaded.timeline.current_frame == 15
        qtbot.mouseClick(loaded.next_unmatched_button, Qt.MouseButton.LeftButton)
        assert loaded.timeline.current_frame == 20
        qtbot.mouseClick(loaded.prev_unmatched_button, Qt.MouseButton.LeftButton)
        assert loaded.timeline.current_frame == 15

    def test_the_playhead_on_one_tints_no_row(self, loaded):
        load_arrays(loaded, _no_reading_arrays())
        seen = []
        loaded.brightness_graph.playhead_pair_changed.connect(seen.append)
        loaded.brightness_graph.set_frame(5)
        loaded.brightness_graph.set_frame(15)
        assert seen[-1] is None


class TestDetectionWarnings:
    """What the detector could not read is said once, on the completion
    notice."""

    def test_no_source_transitions(self, loaded):
        flat = np.full(60, 20.0)
        finish(loaded, flat, flat, 0)
        text = loaded.message_label.text()
        assert text.startswith("Warning: no transitions of the source were found")
        assert "Analysis complete" in text

    def test_most_flashes_of_a_direction_unread(self, loaded):
        orig, _ = _no_reading_arrays()
        finish(loaded, orig, np.full(len(orig), 20.0), 0)
        text = loaded.message_label.text()
        assert text.startswith("Warning: ")
        assert "have no confident reading" in text
        assert "must each be longer than the latency" in text

    def test_a_clean_clip_has_no_warning(self, loaded):
        finish(loaded, *_multi_pair_arrays(), 0)
        assert loaded.message_label.text().startswith("Analysis complete")

    def test_an_edit_does_not_bring_it_back(self, loaded):
        orig, _ = _no_reading_arrays()
        finish(loaded, orig, np.full(len(orig), 20.0), 0)
        loaded._post_message("something newer")
        loaded.brightness_graph.set_manual_edits([])
        assert loaded.message_label.text() == "something newer"


class TestExcludeFlagged:
    def _load_flagged(self, win):
        load_arrays(win, _multi_pair_arrays(), dropped_gaps=FLAGGING_GAP)
        pairs = win.brightness_graph.get_pairs_for("rising", active="both")
        assert [p.is_clean() for p in pairs] == [False, True, True]
        return pairs

    def test_button_disabled_when_nothing_is_flagged(self, loaded, qtbot):
        analyze(loaded, qtbot)
        assert not loaded.rise_exclude_flagged_btn.isEnabled()

    def test_excludes_exactly_the_flagged_pairs(self, loaded):
        pairs = self._load_flagged(loaded)
        expected = {i for i, p in enumerate(pairs) if not p.is_clean()}
        assert loaded.rise_exclude_flagged_btn.isEnabled()
        loaded.rise_exclude_flagged_btn.click()
        assert loaded._rise_excluded == expected

    def test_uses_the_same_exclusion_machinery_as_the_checkboxes(self, loaded):
        """No new mechanism: the graph muting, the Clear All button and the CSV
        Excluded column all keep working because this just ticks the boxes."""
        pairs = self._load_flagged(loaded)
        flagged = {i for i, p in enumerate(pairs) if not p.is_clean()}
        loaded.rise_exclude_flagged_btn.click()
        for i in flagged:
            item = loaded._rise_results_model.item(i, loaded._exclude_col)
            assert item.checkState() == Qt.CheckState.Checked
        assert loaded.rise_clear_excluded_btn.isEnabled()
        loaded.rise_clear_excluded_btn.click()
        assert loaded._rise_excluded == set()

    def test_button_disables_once_everything_flagged_is_excluded(self, loaded):
        self._load_flagged(loaded)
        loaded.rise_exclude_flagged_btn.click()
        assert not loaded.rise_exclude_flagged_btn.isEnabled()


# --------------------------------------------------- manual transition editing
#
# The review loop is the deliverable, so there is a test per binding: analyze,
# walk the transitions with the arrow keys, correct what is wrong, and have the
# corrections outlive every parameter change and the app itself.
#
# A marker is one point: the first frame that shows the change.

SHIFT = Qt.KeyboardModifier.ShiftModifier


def cli_args(**overrides):
    """An argparse namespace with everything omitted, then the given flags —
    the shape main() hands apply_cli_args."""
    args = SimpleNamespace(
        fps=None, direction=None, roi_original=None, roi_display=None,
        min_delta=None, min_spacing=None, max_latency=None, edge_sigma=None,
        in_point=None, out_point=None, no_sidecar=False,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


@pytest.fixture(autouse=True)
def _no_stale_sidecar(synth_video):
    """synth_video is session-scoped, so a sidecar written beside it would be
    restored into every later test that opens the clip."""
    paths = (sidecar_path_for(synth_video), backup_path_for(synth_video))
    for path in paths:
        path.unlink(missing_ok=True)
    yield
    for path in paths:
        path.unlink(missing_ok=True)


def reviewed(win, qtbot):
    """Analyzed, with the first transition selected the way pressing ↓ does."""
    analyze(win, qtbot)
    win.show_frame(0)
    qtbot.keyClick(win, Qt.Key.Key_Down)
    return win


class TestReviewNavigation:
    def test_next_transition_selects_what_it_lands_on(self, loaded, qtbot):
        analyze(loaded, qtbot)
        loaded.show_frame(0)
        qtbot.keyClick(loaded, Qt.Key.Key_Down)
        target = loaded.brightness_graph.selection()
        assert target is not None
        assert loaded.brightness_graph.marker_frame(target) == loaded.timeline.current_frame

    def test_walking_back_selects_too(self, loaded, qtbot):
        reviewed(loaded, qtbot)
        qtbot.keyClick(loaded, Qt.Key.Key_Down)
        second = loaded.brightness_graph.selection()
        qtbot.keyClick(loaded, Qt.Key.Key_Up)
        assert loaded.brightness_graph.selection() != second

    def test_plain_arrows_step_the_playhead_without_touching_the_selection(self, loaded, qtbot):
        """The verification keys: stepping a frame either side of a marker to
        judge it must not cost the user their hold on it."""
        reviewed(loaded, qtbot)
        target = loaded.brightness_graph.selection()
        qtbot.keyClick(loaded, Qt.Key.Key_Left)
        qtbot.keyClick(loaded, Qt.Key.Key_Left)
        assert loaded.brightness_graph.selection() == target

    def test_clicking_a_results_row_selects_that_transition(self, loaded, qtbot):
        analyze(loaded, qtbot)
        index = loaded._rise_results_proxy.index(0, loaded._orig_frame_col)
        loaded._on_results_row_clicked(index)
        target = loaded.brightness_graph.selection()
        assert target is not None and target.roi == "original"

    def test_escape_clears_the_selection(self, loaded, qtbot):
        reviewed(loaded, qtbot)
        qtbot.keyClick(loaded, Qt.Key.Key_Escape)
        assert loaded.brightness_graph.selection() is None

    def test_escape_still_cancels_a_running_extraction(self, loaded, qtbot):
        """Cancel outranks clearing a selection — Escape during a long decode
        has always meant "stop", and must keep meaning it."""
        loaded._on_analyze_clicked()
        qtbot.keyClick(loaded, Qt.Key.Key_Escape)
        qtbot.waitUntil(lambda: loaded._extractor is None, timeout=10000)
        assert loaded.brightness_graph.get_pairs() == []


class TestNudging:
    def test_shift_right_moves_the_marker_and_the_reported_latency(self, loaded, qtbot):
        reviewed(loaded, qtbot)
        target = loaded.brightness_graph.selection()
        before_frames = loaded.brightness_graph.point_for(target).frame
        before_ms = loaded._rise_results_model.item(0, 5).text()

        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)

        after = loaded.brightness_graph.point_for(target).frame
        assert after == before_frames + 1
        assert loaded._rise_results_model.item(0, 5).text() != before_ms

    def test_the_playhead_follows_the_marker(self, loaded, qtbot):
        reviewed(loaded, qtbot)
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)
        target = loaded.brightness_graph.selection()
        moved = loaded.brightness_graph.point_for(target).frame
        assert loaded.timeline.current_frame == moved

    def test_shift_up_and_down_do_nothing(self, loaded, qtbot):
        """They chose between a transition's two points when it had two. They
        must not fall through to plain Up/Down and walk the selection away."""
        reviewed(loaded, qtbot)
        target = loaded.brightness_graph.selection()
        frame = loaded.timeline.current_frame
        qtbot.keyClick(loaded, Qt.Key.Key_Down, SHIFT)
        qtbot.keyClick(loaded, Qt.Key.Key_Up, SHIFT)
        assert loaded.brightness_graph.selection() == target
        assert loaded.timeline.current_frame == frame

    def test_a_display_marker_nudges_too(self, loaded, qtbot):
        reviewed(loaded, qtbot)
        qtbot.keyClick(loaded, Qt.Key.Key_Down)
        target = loaded.brightness_graph.selection()
        assert target.roi == "display"
        before = loaded.brightness_graph.point_for(target).frame
        qtbot.keyClick(loaded, Qt.Key.Key_Left, SHIFT)
        point = loaded.brightness_graph.point_for(target)
        assert (point.frame, point.auto, point.manual) == (before - 1, before, True)

    def test_m_snaps_the_marker_to_the_playhead(self, loaded, qtbot):
        """The fast path when a marker is badly placed: scrub to the frame that
        is actually right, press M."""
        reviewed(loaded, qtbot)
        target = loaded.brightness_graph.selection()
        loaded.show_frame(loaded.timeline.current_frame - 3)
        qtbot.keyClick(loaded, Qt.Key.Key_M)
        assert loaded.brightness_graph.point_for(target).frame == loaded.timeline.current_frame

    def test_nudging_with_nothing_selected_only_says_so(self, loaded, qtbot):
        analyze(loaded, qtbot)
        before = list(loaded.brightness_graph.get_pairs())
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)
        assert loaded.brightness_graph.get_pairs() == before
        assert "Select a transition marker first" in loaded.message_label.text()

    def test_an_edited_pair_is_marked_in_the_results_table(self, loaded, qtbot):
        reviewed(loaded, qtbot)
        assert loaded._rise_results_model.item(0, loaded._manual_col).text() == ""
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)
        assert loaded._rise_results_model.item(0, loaded._manual_col).text() == "✎"

    def test_reset_restores_the_measured_frames(self, loaded, qtbot):
        reviewed(loaded, qtbot)
        target = loaded.brightness_graph.selection()
        before = loaded.brightness_graph.point_for(target).frame
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)
        loaded._reset_selected()
        assert loaded.brightness_graph.point_for(target).frame == before
        assert loaded._manual_edits == []

    def test_reset_all_discards_everything(self, loaded, qtbot):
        reviewed(loaded, qtbot)
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)
        qtbot.keyClick(loaded, Qt.Key.Key_Down)
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)
        assert len(loaded._manual_edits) == 2
        loaded._reset_all_edits()
        assert loaded._manual_edits == []


class TestDeleteTransition:
    def test_delete_drops_the_pair_and_restore_brings_it_back(self, loaded, qtbot):
        reviewed(loaded, qtbot)
        before = len(loaded.brightness_graph.get_pairs())
        qtbot.keyClick(loaded, Qt.Key.Key_Delete)
        assert len(loaded.brightness_graph.get_pairs()) == before - 1
        qtbot.keyClick(loaded, Qt.Key.Key_Delete)
        assert len(loaded.brightness_graph.get_pairs()) == before
        assert loaded._manual_edits == []

    def test_a_deleted_cross_can_be_clicked_and_restored(self, loaded, qtbot):
        """Regression: once the selection had moved off a deleted transition,
        clicking its × cleared the selection instead of selecting it, and
        Reset All was the only undo left."""
        from tests.test_brightness_graph import _move, _press, _release

        loaded.show()
        qtbot.waitExposed(loaded)
        reviewed(loaded, qtbot)
        g = loaded.brightness_graph
        before = len(g.get_pairs())
        deleted = g.selection()
        qtbot.keyClick(loaded, Qt.Key.Key_Delete)
        assert len(g.get_pairs()) == before - 1
        qtbot.keyClick(loaded, Qt.Key.Key_Down)
        assert g.selection() is not None and g.selection() != deleted

        frame = g.marker_frame(deleted)
        pos = g.mapFromScene(g._vb.mapViewToScene(QPointF(frame, g._marker_y(deleted))))
        _move(g, pos)
        _press(g, pos)
        _release(g, pos)
        assert g.selection() == deleted
        assert loaded.timeline.current_frame == frame
        assert loaded.edit_panel.delete_btn.text() == "Restore"

        qtbot.keyClick(loaded, Qt.Key.Key_Delete)
        assert len(g.get_pairs()) == before
        assert loaded._manual_edits == []

    def test_delete_on_a_display_marker_only_says_what_to_do(self, loaded, qtbot):
        reviewed(loaded, qtbot)
        qtbot.keyClick(loaded, Qt.Key.Key_Down)
        assert loaded.brightness_graph.selection().roi == "display"
        before = list(loaded.brightness_graph.get_pairs())
        qtbot.keyClick(loaded, Qt.Key.Key_Delete)
        assert loaded.brightness_graph.get_pairs() == before
        assert loaded._manual_edits == []
        text = loaded.message_label.text()
        assert "Move it" in text and "Exclude" in text
        assert loaded.edit_panel.delete_btn.text() != "Restore"

    def test_a_deleted_transition_stays_selected_so_it_can_be_undone(self, loaded, qtbot):
        reviewed(loaded, qtbot)
        qtbot.keyClick(loaded, Qt.Key.Key_Delete)
        target = loaded.brightness_graph.selection()
        assert target is not None
        assert loaded.brightness_graph.is_deleted(target)
        assert loaded.edit_panel.delete_btn.text() == "Restore"


class TestOriginalIsCalledOriginal:
    """The ROI is "Original" on every other control (Set Original ROI, Original
    1st Pixel, the graph legend); the edit panel and its messages said
    "Source"."""

    def test_the_panel_the_messages_and_the_tooltip_say_original(self, loaded, qtbot):
        reviewed(loaded, qtbot)
        assert loaded.brightness_graph.selection().roi == "original"
        assert loaded.edit_panel.title_label.text().startswith("Original ")

        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)
        assert loaded.message_label.text().startswith("Original ")
        tooltip = loaded._rise_results_model.item(0, loaded._manual_col).toolTip()
        assert tooltip.startswith("Placed by hand: original.")

        qtbot.keyClick(loaded, Qt.Key.Key_Delete)
        assert loaded.message_label.text().startswith("Deleted Original ")
        qtbot.keyClick(loaded, Qt.Key.Key_Delete)
        assert loaded.message_label.text().startswith("Restored Original ")
        for text in (loaded.edit_panel.title_label.text(), loaded.message_label.text(), tooltip):
            assert "ource" not in text


class TestEditPanelReadout:
    def test_the_panel_shows_the_frame_and_the_automatic_value(self, loaded, qtbot):
        reviewed(loaded, qtbot)
        assert "auto" not in loaded.edit_panel.first_label.text()
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)
        assert "first-light" in loaded.edit_panel.first_label.text()
        assert not hasattr(loaded.edit_panel, "full_label")
        # The automatic frame is shown beside the chosen one, which is what
        # makes Reset a meaningful offer.
        assert "auto" in loaded.edit_panel.first_label.text()

    def test_the_panel_is_inert_with_nothing_selected(self, window):
        assert window.edit_panel.title_label.text() == "No transition selected"
        assert not window.edit_panel.nudge_fwd_btn.isEnabled()

    def test_the_panel_buttons_do_what_the_keys_do(self, loaded, qtbot):
        reviewed(loaded, qtbot)
        target = loaded.brightness_graph.selection()
        before = loaded.brightness_graph.point_for(target).frame
        loaded.edit_panel.nudge_fwd_btn.click()
        assert loaded.brightness_graph.point_for(target).frame == before + 1


class TestExclusionsSurviveANudge:
    def test_a_nudge_keeps_the_exclude_ticks(self, loaded, qtbot):
        """A flash is known by the detector's frames, which nudging never
        touches, so the positional exclusion indices still mean what they meant. Clearing them
        on every keypress would make the two features unusable together."""
        reviewed(loaded, qtbot)
        loaded._rise_results_model.item(0, loaded._exclude_col).setCheckState(
            Qt.CheckState.Checked)
        assert loaded._rise_excluded == {0}
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)
        assert loaded._rise_excluded == {0}

    def test_a_deletion_clears_them(self, loaded, qtbot):
        """A deletion removes a flash, so a position no longer means what it
        did and the ticks have to go."""
        reviewed(loaded, qtbot)
        loaded._rise_results_model.item(0, loaded._exclude_col).setCheckState(
            Qt.CheckState.Checked)
        qtbot.keyClick(loaded, Qt.Key.Key_Delete)
        assert loaded._rise_excluded == set()


class TestSidecar:
    def test_nothing_is_written_before_an_analysis(self, loaded):
        """Opening and scrubbing footage must not drop files beside it."""
        loaded._save_sidecar()
        assert not sidecar_path_for(loaded.reader.metadata.path).exists()

    def test_settings_are_written_after_an_analysis(self, loaded, qtbot):
        analyze(loaded, qtbot)
        loaded._save_sidecar()
        state = load_session(loaded.reader.metadata.path)
        assert state is not None
        assert state.roi_original == (ROI_ORIG.x, ROI_ORIG.y, ROI_ORIG.width, ROI_ORIG.height)
        assert state.fps == loaded.fps_spin.value()

    def test_manual_edits_are_written(self, loaded, qtbot):
        reviewed(loaded, qtbot)
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)
        loaded._save_sidecar()
        state = load_session(loaded.reader.metadata.path)
        assert state.manual_edits == loaded._manual_edits

    def test_reopening_restores_settings_and_edits(self, loaded, qtbot, synth_video):
        reviewed(loaded, qtbot)
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)
        loaded.fps_spin.setValue(48.0)
        loaded._save_sidecar()
        edits = list(loaded._manual_edits)

        loaded.open_file(synth_video)
        assert loaded._manual_edits == edits
        assert loaded.fps_spin.value() == 48.0
        assert loaded.frame_view.get_roi("original") == ROI_ORIG
        # Restoring must not start a decode pass on its own.
        assert loaded._extractor is None
        assert loaded.brightness_graph.get_pairs() == []

    def test_a_cli_flag_beats_the_sidecar_and_omitted_ones_come_from_it(
        self, loaded, qtbot, synth_video
    ):
        analyze(loaded, qtbot)
        loaded.fps_spin.setValue(48.0)
        loaded.timeline.set_in_point(7)
        loaded._save_sidecar()

        loaded.open_file(synth_video)
        loaded.apply_cli_args(cli_args(fps=120.0))
        assert loaded.fps_spin.value() == 120.0   # the flag the user typed
        assert loaded.timeline.in_point == 7      # the one they didn't

    def test_no_sidecar_neither_reads_nor_writes(self, window, qtbot, synth_video):
        window.open_file(synth_video)
        window.frame_view.set_roi("original", ROI_ORIG)
        window.frame_view.set_roi("display", ROI_DISP)
        analyze(window, qtbot)
        window.timeline.set_in_point(4)
        window._save_sidecar()
        assert load_session(synth_video).in_point == 4

        window.set_sidecar_enabled(False)
        window.open_file(synth_video)
        assert window.timeline.in_point == 0      # the file's 4 was not read
        window.timeline.set_in_point(9)
        window._save_sidecar()
        assert load_session(synth_video).in_point == 4   # and nothing written

    def test_an_unwritable_location_is_reported_not_raised(self, loaded, qtbot, monkeypatch):
        """A read-only card or a vanished network share must not interrupt a
        review pass — the measurement is unaffected either way."""
        analyze(loaded, qtbot)

        def boom(*_args, **_kwargs):
            raise OSError("read-only file system")

        monkeypatch.setattr("ui.main_window.save_session", boom)
        loaded._save_sidecar()
        assert "Could not save settings" in loaded.message_label.text()


class TestEditPanelEdgeCases:
    def test_reset_is_offered_whenever_an_edit_exists(self, loaded, qtbot):
        """Even a marker nudged away and back still carries a pinned value, so
        Reset keyed on "do the frames differ" would leave no way to clear it."""
        reviewed(loaded, qtbot)
        assert not loaded.edit_panel.reset_btn.isEnabled()
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)
        qtbot.keyClick(loaded, Qt.Key.Key_Left, SHIFT)
        assert loaded._manual_edits          # still pinned, back at the auto frames
        assert loaded.edit_panel.reset_btn.isEnabled()

    def test_a_deleted_transition_shows_no_position_count(self, loaded, qtbot):
        """It is not one of the stops Up/Down walks, so "transition 0 of 4"
        would be a lie."""
        reviewed(loaded, qtbot)
        qtbot.keyClick(loaded, Qt.Key.Key_Delete)
        title = loaded.edit_panel.title_label.text()
        assert "deleted" in title
        assert "transition 0" not in title

    def test_the_panel_agrees_with_the_ring_on_a_deleted_transition(self, loaded, qtbot):
        """A ring on the graph with "No transition selected" underneath would
        be the panel and the graph disagreeing about what is selected."""
        reviewed(loaded, qtbot)
        qtbot.keyClick(loaded, Qt.Key.Key_Delete)
        assert loaded._selection_info() is not None
        assert loaded.edit_panel.title_label.text() != "No transition selected"

def _three_flash_arrays(shift=0):
    """Source: dark 10, bright 10, three times over, moved `shift` frames
    later; the display three frames behind it. Rising at 10, 30, 50."""
    orig = np.array(([20.0] * 10 + [220.0] * 10) * 3 + [20.0] * 10)
    return np.roll(orig, shift), np.roll(orig, shift + 3)


class TestManualEditStaysOnItsTransition:
    """A deleted flash stays deleted, and stays the same flash, when the clip
    is analyzed again."""

    DELETED = [ManualEdit("original", "rising", 30, deleted=True)]

    def _reviewed(self, win):
        finish(win, *_three_flash_arrays(), 0)
        g = win.brightness_graph
        assert self._pairs(win) == [(10, 13), (30, 33), (50, 53)]
        assert g.select_frame(30)
        win._delete_selected()
        assert win._manual_edits == self.DELETED
        assert self._pairs(win) == [(10, 13), (50, 53)]
        return g

    @staticmethod
    def _pairs(win):
        return [
            (p.orig_first_frame(), p.disp_first_frame())
            for p in win.brightness_graph.get_pairs_for("rising")
        ]

    def test_reanalysis_keeps_the_edit(self, loaded, qtbot):
        g = self._reviewed(loaded)
        finish(loaded, *_three_flash_arrays(), 0)
        assert loaded._manual_edits == self.DELETED
        assert g.get_manual_edits() == self.DELETED
        assert self._pairs(loaded) == [(10, 13), (50, 53)]

    def test_the_controller_follows_a_transition_that_moved(self, loaded, qtbot):
        g = self._reviewed(loaded)
        finish(loaded, *_three_flash_arrays(shift=2), 0)
        moved = [ManualEdit("original", "rising", 32, deleted=True)]
        assert loaded._manual_edits == moved == g.get_manual_edits()
        assert self._pairs(loaded) == [(12, 15), (52, 55)]

    def test_opening_a_file_resets_the_previous_anchors(self, loaded, qtbot, synth_video):
        self._reviewed(loaded)
        loaded.set_sidecar_enabled(False)
        loaded.open_file(synth_video)
        assert loaded.brightness_graph._detected_anchors == {}
        assert loaded._manual_edits == []


class TestAnalysisIsOnePass:
    def _count(self, win):
        fired = []
        win.brightness_graph.pairs_updated.connect(lambda: fired.append(1))
        return fired

    def test_pairs_updated_fires_once_per_analysis(self, loaded, qtbot):
        loaded._results_polarity = "both"
        fired = self._count(loaded)
        finish(loaded, *_multi_pair_arrays(), 0)
        assert len(fired) == 1
        assert loaded._rise_results_model.rowCount() == 3


class TestOutOfRangeSettings:
    """A value a spinbox cannot show must not be the one analysis runs at."""

    @pytest.mark.parametrize("flag, value, shown, spin", [
        ("fps", 50000.0, "20000.0", "fps_spin"),
        ("fps", 0.0, "1.0", "fps_spin"),
    ])
    def test_each_clamped_flag_is_reported(self, loaded, flag, value, shown, spin):
        loaded.apply_cli_args(cli_args(**{flag: value}))
        name = flag.replace("_", "-")
        assert (
            f"--{name} {value} is out of range and was clamped to {shown}"
            in loaded.message_label.text()
        )
        assert str(getattr(loaded, spin).value()) == shown

    def test_a_clamped_saved_value_is_not_blamed_on_the_command_line(self, loaded):
        loaded._apply_settings(cli_args(fps=50000.0), source="sidecar")
        text = loaded.message_label.text()
        assert "the saved fps 50000.0 is out of range and was clamped to 20000.0" in text
        assert "--fps" not in text

    def test_in_range_values_produce_no_warning(self, loaded):
        loaded.apply_cli_args(cli_args(fps=239.76, in_point=3, out_point=30))
        assert "Warning" not in loaded.message_label.text()
        assert "clamped" not in loaded.message_label.text()

    def test_a_value_too_big_for_a_c_int_is_clamped_not_raised(self, loaded):
        loaded.apply_cli_args(cli_args(in_point=10**20, fps=float("inf")))
        assert loaded.timeline.in_point < loaded.timeline.out_point
        assert loaded.fps_spin.value() == 20000.0

    def test_a_nan_fps_is_ignored_and_reported(self, loaded):
        before = loaded.fps_spin.value()
        loaded.apply_cli_args(cli_args(fps=float("nan")))
        assert loaded.fps_spin.value() == before
        assert "--fps nan is not a number" in loaded.message_label.text()


def _pending(win) -> bool:
    return win._sidecar_timer.isActive()


class TestSidecarFlush:
    """Saves are debounced 500 ms; the last change must not be lost when the
    window closes or another clip is opened inside that window."""

    def test_closing_writes_a_pending_save(self, loaded, qtbot, synth_video):
        """Regression: closeEvent never flushed the debounce timer."""
        analyze(loaded, qtbot)
        loaded._save_sidecar()
        loaded.fps_spin.setValue(48.0)
        assert _pending(loaded)
        assert load_session(synth_video).fps != 48.0
        loaded.close()
        assert load_session(synth_video).fps == 48.0
        assert not _pending(loaded)

    def test_closing_with_nothing_pending_writes_nothing(self, loaded, qtbot, synth_video):
        analyze(loaded, qtbot)
        loaded._sidecar_timer.stop()
        loaded.close()
        assert not sidecar_path_for(synth_video).exists()

    def test_opening_another_clip_saves_the_old_one_first(
        self, loaded, qtbot, synth_video, tmp_path
    ):
        """Regression: open_file reset _analyzed_once for the new clip, so the
        old clip's pending save was dropped when the timer fired."""
        other = str(tmp_path / "other.mp4")
        shutil.copyfile(synth_video, other)
        reviewed(loaded, qtbot)
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)
        loaded.fps_spin.setValue(48.0)
        edits = list(loaded._manual_edits)
        assert edits and _pending(loaded)
        assert not sidecar_path_for(synth_video).exists()

        loaded.open_file(other)

        def check():
            state = load_session(synth_video)
            assert state is not None
            assert state.fps == 48.0
            assert state.manual_edits == edits
            # The old clip's state, not the cleared state of the teardown.
            assert state.roi_original == (
                ROI_ORIG.x, ROI_ORIG.y, ROI_ORIG.width, ROI_ORIG.height)
            assert state.roi_display is not None
            assert not sidecar_path_for(other).exists()

        check()
        assert not _pending(loaded)   # the teardown scheduled nothing
        qtbot.wait(700)               # and nothing fires late either
        check()

    def test_reopening_the_same_clip_within_the_debounce_keeps_the_change(
        self, loaded, qtbot, synth_video
    ):
        analyze(loaded, qtbot)
        loaded.fps_spin.setValue(48.0)
        loaded.open_file(synth_video)
        assert loaded.fps_spin.value() == 48.0
        assert loaded.frame_view.get_roi("original") == ROI_ORIG
        qtbot.wait(700)
        assert load_session(synth_video).roi_original is not None

    def test_a_failed_open_leaves_the_pending_save_pending(self, loaded, qtbot, monkeypatch):
        analyze(loaded, qtbot)
        monkeypatch.setattr(
            "ui.main_window.QMessageBox.warning", lambda *a, **k: None)
        loaded.open_file("/nonexistent/nope.mp4")
        assert _pending(loaded) and loaded._analyzed_once


def _rewrite_sidecar(video_path, **changes):
    """Edit the saved JSON in place; `clip` changes merge into the fingerprint."""
    path = sidecar_path_for(video_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["clip"].update(changes.pop("clip", {}))
    raw.update(changes)
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path.read_text(encoding="utf-8")


class TestSidecarBelongsToTheFootage:
    def _saved_review(self, win, qtbot):
        reviewed(win, qtbot)
        qtbot.keyClick(win, Qt.Key.Key_Right, SHIFT)
        win.fps_spin.setValue(48.0)
        # The debounce has fired: nothing is pending, so the open_file that
        # follows has nothing to flush over the file the test is about to edit.
        win._sidecar_timer.stop()
        win._save_sidecar()
        assert load_session(win.reader.metadata.path).manual_edits

    def test_the_saved_fingerprint_matches_the_clip(self, loaded, qtbot, synth_video):
        analyze(loaded, qtbot)
        loaded._save_sidecar()
        state = load_session(synth_video)
        assert state.clip is not None
        assert state.clip.size_bytes == Path(synth_video).stat().st_size
        assert belongs_to(state, loaded._clip_fingerprint())

    def test_a_sidecar_for_different_footage_is_not_restored(self, loaded, qtbot, synth_video):
        """Regression: a different video with the same filename silently
        inherited the old ROIs and frame-numbered manual edits."""
        self._saved_review(loaded, qtbot)
        foreign = _rewrite_sidecar(synth_video, clip={"size_bytes": 1}, fps=77.0)

        loaded.open_file(synth_video)
        assert loaded._manual_edits == []
        assert loaded.frame_view.get_roi("original") is None
        assert loaded.frame_view.get_roi("display") is None
        assert loaded.fps_spin.value() != 77.0
        # Opening alone neither touches the file nor creates a backup.
        assert sidecar_path_for(synth_video).read_text(encoding="utf-8") == foreign
        assert not backup_path_for(synth_video).exists()

        # Read after open_file has finished, show_frame(0) included.
        text = loaded.message_label.text()
        assert "different footage" in text and "Ignored synth.mp4.latency.json" in text

    @pytest.mark.parametrize("clip", [
        {"frame_count": 41}, {"width": 1920}, {"height": 1080}, {"size_bytes": 1},
    ])
    def test_each_fingerprint_value_is_checked(self, loaded, qtbot, synth_video, clip):
        self._saved_review(loaded, qtbot)
        _rewrite_sidecar(synth_video, clip=clip)
        loaded.open_file(synth_video)
        assert loaded._sidecar_is_foreign
        assert loaded._manual_edits == []

    def test_the_foreign_sidecar_is_moved_aside_before_the_first_save(
        self, loaded, qtbot, synth_video
    ):
        self._saved_review(loaded, qtbot)
        foreign = _rewrite_sidecar(synth_video, clip={"size_bytes": 1}, fps=77.0)
        backup_path_for(synth_video).write_text("an older backup", encoding="utf-8")

        loaded.open_file(synth_video)
        loaded.frame_view.set_roi("original", ROI_ORIG)
        loaded.frame_view.set_roi("display", ROI_DISP)
        analyze(loaded, qtbot)
        loaded._save_sidecar()

        assert backup_path_for(synth_video).read_text(encoding="utf-8") == foreign
        state = load_session(synth_video)
        assert belongs_to(state, loaded._clip_fingerprint())
        assert state.fps != 77.0 and state.manual_edits == []
        assert loaded._sidecar_is_foreign is False

        # Later saves belong to this footage and leave the backup alone.
        loaded.fps_spin.setValue(64.0)
        loaded._save_sidecar()
        assert backup_path_for(synth_video).read_text(encoding="utf-8") == foreign

        loaded.open_file(synth_video)
        assert loaded._sidecar_is_foreign is False
        assert loaded.fps_spin.value() == 64.0

    def test_failing_to_move_it_aside_is_reported_and_overwrites_nothing(
        self, loaded, qtbot, synth_video, monkeypatch
    ):
        self._saved_review(loaded, qtbot)
        foreign = _rewrite_sidecar(synth_video, clip={"size_bytes": 1})
        loaded.open_file(synth_video)
        loaded.frame_view.set_roi("original", ROI_ORIG)
        loaded.frame_view.set_roi("display", ROI_DISP)
        analyze(loaded, qtbot)

        def boom(*_args, **_kwargs):
            raise OSError("read-only file system")

        monkeypatch.setattr("ui.main_window.set_aside_session", boom)
        loaded._save_sidecar()
        assert "Could not save settings" in loaded.message_label.text()
        assert sidecar_path_for(synth_video).read_text(encoding="utf-8") == foreign
        assert loaded._sidecar_is_foreign is True   # the next save tries again

    def test_no_sidecar_leaves_a_foreign_file_alone(self, loaded, qtbot, synth_video):
        self._saved_review(loaded, qtbot)
        foreign = _rewrite_sidecar(synth_video, clip={"size_bytes": 1})
        loaded.set_sidecar_enabled(False)
        loaded.open_file(synth_video)
        loaded.frame_view.set_roi("original", ROI_ORIG)
        loaded.frame_view.set_roi("display", ROI_DISP)
        analyze(loaded, qtbot)
        loaded._save_sidecar()
        assert sidecar_path_for(synth_video).read_text(encoding="utf-8") == foreign
        assert not backup_path_for(synth_video).exists()


def _write_0_2_sidecar(win, synth_video, **overrides):
    """Put a 0.2.x sidecar for the synthetic clip beside it and return its
    text. The clip's source rises at 10 and falls at 25; the display follows
    three frames later.

    Its edits: the Display rising marker moved from 13 to 12; the Original
    falling marker, which 0.2.x anchored a frame late at 26, moved to 24; and
    one deleted Display transition."""
    clip = win._clip_fingerprint()
    payload = json.loads(sidecar_0_2_text(
        clip={"frame_count": clip.frame_count, "width": clip.width,
              "height": clip.height, "size_bytes": clip.size_bytes},
        edits=[
            {"roi": "display", "polarity": "rising", "anchor_frame": 13,
             "first_frame": 12, "full_frame": 12, "deleted": False},
            {"roi": "original", "polarity": "falling", "anchor_frame": 26,
             "first_frame": 24, "full_frame": 27, "deleted": False},
            {"roi": "display", "polarity": "falling", "anchor_frame": 28,
             "first_frame": None, "full_frame": None, "deleted": True},
        ],
    ))
    payload.update(
        fps=48.0, direction="both", in_point=2, out_point=38,
        roi_original=[ROI_ORIG.x, ROI_ORIG.y, ROI_ORIG.width, ROI_ORIG.height],
        roi_display=[ROI_DISP.x, ROI_DISP.y, ROI_DISP.width, ROI_DISP.height],
    )
    payload.update(overrides)
    text = json.dumps(payload, indent=2)
    sidecar_path_for(synth_video).write_text(text, encoding="utf-8")
    return text


class TestSidecarFromVersion02:
    """A sidecar written by 0.2.x: what still applies is restored, what does
    not is named, and the file is kept as .bak once this version saves."""

    def test_what_still_applies_is_restored(self, window, synth_video):
        window.open_file(synth_video)
        _write_0_2_sidecar(window, synth_video)
        window.open_file(synth_video)
        assert window.fps_spin.value() == 48.0
        assert window.frame_view.get_roi("original") == ROI_ORIG
        assert window.frame_view.get_roi("display") == ROI_DISP
        assert window.polarity_combo.currentData() == "both"
        assert (window.timeline.in_point, window.timeline.out_point) == (2, 38)
        # Restoring starts no analysis.
        assert window._extractor is None
        assert window.brightness_graph.get_pairs() == []

    def test_the_notice_says_what_was_ignored_and_dropped(self, window, synth_video):
        window.open_file(synth_video)
        _write_0_2_sidecar(window, synth_video)
        window.open_file(synth_video)
        text = window.message_label.text()
        assert text.startswith(
            "Warning: Min Spacing, Edge Sensitivity, Max Latency are no longer "
            "used and were ignored; 1 deleted transition was dropped")
        assert "Restored settings from synth.mp4.latency.json (2 manual edits)" in text
        assert "will be kept as synth.mp4.latency.json.bak" in text
        assert MESSAGE_COLORS["warning"] in window.message_label.styleSheet()

    def test_a_setting_that_was_automatic_is_not_named(self, window, synth_video):
        window.open_file(synth_video)
        _write_0_2_sidecar(window, synth_video, max_latency=None, min_delta=14)
        window.open_file(synth_video)
        text = window.message_label.text()
        assert "Min ΔBrightness, Min Spacing, Edge Sensitivity are no longer" in text
        assert "Max Latency" not in text

    def test_with_nothing_to_report_it_is_a_plain_notice(self, window, synth_video):
        window.open_file(synth_video)
        _write_0_2_sidecar(
            window, synth_video, min_delta=None, min_spacing=None,
            edge_sigma=None, max_latency=None, manual_edits=[])
        window.open_file(synth_video)
        text = window.message_label.text()
        assert text.startswith("Restored settings from synth.mp4.latency.json. ")
        assert "will be kept as synth.mp4.latency.json.bak" in text
        assert "Warning" not in text

    def test_opening_alone_leaves_the_file_as_it_was(self, window, synth_video):
        window.open_file(synth_video)
        old = _write_0_2_sidecar(window, synth_video)
        window.open_file(synth_video)
        window._save_sidecar()   # nothing analyzed yet: writes nothing
        assert sidecar_path_for(synth_video).read_text(encoding="utf-8") == old
        assert not backup_path_for(synth_video).exists()

    def test_moved_markers_are_rebound_on_the_first_analyze(self, window, qtbot, synth_video):
        window.open_file(synth_video)
        _write_0_2_sidecar(window, synth_video)
        window.open_file(synth_video)
        analyze(window, qtbot)
        # The Original falling edit was anchored at 26 by 0.2.x; this
        # detector's frame for that transition is 25, and the edit follows.
        assert window._manual_edits == [
            ManualEdit("display", "rising", 13, first_frame=12, full_frame=12),
            ManualEdit("original", "falling", 25, first_frame=24, full_frame=27),
        ]
        rise = window.brightness_graph.get_pairs_for("rising")[0]
        fall = window.brightness_graph.get_pairs_for("falling")[0]
        assert (rise.orig_first_frame(), rise.disp_first_frame()) == (10, 12)
        assert (fall.orig_first_frame(), fall.disp_first_frame()) == (24, 28)
        for model in (window._rise_results_model, window._fall_results_model):
            assert model.item(0, window._manual_col).text() == "✎"

    def test_the_old_file_is_kept_as_bak_before_the_first_save(
        self, window, qtbot, synth_video
    ):
        window.open_file(synth_video)
        old = _write_0_2_sidecar(window, synth_video)
        backup_path_for(synth_video).write_text("an older backup", encoding="utf-8")
        window.open_file(synth_video)
        assert window._sidecar_is_old
        analyze(window, qtbot)
        window._sidecar_timer.stop()
        window._save_sidecar()

        assert backup_path_for(synth_video).read_text(encoding="utf-8") == old
        raw = json.loads(sidecar_path_for(synth_video).read_text(encoding="utf-8"))
        assert raw["version"] == SIDECAR_VERSION == 2
        assert raw["detector"] == "v1"
        assert "min_spacing" not in raw
        assert len(raw["manual_edits"]) == 2
        assert window._sidecar_is_old is False

        # Later saves are this version's own and leave the backup alone.
        window.fps_spin.setValue(64.0)
        window._save_sidecar()
        assert backup_path_for(synth_video).read_text(encoding="utf-8") == old

        window.open_file(synth_video)
        assert window._sidecar_is_old is False
        assert window.fps_spin.value() == 64.0
        assert "no longer used" not in window.message_label.text()
        assert ".bak" not in window.message_label.text()

    def test_failing_to_move_it_aside_overwrites_nothing(
        self, window, qtbot, synth_video, monkeypatch
    ):
        window.open_file(synth_video)
        old = _write_0_2_sidecar(window, synth_video)
        window.open_file(synth_video)
        analyze(window, qtbot)
        window._sidecar_timer.stop()

        def boom(*_args, **_kwargs):
            raise OSError("read-only file system")

        monkeypatch.setattr("ui.main_window.set_aside_session", boom)
        window._save_sidecar()
        assert "Could not save settings" in window.message_label.text()
        assert sidecar_path_for(synth_video).read_text(encoding="utf-8") == old
        assert window._sidecar_is_old is True   # the next save tries again


class _Clock:
    """Stands in for MainWindow._message_clock so a test can let the hold on a
    warning run out without sleeping."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _readout_is_intact(win) -> bool:
    return win.status_label.text().startswith("Frame: ")


class TestMessageLine:
    """Regression: one label carried the frame/time readout and every message,
    so show_frame replaced each message on the next frame change and each
    message replaced the readout."""

    def _saved_review(self, win, qtbot):
        reviewed(win, qtbot)
        qtbot.keyClick(win, Qt.Key.Key_Right, SHIFT)
        win._sidecar_timer.stop()
        win._save_sidecar()
        assert load_session(win.reader.metadata.path).manual_edits

    def test_a_frame_change_leaves_the_message_and_a_message_leaves_the_readout(self, loaded):
        loaded._post_message("something worth reading")
        assert loaded.status_label.text().startswith("Frame: 0 / 39")
        loaded.show_frame(5)
        assert loaded.status_label.text().startswith("Frame: 5 / 39")
        assert loaded.message_label.text() == "something worth reading"

    def test_the_restore_notice_survives_open_file(self, loaded, qtbot, synth_video):
        self._saved_review(loaded, qtbot)
        loaded.open_file(synth_video)
        text = loaded.message_label.text()
        assert "Restored settings from synth.mp4.latency.json" in text
        assert "1 manual edits" in text
        assert loaded._message_level == "info"
        assert loaded.status_label.text().startswith("Frame: 0 / 39")

    def test_restore_warnings_survive_open_file_ahead_of_the_notice(
        self, loaded, qtbot, synth_video
    ):
        """The off-frame ROI warning exists so the overlay is checked before
        the results are trusted. For a restored sidecar it was replaced by the
        restore notice, and that by the frame readout."""
        self._saved_review(loaded, qtbot)
        _rewrite_sidecar(
            synth_video, roi_original=[5000, 5000, 100, 100], fps=50000.0)
        loaded.open_file(synth_video)
        text = loaded.message_label.text()
        assert "the saved roi-original extends outside the video frame" in text
        assert "the saved fps 50000.0 is out of range and was clamped to 20000.0" in text
        assert "Restored settings from synth.mp4.latency.json" in text
        assert text.index("extends outside") < text.index("Restored settings")
        assert loaded._message_level == "warning"
        assert MESSAGE_COLORS["warning"] in loaded.message_label.styleSheet()
        assert _readout_is_intact(loaded)

    def test_the_different_footage_notice_is_a_warning(self, loaded, qtbot, synth_video):
        self._saved_review(loaded, qtbot)
        _rewrite_sidecar(synth_video, clip={"size_bytes": 1})
        loaded.open_file(synth_video)
        assert "different footage" in loaded.message_label.text()
        assert loaded._message_level == "warning"

    def test_opening_a_file_clears_the_previous_clips_message(self, loaded, synth_video):
        loaded._post_message("Analysis error: about the old clip", "error")
        loaded.open_file(synth_video)
        assert loaded.message_label.text() == ""

    def test_the_debounced_save_does_not_replace_the_nudge_notice(self, loaded, qtbot):
        """Regression: 500 ms after a nudge, "Settings saved to ..." replaced
        the notice saying where the marker had been moved to."""
        reviewed(loaded, qtbot)
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)
        assert "first-light" in loaded.message_label.text()
        assert loaded._sidecar_timer.isActive()
        qtbot.waitUntil(lambda: not loaded._sidecar_timer.isActive(), timeout=3000)
        assert sidecar_path_for(loaded.reader.metadata.path).exists()   # it did save
        assert "first-light" in loaded.message_label.text()
        assert "Settings saved" not in loaded.message_label.text()

    def test_the_save_confirmation_shows_when_nothing_recent_is_on_the_line(self, loaded, qtbot):
        clock = loaded._message_clock = _Clock()
        analyze(loaded, qtbot)
        clock.now += MESSAGE_HOLD_S + 1
        loaded._save_sidecar()
        assert "Settings saved to synth.mp4.latency.json" in loaded.message_label.text()

    def test_a_save_failure_shows_even_over_a_fresh_notice(self, loaded, qtbot, monkeypatch):
        reviewed(loaded, qtbot)
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)

        def boom(*_args, **_kwargs):
            raise OSError("read-only file system")

        monkeypatch.setattr("ui.main_window.save_session", boom)
        loaded._save_sidecar()
        assert "Could not save settings" in loaded.message_label.text()
        assert MESSAGE_COLORS["error"] in loaded.message_label.styleSheet()

    @pytest.mark.parametrize("level", ["info", "warning", "error"])
    @pytest.mark.parametrize("kind", ["routine", "progress"])
    def test_routine_and_progress_yield_to_any_fresh_message(self, loaded, level, kind):
        clock = loaded._message_clock = _Clock()
        loaded._post_message("needs reading", level)
        clock.now += MESSAGE_HOLD_S - 0.5
        assert loaded._post_message("background news", **{kind: True}) is False
        assert loaded.message_label.text() == "needs reading"
        clock.now += 1.0
        assert loaded._post_message("background news", **{kind: True}) is True
        assert loaded.message_label.text() == "background news"
        assert MESSAGE_COLORS["info"] in loaded.message_label.styleSheet()

    @pytest.mark.parametrize("level", ["warning", "error"])
    def test_feedback_for_a_user_action_shows_over_a_fresh_warning_or_error(self, loaded, level):
        loaded._message_clock = _Clock()
        loaded._post_message("needs reading", level)
        assert loaded._post_message("you pressed a key") is True
        assert loaded.message_label.text() == "you pressed a key"
        assert MESSAGE_COLORS["info"] in loaded.message_label.styleSheet()

    def test_a_nudge_notice_shows_straight_after_a_warning(self, loaded, qtbot):
        reviewed(loaded, qtbot)
        loaded._post_message("Warning: check the ROI overlay", "warning")
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)
        assert "first-light" in loaded.message_label.text()

    def test_select_a_marker_first_shows_straight_after_an_error(self, loaded, qtbot):
        analyze(loaded, qtbot)
        loaded._post_message("Could not save settings: disk full", "error")
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)
        assert "Select a transition marker first" in loaded.message_label.text()

    def test_analysis_complete_shows_straight_after_a_warning(self, loaded):
        loaded._post_message("Warning: check the ROI overlay", "warning")
        orig, disp = _multi_pair_arrays()
        loaded._extraction_requested = len(orig)
        finish(loaded, orig, disp, 0)
        assert "Analysis complete" in loaded.message_label.text()

    def test_one_progress_update_replaces_the_previous_one(self, loaded):
        loaded._message_clock = _Clock()
        loaded._on_extract_progress(5, 10)
        loaded._on_extract_progress(6, 10)
        assert "6 / 10" in loaded.message_label.text()

    def test_cli_warnings_are_merged_with_restore_warnings(self, loaded, qtbot, synth_video):
        """main() calls apply_cli_args straight after open_file; the command
        line's warning used to replace the restored sidecar's."""
        self._saved_review(loaded, qtbot)
        _rewrite_sidecar(synth_video, roi_original=[5000, 5000, 100, 100])
        loaded.open_file(synth_video)
        loaded.apply_cli_args(cli_args(fps=50000.0))
        text = loaded.message_label.text()
        assert "--fps 50000.0 is out of range and was clamped to 20000.0" in text
        assert "the saved roi-original extends outside the video frame" in text
        assert "Restored settings from synth.mp4.latency.json" in text
        assert (text.index("--fps") < text.index("the saved roi-original")
                < text.index("Restored settings"))
        assert text.count("Warning:") == 1
        assert loaded._message_level == "warning"

    def test_cli_warnings_are_merged_with_the_different_footage_notice(
        self, loaded, qtbot, synth_video
    ):
        self._saved_review(loaded, qtbot)
        _rewrite_sidecar(synth_video, clip={"size_bytes": 1})
        loaded.open_file(synth_video)
        loaded.apply_cli_args(cli_args(fps=50000.0))
        text = loaded.message_label.text()
        assert text.index("--fps 50000.0") < text.index("different footage")

    def test_cli_args_without_warnings_leave_the_restore_warning_alone(
        self, loaded, qtbot, synth_video
    ):
        self._saved_review(loaded, qtbot)
        _rewrite_sidecar(synth_video, roi_original=[5000, 5000, 100, 100])
        loaded.open_file(synth_video)
        before = loaded.message_label.text()
        loaded.apply_cli_args(cli_args(fps=60.0))
        assert loaded.message_label.text() == before

    def test_a_later_cli_warning_is_not_merged_with_a_replaced_restore_warning(
        self, loaded, qtbot, synth_video
    ):
        self._saved_review(loaded, qtbot)
        _rewrite_sidecar(synth_video, roi_original=[5000, 5000, 100, 100])
        loaded.open_file(synth_video)
        loaded._post_message("something else since")
        loaded.apply_cli_args(cli_args(fps=50000.0))
        text = loaded.message_label.text()
        assert "--fps 50000.0" in text
        assert "Restored settings" not in text

    def test_a_newer_warning_or_error_always_shows(self, loaded):
        loaded._message_clock = _Clock()
        loaded._post_message("first", "error")
        assert loaded._post_message("second", "warning") is True
        assert loaded._post_message("third", "error") is True
        assert loaded.message_label.text() == "third"

    def test_stopped_early_survives_a_frame_step_and_the_save(self, loaded, qtbot):
        """Regression: "Analysis stopped early" was gone on the next frame
        step, or 500 ms later when the first save reported itself."""
        loaded._extraction_requested = 500
        finish(loaded, *_multi_pair_arrays(), 0)
        assert "Analysis stopped early" in loaded.message_label.text()
        assert loaded._message_level == "warning"
        loaded.timeline.step(1)
        loaded._sidecar_timer.stop()
        loaded._save_sidecar()
        assert "Analysis stopped early" in loaded.message_label.text()
        assert loaded.status_label.text().startswith("Frame: 1 / 39")

    def test_progress_leaves_the_readout_and_does_not_block_the_result(self, loaded):
        loaded._on_extract_progress(5, 10)
        assert "Analyzing" in loaded.message_label.text()
        assert _readout_is_intact(loaded)
        orig, disp = _multi_pair_arrays()
        loaded._extraction_requested = len(orig)
        finish(loaded, orig, disp, 0)
        assert "Analysis complete" in loaded.message_label.text()

    def test_progress_does_not_block_a_stopped_early_warning(self, loaded):
        loaded._on_extract_progress(5, 10)
        loaded._extraction_requested = 500
        finish(loaded, *_multi_pair_arrays(), 0)
        assert "Analysis stopped early" in loaded.message_label.text()

    def test_cancel_removes_a_leftover_progress_counter(self, loaded):
        loaded._on_extract_progress(5, 10)
        loaded._on_cancel_clicked()
        assert loaded.message_label.text() == ""

    def test_cancel_leaves_a_real_message_alone(self, loaded):
        loaded._post_message("Warning: check the ROI overlay", "warning")
        loaded._on_extract_progress(5, 10)   # yields: the warning is fresh
        loaded._on_cancel_clicked()
        assert loaded.message_label.text() == "Warning: check the ROI overlay"

    def test_a_long_message_cannot_widen_the_window(self, loaded):
        column = loaded.message_label.parentWidget()
        before = column.minimumSizeHint().width()
        loaded._post_message(
            "Warning: " + "an-unbreakable-file-name-" * 40 + " and many words" * 60,
            "warning",
        )
        assert column.minimumSizeHint().width() == before
        assert loaded.message_label.wordWrap()

    def test_cli_warnings_go_to_the_message_line_in_the_warning_colour(self, loaded):
        loaded.apply_cli_args(cli_args(roi_original=(5000, 5000, 100, 100)))
        assert "--roi-original extends outside" in loaded.message_label.text()
        assert MESSAGE_COLORS["warning"] in loaded.message_label.styleSheet()
        loaded.show_frame(3)
        assert "--roi-original extends outside" in loaded.message_label.text()


class TestExportCsvFailure:
    """Regression: write_pairs_csv ran with no error handling, so exporting
    over a CSV still open in Excel raised PermissionError out of the slot and
    took the app down."""

    def _export(self, win, monkeypatch, tmp_path, error=None):
        load_multi_pairs(win)
        out_path = tmp_path / "results.csv"
        monkeypatch.setattr(
            "ui.main_window.QFileDialog.getSaveFileName", lambda *a, **k: (str(out_path), ""))
        shown = []
        monkeypatch.setattr(
            "ui.main_window.QMessageBox.warning",
            lambda parent, title, text, *a, **k: shown.append((title, text)))
        if error is not None:
            def boom(*_args, **_kwargs):
                raise error
            monkeypatch.setattr("ui.main_window.write_pairs_csv", boom)
        win._on_export_csv()
        return out_path, shown

    def test_a_locked_file_is_reported_and_the_session_is_untouched(
        self, loaded, monkeypatch, tmp_path
    ):
        _, shown = self._export(
            loaded, monkeypatch, tmp_path,
            PermissionError(13, "Permission denied", "results.csv"))
        assert len(shown) == 1
        title, text = shown[0]
        assert "results.csv" in text
        assert "Permission denied" in text
        assert "open in another program?" in text
        assert loaded._rise_results_model.rowCount() == 3
        assert loaded._fall_results_model.rowCount() == 3
        assert len(loaded.brightness_graph.get_pairs()) == 6
        assert loaded.export_csv_btn.isEnabled()
        assert "Could not export results.csv" in loaded.message_label.text()

    def test_other_write_errors_name_the_reason_without_the_excel_hint(
        self, loaded, monkeypatch, tmp_path
    ):
        _, shown = self._export(
            loaded, monkeypatch, tmp_path, OSError(28, "No space left on device"))
        assert len(shown) == 1
        assert "No space left on device" in shown[0][1]
        assert "another program" not in shown[0][1]

    def test_a_successful_export_is_confirmed_in_the_message_line(
        self, loaded, monkeypatch, tmp_path
    ):
        out_path, shown = self._export(loaded, monkeypatch, tmp_path)
        assert out_path.exists()
        assert shown == []
        assert loaded.message_label.text() == "Exported 6 pairs to results.csv"


class TestCrashHandlerIsInstalledByMain:
    def test_importing_the_ui_does_not_install_it(self):
        assert not isinstance(sys.excepthook, crash_handler.CrashHandler)

    def test_main_installs_it_before_building_the_window(self, monkeypatch):
        """Regression: with no sys.excepthook, PyQt6 aborts on an exception
        escaping a slot, and the windowed build then vanishes silently."""
        order = []

        class FakeApp:
            def __init__(self, argv):
                order.append("app")

            def exec(self):
                return 0

        class FakeWindow:
            def __init__(self):
                order.append("window")

            def show(self): pass
            def set_sidecar_enabled(self, enabled): pass
            def apply_cli_args(self, args): pass

        monkeypatch.setattr("ui.main_window.QApplication", FakeApp)
        monkeypatch.setattr("ui.main_window.MainWindow", FakeWindow)
        monkeypatch.setattr(
            "ui.main_window.crash_handler.install", lambda: order.append("hook"))
        monkeypatch.setattr(sys, "argv", ["main.py"])
        with pytest.raises(SystemExit):
            main()
        assert order == ["app", "hook", "window"]


class TestResultsPolarityWhileAnalyzing:
    def test_the_previous_run_keeps_its_polarity_until_new_results_arrive(
            self, loaded, qtbot):
        """Regression: Analyze re-pinned the results polarity at the click,
        while the tables still showed the previous run. Ticking Exclude in
        that window recomputed the summary against the new polarity's pairs."""
        load_multi_pairs(loaded)              # previous run, pinned to "both"
        loaded.polarity_combo.setCurrentIndex(
            loaded.polarity_combo.findData("falling"))
        loaded._on_analyze_clicked()
        try:
            assert loaded._results_polarity == "both"
            assert len(loaded._panel_pairs("rising")[0]) == 3
            assert loaded._rise_results_model.rowCount() == 3
        finally:
            qtbot.waitUntil(lambda: loaded._extractor is None, timeout=10000)
        assert loaded._results_polarity == "falling"
        assert loaded._panel_pairs("rising")[0] == []
        assert loaded._rise_results_model.rowCount() == 0


def _timestamps(count, fps, gaps=None):
    """`count` frame timestamps in ms at `fps`; the interval after frame i is
    gaps[i] usual intervals long."""
    intervals = np.full(count - 1, 1000.0 / fps)
    for index, factor in (gaps or {}).items():
        intervals[index] *= factor
    return np.concatenate([[0.0], np.cumsum(intervals)])


class TestFrameTimingWarnings:
    """core.timing's report, as MainWindow shows it: one clip-level message
    per Analyze, and a per-pair warning for a measurement that spans a dropped
    frame. Extraction is bypassed so the timestamps can be synthetic."""

    def _finish(self, win, timestamps, fps_field=None, arrays=None):
        orig, disp = arrays or _multi_pair_arrays()
        if fps_field is not None:
            win.fps_spin.setValue(fps_field)
        win._pending_results_polarity = "both"
        win._extraction_requested = len(orig)
        finish(win, orig, disp, 0, None, timestamps)
        return orig

    def test_no_timestamps_leaves_the_completion_message_as_it_was(self, loaded):
        orig = self._finish(loaded, None)
        assert loaded.message_label.text() == (
            f"Analysis complete — {len(orig)} frames extracted "
            f"(frames 0–{len(orig) - 1})")
        assert loaded._message_level == "info"

    def test_regular_high_rate_timestamps_post_no_warning(self, loaded):
        container = loaded.reader.metadata.fps_reported
        orig, _ = _multi_pair_arrays()
        # Timestamps agreeing with the container, FPS field above the
        # slow-motion limit: nothing to say.
        self._finish(loaded, _timestamps(len(orig), container), fps_field=240.0)
        assert loaded.message_label.text().startswith("Analysis complete")
        assert loaded._message_level == "info"

    def test_rate_mismatch_is_posted_with_the_completion_notice(self, loaded):
        container = loaded.reader.metadata.fps_reported
        orig, _ = _multi_pair_arrays()
        self._finish(loaded, _timestamps(len(orig), 120.0), fps_field=60.0)
        text = loaded.message_label.text()
        assert text.startswith("Warning: ")
        assert f"the file reports {container:.2f} fps" in text
        assert "spaced at 120.00 fps" in text
        assert "check the FPS field" in text
        # One message holding both, so neither replaces the other.
        assert "Analysis complete" in text
        assert loaded._message_level == "warning"

    def test_fps_field_is_never_changed(self, loaded):
        orig, _ = _multi_pair_arrays()
        self._finish(loaded, _timestamps(len(orig), 120.0), fps_field=60.0)
        assert loaded.fps_spin.value() == 60.0
        assert loaded.reader.fps_effective == 60.0

    def test_mismatch_not_posted_when_the_fps_field_matches_the_frames(self, loaded):
        orig, _ = _multi_pair_arrays()
        self._finish(loaded, _timestamps(len(orig), 120.0), fps_field=120.0)
        assert loaded.message_label.text().startswith("Analysis complete")

    def test_low_rate_file_is_posted(self, loaded):
        orig, _ = _multi_pair_arrays()
        self._finish(loaded, _timestamps(len(orig), 30.0), fps_field=30.0)
        text = loaded.message_label.text()
        assert "slow-motion" in text
        assert "FPS field" in text
        assert loaded._message_level == "warning"

    def test_dropped_frames_are_posted(self, loaded):
        orig, _ = _multi_pair_arrays()
        self._finish(loaded, _timestamps(len(orig), 120.0, {20: 3.0}), fps_field=120.0)
        text = loaded.message_label.text()
        assert "Warning: 2 frames dropped in the analyzed range" in text
        assert "Analysis complete" in text

    def test_real_extraction_carries_timestamps_through(self, loaded, qtbot):
        """End to end on the synthetic clip, which is a regular 30 fps file:
        the timestamps arrive from the extractor thread and the low-rate
        warning is the only one."""
        analyze(loaded, qtbot)
        assert loaded._timing_report.known
        assert loaded._timing_report.dropped_gaps == ()
        text = loaded.message_label.text()
        assert "slow-motion" in text
        assert "dropped" not in text
        assert "Analysis complete" in text

    def test_running_the_pipeline_again_does_not_repost(self, loaded):
        orig, _ = _multi_pair_arrays()
        self._finish(loaded, _timestamps(len(orig), 120.0, {20: 3.0}), fps_field=120.0)
        loaded._post_message("Something newer")
        # Not a user action, so it posts nothing itself; it re-runs the
        # pipeline the way an edit does.
        loaded._edits.load([])
        assert loaded.message_label.text() == "Something newer"

    def test_pair_spanning_a_dropped_frame_is_flagged_in_the_table(self, loaded):
        from core.timing import W_DROPPED_FRAME

        orig, _ = _multi_pair_arrays()
        baseline = [(p.orig_first_frame(), p.disp_first_frame(), p.first_delta_frames())
                    for p in (self._finish(loaded, None),
                              loaded.brightness_graph.get_pairs_for("rising", active="both"))[1]]
        assert all(loaded._rise_results_model.item(r, loaded._warn_col).text() == ""
                   for r in range(loaded._rise_results_model.rowCount()))

        first, second = baseline[0], baseline[1]
        assert first[0] < first[1], "fixture pairs should span at least one frame"
        gap_index = first[0]            # between the first pair's two frames
        self._finish(loaded, _timestamps(len(orig), 120.0, {gap_index: 2.0}),
                     fps_field=120.0)

        pairs = loaded.brightness_graph.get_pairs_for("rising", active="both")
        # Same frames and the same latency as without the warning.
        assert [(p.orig_first_frame(), p.disp_first_frame(), p.first_delta_frames())
                for p in pairs] == baseline
        assert W_DROPPED_FRAME in pairs[0].quality_warnings()
        assert all(W_DROPPED_FRAME not in p.quality_warnings() for p in pairs[1:])
        assert not (second[0] <= gap_index < second[1])

        model = loaded._rise_results_model
        item = model.item(0, loaded._warn_col)
        assert item.text() == "⚠"
        label, explanation = WARNING_TEXT[W_DROPPED_FRAME]
        assert item.toolTip().startswith(label)
        assert explanation in item.toolTip()
        assert model.item(1, loaded._warn_col).text() == ""
        assert "dropped frame" in loaded.quality_label.text()

    def test_flag_survives_a_pipeline_rerun_and_goes_with_the_data(self, loaded):
        from core.timing import W_DROPPED_FRAME

        orig, _ = _multi_pair_arrays()
        self._finish(loaded, None)
        gap_index = loaded.brightness_graph.get_pairs_for(
            "rising", active="both")[0].orig_first_frame()
        self._finish(loaded, _timestamps(len(orig), 120.0, {gap_index: 2.0}),
                     fps_field=120.0)
        loaded._edits.load([])
        pairs = loaded.brightness_graph.get_pairs_for("rising", active="both")
        assert W_DROPPED_FRAME in pairs[0].quality_warnings()

        # A later analysis with no usable timestamps flags nothing.
        self._finish(loaded, None)
        pairs = loaded.brightness_graph.get_pairs_for("rising", active="both")
        assert all(p.is_clean() for p in pairs)

    def test_dropped_frame_warning_is_exported(self, loaded, monkeypatch, tmp_path):
        orig, _ = _multi_pair_arrays()
        self._finish(loaded, None)
        gap_index = loaded.brightness_graph.get_pairs_for(
            "rising", active="both")[0].orig_first_frame()
        self._finish(loaded, _timestamps(len(orig), 120.0, {gap_index: 2.0}),
                     fps_field=120.0)
        out_path = tmp_path / "out.csv"
        monkeypatch.setattr(
            "ui.main_window.QFileDialog.getSaveFileName",
            lambda *a, **k: (str(out_path), ""))
        loaded._on_export_csv()
        lines = out_path.read_text(encoding="utf-8").splitlines()
        header = lines[0].split(",")
        warnings = [line.split(",")[header.index("Warnings")] for line in lines[1:]]
        assert warnings.count("dropped-frame") >= 1
        assert "" in warnings


# ============================================================= ROI tracking

import re  # noqa: E402
from dataclasses import replace  # noqa: E402

from core.analysis import TRACKING_LOST_READING, W_TRACKING_LOST  # noqa: E402
from core.detect_v1 import Flash  # noqa: E402
from core.extractor import ExtractionDetail  # noqa: E402
from core.tracking import RoiTrack, rect_on  # noqa: E402
from tests.test_tracking import (  # noqa: E402
    FRAME_H, FRAME_W, ROI_IN_TARGET, SECOND_ROI, drawn_on, write_moving_video,
)

TRACKED_FRAMES = 72
DRAWN_ON = 14        # the frame the Original ROI is drawn on in `tracking`


@pytest.fixture(scope="module")
def moving_clip(tmp_path_factory):
    """The wandering scene of tests/test_tracking.py as a video: a target
    that flips every 9 frames under a camera that moves about 70 px."""
    folder = tmp_path_factory.mktemp("window-tracking")
    path = folder / "moving.avi"
    return str(path), write_moving_video(path, TRACKED_FRAMES)


@pytest.fixture
def tracking(window, moving_clip):
    """The moving clip open with both ROIs drawn, the Original on frame
    DRAWN_ON and the Display on frame 0, and nothing analysed yet."""
    path, camera = moving_clip
    window.set_sidecar_enabled(False)
    window.open_file(path)
    window.frame_view.set_roi(
        "original", drawn_on(ROI_IN_TARGET, camera, DRAWN_ON), frame=DRAWN_ON)
    window.frame_view.set_roi("display", SECOND_ROI, frame=0)
    return window


def export_csv(win, tmp_path, monkeypatch) -> list[str]:
    out_path = tmp_path / "export.csv"
    monkeypatch.setattr(
        "ui.main_window.QFileDialog.getSaveFileName", lambda *a, **k: (str(out_path), ""))
    win._on_export_csv()
    return out_path.read_text(encoding="utf-8").splitlines()


def made_track(dx, lost=None, roi=ROI(10, 10, 12, 12), first_frame=0, anchor=0,
               confidence=None) -> RoiTrack:
    dx = np.asarray(dx, np.float32)
    return RoiTrack(
        roi=roi, first_frame=first_frame, anchor=anchor, dx=dx, dy=np.zeros_like(dx),
        confidence=np.ones_like(dx) if confidence is None else np.asarray(confidence, np.float32),
        lost=np.zeros(len(dx), bool) if lost is None else np.asarray(lost, bool))


def finish_tracked(win, orig, disp, tracks, first_frame=0, flashes=None):
    """Deliver a finished tracked extraction: two traces, the lost flags of
    the tracks, and the tracks themselves."""
    def series(trace, track):
        at = first_frame - track.first_frame
        return replace(series_from_mean(trace), lost=track.lost[at : at + len(trace)].copy())

    original, display = series(orig, tracks[0]), series(disp, tracks[1])
    if flashes is None:
        from core.detect_v1 import detect
        flashes = tuple(detect(original, display))
    # As an Analyze click with Direction on "Both transitions" leaves it.
    win._pending_results_polarity = "both"
    win._on_extract_finished(
        original, display, first_frame, None, None, ExtractionDetail(tuple(flashes), tracks))


class TestTrackRoisCheckbox:
    def test_it_is_off_by_default_and_says_what_it_is_for(self, window):
        box = window.track_checkbox
        assert box.text() == "Track ROIs" and not box.isChecked()
        tip = box.toolTip()
        assert "hand-held" in tip and "surroundings" in tip and "slower" in tip

    def test_it_is_enabled_with_the_other_roi_controls(self, window, synth_video):
        assert not window.track_checkbox.isEnabled()
        window.open_file(synth_video)
        assert window.track_checkbox.isEnabled()

    def test_opening_a_clip_turns_it_off(self, loaded, synth_video):
        loaded.track_checkbox.setChecked(True)
        loaded.set_sidecar_enabled(False)
        loaded.open_file(synth_video)
        assert not loaded.track_checkbox.isChecked()


class TestAnalysisWithTrackingOff:
    """Off is the default, and with it off nothing of tracking shows."""

    def test_there_are_no_tracks_no_lost_flags_and_the_plain_detector_name(
            self, tracking, qtbot, tmp_path, monkeypatch):
        analyze(tracking, qtbot)
        assert tracking._tracks is None and not tracking._analysis_tracked
        assert tracking.brightness_graph._orig_series.lost is None
        assert tracking.frame_view._shown == {}
        assert "Tracked" not in tracking.message_label.text()
        lines = export_csv(tracking, tmp_path, monkeypatch)
        assert len(lines) > 1 and all(line.endswith(",v1") for line in lines[1:])

    def test_the_read_out_is_from_the_drawn_rectangle(self, tracking, qtbot):
        analyze(tracking, qtbot)
        tracking.show_frame(50)
        roi = tracking.frame_view.get_roi("display")
        want = roi.mean_brightness(tracking._current_frame)
        assert tracking.brightness_display_label.text() == f"Display: {want:.1f}"

    def test_the_graph_is_not_asked_to_detect(self, tracking, qtbot, monkeypatch):
        import ui.brightness_graph as module

        calls = []
        monkeypatch.setattr(module, "detect", lambda *a: calls.append(a) or [])
        analyze(tracking, qtbot)
        assert calls == []
        assert tracking.brightness_graph.get_pairs()


class TestAnalysisWithTrackingOn:
    @pytest.fixture
    def tracked(self, tracking, qtbot):
        tracking.track_checkbox.setChecked(True)
        analyze(tracking, qtbot)
        return tracking

    def test_each_roi_is_tracked_from_the_frame_it_was_drawn_on(self, tracked):
        tracks = tracked._tracks
        assert tracks["original"].anchor == DRAWN_ON and tracks["display"].anchor == 0
        assert tracks["original"].roi == tracked.frame_view.get_roi("original")
        assert not tracks["original"].lost.any() and not tracks["display"].lost.any()

    @pytest.mark.parametrize("frame", [0, DRAWN_ON, 33, 47, TRACKED_FRAMES - 1])
    def test_the_box_and_the_read_out_are_the_series_value_at_that_frame(self, tracked, frame):
        """What is drawn on the video, what the read-out says and what the
        graph plots at a frame are one rectangle and one number."""
        tracked.show_frame(frame)
        graph = tracked.brightness_graph
        for name, label, series in (
            ("original", tracked.brightness_original_label, graph._orig_series),
            ("display", tracked.brightness_display_label, graph._disp_series),
        ):
            track = tracked._tracks[name]
            shown, dashed = tracked.frame_view._shown[name]
            assert shown == track.rect(frame) and not dashed
            # The series holds float32; the read-out formats the same mean.
            value = float(series.mean[frame])
            assert label.text() == f"{name.capitalize()}: {value:.1f}"
            read = rect_on(track, frame, FRAME_W, FRAME_H).mean_brightness(tracked._current_frame)
            assert np.float32(read) == series.mean[frame]

    def test_the_box_moves_and_the_drawn_rectangle_does_not(self, tracked, moving_clip):
        _, camera = moving_clip
        drawn = tracked.frame_view.get_roi("display")
        seen = set()
        for frame in (0, 20, 40, 60):
            tracked.show_frame(frame)
            shown, _ = tracked.frame_view._shown["display"]
            seen.add((shown.x, shown.y))
            assert abs(shown.x - (drawn.x + camera[frame, 0])) <= 3
            assert abs(shown.y - (drawn.y + camera[frame, 1])) <= 3
            assert tracked.frame_view.get_roi("display") == drawn
        assert len(seen) == 4

    def test_the_notice_says_how_far_each_roi_moved(self, tracked):
        text = tracked.message_label.text()
        assert text.startswith("Analysis complete")
        assert re.search(
            r"\. Tracked: Original moved up to \d+ px, Display up to \d+ px\.$", text)
        assert tracked._message_level == "info"

    def test_the_csv_names_tracking_beside_the_detector(self, tracked, tmp_path, monkeypatch):
        lines = export_csv(tracked, tmp_path, monkeypatch)
        assert lines[0].endswith(",Excluded,Detector")
        assert len(lines) > 1 and all(line.endswith(",v1+tracking") for line in lines[1:])

    def test_the_flashes_are_read_through_the_camera_movement(self, tracked):
        pairs = tracked.brightness_graph.get_pairs()
        # The target flips every 9 frames: 7 transitions in 72 frames.
        assert len(pairs) == 7
        assert tracked.brightness_graph.lost_runs() == []

    def test_unticking_drops_the_tracks_and_keeps_the_results(self, tracked):
        tracked.show_frame(40)
        pairs = tracked.brightness_graph.get_pairs()
        tracked.track_checkbox.setChecked(False)
        assert tracked._tracks is None and tracked.frame_view._shown == {}
        roi = tracked.frame_view.get_roi("original")
        want = roi.mean_brightness(tracked._current_frame)
        assert tracked.brightness_original_label.text() == f"Original: {want:.1f}"
        assert tracked.brightness_graph.get_pairs() == pairs
        # The results on screen are still the tracked analysis's.
        assert tracked._detector_name() == "v1+tracking"

    def test_analysing_again_without_it_stops_the_boxes_moving(self, tracked, qtbot):
        tracked.track_checkbox.setChecked(False)
        analyze(tracked, qtbot)
        tracked.show_frame(40)
        assert tracked._tracks is None and tracked.frame_view._shown == {}
        assert tracked._detector_name() == "v1"

    def test_redrawing_an_roi_drops_the_tracks(self, tracked):
        tracked.show_frame(40)
        tracked.frame_view.set_roi("display", ROI(30, 30, 40, 40), frame=40)
        assert tracked._tracks is None and tracked.frame_view._shown == {}
        assert not tracked._analysis_tracked

    def test_clearing_and_undo_drop_the_tracks(self, tracked):
        tracked._on_clear_rois()
        assert tracked._tracks is None and tracked.frame_view._shown == {}

    def test_ticking_while_an_analysis_runs_cancels_it(self, tracking):
        tracking._on_analyze_clicked()
        session = tracking._extraction_session
        tracking.track_checkbox.setChecked(True)
        assert tracking._extraction_session == session + 1
        tracking._extractor.wait()


class TestDrawingFrameInTheWindow:
    def test_the_view_is_told_which_frame_is_on_screen(self, loaded):
        loaded.show_frame(17)
        assert loaded.frame_view._current_index == 17

    def test_an_roi_with_no_recorded_frame_is_taken_as_drawn_on_the_in_point(
            self, window, moving_clip, qtbot):
        path, camera = moving_clip
        window.set_sidecar_enabled(False)
        window.open_file(path)
        window.timeline.set_in_point(10)
        window.frame_view.set_roi("original", drawn_on(ROI_IN_TARGET, camera, 10))
        window.frame_view.set_roi("display", drawn_on(SECOND_ROI, camera, 25), frame=25)
        window.track_checkbox.setChecked(True)
        analyze(window, qtbot)
        assert window._tracks["original"].anchor == 10
        assert window._tracks["display"].anchor == 25
        text = window.message_label.text()
        assert text.startswith(
            "Warning: the Original ROI has no recorded drawing frame and was "
            "taken as drawn on the in point (frame 10)")
        assert "the Display ROI has no recorded" not in text
        assert window._message_level == "warning"

    def test_with_tracking_off_a_missing_frame_is_not_mentioned(self, loaded, qtbot):
        analyze(loaded, qtbot)
        assert "drawing frame" not in loaded.message_label.text()


class TestTrackingMessages:
    """What the completion notice and the rows say when tracking lost an ROI.
    The tracks are made by hand: this is about the wording, not the tracker."""

    def arrays(self):
        orig, disp = _multi_pair_arrays()
        return orig, disp, len(orig)

    def test_lost_frames_are_reported_first(self, loaded):
        orig, disp, n = self.arrays()
        lost = np.zeros(n, bool)
        lost[20:23] = True
        finish_tracked(loaded, orig, disp, (made_track(np.zeros(n)), made_track(np.zeros(n), lost)))
        text = loaded.message_label.text()
        assert text.startswith(
            f"Warning: tracking lost the Display ROI on 3 of {n} frames (first at "
            "frame 20; 0 with the ROI partly outside the picture)")
        assert "Analysis complete" in text
        assert text.endswith("Tracked: Original moved up to 0 px, Display up to 0 px.")
        assert loaded._message_level == "warning"

    def test_a_flash_read_across_a_loss_is_flagged_in_the_table_and_banner(self, loaded):
        orig, disp, n = self.arrays()
        lost = np.zeros(n, bool)
        lost[3] = True            # the first rising pair is 6 -> 8
        finish_tracked(loaded, orig, disp, (made_track(np.zeros(n), lost), made_track(np.zeros(n))))
        pair = loaded.brightness_graph.get_pairs_for("rising", active="both")[0]
        assert pair.quality_warnings() == (W_TRACKING_LOST,)
        item = loaded._rise_results_model.item(0, loaded._warn_col)
        assert item.text() == "⚠"
        assert item.toolTip() == f"Tracking lost — {TRACKING_LOST_READING}"
        banner = loaded.quality_label.text()
        assert "pairs flagged: tracking lost." in banner
        assert loaded.rise_exclude_flagged_btn.isEnabled()
        loaded.rise_exclude_flagged_btn.click()
        assert 0 in loaded._rise_excluded

    def test_the_csv_row_carries_the_slug(self, loaded, tmp_path, monkeypatch):
        orig, disp, n = self.arrays()
        lost = np.zeros(n, bool)
        lost[3] = True
        finish_tracked(loaded, orig, disp, (made_track(np.zeros(n), lost), made_track(np.zeros(n))))
        lines = export_csv(loaded, tmp_path, monkeypatch)
        assert lines[1].split(",")[6] == "tracking-lost"
        assert lines[1].endswith(",v1+tracking")
        assert sum("tracking-lost" in line for line in lines[1:]) == 1

    def test_no_reading_with_the_display_lost_says_how_many_frames(self, loaded):
        orig, _, n = self.arrays()
        lost = np.zeros(n, bool)
        lost[8:11] = True
        finish_tracked(
            loaded, orig, np.full(n, 20.0),
            (made_track(np.zeros(n)), made_track(np.zeros(n), lost)),
            flashes=(Flash("rising", 6, None, "no change before the source's next transition"),
                     Flash("falling", 12, 14)))
        tip = loaded._rise_results_model.item(0, loaded._warn_col).toolTip()
        assert tip.splitlines() == [
            "No reading — no change before the source's next transition",
            "Tracking lost — the Display ROI could not be followed on 3 of the 5 "
            "frames after this flash, so a response there would not be seen.",
        ]

    def test_an_roi_with_nothing_to_follow(self, loaded):
        orig, disp, n = self.arrays()
        nothing = made_track(np.zeros(n), np.ones(n, bool), confidence=np.zeros(n), anchor=4)
        finish_tracked(loaded, orig, disp, (nothing, made_track(np.zeros(n))))
        text = loaded.message_label.text()
        assert text.startswith(
            "Warning: the Original ROI could not be tracked: nothing around it to "
            "follow on frame 4 (dark or plain surround). Draw it on a frame where "
            "its surroundings are visible, or turn Track ROIs off")
        # Lost on every frame, so no transitions is not blamed on where the
        # ROI was drawn.
        assert "no transitions of the source were found" not in text
        assert loaded.brightness_graph.get_pairs() == []

    def test_no_transitions_is_still_said_when_the_source_was_followed(self, loaded):
        flat = np.full(60, 20.0)
        finish_tracked(loaded, flat, flat, (made_track(np.zeros(60)), made_track(np.zeros(60))))
        assert "no transitions of the source were found" in loaded.message_label.text()

    def test_a_jump_is_reported(self, loaded):
        orig, disp, n = self.arrays()
        dx = np.zeros(n)
        dx[30:] = 50.0
        finish_tracked(loaded, orig, disp, (made_track(dx), made_track(np.zeros(n))))
        assert ("the Original ROI jumped 50 px at frame 30; check the box on the video"
                in loaded.message_label.text())

    def test_a_lost_box_is_dashed_and_stays_where_it_was_last_placed(self, loaded):
        orig, disp, n = self.arrays()
        dx = np.linspace(0, 20, n)
        lost = np.zeros(n, bool)
        lost[10:14] = True
        track = made_track(dx, lost)
        finish_tracked(loaded, orig, disp, (made_track(np.zeros(n)), track))
        loaded.show_frame(9)
        placed, dashed = loaded.frame_view._shown["display"]
        assert not dashed
        loaded.show_frame(12)
        assert loaded.frame_view._shown["display"] == (placed, True)
        assert loaded.frame_view._shown["original"][1] is False
        # The read-out is from that same rectangle.
        want = placed.clipped(SYNTH_W, SYNTH_H).mean_brightness(loaded._current_frame)
        assert loaded.brightness_display_label.text() == f"Display: {want:.1f}"

    def test_outside_the_tracked_frames_the_drawn_rectangle_is_shown(self, loaded):
        orig, disp, n = self.arrays()
        short = n - 30
        tracks = (made_track(np.ones(short), first_frame=5, anchor=5),
                  made_track(np.ones(short), first_frame=5, anchor=5))
        finish_tracked(loaded, orig[:short], disp[:short], tracks, first_frame=5)
        loaded.show_frame(6)
        assert set(loaded.frame_view._shown) == {"original", "display"}
        loaded.show_frame(2)
        assert loaded.frame_view._shown == {}
        loaded.show_frame(5 + short)
        assert loaded.frame_view._shown == {}


@pytest.fixture
def tracking_enabled(monkeypatch):
    """Track ROIs switched back on (ui.cli.TRACKING_ENABLED), so the code it
    hides stays tested while it is off."""
    monkeypatch.setattr("ui.cli.TRACKING_ENABLED", True)


class TestTrackingSwitchedOff:
    """While ui.cli.TRACKING_ENABLED is False nothing can turn tracking on."""

    def test_the_switch_is_off(self):
        from ui import cli

        assert cli.TRACKING_ENABLED is False

    def test_the_checkbox_is_hidden(self, window):
        window.show()
        assert window.isVisible()
        assert not window.track_checkbox.isVisible()

    def test_the_flags_still_parse_but_are_left_out_of_help(self):
        from ui import cli

        parser = cli.build_parser()
        help_text = parser.format_help()
        assert "--track" not in help_text and "-frame" not in help_text
        args = parser.parse_args(
            ["--track", "--roi-original-frame", "12", "--roi-display-frame", "0"])
        assert args.track is True

    def test_track_on_the_command_line_is_ignored_and_said(self, loaded):
        loaded.apply_cli_args(cli_args(track=True))
        assert not loaded.track_checkbox.isChecked()
        assert loaded.message_label.text() == (
            "Warning: Track ROIs is turned off in this version: --track was "
            "ignored and the ROIs are read where they were drawn")

    def test_no_track_says_nothing(self, loaded):
        loaded.apply_cli_args(cli_args(track=False))
        assert not loaded.track_checkbox.isChecked()
        assert loaded.message_label.text() == ""

    def test_a_settings_file_that_tracks_is_analysed_untracked(
            self, window, synth_video, qtbot, tmp_path):
        clip = tmp_path / "clip.mp4"
        shutil.copy(synth_video, clip)
        window.open_file(str(clip))
        window.frame_view.set_roi("original", ROI_ORIG, frame=6)
        window.frame_view.set_roi("display", ROI_DISP, frame=6)
        analyze(window, qtbot)
        window._save_sidecar()
        # Or reopening flushes the pending save over the edited file.
        window._sidecar_timer.stop()
        sidecar = sidecar_path_for(clip)
        raw = json.loads(sidecar.read_text(encoding="utf-8"))
        raw.update(track=True, roi_original_frame=6, roi_display_frame=6)
        sidecar.write_text(json.dumps(raw), encoding="utf-8")

        window.open_file(str(clip))
        assert not window.track_checkbox.isChecked()
        text = window.message_label.text()
        assert text.startswith("Warning: ")
        assert ("Track ROIs is turned off in this version: the saved Track ROIs "
                "setting was ignored") in text
        # --track as well: one sentence names both, not two near-copies.
        window.apply_cli_args(cli_args(track=True))
        text = window.message_label.text()
        assert text.count("Track ROIs is turned off") == 1
        assert ("--track and the saved Track ROIs setting were ignored and the "
                "ROIs are read where they were drawn") in text
        assert text.endswith(f"Restored settings from {sidecar.name}")
        analyze(window, qtbot)
        assert window._tracks is None and not window._analysis_tracked
        window._save_sidecar()
        assert "track" not in json.loads(sidecar.read_text(encoding="utf-8"))


@pytest.mark.usefixtures("tracking_enabled")
class TestTrackingSettings:
    def test_the_command_line_has_no_tracking_flags_while_it_is_off(self, loaded, qtbot):
        loaded.frame_view.set_roi("original", ROI_ORIG, frame=3)
        analyze(loaded, qtbot)
        command = loaded._build_cli_command()
        assert "track" not in command and "-frame" not in command

    def test_the_command_line_carries_them_when_it_is_on(self, loaded):
        loaded.frame_view.set_roi("original", ROI_ORIG, frame=3)
        loaded.track_checkbox.setChecked(True)
        command = loaded._build_cli_command()
        assert " --track --roi-original-frame 3" in command
        # The Display ROI's frame is not known, so it is not written.
        assert "--roi-display-frame" not in command

    def test_the_flags_parse(self):
        from ui import cli

        parser = cli.build_parser()
        none = parser.parse_args([])
        assert none.track is None
        assert none.roi_original_frame is None and none.roi_display_frame is None
        on = parser.parse_args(
            ["--track", "--roi-original-frame", "12", "--roi-display-frame", "0"])
        assert on.track is True
        assert (on.roi_original_frame, on.roi_display_frame) == (12, 0)
        assert parser.parse_args(["--no-track"]).track is False

    def test_a_command_the_window_wrote_parses_back_to_the_same_settings(self, loaded):
        import shlex

        from ui import cli

        loaded.frame_view.set_roi("original", ROI_ORIG, frame=3)
        loaded.frame_view.set_roi("display", ROI_DISP, frame=21)
        loaded.track_checkbox.setChecked(True)
        argv = shlex.split(loaded._build_cli_command())[2:]
        args = cli.build_parser().parse_args(argv)
        assert args.track is True
        assert (args.roi_original_frame, args.roi_display_frame) == (3, 21)

    def test_the_flags_have_help_when_it_is_on(self):
        from ui import cli

        help_text = cli.build_parser().format_help()
        assert "--track" in help_text and "--roi-display-frame" in help_text

    def test_track_and_the_frames_are_applied(self, loaded):
        loaded.apply_cli_args(cli_args(
            track=True, roi_original=(4, 4, 20, 20), roi_original_frame=9,
            roi_display_frame=30))
        assert loaded.track_checkbox.isChecked()
        assert loaded.frame_view.roi_frame("original") == 9
        # A frame alone goes to the ROI that is already there.
        assert loaded.frame_view.get_roi("display") == ROI_DISP
        assert loaded.frame_view.roi_frame("display") == 30
        assert loaded.message_label.text() == ""

    def test_no_track_turns_it_off_and_omitting_it_leaves_it(self, loaded):
        loaded.track_checkbox.setChecked(True)
        loaded.apply_cli_args(cli_args(fps=120.0))
        assert loaded.track_checkbox.isChecked()
        loaded.apply_cli_args(cli_args(track=False))
        assert not loaded.track_checkbox.isChecked()

    def test_an_roi_given_without_a_frame_has_none(self, loaded):
        loaded.frame_view.set_roi("original", ROI_ORIG, frame=9)
        loaded.apply_cli_args(cli_args(roi_original=(4, 4, 20, 20)))
        assert loaded.frame_view.roi_frame("original") is None

    def test_a_frame_outside_the_video_is_ignored_and_said(self, loaded):
        loaded.apply_cli_args(cli_args(roi_original=(4, 4, 20, 20), roi_original_frame=4000))
        assert loaded.frame_view.roi_frame("original") is None
        assert loaded.message_label.text() == (
            "Warning: --roi-original-frame 4000 is outside the video and was ignored")

    def test_the_settings_file_keeps_tracking_and_the_drawing_frames(
            self, window, moving_clip, qtbot):
        path, camera = moving_clip
        sidecar = sidecar_path_for(path)
        try:
            window.open_file(path)
            window.frame_view.set_roi(
                "original", drawn_on(ROI_IN_TARGET, camera, DRAWN_ON), frame=DRAWN_ON)
            window.frame_view.set_roi("display", SECOND_ROI, frame=0)
            window.track_checkbox.setChecked(True)
            analyze(window, qtbot)
            window._save_sidecar()
            raw = json.loads(sidecar.read_text(encoding="utf-8"))
            assert raw["version"] == 2 and raw["track"] is True
            assert (raw["roi_original_frame"], raw["roi_display_frame"]) == (DRAWN_ON, 0)

            window.open_file(path)
            assert window.track_checkbox.isChecked()
            assert window.frame_view.roi_frame("original") == DRAWN_ON
            assert window.frame_view.roi_frame("display") == 0
            assert window.message_label.text().startswith("Restored settings from")
        finally:
            window._sidecar_timer.stop()
            sidecar.unlink(missing_ok=True)

    def test_with_tracking_off_the_settings_file_has_no_tracking_fields(
            self, window, synth_video, qtbot, tmp_path):
        import shutil

        clip = tmp_path / "clip.mp4"
        shutil.copy(synth_video, clip)
        window.open_file(str(clip))
        window.show_frame(6)
        window.frame_view.set_roi("original", ROI_ORIG, frame=6)
        window.frame_view.set_roi("display", ROI_DISP, frame=6)
        analyze(window, qtbot)
        window._save_sidecar()
        raw = json.loads(sidecar_path_for(clip).read_text(encoding="utf-8"))
        assert list(raw) == [
            "version", "detector", "fps", "roi_original", "roi_display",
            "direction", "in_point", "out_point", "manual_edits", "clip",
        ]
        window._sidecar_timer.stop()

    def test_a_settings_file_without_the_fields_opens_with_tracking_off(
            self, window, synth_video, tmp_path):
        import shutil

        clip = tmp_path / "clip.mp4"
        shutil.copy(synth_video, clip)
        sidecar_path_for(clip).write_text(json.dumps({
            "version": 2, "detector": "v1", "roi_original": [2, 2, 28, 44],
            "roi_display": [34, 2, 28, 44]}), encoding="utf-8")
        window.track_checkbox.setChecked(True)
        window.open_file(str(clip))
        assert not window.track_checkbox.isChecked()
        assert window.frame_view.get_roi("original") == ROI(2, 2, 28, 44)
        assert window.frame_view.roi_frame("original") is None


# ------------------------------------------------ placing a Display point
#
# A flash the detector gave no reading for can be given a Display point by
# hand: select the flash, put the playhead on the frame, press P or the Place
# Display point button.
#
# _no_reading_arrays: rising 5 -> 7 and falling 10 -> 12 are read; rising 15
# and falling 20 have no reading. The traces are 25 frames long (0 to 24), so
# rising 15 can take a point on 16 to 19 and falling 20 on 21 to 24.

from core.analysis import W_PLACED  # noqa: E402
from core.detect_v1 import NO_RESPONSE  # noqa: E402
from core.manual import EditTarget  # noqa: E402
from ui.edit_controller import (DISPLAY_DELETE_MESSAGE,  # noqa: E402
                                NOTHING_TO_PLACE_MESSAGE)

PLACED_15_AT_18 = ManualEdit(
    "display", "rising", 15, first_frame=18, full_frame=18, placed=True)
ORIGINAL_15 = EditTarget("original", "rising", 15, "first")
PLACED_15 = EditTarget("display", "rising", 15, "first", placed=True)


def unread(win, arrays=None):
    """_no_reading_arrays (or `arrays`) delivered as a finished analysis with
    Direction on Both."""
    win._pending_results_polarity = "both"
    finish(win, *(arrays or _no_reading_arrays()), 0)
    return win


def place_at(win, qtbot, flash_frame, frame):
    """What the user does: click the flash's row, move the playhead, press P."""
    win._goto_results_frame(flash_frame)
    win.show_frame(frame)
    qtbot.keyClick(win, Qt.Key.Key_P)


def rising_frames(win):
    return [(p.orig_first_frame(), p.disp_first_frame())
            for p in win.brightness_graph.get_pairs_for("rising")]


class TestPlaceDisplayPointButton:
    def test_it_sits_beside_set_to_playhead_and_says_what_it_does(self, window):
        panel = window.edit_panel
        buttons = list(panel._all_buttons())
        assert buttons.index(panel.place_btn) == buttons.index(panel.set_btn) + 1
        layout = panel.set_btn.parentWidget().layout().itemAt(2).layout()
        assert layout.indexOf(panel.place_btn) == layout.indexOf(panel.set_btn) + 1
        assert panel.place_btn.text() == "Place Display point"
        assert panel.place_btn.toolTip() == (
            "Place this flash's Display point at the current frame (P)")

    def test_it_is_enabled_only_for_a_selected_flash_with_no_reading(self, loaded, qtbot):
        unread(loaded)
        button = loaded.edit_panel.place_btn
        graph = loaded.brightness_graph
        assert not button.isEnabled()                 # nothing selected
        graph.select_frame(5)                         # Original, flash has a reading
        assert not button.isEnabled()
        graph.select_frame(7)                         # a Display marker
        assert not button.isEnabled()
        graph.select_frame(15)                        # Original, no reading
        assert graph.selection() == ORIGINAL_15
        assert button.isEnabled()
        graph.select_frame(20)                        # the falling one
        assert button.isEnabled()
        graph.clear_selection()
        assert not button.isEnabled()

    def test_it_is_disabled_once_the_point_is_placed_and_back_after_reset(self, loaded, qtbot):
        unread(loaded)
        place_at(loaded, qtbot, 15, 18)
        assert not loaded.edit_panel.place_btn.isEnabled()
        loaded._reset_selected()
        assert loaded.edit_panel.place_btn.isEnabled()

    def test_it_is_disabled_for_a_deleted_flash(self, loaded, qtbot):
        unread(loaded)
        loaded.brightness_graph.select_frame(15)
        qtbot.keyClick(loaded, Qt.Key.Key_Delete)
        assert loaded.brightness_graph.selection() == ORIGINAL_15
        assert not loaded.edit_panel.place_btn.isEnabled()

    def test_clicking_it_places_the_point_at_the_playhead(self, loaded, qtbot):
        unread(loaded)
        loaded._goto_results_frame(15)
        loaded.show_frame(17)
        qtbot.mouseClick(loaded.edit_panel.place_btn, Qt.MouseButton.LeftButton)
        assert rising_frames(loaded) == [(5, 7), (15, 17)]
        assert loaded.focusWidget() is None


class TestPlaceDisplayPoint:
    def test_p_places_it_and_the_flash_becomes_a_reading(self, loaded, qtbot):
        unread(loaded)
        fps = loaded.reader.fps_effective
        assert _row(loaded._rise_results_model, 1)["First (ms)"] == "no reading"
        place_at(loaded, qtbot, 15, 18)

        assert loaded._manual_edits == [PLACED_15_AT_18]
        assert rising_frames(loaded) == [(5, 7), (15, 18)]
        row = _row(loaded._rise_results_model, 1)
        assert row[COL_ORIG_FIRST] == "15" and row[COL_DISP_FIRST] == "18"
        assert row["First (ms)"] == f"{3 / fps * 1000:.1f}"
        assert row["✎"] == "✎" and row["⚠"] == "⚠"
        assert loaded._rise_results_model.item(1, loaded._exclude_col).isCheckable()
        # It joins the statistics: the mean of 2 and 3 frames.
        assert loaded._rise_summary_model.item(0, 1).text() == f"{2.5 / fps * 1000:.1f} ms"
        assert loaded.pairs_label.text() == "3 pairs  |  1 no confident reading"
        assert "Placed the Display dark→light point at frame 18" in loaded.message_label.text()

    def test_the_placed_marker_is_selected_and_the_playhead_stays(self, loaded, qtbot):
        unread(loaded)
        place_at(loaded, qtbot, 15, 18)
        assert loaded.brightness_graph.selection() == PLACED_15
        assert loaded.timeline.current_frame == 18
        panel = loaded.edit_panel
        assert panel.title_label.text().startswith("Display · dark→light")
        assert panel.first_label.text() == "▸ first-light  18  (placed by hand)"
        assert panel.reset_btn.isEnabled() and panel.nudge_fwd_btn.isEnabled()
        assert panel.count_label.text() == "1 manual edit"

    def test_the_falling_flash_takes_one_up_to_the_end_of_the_range(self, loaded, qtbot):
        unread(loaded)
        place_at(loaded, qtbot, 20, 24)
        assert loaded._manual_edits == [ManualEdit(
            "display", "falling", 20, first_frame=24, full_frame=24, placed=True)]
        row = _row(loaded._fall_results_model, 1)
        assert (row[COL_ORIG_FIRST], row[COL_DISP_FIRST]) == ("20", "24")
        assert "Placed the Display light→dark point at frame 24" in loaded.message_label.text()

    def test_selecting_the_flash_by_its_original_marker_works_too(self, loaded, qtbot):
        unread(loaded)
        loaded.brightness_graph.select_frame(15)
        loaded.show_frame(16)
        qtbot.keyClick(loaded, Qt.Key.Key_P)
        assert rising_frames(loaded) == [(5, 7), (15, 16)]

    @pytest.mark.parametrize("frame, reason", [
        (15, "has to be after its flash's Original frame (15); frame 15 is not"),
        (12, "has to be after its flash's Original frame (15); frame 12 is not"),
        (20, "has to be before the source's next transition (frame 20); frame 20 is not"),
        (23, "has to be before the source's next transition (frame 20); frame 23 is not"),
    ])
    def test_outside_the_limits_nothing_is_placed_and_the_message_says_why(
            self, loaded, qtbot, frame, reason):
        unread(loaded)
        place_at(loaded, qtbot, 15, frame)
        assert loaded._manual_edits == []
        assert rising_frames(loaded) == [(5, 7), (15, None)]
        assert reason in loaded.message_label.text()
        assert loaded.brightness_graph.selection() == ORIGINAL_15

    def test_the_last_flash_is_limited_by_the_end_of_the_analysed_range(self, loaded, qtbot):
        unread(loaded)
        place_at(loaded, qtbot, 20, 25)
        assert loaded._manual_edits == []
        assert ("has to be inside the analysed range, which ends at frame 24; "
                "frame 25 is not") in loaded.message_label.text()

    def test_the_limit_follows_a_moved_original_marker(self, loaded, qtbot):
        """After the flash's Original frame as reported."""
        unread(loaded)
        loaded.brightness_graph.select_frame(15)
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)      # Original 15 -> 16
        loaded.show_frame(16)
        qtbot.keyClick(loaded, Qt.Key.Key_P)
        assert "Original frame (16)" in loaded.message_label.text()
        assert len(loaded._manual_edits) == 1
        loaded.show_frame(17)
        qtbot.keyClick(loaded, Qt.Key.Key_P)
        assert rising_frames(loaded) == [(5, 7), (16, 17)]

    def test_p_with_nothing_selected_only_says_so(self, loaded, qtbot):
        unread(loaded)
        loaded.show_frame(18)
        qtbot.keyClick(loaded, Qt.Key.Key_P)
        assert loaded._manual_edits == []
        assert NOTHING_TO_PLACE_MESSAGE in loaded.message_label.text()

    @pytest.mark.parametrize("marker", [5, 7])
    def test_p_on_a_flash_that_has_a_reading_only_says_so(self, loaded, qtbot, marker):
        unread(loaded)
        loaded.brightness_graph.select_frame(marker)
        loaded.show_frame(8)
        qtbot.keyClick(loaded, Qt.Key.Key_P)
        assert loaded._manual_edits == []
        assert rising_frames(loaded) == [(5, 7), (15, None)]
        assert NOTHING_TO_PLACE_MESSAGE in loaded.message_label.text()

    def test_p_before_any_analysis_does_nothing_harmful(self, loaded, qtbot):
        qtbot.keyClick(loaded, Qt.Key.Key_P)
        assert loaded._manual_edits == []

    def test_shift_p_and_ctrl_p_do_nothing(self, loaded, qtbot):
        unread(loaded)
        loaded._goto_results_frame(15)
        loaded.show_frame(18)
        qtbot.keyClick(loaded, Qt.Key.Key_P, SHIFT)
        qtbot.keyClick(loaded, Qt.Key.Key_P, Qt.KeyboardModifier.ControlModifier)
        assert loaded._manual_edits == []

    def test_a_focused_spinbox_keeps_the_key(self, loaded, qtbot):
        unread(loaded)
        loaded._goto_results_frame(15)
        loaded.show_frame(18)
        loaded.fps_spin.setFocus()
        qtbot.keyClick(loaded.fps_spin, Qt.Key.Key_P)
        assert loaded._manual_edits == []

    def test_it_works_with_the_direction_filter_on_one_polarity(self, loaded, qtbot):
        """The next transition is the source's, of either polarity, whatever
        the Direction filter shows."""
        unread(loaded)
        loaded.brightness_graph.set_polarity("rising")
        loaded.brightness_graph.select_frame(15)
        loaded.show_frame(21)
        qtbot.keyClick(loaded, Qt.Key.Key_P)
        assert loaded._manual_edits == []
        assert "next transition (frame 20)" in loaded.message_label.text()
        loaded.show_frame(19)
        qtbot.keyClick(loaded, Qt.Key.Key_P)
        assert rising_frames(loaded) == [(5, 7), (15, 19)]


class TestMovingAPlacedPoint:
    def test_the_nudge_keys_move_it_within_the_limits(self, loaded, qtbot):
        unread(loaded)
        place_at(loaded, qtbot, 15, 18)
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)
        assert rising_frames(loaded)[1] == (15, 19)
        assert loaded.timeline.current_frame == 19
        assert "Display dark→light first-light 18 → 19" in loaded.message_label.text()
        # Frame 20 is the source's next transition.
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)
        assert rising_frames(loaded)[1] == (15, 19)
        assert "next transition (frame 20); frame 20 is not" in loaded.message_label.text()
        for _ in range(3):
            qtbot.keyClick(loaded, Qt.Key.Key_Left, SHIFT)
        assert rising_frames(loaded)[1] == (15, 16)
        qtbot.keyClick(loaded, Qt.Key.Key_Left, SHIFT)
        assert rising_frames(loaded)[1] == (15, 16)
        assert "Original frame (15); frame 15 is not" in loaded.message_label.text()
        assert loaded._manual_edits == [ManualEdit(
            "display", "rising", 15, first_frame=16, full_frame=16, placed=True)]
        assert loaded.brightness_graph.selection() == PLACED_15

    def test_the_panel_buttons_move_it_too(self, loaded, qtbot):
        unread(loaded)
        place_at(loaded, qtbot, 15, 17)
        loaded.edit_panel.nudge_fwd_btn.click()
        assert rising_frames(loaded)[1] == (15, 18)
        loaded.edit_panel.nudge_back_btn.click()
        assert rising_frames(loaded)[1] == (15, 17)

    def test_m_moves_it_to_the_playhead_within_the_limits(self, loaded, qtbot):
        unread(loaded)
        place_at(loaded, qtbot, 15, 18)
        loaded.show_frame(16)
        qtbot.keyClick(loaded, Qt.Key.Key_M)
        assert rising_frames(loaded)[1] == (15, 16)
        loaded.show_frame(22)
        qtbot.keyClick(loaded, Qt.Key.Key_M)
        assert rising_frames(loaded)[1] == (15, 16)
        assert "next transition (frame 20); frame 22 is not" in loaded.message_label.text()
        loaded.show_frame(19)
        loaded.edit_panel.set_btn.click()
        assert rising_frames(loaded)[1] == (15, 19)

    def test_placing_and_nudging_keep_the_exclude_ticks(self, loaded, qtbot):
        unread(loaded)
        model = loaded._rise_results_model
        model.item(0, loaded._exclude_col).setCheckState(Qt.CheckState.Checked)
        loaded._fall_results_model.item(0, loaded._exclude_col).setCheckState(
            Qt.CheckState.Checked)
        place_at(loaded, qtbot, 15, 17)
        assert loaded._rise_excluded == {0} and loaded._fall_excluded == {0}
        # The placed row is excluded like any pair, and a nudge keeps that.
        loaded._rise_results_model.item(1, loaded._exclude_col).setCheckState(
            Qt.CheckState.Checked)
        assert loaded._rise_excluded == {0, 1}
        assert [loaded._rise_summary_model.item(0, c).text() for c in range(1, 5)] == ["--.- ms"] * 4
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)
        assert rising_frames(loaded)[1] == (15, 18)
        assert loaded._rise_excluded == {0, 1} and loaded._fall_excluded == {0}
        item = loaded._rise_results_model.item(1, loaded._exclude_col)
        assert item.checkState() == Qt.CheckState.Checked

    def test_delete_on_it_deletes_nothing(self, loaded, qtbot):
        unread(loaded)
        place_at(loaded, qtbot, 15, 18)
        qtbot.keyClick(loaded, Qt.Key.Key_Delete)
        assert DISPLAY_DELETE_MESSAGE in loaded.message_label.text()
        assert loaded._manual_edits == [PLACED_15_AT_18]
        assert rising_frames(loaded) == [(5, 7), (15, 18)]
        assert loaded.edit_panel.delete_btn.text() == "Delete"


class TestResettingAPlacedPoint:
    def test_reset_removes_it_and_the_flash_has_no_reading_again(self, loaded, qtbot):
        unread(loaded)
        place_at(loaded, qtbot, 15, 18)
        loaded.edit_panel.reset_btn.click()
        assert loaded._manual_edits == []
        assert rising_frames(loaded) == [(5, 7), (15, None)]
        row = _row(loaded._rise_results_model, 1)
        assert row[COL_DISP_FIRST] == "—" and row["First (ms)"] == "no reading"
        assert row["✎"] == ""
        assert not loaded._rise_results_model.item(1, loaded._exclude_col).isCheckable()
        assert "Removed the placed Display point" in loaded.message_label.text()
        # The flash stays selected, by its Original marker, and the playhead
        # stays where the user was looking.
        assert loaded.brightness_graph.selection() == ORIGINAL_15
        assert loaded.timeline.current_frame == 18
        assert list(loaded.brightness_graph._sc_unmatched_rise.data["x"]) == [15.0]

    def test_it_can_be_placed_again_straight_away(self, loaded, qtbot):
        unread(loaded)
        place_at(loaded, qtbot, 15, 18)
        loaded._reset_selected()
        loaded.show_frame(17)
        qtbot.keyClick(loaded, Qt.Key.Key_P)
        assert rising_frames(loaded) == [(5, 7), (15, 17)]

    def test_reset_drops_its_exclude_tick_and_keeps_the_others(self, loaded, qtbot):
        unread(loaded)
        place_at(loaded, qtbot, 15, 18)
        for row in (0, 1):
            loaded._rise_results_model.item(row, loaded._exclude_col).setCheckState(
                Qt.CheckState.Checked)
        loaded._reset_selected()
        assert loaded._rise_excluded == {0}
        loaded.show_frame(18)
        qtbot.keyClick(loaded, Qt.Key.Key_P)
        assert loaded._rise_excluded == {0}
        item = loaded._rise_results_model.item(1, loaded._exclude_col)
        assert item.checkState() == Qt.CheckState.Unchecked

    def test_reset_all_removes_it(self, loaded, qtbot):
        unread(loaded)
        place_at(loaded, qtbot, 15, 18)
        place_at(loaded, qtbot, 20, 22)
        assert len(loaded._manual_edits) == 2
        loaded._reset_all_edits()
        assert loaded._manual_edits == []
        assert rising_frames(loaded) == [(5, 7), (15, None)]
        assert loaded.brightness_graph.get_reading_counts() == (2, 2)
        assert loaded.brightness_graph.selection() is None

    def test_nothing_else_is_disturbed(self, loaded, qtbot):
        """Placing, moving and removing a point leaves the other edits, the
        other measurements and the ROI undo as they were."""
        unread(loaded)
        graph = loaded.brightness_graph
        graph.select_frame(7)
        qtbot.keyClick(loaded, Qt.Key.Key_Left, SHIFT)       # Display 7 -> 6
        graph.select_frame(10)
        qtbot.keyClick(loaded, Qt.Key.Key_Delete)            # falling 10 deleted
        others = list(loaded._manual_edits)
        assert len(others) == 2
        measurements = list(graph.analysis().measurements)
        roi_undo = loaded.frame_view._undo
        assert roi_undo is not None

        place_at(loaded, qtbot, 15, 18)
        assert loaded._manual_edits == others + [PLACED_15_AT_18]
        assert [m for m in graph.analysis().measurements if m.original.frame != 15] == [
            m for m in measurements if m.original.frame != 15]
        qtbot.keyClick(loaded, Qt.Key.Key_Left, SHIFT)
        loaded._reset_selected()

        assert loaded._manual_edits == others
        assert list(graph.analysis().measurements) == measurements
        assert loaded.frame_view._undo is roi_undo
        assert loaded.frame_view.get_roi("original") == ROI_ORIG

    def test_placing_moving_and_resetting_never_detect_again(self, loaded, qtbot, monkeypatch):
        import ui.brightness_graph as module

        unread(loaded)
        calls = []
        monkeypatch.setattr(module, "detect", lambda *a: calls.append(a) or [])
        place_at(loaded, qtbot, 15, 18)
        qtbot.keyClick(loaded, Qt.Key.Key_Left, SHIFT)
        loaded.show_frame(19)
        qtbot.keyClick(loaded, Qt.Key.Key_M)
        loaded._reset_selected()
        place_at(loaded, qtbot, 20, 22)
        loaded._reset_all_edits()
        assert calls == []
        assert loaded._extractor is None


class TestPlacedPointWarning:
    def test_the_row_says_it_was_placed_by_hand(self, loaded, qtbot):
        unread(loaded)
        place_at(loaded, qtbot, 15, 18)
        tip = loaded._rise_results_model.item(1, loaded._warn_col).toolTip()
        assert tip.startswith("Placed by hand — ")
        assert "Display point placed by hand; the detector gave no reading" in tip
        assert WARNING_TEXT[W_PLACED][1] in tip
        assert WARNING_TEXT[W_NO_READING][0] not in tip
        manual_tip = loaded._rise_results_model.item(1, loaded._manual_col).toolTip()
        assert manual_tip.startswith("Placed by hand: display.")

    def test_the_banner_counts_it_as_a_flagged_pair(self, loaded, qtbot):
        unread(loaded)
        place_at(loaded, qtbot, 15, 18)
        assert loaded.quality_label.text() == (
            "⚠ 1 of 3 pairs flagged: placed by hand. "
            "1 of 4 flashes have no confident reading and are left out of "
            "the statistics.")
        loaded._reset_selected()
        assert loaded.quality_label.text().startswith("2 of 4 flashes have no")

    def test_exclude_flagged_ticks_it(self, loaded, qtbot):
        unread(loaded)
        assert not loaded.rise_exclude_flagged_btn.isEnabled()
        place_at(loaded, qtbot, 15, 18)
        assert loaded.rise_exclude_flagged_btn.isEnabled()
        loaded.rise_exclude_flagged_btn.click()
        assert loaded._rise_excluded == {1}
        assert not loaded.rise_exclude_flagged_btn.isEnabled()


class TestPlacedPointInTheCsv:
    @staticmethod
    def export(win, tmp_path, monkeypatch, name="export.csv") -> bytes:
        out_path = tmp_path / name
        monkeypatch.setattr(
            "ui.main_window.QFileDialog.getSaveFileName", lambda *a, **k: (str(out_path), ""))
        win._on_export_csv()
        return out_path.read_bytes()

    def test_the_row_is_filled_and_carries_placed_by_hand(self, loaded, qtbot, tmp_path, monkeypatch):
        unread(loaded)
        before = self.export(loaded, tmp_path, monkeypatch).decode("utf-8").splitlines()
        place_at(loaded, qtbot, 15, 18)
        after = self.export(loaded, tmp_path, monkeypatch).decode("utf-8").splitlines()
        fps = loaded.reader.fps_effective
        assert before[3] == "3,15,,Dark→Light,,,no-reading,N,v1"
        assert after[3] == f"3,15,18,Dark→Light,3.0,{round(3 / fps * 1000, 2)},placed-by-hand,N,v1"
        assert after[:3] + after[4:] == before[:3] + before[4:]
        assert "Exported 3 pairs and 1 flash with no reading" in loaded.message_label.text()

    def test_its_exclusion_is_exported(self, loaded, qtbot, tmp_path, monkeypatch):
        unread(loaded)
        place_at(loaded, qtbot, 15, 18)
        loaded._rise_results_model.item(1, loaded._exclude_col).setCheckState(
            Qt.CheckState.Checked)
        lines = self.export(loaded, tmp_path, monkeypatch).decode("utf-8").splitlines()
        assert lines[3].endswith(",placed-by-hand,Y,v1")

    def test_with_no_placed_point_the_file_is_byte_identical(
            self, loaded, qtbot, tmp_path, monkeypatch):
        """Before any point is placed, and again after one was placed and
        removed, the export is the same bytes."""
        unread(loaded)
        before = self.export(loaded, tmp_path, monkeypatch, "before.csv")
        assert before == (
            "#,Original 1st Pixel,Display 1st Pixel,Direction,"
            "First (frames),First (ms),Warnings,Excluded,Detector\n"
            "1,5,7,Dark→Light,2.0,66.67,,N,v1\n"
            "2,10,12,Light→Dark,2.0,66.67,,N,v1\n"
            "3,15,,Dark→Light,,,no-reading,N,v1\n"
            "4,20,,Light→Dark,,,no-reading,N,v1\n"
        ).encode("utf-8")
        place_at(loaded, qtbot, 15, 18)
        assert self.export(loaded, tmp_path, monkeypatch, "placed.csv") != before
        loaded._reset_selected()
        assert self.export(loaded, tmp_path, monkeypatch, "after.csv") == before


class TestPlacedPointInTheSidecar:
    def test_it_is_written_with_the_other_edits_in_a_version_2_file(self, loaded, qtbot):
        unread(loaded)
        loaded.brightness_graph.select_frame(7)
        qtbot.keyClick(loaded, Qt.Key.Key_Left, SHIFT)
        place_at(loaded, qtbot, 15, 18)
        loaded._save_sidecar()
        path = sidecar_path_for(loaded.reader.metadata.path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        assert raw["version"] == SIDECAR_VERSION == 2
        assert raw["manual_edits"] == [
            {"roi": "display", "polarity": "rising", "anchor_frame": 7,
             "first_frame": 6, "full_frame": 6, "deleted": False},
            {"roi": "display", "polarity": "rising", "anchor_frame": 15,
             "first_frame": 18, "full_frame": 18, "deleted": False, "placed": True},
        ]
        assert load_session(loaded.reader.metadata.path).manual_edits == loaded._manual_edits

    def test_placing_schedules_a_save(self, loaded, qtbot):
        unread(loaded)
        loaded._flush_sidecar()
        assert not _pending(loaded)
        place_at(loaded, qtbot, 15, 18)
        assert _pending(loaded)

    def test_reopening_restores_it_and_the_next_analysis_shows_it(
            self, loaded, qtbot, synth_video):
        unread(loaded)
        place_at(loaded, qtbot, 15, 18)
        loaded._save_sidecar()

        loaded.open_file(synth_video)
        assert loaded._manual_edits == [PLACED_15_AT_18]
        assert loaded.brightness_graph.get_pairs() == []
        assert "(1 manual edits)" in loaded.message_label.text()
        unread(loaded)
        assert rising_frames(loaded) == [(5, 7), (15, 18)]
        assert _row(loaded._rise_results_model, 1)[COL_DISP_FIRST] == "18"
        assert loaded._manual_edits == [PLACED_15_AT_18]

    def test_a_file_without_placed_points_has_no_such_field(self, loaded, qtbot):
        unread(loaded)
        loaded.brightness_graph.select_frame(7)
        qtbot.keyClick(loaded, Qt.Key.Key_Left, SHIFT)
        place_at(loaded, qtbot, 15, 18)
        loaded._reset_selected()
        loaded._save_sidecar()
        text = sidecar_path_for(loaded.reader.metadata.path).read_text(encoding="utf-8")
        assert "placed" not in text
        assert len(json.loads(text)["manual_edits"]) == 1


def _second_cycle(source_at, display_at=None):
    """_no_reading_arrays with the second rising transition of the source at
    `source_at` instead of 15, and the display answering it at `display_at`
    (not at all with None). 30 frames; the source falls again at 24."""
    orig = np.full(30, 20.0)
    orig[5:10] = 220.0
    orig[source_at:24] = 220.0
    disp = np.full(30, 20.0)
    disp[7:12] = 220.0
    if display_at is not None:
        disp[display_at:26] = 220.0
    return orig, disp


class TestPlacedPointAcrossAnalyses:
    def test_it_is_kept_when_the_clip_is_analysed_again(self, loaded, qtbot):
        unread(loaded)
        place_at(loaded, qtbot, 15, 18)
        unread(loaded)
        assert loaded._manual_edits == [PLACED_15_AT_18]
        assert rising_frames(loaded) == [(5, 7), (15, 18)]

    def test_it_follows_its_flash_when_the_flash_moves_a_little(self, loaded, qtbot):
        unread(loaded)
        place_at(loaded, qtbot, 15, 18)
        unread(loaded, _second_cycle(17))
        assert loaded._manual_edits == [ManualEdit(
            "display", "rising", 17, first_frame=18, full_frame=18, placed=True)]
        assert loaded._manual_edits == loaded.brightness_graph.get_manual_edits()
        assert rising_frames(loaded) == [(5, 7), (17, 18)]

    def test_it_stays_dormant_when_its_flash_is_gone(self, loaded, qtbot):
        unread(loaded)
        place_at(loaded, qtbot, 15, 18)
        orig, disp = _no_reading_arrays()
        orig[15:20] = 20.0
        unread(loaded, (orig, disp))
        assert rising_frames(loaded) == [(5, 7)]
        assert loaded._manual_edits == [PLACED_15_AT_18]
        assert loaded.edit_panel.count_label.text() == "1 manual edit"
        unread(loaded)
        assert rising_frames(loaded) == [(5, 7), (15, 18)]

    def test_when_the_detector_finds_a_reading_it_stays_as_the_users_edit(self, loaded, qtbot):
        unread(loaded)
        place_at(loaded, qtbot, 15, 18)
        unread(loaded, _second_cycle(15, display_at=17))
        graph = loaded.brightness_graph
        pair = graph.get_pairs_for("rising")[1]
        assert pair.display == Point(17, 18, manual=True)
        assert pair.quality_warnings() == ()
        assert loaded._manual_edits == [PLACED_15_AT_18]
        assert _row(loaded._rise_results_model, 1)["⚠"] == ""
        assert _row(loaded._rise_results_model, 1)["✎"] == "✎"

        # The marker is an ordinary Display marker now, carrying the edit.
        assert graph.select_frame(18)
        assert graph.selection() == EditTarget("display", "rising", 17, "first")
        panel = loaded.edit_panel
        assert panel.first_label.text() == "▸ first-light  18  (auto 17)"
        assert panel.reset_btn.isEnabled() and not panel.place_btn.isEnabled()
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)
        assert rising_frames(loaded)[1] == (15, 19)
        assert len(loaded._manual_edits) == 1 and loaded._manual_edits[0].placed

        # Reset shows the detector's frame.
        panel.reset_btn.click()
        assert loaded._manual_edits == []
        assert graph.get_pairs_for("rising")[1].display == Point(17, 17)
        assert "Restored the measured transition" in loaded.message_label.text()
        assert not panel.reset_btn.isEnabled()


class TestPlacedPointWithTrackedRois:
    FLASHES = (
        Flash("rising", 5, 7), Flash("falling", 10, 12),
        Flash("rising", 15, None, NO_RESPONSE), Flash("falling", 20, None, NO_RESPONSE),
    )

    def tracked(self, win, lost_display=()):
        orig, disp = _no_reading_arrays()
        lost = np.zeros(len(orig), bool)
        lost[list(lost_display)] = True
        finish_tracked(
            win, orig, disp,
            (made_track(np.zeros(len(orig))), made_track(np.zeros(len(orig)), lost)),
            flashes=self.FLASHES)
        assert win._analysis_tracked
        return win

    def test_it_is_placed_moved_and_reset_the_same_way(self, loaded, qtbot):
        self.tracked(loaded)
        place_at(loaded, qtbot, 15, 18)
        assert loaded._manual_edits == [PLACED_15_AT_18]
        assert rising_frames(loaded) == [(5, 7), (15, 18)]
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)
        qtbot.keyClick(loaded, Qt.Key.Key_Right, SHIFT)
        assert rising_frames(loaded)[1] == (15, 19)
        loaded._reset_selected()
        assert rising_frames(loaded) == [(5, 7), (15, None)]
        place_at(loaded, qtbot, 20, 23)
        row = _row(loaded._fall_results_model, 1)
        assert (row[COL_ORIG_FIRST], row[COL_DISP_FIRST]) == ("20", "23")

    def test_a_loss_inside_the_placed_measurement_is_flagged_beside_it(
            self, loaded, qtbot, tmp_path, monkeypatch):
        self.tracked(loaded, lost_display=[17])
        place_at(loaded, qtbot, 15, 18)
        pair = loaded.brightness_graph.get_pairs_for("rising")[1]
        assert pair.quality_warnings() == (W_PLACED, W_TRACKING_LOST)
        lines = export_csv(loaded, tmp_path, monkeypatch)
        assert lines[3].startswith("3,15,18,Dark→Light,3.0,")
        assert lines[3].endswith(",placed-by-hand;tracking-lost,N,v1+tracking")
