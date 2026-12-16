"""
Keyboard-focus rules (ui/focus.py): the roles, the audit, and the manager
that takes focus away from value-entry controls.

Keys are sent the way Qt routes them: to the focus widget if there is one,
otherwise to the window. Sending them straight at the window would bypass
focus, which is the thing under test.
"""

import pytest
from PyQt6.QtCore import QEvent, QPoint, Qt, QTimer
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QDialog,
    QDialogButtonBox,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.roi import ROI
from tests.conftest import SYNTH_H, SYNTH_ORIG_RISE, SYNTH_W
from ui import focus
from ui.brightness_graph import BrightnessGraphWidget
from ui.edit_panel import TransitionEditPanel
from ui.focus import FocusRole
from ui.main_window import MainWindow
from ui.roi_frame_view import RoiFrameView
from ui.timeline import TimelineWidget
from ui.zoom_bar import ZoomBarWidget

ROI_ORIG = ROI(2, 2, SYNTH_W // 2 - 4, SYNTH_H - 4)
ROI_DISP = ROI(SYNTH_W // 2 + 2, 2, SYNTH_W // 2 - 4, SYNTH_H - 4)

# Every spinbox in the main window, with a value to type into it that is in
# range and leaves the synthetic clip's transitions detectable.
# test_every_spinbox_is_listed fails when one is added and not listed here.
SPINBOXES = {
    "fps_spin": "60",
    "known_period_spin": "500",
    "delta_spin": "30",
    "spacing_spin": "2",
    "max_latency_spin": "5",
    "edge_sigma_spin": "2",
}

LEFT = Qt.MouseButton.LeftButton


@pytest.fixture
def window(qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    return w


@pytest.fixture
def analyzed(window, synth_video, qtbot):
    """A window with the synthetic clip analyzed, so every spinbox is enabled
    and visible and there are transitions to walk."""
    window.open_file(synth_video)
    window.frame_view.set_roi("original", ROI_ORIG)
    window.frame_view.set_roi("display", ROI_DISP)
    window._on_analyze_clicked()
    qtbot.waitUntil(lambda: window._extractor is None, timeout=10000)
    return window


def nothing_focused(win) -> bool:
    fw = QApplication.focusWidget()
    return fw is None or fw is win


def send_key(qtbot, win, key) -> None:
    qtbot.keyClick(QApplication.focusWidget() or win, key)


def click_into(qtbot, spin) -> None:
    # The offscreen screen is 800 px wide, which clips the left column, and a
    # click on a clipped widget lands on whatever covers it. Scroll the
    # spinbox into view and click its left end, which is the line edit.
    spin.window().findChild(QScrollArea).ensureWidgetVisible(spin)
    qtbot.mouseClick(spin, LEFT, pos=QPoint(6, spin.height() // 2))
    assert spin.hasFocus()


def type_value(qtbot, spin, text: str) -> None:
    spin.selectAll()
    qtbot.keyClicks(spin, text)


def assert_navigation_works(qtbot, win) -> None:
    """Nothing holds focus and a navigation key reaches keyPressEvent."""
    assert nothing_focused(win)
    win.show_frame(3)
    send_key(qtbot, win, Qt.Key.Key_Right)
    assert win.timeline.current_frame == 4


# --------------------------------------------------------------------- audit

class TestAudit:
    def test_main_window_follows_the_rules(self, window):
        assert focus.audit(window) == []

    def test_main_window_follows_the_rules_after_analysis(self, analyzed):
        analyzed.polarity_combo.view()  # the popup exists from first use on
        assert focus.audit(analyzed) == []

    def test_every_spinbox_is_listed(self, window):
        found = set(window.findChildren(QAbstractSpinBox))
        assert found == {getattr(window, name) for name in SPINBOXES}

    def test_every_spinbox_is_an_entry_control(self, window):
        for spin in window.findChildren(QAbstractSpinBox):
            assert focus.role_of(spin) is FocusRole.ENTRY
            assert spin.focusPolicy() == Qt.FocusPolicy.ClickFocus

    def test_catches_an_undeclared_button(self, window):
        QPushButton("New", window.centralWidget())
        problems = focus.audit(window)
        assert any("QPushButton 'New'" in p and "no focus role" in p for p in problems)
        assert any("QPushButton 'New'" in p and "can take keyboard focus" in p
                   for p in problems)

    def test_catches_an_undeclared_spinbox(self, window):
        QSpinBox(window.centralWidget())
        problems = focus.audit(window)
        assert any(p.startswith("QSpinBox") and "no focus role" in p for p in problems)
        assert any(p.startswith("QSpinBox") and "can take keyboard focus" in p
                   for p in problems)

    def test_apply_defaults_brings_new_stock_controls_into_line(self, window):
        button = QPushButton("New", window.centralWidget())
        spin = QSpinBox(window.centralWidget())
        focus.apply_defaults(window)
        assert focus.audit(window) == []
        assert focus.role_of(button) is FocusRole.PASSIVE
        assert focus.role_of(spin) is FocusRole.ENTRY

    def test_catches_an_undeclared_custom_input_widget(self, window):
        """A widget that handles the mouse itself is a control even though a
        plain QWidget cannot take focus, and has no default role."""
        class Knob(QWidget):
            def mousePressEvent(self, event):
                pass

        Knob(window.centralWidget())
        focus.apply_defaults(window)
        problems = focus.audit(window)
        assert len(problems) == 1 and "Knob" in problems[0]

    def test_ignores_a_plain_container_subclass(self, window):
        class Box(QWidget):
            pass

        Box(window.centralWidget())
        assert focus.audit(window) == []

    def test_catches_a_focusable_part_of_a_passive_control(self, window):
        header = window.rise_results_table.horizontalHeader()
        header.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        problems = focus.audit(window)
        assert len(problems) == 1 and "part of QTableView" in problems[0]

    def test_catches_a_passive_control_made_focusable_again(self, window):
        window.analyze_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        problems = focus.audit(window)
        assert len(problems) == 1 and "QPushButton 'Analyze'" in problems[0]

    def test_catches_an_entry_control_that_takes_tab_focus(self, window):
        window.delta_spin.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        problems = focus.audit(window)
        assert len(problems) == 1 and "must be ClickFocus" in problems[0]

    def test_controls_inside_a_scroll_area_are_not_its_parts(self, qtbot):
        """A scroll area's role must not cover the controls it scrolls."""
        area = QScrollArea()
        qtbot.addWidget(area)
        content = QWidget()
        button = QPushButton("In", content)
        area.setWidget(content)
        focus.apply(area, FocusRole.PASSIVE)
        assert button.focusPolicy() != Qt.FocusPolicy.NoFocus
        assert any("QPushButton 'In'" in p for p in focus.audit(area))

    def test_dialogs_are_not_audited(self, window):
        dlg = QDialog(window)
        QLineEdit(dlg)
        QPushButton("OK", dlg)
        assert focus.audit(window) == []
        focus.apply_defaults(window)
        assert dlg.findChild(QPushButton).focusPolicy() != Qt.FocusPolicy.NoFocus


class TestCustomWidgetsDeclareTheirOwnRole:
    @pytest.mark.parametrize("cls", [
        BrightnessGraphWidget, TimelineWidget, ZoomBarWidget, RoiFrameView,
    ])
    def test_standalone_widget_is_passive(self, qtbot, cls):
        widget = cls()
        qtbot.addWidget(widget)
        assert focus.role_of(widget) is FocusRole.PASSIVE
        assert widget.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert focus.audit(widget) == []

    def test_edit_panel_buttons_are_passive(self, qtbot):
        panel = TransitionEditPanel()
        qtbot.addWidget(panel)
        buttons = panel.findChildren(QPushButton)
        assert buttons
        for button in buttons:
            assert focus.role_of(button) is FocusRole.PASSIVE
        assert focus.audit(panel) == []


# ------------------------------------------------------- leaving a spinbox

class TestEntryGivesFocusBack:
    @pytest.mark.parametrize("key", [
        Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Escape,
    ])
    @pytest.mark.parametrize("spin_attr", SPINBOXES)
    def test_commit_key_releases_focus(self, analyzed, qtbot, spin_attr, key):
        """Typing a value and pressing Enter (or Escape) commits it and hands
        the keyboard back: the next Down walks to a transition and leaves the
        value alone."""
        spin = getattr(analyzed, spin_attr)
        click_into(qtbot, spin)
        type_value(qtbot, spin, SPINBOXES[spin_attr])
        qtbot.keyClick(spin, key)
        qtbot.waitUntil(lambda: nothing_focused(analyzed))
        assert spin.value() == float(SPINBOXES[spin_attr])
        assert not spin.lineEdit().hasSelectedText()

        analyzed.show_frame(0)
        send_key(qtbot, analyzed, Qt.Key.Key_Down)
        assert analyzed.timeline.current_frame == SYNTH_ORIG_RISE
        assert spin.value() == float(SPINBOXES[spin_attr])

    @pytest.mark.parametrize("spin_attr", SPINBOXES)
    def test_editing_keys_stay_in_the_spinbox(self, analyzed, qtbot, spin_attr):
        """While a spinbox is focused its own keys edit it and do not move
        the playhead."""
        spin = getattr(analyzed, spin_attr)
        analyzed.show_frame(5)
        click_into(qtbot, spin)
        spin.setValue(spin.minimum() + 20 * spin.singleStep())
        start = spin.value()

        qtbot.keyClick(spin, Qt.Key.Key_Up)
        assert spin.value() == pytest.approx(start + spin.singleStep())
        qtbot.keyClick(spin, Qt.Key.Key_Down)
        assert spin.value() == pytest.approx(start)
        qtbot.keyClick(spin, Qt.Key.Key_PageUp)
        assert spin.value() == pytest.approx(start + 10 * spin.singleStep())
        qtbot.keyClick(spin, Qt.Key.Key_PageDown)

        edit = spin.lineEdit()
        qtbot.keyClick(spin, Qt.Key.Key_End)
        end_pos = edit.cursorPosition()
        qtbot.keyClick(spin, Qt.Key.Key_Home)
        assert edit.cursorPosition() < end_pos
        qtbot.keyClick(spin, Qt.Key.Key_Right)
        qtbot.keyClick(spin, Qt.Key.Key_Left)

        assert spin.hasFocus()
        assert analyzed.timeline.current_frame == 5

    @pytest.mark.parametrize("spin_attr", SPINBOXES)
    def test_disabling_releases_focus(self, analyzed, qtbot, spin_attr):
        spin = getattr(analyzed, spin_attr)
        click_into(qtbot, spin)
        spin.setEnabled(False)
        assert not spin.hasFocus()
        assert_navigation_works(qtbot, analyzed)

    @pytest.mark.parametrize("spin_attr", SPINBOXES)
    def test_hiding_releases_focus(self, analyzed, qtbot, spin_attr):
        spin = getattr(analyzed, spin_attr)
        click_into(qtbot, spin)
        spin.hide()
        assert not spin.hasFocus()
        assert_navigation_works(qtbot, analyzed)

    def test_hiding_an_ancestor_releases_focus(self, analyzed, qtbot):
        click_into(qtbot, analyzed.known_period_spin)
        analyzed.fps_verify_widget.hide()
        assert not analyzed.known_period_spin.hasFocus()
        assert_navigation_works(qtbot, analyzed)

    @pytest.mark.parametrize("spin_attr", [
        "delta_spin", "spacing_spin", "max_latency_spin", "known_period_spin",
    ])
    def test_clearing_rois_releases_focus(self, analyzed, qtbot, spin_attr):
        """Clearing the ROIs throws the analysis away, which disables the
        detection spinboxes and hides the FPS verification row. click() and
        not a mouse click, which would release focus by itself."""
        spin = getattr(analyzed, spin_attr)
        click_into(qtbot, spin)
        analyzed.clear_rois_btn.click()
        assert not (spin.isEnabled() and spin.isVisible())
        assert not spin.hasFocus()
        assert_navigation_works(qtbot, analyzed)

    @pytest.mark.parametrize("spin_attr", SPINBOXES)
    def test_window_deactivation_releases_focus(self, analyzed, spin_attr):
        """The WindowDeactivate event is delivered by hand: the offscreen
        platform has no second application to switch to."""
        spin = getattr(analyzed, spin_attr)
        spin.setFocus()
        spin.selectAll()
        QApplication.sendEvent(analyzed, QEvent(QEvent.Type.WindowDeactivate))
        assert not spin.hasFocus()
        assert analyzed.focusWidget() is None
        assert not spin.lineEdit().hasSelectedText()

    def test_click_from_one_spinbox_into_another_moves_focus(self, analyzed, qtbot):
        click_into(qtbot, analyzed.delta_spin)
        click_into(qtbot, analyzed.spacing_spin)
        assert not analyzed.delta_spin.hasFocus()

    def test_click_inside_the_focused_spinbox_keeps_focus(self, analyzed, qtbot):
        spin = analyzed.delta_spin
        click_into(qtbot, spin)
        qtbot.mouseClick(spin, LEFT, pos=QPoint(12, spin.height() // 2))
        assert spin.hasFocus()

    def test_deferred_release_spares_a_spinbox_clicked_since(self, analyzed, qtbot):
        """Enter schedules the release for after the spinbox has handled the
        key. If the user is in another spinbox by then, that one keeps
        focus."""
        click_into(qtbot, analyzed.delta_spin)
        # QTest.keyClick would run the event loop and with it the release.
        manager = analyzed._focus_manager
        QTimer.singleShot(0, lambda: manager.release(analyzed.delta_spin))
        analyzed.spacing_spin.setFocus()
        qtbot.wait(20)
        assert analyzed.spacing_spin.hasFocus()


# ------------------------------------------- clicking things that are PASSIVE

def _click_graph(win, qtbot):
    with qtbot.waitSignal(win.brightness_graph.frame_clicked, timeout=1000):
        qtbot.mouseClick(win.brightness_graph.viewport(), LEFT)


def _click_timeline(win, qtbot):
    tl = win.timeline
    with qtbot.waitSignal(tl.frame_changed, timeout=1000):
        qtbot.mouseClick(tl, LEFT, pos=QPoint(tl._frame_to_x(20), tl.height() // 2))
    assert tl.current_frame == 20


def _drag_timeline_handle(win, qtbot):
    tl = win.timeline
    y = tl.height() // 2
    qtbot.mousePress(tl, LEFT, pos=QPoint(tl._frame_to_x(tl.in_point), y))
    qtbot.mouseMove(tl, QPoint(tl._frame_to_x(8), y))
    qtbot.mouseRelease(tl, LEFT, pos=QPoint(tl._frame_to_x(8), y))
    assert tl.in_point == 8
    tl.set_in_point(0)


def _click_zoom_bar(win, qtbot):
    qtbot.mouseClick(win.zoom_bar, LEFT)


def _click_video(win, qtbot):
    qtbot.mouseClick(win.frame_view, LEFT)


def _click_button(win, qtbot):
    before = win.timeline.current_frame
    qtbot.mouseClick(win.next_button, LEFT)
    assert win.timeline.current_frame == before + 1


def _click_checkable_button(win, qtbot):
    qtbot.mouseClick(win.roi_original_btn, LEFT)
    assert win.roi_original_btn.isChecked()
    qtbot.mouseClick(win.roi_original_btn, LEFT)


def _click_edit_panel_button(win, qtbot):
    win._goto_next_transition()
    assert win.edit_panel.nudge_fwd_btn.isEnabled()
    with qtbot.waitSignal(win.edit_panel.nudge_requested, timeout=1000):
        qtbot.mouseClick(win.edit_panel.nudge_fwd_btn, LEFT)


def _click_results_row(win, qtbot):
    table = win.rise_results_table
    index = table.model().index(0, win._orig_frame_col)
    qtbot.mouseClick(table.viewport(), LEFT, pos=table.visualRect(index).center())
    assert table.selectionModel().isRowSelected(0, index.parent())


def _toggle_exclude_checkbox(win, qtbot):
    table = win.rise_results_table
    index = table.model().index(0, win._exclude_col)
    rect = table.visualRect(index)
    assert not win._rise_excluded
    qtbot.mouseClick(table.viewport(), LEFT,
                     pos=QPoint(rect.left() + 10, rect.center().y()))
    assert win._rise_excluded == {0}


def _click_summary_table(win, qtbot):
    summary = win.rise_results_container.findChildren(type(win.rise_results_table))[0]
    assert summary is not win.rise_results_table
    qtbot.mouseClick(summary.viewport(), LEFT)


def _click_left_column_background(win, qtbot):
    qtbot.mouseClick(win.status_label, LEFT)


def _use_combo_popup(win, qtbot):
    combo = win.polarity_combo
    qtbot.mouseClick(combo, LEFT)
    view = combo.view()
    qtbot.waitUntil(view.isVisible)
    # The popup ignores a release that comes within a double-click interval
    # of opening, so a click-and-hold on the combo does not pick an item.
    qtbot.wait(QApplication.doubleClickInterval() + 50)
    qtbot.mouseClick(view.viewport(), LEFT,
                     pos=view.visualRect(view.model().index(1, 0)).center())
    qtbot.waitUntil(lambda: not view.isVisible())
    assert combo.currentIndex() == 1


PASSIVE_ACTIONS = {
    "graph": _click_graph,
    "timeline": _click_timeline,
    "timeline handle drag": _drag_timeline_handle,
    "zoom bar": _click_zoom_bar,
    "video": _click_video,
    "button": _click_button,
    "checkable button": _click_checkable_button,
    "edit panel button": _click_edit_panel_button,
    "results row": _click_results_row,
    "exclude checkbox": _toggle_exclude_checkbox,
    "summary table": _click_summary_table,
    "left column background": _click_left_column_background,
    "combo popup": _use_combo_popup,
}


class TestPassiveControls:
    @pytest.mark.parametrize("action", PASSIVE_ACTIONS)
    def test_using_it_leaves_nothing_focused(self, analyzed, qtbot, action):
        PASSIVE_ACTIONS[action](analyzed, qtbot)
        assert_navigation_works(qtbot, analyzed)

    @pytest.mark.parametrize("action", PASSIVE_ACTIONS)
    def test_using_it_takes_focus_from_a_spinbox(self, analyzed, qtbot, action):
        """The click releases the spinbox and still does its normal job (each
        action asserts its own effect)."""
        click_into(qtbot, analyzed.delta_spin)
        PASSIVE_ACTIONS[action](analyzed, qtbot)
        assert not analyzed.delta_spin.hasFocus()
        assert_navigation_works(qtbot, analyzed)

    @pytest.mark.parametrize("spin_attr", SPINBOXES)
    def test_click_away_releases_every_spinbox(self, analyzed, qtbot, spin_attr):
        click_into(qtbot, getattr(analyzed, spin_attr))
        _click_button(analyzed, qtbot)
        assert_navigation_works(qtbot, analyzed)


# ------------------------------------------------- dialogs and the lifecycle

class TestManagerScope:
    def test_dialog_keeps_normal_focus_behaviour(self, analyzed, qtbot):
        """Typing, Enter and Tab inside a dialog owned by the main window are
        untouched: the manager acts only on the main window's ENTRY controls."""
        dlg = QDialog(analyzed)
        layout = QVBoxLayout(dlg)
        edit = QLineEdit()
        spin = QSpinBox()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        for w in (edit, spin, buttons):
            layout.addWidget(w)
        dlg.show()
        dlg.activateWindow()
        edit.setFocus()
        qtbot.waitUntil(edit.hasFocus)

        qtbot.keyClicks(edit, "abc")
        qtbot.keyClick(edit, Qt.Key.Key_Return)
        qtbot.wait(20)
        assert edit.text() == "abc"
        assert edit.hasFocus()

        qtbot.keyClick(edit, Qt.Key.Key_Tab)
        assert spin.hasFocus()
        qtbot.keyClick(spin, Qt.Key.Key_Return)
        qtbot.wait(20)
        assert spin.hasFocus()
        qtbot.mouseClick(edit, LEFT)
        assert edit.hasFocus()
        dlg.close()

    def test_cli_dialog_copy_button_works(self, analyzed, qtbot):
        seen = {}

        def use_dialog():
            dlg = QApplication.activeModalWidget()
            try:
                copy = next(b for b in dlg.findChildren(QPushButton)
                            if b.text() == "Copy")
                QApplication.clipboard().clear()
                qtbot.mouseClick(copy, LEFT)
                seen["text"] = QApplication.clipboard().text()
            finally:
                dlg.accept()

        QTimer.singleShot(0, use_dialog)
        analyzed._on_show_cli()
        assert seen["text"] == analyzed._build_cli_command()

    def test_remove_uninstalls_the_filter(self, analyzed, qtbot):
        analyzed._focus_manager.remove()
        analyzed.delta_spin.setFocus()
        qtbot.mouseClick(analyzed.next_button, LEFT)
        assert analyzed.delta_spin.hasFocus()

    def test_close_removes_the_filter(self, analyzed, qtbot, monkeypatch):
        removed = []
        monkeypatch.setattr(analyzed._focus_manager, "remove",
                            lambda: removed.append(True))
        analyzed.close()
        assert removed == [True]
