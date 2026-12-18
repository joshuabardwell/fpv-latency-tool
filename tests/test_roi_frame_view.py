from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QPixmap

from core.roi import ROI
from ui.roi_frame_view import RoiFrameView


def make_view(qtbot):
    """View sized 400x500 (500 = the widget's minimum height) showing a
    200x100 frame -> scaled to 400x200, centered with a 150 px vertical
    offset. Scale factor label->frame is 0.5x."""
    view = RoiFrameView()
    qtbot.addWidget(view)
    view.resize(400, 500)
    pm = QPixmap(200, 100)
    pm.fill(Qt.GlobalColor.darkGray)
    view.set_frame(pm, 200, 100)
    return view


def drag(qtbot, view, x1, y1, x2, y2):
    qtbot.mousePress(view, Qt.MouseButton.LeftButton, pos=QPoint(x1, y1))
    qtbot.mouseMove(view, QPoint(x2, y2))
    qtbot.mouseRelease(view, Qt.MouseButton.LeftButton, pos=QPoint(x2, y2))


class TestRoiDrawing:
    def test_drag_creates_roi_and_emits(self, qtbot):
        view = make_view(qtbot)
        view.draw_mode = "original"
        emitted = []
        view.roi_changed.connect(lambda name, roi: emitted.append((name, roi)))
        drag(qtbot, view, 100, 200, 300, 290)
        roi = view.get_roi("original")
        assert roi == ROI(50, 25, 100, 45)
        assert emitted == [("original", roi)]

    def test_aborted_click_restores_previous_roi(self, qtbot):
        """Regression: a stray click in draw mode used to silently delete
        the existing ROI without any notification."""
        view = make_view(qtbot)
        prev = ROI(10, 10, 50, 30)
        view.set_roi("original", prev)
        view.draw_mode = "original"
        emitted = []
        view.roi_changed.connect(lambda name, roi: emitted.append((name, roi)))
        drag(qtbot, view, 200, 250, 202, 251)  # 1x0 frame-px drag -> aborted
        assert view.get_roi("original") == prev
        assert emitted == []

    def test_draw_modes_are_independent(self, qtbot):
        view = make_view(qtbot)
        view.draw_mode = "display"
        drag(qtbot, view, 100, 200, 300, 290)
        assert view.get_roi("display") is not None
        assert view.get_roi("original") is None

    def test_aborted_click_clears_undo_slot(self, qtbot):
        """Regression: after an abort-restore, a leftover undo snapshot made
        Ctrl+Z a no-op that still invalidated the caller's results."""
        view = make_view(qtbot)
        prev = ROI(10, 10, 50, 30)
        view.set_roi("original", prev)
        view.draw_mode = "original"
        drag(qtbot, view, 200, 250, 202, 251)  # aborted click
        assert view.undo_roi() is False
        assert view.get_roi("original") == prev

    def test_undo_restores_previous_state(self, qtbot):
        view = make_view(qtbot)
        first = ROI(10, 10, 50, 30)
        second = ROI(20, 20, 60, 40)
        view.set_roi("original", first)
        view.set_roi("original", second)
        assert view.undo_roi() is True
        assert view.get_roi("original") == first
        assert view.undo_roi() is False  # single level

    def test_clear_rois(self, qtbot):
        view = make_view(qtbot)
        view.set_roi("original", ROI(10, 10, 50, 30))
        view.clear_rois()
        assert view.get_roi("original") is None
        assert view.get_roi("display") is None


class TestDrawingFrame:
    """Each ROI remembers the video frame it was drawn on."""

    def test_a_drag_records_the_frame_on_screen(self, qtbot):
        view = make_view(qtbot)
        view.set_current_index(137)
        view.draw_mode = "display"
        drag(qtbot, view, 100, 200, 300, 290)
        assert view.roi_frame("display") == 137
        assert view.roi_frame("original") is None

    def test_set_roi_records_the_frame_it_is_given_or_none(self, qtbot):
        view = make_view(qtbot)
        view.set_current_index(50)
        view.set_roi("original", ROI(1, 2, 30, 40), frame=12)
        view.set_roi("display", ROI(5, 6, 30, 40))
        assert view.roi_frame("original") == 12
        # Not drawn on screen: the frame is not known, not the current one.
        assert view.roi_frame("display") is None

    def test_redrawing_replaces_the_frame(self, qtbot):
        view = make_view(qtbot)
        view.set_roi("original", ROI(1, 2, 30, 40), frame=12)
        view.set_current_index(80)
        view.draw_mode = "original"
        drag(qtbot, view, 100, 200, 300, 290)
        assert view.roi_frame("original") == 80

    def test_undo_restores_the_frame_with_the_rectangle(self, qtbot):
        view = make_view(qtbot)
        view.set_roi("original", ROI(1, 2, 30, 40), frame=12)
        view.set_roi("original", ROI(9, 9, 30, 40), frame=77)
        assert view.undo_roi()
        assert view.get_roi("original") == ROI(1, 2, 30, 40)
        assert view.roi_frame("original") == 12

    def test_an_abandoned_drag_keeps_the_frame(self, qtbot):
        view = make_view(qtbot)
        view.set_roi("original", ROI(1, 2, 30, 40), frame=12)
        view.set_current_index(99)
        view.draw_mode = "original"
        drag(qtbot, view, 100, 200, 101, 201)
        assert view.get_roi("original") == ROI(1, 2, 30, 40)
        assert view.roi_frame("original") == 12

    def test_clearing_forgets_the_frames(self, qtbot):
        view = make_view(qtbot)
        view.set_roi("original", ROI(1, 2, 30, 40), frame=12)
        view.clear_rois()
        assert view.roi_frame("original") is None


class TestShownRectangle:
    """set_shown changes what is on screen and nothing else."""

    def test_it_does_not_change_the_roi_or_emit(self, qtbot):
        view = make_view(qtbot)
        view.set_roi("original", ROI(10, 10, 40, 30), frame=3)
        emitted = []
        view.roi_changed.connect(lambda *a: emitted.append(a))
        view.set_shown("original", ROI(60, 20, 40, 30), dashed=True)
        assert view.get_roi("original") == ROI(10, 10, 40, 30)
        assert view.roi_frame("original") == 3
        assert emitted == []
        view.clear_shown()
        assert view.get_roi("original") == ROI(10, 10, 40, 30)
        assert emitted == []

    def painted(self, view) -> bytes:
        image = view.pixmap().toImage()
        return bytes(image.constBits().asarray(image.sizeInBytes()))

    def test_the_shown_rectangle_is_what_is_drawn(self, qtbot):
        view = make_view(qtbot)
        view.set_roi("original", ROI(10, 10, 40, 30))
        drawn = self.painted(view)
        view.set_shown("original", ROI(120, 50, 40, 30))
        moved = self.painted(view)
        assert moved != drawn
        # The same picture as an ROI drawn there.
        other = make_view(qtbot)
        other.set_roi("original", ROI(120, 50, 40, 30))
        assert moved == self.painted(other)
        view.clear_shown("original")
        assert self.painted(view) == drawn

    def test_a_lost_rectangle_is_drawn_differently(self, qtbot):
        view = make_view(qtbot)
        view.set_roi("display", ROI(10, 10, 80, 50))
        view.set_shown("display", ROI(10, 10, 80, 50))
        solid = self.painted(view)
        view.set_shown("display", ROI(10, 10, 80, 50), dashed=True)
        assert self.painted(view) != solid

    def test_one_name_can_be_cleared_alone(self, qtbot):
        view = make_view(qtbot)
        view.set_roi("original", ROI(10, 10, 40, 30))
        view.set_roi("display", ROI(100, 10, 40, 30))
        view.set_shown("original", ROI(20, 40, 40, 30))
        view.set_shown("display", ROI(110, 40, 40, 30))
        view.clear_shown("original")
        assert set(view._shown) == {"display"}

    def test_a_new_drag_takes_the_shown_rectangle_away(self, qtbot):
        view = make_view(qtbot)
        view.set_roi("original", ROI(10, 10, 40, 30))
        view.set_shown("original", ROI(20, 40, 40, 30))
        view.draw_mode = "original"
        drag(qtbot, view, 100, 200, 300, 290)
        assert "original" not in view._shown
        assert view.get_roi("original") == ROI(50, 25, 100, 45)

    def test_an_abandoned_drag_puts_it_back(self, qtbot):
        view = make_view(qtbot)
        view.set_roi("original", ROI(10, 10, 40, 30))
        view.set_shown("original", ROI(20, 40, 40, 30), dashed=True)
        view.draw_mode = "original"
        drag(qtbot, view, 100, 200, 101, 201)
        assert view._shown["original"] == (ROI(20, 40, 40, 30), True)
