import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QMouseEvent, QWheelEvent
from pyqtgraph.graphicsItems.ScatterPlotItem import Symbols

from conftest import series_from_mean
from core.manual import EditTarget, ManualEdit
from core.view_range import MIN_ZOOM_FRAMES
from ui.brightness_graph import BrightnessGraphWidget


def set_data(g, orig, disp, in_point=0, **kwargs):
    """Load two brightness traces the way the extractor delivers them."""
    g.set_data(series_from_mean(orig), series_from_mean(disp), in_point, **kwargs)


def make_graph(qtbot):
    g = BrightnessGraphWidget()
    qtbot.addWidget(g)
    return g


def load_graph(qtbot, n=200, in_point=1000):
    """A graph with real data loaded and shown, so ViewBox pixel geometry
    (needed by wheel-zoom and click-drag pan) is meaningful -- mirrors the
    setup in TestBrightnessGraphPlayhead.test_visible_and_positioned_after_set_data."""
    g = make_graph(qtbot)
    g.resize(400, g.height())
    g.show()
    qtbot.waitExposed(g)
    orig = np.linspace(20, 220, n)
    disp = orig.copy()
    set_data(g, orig, disp, in_point)
    return g


def _apex_is_up(symbol_key):
    """True if the named pyqtgraph triangle symbol's lone vertex is at the
    top (min y) -- i.e. it renders pointing up."""
    path = Symbols[symbol_key]
    ys = [path.elementAt(i).y for i in range(path.elementCount() - 1)]
    counts = {y: ys.count(y) for y in set(ys)}
    apex_y = min(counts, key=counts.get)
    return apex_y == min(ys)


class TestBrightnessGraphTransitionSymbols:
    def test_rise_markers_point_up_and_fall_markers_point_down(self, qtbot):
        """Locks in the rise/fall symbol swap (was rise="t" rendering down,
        fall="t2" rendering right) against the module docstring's
        triangle-up = rising / triangle-down = falling contract."""
        g = make_graph(qtbot)
        rise_items = (g._sc_rise_orig, g._sc_rise_disp, g._sc_unmatched_rise)
        fall_items = (g._sc_fall_orig, g._sc_fall_disp, g._sc_unmatched_fall)
        for item in rise_items:
            assert _apex_is_up(item.opts["symbol"])
        for item in fall_items:
            assert not _apex_is_up(item.opts["symbol"])


class TestBrightnessGraphMarkerContrast:
    def test_signal_lines_paint_above_transition_markers(self, qtbot):
        g = make_graph(qtbot)
        assert g._line_orig.zValue() > g._sc_rise_orig.zValue()
        assert g._line_orig.zValue() > g._sc_fall_orig.zValue()
        assert g._line_disp.zValue() > g._sc_rise_disp.zValue()
        assert g._line_disp.zValue() > g._sc_fall_disp.zValue()

    def test_marker_tints_are_darker_than_line(self):
        from ui.brightness_graph import _GREEN, _GREEN_MARKER, _AMBER, _AMBER_MARKER
        assert sum(_GREEN_MARKER) < sum(_GREEN)
        assert sum(_AMBER_MARKER) < sum(_AMBER)


def load_graph_with_pairs(qtbot):
    """Two matched pairs (rising orig@5/disp@7, falling orig@10/disp@12) and
    two unmatched orig transitions (rising@15, falling@20) -- disp never
    mirrors the second cycle. Shown+resized so ViewBox pixel geometry is
    meaningful for hover hit-testing."""
    g = make_graph(qtbot)
    g.resize(400, g.height())
    g.show()
    qtbot.waitExposed(g)
    orig = np.array(
        [20.0] * 5 + [220.0] * 5 + [20.0] * 5 + [220.0] * 5 + [20.0] * 5,
        dtype=np.float64,
    )
    disp = np.array(
        [20.0] * 7 + [220.0] * 5 + [20.0] * 13,
        dtype=np.float64,
    )
    set_data(g, orig, disp, in_point=0)
    return g


def _marker_widget_pos(g, frame, side):
    from PyQt6.QtCore import QPointF
    data = g._orig_data if side == "orig" else g._disp_data
    y = float(data[frame - g._in_point])
    return g.mapFromScene(g._vb.mapViewToScene(QPointF(frame, y)))


class TestMarkerHighlight:
    def test_pairs_and_unmatched_detected_as_expected(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        assert set(g._frame_to_pair.keys()) == {5, 7, 10, 12}
        assert g._frame_to_pair[5].disp_first_frame() == 7
        assert g._frame_to_pair[10].disp_first_frame() == 12
        assert g._unmatched_frames == [15, 20]

    def test_resolve_highlight_pair_hover_wins_over_playhead(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g._current_frame = 10          # matched falling pair
        g._hover_matched_frame = 5     # different matched rising pair
        assert g._resolve_highlight_pair().orig_first_frame() == 5

    def test_resolve_highlight_pair_falls_back_to_playhead(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g._current_frame = 10
        g._hover_matched_frame = None
        assert g._resolve_highlight_pair().orig_first_frame() == 10

    def test_resolve_highlight_pair_none_when_neither_matched(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g._current_frame = 15  # unmatched
        g._hover_matched_frame = None
        assert g._resolve_highlight_pair() is None

    def test_update_marker_highlight_sets_both_items(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g._current_frame = 5
        g._update_marker_highlight()
        xs, ys = g._sc_highlight.getData()
        assert sorted(xs) == [5, 7]
        cxs, cys = g._connector_highlight.getData()
        assert sorted(cxs) == [5, 7]
        assert cys[0] == cys[1] == g._connector_y_level

    def test_update_marker_highlight_clears_when_no_pair(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g._current_frame = 5
        g._update_marker_highlight()
        g._current_frame = 15  # unmatched
        g._update_marker_highlight()
        xs, _ = g._sc_highlight.getData()
        assert len(xs) == 0
        cxs, _ = g._connector_highlight.getData()
        assert cxs is None

    def test_set_frame_on_matched_frame_highlights_it(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g.set_frame(5)
        xs, _ = g._sc_highlight.getData()
        assert sorted(xs) == [5, 7]

    def test_set_frame_on_unmatched_frame_clears_highlight(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g.set_frame(5)
        g.set_frame(15)
        xs, _ = g._sc_highlight.getData()
        assert len(xs) == 0

    def test_hover_hit_test_finds_matched_marker(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        pos = _marker_widget_pos(g, 5, "orig")
        assert g._hover_hit_test(pos) == 5

    def test_hover_hit_test_is_x_only(self, qtbot):
        """Regression: the real cursor is hidden while the hover line shows
        (see _update_cursor_and_line), so the user can't see or aim by
        vertical position -- hit-testing must not require it."""
        g = load_graph_with_pairs(qtbot)
        marker_pos = _marker_widget_pos(g, 5, "orig")
        far_y_pos = QPoint(marker_pos.x(), marker_pos.y() + 1000)
        assert g._hover_hit_test(far_y_pos) == 5

    def test_hover_hit_test_ignores_unmatched_marker(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        pos = _marker_widget_pos(g, 15, "orig")  # unmatched -- not in _frame_to_pair
        assert g._hover_hit_test(pos) is None

    def test_hover_hit_test_none_far_from_anything(self, qtbot):
        from PyQt6.QtCore import QPointF
        g = load_graph_with_pairs(qtbot)
        assert g._hover_hit_test(QPointF(-1000, -1000)) is None

    def test_update_hover_sets_hover_state_and_highlight(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        pos = _marker_widget_pos(g, 5, "orig")
        g._update_hover(pos)
        assert g._hover_matched_frame == 5
        xs, _ = g._sc_highlight.getData()
        assert sorted(xs) == [5, 7]

    def test_leave_event_clears_hover(self, qtbot):
        from PyQt6.QtCore import QEvent
        g = load_graph_with_pairs(qtbot)
        g._hover_matched_frame = 5
        g._update_marker_highlight()
        g.leaveEvent(QEvent(QEvent.Type.Leave))
        assert g._hover_matched_frame is None
        xs, _ = g._sc_highlight.getData()
        assert len(xs) == 0

    def test_polarity_change_clears_stale_highlight(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g.set_frame(5)  # highlights the rising pair
        xs, _ = g._sc_highlight.getData()
        assert len(xs) == 2
        g.set_polarity("falling")  # rising pair no longer active
        xs, _ = g._sc_highlight.getData()
        assert len(xs) == 0

    def test_clear_data_resets_highlight_state(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g.set_frame(5)
        g.clear_data()
        assert g._frame_to_pair == {}
        assert g._current_frame is None
        assert g._hover_matched_frame is None
        xs, _ = g._sc_highlight.getData()
        assert len(xs) == 0


class TestUnmatchedNavigation:
    def test_apply_polarity_populates_unmatched_frames_from_real_detection(self, qtbot):
        """orig has a second rising/falling cycle that disp never mirrors, so
        that cycle's orig transitions are unmatched; the first cycle, which
        disp does mirror, is matched and must not appear."""
        orig = np.array(
            [20.0] * 5 + [220.0] * 5 + [20.0] * 5 + [220.0] * 5 + [20.0] * 5,
            dtype=np.float64,
        )  # rising@5, falling@10, rising@15, falling@20
        disp = np.array(
            [20.0] * 7 + [220.0] * 5 + [20.0] * 13,
            dtype=np.float64,
        )  # rising@7, falling@12, then flat -- never mirrors the 2nd cycle
        g = make_graph(qtbot)
        set_data(g, orig, disp, in_point=0)
        assert g._unmatched_frames == [15, 20]
        # The flash with a reading (frame 5) is a transition but not "unmatched".
        assert 5 not in g._unmatched_frames
        assert g._transition_frames == [5, 7, 10, 12, 15, 20]

    def test_next_unmatched_skips_matched_and_returns_none_past_last(self, qtbot):
        g = make_graph(qtbot)
        g._unmatched_frames = [15, 20]
        assert g.next_unmatched(0) == 15
        assert g.next_unmatched(15) == 20
        assert g.next_unmatched(20) is None

    def test_prev_unmatched_returns_none_before_first(self, qtbot):
        g = make_graph(qtbot)
        g._unmatched_frames = [15, 20]
        assert g.prev_unmatched(25) == 20
        assert g.prev_unmatched(20) == 15
        assert g.prev_unmatched(15) is None

    def test_cleared_by_clear_data(self, qtbot):
        g = make_graph(qtbot)
        g._unmatched_frames = [15, 20]
        g.clear_data()
        assert g._unmatched_frames == []


class TestOrigPeriod:
    def test_none_with_fewer_than_two_transitions(self, qtbot):
        g = make_graph(qtbot)
        orig = np.array([20.0, 20.0, 220.0, 220.0], dtype=np.float64)
        disp = np.array([20.0, 20.0, 20.0, 220.0], dtype=np.float64)
        set_data(g, orig, disp, in_point=0)
        assert g.get_orig_period_frames("both") is None

    def test_mean_period_across_multiple_rising_transitions(self, qtbot):
        g = make_graph(qtbot)
        # Two full cycles: rising edges land 10 frames apart (frames 5, 15).
        orig = np.array([20.0] * 5 + [220.0] * 5 + [20.0] * 5 + [220.0] * 5, dtype=np.float64)
        disp = orig.copy()
        set_data(g, orig, disp, in_point=0)
        assert g.get_orig_period_frames("both") == 10.0

    def test_falling_only_when_polarity_falling(self, qtbot):
        g = make_graph(qtbot)
        # Irregular timing so rising-period != falling-period, proving the
        # "falling" branch reads the fall list rather than falling back to
        # the (different-valued) rise list.
        # Rising transitions at frames 5, 15, 30 (mean gap 12.5).
        # Falling transitions at frames 10, 20 (mean gap 10.0).
        orig = np.array(
            [20.0] * 5 + [220.0] * 5 + [20.0] * 5 + [220.0] * 5 + [20.0] * 10 + [220.0] * 5,
            dtype=np.float64,
        )
        disp = orig.copy()
        set_data(g, orig, disp, in_point=0)
        assert g.get_orig_period_frames("both") == 12.5
        assert g.get_orig_period_frames("falling") == 10.0


class TestBrightnessGraphPlayhead:
    def test_playhead_symbol_points_up_and_matches_timeline_size(self):
        """Locks in bug #1 (was pointing down) and #2 (was 16x16, timeline
        is 10x7) directly against the symbol geometry, independent of any
        widget/ViewBox state."""
        from ui.brightness_graph import (
            _PLAYHEAD_SYMBOL, _PLAYHEAD_SYMBOL_SIZE,
            _PLAYHEAD_TRI_BASE_PX, _PLAYHEAD_TRI_H_PX,
        )
        rect = _PLAYHEAD_SYMBOL.boundingRect()
        # Apex (min local y) is above the base (max local y) -- points up.
        assert rect.top() < 0.0 <= rect.bottom()
        # Rendered pixel footprint matches TimelineWidget's playhead triangle.
        assert round(rect.width() * _PLAYHEAD_SYMBOL_SIZE) == _PLAYHEAD_TRI_BASE_PX
        assert round(rect.height() * _PLAYHEAD_SYMBOL_SIZE) == _PLAYHEAD_TRI_H_PX

    def test_hidden_before_data_loaded(self, qtbot):
        g = make_graph(qtbot)
        assert not g._playhead_marker.isVisible()
        assert not g._playhead_stalk.isVisible()

    def test_visible_and_positioned_after_set_data(self, qtbot):
        g = make_graph(qtbot)
        # A real ViewBox pixel geometry is required for the playhead's
        # pixel->data-unit math (ViewBox.viewPixelSize()) to be meaningful --
        # an unshown widget reports a stale/default ViewBox rect.
        g.resize(400, g.height())
        g.show()
        qtbot.waitExposed(g)

        orig = np.array([20.0, 20.0, 220.0, 220.0], dtype=np.float64)
        disp = np.array([20.0, 20.0, 20.0, 220.0], dtype=np.float64)
        set_data(g, orig, disp, in_point=100)

        assert g._playhead_marker.isVisible()
        assert g._playhead_stalk.isVisible()

        g.set_frame(102)
        marker_x, marker_y = g._playhead_marker.getData()
        stalk_x, stalk_y = g._playhead_stalk.getData()
        assert list(marker_x) == [102]
        assert list(stalk_x) == [102, 102]

        # Marker's plotted point is still the triangle's BASE.
        assert marker_y[0] == g._playhead_y0

        # Stalk now starts at the triangle's APEX, strictly above the base --
        # it must not pass back down through the triangle body (bug #3).
        assert stalk_y[0] == g._playhead_apex_y
        assert g._playhead_y1 > stalk_y[0] > g._playhead_y0
        assert stalk_y[1] == g._playhead_y1

        # The triangle's base sits inside the ViewBox's rendered range, with
        # a strict safety margin above the lower edge -- not clipped (bug #4).
        view_ymin, view_ymax = g.getPlotItem().getViewBox().viewRange()[1]
        assert view_ymin < g._playhead_y0 < view_ymax

    def test_hidden_again_after_clear_data(self, qtbot):
        g = make_graph(qtbot)
        orig = np.array([20.0, 220.0], dtype=np.float64)
        disp = np.array([20.0, 220.0], dtype=np.float64)
        set_data(g, orig, disp, in_point=0)
        g.clear_data()
        assert not g._playhead_marker.isVisible()
        assert not g._playhead_stalk.isVisible()


class TestBrightnessGraphDomain:
    def test_domain_set_from_set_data(self, qtbot):
        g = load_graph(qtbot, n=200, in_point=1000)
        assert (g._range_lo, g._range_hi) == (1000.0, 1199.0)
        assert (g._visible_start, g._visible_end) == (1000.0, 1199.0)

    def test_domain_changed_emitted_on_set_data(self, qtbot):
        g = make_graph(qtbot)
        seen = []
        g.domain_changed.connect(lambda lo, hi: seen.append((lo, hi)))
        orig = np.array([20.0, 220.0] * 5, dtype=np.float64)
        set_data(g, orig, orig.copy(), in_point=50)
        assert seen == [(50.0, 59.0)]

    def test_domain_changed_emitted_on_clear_data(self, qtbot):
        g = load_graph(qtbot)
        seen = []
        g.domain_changed.connect(lambda lo, hi: seen.append((lo, hi)))
        g.clear_data()
        assert seen == [(0.0, -1.0)]


class TestBrightnessGraphSetVisibleRange:
    def test_clamps_to_domain(self, qtbot):
        g = load_graph(qtbot, n=200, in_point=1000)
        g.set_visible_range(0, 5000)
        assert (g._visible_start, g._visible_end) == (1000.0, 1199.0)

    def test_idempotent_no_signal_on_repeat(self, qtbot):
        g = load_graph(qtbot, n=200, in_point=1000)
        seen = []
        g.visible_range_changed.connect(lambda s, e: seen.append((s, e)))
        g.set_visible_range(1050, 1150)
        g.set_visible_range(1050, 1150)
        assert seen == [(1050.0, 1150.0)]

    def test_noop_before_data_loaded(self, qtbot):
        g = make_graph(qtbot)
        seen = []
        g.visible_range_changed.connect(lambda s, e: seen.append((s, e)))
        g.set_visible_range(0, 100)
        assert seen == []


class TestBrightnessGraphRecenter:
    def test_set_frame_recenters_preserving_width(self, qtbot):
        g = load_graph(qtbot, n=200, in_point=1000)
        g.set_visible_range(1050, 1150)  # width 100, zoomed in
        g.set_frame(1180)  # off-center: would-be window [1130, 1230] overhangs the domain
        assert g._visible_end - g._visible_start == 100
        assert (g._visible_start, g._visible_end) == (1099.0, 1199.0)

    def test_recenter_pins_to_domain_edge_without_dead_space(self, qtbot):
        """No dead space at the data boundary: the window's width is
        preserved and its edge pins to the last analyzed frame instead of
        overhanging past it."""
        g = load_graph(qtbot, n=200, in_point=1000)
        g.set_visible_range(1000, 1050)  # width 50
        g.set_frame(1199)  # last frame in the domain
        assert g._visible_end == 1199.0
        assert g._visible_end - g._visible_start == 50

    def test_set_frame_before_data_does_not_touch_range(self, qtbot):
        g = make_graph(qtbot)
        g.set_frame(5)
        assert (g._visible_start, g._visible_end) == (0.0, 0.0)


class TestBrightnessGraphWheelZoom:
    def test_apply_zoom_in_keeps_anchor_fraction_fixed(self, qtbot):
        g = load_graph(qtbot, n=200, in_point=1000)  # domain width 199
        frac_before = (1100 - g._visible_start) / (g._visible_end - g._visible_start)
        g._apply_zoom(0.5, anchor=1100)
        frac_after = (1100 - g._visible_start) / (g._visible_end - g._visible_start)
        assert frac_after == pytest.approx(frac_before, abs=1e-6)
        assert (g._visible_end - g._visible_start) == pytest.approx(99.5, abs=0.01)

    def test_apply_zoom_emits_visible_range_changed(self, qtbot):
        g = load_graph(qtbot, n=200, in_point=1000)
        seen = []
        g.visible_range_changed.connect(lambda s, e: seen.append((s, e)))
        g._apply_zoom(0.5, anchor=1100)
        assert len(seen) == 1

    def test_apply_zoom_floors_at_min_zoom_width(self, qtbot):
        g = load_graph(qtbot, n=200, in_point=1000)
        g._apply_zoom(0.0001, anchor=1100)
        assert g._visible_end - g._visible_start == MIN_ZOOM_FRAMES

    def test_apply_zoom_noop_before_data_loaded(self, qtbot):
        g = make_graph(qtbot)
        g._apply_zoom(0.5, anchor=0)  # must not raise despite no domain
        assert (g._visible_start, g._visible_end) == (0.0, 0.0)

    @staticmethod
    def _wheel(g, dx, dy):
        pos = QPointF(g.width() / 2, g.height() / 2)
        return QWheelEvent(
            pos, QPointF(g.mapToGlobal(pos.toPoint())), QPoint(0, 0), QPoint(dx, dy),
            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase, False,
        )

    def test_vertical_wheel_zooms_in_and_out(self, qtbot):
        g = load_graph(qtbot, n=200, in_point=1000)
        full = g._visible_end - g._visible_start
        g.wheelEvent(self._wheel(g, 0, 120))
        zoomed = g._visible_end - g._visible_start
        assert zoomed < full
        g.wheelEvent(self._wheel(g, 0, -120))
        assert g._visible_end - g._visible_start > zoomed

    def test_sideways_wheel_does_not_zoom(self, qtbot):
        """Regression: a wheel event with no vertical delta (horizontal wheel,
        sideways trackpad scroll) fell into the zoom-out branch."""
        g = load_graph(qtbot, n=200, in_point=1000)
        g._apply_zoom(0.5, anchor=1100)
        before = (g._visible_start, g._visible_end)
        seen = []
        g.visible_range_changed.connect(lambda s, e: seen.append((s, e)))
        event = self._wheel(g, 120, 0)
        g.wheelEvent(event)
        assert (g._visible_start, g._visible_end) == before
        assert seen == []
        assert not event.isAccepted()


class TestBrightnessGraphClickDragPan:
    def test_pans_without_changing_width(self, qtbot):
        g = load_graph(qtbot, n=200, in_point=1000)
        g.set_visible_range(1050, 1150)
        g._pan_drag_start_range = (1050.0, 1150.0)
        g._apply_pan_drag(-40)  # drag left -> reveals later frames
        assert g._visible_end - g._visible_start == pytest.approx(100.0, abs=0.5)
        assert g._visible_start > 1050.0

    def test_clamps_at_domain_edge_without_changing_width(self, qtbot):
        g = load_graph(qtbot, n=200, in_point=1000)
        g.set_visible_range(1000, 1100)  # already pinned at the domain's left edge
        g._pan_drag_start_range = (1000.0, 1100.0)
        g._apply_pan_drag(500)  # drag hard right, past the left edge
        assert g._visible_start == 1000.0
        assert g._visible_end - g._visible_start == 100.0

    def test_emits_visible_range_changed(self, qtbot):
        g = load_graph(qtbot, n=200, in_point=1000)
        g.set_visible_range(1050, 1150)
        g._pan_drag_start_range = (1050.0, 1150.0)
        seen = []
        g.visible_range_changed.connect(lambda s, e: seen.append((s, e)))
        g._apply_pan_drag(-30)
        assert len(seen) == 1


class TestExcludedPairStyling:
    def test_set_excluded_pairs_mutes_marker_color(self, qtbot):
        from ui.brightness_graph import _MUTED_MARKER

        g = load_graph_with_pairs(qtbot)
        g.set_excluded_pairs({0}, set())  # exclude the single rising pair (orig=5, disp=7)

        assert g._sc_rise_orig.data["brush"][0].color().getRgb()[:3] == _MUTED_MARKER
        assert g._sc_rise_disp.data["brush"][0].color().getRgb()[:3] == _MUTED_MARKER
        # Falling pair wasn't excluded -- its markers keep the construction
        # default (no per-point brush override).
        assert g._sc_fall_orig.data["brush"][0] is None
        assert g._sc_fall_disp.data["brush"][0] is None

    def test_set_excluded_pairs_excluded_connector_uses_muted_pen(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g.set_excluded_pairs({0}, set())

        exc_x, _ = g._connector_excluded.getData()
        normal_x, _ = g._pair_connectors.getData()
        assert 5.0 in exc_x and 7.0 in exc_x
        assert 5.0 not in normal_x and 7.0 not in normal_x
        assert 10.0 in normal_x and 12.0 in normal_x  # falling pair stays on the normal connector

    def test_set_excluded_pairs_does_not_emit_pairs_updated(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        calls = []
        g.pairs_updated.connect(lambda: calls.append(1))
        g.set_excluded_pairs({0}, set())
        assert calls == []

    def test_a_rebuild_resets_marker_styling(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g.set_excluded_pairs({0}, set())
        assert g._sc_rise_orig.data["brush"][0] is not None

        g.set_manual_edits([])  # rebuilds the measurements, nothing changed
        assert g._sc_rise_orig.data["brush"][0] is None
        exc_x, _ = g._connector_excluded.getData()
        assert not exc_x  # None or empty, depending on pyqtgraph's internal state


class TestPlayheadPairSignal:
    def test_set_frame_on_matched_frame_emits_the_pair(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        seen = []
        g.playhead_pair_changed.connect(lambda p: seen.append(p))
        g.set_frame(5)  # rising pair, orig side
        assert len(seen) == 1
        assert seen[0].orig_first_frame() == 5 and seen[0].disp_first_frame() == 7

    def test_set_frame_off_a_match_emits_none(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g.set_frame(5)
        seen = []
        g.playhead_pair_changed.connect(lambda p: seen.append(p))
        g.set_frame(15)  # unmatched
        assert seen == [None]

    def test_set_frame_does_not_re_emit_for_the_same_pair(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g.set_frame(5)
        seen = []
        g.playhead_pair_changed.connect(lambda p: seen.append(p))
        g.set_frame(7)  # disp side of the same rising pair
        assert seen == []

    def test_hover_alone_does_not_emit_playhead_pair_changed(self, qtbot):
        """Regression: the table highlight is playhead-only by design --
        hovering a matched marker must not touch it, even though the
        existing graph ring highlight (_resolve_highlight_pair) does react
        to hover."""
        g = load_graph_with_pairs(qtbot)
        seen = []
        g.playhead_pair_changed.connect(lambda p: seen.append(p))
        g._hover_matched_frame = 5
        g._update_marker_highlight()
        assert seen == []

    def test_a_rebuild_reemits_when_current_frame_match_changes(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g.set_frame(5)
        seen = []
        g.playhead_pair_changed.connect(lambda p: seen.append(p))
        g.set_manual_edits([ManualEdit("original", "rising", 5, deleted=True)])
        assert seen == [None]

    def test_clear_data_emits_none_if_something_was_highlighted(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g.set_frame(5)
        seen = []
        g.playhead_pair_changed.connect(lambda p: seen.append(p))
        g.clear_data()
        assert seen == [None]


class TestHitTestAnyMarker:
    def test_finds_matched_marker(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        pos = _marker_widget_pos(g, 5, "orig")
        assert g._hit_test_any_marker(pos) == 5

    def test_finds_unmatched_marker(self, qtbot):
        """Regression: _hover_hit_test (matched-only) would return None here
        -- _hit_test_any_marker must find unmatched markers too."""
        g = load_graph_with_pairs(qtbot)
        pos = _marker_widget_pos(g, 15, "orig")
        assert g._hover_hit_test(pos) is None
        assert g._hit_test_any_marker(pos) == 15

    def test_matched_marker_is_x_only(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        marker_pos = _marker_widget_pos(g, 5, "orig")
        far_y_pos = QPoint(marker_pos.x(), marker_pos.y() + 1000)
        assert g._hit_test_any_marker(far_y_pos) == 5

    def test_unmatched_marker_is_x_only(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        marker_pos = _marker_widget_pos(g, 15, "orig")
        far_y_pos = QPoint(marker_pos.x(), marker_pos.y() + 1000)
        assert g._hit_test_any_marker(far_y_pos) == 15

    def test_respects_live_polarity(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g.set_polarity("falling")  # hides the rising marker @5
        pos = _marker_widget_pos(g, 5, "orig")
        assert g._hit_test_any_marker(pos) is None

    def test_none_far_from_anything(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        assert g._hit_test_any_marker(QPoint(-1000, -1000)) is None


def _mouse_event(event_type, pos, button=Qt.MouseButton.LeftButton, buttons=None):
    """Directly-constructed QMouseEvent for calling BrightnessGraphWidget's
    mousePressEvent/mouseMoveEvent/mouseReleaseEvent overrides as plain
    method calls -- QGraphicsView routes real/qtbot-synthesized mouse events
    through its viewport child widget, not the view itself, so simulating
    via qtbot.mousePress/mouseMove/mouseRelease(g, ...) never reaches these
    overrides. Every other event-adjacent test in this file (e.g.
    test_leave_event_clears_hover) already calls the handler directly for
    the same reason."""
    if buttons is None:
        buttons = button if event_type == QEvent.Type.MouseButtonPress else Qt.MouseButton.NoButton
    return QMouseEvent(event_type, QPointF(pos), button, buttons, Qt.KeyboardModifier.NoModifier)


def _press(g, pos):
    g.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, pos))


def _move(g, pos):
    g.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, pos, buttons=Qt.MouseButton.NoButton))


def _release(g, pos):
    g.mouseReleaseEvent(_mouse_event(QEvent.Type.MouseButtonRelease, pos))


class TestClickToSeek:
    def test_plain_click_emits_the_raw_clicked_frame(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        pos = _marker_widget_pos(g, 3, "orig")  # no marker near frame 3
        seen = []
        g.frame_clicked.connect(lambda f: seen.append(f))
        _press(g, pos)
        _release(g, pos)
        assert seen == [3]

    def test_click_snaps_to_hovered_marker_over_raw_click_position(self, qtbot):
        """The click lands at frame 3's pixel, but a marker was hovered
        (captured at press time) -- the snap must win over the raw position."""
        g = load_graph_with_pairs(qtbot)
        pos = _marker_widget_pos(g, 3, "orig")
        g._hover_any_marker_frame = 15  # simulate having hovered marker 15 just before pressing
        seen = []
        g.frame_clicked.connect(lambda f: seen.append(f))
        _press(g, pos)
        _release(g, pos)
        assert seen == [15]

    def test_hovering_then_clicking_a_marker_snaps_to_it(self, qtbot):
        """End-to-end (real hover, not injected state): move onto a matched
        marker, then click without moving further."""
        g = load_graph_with_pairs(qtbot)
        pos = _marker_widget_pos(g, 5, "orig")
        seen = []
        g.frame_clicked.connect(lambda f: seen.append(f))
        _move(g, pos)
        _press(g, pos)
        _release(g, pos)
        assert seen == [5]

    def test_drag_beyond_threshold_pans_and_does_not_emit(self, qtbot):
        g = load_graph(qtbot, n=200, in_point=1000)
        g.set_visible_range(1050, 1150)
        before = (g._visible_start, g._visible_end)
        seen = []
        g.frame_clicked.connect(lambda f: seen.append(f))
        start = QPoint(50, 50)
        end = QPoint(80, 50)  # 30px net displacement, above the 4px threshold
        _press(g, start)
        _move(g, end)
        _release(g, end)
        assert seen == []
        assert (g._visible_start, g._visible_end) != before

    def test_movement_below_threshold_still_counts_as_a_click(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        pos = _marker_widget_pos(g, 3, "orig")
        nearby = QPoint(pos.x() + 2, pos.y())  # 2px, below the 4px threshold
        seen = []
        g.frame_clicked.connect(lambda f: seen.append(f))
        _press(g, pos)
        _move(g, nearby)
        _release(g, nearby)
        assert len(seen) == 1

    def test_no_click_without_data_loaded(self, qtbot):
        g = make_graph(qtbot)
        seen = []
        g.frame_clicked.connect(lambda f: seen.append(f))
        pos = QPoint(50, 50)
        _press(g, pos)
        _release(g, pos)
        assert seen == []

    def test_cursor_is_pointing_hand_over_any_marker(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        pos = _marker_widget_pos(g, 15, "orig")  # unmatched marker
        _move(g, pos)
        assert g.cursor().shape() == Qt.CursorShape.PointingHandCursor
    # Cursor/line behavior away from markers is covered by TestHoverCursorAndLine.


class TestHoverCursorAndLine:
    def test_hovering_empty_area_shows_line_and_blank_cursor(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        pos = _marker_widget_pos(g, 3, "orig")  # no marker near frame 3
        _move(g, pos)
        assert g._hover_line.isVisible()
        assert g._hover_line.value() == 3
        assert g.cursor().shape() == Qt.CursorShape.BlankCursor

    def test_hovering_matched_marker_shows_line_snapped_to_it(self, qtbot):
        """The line stays visible and snaps to the marker's frame (not the
        raw mouse position) -- this is what disambiguates two markers whose
        X-only hover radii overlap."""
        g = load_graph_with_pairs(qtbot)
        pos = _marker_widget_pos(g, 5, "orig")  # matched rising pair
        _move(g, pos)
        assert g._hover_line.isVisible()
        assert g._hover_line.value() == 5
        assert g.cursor().shape() == Qt.CursorShape.PointingHandCursor

    def test_hovering_unmatched_marker_shows_line_snapped_to_it(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        pos = _marker_widget_pos(g, 15, "orig")  # unmatched
        _move(g, pos)
        assert g._hover_line.isVisible()
        assert g._hover_line.value() == 15
        assert g.cursor().shape() == Qt.CursorShape.PointingHandCursor

    def test_press_hides_line_and_shows_closed_hand_immediately(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        pos = _marker_widget_pos(g, 3, "orig")
        _move(g, pos)  # establish the line first
        assert g._hover_line.isVisible()
        _press(g, pos)
        assert not g._hover_line.isVisible()
        assert g.cursor().shape() == Qt.CursorShape.ClosedHandCursor

    def test_release_as_click_restores_line_for_release_position(self, qtbot):
        """Regression: hover state must resync to the release position, not
        stay frozen at whatever was hovered before the drag started (moves
        are skipped while _pan_drag_active, so nothing updates it mid-drag)."""
        g = load_graph_with_pairs(qtbot)
        press_pos = _marker_widget_pos(g, 5, "orig")  # a matched marker
        _move(g, press_pos)
        _press(g, press_pos)
        release_pos = _marker_widget_pos(g, 3, "orig")  # empty area, no marker
        _release(g, release_pos)
        assert g._hover_line.isVisible()
        assert g._hover_line.value() == 3
        assert g.cursor().shape() == Qt.CursorShape.BlankCursor

    def test_release_as_click_shows_pointing_hand_if_released_on_a_marker(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        pos = _marker_widget_pos(g, 15, "orig")  # unmatched marker, press == release
        _move(g, pos)
        _press(g, pos)
        _release(g, pos)
        assert g._hover_line.isVisible()
        assert g._hover_line.value() == 15
        assert g.cursor().shape() == Qt.CursorShape.PointingHandCursor

    def test_leave_event_hides_line_and_unsets_cursor(self, qtbot):
        from PyQt6.QtCore import QEvent as _QEvent
        g = load_graph_with_pairs(qtbot)
        pos = _marker_widget_pos(g, 3, "orig")
        _move(g, pos)
        assert g._hover_line.isVisible()
        g.leaveEvent(_QEvent(_QEvent.Type.Leave))
        assert not g._hover_line.isVisible()
        assert g.cursor().shape() != Qt.CursorShape.BlankCursor

    def test_no_data_loaded_no_line_no_crash(self, qtbot):
        g = make_graph(qtbot)
        pos = QPoint(50, 50)
        _move(g, pos)  # must not raise
        assert not g._hover_line.isVisible()


def load_graph_with_steps(qtbot):
    """One flash of each polarity, the display four frames behind the source.

    orig: dark 0-4, bright 5-14, dark 15-29 -> rising 5, falling 15
    disp: the same shape delayed by 4 frames -> rising 9, falling 19
    """
    g = make_graph(qtbot)
    g.resize(400, g.height())
    g.show()
    qtbot.waitExposed(g)

    def shape(delay):
        d = np.full(30, 20.0)
        d[5 + delay : 15 + delay] = 220.0
        return d

    set_data(g, shape(0), shape(4), in_point=0)
    return g


class TestNavigationStops:
    def test_one_stop_per_marker(self, qtbot):
        g = load_graph_with_steps(qtbot)
        # (rise, fall) x (orig, disp): orig 5, 15; disp 9, 19.
        assert g._transition_frames == [5, 9, 15, 19]

    def test_next_transition_walks_both_signals(self, qtbot):
        g = load_graph_with_steps(qtbot)
        assert g.next_transition(4) == 5
        assert g.next_transition(5) == 9

    def test_prev_transition(self, qtbot):
        g = load_graph_with_steps(qtbot)
        assert g.prev_transition(15) == 9


class TestFrameToPair:
    def test_both_marker_frames_of_a_pair_resolve_to_it(self, qtbot):
        g = load_graph_with_steps(qtbot)
        rise = g._rise_pairs[0]
        for frame in (5, 9):
            assert g._frame_to_pair[frame] is rise

    def test_orig_marker_frames_says_which_signal(self, qtbot):
        g = load_graph_with_steps(qtbot)
        assert 5 in g._orig_marker_frames
        assert 9 not in g._orig_marker_frames


class TestClickSnapping:
    def test_snaps_to_a_marker(self, qtbot):
        g = load_graph_with_steps(qtbot)
        assert g._hit_test_any_marker(_marker_widget_pos(g, 5, "orig")) == 5


class TestExcludedCoversBothMarkers:
    def test_muting_covers_both_markers_of_an_excluded_pair(self, qtbot):
        from ui.brightness_graph import _MUTED_MARKER

        g = load_graph_with_steps(qtbot)
        g.set_excluded_pairs({0}, set())
        for item in (g._sc_rise_orig, g._sc_rise_disp):
            brushes = item.data["brush"]
            assert len(brushes) == 1
            assert brushes[0].color().getRgb()[:3] == _MUTED_MARKER

    def test_falling_markers_unaffected_by_a_rising_exclusion(self, qtbot):
        """Regression: unioning the two excluded sets would let a rising
        exclusion mute a falling marker that shares a frame."""
        g = load_graph_with_steps(qtbot)
        g.set_excluded_pairs({0}, set())
        assert g._sc_fall_orig.data["brush"][0] is None


def _detect_calls(monkeypatch):
    """Count the detector runs the graph makes from here on."""
    import ui.brightness_graph as module

    calls = []
    real = module.detect

    def counting(original, display):
        calls.append(1)
        return real(original, display)

    monkeypatch.setattr(module, "detect", counting)
    return calls


class TestDetectionRunsOnce:
    def test_set_data_detects_once(self, qtbot, monkeypatch):
        calls = _detect_calls(monkeypatch)
        load_graph_with_steps(qtbot)
        assert len(calls) == 1

    def test_an_edit_does_not_detect_again(self, qtbot, monkeypatch):
        g = load_graph_with_steps(qtbot)
        calls = _detect_calls(monkeypatch)
        g.set_manual_edits([ManualEdit("display", "rising", 9, first_frame=8, full_frame=8)])
        g.set_manual_edits([ManualEdit("original", "falling", 15, deleted=True)])
        g.set_manual_edits([])
        g.set_polarity("rising")
        assert calls == []

    def test_set_data_takes_only_roi_series(self, qtbot):
        g = make_graph(qtbot)
        trace = np.full(30, 20.0)
        with pytest.raises(TypeError):
            g.set_data(trace, trace, 0)

    def test_the_analysis_is_what_the_detector_found(self, qtbot):
        from core.detect_v1 import VERSION

        g = load_graph_with_steps(qtbot)
        analysis = g.analysis()
        assert analysis.detector == VERSION
        assert [m.key for m in analysis.measurements] == [(5, 9), (15, 19)]


class TestNoReading:
    """A flash the detector could not read: no Display marker, no connector,
    a red Original marker, and a place in the pair list all the same."""

    def test_it_is_in_the_pair_list_without_a_display_frame(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        pairs = g.get_pairs()
        assert [p.orig_first_frame() for p in pairs] == [5, 10, 15, 20]
        assert [p.has_reading for p in pairs] == [True, True, False, False]
        assert g.get_reading_counts() == (2, 2)

    def test_counts_follow_the_direction_filter(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g.set_polarity("rising")
        assert g.get_reading_counts() == (1, 1)

    def test_its_original_marker_is_overlaid_in_red(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        assert list(g._sc_unmatched_rise.data["x"]) == [15.0]
        assert list(g._sc_unmatched_fall.data["x"]) == [20.0]

    def test_it_has_no_display_marker_and_no_connector(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        assert list(g._sc_rise_disp.data["x"]) == [7]
        xs, _ = g._pair_connectors.getData()
        assert [x for x in xs if not np.isnan(x)] == [5.0, 7.0, 10.0, 12.0]

    def test_its_original_marker_can_be_selected_and_moved(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        assert g.select_frame(15)
        target = g.selection()
        assert target == EditTarget("original", "rising", 15, "first")
        g.set_manual_edits([ManualEdit("original", "rising", 15, first_frame=16, full_frame=16)])
        assert g.point_for(target).frame == 16
        assert g._unmatched_frames == [16, 20]
        assert not g.get_pairs_for("rising")[1].has_reading

    def test_a_display_edit_cannot_give_it_a_reading(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g.set_manual_edits([ManualEdit("display", "rising", 17, first_frame=17, full_frame=17)])
        assert not g.get_pairs_for("rising")[1].has_reading


class TestManualEditingPipeline:
    """core.manual applied through core.analysis.build by the graph. The pure
    functions are covered in test_manual.py and test_analysis.py; these check
    the wiring."""

    def test_an_override_moves_the_marker_and_the_metric(self, qtbot):
        g = load_graph_with_steps(qtbot)
        pair = g.get_pairs_for("rising")[0]
        before = pair.first_delta_frames()
        g.set_manual_edits([
            ManualEdit("display", "rising", 9, first_frame=8, full_frame=8)
        ])
        assert list(g._sc_rise_disp.data["x"]) == [8]
        assert g.get_pairs_for("rising")[0].first_delta_frames() == before - 1

    def test_an_original_marker_moves_the_same_way(self, qtbot):
        g = load_graph_with_steps(qtbot)
        g.set_manual_edits([
            ManualEdit("original", "rising", 5, first_frame=6, full_frame=6)
        ])
        pair = g.get_pairs_for("rising")[0]
        assert (pair.orig_first_frame(), pair.disp_first_frame()) == (6, 9)
        assert pair.first_delta_frames() == 3

    def test_nudging_never_changes_which_flashes_there_are(self, qtbot):
        """A pair's key is the detector's frames, which an override never
        touches: this is what keeps the Exclude ticks through a nudge."""
        g = load_graph_with_steps(qtbot)
        before = [p.key for p in g.get_pairs()]
        g.set_manual_edits([
            ManualEdit("display", "rising", 9, first_frame=8, full_frame=8)
        ])
        assert [p.key for p in g.get_pairs()] == before

    def test_deleting_an_original_transition_removes_its_flash(self, qtbot):
        g = load_graph_with_steps(qtbot)
        before = len(g.get_pairs())
        g.set_manual_edits([ManualEdit("original", "rising", 5, deleted=True)])
        assert len(g.get_pairs()) == before - 1
        assert list(g._sc_rise_orig.data["x"]) == []
        assert list(g._sc_rise_disp.data["x"]) == []

    def test_a_deletion_on_a_display_marker_is_ignored(self, qtbot):
        g = load_graph_with_steps(qtbot)
        before = [(p.orig_first_frame(), p.disp_first_frame()) for p in g.get_pairs()]
        g.set_manual_edits([ManualEdit("display", "rising", 9, deleted=True)])
        assert [(p.orig_first_frame(), p.disp_first_frame()) for p in g.get_pairs()] == before
        assert list(g._sc_deleted.data["x"]) == []
        assert not g.is_deleted(EditTarget("display", "rising", 9, "first"))

    def test_no_edits_leaves_the_graph_byte_identical(self, qtbot):
        g = load_graph_with_steps(qtbot)
        before = list(g._sc_rise_disp.data["x"]), list(g._sc_rise_disp.data["y"])
        g.set_manual_edits([])
        assert (list(g._sc_rise_disp.data["x"]), list(g._sc_rise_disp.data["y"])) == before


class TestManualEditingRendering:
    def test_a_manual_marker_gets_the_manual_outline(self, qtbot):
        from ui.brightness_graph import _MANUAL_OUTLINE

        g = load_graph_with_steps(qtbot)
        g.set_manual_edits([
            ManualEdit("display", "rising", 9, first_frame=8, full_frame=8)
        ])
        pens = g._sc_rise_disp.data["pen"]
        assert any(p.color().getRgb()[:3] == _MANUAL_OUTLINE for p in pens)

    def test_a_deleted_transition_draws_a_cross_and_no_triangle(self, qtbot):
        g = load_graph_with_steps(qtbot)
        g.set_manual_edits([ManualEdit("original", "rising", 5, deleted=True)])
        assert list(g._sc_deleted.data["x"]) == [5.0]
        assert 5 not in list(g._sc_rise_orig.data["x"])

    def test_a_deleted_transition_is_skipped_by_navigation(self, qtbot):
        g = load_graph_with_steps(qtbot)
        assert 5 in g._transition_frames
        g.set_manual_edits([ManualEdit("original", "rising", 5, deleted=True)])
        assert 5 not in g._transition_frames
        assert 9 not in g._transition_frames   # its Display marker goes with it

    def test_a_dormant_deletion_draws_nothing(self, qtbot):
        """An edit whose anchor detection no longer finds must not claim a
        transition was removed that was never there this pass."""
        g = load_graph_with_steps(qtbot)
        g.set_manual_edits([ManualEdit("original", "rising", 999, deleted=True)])
        assert list(g._sc_deleted.data["x"]) == []


def _square(shift=0):
    """Source: dark 10, bright 10, three times over, moved `shift` frames
    later. Display three frames behind it. Rising at 10, 30, 50 (+ shift)."""
    orig = np.array(([20.0] * 10 + [220.0] * 10) * 3 + [20.0] * 10)
    return np.roll(orig, shift), np.roll(orig, shift + 3)


def _rising_pairs(g):
    return [(p.orig_first_frame(), p.disp_first_frame()) for p in g.get_pairs_for("rising")]


DELETED_FLASH = [ManualEdit("original", "rising", 30, deleted=True)]


class TestManualEditIdentity:
    """An edit stays on its own transition from one analysis to the next."""

    def _reviewed(self, qtbot):
        g = make_graph(qtbot)
        set_data(g, *_square(), 0)
        assert _rising_pairs(g) == [(10, 13), (30, 33), (50, 53)]
        g.set_manual_edits(DELETED_FLASH)
        assert _rising_pairs(g) == [(10, 13), (50, 53)]
        return g

    def test_reloading_the_same_data_keeps_the_edit(self, qtbot):
        g = self._reviewed(qtbot)
        set_data(g, *_square(), 0)
        assert g.get_manual_edits() == DELETED_FLASH
        assert _rising_pairs(g) == [(10, 13), (50, 53)]

    def test_no_rebound_signal_while_the_edit_stays_put(self, qtbot):
        g = self._reviewed(qtbot)
        seen = []
        g.manual_edits_rebound.connect(seen.append)
        g.set_manual_edits(DELETED_FLASH)
        set_data(g, *_square(), 0)
        assert seen == []

    def test_an_edit_follows_its_transition_to_a_new_analysis(self, qtbot):
        """The same flashes found three frames later: the edit moves with
        its own, and the controller is told the new list."""
        g = self._reviewed(qtbot)
        seen = []
        g.manual_edits_rebound.connect(seen.append)
        set_data(g, *_square(shift=3), 0)
        moved = [ManualEdit("original", "rising", 33, deleted=True)]
        assert g.get_manual_edits() == moved
        assert seen == [moved]
        assert _rising_pairs(g) == [(13, 16), (53, 56)]

    def test_an_edit_with_no_transition_near_it_stays_dormant(self, qtbot):
        g = self._reviewed(qtbot)
        flat = np.full(70, 20.0)
        set_data(g, flat, flat, 0)
        assert g.get_manual_edits() == DELETED_FLASH
        set_data(g, *_square(), 0)
        assert _rising_pairs(g) == [(10, 13), (50, 53)]

    def test_clear_data_forgets_the_previous_anchors(self, qtbot):
        """After clear_data nothing of the old clip's detection is left to
        match against, so the next data binds edits by proximity alone, as on
        a first load."""
        g = self._reviewed(qtbot)
        g.clear_data()
        assert g._detected_anchors == {}
        assert g.analysis().detected == {}
        assert g._flashes == []
        set_data(g, *_square(shift=3), 0)
        assert g.get_manual_edits() == [ManualEdit("original", "rising", 33, deleted=True)]


class TestSinglePassSetData:
    def test_set_data_runs_the_pipeline_once(self, qtbot):
        g = make_graph(qtbot)
        fired = []
        g.pairs_updated.connect(lambda: fired.append(1))
        set_data(g, *_square(), 0)
        assert len(fired) == 1


class TestManualEditingSelection:
    def test_select_frame_picks_the_marker_drawn_there(self, qtbot):
        g = load_graph_with_steps(qtbot)
        assert g.select_frame(9)
        assert g.selection() == EditTarget("display", "rising", 9, "first")

    def test_select_frame_returns_false_where_there_is_no_marker(self, qtbot):
        g = load_graph_with_steps(qtbot)
        assert not g.select_frame(2)
        assert g.selection() is None

    def test_selection_emits_once_per_change(self, qtbot):
        g = load_graph_with_steps(qtbot)
        seen = []
        g.selection_changed.connect(seen.append)
        g.select_frame(9)
        g.select_frame(9)          # same marker: no second emission
        g.clear_selection()
        assert seen == [EditTarget("display", "rising", 9, "first"), None]

    def test_the_selection_ring_follows_a_nudged_marker(self, qtbot):
        g = load_graph_with_steps(qtbot)
        g.select_frame(9)
        g.set_manual_edits([
            ManualEdit("display", "rising", 9, first_frame=7, full_frame=7)
        ])
        assert list(g._sc_selection.data["x"]) == [7.0]

    def test_a_selection_whose_transition_vanishes_is_dropped(self, qtbot):
        g = load_graph_with_steps(qtbot)
        g.select_frame(9)
        seen = []
        g.selection_changed.connect(seen.append)
        flat = np.full(30, 20.0)
        set_data(g, flat, flat, in_point=0)  # nothing is detected in this
        assert g.selection() is None
        assert seen == [None]

    def test_a_deleted_transition_stays_selectable(self, qtbot):
        """A deletion the user cannot select is one they cannot undo."""
        g = load_graph_with_steps(qtbot)
        g.set_manual_edits([ManualEdit("original", "rising", 5, deleted=True)])
        assert g.select_frame(5)
        assert g.is_deleted(g.selection())

    def test_clicking_a_deleted_cross_selects_it(self, qtbot):
        """Regression: the hover/click hit-test only knew the markers left
        after deletions, so a click on the × counted as bare graph and cleared
        the selection. Up/Down skip a deleted transition, so the click is the
        only way back to it."""
        g = load_graph_with_steps(qtbot)
        deleted = EditTarget("original", "rising", 5, "first")
        g.set_manual_edits([ManualEdit("original", "rising", 5, deleted=True)])
        g.select_frame(15)  # the selection has moved on to another transition
        pos = _marker_widget_pos(g, 5, "orig")
        seeks = []
        g.frame_clicked.connect(seeks.append)

        _move(g, pos)
        assert g._hover_any_marker_frame == 5
        assert g._hover_line.isVisible() and g._hover_line.value() == 5
        assert g.cursor().shape() == Qt.CursorShape.PointingHandCursor

        _press(g, pos)
        _release(g, pos)
        assert g.selection() == deleted
        assert g.is_deleted(g.selection())
        assert seeks == [5]

    def test_a_deleted_cross_in_a_hidden_polarity_is_not_a_click_target(self, qtbot):
        g = load_graph_with_steps(qtbot)
        g.set_manual_edits([ManualEdit("original", "rising", 5, deleted=True)])
        g.set_polarity("falling")
        pos = _marker_widget_pos(g, 5, "orig")
        assert g._hit_test_any_marker(pos) is None
        _move(g, pos)
        _press(g, pos)
        _release(g, pos)
        assert g.selection() is None

    def test_a_direction_change_hides_and_restores_a_deleted_cross(self, qtbot):
        """Regression: the × was only redrawn by a redetect, so switching
        Direction left the × of a now-hidden polarity on screen."""
        g = load_graph_with_steps(qtbot)
        g.set_manual_edits([ManualEdit("original", "rising", 5, deleted=True)])
        assert list(g._sc_deleted.data["x"]) == [5.0]
        g.set_polarity("falling")
        assert list(g._sc_deleted.data["x"]) == []
        g.set_polarity("rising")
        assert list(g._sc_deleted.data["x"]) == [5.0]
        g.set_polarity("both")
        assert list(g._sc_deleted.data["x"]) == [5.0]

    def test_a_deleted_cross_outside_the_analysed_range_is_inert(self, qtbot):
        """A deleted edit can carry a first_frame pinned before the in/out
        range changed. It has no sample to be drawn on, so it must not be
        indexed for selection or hit-tested either."""
        g = load_graph_with_steps(qtbot)
        g.set_manual_edits([
            ManualEdit("original", "rising", 5, first_frame=500, deleted=True)
        ])
        assert list(g._sc_deleted.data["x"]) == []
        assert 500 not in g._frame_to_markers
        assert not g.select_frame(500)
        for frame in (0, 5, 29):
            pos = _marker_widget_pos(g, frame, "orig")
            assert g._hit_test_any_marker(pos) != 500
            _move(g, pos)
            _press(g, pos)
            _release(g, pos)
        assert g.marker_frame(EditTarget("original", "rising", 5, "first")) == 500

    def test_transition_position_counts_the_navigation_stops(self, qtbot):
        g = load_graph_with_steps(qtbot)
        g.select_frame(5)  # the first transition in the clip
        assert g.transition_position(g.selection()) == (1, 4)

    def test_clear_data_drops_the_selection(self, qtbot):
        g = load_graph_with_steps(qtbot)
        g.select_frame(9)
        g.clear_data()
        assert g.selection() is None
        assert list(g._sc_selection.data["x"]) == []


class TestCoincidentMarkerOrder:
    """Markers that land on the same frame, or at the same pixel distance from
    the cursor, used to be ordered three different ways."""

    @staticmethod
    def _coincident(qtbot):
        # Every Display marker moved by hand onto its flash's Original frame,
        # so each transition of one signal shares its frame with the same
        # transition of the other. Starts bright, so the earliest transition
        # is a falling one.
        block = [220.0] * 6
        orig = np.array((block + [20.0] * 6) * 3 + block)
        g = make_graph(qtbot)
        set_data(g, orig, np.roll(orig, 2), in_point=0)
        g.set_manual_edits([
            ManualEdit("display", m.polarity, m.display.auto,
                       first_frame=m.original.frame, full_frame=m.original.frame)
            for m in g.get_pairs()
        ])
        return g

    def test_up_down_walks_coincident_transitions_in_click_order(self, qtbot):
        g = self._coincident(qtbot)
        ordered = g._ordered_transitions()
        assert len(ordered) == 12
        by_click = [
            t.transition
            for frame in sorted(g._frame_to_markers)
            for t in g._frame_to_markers[frame] if t.which == "first"
        ]
        assert ordered == by_click
        assert [roi for roi, _, _ in ordered[:2]] == ["original", "display"]

    def test_equally_distant_markers_resolve_to_the_lower_frame(self, qtbot, monkeypatch):
        g = self._coincident(qtbot)
        # Every marker reports the same widget position, so all are tied.
        monkeypatch.setattr(g, "mapFromScene", lambda _pt: QPointF(5.0, 0.0))
        first_falling = min(f for (_, pol, f) in g._ordered_transitions() if pol == "falling")
        first_rising = min(f for (_, pol, f) in g._ordered_transitions() if pol == "rising")
        assert first_falling < first_rising
        assert g._hit_test_any_marker(QPointF(5.0, 0.0)) == first_falling


# ------------------------------------- flashes handed in, and tracked ROIs

from dataclasses import replace  # noqa: E402

from core.analysis import W_TRACKING_LOST  # noqa: E402
from core.detect_v1 import Flash  # noqa: E402


def steps(delay):
    d = np.full(30, 20.0)
    d[5 + delay : 15 + delay] = 220.0
    return d


class TestFlashesFromTheExtractor:
    """The extractor has already run the detector; the graph uses what it is
    given and does not run it again."""

    def test_given_flashes_are_used_and_detect_is_not_called(self, qtbot, monkeypatch):
        calls = _detect_calls(monkeypatch)
        g = make_graph(qtbot)
        # Not what the detector would say for this data (5 -> 9, 15 -> 19).
        given = (Flash("rising", 5, 11), Flash("falling", 15, None, "because"))
        set_data(g, steps(0), steps(4), in_point=100, flashes=given)
        assert calls == []
        assert [m.key for m in g.analysis().measurements] == [(105, 111), (115, None)]
        assert g.analysis().measurements[1].note == "because"

    def test_no_flashes_given_is_not_the_same_as_none(self, qtbot, monkeypatch):
        calls = _detect_calls(monkeypatch)
        g = make_graph(qtbot)
        set_data(g, steps(0), steps(4), flashes=())
        assert calls == [] and g.analysis().measurements == ()

    def test_none_detects_as_before(self, qtbot, monkeypatch):
        calls = _detect_calls(monkeypatch)
        g = make_graph(qtbot)
        set_data(g, steps(0), steps(4), flashes=None)
        assert len(calls) == 1
        assert [m.key for m in g.analysis().measurements] == [(5, 9), (15, 19)]

    def test_an_edit_rebuilds_from_the_given_flashes(self, qtbot, monkeypatch):
        calls = _detect_calls(monkeypatch)
        g = make_graph(qtbot)
        set_data(g, steps(0), steps(4), flashes=(Flash("rising", 5, 11),))
        g.set_manual_edits([ManualEdit("display", "rising", 11, first_frame=12, full_frame=12)])
        assert calls == []
        assert g.analysis().measurements[0].display.frame == 12


def set_lost_data(g, orig, disp, lost_orig=(), lost_disp=(), in_point=0, **kwargs):
    """Load two traces with the given frames (counted from the in point)
    flagged lost, the way a tracked extraction delivers them."""
    def series(trace, lost):
        flags = np.zeros(len(trace), bool)
        flags[list(lost)] = True
        return replace(series_from_mean(trace), lost=flags)

    g.set_data(series(orig, lost_orig), series(disp, lost_disp), in_point, **kwargs)


class TestLostFrames:
    def test_untracked_series_draw_no_band_and_no_gap(self, qtbot):
        g = load_graph_with_steps(qtbot)
        assert g.lost_runs() == []
        for line in (g._line_orig, g._line_disp):
            _, y = line.getData()
            assert not np.isnan(y).any()

    def test_flags_that_are_all_false_draw_as_untracked(self, qtbot):
        g = make_graph(qtbot)
        set_lost_data(g, steps(0), steps(4))
        plain = load_graph_with_steps(qtbot)
        assert g.lost_runs() == []
        assert np.array_equal(g._line_orig.getData()[1], plain._line_orig.getData()[1])
        assert g.analysis() == plain.analysis()

    def test_a_lost_frame_is_a_gap_in_that_trace_only(self, qtbot):
        g = make_graph(qtbot)
        set_lost_data(g, steps(0), steps(4), lost_disp=[20, 21, 22], in_point=50)
        _, y_orig = g._line_orig.getData()
        _, y_disp = g._line_disp.getData()
        assert not np.isnan(y_orig).any()
        assert list(np.flatnonzero(np.isnan(y_disp))) == [20, 21, 22]

    def test_a_band_is_drawn_behind_each_lost_run_of_either_roi(self, qtbot):
        g = make_graph(qtbot)
        set_lost_data(g, steps(0), steps(4), lost_orig=[2, 3], lost_disp=[3, 4, 25], in_point=50)
        assert g.lost_runs() == [(52, 54), (75, 75)]
        assert g._lost_band.zValue() < 0

    def test_the_y_range_comes_from_the_located_frames(self, qtbot):
        g = make_graph(qtbot)
        orig, disp = steps(0), steps(4)
        # On its lost frames the rectangle was on something far brighter.
        disp[24:27] = 255.0
        orig[26] = 0.0
        set_lost_data(g, orig, disp, lost_orig=[26], lost_disp=[24, 25, 26])
        assert (g._ydata_min, g._ydata_max) == (20.0, 220.0)

    def test_every_frame_lost_still_draws(self, qtbot):
        g = make_graph(qtbot)
        set_lost_data(g, steps(0), steps(4), lost_orig=range(30), lost_disp=range(30))
        assert g.lost_runs() == [(0, 29)]
        assert (g._ydata_min, g._ydata_max) == (20.0, 220.0)
        assert g.analysis().measurements == ()

    def test_the_lost_frames_reach_the_measurements(self, qtbot):
        g = make_graph(qtbot)
        set_lost_data(g, steps(0), steps(4), lost_orig=[2], in_point=100,
                      flashes=(Flash("rising", 5, 9), Flash("falling", 15, 19)))
        rising, falling = g.analysis().measurements
        assert rising.quality_warnings() == (W_TRACKING_LOST,)   # 102 is within 6 of 105
        assert falling.quality_warnings() == ()

    def test_an_edit_keeps_the_flag(self, qtbot):
        g = make_graph(qtbot)
        set_lost_data(g, steps(0), steps(4), lost_disp=[8],
                      flashes=(Flash("rising", 5, 9), Flash("falling", 15, 19)))
        g.set_manual_edits([ManualEdit("original", "falling", 15, first_frame=16, full_frame=16)])
        assert g.analysis().measurements[0].quality_warnings() == (W_TRACKING_LOST,)

    def test_a_marker_on_a_lost_frame_keeps_its_height(self, qtbot):
        g = make_graph(qtbot)
        set_lost_data(g, steps(0), steps(4), lost_disp=[9],
                      flashes=(Flash("rising", 5, 9),))
        assert list(g._sc_rise_disp.data["y"]) == [220.0]

    def test_clearing_removes_the_bands(self, qtbot):
        g = make_graph(qtbot)
        set_lost_data(g, steps(0), steps(4), lost_disp=[8, 9])
        g.clear_data()
        assert g.lost_runs() == []
        set_data(g, steps(0), steps(4))
        assert g.lost_runs() == []
        assert g.analysis().measurements[0].quality_warnings() == ()


# A Display point placed by hand on a flash with no reading. In
# load_graph_with_pairs the rising flash at 15 and the falling one at 20 have
# none.
PLACED_RISE = ManualEdit(
    "display", "rising", 15, first_frame=18, full_frame=18, placed=True)
PLACED_RISE_TARGET = EditTarget("display", "rising", 15, "first", placed=True)


class TestPlacedDisplayPoint:
    def test_the_flash_has_a_reading_and_a_display_marker(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g.set_manual_edits([PLACED_RISE])
        pair = g.get_pairs_for("rising")[1]
        assert pair.has_reading and pair.placed_by_hand
        assert (pair.orig_first_frame(), pair.disp_first_frame()) == (15, 18)
        assert list(g._sc_rise_disp.data["x"]) == [7, 18]
        assert g.get_reading_counts() == (3, 1)

    def test_the_marker_has_the_manual_outline(self, qtbot):
        from ui.brightness_graph import _MANUAL_OUTLINE

        g = load_graph_with_pairs(qtbot)
        g.set_manual_edits([PLACED_RISE])
        pens = g._sc_rise_disp.data["pen"]
        outlined = [p.color().getRgb()[:3] == _MANUAL_OUTLINE and p.style() != Qt.PenStyle.NoPen
                    for p in pens]
        assert outlined == [False, True]

    def test_the_original_marker_is_no_longer_red_and_is_connected(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g.set_manual_edits([PLACED_RISE])
        assert list(g._sc_unmatched_rise.data["x"]) == []
        assert list(g._sc_unmatched_fall.data["x"]) == [20.0]
        assert g._unmatched_frames == [20]
        xs, _ = g._pair_connectors.getData()
        # Rising flashes first, then falling ones.
        assert [x for x in xs if not np.isnan(x)] == [5.0, 7.0, 15.0, 18.0, 10.0, 12.0]

    def test_a_falling_flash_takes_one_the_same_way(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g.set_manual_edits([ManualEdit(
            "display", "falling", 20, first_frame=23, full_frame=23, placed=True)])
        assert list(g._sc_fall_disp.data["x"]) == [12, 23]
        assert list(g._sc_unmatched_fall.data["x"]) == []
        assert g.select_frame(23)
        assert g.selection() == EditTarget("display", "falling", 20, "first", placed=True)

    def test_the_marker_is_a_navigation_stop_and_can_be_selected(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g.set_manual_edits([PLACED_RISE])
        assert g._transition_frames == [5, 7, 10, 12, 15, 18, 20]
        assert g.select_frame(18)
        assert g.selection() == PLACED_RISE_TARGET
        assert g.point_for(PLACED_RISE_TARGET).frame == 18
        assert g.point_for(PLACED_RISE_TARGET).auto is None
        assert g.marker_frame(PLACED_RISE_TARGET) == 18
        assert g.transition_position(PLACED_RISE_TARGET) == (6, 7)
        assert list(g._sc_selection.data["x"]) == [18.0]
        assert not g.is_deleted(PLACED_RISE_TARGET)

    def test_measurement_for_finds_the_flash_from_either_marker(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g.set_manual_edits([PLACED_RISE])
        pair = g.get_pairs_for("rising")[1]
        assert g.measurement_for(PLACED_RISE_TARGET) is pair
        assert g.measurement_for(EditTarget("original", "rising", 15, "first")) is pair
        # Not an ordinary Display marker at frame 15, nor a placed one on a
        # flash that has none.
        assert g.measurement_for(EditTarget("display", "rising", 15, "first")) is None
        assert g.measurement_for(
            EditTarget("display", "falling", 20, "first", placed=True)) is None

    def test_the_ring_follows_it_when_it_is_moved(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g.set_manual_edits([PLACED_RISE])
        g.set_selection(PLACED_RISE_TARGET)
        g.set_manual_edits([ManualEdit(
            "display", "rising", 15, first_frame=17, full_frame=17, placed=True)])
        assert g.selection() == PLACED_RISE_TARGET
        assert list(g._sc_selection.data["x"]) == [17.0]

    def test_removing_the_edit_removes_the_marker_and_the_selection(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g.set_manual_edits([PLACED_RISE])
        g.set_selection(PLACED_RISE_TARGET)
        g.set_manual_edits([])
        assert g.selection() is None
        assert list(g._sc_rise_disp.data["x"]) == [7]
        assert list(g._sc_unmatched_rise.data["x"]) == [15.0]
        assert not g.get_pairs_for("rising")[1].has_reading

    def test_it_is_hidden_with_its_polarity(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g.set_manual_edits([PLACED_RISE])
        g.set_polarity("falling")
        assert 18 not in g._transition_frames
        assert not g.select_frame(18)

    def test_placing_does_not_detect_again(self, qtbot, monkeypatch):
        g = load_graph_with_pairs(qtbot)
        calls = _detect_calls(monkeypatch)
        g.set_manual_edits([PLACED_RISE])
        g.set_manual_edits([ManualEdit(
            "display", "rising", 15, first_frame=17, full_frame=17, placed=True)])
        g.set_manual_edits([])
        assert calls == []

    def test_it_follows_its_flash_when_the_clip_is_analysed_again(self, qtbot):
        g = load_graph_with_pairs(qtbot)
        g.set_manual_edits([PLACED_RISE])
        rebound = []
        g.manual_edits_rebound.connect(rebound.append)
        orig = np.array(
            [20.0] * 5 + [220.0] * 5 + [20.0] * 7 + [220.0] * 5 + [20.0] * 5)
        disp = np.array([20.0] * 7 + [220.0] * 5 + [20.0] * 15)
        set_data(g, orig, disp, in_point=0)
        moved = ManualEdit(
            "display", "rising", 17, first_frame=18, full_frame=18, placed=True)
        assert g.get_manual_edits() == [moved] == rebound[-1]
        pair = g.get_pairs_for("rising")[1]
        assert (pair.orig_first_frame(), pair.disp_first_frame()) == (17, 18)
