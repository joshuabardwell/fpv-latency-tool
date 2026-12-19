"""
BrightnessGraphWidget — pyqtgraph plot showing mean-brightness traces for the
Original (green) and Display (amber) ROIs, with the detector's flashes, the
user's manual edits, and a yellow playhead (a triangle with a short stalk,
anchored to the bottom of the plot).

Detection:
  - set_data() is given the flashes detector v1 (core/detect_v1.py) found for
    the two ROI series, which BrightnessExtractor ran in its own thread, and
    keeps them. Given none, it runs the detector itself, once.
  - core.analysis.build turns the kept flashes and the manual edits into
    Measurements: one per flash of the source, with the first frame the display
    shows a change, or no display frame when there is no confident reading.
    It runs again, on the same flashes, each time the edits change.

Markers, one per point, drawn at the frame that is reported:
  ▲ triangle-up   = dark → light (rising)
  ▼ triangle-down = light → dark (falling)
  × gray cross     = a flash the user has deleted (drawn on the Original)
  Red fill = an Original marker whose flash has no confident reading.
  White outline = placed by hand: a marker the user moved, or a Display
  point the user placed on a flash the detector gave no reading for.
  Connector lines link each Original marker to its Display marker along the
  top of the plot area.

Tracked ROIs (RoiSeries.lost): a frame on which tracking lost an ROI is left
out of that ROI's trace, a grey band is drawn behind every such run of frames,
and the y range is taken from the frames that were located. With no lost
flags (the ROIs were fixed rectangles) none of this draws anything.

The graph handles four series, (original | display) x (rising | falling). They
are described once, in the "series" section below, and everything that has to
visit them goes through that description.
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPoint, QPointF, Qt, pyqtSignal
from PyQt6.QtGui import QPainterPath

from core.analysis import EMPTY, Analysis, Measurement, Point, build
from core.detect_v1 import Flash, RoiSeries, detect
from core.manual import EditTarget, ManualEdit
from core.view_range import MIN_ZOOM_FRAMES, center_range, clamp_range, pan_range, zoom_range
from ui import focus, palette

_WHEEL_ZOOM_IN  = 0.85          # per-notch scale factor when zooming in
_WHEEL_ZOOM_OUT = 1.0 / _WHEEL_ZOOM_IN
_HOVER_HIT_R_PX = 10            # hover hit-test radius around a matched marker
_CLICK_DRAG_THRESHOLD_PX = 4    # net displacement since press below which a
                                 # release counts as a click, not a drag

_GREEN     = palette.ORIGINAL
_AMBER     = palette.DISPLAY
_YELLOW    = palette.PLAYHEAD
_RED       = (220, 50, 50)
_HIGHLIGHT = (255, 255, 255)

# Darker tints for transition markers, distinct from the line colors above
# so a marker doesn't disappear into a noisy/jittery line of the same hue.
_GREEN_MARKER = (0, 140, 0)
_AMBER_MARKER = (194, 120, 0)

# The band behind frames on which tracking lost an ROI.
_LOST_BAND = (150, 150, 150, 45)

# Muted gray for a manually-excluded (but still matched) transition marker/connector.
_MUTED_MARKER = (110, 110, 110)

# Outline for a marker the user has placed by hand (core.manual). An OUTLINE
# rather than a fill because every fill is already spoken for (green/amber
# signal, red no reading, gray excluded) and an outline composes with all of
# them instead of competing.
_MANUAL_OUTLINE = palette.MANUAL

# A transition the user has deleted. Still drawn — a deletion the user cannot
# see is one they cannot check or undo — but as an inert cross rather than a
# triangle, and dim enough not to compete with the transitions that count.
_DELETED_MARKER = (120, 120, 120)

# The selection ring. Cyan is the one hue not already carrying a meaning here:
# white is the pair highlight and the hand-placed outline, red no reading, gray
# excluded/deleted.
_SELECT_RING = palette.SELECTION

_PLAYHEAD_SYMBOL_SIZE    = 16  # ScatterPlotItem `size=` -- must be >= 2x the
                               # farthest path point from the anchor (7px here)
                               # or pyqtgraph's own sprite canvas clips it.
_PLAYHEAD_TRI_BASE_PX    = 10  # matches TimelineWidget's playhead triangle base
_PLAYHEAD_TRI_H_PX       = 7   # matches TimelineWidget's playhead triangle height
_PLAYHEAD_EDGE_MARGIN_PX = 2   # antialiasing safety gap above the ViewBox's
                               # rendered bottom edge (belt-and-braces on top of
                               # the structural anchor-at-base fix)


def _make_playhead_symbol() -> QPainterPath:
    """Upward-pointing triangle whose local origin (0, 0) is its BASE
    midpoint, not its centroid, so the stalk can start at the apex instead
    of passing through the triangle body. Sized to match
    TimelineWidget._draw_playhead's 10x7px triangle."""
    half_w = (_PLAYHEAD_TRI_BASE_PX / _PLAYHEAD_SYMBOL_SIZE) / 2
    h = _PLAYHEAD_TRI_H_PX / _PLAYHEAD_SYMBOL_SIZE
    path = QPainterPath()
    path.moveTo(-half_w, 0.0)   # base, left
    path.lineTo(half_w, 0.0)    # base, right
    path.lineTo(0.0, -h)        # apex -- negative local y renders "up" on screen
    path.closeSubpath()
    return path


_PLAYHEAD_SYMBOL = _make_playhead_symbol()


# ------------------------------------------------------------------ series
#
# The graph handles four series: (original | display) x (rising | falling).
# Each is described once here; the widget's methods iterate these tables
# instead of naming the four by hand.
#
# The descriptions hold attribute NAMES and read them off the widget on demand.
# The widget's attributes stay the storage (the tests read `_rise_pairs`,
# `_sc_rise_orig` and the rest directly), so a description is never a second
# copy that could go stale.
#
# The values of these constants are the strings used in the sidecar file, the
# CLI and core/: they name those strings, they do not replace them.

_ORIGINAL, _DISPLAY = "original", "display"
_RISING, _FALLING, _BOTH = "rising", "falling", "both"


@dataclass(frozen=True)
class _Signal:
    """One ROI's brightness trace."""

    roi: str                        # _ORIGINAL | _DISPLAY
    marker: tuple[int, int, int]    # fill of this signal's transition triangles
    data_attr: str                  # np.ndarray | None: the brightness samples

    def data(self, graph) -> np.ndarray | None:
        return getattr(graph, self.data_attr)

    def point(self, measurement: Measurement) -> Point:
        """This signal's end of a measurement."""
        return measurement.original if self.roi == _ORIGINAL else measurement.display


@dataclass(frozen=True)
class _Direction:
    """One polarity: what both signals' transitions of that polarity share."""

    polarity: str                   # _RISING | _FALLING
    symbol: str                     # pyqtgraph triangle symbol: "t1" is ▲, "t" is ▼
    pairs_attr: str                 # list[Measurement]: this polarity's flashes
    excluded_idx_attr: str          # set[int]: excluded positions in that list
    unmatched_item_attr: str        # ScatterPlotItem: the red no-reading overlay

    def pairs(self, graph) -> list[Measurement]:
        return getattr(graph, self.pairs_attr)

    def excluded_idx(self, graph) -> set[int]:
        return getattr(graph, self.excluded_idx_attr)

    def unmatched_item(self, graph) -> pg.ScatterPlotItem:
        return getattr(graph, self.unmatched_item_attr)


@dataclass(frozen=True)
class _Series:
    """One signal's transitions of one polarity."""

    signal: _Signal
    direction: _Direction
    triangles_attr: str             # ScatterPlotItem: this series' markers

    @property
    def roi(self) -> str:
        return self.signal.roi

    @property
    def polarity(self) -> str:
        return self.direction.polarity

    @property
    def key(self) -> tuple[str, str]:
        """(roi, polarity): the key of _detected_anchors, and the first two
        fields of a transition's identity in core.manual."""
        return self.signal.roi, self.direction.polarity

    @property
    def brush(self) -> tuple[int, int, int]:
        return self.signal.marker

    def data(self, graph) -> np.ndarray | None:
        return self.signal.data(graph)

    def points(self, graph) -> list[Point]:
        """This series' points that have a frame, in flash order. A flash with
        no confident reading has no Display point, unless the user placed
        one."""
        return [point for point, _ in self.targets(graph)]

    def targets(self, graph) -> list[tuple[Point, EditTarget]]:
        """Each of this series' points that has a frame, with the EditTarget
        that addresses it, in flash order. A point is addressed by the
        detector's frame for it; a Display point the user placed on a flash
        with no reading has none and is addressed by its flash's Original
        frame as detected, with `placed` set."""
        out: list[tuple[Point, EditTarget]] = []
        for m in self.direction.pairs(graph):
            point = self.signal.point(m)
            if point.frame is None:
                continue
            if point.auto is None:
                target = EditTarget(
                    self.roi, self.polarity, m.original.auto, "first", placed=True)
            else:
                target = EditTarget(self.roi, self.polarity, point.auto, "first")
            out.append((point, target))
        return out

    def frames(self, graph) -> list[int]:
        """The frames this series' markers are drawn at, ascending."""
        return sorted({point.frame for point in self.points(graph)})

    def triangles(self, graph) -> pg.ScatterPlotItem:
        return getattr(graph, self.triangles_attr)


_ORIG_SIGNAL = _Signal(_ORIGINAL, _GREEN_MARKER, "_orig_data")
_DISP_SIGNAL = _Signal(_DISPLAY, _AMBER_MARKER, "_disp_data")
_SIGNALS = (_ORIG_SIGNAL, _DISP_SIGNAL)

_RISE = _Direction(_RISING, "t1", "_rise_pairs", "_rise_excluded_idx", "_sc_unmatched_rise")
_FALL = _Direction(_FALLING, "t", "_fall_pairs", "_fall_excluded_idx", "_sc_unmatched_fall")
_DIRECTIONS = (_RISE, _FALL)

# Canonical order: original before display, and rising before falling within a
# signal. This is the order the scatter items are added to the plot (so the
# order they paint in), the order markers are redrawn, and the click tie-break
# of _rebuild_marker_index.
_SERIES = (
    _Series(_ORIG_SIGNAL, _RISE, "_sc_rise_orig"),
    _Series(_ORIG_SIGNAL, _FALL, "_sc_fall_orig"),
    _Series(_DISP_SIGNAL, _RISE, "_sc_rise_disp"),
    _Series(_DISP_SIGNAL, _FALL, "_sc_fall_disp"),
)

# The same four, polarity first: rising original, rising display, falling
# original, falling display. Two sites visit the series in this order; neither
# result depends on it (_ordered_transitions sorts by the canonical order and
# _hit_test_any_marker breaks ties by frame).
_SERIES_BY_POLARITY = tuple(s for d in _DIRECTIONS for s in _SERIES if s.direction is d)


def _signal_for(roi: str) -> _Signal:
    return _ORIG_SIGNAL if roi == _ORIGINAL else _DISP_SIGNAL


# ------------------------------------------------------------------ widget

class BrightnessGraphWidget(pg.PlotWidget):

    pairs_updated = pyqtSignal()
    visible_range_changed = pyqtSignal(float, float)  # X-axis zoom/pan window changed
    domain_changed = pyqtSignal(float, float)          # plotted-data range changed (set_data/clear_data)
    playhead_pair_changed = pyqtSignal(object)          # Measurement | None -- playhead only, not hover
    frame_clicked = pyqtSignal(int)                     # a click (not a drag) seeked here
    selection_changed = pyqtSignal(object)              # EditTarget | None -- the marker being edited
    # Emitted when a rebuild re-bound the user's edits onto the detector's
    # frames (core.manual.rebind). ManualEditController (ui/edit_controller.py)
    # owns the list and must only STORE what arrives here — calling
    # set_manual_edits back would re-enter _rebuild, the same non-reentrancy
    # rule that governs set_excluded_pairs.
    manual_edits_rebound = pyqtSignal(object)           # list[ManualEdit]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(120)
        self.setBackground("#1a1a1a")
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)
        self.hideButtons()
        self.setMouseTracking(True)  # hover cursor for click-drag pan, without a button held
        # Every interaction here is mouse-driven (wheel zoom, drag pan,
        # click-to-seek).
        focus.apply(self, focus.FocusRole.PASSIVE)

        pi = self.getPlotItem()
        pi.hideAxis("bottom")
        pi.getAxis("left").setWidth(35)
        pi.setYRange(0, 255, padding=0.04)
        pi.disableAutoRange()
        self._vb = pi.getViewBox()

        # Signal lines
        self._line_orig = self.plot(pen=pg.mkPen(_GREEN, width=1.5))
        self._line_disp = self.plot(pen=pg.mkPen(_AMBER, width=1.5))
        # Paint the line above the transition markers (default zValue=0) so
        # it reads as continuous instead of being cut out at each marker.
        self._line_orig.setZValue(1)
        self._line_disp.setZValue(1)

        # Grey bands behind the runs of frames on which tracking lost an ROI
        # (see _draw_lost). Under everything else, and empty unless the
        # loaded series carry lost flags.
        self._lost_band = pg.BarGraphItem(
            x0=[], x1=[], y0=[], y1=[], pen=None, brush=pg.mkBrush(_LOST_BAND))
        self._lost_band.setZValue(-10)
        self.addItem(self._lost_band)

        # Transition scatter items, one per series: rising ▲ and falling ▼ in
        # the signal's marker color. They become self._sc_rise_orig,
        # _sc_fall_orig, _sc_rise_disp and _sc_fall_disp (the names are in
        # _SERIES), added to the plot in that order.
        for s in _SERIES:
            sc = pg.ScatterPlotItem(
                pen=None, brush=pg.mkBrush(s.brush), size=9, symbol=s.direction.symbol)
            setattr(self, s.triangles_attr, sc)
            self.addItem(sc)

        # The red overlay for flashes with no confident reading, one item per
        # polarity: self._sc_unmatched_rise, self._sc_unmatched_fall.
        for d in _DIRECTIONS:
            sc = pg.ScatterPlotItem(
                pen=None, brush=pg.mkBrush(_RED), size=10, symbol=d.symbol)
            setattr(self, d.unmatched_item_attr, sc)
            self.addItem(sc)

        # Flashes the user has deleted. One item for both polarities: a deleted
        # flash is out of the results entirely, so the ▲/▼ distinction would be
        # telling the user about a difference that no longer matters.
        self._sc_deleted = pg.ScatterPlotItem(
            pen=pg.mkPen(_DELETED_MARKER, width=1.5), brush=None, size=9, symbol="x",
        )
        self.addItem(self._sc_deleted)

        # Hover indicator: a vertical line at the frame a click would seek to
        # (hidden while dragging or hovering a marker -- see
        # _update_cursor_and_line). Dashed and muted so it's never confused
        # with the solid yellow playhead or the white ring highlight.
        self._hover_line = pg.InfiniteLine(
            angle=90, movable=False,
            pen=pg.mkPen((200, 200, 200, 120), width=1, style=Qt.PenStyle.DashLine),
        )
        self._hover_line.setVisible(False)
        self.addItem(self._hover_line)

        # Connector lines linking paired orig→disp markers
        self._pair_connectors = self.plot(pen=pg.mkPen((200, 200, 200, 100), width=1))
        # Muted connector for manually-excluded pairs (see set_excluded_pairs)
        self._connector_excluded = self.plot(pen=pg.mkPen((110, 110, 110, 90), width=1))

        # Highlight overlay for the matched pair under the playhead/cursor:
        # a ring around each of its two markers, plus a brightened connector
        # segment. Layered above everything (lines=1, markers=0 by default).
        self._sc_highlight = pg.ScatterPlotItem(
            pen=pg.mkPen(_HIGHLIGHT, width=2), brush=None, size=18, symbol="o",
        )
        self._sc_highlight.setZValue(2)
        self.addItem(self._sc_highlight)
        self._connector_highlight = self.plot(pen=pg.mkPen(_HIGHLIGHT, width=3))
        self._connector_highlight.setZValue(2)

        # Ring around the marker currently being edited. Above the matched-pair
        # highlight, since the two routinely land on the same marker and the one
        # that answers "what will the nudge keys move" has to stay readable.
        self._sc_selection = pg.ScatterPlotItem(
            pen=pg.mkPen(_SELECT_RING, width=2), brush=None, size=22, symbol="o",
        )
        self._sc_selection.setZValue(3)
        self.addItem(self._sc_selection)

        # Playhead: short thick stalk + triangle anchored to the bottom of
        # the plot (mirrors TimelineWidget's own playhead shape) instead of
        # a thin full-height line that gets lost once the graph is busy.
        self._playhead_stalk = self.plot(x=[0, 0], y=[0, 0], pen=pg.mkPen(_YELLOW, width=3))
        self._playhead_marker = pg.ScatterPlotItem(
            x=[0], y=[0], pen=None, brush=pg.mkBrush(_YELLOW),
            size=_PLAYHEAD_SYMBOL_SIZE, symbol=_PLAYHEAD_SYMBOL,
        )
        self.addItem(self._playhead_marker)
        self._playhead_stalk.setVisible(False)
        self._playhead_marker.setVisible(False)
        self._playhead_y0 = 0.0
        self._playhead_apex_y = 0.0
        self._playhead_y1 = 0.0

        # Data state
        self._in_point  = 0
        self._n         = 0
        self._ydata_min: float = 0.0
        self._ydata_max: float = 255.0

        # Zoom/pan (X axis only). Domain is the plotted-data range from the
        # last set_data call; visible is the current zoomed/panned window,
        # always clamped inside the domain.
        self._range_lo: float = 0.0
        self._range_hi: float = 0.0
        self._visible_start: float = 0.0
        self._visible_end: float = 0.0
        self._pan_drag_active = False
        self._pan_drag_start_screen_x = 0.0
        self._pan_drag_start_range = (0.0, 0.0)

        # Everything the series tables name is created by this one call (and
        # emptied by it again in clear_data): the two ROI series and their
        # mean traces (_orig_data / _disp_data, None until set_data), the
        # detector's flashes, the Analysis built from them, and per polarity
        # (_DIRECTIONS) _rise_pairs / _fall_pairs, that polarity's
        # Measurements, and _rise_excluded_idx / _fall_excluded_idx, the
        # manually-excluded indices into those lists. The exclusion sets
        # belong to the two ResultsPanels (ui/results_panel.py); MainWindow
        # pushes a copy here through set_excluded_pairs. They are a pure
        # rendering hint. Every rebuild redraws without them, and MainWindow
        # pushes them again from its pairs_updated handler.
        self._reset_series_state()

        # Which marker frames belong to the original signal, so a frame looked
        # up in _frame_to_pair knows which brightness array to read its y from.
        self._orig_marker_frames: set[int] = set()

        self._polarity = _BOTH
        self._transition_frames: list[int] = []
        self._unmatched_frames: list[int] = []

        # Matched-pair highlight (playhead-on-marker or marker hover)
        self._frame_to_pair: dict[int, Measurement] = {}
        self._current_frame: int | None = None
        self._hover_matched_frame: int | None = None
        self._connector_y_level: float = 0.0
        # Broader hover state for click-to-snap: any visible marker
        # (matched or unmatched), independent of _hover_matched_frame above
        # which stays scoped to matched pairs for the ring highlight.
        self._hover_any_marker_frame: int | None = None
        # Frame under the cursor regardless of markers -- drives the hover
        # line's position when no marker is being hovered.
        self._hover_raw_frame: int | None = None
        # Captured at press time, before _hover_matched_frame gets cleared
        # below -- see mousePressEvent.
        self._click_target_frame: int | None = None
        # Playhead-only counterpart of the frame_to_pair highlight above —
        # deliberately ignores hover, unlike _resolve_highlight_pair().
        self._last_playhead_pair: Measurement | None = None

        # Manual editing (core.manual). ManualEditController
        # (ui/edit_controller.py) owns the authoritative list — it is what gets
        # written to the sidecar — and pushes it here with set_manual_edits;
        # this copy is what _rebuild reads, and _rebuild is also what re-binds
        # it onto the detector's frames.
        self._manual_edits: list[ManualEdit] = []
        self._selection: EditTarget | None = None
        # Every marker frame -> the markers drawn there, in a stable order
        # (original before display, rising before falling) so a click on
        # coincident markers is deterministic.
        self._frame_to_markers: dict[int, list[EditTarget]] = {}
        # Dropped-frame gaps of the loaded data (see set_data).
        self._dropped_gaps: tuple[int, ...] = ()

    # ------------------------------------------------------------------ public

    def set_data(
        self,
        original: RoiSeries,
        display: RoiSeries,
        in_point: int,
        *,
        dropped_gaps=(),
        flashes=None,
    ) -> None:
        """Load the two ROI series of one extraction and analyse them.

        `original` and `display` are what BrightnessExtractor delivers: the
        mean, colour mean and thumbnail of each ROI per frame, index 0 being
        video frame `in_point`. The traces drawn are their `mean`.

        `flashes` are the detector's flashes for these two series
        (core.detect_v1.detect), which the extractor has already computed in
        its thread. With None the detector runs here instead. Either way the
        flashes are kept, and every later change of the manual edits rebuilds
        the measurements from them (see _rebuild) without detecting again.

        `dropped_gaps`: absolute frame indices of the dropped-frame gaps in
        this data (core.timing; gap i lies between frames i and i + 1). Every
        rebuild marks the measurements that span one. They change no frame and
        no latency."""
        if not isinstance(original, RoiSeries) or not isinstance(display, RoiSeries):
            raise TypeError("set_data takes a core.detect_v1.RoiSeries for each ROI")
        orig, disp = original.mean, display.mean
        self._in_point  = in_point
        self._dropped_gaps = tuple(dropped_gaps)
        self._n         = len(orig)
        self._orig_series, self._disp_series = original, display
        self._orig_data = orig
        self._disp_data = disp

        self._range_lo = float(in_point)
        self._range_hi = float(in_point + len(orig) - 1)
        self._visible_start, self._visible_end = self._range_lo, self._range_hi

        x = np.arange(in_point, in_point + len(orig), dtype=np.float64)
        # Absolute frames on which tracking lost each ROI: none unless the
        # ROIs were tracked. Every rebuild hands them to core.analysis.build.
        lost_orig = self._lost_mask(original)
        lost_disp = self._lost_mask(display)
        self._lost_original = tuple(int(f) for f in in_point + np.flatnonzero(lost_orig))
        self._lost_display = tuple(int(f) for f in in_point + np.flatnonzero(lost_disp))
        self._draw_trace(self._line_orig, x, orig, lost_orig)
        self._draw_trace(self._line_disp, x, disp, lost_disp)
        self._draw_lost(lost_orig | lost_disp)

        # The range comes from the frames that were located: on a lost frame
        # the rectangle is somewhere else and its brightness says nothing
        # about the trace. (With every frame lost there is nothing else.)
        seen_orig = orig if lost_orig.all() else orig[~lost_orig]
        seen_disp = disp if lost_disp.all() else disp[~lost_disp]
        orig_min, orig_max = float(seen_orig.min()), float(seen_orig.max())
        disp_min, disp_max = float(seen_disp.min()), float(seen_disp.max())

        ymin = min(orig_min, disp_min)
        ymax = max(orig_max, disp_max)
        self._ydata_min = ymin
        self._ydata_max = ymax
        self.setYRange(ymin, ymax, padding=0.1)
        self.setXRange(in_point, in_point + len(orig) - 1, padding=0.01)

        rng = ymax - ymin
        view_ymin = self._vb.viewRange()[1][0]     # actual rendered lower bound
        _, py = self._vb.viewPixelSize()           # data-units per screen pixel, y

        self._playhead_y0 = view_ymin + _PLAYHEAD_EDGE_MARGIN_PX * py
        self._playhead_apex_y = self._playhead_y0 + _PLAYHEAD_TRI_H_PX * py
        stalk_reach = 0.12 * rng if rng > 0 else 1.0
        self._playhead_y1 = self._playhead_apex_y + stalk_reach
        self._playhead_stalk.setVisible(True)
        self._playhead_marker.setVisible(True)

        self._flashes = detect(original, display) if flashes is None else list(flashes)
        self._rebuild()
        self.domain_changed.emit(self._range_lo, self._range_hi)

    def analysis(self) -> Analysis:
        """The measurements as last built, both polarities, whatever the
        Direction filter shows."""
        return self._analysis

    @staticmethod
    def _lost_mask(series: RoiSeries) -> np.ndarray:
        """Per frame, whether tracking lost this ROI. All False for a fixed
        rectangle, whose series has no flags."""
        if series.lost is None:
            return np.zeros(len(series.mean), dtype=bool)
        return np.asarray(series.lost, dtype=bool)

    @staticmethod
    def _draw_trace(line, x: np.ndarray, mean: np.ndarray, lost: np.ndarray) -> None:
        """Draw one ROI's trace, with a gap over the frames it was lost on."""
        y = mean.astype(np.float64)
        if lost.any():
            y[lost] = np.nan
            line.setData(x=x, y=y, connect="finite")
        else:
            # A fixed rectangle, or a track that was never lost: the call an
            # untracked analysis has always made.
            line.setData(x=x, y=y)

    def _draw_lost(self, lost: np.ndarray) -> None:
        """One grey band per run of consecutive lost frames, each reaching
        half a frame either side so a single lost frame is visible."""
        if not lost.any():
            self._lost_band.setOpts(x0=[], x1=[], y0=[], y1=[])
            return
        edges = np.flatnonzero(np.diff(np.concatenate([[False], lost, [False]]).astype(np.int8)))
        starts, ends = edges[0::2], edges[1::2] - 1
        # Far taller than any brightness, so the band fills the plot's height
        # whatever y range is set; the range itself is fixed by set_data.
        self._lost_band.setOpts(
            x0=self._in_point + starts - 0.5, x1=self._in_point + ends + 0.5,
            y0=np.full(len(starts), -1.0e4), y1=np.full(len(starts), 1.0e4))

    def lost_runs(self) -> list[tuple[int, int]]:
        """The bands drawn: (first, last) absolute frame of each run on which
        tracking lost either ROI."""
        opts = self._lost_band.opts
        return [(int(round(a + 0.5)), int(round(b - 0.5)))
                for a, b in zip(opts.get("x0", ()), opts.get("x1", ()))]

    def set_polarity(self, mode: str) -> None:
        """mode: 'both' | 'rising' | 'falling'"""
        self._polarity = mode
        self._apply_polarity()

    def set_frame(self, frame: int) -> None:
        if self._playhead_marker.isVisible():
            self._playhead_stalk.setData(x=[frame, frame], y=[self._playhead_apex_y, self._playhead_y1])
            self._playhead_marker.setData(x=[frame], y=[self._playhead_y0])
            width = self._visible_end - self._visible_start
            self.set_visible_range(*center_range(
                frame, width, self._range_lo, self._range_hi, MIN_ZOOM_FRAMES,
            ))
            self._current_frame = frame
            self._update_marker_highlight()
            self._update_playhead_pair_signal()

    def set_visible_range(self, start: float, end: float) -> None:
        """Set the graph's visible X window (zoom/pan), clamped to the
        plotted-data domain. Emits visible_range_changed on actual change —
        the zoom bar mirrors this to stay in sync with wheel-zoom and
        click-drag pan, both of which also go through this method."""
        if self._range_hi <= self._range_lo:
            return
        start, end = clamp_range(start, end, self._range_lo, self._range_hi, MIN_ZOOM_FRAMES)
        if (start, end) != (self._visible_start, self._visible_end):
            self._visible_start, self._visible_end = start, end
            self._vb.setXRange(start, end, padding=0)
            self.visible_range_changed.emit(start, end)

    def clear_data(self) -> None:
        self._transition_frames = []
        self._unmatched_frames = []
        # Series, flashes, measurements and excluded indices.
        self._reset_series_state()
        for item in (self._line_orig, self._line_disp):
            item.setData(x=[], y=[])
        self._lost_band.setOpts(x0=[], x1=[], y0=[], y1=[])
        self._orig_marker_frames = set()
        # The edit list itself deliberately survives: it belongs to the clip,
        # not to one extraction pass, so re-analyzing the same footage keeps the
        # user's review. MainWindow has ManualEditController load a new list
        # when a different file is opened.
        self._frame_to_markers = {}
        self._dropped_gaps = ()
        for sc in (*(s.triangles(self) for s in _SERIES),
                   *(d.unmatched_item(self) for d in _DIRECTIONS),
                   self._sc_deleted, self._sc_selection):
            sc.setData(x=[], y=[])
        self._pair_connectors.setData(x=[], y=[])
        self._connector_excluded.setData(x=[], y=[])
        self._playhead_stalk.setVisible(False)
        self._playhead_marker.setVisible(False)
        self.setYRange(0, 255, padding=0.04)
        self._n = 0
        self._range_lo = self._range_hi = 0.0
        self._visible_start = self._visible_end = 0.0
        self._frame_to_pair = {}
        self._current_frame = None
        self._hover_matched_frame = None
        self._hover_any_marker_frame = None
        self._hover_raw_frame = None
        self._click_target_frame = None
        self._sc_highlight.setData(x=[], y=[])
        self._connector_highlight.setData(x=[], y=[])
        self._hover_line.setVisible(False)
        if self._selection is not None:
            self._selection = None
            self.selection_changed.emit(None)
        self._update_playhead_pair_signal()
        self.domain_changed.emit(0.0, -1.0)
        self.pairs_updated.emit()

    # _transition_frames and _unmatched_frames are ascending (_apply_polarity
    # builds each with sorted() over a set), which is what lets the four
    # navigation methods bisect instead of scanning.

    @staticmethod
    def _first_after(frames: list[int], frame: int) -> int | None:
        """The first entry of ascending `frames` that is > frame."""
        i = bisect_right(frames, frame)
        return frames[i] if i < len(frames) else None

    @staticmethod
    def _last_before(frames: list[int], frame: int) -> int | None:
        """The last entry of ascending `frames` that is < frame."""
        i = bisect_left(frames, frame)
        return frames[i - 1] if i > 0 else None

    def next_transition(self, after_frame: int) -> int | None:
        return self._first_after(self._transition_frames, after_frame)

    def prev_transition(self, before_frame: int) -> int | None:
        return self._last_before(self._transition_frames, before_frame)

    def next_unmatched(self, after_frame: int) -> int | None:
        """The next flash with no confident reading, at its Original marker."""
        return self._first_after(self._unmatched_frames, after_frame)

    def prev_unmatched(self, before_frame: int) -> int | None:
        return self._last_before(self._unmatched_frames, before_frame)

    def get_pairs(self) -> list[Measurement]:
        """Every flash of the visible polarities, in order of its Original
        frame, the ones with no confident reading included."""
        # A stable sort over rising-then-falling: a rising and a falling flash
        # with the same Original frame keep that order.
        return sorted(self._active_pairs(), key=lambda m: m.original.frame)

    def get_pairs_for(self, polarity: str, *, active: str | None = None) -> list[Measurement]:
        """Returns this polarity's flashes ('rising' or 'falling'), or [] if
        `active` (defaults to the live polarity filter) hides that polarity."""
        gate = self._polarity if active is None else active
        if gate not in (_BOTH, polarity):
            return []
        return self._rise_pairs if polarity == _RISING else self._fall_pairs

    def get_orig_period_frames(self, polarity: str) -> float | None:
        """Average frame-spacing between consecutive same-polarity original transitions.
        Uses rising if polarity is 'both' or 'rising', falling otherwise.
        Measured between the detector's frames, so a nudge does not change it."""
        rise = [m.original.auto for m in self._rise_pairs]
        fall = [m.original.auto for m in self._fall_pairs]
        if polarity == _FALLING:
            frames = fall
        else:
            frames = rise if rise else fall
        if len(frames) < 2:
            return None
        diffs = [frames[i + 1] - frames[i] for i in range(len(frames) - 1)]
        return float(sum(diffs) / len(diffs))

    def get_reading_counts(self) -> tuple[int, int]:
        """(flashes with a reading, flashes without) for the active polarity."""
        pairs = self._active_pairs()
        read = sum(1 for m in pairs if m.has_reading)
        return read, len(pairs) - read

    # ----------------------------------------------------------------- series

    def _reset_series_state(self) -> None:
        """Create, or empty, every container the series tables name, and what
        they are built from. A fresh object per attribute: nothing here may be
        shared between two of them."""
        self._orig_series: RoiSeries | None = None
        self._disp_series: RoiSeries | None = None
        for signal in _SIGNALS:
            setattr(self, signal.data_attr, None)
        # The detector's output for the loaded data (frames count from the in
        # point), kept so an edit can rebuild without detecting again.
        self._flashes: list[Flash] = []
        # Absolute frames on which tracking lost each ROI (set_data).
        self._lost_original: tuple[int, ...] = ()
        self._lost_display: tuple[int, ...] = ()
        self._analysis: Analysis = EMPTY
        # The detector's frames per (roi, polarity), before deletions: what
        # says whether a deleted flash is still being detected (draw the
        # cross) or not (draw nothing). Emptied by clear_data, so nothing
        # detected in one clip is matched against the next.
        self._detected_anchors: dict[tuple[str, str], set[int]] = {}
        for d in _DIRECTIONS:
            setattr(self, d.pairs_attr, [])
            setattr(self, d.excluded_idx_attr, set())

    def _shows(self, polarity: str) -> bool:
        """Whether the Direction filter leaves this polarity on the graph."""
        return self._polarity in (_BOTH, polarity)

    def _visible_directions(self) -> list[_Direction]:
        """The polarities being shown: rising before falling."""
        return [d for d in _DIRECTIONS if self._shows(d.polarity)]

    def _visible_series(self) -> list[_Series]:
        """The series being shown, in canonical order (see _SERIES)."""
        return [s for s in _SERIES if self._shows(s.polarity)]

    def _visible_series_by_polarity(self) -> list[_Series]:
        """The series being shown, rising before falling and original before
        display within a polarity (see _SERIES_BY_POLARITY)."""
        return [s for s in _SERIES_BY_POLARITY if self._shows(s.polarity)]

    def _active_pairs(self) -> list[Measurement]:
        """The flashes of the visible polarities, all rising ones before all
        falling ones. Positions in this list are what _update_connectors'
        excluded indices refer to."""
        pairs: list[Measurement] = []
        for d in self._visible_directions():
            pairs.extend(d.pairs(self))
        return pairs

    # ------------------------------------------------------- manual editing

    def set_manual_edits(self, edits: list[ManualEdit]) -> None:
        """Adopt ManualEditController's edit list and rebuild the measurements
        with it.

        The controller owns the list (it is what the sidecar stores); this is a
        copy. The detector is not run: the edits are applied to the flashes it
        found when the data was loaded."""
        self._manual_edits = list(edits)
        if self._orig_data is not None:
            self._rebuild()

    def get_manual_edits(self) -> list[ManualEdit]:
        return list(self._manual_edits)

    def analysis_bounds(self) -> tuple[int, int]:
        """Inclusive first/last frame of the analysed range — the limits a
        marker may be nudged between."""
        return self._in_point, self._in_point + max(0, self._n - 1)

    def selection(self) -> EditTarget | None:
        return self._selection

    def set_selection(self, target: EditTarget | None) -> None:
        if target == self._selection:
            return
        self._selection = target
        self._update_selection_marker()
        self.selection_changed.emit(self._selection)

    def clear_selection(self) -> None:
        self.set_selection(None)

    def select_frame(self, frame: int, pos=None) -> bool:
        """Select a marker drawn at `frame`. Returns False if there is none.

        `pos` is an optional widget-local mouse position. X has already decided
        the frame by the time this is called, so Y is used only to choose
        between markers that sit on the SAME frame on the two traces — which are
        far apart vertically, so this asks nothing of the user's aim that they
        cannot answer by eye."""
        candidates = self._frame_to_markers.get(frame)
        if not candidates:
            return False
        if pos is None or len(candidates) == 1:
            self.set_selection(candidates[0])
            return True
        best, best_dist = candidates[0], None
        for target in candidates:
            y = self._marker_y(target)
            if y is None:
                continue
            widget_pt = self.mapFromScene(self._vb.mapViewToScene(QPointF(frame, y)))
            dist = abs(widget_pt.y() - pos.y())
            if best_dist is None or dist < best_dist:
                best, best_dist = target, dist
        self.set_selection(best)
        return True

    def _data_for(self, roi: str) -> np.ndarray | None:
        return _signal_for(roi).data(self)

    def measurement_for(self, target: EditTarget) -> Measurement | None:
        """The flash whose marker `target` addresses. None when the flash is
        deleted or is not on the graph, and for a placed target whose point
        is no longer a placed one (it was reset, or the detector now has a
        reading there)."""
        signal = _signal_for(target.roi)
        pairs = self._rise_pairs if target.polarity == _RISING else self._fall_pairs
        for m in pairs:
            if target.placed:
                if (target.roi == _DISPLAY and m.placed_by_hand
                        and m.original.auto == target.anchor_frame):
                    return m
                continue
            point = signal.point(m)
            if point.auto is not None and point.auto == target.anchor_frame:
                return m
        return None

    def point_for(self, target: EditTarget) -> Point | None:
        """The point `target` addresses, as currently reported: the detector's
        frame and the frame in effect. None when its flash is deleted or is
        not on the graph."""
        m = self.measurement_for(target)
        return None if m is None else _signal_for(target.roi).point(m)

    def is_deleted(self, target: EditTarget) -> bool:
        return target.roi == _ORIGINAL and any(
            e.deleted and not e.placed
            and (e.roi, e.polarity, e.anchor_frame) == target.transition
            for e in self._manual_edits
        )

    def marker_frame(self, target: EditTarget) -> int | None:
        """The frame `target`'s marker is drawn at, or None if its transition is
        no longer on the graph at all."""
        if self.is_deleted(target):
            for deleted, frame in self._deleted_targets():
                if deleted.transition == target.transition:
                    return frame
            return None
        point = self.point_for(target)
        return None if point is None else point.frame

    def _marker_y(self, target: EditTarget) -> float | None:
        frame = self.marker_frame(target)
        data = self._data_for(target.roi)
        if frame is None or data is None:
            return None
        i = frame - self._in_point
        if not (0 <= i < len(data)):
            return None
        return float(data[i])

    def transition_position(self, target: EditTarget) -> tuple[int, int]:
        """(1-based position, total) of `target`'s transition among the ones
        Up/Down walks, so the edit panel can say how far through a review pass
        the user is. A deleted transition returns position 0 — it is not one of
        the stops."""
        ordered = self._ordered_targets()
        total = len(ordered)
        if self.is_deleted(target):
            return 0, total
        try:
            return ordered.index(target) + 1, total
        except ValueError:
            return 0, total

    def _ordered_targets(self) -> list[EditTarget]:
        """Every selectable, non-deleted marker in the visible polarities, in
        the order the playhead meets them."""
        out: list[tuple[int, int, int, EditTarget]] = []
        # Sorted by frame, then by canonical series order (original before
        # display, rising before falling), so transitions sharing a frame are
        # walked in the order a click on that frame offers them
        # (_rebuild_marker_index).
        for rank, s in enumerate(_SERIES):
            if not self._shows(s.polarity):
                continue
            for point, target in s.targets(self):
                out.append((point.frame, rank, target.anchor_frame, target))
        out.sort(key=lambda entry: entry[:3])
        return [target for *_, target in out]

    def _ordered_transitions(self) -> list[tuple[str, str, int]]:
        """_ordered_targets as (roi, polarity, anchor frame)."""
        return [target.transition for target in self._ordered_targets()]

    def _update_selection_marker(self) -> None:
        """Draw the selection ring, and drop a selection whose transition a
        rebuild has removed — a ring around nothing would be worse than no
        ring, since the nudge keys would appear to do nothing."""
        target = self._selection
        if target is None or self._orig_data is None:
            self._sc_selection.setData(x=[], y=[])
            return
        frame = self.marker_frame(target)
        y = self._marker_y(target)
        if frame is None or y is None:
            self._sc_selection.setData(x=[], y=[])
            self._selection = None
            self.selection_changed.emit(None)
            return
        self._sc_selection.setData(x=[float(frame)], y=[y])

    # ------------------------------------------------------------------ mouse

    def wheelEvent(self, event) -> None:
        """Zoom the X axis around the cursor. Not calling super() is
        deliberate: setMouseEnabled(x=False, y=False) already suppresses the
        ViewBox's own wheel-zoom, but this replaces it outright rather than
        layering on top of it."""
        dy = event.angleDelta().y()
        if dy == 0:
            # A horizontal wheel or a sideways trackpad scroll: there is no
            # zoom direction in it, and treating it as zoom-out made the graph
            # jump on an incidental sideways swipe.
            event.ignore()
            return
        if self._range_hi <= self._range_lo:
            return
        anchor = self._scene_x_to_data(event.position())
        factor = _WHEEL_ZOOM_IN if dy > 0 else _WHEEL_ZOOM_OUT
        self._apply_zoom(factor, anchor)
        event.accept()

    def _apply_zoom(self, factor: float, anchor: float) -> None:
        self.set_visible_range(*zoom_range(
            self._visible_start, self._visible_end, factor, anchor,
            self._range_lo, self._range_hi, MIN_ZOOM_FRAMES,
        ))

    def _scene_x_to_data(self, pos) -> float:
        # Accepts QPoint or QPointF -- QGraphicsView.mapToScene only takes
        # QPoint, so round explicitly rather than relying on QPointF.toPoint()
        # (which QPoint itself doesn't have).
        scene_pos = self.mapToScene(QPoint(round(pos.x()), round(pos.y())))
        return self._vb.mapSceneToView(scene_pos).x()

    def _frame_at_pos(self, pos) -> int | None:
        """Nearest in-domain frame under a widget-local pixel position, or
        None if no data is loaded. Shared by the hover line's position and
        mouseReleaseEvent's raw-click fallback."""
        if self._range_hi <= self._range_lo:
            return None
        x = self._scene_x_to_data(pos)
        return max(int(self._range_lo), min(int(self._range_hi), round(x)))

    def _update_cursor_and_line(self) -> None:
        """Single source of truth for 'what does hovering/pressing here look
        like right now' -- every path that can change it (press, move,
        release, leave) ends by calling this, so no transition can leave a
        stale cursor or a line stuck visible."""
        if self._pan_drag_active:
            self._hover_line.setVisible(False)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif self._hover_any_marker_frame is not None:
            # Line stays visible, snapped to the marker's frame rather than
            # the raw mouse position -- with X-only hit-testing, two close
            # markers' hover radii can overlap, and this is what actually
            # tells you which one would be clicked, not just that "a" marker
            # is in range.
            self._hover_line.setPos(self._hover_any_marker_frame)
            self._hover_line.setVisible(True)
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        elif self._hover_raw_frame is not None:
            self._hover_line.setPos(self._hover_raw_frame)
            self._hover_line.setVisible(True)
            self.setCursor(Qt.CursorShape.BlankCursor)
        else:
            self._hover_line.setVisible(False)
            self.unsetCursor()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._range_hi > self._range_lo:
            # Captured before the hover-clear below, which would otherwise
            # erase it before mouseReleaseEvent gets a chance to read it.
            self._click_target_frame = self._hover_any_marker_frame
            self._pan_drag_active = True
            self._pan_drag_start_screen_x = event.position().x()
            self._pan_drag_start_range = (self._visible_start, self._visible_end)
            if self._hover_matched_frame is not None:
                self._hover_matched_frame = None
                self._update_marker_highlight()
            self._hover_any_marker_frame = None
            self._hover_raw_frame = None
            self._update_cursor_and_line()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._pan_drag_active:
            dx_px = event.position().x() - self._pan_drag_start_screen_x
            self._apply_pan_drag(dx_px)
            event.accept()
            return
        self._update_hover(event.position())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._pan_drag_active and event.button() == Qt.MouseButton.LeftButton:
            self._pan_drag_active = False
            moved = abs(event.position().x() - self._pan_drag_start_screen_x) > _CLICK_DRAG_THRESHOLD_PX
            # Resync hover/cursor/line to the release position now, rather
            # than leaving it stale (frozen from before the drag started,
            # since mouseMoveEvent skips _update_hover while dragging) until
            # an incidental future move.
            self._update_hover(event.position())
            if not moved and self._orig_data is not None:
                frame = self._click_target_frame
                if frame is None:
                    frame = self._hover_raw_frame
                if frame is not None:
                    # Selection follows the same snap the seek does: a click
                    # that landed on a marker selects it, a click on bare graph
                    # clears the selection rather than leaving a ring somewhere
                    # the user is no longer looking.
                    if self._click_target_frame is None or not self.select_frame(
                        frame, event.position()
                    ):
                        self.clear_selection()
                    self.frame_clicked.emit(frame)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        if self._hover_matched_frame is not None:
            self._hover_matched_frame = None
            self._update_marker_highlight()
        self._hover_any_marker_frame = None
        self._hover_raw_frame = None
        self._update_cursor_and_line()
        super().leaveEvent(event)

    def _update_hover(self, pos) -> None:
        frame = self._hover_hit_test(pos) if self._orig_data is not None else None
        if frame != self._hover_matched_frame:
            self._hover_matched_frame = frame
            self._update_marker_highlight()
        self._hover_any_marker_frame = self._hit_test_any_marker(pos) if self._orig_data is not None else None
        self._hover_raw_frame = self._frame_at_pos(pos)
        self._update_cursor_and_line()

    def _hover_hit_test(self, pos) -> int | None:
        """pos: widget-local QPointF (mouseMoveEvent's event.position()).
        Returns the nearest matched frame within a horizontal (X-only) pixel
        hit radius, or None. X-only rather than 2D pixel distance because
        the real cursor is hidden while the hover line is shown (see
        _update_cursor_and_line) -- the user has no way to see or aim by
        vertical position, so requiring it would make "am I on this marker"
        unanswerable by eye."""
        if not self._frame_to_pair:
            return None
        best_frame, best_dist = None, _HOVER_HIT_R_PX
        for frame in self._frame_to_pair:
            # _orig_marker_frames records which signal a marker frame is on.
            data = self._orig_data if frame in self._orig_marker_frames else self._disp_data
            y = float(data[frame - self._in_point])
            widget_pt = self.mapFromScene(self._vb.mapViewToScene(QPointF(frame, y)))
            dist = abs(widget_pt.x() - pos.x())
            if dist < best_dist:
                best_frame, best_dist = frame, dist
        return best_frame

    def _hit_test_any_marker(self, pos) -> int | None:
        """Like _hover_hit_test (also X-only, same reasoning), but considers
        every visible transition marker and the × of every visible deleted
        transition, whatever _frame_to_pair holds: a click
        is the only way to select a deleted one again once the selection has
        moved on, since Up/Down skip it. Kept independent of _hover_hit_test rather than
        derived from it: deriving one from the other would change existing
        ring-highlight hover behavior in the case where the nearest marker
        overall is unmatched but a matched one is still within radius."""
        # Of two markers at exactly the same pixel distance the lower frame
        # wins, whichever series each belongs to. Only the frame is returned,
        # so nothing else needs ordering.
        candidates: list[tuple[int, np.ndarray]] = [
            (f, s.data(self))
            for s in self._visible_series_by_polarity()
            for f in s.frames(self)
        ]
        # Last, so a live marker at the same distance keeps winning the tie.
        candidates += [(frame, data) for _, frame, data in self._visible_deleted()]
        best_frame, best_dist = None, _HOVER_HIT_R_PX
        for frame, data in candidates:
            y = float(data[frame - self._in_point])
            widget_pt = self.mapFromScene(self._vb.mapViewToScene(QPointF(frame, y)))
            dist = abs(widget_pt.x() - pos.x())
            if dist < best_dist or (
                    dist == best_dist and best_frame is not None and frame < best_frame):
                best_frame, best_dist = frame, dist
        return best_frame

    def _resolve_highlight_pair(self) -> Measurement | None:
        if self._hover_matched_frame is not None:
            pair = self._frame_to_pair.get(self._hover_matched_frame)
            if pair is not None:
                return pair
        if self._current_frame is not None:
            return self._frame_to_pair.get(self._current_frame)
        return None

    def _update_marker_highlight(self) -> None:
        pair = self._resolve_highlight_pair()
        if pair is None or self._orig_data is None or self._disp_data is None:
            self._sc_highlight.setData(x=[], y=[])
            self._connector_highlight.setData(x=[], y=[])
            return
        # Ring both of the flash's markers; one with no reading has only the
        # Original marker and no connector.
        xs: list[float] = []
        ys: list[float] = []
        for orig in (True, False):
            data = self._orig_data if orig else self._disp_data
            for frame in self._pair_frames(pair, orig=orig):
                xs.append(float(frame))
                ys.append(float(data[frame - self._in_point]))
        self._sc_highlight.setData(x=xs, y=ys)
        if pair.has_reading:
            self._connector_highlight.setData(
                x=[pair.original.frame, pair.display.frame],
                y=[self._connector_y_level, self._connector_y_level],
            )
        else:
            self._connector_highlight.setData(x=[], y=[])

    def _apply_pan_drag(self, dx_px: float) -> None:
        """dx_px: horizontal mouse movement in screen pixels since the drag
        started. Dragging right (positive dx_px) reveals earlier frames, as
        if grabbing and pulling the plotted content along with the cursor."""
        px_data, _ = self._vb.viewPixelSize()
        delta = -dx_px * px_data
        start0, end0 = self._pan_drag_start_range
        self.set_visible_range(*pan_range(start0, end0, delta, self._range_lo, self._range_hi))

    # --------------------------------------------------------------- internals

    def _rebuild(self) -> None:
        """Build the measurements from the kept flashes and the current edits,
        and redraw. Runs after detection (set_data) and after every change of
        the edits (set_manual_edits); it never detects."""
        analysis = build(
            self._flashes, self._in_point, self._n,
            edits=self._manual_edits,
            # What the edits were last bound to: the previous build's detected
            # frames, or nothing on the first build after clear_data.
            prev_detected=self._analysis.detected,
            dropped_gaps=self._dropped_gaps,
            lost_original=self._lost_original,
            lost_display=self._lost_display,
        )
        self._analysis = analysis
        self._detected_anchors = {key: set(frames) for key, frames in analysis.detected.items()}
        edits = list(analysis.edits)
        if edits != self._manual_edits:
            self._manual_edits = edits
            # Before pairs_updated, so that signal's handlers in MainWindow,
            # which read ManualEditController's list, never see one that
            # disagrees with the measurements they are about to read.
            self.manual_edits_rebound.emit(list(edits))
        self._rise_pairs = analysis.of(_RISING)
        self._fall_pairs = analysis.of(_FALLING)

        self._populate_transitions()
        self._apply_polarity()

    def _manual_frames(self, series: _Series) -> set[int]:
        return {point.frame for point in series.points(self) if point.manual}

    def _no_reading_frames(self, direction: _Direction) -> list[int]:
        """The Original frames of this polarity's flashes with no confident
        reading, ascending."""
        return sorted({m.original.frame for m in direction.pairs(self) if not m.has_reading})

    def _deleted_targets(self) -> list[tuple[EditTarget, int]]:
        """(target, frame to draw at) for every flash the user has deleted
        that the detector found. An edit whose frame isn't among the detected
        ones is dormant — its transition isn't being detected at all right
        now — and drawing a cross for it would claim something was removed
        that was never there. Only an Original edit deletes."""
        out: list[tuple[EditTarget, int]] = []
        for edit in self._manual_edits:
            if not edit.deleted or edit.roi != _ORIGINAL or edit.placed:
                continue
            if edit.anchor_frame not in self._detected_anchors.get(
                (edit.roi, edit.polarity), ()
            ):
                continue
            frame = edit.anchor_frame if edit.first_frame is None else edit.first_frame
            out.append((
                EditTarget(edit.roi, edit.polarity, edit.anchor_frame, "first"),
                frame,
            ))
        return out

    def _visible_deleted(self) -> list[tuple[EditTarget, int, np.ndarray]]:
        """(target, draw frame, that signal's brightness array) for every
        deleted transition whose × is on the graph: in a visible polarity and
        at a frame inside the analysed range. Drawing, hit-testing and the
        click-to-select index all read this one list, so a × is selectable
        exactly when it is drawn.

        The range check matters because the draw frame can be a pinned
        first_frame from before the in/out range was changed, which has no
        brightness sample to sit on."""
        out: list[tuple[EditTarget, int, np.ndarray]] = []
        for target, frame in self._deleted_targets():
            if not self._shows(target.polarity):
                continue
            data = self._data_for(target.roi)
            if data is None or not (0 <= frame - self._in_point < len(data)):
                continue
            out.append((target, frame, data))
        return out

    def _populate_deleted(self) -> None:
        xs: list[float] = []
        ys: list[float] = []
        for _, frame, data in self._visible_deleted():
            xs.append(float(frame))
            ys.append(float(data[frame - self._in_point]))
        self._sc_deleted.setData(x=xs, y=ys)

    def _populate_transitions(
        self,
        rise_excluded: frozenset[int] = frozenset(),
        fall_excluded: frozenset[int] = frozenset(),
    ) -> None:
        """Draw every transition marker. Shared by _rebuild and
        set_excluded_pairs so the two can never disagree about what is on
        screen.

        The two excluded sets stay separate rather than being unioned: a
        rising flash's Display marker can sit on the very frame the following
        falling flash's marker does, and excluding one must not mute the
        other's marker."""
        excluded = {_RISING: rise_excluded, _FALLING: fall_excluded}
        for s in _SERIES:
            if s.data(self) is None:
                s.triangles(self).setData(x=[], y=[])
                continue
            self._populate(
                s.frames(self), s.data(self), s.triangles(self), s.brush,
                excluded[s.polarity], self._manual_frames(s),
            )
        self._populate_deleted()

    def _apply_polarity(self) -> None:
        for s in _SERIES:
            s.triangles(self).setVisible(self._shows(s.polarity))
        for d in _DIRECTIONS:
            d.unmatched_item(self).setVisible(self._shows(d.polarity))
        # One item carries the × of both polarities, so it is filtered by
        # redrawing rather than by visibility. Without this a Direction change
        # left the × of a now-hidden polarity on screen until the next rebuild.
        self._populate_deleted()

        # Both lists are sets first, so the order the series are visited in
        # does not matter here.
        self._transition_frames = sorted({
            f for s in self._visible_series() for f in s.frames(self)
        })
        self._unmatched_frames = sorted({
            f for d in self._visible_directions() for f in self._no_reading_frames(d)
        })

        # Both polarities' overlays are refilled whatever the filter says; the
        # hidden one is simply not visible.
        for d in _DIRECTIONS:
            self._populate_unmatched(d)

        active_pairs = self._active_pairs()
        self._update_connectors(active_pairs)

        # Each marker frame of a flash maps back to it, so hovering or seeking
        # to either of its markers resolves to the same flash.
        self._frame_to_pair = {}
        self._orig_marker_frames = set()
        # A flash with no reading is not in the map: its Original marker is
        # walked by the Unmatched buttons instead, and it has no second marker
        # or connector to highlight.
        for m in active_pairs:
            if not m.has_reading:
                continue
            self._frame_to_pair[m.original.frame] = m
            self._orig_marker_frames.add(m.original.frame)
        for m in active_pairs:
            # An Original marker keeps a frame it shares with another flash's
            # Display marker: the Original is where a flash starts.
            if m.has_reading and m.display.frame not in self._orig_marker_frames:
                self._frame_to_pair[m.display.frame] = m
        self._rebuild_marker_index()
        self._update_marker_highlight()
        self._update_selection_marker()
        self._update_playhead_pair_signal()

        self.pairs_updated.emit()

    def _rebuild_marker_index(self) -> None:
        """frame -> the markers drawn there, for click-to-select.

        The visit order below fixes the tie-break when two markers land on the
        same frame: original before display, rising before falling. It has to
        be deterministic rather than merely sensible — clicking the same pixel
        twice must select the same thing."""
        index: dict[int, list[EditTarget]] = {}

        def add(frame: int, target: EditTarget) -> None:
            index.setdefault(frame, []).append(target)

        # Canonical series order: original before display, and rising before
        # falling within a signal.
        for s in self._visible_series():
            for point, target in s.targets(self):
                add(point.frame, target)

        for target, frame, _ in self._visible_deleted():
            add(frame, target)

        self._frame_to_markers = index

    def _pair_frames(self, pair: Measurement, *, orig: bool) -> list[int]:
        """One end of a flash's marker frames: one frame, or none for the
        Display end of a flash with no reading."""
        frame = pair.original.frame if orig else pair.display.frame
        return [] if frame is None else [frame]

    def _update_playhead_pair_signal(self) -> None:
        pair = self._frame_to_pair.get(self._current_frame) if self._current_frame is not None else None
        if pair is not self._last_playhead_pair:
            self._last_playhead_pair = pair
            self.playhead_pair_changed.emit(pair)

    def _populate(
        self,
        frame_list: list[int],
        data: np.ndarray,
        item: pg.ScatterPlotItem,
        normal_brush: tuple[int, int, int] | None = None,
        excluded_frames: frozenset[int] = frozenset(),
        manual_frames: set[int] | frozenset[int] = frozenset(),
    ) -> None:
        if not frame_list:
            item.setData(x=[], y=[])
            return
        y = [float(data[f - self._in_point]) for f in frame_list]
        kwargs = {}
        if excluded_frames:
            kwargs["brush"] = [
                pg.mkBrush(_MUTED_MARKER if f in excluded_frames else normal_brush)
                for f in frame_list
            ]
        # Per-point pens, same mechanism as the per-point brushes above. The
        # other points get an explicit empty pen rather than being left out,
        # because a list has to cover every point.
        if manual_frames:
            kwargs["pen"] = [
                pg.mkPen(_MANUAL_OUTLINE, width=1.5) if f in manual_frames else pg.mkPen(None)
                for f in frame_list
            ]
        # Omitting brush=/pen= entirely falls back to the item's own
        # construction-time defaults, which is how a rebuild implicitly resets
        # excluded and manual styling.
        item.setData(x=frame_list, y=y, **kwargs)

    def _populate_unmatched(self, direction: _Direction) -> None:
        """Fill one polarity's red overlay: the Original marker of every flash
        of that polarity with no confident reading. The red sits exactly on
        top of the triangle."""
        item = direction.unmatched_item(self)
        data = self._orig_data
        xs: list[float] = []
        ys: list[float] = []
        if data is not None:
            for f in self._no_reading_frames(direction):
                xs.append(float(f))
                ys.append(float(data[f - self._in_point]))
        item.setData(x=xs, y=ys)

    def _update_connectors(
        self, pairs: list[Measurement], excluded_idx: frozenset[int] = frozenset()
    ) -> None:
        rng = self._ydata_max - self._ydata_min
        self._connector_y_level = self._ydata_max + rng * 0.06
        y_level = self._connector_y_level
        xs: list[float] = []
        ys: list[float] = []
        exc_xs: list[float] = []
        exc_ys: list[float] = []
        for i, p in enumerate(pairs):
            if not p.has_reading:
                continue   # nothing to connect to
            tx, ty = (exc_xs, exc_ys) if i in excluded_idx else (xs, ys)
            tx += [float(p.original.frame), float(p.display.frame), float("nan")]
            ty += [y_level, y_level, float("nan")]
        self._pair_connectors.setData(x=xs, y=ys)
        self._connector_excluded.setData(x=exc_xs, y=exc_ys)

    def set_excluded_pairs(self, rise_excluded_idx: set[int], fall_excluded_idx: set[int]) -> None:
        """Pure rendering hint: mute markers/connectors for manually-excluded
        pairs. The sets belong to the two ResultsPanels; MainWindow passes
        them on (_push_exclusions_to_graph), sometimes from inside a panel's
        itemChanged handler.

        Must NOT emit pairs_updated. MainWindow's handler for that signal
        rebuilds both results tables, which that itemChanged handler must
        never cause, and then calls this method again."""
        self._rise_excluded_idx = set(rise_excluded_idx)
        self._fall_excluded_idx = set(fall_excluded_idx)

        # Mute both markers of an excluded flash.
        def excluded_frames(idx_set: set[int], pairs: list[Measurement]) -> frozenset[int]:
            return frozenset(
                f
                for i in idx_set if i < len(pairs)
                for orig in (True, False)
                for f in self._pair_frames(pairs[i], orig=orig)
            )

        self._populate_transitions(
            excluded_frames(self._rise_excluded_idx, self._rise_pairs),
            excluded_frames(self._fall_excluded_idx, self._fall_pairs),
        )

        # The same list _active_pairs builds, with each polarity's excluded
        # indices shifted to where its pairs start in it.
        active_pairs: list[Measurement] = []
        active_excluded: set[int] = set()
        for d in self._visible_directions():
            base, pairs = len(active_pairs), d.pairs(self)
            active_pairs.extend(pairs)
            active_excluded |= {base + i for i in d.excluded_idx(self) if i < len(pairs)}
        self._update_connectors(active_pairs, active_excluded)
