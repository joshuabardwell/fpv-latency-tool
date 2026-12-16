"""
What TimelineWidget and ZoomBarWidget share: the horizontal track both draw on
and the bracket-shaped handle both drag.

The two widgets are stacked and must line up pixel-for-pixel (DESIGN.md, "Graph
zoom/pan"), which they do because both take the track's left edge and width
from `track_geom` here.

The frame <-> x mapping is deliberately NOT shared. The timeline works in whole
frames and whole pixels (it rounds); the zoom bar works in fractional frames
and fractional pixels (it truncates only when painting). Putting both through
one formula would move painted pixels and hit-test results.
"""

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QPainter

MARGIN = 10      # px reserved at each end so handles don't clip the edge
HANDLE_W = 6     # width of a handle's vertical bar

COL_TRACK = QColor("#333333")    # the bare track
COL_RANGE = QColor("#1a55cc")    # the selected span: in-to-out, or the zoom window
COL_HANDLE = QColor("#dddddd")


def track_geom(width: int, height: int, track_h: int) -> tuple[int, int, int, int]:
    """(track_x, track_y, track_w, track_h) for a widget of this size: the
    track is inset by MARGIN at each end and centred vertically."""
    return MARGIN, (height - track_h) // 2, max(1, width - 2 * MARGIN), track_h


def draw_bracket_handle(
    p: QPainter,
    x: float,
    ty: float,
    th: float,
    *,
    tab: int,
    ext: int,
    opens_right: bool,
) -> None:
    """A vertical bar centred on `x`, standing `ext` px proud of the track
    above and below, with a `tab`-px tab along its top edge.

    `opens_right=True` puts the tab to the right of `x`, like "[" (a range's
    start); False puts it to the left, like "]" (a range's end).

    `x`, `ty` and `th` may be ints (timeline) or floats (zoom bar). Floats are
    truncated toward zero, as the zoom bar always did; for ints the result is
    the same as integer arithmetic because HANDLE_W is even."""
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(COL_HANDLE)
    top = int(ty - ext)
    p.drawRect(int(x - HANDLE_W / 2), top, HANDLE_W, int(th + 2 * ext))
    p.drawRect(int(x) if opens_right else int(x - tab), top, tab, ext)
