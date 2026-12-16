"""
Colours that more than one ui module draws with. Each has one definition here,
as an (r, g, b) tuple; `css()` gives the "#rrggbb" form for style sheets, so the
two spellings of a colour cannot drift apart.

A colour used by a single module stays in that module.
"""

RGB = tuple[int, int, int]


def css(rgb: RGB) -> str:
    """'#rrggbb' for a style sheet or a QColor(str)."""
    return "#%02x%02x%02x" % rgb


# The two signals: graph traces, ROI rectangles, brightness read-outs.
ORIGINAL: RGB = (0, 230, 0)     # green
DISPLAY: RGB = (255, 160, 0)    # amber

# The playhead, on the timeline and on the graph.
PLAYHEAD: RGB = (255, 204, 0)

# A measurement that failed a quality check: the marker outline on the graph,
# the warning glyph in the results table, the quality banner and warning
# messages.
WARNING: RGB = (230, 90, 230)

# The marker being edited: the graph's selection ring and the active end in the
# Transition Editing panel.
SELECTION: RGB = (0, 210, 255)

# A marker placed by hand: its outline on the graph, the edited value in the
# Transition Editing panel, the pencil glyph in the results table.
MANUAL: RGB = (255, 255, 255)
