"""
ManualEditController — applies the user's corrections to transitions.

It owns the authoritative list of manual edits (core.manual), which is what the
sidecar persists. Each editing action reads the graph's selection, builds the
new list, pushes it to the graph (which rebuilds the measurements from the
flashes it already detected) and refreshes the TransitionEditPanel. The graph
re-binds the edits onto the detector's frames on every rebuild and hands the
updated list back through `manual_edits_rebound`, which is stored and never
pushed back (see DESIGN.md, "Identity").

A marker is one point. Nudge, Set to playhead and Reset work on Original and
Display markers alike; Delete works on an Original marker and removes its
flash from the results.

A flash the detector gave no reading for has no Display marker. Place Display
point gives it one at the playhead (`place_display`), between the flash's
Original frame and the source's next transition. The placed marker is then
moved like any other, within the same limits, and Reset removes it.

The controller talks to the graph and the edit panel directly. Everything else
it needs from the window goes out as a signal: a message for the message line,
a frame for the playhead to move to, and the fact that the edits changed (so
the window can schedule a sidecar save). The playhead position comes in as the
argument of `place_selected`; the Discard-all confirmation dialog stays with
the window, which then calls `reset_all`.
"""

from dataclasses import replace

from PyQt6.QtCore import QObject, pyqtSignal

from core.analysis import Measurement, display_edit, placement_range
from core.manual import (EditTarget, ManualEdit, find_edit, find_placed, place,
                         placed_edit, upsert)
from ui.edit_panel import SelectionInfo, polarity_label, roi_label

# Posted when a move is asked of a deleted flash, which has no marker to move.
DELETED_MESSAGE = "That transition is deleted. Restore it before moving it."
# Posted when Delete is pressed on a Display marker.
DISPLAY_DELETE_MESSAGE = (
    "A Display marker cannot be deleted. Move it to the right frame, or tick "
    "Exclude on its row to leave it out of the statistics."
)
# Posted when Place Display point is asked for without a flash it applies to.
NOTHING_TO_PLACE_MESSAGE = (
    "Select a flash with no reading first (click its row or its Original "
    "marker), then place its Display point."
)


class ManualEditController(QObject):
    # A user action replaced the edit list. Not emitted for load() or for a
    # rebind coming back from the graph.
    edits_changed = pyqtSignal()
    # Text for the message line: feedback for the action just taken.
    message = pyqtSignal(str)
    # The playhead should move here, to show the frame just decided on.
    frame_requested = pyqtSignal(int)

    def __init__(self, graph, panel, parent=None):
        super().__init__(parent)
        self._graph = graph
        self._panel = panel
        self.edits: list[ManualEdit] = []

        graph.selection_changed.connect(lambda _target: self.refresh_panel())
        # Store-only, deliberately: see _on_rebound.
        graph.manual_edits_rebound.connect(self._on_rebound)
        panel.nudge_requested.connect(self.nudge_selected)
        panel.delete_toggled.connect(self.delete_selected)
        panel.reset_requested.connect(self.reset_selected)

    # ------------------------------------------------------------ the list

    def load(self, edits: list[ManualEdit]) -> None:
        """Replace the list with one read from a sidecar (or with nothing, for
        a new clip). Not a user action: no message, no edits_changed."""
        self.edits = list(edits)
        self._graph.set_manual_edits(self.edits)

    def _set_edits(self, edits: list[ManualEdit], message: str | None = None) -> None:
        """The one place a user action replaces the edit list. Pushing to the
        graph rebuilds the measurements, which emits pairs_updated and
        refreshes everything downstream of it. Detection is not run again."""
        self.edits = list(edits)
        self._graph.set_manual_edits(self.edits)
        self.refresh_panel()
        self.edits_changed.emit()
        if message:
            self.message.emit(message)

    def _on_rebound(self, edits) -> None:
        """A rebuild re-bound the edits onto the detector's frames. STORE
        ONLY — pushing them back would re-enter the rebuild that produced
        them."""
        self.edits = list(edits)

    # ----------------------------------------------------------- the panel

    def refresh_panel(self) -> None:
        self._panel.show_selection(self.selection_info(), len(self.edits))

    def selection_info(self) -> SelectionInfo | None:
        graph = self._graph
        target = graph.selection()
        if target is None:
            return None
        deleted = graph.is_deleted(target)
        edit = self._find_edit(target)
        measurement = graph.measurement_for(target)
        point = graph.point_for(target)
        if point is not None:
            frame = point.frame
        else:
            # A deleted flash has no point; its × is drawn where the user last
            # put the marker, or where the detector found it, and the panel
            # has to agree with the ring rather than go blank.
            frame = target.anchor_frame if edit is None or edit.first_frame is None else edit.first_frame
        position, total = graph.transition_position(target)
        return SelectionInfo(
            roi=target.roi,
            polarity=target.polarity,
            frame=frame,
            # A placed point's anchor is its flash's Original frame, not a
            # frame the detector gave this marker.
            auto=None if target.placed else target.anchor_frame,
            deleted=deleted,
            has_edit=edit is not None,
            position=position,
            total=total,
            edit_count=len(self.edits),
            can_place=measurement is not None and not measurement.has_reading,
        )

    # ---------------------------------------------------------- the actions

    def _require_selection(self) -> EditTarget | None:
        target = self._graph.selection()
        if target is None:
            self.message.emit(
                "Select a transition marker first — click one, or press ↑/↓"
            )
        return target

    def _find_edit(self, target: EditTarget) -> ManualEdit | None:
        """The edit that decides where `target`'s marker is. For a Display
        marker that is the placed point of its flash when there is one, which
        can also sit on a marker the detector has a frame for (the detector
        found a reading in a later Analyze)."""
        if target.placed:
            return find_placed(self.edits, target.polarity, target.anchor_frame)
        if target.roi == "display":
            measurement = self._graph.measurement_for(target)
            if measurement is not None:
                return display_edit(self.edits, measurement)
        return find_edit(
            self.edits, target.roi, target.polarity, target.anchor_frame)

    def _edit_for(self, target: EditTarget) -> ManualEdit:
        """This marker's edit, or a fresh empty one to build on."""
        return self._find_edit(target) or ManualEdit(
            target.roi, target.polarity, target.anchor_frame, placed=target.placed)

    def _placement_problem(self, measurement: Measurement, value: int) -> str | None:
        """Why a Display point cannot be at frame `value` on this flash, or
        None when it can."""
        graph = self._graph
        range_end = graph.analysis_bounds()[1]
        first, last = placement_range(
            graph.analysis().measurements, measurement, range_end)
        if value < first:
            return (
                f"A Display point has to be after its flash's Original frame "
                f"({first - 1}); frame {value} is not."
            )
        if value > last:
            if last < range_end:
                return (
                    "A Display point has to be before the source's next "
                    f"transition (frame {last + 1}); frame {value} is not."
                )
            return (
                "A Display point has to be inside the analysed range, which "
                f"ends at frame {range_end}; frame {value} is not."
            )
        return None

    def place_display(self, value: int) -> None:
        """Give the selected flash, which has no reading, a Display point at
        frame `value` (Place Display point / P pass the playhead frame). The
        new marker becomes the selection, so the nudge keys move it."""
        graph = self._graph
        target = graph.selection()
        measurement = None if target is None else graph.measurement_for(target)
        if measurement is None or measurement.has_reading:
            self.message.emit(NOTHING_TO_PLACE_MESSAGE)
            return
        problem = self._placement_problem(measurement, value)
        if problem is not None:
            self.message.emit(problem)
            return
        polarity, source = measurement.polarity, measurement.original.auto
        self._set_edits(upsert(self.edits, placed_edit(polarity, source, value)))
        graph.set_selection(EditTarget("display", polarity, source, "first", placed=True))
        self.message.emit(
            f"Placed the Display {polarity_label(polarity)} point at frame {value}"
        )

    def place_selected(self, value: int) -> None:
        """Move the selected marker to frame `value` (M / Set to Playhead pass
        the playhead frame)."""
        target = self._require_selection()
        if target is None:
            return
        graph = self._graph
        point = graph.point_for(target)
        if point is None:
            self.message.emit(DELETED_MESSAGE)
            return
        if target.placed:
            # A placed point stays between its flash and the next one.
            measurement = graph.measurement_for(target)
            problem = (
                None if measurement is None
                else self._placement_problem(measurement, value)
            )
            if problem is not None:
                self.message.emit(problem)
                return
        lo, hi = graph.analysis_bounds()
        self._set_edits(
            upsert(self.edits, place(self._edit_for(target), value, lo, hi))
        )
        after = graph.point_for(target)
        if after is None:
            return
        # The playhead follows the marker: the whole point of the loop is to
        # look at the frame you just decided on.
        self.frame_requested.emit(after.frame)
        self.message.emit(
            f"{roi_label(target.roi)} {polarity_label(target.polarity)} "
            f"first-light {point.frame} → {after.frame}"
        )

    def nudge_selected(self, delta: int) -> None:
        target = self._require_selection()
        if target is None:
            return
        point = self._graph.point_for(target)
        if point is None:
            self.message.emit(DELETED_MESSAGE)
            return
        self.place_selected(point.frame + delta)

    def delete_selected(self) -> None:
        target = self._require_selection()
        if target is None:
            return
        if target.roi != "original":
            # A flash is deleted through its source transition. A Display
            # reading the user does not trust is moved or excluded instead.
            self.message.emit(DISPLAY_DELETE_MESSAGE)
            return
        edit = self._edit_for(target)
        restoring = edit.deleted
        label = f"{roi_label(target.roi)} {polarity_label(target.polarity)} transition"
        self._set_edits(
            upsert(self.edits, replace(edit, deleted=not restoring)),
            f"Restored {label}" if restoring
            else f"Deleted {label} — its flash is left out of the results",
        )

    def reset_selected(self) -> None:
        target = self._require_selection()
        if target is None:
            return
        edit = self._find_edit(target)
        if edit is None:
            return
        remaining = [e for e in self.edits if e != edit]
        if target.placed:
            # The marker goes with the edit. The selection moves to the
            # flash's Original marker, from where it can be placed again, and
            # the playhead stays on the frame the user was looking at.
            self._set_edits(
                remaining,
                "Removed the placed Display point; the flash has no reading again",
            )
            self._graph.set_selection(
                EditTarget("original", target.polarity, target.anchor_frame, "first"))
            return
        self._set_edits(remaining, "Restored the measured transition")
        self._show_selected_marker()

    def reset_all(self) -> None:
        count = len(self.edits)
        if not count:
            return
        self._set_edits(
            [], f"Discarded {count} manual edit" + ("" if count == 1 else "s")
        )

    def _show_selected_marker(self) -> None:
        selected = self._graph.selection()
        if selected is None:
            return  # the transition went away under us; nothing to look at
        frame = self._graph.marker_frame(selected)
        if frame is not None:
            self.frame_requested.emit(frame)
