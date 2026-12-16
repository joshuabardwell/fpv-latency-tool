"""
ManualEditController — applies the user's corrections to transitions.

It owns the authoritative list of manual edits (core.manual), which is what the
sidecar persists. Each editing action reads the graph's selection, builds the
new list, pushes it to the graph (which re-runs the pipeline) and refreshes the
TransitionEditPanel. The graph re-resolves the edits onto moved anchors on
every redetect and hands the updated list back through `manual_edits_rebound`,
which is stored and never pushed back (see DESIGN.md, "Identity").

The controller talks to the graph and the edit panel directly. Everything else
it needs from the window goes out as a signal: a message for the message line,
a frame for the playhead to move to, and the fact that the edits changed (so
the window can schedule a sidecar save). The playhead position comes in as the
argument of `place_selected`; the Discard-all confirmation dialog stays with
the window, which then calls `reset_all`.
"""

from dataclasses import replace

from PyQt6.QtCore import QObject, pyqtSignal

from core.manual import EditTarget, ManualEdit, find_edit, set_frame, upsert
from ui.edit_panel import SelectionInfo, polarity_label, roi_label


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
        graph re-runs the pipeline, which emits pairs_updated and refreshes
        everything downstream of it."""
        self.edits = list(edits)
        self._graph.set_manual_edits(self.edits)
        self.refresh_panel()
        self.edits_changed.emit()
        if message:
            self.message.emit(message)

    def _on_rebound(self, edits) -> None:
        """A redetect re-resolved the edits onto moved anchors. STORE ONLY —
        pushing them back would re-enter the redetect that produced them."""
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
        edit = find_edit(
            self.edits, target.roi, target.polarity, target.anchor_frame
        )
        frames = graph.resolved_frames(target)
        if frames is None:
            # No edge: either the transition was deleted (its anchor is dropped
            # before characterization runs) or it could not be characterized at
            # all. Either way the marker is drawn at the anchor, and the panel
            # has to agree with the ring rather than go blank.
            first = target.anchor_frame if edit is None or edit.first_frame is None else edit.first_frame
            full = first if edit is None or edit.full_frame is None else edit.full_frame
            frames = (first, full)
        auto_first, auto_full = graph.auto_frames(target) or (None, None)
        position, total = graph.transition_position(target)
        return SelectionInfo(
            roi=target.roi,
            polarity=target.polarity,
            which=target.which,
            first_frame=frames[0],
            full_frame=frames[1],
            auto_first=auto_first,
            auto_full=auto_full,
            deleted=deleted,
            has_edit=edit is not None,
            position=position,
            total=total,
            edit_count=len(self.edits),
        )

    # ---------------------------------------------------------- the actions

    def _require_selection(self) -> EditTarget | None:
        target = self._graph.selection()
        if target is None:
            self.message.emit(
                "Select a transition marker first — click one, or press ↑/↓"
            )
        return target

    def _edit_for(self, target: EditTarget) -> ManualEdit:
        """This transition's edit, or a fresh empty one to build on."""
        return find_edit(
            self.edits, target.roi, target.polarity, target.anchor_frame
        ) or ManualEdit(target.roi, target.polarity, target.anchor_frame)

    def place_selected(self, value: int) -> None:
        """Move the selected end to frame `value` (M / Set to Playhead pass the
        playhead frame)."""
        target = self._require_selection()
        if target is None:
            return
        graph = self._graph
        edge = graph.edge_for(target)
        if edge is None:
            self.message.emit(
                "That transition has no measured extent, so there is nothing to move."
            )
            return
        lo, hi = graph.analysis_bounds()
        before = graph.resolved_frames(target)
        self._set_edits(
            upsert(self.edits, set_frame(self._edit_for(target), edge, target.which, value, lo, hi))
        )
        after = graph.resolved_frames(target)
        if after is None:
            return
        moved = after[0] if target.which == "first" else after[1]
        # The playhead follows the marker: the whole point of the loop is to
        # look at the frame you just decided on.
        self.frame_requested.emit(moved)
        idx = 0 if target.which == "first" else 1
        name = "first-light" if idx == 0 else "fully-lit"
        other = "fully-lit" if idx == 0 else "first-light"
        was = before[idx] if before is not None else moved
        # Say so when the push carried the other end along, or it would move
        # invisibly — the two can share a frame, where the graph draws only one
        # marker (see core.manual.set_frame).
        detail = (
            f" (pushed {other} to {after[1 - idx]})"
            if before is not None and before[1 - idx] != after[1 - idx]
            else ""
        )
        self.message.emit(
            f"{roi_label(target.roi)} {polarity_label(target.polarity)} "
            f"{name} {was} → {moved}{detail}"
        )

    def nudge_selected(self, delta: int) -> None:
        target = self._require_selection()
        if target is None:
            return
        frames = self._graph.resolved_frames(target)
        if frames is None:
            self.message.emit(
                "That transition has no measured extent, so there is nothing to move."
            )
            return
        current = frames[0] if target.which == "first" else frames[1]
        self.place_selected(current + delta)

    def select_end(self, which: str) -> None:
        """Shift+↑/↓: first-light is the earlier end, fully-lit the later one,
        so up/down map to them directly rather than toggling — pressing the same
        key twice must not walk back to where it started."""
        target = self._require_selection()
        if target is None:
            return
        if target.which != which:
            self._graph.set_selection(replace(target, which=which))
        self._show_selected_marker()

    def delete_selected(self) -> None:
        target = self._require_selection()
        if target is None:
            return
        edit = self._edit_for(target)
        restoring = edit.deleted
        label = f"{roi_label(target.roi)} {polarity_label(target.polarity)} transition"
        self._set_edits(
            upsert(self.edits, replace(edit, deleted=not restoring)),
            f"Restored {label}" if restoring
            else f"Deleted {label} — it no longer takes part in pairing",
        )

    def reset_selected(self) -> None:
        target = self._require_selection()
        if target is None:
            return
        remaining = [
            e for e in self.edits
            if (e.roi, e.polarity, e.anchor_frame) != target.transition
        ]
        if len(remaining) == len(self.edits):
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
