"""
Manual transition editing: the user's placement overrides the detector's.

Pure Python, no NumPy and no Qt — usable from the GUI and from tests alike.

The detector (core/detect_v1.py) makes a first pass and the user corrects it
by eye. This module is what "corrected by eye" means to the rest of the code:
the record of one correction (`ManualEdit`), what the UI's selection points at
(`EditTarget`), and how a correction finds its transition again in a new
detection (`rebind`).

A user decision is authoritative. It outranks any automatic value, because an
edit is bound to a TRANSITION rather than to a position in a list.

An edit does one of three things, and core.analysis.build applies them to the
detector's flashes without running the detector again:

- it moves a point: the frame an Original or Display marker is reported at
  (`place`);
- it deletes a flash, through its Original transition, which removes the
  flash from the results;
- it places a Display point on a flash the detector gave no reading for
  (`placed_edit`). There is no Display frame of the detector's to bind such
  an edit to, so it is bound to the flash: its `anchor_frame` is the flash's
  Original frame as detected, and `placed` says so.

The frame the detector found (the edit's `anchor_frame`) never changes when a
point is moved, so moving a marker changes the reported milliseconds and
nothing else.
"""

from collections.abc import Iterable
from dataclasses import dataclass, replace

# How far a transition's detected frame ("anchor") may move between detection
# runs and still be recognised as the same physical transition. A new Analyze
# of the same clip with a different range or slightly different ROIs can move
# it by a frame or two; edits read from a 0.2.x sidecar were bound to that
# detector's frame, which lies within a few frames of this one's. The window
# alone does not stop an edit reaching a different transition that lies within
# it; `rebind` does that by matching the previous pass's anchors to the new
# ones (see its docstring).
REBIND_WINDOW_FRAMES = 5

@dataclass(frozen=True)
class EditTarget:
    """One marker — what the UI's selection points at, and the finest thing
    the user can move.

    Deliberately addresses a transition by `anchor_frame` (the frame the
    detector found) rather than by the frame its marker currently sits on:
    nudging changes where the marker is drawn, and a selection that lost track
    of its transition the moment it moved would be unusable.

    `which` is always "first": detector v1 reports one point per transition.
    The field stays because the 0.2.x detector had a second, "full".
    """

    roi: str          # "original" | "display"
    polarity: str     # "rising" | "falling"
    anchor_frame: int
    which: str = "first"
    # A Display point the user placed on a flash the detector gave no reading
    # for. The detector has no Display frame for it, so `anchor_frame` is the
    # flash's Original frame as detected (as in ManualEdit).
    placed: bool = False

    @property
    def transition(self) -> tuple[str, str, int]:
        """Identity of the transition, ignoring which end is selected. A
        placed Display point shares its numbers with nothing else only
        together with `placed`; compare whole targets to tell one apart."""
        return (self.roi, self.polarity, self.anchor_frame)


@dataclass(frozen=True)
class ManualEdit:
    """One user decision about one transition.

    `anchor_frame` is in absolute video frames and is the edit's identity: it is
    re-resolved against each detection run by `rebind`, not stored once and
    trusted forever.

    `first_frame` is the point the user placed, None until they move it.
    `full_frame` is written equal to it (see `place`) and not read: the 0.2.x
    detector had a second point per transition, and the record keeps its shape
    so a sidecar from either version reads the same way.

    `placed` marks a Display point put on a flash the detector gave no reading
    for. Its `roi` is "display", its `first_frame` is the placed frame, and
    its `anchor_frame` is the flash's ORIGINAL frame as detected, because the
    flash has no detected Display frame to be known by. It is re-resolved
    against the Original anchors, so it follows its flash the way an Original
    edit does, and it keeps governing the flash's Display point if a later
    detection finds a reading there.
    """

    roi: str                          # "original" | "display"
    polarity: str                     # "rising" | "falling"
    anchor_frame: int
    first_frame: int | None = None
    full_frame: int | None = None
    deleted: bool = False
    placed: bool = False

    @property
    def is_noop(self) -> bool:
        """An edit that no longer says anything, and can be dropped."""
        return self.first_frame is None and self.full_frame is None and not self.deleted

    @property
    def moves_frames(self) -> bool:
        return self.first_frame is not None or self.full_frame is not None


def _clamp(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, value))


def rebind(
    edits: list[ManualEdit],
    rise_anchors: list[int],
    fall_anchors: list[int],
    roi: str,
    window: int = REBIND_WINDOW_FRAMES,
    prev_rise_anchors: Iterable[int] | None = None,
    prev_fall_anchors: Iterable[int] | None = None,
    *,
    placed: bool = False,
) -> list[ManualEdit]:
    """Re-resolve one ROI's edits against a fresh set of anchors.

    `placed` chooses which of the ROI's edits are meant: the ordinary ones
    (False), or the placed Display points (True, with `roi` "display"). A
    placed point is known by its flash's Original frame, so the anchors passed
    with it, new and previous, are the Original ones. The two kinds are
    resolved in separate calls and never compete for an anchor.

    An anchor is the frame the detector reports for a transition.
    `prev_*_anchors` are the anchors the PREVIOUS detection pass found for this
    ROI, before deletions were applied. They are what lets an edit follow its
    own transition instead of whichever anchor happens to be nearest: every
    previously detected anchor claims a new anchor, whether or not it carries an
    edit, and an edit goes wherever its own anchor went. Without them, an edit
    whose transition stopped being detected would take the anchor of the
    neighbouring transition a few frames away and stay there, so a deletion made
    on a false read would end up deleting the real transition beside it.

    The claimants for the new anchors of one polarity are:

    - every previously detected anchor, edited or not;
    - every edit whose `anchor_frame` was not among them (a dormant edit: its
      transition was not detected last pass).

    Claimants take anchors one-to-one, nearest first, within `window`. At equal
    distance a previously detected anchor outranks a dormant edit, then the
    lower anchor frame wins, then the lower claimant frame, so the result does
    not depend on the order the user happened to make the edits in. An anchor
    taken by an unedited predecessor is therefore not available to a dormant
    edit.

    An edit on a previously detected anchor has its `anchor_frame` rewritten to
    whatever that anchor claimed, so a series of analyses tracks the transition
    instead of accumulating distance from it until it falls out of the window. A dormant edit is rewritten to the anchor it claimed itself.

    An edit that ends up with no anchor is left **dormant, not discarded**: its
    transition is not currently being detected, but an analysis that finds it
    again must bring the user's decision back rather than silently losing it. Edits belonging to the other ROI pass through untouched.

    With no previous anchors (the first pass after a clip is loaded) every edit
    is a dormant claimant and the match is by proximity alone.
    """
    result = list(edits)
    for polarity, anchors, prev in (
        ("rising", rise_anchors, prev_rise_anchors),
        ("falling", fall_anchors, prev_fall_anchors),
    ):
        indices = [
            i for i, e in enumerate(edits)
            if e.roi == roi and e.polarity == polarity and e.placed == placed
        ]
        if not indices:
            continue
        prev_set = set(prev) if prev is not None else set()
        # A claimant is (rank, frame, edit index): rank 0 for a previously
        # detected anchor (edit index -1, the edits on it are looked up after
        # the match), rank 1 for a dormant edit.
        claimants = [(0, p, -1) for p in sorted(prev_set)]
        claimants += [
            (1, edits[i].anchor_frame, i)
            for i in indices
            if edits[i].anchor_frame not in prev_set
        ]
        # (distance, rank, anchor, claimant frame, edit index) sorts into
        # exactly the priority described above.
        candidates = sorted(
            (abs(a - frame), rank, a, frame, i)
            for rank, frame, i in claimants
            for a in anchors
            if abs(a - frame) <= window
        )
        claimed_anchors: set[int] = set()
        claimed: set[tuple[int, int, int]] = set()
        moved_prev: dict[int, int] = {}
        for _, rank, anchor, frame, i in candidates:
            if anchor in claimed_anchors or (rank, frame, i) in claimed:
                continue
            claimed_anchors.add(anchor)
            claimed.add((rank, frame, i))
            if rank == 0:
                moved_prev[frame] = anchor
            elif anchor != frame:
                result[i] = replace(edits[i], anchor_frame=anchor)
        for i in indices:
            target = moved_prev.get(edits[i].anchor_frame)
            if target is not None and target != edits[i].anchor_frame:
                result[i] = replace(edits[i], anchor_frame=target)
    return result


def place(edit: ManualEdit, value: int, lo: int, hi: int) -> ManualEdit:
    """Put a transition's point at frame `value`, limited to the analysed
    range [lo, hi]. The single mutator behind the nudge keys and
    Set-to-playhead under detector v1, which reports one point per marker.

    `first_frame` is the point. `full_frame` is written equal to it, so the
    record keeps the shape 0.2.x sidecars have, and is not read back. Placing
    a point also un-deletes the transition."""
    frame = _clamp(value, lo, hi)
    return replace(edit, first_frame=frame, full_frame=frame, deleted=False)


def placed_edit(polarity: str, source_anchor: int, frame: int) -> ManualEdit:
    """The edit that places a Display point at `frame` on the flash whose
    Original transition the detector found at `source_anchor`. The caller
    checks the frame against the flash's limits
    (core.analysis.placement_range)."""
    return ManualEdit(
        "display", polarity, source_anchor,
        first_frame=frame, full_frame=frame, placed=True,
    )


def find_edit(
    edits: list[ManualEdit], roi: str, polarity: str, anchor_frame: int
) -> ManualEdit | None:
    """The ordinary edit on the transition the detector found at
    `anchor_frame`. A placed Display point is not one (see `find_placed`): its
    anchor is an Original frame."""
    for edit in edits:
        if (
            edit.roi == roi
            and edit.polarity == polarity
            and edit.anchor_frame == anchor_frame
            and not edit.placed
        ):
            return edit
    return None


def find_placed(
    edits: list[ManualEdit], polarity: str, source_anchor: int
) -> ManualEdit | None:
    """The placed Display point of the flash whose Original transition the
    detector found at `source_anchor`."""
    for edit in edits:
        if (
            edit.placed
            and edit.roi == "display"
            and edit.polarity == polarity
            and edit.anchor_frame == source_anchor
        ):
            return edit
    return None


def upsert(edits: list[ManualEdit], edit: ManualEdit) -> list[ManualEdit]:
    """Replace the edit for `edit`'s transition, or append it. An edit that has
    become a no-op is dropped rather than stored, so "is this transition edited"
    stays a question about the list's contents."""
    out = [
        e
        for e in edits
        if not (
            e.roi == edit.roi
            and e.polarity == edit.polarity
            and e.anchor_frame == edit.anchor_frame
            and e.placed == edit.placed
        )
    ]
    if not edit.is_noop:
        out.append(edit)
    return out
