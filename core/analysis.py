"""
What an analysis reports: one Measurement per flash of the source, built from
the detector's flashes (core/detect_v1.py) and the user's manual edits
(core/manual.py).

Pure Python, no NumPy and no Qt.

Detection and editing are separate steps. `detect_v1.detect` runs once per
Analyze and its flashes are kept; `build` turns them into measurements and is
run again, on the same flashes, each time an edit changes. An edit therefore
never changes what was detected: it moves the frame a point is reported at, or
takes a flash out of the results.

A point has two frames. `auto` is where the detector put it and is the point's
identity: edits are bound to it, and `Measurement.key` is built from it, so
neither moves when the user nudges a marker. `frame` is what is reported.

All frames here are absolute video frames; the detector counts from the start
of the analysed range, and `build` adds the in point.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from core import detect_v1
from core.manual import ManualEdit, find_edit, rebind
from core.timing import W_DROPPED_FRAME, spans_dropped_frame

ORIGINAL, DISPLAY = "original", "display"
RISING, FALLING = "rising", "falling"

# A flash whose display frame the detector left empty. The measurement's
# `note` says which of the detector's reasons applied.
W_NO_READING = "no-reading"

# ROI tracking lost an ROI where it matters to this flash (see `build`).
# Only an analysis with Track ROIs on can carry it.
W_TRACKING_LOST = "tracking-lost"
# A reading is flagged when either ROI was lost on a frame from this many
# before its Original frame to its Display frame: the detector compares a
# frame with up to 6 before it (detect_v1.REFERENCE_MAX_FRAMES,
# SOURCE_REFERENCE_FRAMES), so a loss that near is inside what it read.
TRACKING_LOST_LEAD_FRAMES = 6


@dataclass(frozen=True)
class Point:
    """One end of a measurement."""

    auto: int | None      # the detector's frame (absolute); the edit identity
    frame: int | None     # the reported frame: the user's if placed, else auto
    manual: bool = False


@dataclass
class Measurement:
    """One flash: a transition of the source and the display's first change
    after it. `display.frame` is None when the detector found no confident
    reading; such a flash has no latency and takes no part in the statistics.

    The method names are the ones the 0.2.x LatencyPair had, so the results
    table and the CSV read either the same way."""

    polarity: str                  # "rising" | "falling", the source's direction
    original: Point                # frame never None
    display: Point                 # frame None = no confident reading
    note: str = ""                 # detect_v1.NO_RESPONSE / AFTER_LOST_FRAME
    # Warnings about the span between the two ends (dropped-frame,
    # tracking-lost).
    span_warnings: tuple[str, ...] = ()
    # What tracking-lost says about this flash, when it carries it.
    tracking_note: str = ""

    @property
    def has_reading(self) -> bool:
        return self.display.frame is not None

    @property
    def key(self) -> tuple[int | None, int | None]:
        """Identity of the flash as detected. A nudge does not change it; a
        deletion or a new detection does."""
        return (self.original.auto, self.display.auto)

    def orig_first_frame(self) -> int:
        return self.original.frame

    def disp_first_frame(self) -> int | None:
        return self.display.frame

    def first_delta_frames(self) -> float | None:
        """Display frame minus source frame, or None with no reading."""
        if self.display.frame is None:
            return None
        return float(self.display.frame - self.original.frame)

    def first_delta_ms(self, fps: float) -> float | None:
        frames = self.first_delta_frames()
        return None if frames is None else frames / fps * 1000.0

    def quality_warnings(self) -> tuple[str, ...]:
        head = () if self.has_reading else (W_NO_READING,)
        return head + tuple(w for w in self.span_warnings if w not in head)

    def warning_details(self) -> dict[str, str]:
        """Text that is specific to this flash, by warning slug: for
        `no-reading`, the detector's reason; for `tracking-lost`, what was
        lost and where."""
        details: dict[str, str] = {}
        if not self.has_reading and self.note:
            details[W_NO_READING] = self.note
        if self.tracking_note and W_TRACKING_LOST in self.span_warnings:
            details[W_TRACKING_LOST] = self.tracking_note
        return details

    def is_clean(self) -> bool:
        return not self.quality_warnings()

    def manual_ends(self) -> tuple[str, ...]:
        """Which ends the user placed, for the results-table tooltip."""
        return tuple(
            name for name, point in ((ORIGINAL, self.original), (DISPLAY, self.display))
            if point.manual
        )

    def is_manually_adjusted(self) -> bool:
        return bool(self.manual_ends())


@dataclass(frozen=True)
class Analysis:
    detector: str
    # In frame order, the flashes the user deleted left out.
    measurements: tuple[Measurement, ...]
    # The detector's frames per (roi, polarity), before deletion. A deleted
    # flash is still in here, which is how a deletion is told from an edit
    # whose flash was not detected this time; it is also what the next
    # detection's edits are matched against (core.manual.rebind).
    detected: dict[tuple[str, str], tuple[int, ...]]
    # The edits as re-bound onto this detection.
    edits: tuple[ManualEdit, ...]

    def of(self, polarity: str) -> list[Measurement]:
        return [m for m in self.measurements if m.polarity == polarity]


EMPTY = Analysis(detect_v1.VERSION, (), {}, ())

# What tracking-lost says about a flash that has a reading.
TRACKING_LOST_READING = (
    "tracking lost an ROI just before or during this measurement; check it "
    "against the video."
)


def _clamp(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, value))


def build(
    flashes: Iterable[detect_v1.Flash],
    in_point: int,
    frame_count: int,
    *,
    edits: Iterable[ManualEdit] = (),
    prev_detected: Mapping[tuple[str, str], Iterable[int]] | None = None,
    dropped_gaps: Iterable[int] = (),
    lost_original: Iterable[int] = (),
    lost_display: Iterable[int] = (),
) -> Analysis:
    """Turn the detector's flashes into measurements, with the user's edits
    and the dropped-frame flags applied.

    `flashes` count frames from the start of the analysed range, which starts
    at video frame `in_point` and is `frame_count` frames long.

    `edits` are re-bound onto these flashes first (core.manual.rebind), with
    `prev_detected` being the `detected` of the analysis they were last bound
    to, or None for the first analysis of a clip. Then, per flash:

    - an Original edit that deletes removes the flash from the measurements;
    - an Original or Display edit with a frame moves that point to it, limited
      to the analysed range. The point's `auto` frame is unchanged;
    - a flash with no display reading keeps none: a Display point cannot be
      placed where the detector found nothing.

    A deletion on a Display edit is not applied; this build never makes one.

    `dropped_gaps` are absolute frame indices (core.timing); a measurement
    whose reported frames span one carries `dropped-frame`.

    `lost_original` and `lost_display` are the absolute frames on which ROI
    tracking lost each ROI; both are empty when the ROIs were not tracked. A
    flash carries `tracking-lost`, with a sentence saying why, when

    - it has no reading and the detector's reason is that the change follows
      a lost frame (detect_v1.AFTER_LOST_FRAME): the sentence is that reason;
    - it has no reading for another reason and the Display ROI was lost on at
      least one frame after it and before the source's next transition (the
      end of the range for the last flash);
    - it has a reading and either ROI was lost on a frame from
      TRACKING_LOST_LEAD_FRAMES before its Original frame to its Display
      frame, both as reported.

    The flags change no frame and no latency, and the detector is not run
    again: it has already left the lost frames out."""
    lo, hi = in_point, in_point + max(0, frame_count - 1)
    gaps = tuple(dropped_gaps)
    lost_o = frozenset(int(f) for f in lost_original)
    lost_d = frozenset(int(f) for f in lost_display)
    found = [
        (f.polarity, f.source + in_point,
         None if f.display is None else f.display + in_point, f.note)
        for f in flashes
    ]
    detected: dict[tuple[str, str], tuple[int, ...]] = {
        (ORIGINAL, RISING): tuple(s for p, s, _, _ in found if p == RISING),
        (ORIGINAL, FALLING): tuple(s for p, s, _, _ in found if p == FALLING),
        (DISPLAY, RISING): tuple(d for p, _, d, _ in found if p == RISING and d is not None),
        (DISPLAY, FALLING): tuple(d for p, _, d, _ in found if p == FALLING and d is not None),
    }

    prev = prev_detected or {}
    bound = list(edits)
    for roi in (ORIGINAL, DISPLAY):
        bound = rebind(
            bound, list(detected[roi, RISING]), list(detected[roi, FALLING]), roi,
            prev_rise_anchors=prev.get((roi, RISING)),
            prev_fall_anchors=prev.get((roi, FALLING)),
        )

    def point(roi: str, polarity: str, auto: int | None) -> tuple[Point, bool]:
        """The point for a detected frame, and whether its flash is deleted."""
        if auto is None:
            return Point(None, None), False
        edit = find_edit(bound, roi, polarity, auto)
        if edit is None:
            return Point(auto, auto), False
        if edit.first_frame is None:
            return Point(auto, auto), edit.deleted
        return Point(auto, _clamp(edit.first_frame, lo, hi), manual=True), edit.deleted

    def tracking_lost(k: int, original: Point, shown: Point, note: str) -> str:
        """What tracking-lost says about flash `k`, or "" when it does not
        apply."""
        if not lost_o and not lost_d:
            return ""
        if shown.frame is None:
            if note == detect_v1.AFTER_LOST_FRAME:
                return note
            # The frames the detector searched for this flash's response.
            source = found[k][1]
            until = found[k + 1][1] - 1 if k + 1 < len(found) else hi
            searched = until - source
            unseen = sum(1 for f in range(source + 1, until + 1) if f in lost_d)
            if unseen:
                return (
                    f"the Display ROI could not be followed on {unseen} of the "
                    f"{searched} frames after this flash, so a response there "
                    "would not be seen."
                )
            return ""
        start = original.frame - TRACKING_LOST_LEAD_FRAMES
        if any(f in lost_o or f in lost_d for f in range(start, shown.frame + 1)):
            return TRACKING_LOST_READING
        return ""

    measurements: list[Measurement] = []
    for k, (polarity, source, display, note) in enumerate(found):
        original, deleted = point(ORIGINAL, polarity, source)
        if deleted:
            continue
        shown, _ = point(DISPLAY, polarity, display)
        spans = shown.frame is not None and bool(gaps) and spans_dropped_frame(
            original.frame, shown.frame, gaps)
        lost_note = tracking_lost(k, original, shown, note)
        measurements.append(Measurement(
            polarity, original, shown, note,
            ((W_DROPPED_FRAME,) if spans else ())
            + ((W_TRACKING_LOST,) if lost_note else ()),
            lost_note,
        ))
    return Analysis(detect_v1.VERSION, tuple(measurements), detected, tuple(bound))


# More than this share of one polarity's flashes without a reading (and at
# least MIN_UNREAD_FLASHES of them) is reported for the clip as a whole. One
# unread flash is ordinary: the analysed range often ends before the display
# has answered the last transition.
UNREAD_SHARE = 0.5
MIN_UNREAD_FLASHES = 2


def detection_warnings(
    analysis: Analysis, polarities: Iterable[str], *, source_lost: bool = False,
) -> list[str]:
    """Clip-level warnings about what the detector found, as phrases for the
    message line (the counterpart of core.timing.clip_warnings). `polarities`
    are the directions being reported.

    `source_lost`: tracking lost the Original ROI on over half the frames.
    Finding no transitions is then the tracking's doing, which the tracking
    messages already say, and pointing at where the ROI was drawn would
    mislead."""
    shown = [m for m in analysis.measurements if m.polarity in tuple(polarities)]
    if not any(analysis.detected.get((ORIGINAL, p)) for p in (RISING, FALLING)):
        if source_lost:
            return []
        return [
            "no transitions of the source were found; check that the Original "
            "ROI is on the light or screen that flashes"
        ]
    warnings: list[str] = []
    for polarity, name in ((RISING, "dark→light"), (FALLING, "light→dark")):
        flashes = [m for m in shown if m.polarity == polarity]
        unread = sum(1 for m in flashes if not m.has_reading)
        if unread >= MIN_UNREAD_FLASHES and unread > UNREAD_SHARE * len(flashes):
            warnings.append(
                f"{unread} of {len(flashes)} {name} flashes have no confident "
                "reading; the source's on time and its off time must each be "
                "longer than the latency"
            )
    return warnings
