"""
Per-clip settings sidecar: `<video>.latency.json`.

A review pass over a clip's transitions is real work — potentially dozens of
hand-placed markers (see core.manual) — and it is worthless if reopening the file
throws it away. The sidecar makes a measurement session resumable: every analysis
parameter plus every manual edit, written beside the footage.

Two versions are read. Version 2 is what this build writes; it names the
detector the manual edits were made against, and has three optional fields
for ROI tracking (`track`, `roi_original_frame`, `roi_display_frame`) that
are present only while Track ROIs is on. A manual edit has one optional field,
`placed`, written (as true) only on a Display point the user placed on a flash
the detector gave no reading for; that edit's `anchor_frame` is the flash's
Original frame (see core.manual.ManualEdit). Version 1 was written by 0.2.x,
whose detector had four settings this one does not and whose deletions meant
something else (see `load_session`).

`SessionState` deliberately carries the SAME field names as the argparse
namespace in `ui.main_window.main`, so a restored session and a command line are
applied by one code path (`MainWindow._apply_settings`) and cannot drift apart in
what they mean. That is also what makes the precedence rule trivial to state and
to implement: the sidecar is applied first and the CLI second, so any flag the
user actually typed wins and every flag they omitted comes from the sidecar.

Reading is total: a missing, unreadable, truncated, malformed or
future-versioned file yields None and the app opens the clip with its normal
defaults, and inside a readable file each malformed field is dropped on its
own. `load_session` never raises. A settings file is a convenience, and no convenience is allowed to
stop a measurement tool from opening footage.
"""

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from core.detect_v1 import VERSION as DETECTOR_VERSION
from core.manual import ManualEdit

# Bumped only for a change old readers must not guess at. A reader seeing a
# version it does not know returns None rather than picking fields it recognises
# out of a format whose meaning may have changed underneath them.
SIDECAR_VERSION = 2
# The versions `load_session` reads: this one, and the one 0.2.x wrote.
READABLE_VERSIONS = (1, SIDECAR_VERSION)

# The detection settings a version-1 sidecar carries that this build has no
# use for, in the order the 0.2.x window showed them.
LEGACY_SETTINGS = ("min_delta", "min_spacing", "edge_sigma", "max_latency")

SIDECAR_SUFFIX = ".latency.json"
BACKUP_SUFFIX = ".bak"

# Integers from a sidecar end up in Qt spinboxes and rectangles, which hold a C
# int and raise OverflowError past it. A value beyond this is not a setting.
_INT_LIMIT = 2**31 - 1
_SIZE_LIMIT = 2**63 - 1


@dataclass(frozen=True)
class ClipFingerprint:
    """Cheap identity of the footage a sidecar was written for, so a different
    video that happens to carry the same filename does not inherit ROIs and
    frame-numbered manual edits. All four come from metadata the app already
    has plus one stat call; nothing here reads the video's contents."""

    frame_count: int
    width: int
    height: int
    size_bytes: int | None = None

    def matches(self, other: "ClipFingerprint") -> bool:
        """A size neither side could read (stat failed) is not evidence of
        different footage; every value both sides know must agree."""
        if (self.frame_count, self.width, self.height) != (
            other.frame_count, other.width, other.height
        ):
            return False
        if self.size_bytes is None or other.size_bytes is None:
            return True
        return self.size_bytes == other.size_bytes


@dataclass
class SessionState:
    """Everything worth restoring. Every field optional: an absent value means
    "the sidecar says nothing about this", which is different from a value that
    happens to equal the default.

    The last four fields describe the file that was read and are not written
    back: `save_session` always writes the current version and detector."""

    fps: float | None = None
    roi_original: tuple[int, int, int, int] | None = None
    roi_display: tuple[int, int, int, int] | None = None
    direction: str | None = None
    in_point: int | None = None
    out_point: int | None = None
    # ROI tracking: whether Track ROIs is on, and the frame each ROI was
    # drawn on. All three are optional in the file, which is written without
    # them while tracking is off; a file without `track` means off.
    track: bool | None = None
    roi_original_frame: int | None = None
    roi_display_frame: int | None = None
    manual_edits: list[ManualEdit] = field(default_factory=list)
    # Not a setting, so it has no argparse counterpart: the footage this state
    # was saved for. None in a sidecar from a build that did not record it.
    clip: ClipFingerprint | None = None
    # The version of the file this state was read from.
    version: int = SIDECAR_VERSION
    # The detector the edits were made against. None when the file does not
    # say, which is every version-1 file.
    detector: str | None = DETECTOR_VERSION
    # Version 1 only: which of LEGACY_SETTINGS the file held a value for.
    ignored_settings: tuple[str, ...] = ()
    # Version 1 only: how many deleted transitions were left out of
    # `manual_edits`.
    dropped_deletions: int = 0


def sidecar_path_for(video_path: str | Path) -> Path:
    """`clip.mp4` -> `clip.mp4.latency.json`. The full video filename is kept
    rather than replacing its extension, so `clip.mp4` and `clip.mov` in one
    directory get separate sidecars."""
    p = Path(video_path)
    return p.with_name(p.name + SIDECAR_SUFFIX)


def backup_path_for(video_path: str | Path) -> Path:
    """Where a sidecar that belongs to different footage is moved before this
    session overwrites it: `clip.mp4.latency.json.bak`."""
    p = sidecar_path_for(video_path)
    return p.with_name(p.name + BACKUP_SUFFIX)


def clip_fingerprint(
    video_path: str | Path, frame_count: int, width: int, height: int
) -> ClipFingerprint:
    """Fingerprint of the clip at `video_path`. The size comes from one stat
    call; a file that cannot be stat'ed gets size None, which `matches` treats
    as unknown."""
    try:
        size = os.stat(video_path).st_size
    except OSError:
        size = None
    return ClipFingerprint(int(frame_count), int(width), int(height), size)


def belongs_to(state: SessionState, current: ClipFingerprint) -> bool:
    """Whether a loaded sidecar describes the clip that is open now. A sidecar
    with no fingerprint was written by a build that did not record one and is
    trusted, as it always was."""
    return state.clip is None or state.clip.matches(current)


def set_aside_session(video_path: str | Path) -> Path | None:
    """Move the sidecar beside `video_path` to its `.bak` name, replacing any
    earlier backup, and return the backup's path (None if there was no sidecar
    to move). Raises OSError like `save_session` when the folder is unwritable."""
    path = sidecar_path_for(video_path)
    if not path.exists():
        return None
    backup = backup_path_for(video_path)
    path.replace(backup)
    return backup


# Every converter below is total: any JSON value in, a usable value or None out.
# The catch lists are what int()/float() raise for JSON-decodable input —
# TypeError (list, dict), ValueError ("twenty", NaN to int) and OverflowError
# (Infinity to int; json parses 1e999 as inf).

def _as_int(value, limit: int = _INT_LIMIT) -> int | None:
    if value is None:
        return None
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if -limit <= result <= limit else None


def _as_float(value) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _as_bool(value) -> bool | None:
    """Only a JSON true or false: 1, "yes" and the like are not a setting."""
    return value if isinstance(value, bool) else None


def _as_frame(value) -> int | None:
    """A frame number: a whole number that is not negative. True and 2.5 are
    not frame numbers."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 0 <= value <= _INT_LIMIT else None


def _as_roi(value) -> tuple[int, int, int, int] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    parts = tuple(_as_int(v) for v in value)
    return None if None in parts else parts


def _as_fingerprint(value) -> ClipFingerprint | None:
    """A fingerprint that cannot be read in full counts as absent, which makes
    the sidecar trusted the way one from an older build is: a damaged `clip`
    entry should not cost the user their review."""
    if not isinstance(value, dict):
        return None
    frame_count = _as_int(value.get("frame_count"))
    width, height = _as_int(value.get("width")), _as_int(value.get("height"))
    if frame_count is None or width is None or height is None:
        return None
    return ClipFingerprint(
        frame_count, width, height, _as_int(value.get("size_bytes"), _SIZE_LIMIT)
    )


def _as_edit(value) -> ManualEdit | None:
    if not isinstance(value, dict):
        return None
    roi, polarity = value.get("roi"), value.get("polarity")
    if not isinstance(roi, str) or roi not in ("original", "display"):
        return None
    if not isinstance(polarity, str) or polarity not in ("rising", "falling"):
        return None
    anchor = _as_int(value.get("anchor_frame"))
    if anchor is None:
        return None
    first, full = value.get("first_frame"), value.get("full_frame")
    first_frame, full_frame = _as_int(first), _as_int(full)
    # A frame that is present but unreadable makes the edit meaningless; it is
    # dropped rather than restored as a different edit from the one saved.
    if (first is not None and first_frame is None) or (full is not None and full_frame is None):
        return None
    # Optional, and absent from every file written before placed points
    # existed. Only a JSON true counts; a record that claims to be a placed
    # point without being a Display edit with a frame is not one, and is
    # dropped rather than restored as an ordinary edit on a frame it was
    # never bound to.
    placed = value.get("placed", False)
    if placed is not False:
        if placed is not True or roi != "display" or first_frame is None:
            return None
    return ManualEdit(
        roi=roi,
        polarity=polarity,
        anchor_frame=anchor,
        first_frame=first_frame,
        full_frame=full_frame,
        deleted=bool(value.get("deleted", False)),
        placed=placed,
    )


def _edit_record(edit: ManualEdit) -> dict:
    """One edit as written. `placed` is written only on a placed Display
    point, so a file without one is what it was before they existed."""
    record = asdict(edit)
    if not edit.placed:
        del record["placed"]
    return record


def load_session(video_path: str | Path) -> SessionState | None:
    """Read the sidecar beside `video_path`, or None if there isn't a usable one.

    Never raises. Each field degrades on its own: a malformed value reads as
    None, a malformed manual edit is skipped, and a `manual_edits` that is not
    a list reads as no edits, so one bad entry does not cost the user the rest.
    NaN and infinities are rejected here and never reach the app.

    A version-1 file (0.2.x) restores FPS, the ROIs, the direction and the
    in/out points. Its four detection settings are not read; the ones it held
    a value for are named in `ignored_settings`. Its moved markers are kept:
    core.manual.rebind attaches each to this detector's transition within a
    few frames of where the old one was. Its deletions are dropped and counted
    in `dropped_deletions`: deleting a transition told the 0.2.x pairing to
    match around it, which has no counterpart here, where deleting removes a
    whole flash.
    """
    path = sidecar_path_for(video_path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        # RecursionError: json raises it for absurdly deep nesting.
        return None
    # `in` on a tuple of ints would accept True (== 1) and 2.0; the type check
    # keeps "version" to what a writer of this format produces.
    if not isinstance(raw, dict):
        return None
    version = raw.get("version")
    if type(version) is not int or version not in READABLE_VERSIONS:
        return None
    legacy = version != SIDECAR_VERSION

    raw_edits = raw.get("manual_edits")
    edits: list[ManualEdit] = []
    dropped = 0
    for item in raw_edits if isinstance(raw_edits, list) else []:
        edit = _as_edit(item)
        if edit is None:
            continue
        if legacy and edit.deleted:
            dropped += 1
            continue
        edits.append(edit)

    detector = raw.get("detector")

    direction = raw.get("direction")
    if not isinstance(direction, str) or direction not in ("both", "rising", "falling"):
        direction = None
    return SessionState(
        fps=_as_float(raw.get("fps")),
        roi_original=_as_roi(raw.get("roi_original")),
        roi_display=_as_roi(raw.get("roi_display")),
        direction=direction,
        in_point=_as_int(raw.get("in_point")),
        out_point=_as_int(raw.get("out_point")),
        track=_as_bool(raw.get("track")),
        roi_original_frame=_as_frame(raw.get("roi_original_frame")),
        roi_display_frame=_as_frame(raw.get("roi_display_frame")),
        manual_edits=edits,
        clip=_as_fingerprint(raw.get("clip")),
        version=version,
        detector=detector if isinstance(detector, str) and not legacy else None,
        ignored_settings=tuple(
            key for key in LEGACY_SETTINGS if raw.get(key) is not None
        ) if legacy else (),
        dropped_deletions=dropped,
    )


def save_session(video_path: str | Path, state: SessionState) -> Path:
    """Write the sidecar beside `video_path` and return its path.

    Written via a temporary file and replaced atomically: this runs on every
    nudge, so an interrupted write must not be able to leave a half-written file
    where a valid one was.
    """
    path = sidecar_path_for(video_path)
    payload = {
        "version": SIDECAR_VERSION,
        "detector": DETECTOR_VERSION,
        "fps": state.fps,
        "roi_original": None if state.roi_original is None else list(state.roi_original),
        "roi_display": None if state.roi_display is None else list(state.roi_display),
        "direction": state.direction,
        "in_point": state.in_point,
        "out_point": state.out_point,
        "manual_edits": [_edit_record(e) for e in state.manual_edits],
    }
    if state.track:
        # Written only while tracking is on, so a clip analysed without it
        # has the file it always had.
        payload["track"] = True
        for key in ("roi_original_frame", "roi_display_frame"):
            if getattr(state, key) is not None:
                payload[key] = getattr(state, key)
    if state.clip is not None:
        payload["clip"] = asdict(state.clip)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path
