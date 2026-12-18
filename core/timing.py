"""
Frame timing: what a clip's per-frame presentation timestamps say about its
frame rate and about dropped frames. Pure NumPy, no Qt.

Everything here warns and nothing corrects. The FPS field stays the user's to
set, and a latency is still "frames x frame time" at that rate: this module
never changes a frame rate, a frame count or a measurement. It reports three
things the user cannot see from the frame count alone:

- the container's frame rate disagrees with the spacing of the frames. Phone
  files usually have one long gap after frame 0, and a few dropped frames, so
  a camera that shot at 120.00 is stored as 118.34 (duration / frame count);
- frames were dropped in mid-clip, so a measurement spanning the gap counts
  fewer frames than the time that actually passed;
- the frames are 1/30 s apart or more, which is either a slow-motion file
  (shot at 240, stored at 30) or footage with 33 ms resolution.

Timestamps that cannot be trusted (missing, too few, not finite, not strictly
increasing) make the timing unknown, and unknown timing warns about nothing.
"""

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

# The per-measurement warning for a measurement whose two frames have a
# dropped-frame gap between them. core.analysis sets it; core.edges re-exports
# it for the 0.2.x detector.
W_DROPPED_FRAME = "dropped-frame"

# An interval longer than this many usual intervals is a dropped-frame gap.
# One dropped frame makes an interval of 2.0x, the smallest real drop. The
# limit sits above 1.5x on purpose: a file whose timebase cannot hold its
# frame interval exactly stores alternating short and long intervals (240 fps
# on a 600-tick timescale gives 3.33 and 5.0 ms), and the long one is exactly
# 1.5x the short one with no frame lost. Timestamp jitter on the clips
# examined was well under 0.1x.
DROPPED_GAP_RATIO = 1.75

# The container rate disagrees with the frame spacing when they differ by more
# than this fraction. A long first gap or a few dropped frames move the
# container rate by 1 % or more (118.34 or 114.57 against 120.00), while
# rounding of an honest rate (29.97 against 30000/1001) is far below 0.5 %.
RATE_MISMATCH_TOLERANCE = 0.005

# At or below this rate by frame spacing, the file is flagged as possibly slow
# motion. Slow-motion files are stored at about 30 fps, and at 30 fps one frame
# is 33 ms, too coarse for most latency work whatever the cause. The half frame
# per second of margin keeps 30.00 and 29.97 inside the limit against rounding
# in the timestamps.
LOW_RATE_FPS = 30.5

# Fewer timestamps than this give too few intervals for a median to mean
# anything (the first interval is not representative on phone files).
MIN_TIMESTAMPS = 4


@dataclass(frozen=True)
class TimingReport:
    """What the timestamps of one extracted range say. `known` False means the
    timestamps were unusable; every other field is then empty or False."""

    known: bool = False
    # Median interval between consecutive frames, and the rate it implies.
    usual_interval_ms: float = 0.0
    usual_fps: float = 0.0
    # Frame rate from the container's metadata, as passed in (0 if unknown).
    container_fps: float = 0.0
    # Absolute frame index i of each dropped-frame gap: the gap lies between
    # frame i and frame i + 1. Ascending.
    dropped_gaps: tuple[int, ...] = ()
    # Frames missing across all gaps: a gap of 3 usual intervals lost 2.
    dropped_frames: int = 0
    # The container rate differs from usual_fps by more than the tolerance.
    rate_mismatch: bool = False
    # usual_fps is LOW_RATE_FPS or lower.
    low_rate: bool = False


UNKNOWN_TIMING = TimingReport()


def rates_agree(fps_a: float, fps_b: float) -> bool:
    """Whether two frame rates are within RATE_MISMATCH_TOLERANCE of each
    other. False when either is not a positive number."""
    if not (fps_a > 0 and fps_b > 0):
        return False
    return abs(fps_a - fps_b) <= RATE_MISMATCH_TOLERANCE * fps_b


def analyze_timestamps(
    timestamps_ms: Sequence[float] | np.ndarray | None,
    container_fps: float,
    first_frame: int = 0,
) -> TimingReport:
    """Report on the presentation timestamps (ms) of consecutive frames, the
    first of which is absolute frame `first_frame`.

    The gap between frame 0 and frame 1 is never counted as a dropped frame:
    it is long on nearly every phone file and nothing was lost there."""
    if timestamps_ms is None:
        return UNKNOWN_TIMING
    try:
        times = np.asarray(timestamps_ms, dtype=np.float64)
    except (TypeError, ValueError):
        return UNKNOWN_TIMING
    if times.ndim != 1 or times.size < MIN_TIMESTAMPS:
        return UNKNOWN_TIMING
    if not np.all(np.isfinite(times)):
        return UNKNOWN_TIMING
    intervals = np.diff(times)
    # All-zero timestamps (a backend that does not report them) and repeated
    # or backward ones both fail here.
    if not np.all(intervals > 0):
        return UNKNOWN_TIMING

    usual = float(np.median(intervals))
    usual_fps = 1000.0 / usual

    gaps: list[int] = []
    missing = 0
    for i in np.flatnonzero(intervals > DROPPED_GAP_RATIO * usual):
        frame = first_frame + int(i)
        if frame == 0:
            continue
        gaps.append(frame)
        missing += max(1, int(round(float(intervals[i]) / usual)) - 1)

    container = float(container_fps) if container_fps and container_fps > 0 else 0.0
    return TimingReport(
        known=True,
        usual_interval_ms=usual,
        usual_fps=usual_fps,
        container_fps=container,
        dropped_gaps=tuple(gaps),
        dropped_frames=missing,
        rate_mismatch=container > 0 and not rates_agree(container, usual_fps),
        low_rate=usual_fps <= LOW_RATE_FPS,
    )


def spans_dropped_frame(frame_a: int, frame_b: int, dropped_gaps: Iterable[int]) -> bool:
    """Whether a dropped-frame gap lies between two frames, in either order.
    Gap i is between frames i and i + 1, so it is inside [a, b] when
    a <= i < b. Two measurements on the same frame span nothing."""
    lo, hi = (frame_a, frame_b) if frame_a <= frame_b else (frame_b, frame_a)
    return any(lo <= gap < hi for gap in dropped_gaps)


def clip_warnings(report: TimingReport, fps_in_use: float) -> list[str]:
    """The clip-level warnings for one analysis, as phrases for the message
    line. `fps_in_use` is the FPS field's value, which is only read here.

    The two frame-rate warnings are left out when the FPS field already shows
    that the user has dealt with them: it agrees with the frame spacing (rate
    mismatch), or it holds a rate above LOW_RATE_FPS (possible slow motion)."""
    if not report.known:
        return []
    warnings: list[str] = []
    if report.rate_mismatch and not rates_agree(fps_in_use, report.usual_fps):
        warnings.append(
            f"the file reports {report.container_fps:.2f} fps but its frames "
            f"are spaced at {report.usual_fps:.2f} fps; check the FPS field"
        )
    if report.dropped_frames:
        n = report.dropped_frames
        warnings.append(
            f"{n} frame{'' if n == 1 else 's'} dropped in the analyzed range; "
            "a measurement that spans one reads short and is marked ⚠"
        )
    if report.low_rate and not fps_in_use > LOW_RATE_FPS:
        warnings.append(
            f"frames are spaced at {report.usual_fps:.2f} fps, so one frame "
            f"is {report.usual_interval_ms:.0f} ms, too coarse to measure "
            "latency; if this is a slow-motion file, set the FPS field to "
            "the rate the camera shot at"
        )
    return warnings
